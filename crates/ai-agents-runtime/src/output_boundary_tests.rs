//! Exercise actual model admission and blocking I/O, not just a serialized output reference.
use super::*;
use ai_agents_core::{NativeCallBinding, NativeProviderState, NativeProviderTarget};
use ai_agents_llm::mock::MockLLMProvider;

// Only provider object identity changes. An alias or identical provider name must not transfer a signed exchange.
#[tokio::test]
async fn private_native_destination_change_stops_before_dispatch() {
    let provider = || {
        let mut mock = MockLLMProvider::new("same-name");
        mock.set_tool_choice(Some(ToolChoice::Auto));
        mock.set_feature_support(LLMFeature::FunctionCalling, true);
        mock.set_response("complete");
        mock
    };
    let primary = provider();
    let other = provider();
    let host = OutputHost::memory("default", ["echo"]);
    let agent = crate::AgentBuilder::from_yaml("name: Replay\nsystem_prompt: inspect\ntools: [echo, search_output]\ntool_output: {enabled: true}\n").unwrap()
        .llm_alias("default", Arc::new(primary.clone()))
        .llm_alias("other", Arc::new(other.clone()))
        .auto_configure_features().unwrap().tool_output_host(host).build().unwrap();
    agent.begin_root_turn();
    let _cleanup = RootTurnCleanup::new(&agent);
    agent
        .memory
        .add_message(ChatMessage::user("inspect"))
        .await
        .unwrap();
    let store = agent.output_store.as_ref().unwrap();
    let receipt = store
        .save(
            agent.output_owner().unwrap(),
            None,
            Capture::Text("query-marker: excerpt-marker".into()),
            Reservation::acquire(store),
        )
        .await;
    let call = ToolCall {
        id: "private-call".into(),
        name: "search_output".into(),
        arguments: json!({"ref":receipt["output_ref"].as_str().unwrap(),"stream":"text","query":"query-marker"}),
    };
    let state = NativeProviderState::new("one-exchange", "fixture", "native-tools",
        NativeProviderTarget::new("https://fixture.invalid/", "same-name").unwrap(),
        json!({"role":"model","parts":[{"functionCall":{"name":call.name,"args":call.arguments},"thoughtSignature":"opaque-marker"}]}),
        vec![NativeCallBinding::new(&call.id, 0).unwrap()]).unwrap();
    let original =
        encode_native_tool_call_markers(std::slice::from_ref(&call), Some(&state)).unwrap();
    let mut completed = Vec::new();
    agent
        .handle_tool_calls("inspect", &original, vec![call], &mut completed, None)
        .await
        .unwrap();
    assert_eq!(completed.len(), 1);
    let prompt = agent
        .build_messages_internal(true, None, false, false)
        .await
        .unwrap();
    assert!(prompt.iter().all(|m| !m.content.contains("query-marker")
        && !m.content.contains("opaque-marker")
        && !m.content.contains("excerpt-marker")));
    let alternate = agent.llm_registry.get("other").unwrap();
    let selected = agent.llm_registry.get("default").unwrap();
    assert!(!Arc::ptr_eq(&alternate, &selected));
    let mut protocol = agent
        .main_tool_protocol(selected.as_ref(), false)
        .await
        .unwrap();
    assert!(protocol.use_native);
    let denied = agent
        .complete_main_attempt_with_recovery(alternate, &prompt, &mut protocol, false)
        .await;
    assert!(
        matches!(denied,Err(AgentError::Config(ref reason)) if reason.contains("destination changed"))
    );
    assert_eq!((primary.call_count(), other.call_count()), (0, 0));
    agent
        .complete_main_attempt_with_recovery(selected, &prompt, &mut protocol, false)
        .await
        .unwrap();
    let sent = primary.last_call().unwrap();
    assert!(sent.messages.iter().any(|m| m.content == original));
    assert_eq!(
        sent.messages
            .iter()
            .filter(|m| m.content.contains("excerpt-marker"))
            .count(),
        1
    );
    assert_eq!((primary.call_count(), other.call_count()), (1, 0));
    assert_eq!(agent.tool_call_history.read().len(), 1);
    assert!(store.state.lock().pending.is_empty());

    // A consumed page is not a retired exchange. A complete retired pair may disappear only from the request copy.
    let mut history = agent.memory.get_messages(None).await.unwrap();
    let committed = history.clone();
    agent.omit_retired_lookups(&mut history).unwrap();
    assert_eq!(json!(history), json!(committed));
    store.retire_exchange();
    let mut duplicate = committed.clone();
    duplicate.push(committed.last().unwrap().clone());
    assert!(agent.omit_retired_lookups(&mut duplicate).is_err());
    let mut incomplete = committed[..committed.len() - 1].to_vec();
    agent.omit_retired_lookups(&mut incomplete).unwrap();
    assert_eq!(incomplete.len(), committed.len() - 1);
    agent.omit_retired_lookups(&mut history).unwrap();
    assert_eq!(json!(history), json!(&committed[..1]));
    assert_eq!(
        json!(agent.memory.get_messages(None).await.unwrap()),
        json!(committed)
    );
}

// A per-object latch signals only after a real read or the first real stream write, never on queue insertion.
#[cfg(target_os = "linux")]
pub(super) struct IoGate {
    entered: tokio::sync::oneshot::Sender<()>,
    release: std::sync::mpsc::Receiver<()>,
}

#[cfg(target_os = "linux")]
impl IoGate {
    // Sender drop releases the worker even when a test assertion unwinds.
    pub(super) fn hold(self) {
        let _ = self.entered.send(());
        let _ = self.release.recv_timeout(Duration::from_secs(10));
    }

    // Keep the controller and worker signals distinct so a pre-I/O cancellation cannot pass the test.
    fn install(
        slot: &Mutex<Option<Self>>,
    ) -> (
        tokio::sync::oneshot::Receiver<()>,
        std::sync::mpsc::Sender<()>,
    ) {
        let (entered, ready) = tokio::sync::oneshot::channel();
        let (resume, release) = std::sync::mpsc::channel();
        *slot.lock() = Some(Self { entered, release });
        (ready, resume)
    }
}

// Hold no extra entry reference in the test. The worker must independently keep both the file and its charge alive.
#[cfg(target_os = "linux")]
#[tokio::test]
async fn private_disk_io_retains_charge_across_revocation_and_abort() {
    use std::os::unix::fs::PermissionsExt;
    for writing in [true, false] {
        for (revoke, abort) in [(true, false), (false, true), (true, true)] {
            let dir = tempfile::tempdir().unwrap();
            std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
            let host = OutputHost::memory("default", ["echo"])
                .with_private_directory(dir.path())
                .unwrap();
            let reader_capacity = host.readers.available_permits();
            let yaml = "name: disk\nsystem_prompt: inspect\ntools: [echo,read_output]\ntool_output: {enabled: true, storage: {mode: disk}}\n";
            let agent = Arc::new(
                crate::AgentBuilder::from_yaml(yaml)
                    .unwrap()
                    .llm(Arc::new(MockLLMProvider::new("main")))
                    .auto_configure_features()
                    .unwrap()
                    .tool_output_host(host.clone())
                    .build()
                    .unwrap(),
            );
            let store = agent.output_store.as_ref().unwrap();
            let owner = agent.output_owner().unwrap();
            let capture = Capture::Process {
                stdout: "first\nprivate\n".repeat(4096),
                stderr: "second stream".into(),
            };
            let expected = "first\nprivate\n".len() * 4096 + "second stream".len();
            let reservation = Reservation::acquire(store);
            let (ready, release, job) = if writing {
                let (ready, release) = IoGate::install(&store.after_first_stream);
                let store = store.clone();
                (
                    ready,
                    release,
                    tokio::spawn(async move {
                        store
                            .save(owner, None, capture, reservation)
                            .await
                            .get("output_ref")
                            .is_some()
                    }),
                )
            } else {
                let receipt = store.save(owner.clone(), None, capture, reservation).await;
                let id = receipt["output_ref"].as_str().unwrap();
                let (ready, release) =
                    IoGate::install(&store.state.lock().entries[id].after_first_read);
                let query =
                    serde_json::from_value(json!({"ref":id,"stream":"stdout","limit":2})).unwrap();
                let agent = agent.clone();
                (
                    ready,
                    release,
                    tokio::spawn(async move {
                        agent
                            .read_page(owner, 8000, query, false, "read".into())
                            .await
                            .is_some()
                    }),
                )
            };
            tokio::time::timeout(Duration::from_secs(5), ready)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(host.used_bytes(), expected);
            if revoke {
                host.revoke();
            }
            if abort {
                job.abort();
                assert!(job.await.unwrap_err().is_cancelled());
                store.clear();
                assert_eq!(host.used_bytes(), expected);
                assert_eq!(store.count.load(Ordering::SeqCst), 1);
                assert_eq!(
                    host.readers.available_permits(),
                    reader_capacity - usize::from(!writing)
                );
                release.send(()).unwrap();
            } else {
                release.send(()).unwrap();
                assert!(!job.await.unwrap());
                assert!(store.state.lock().pending.is_empty());
                if writing {
                    assert!(store.state.lock().entries.is_empty());
                }
                store.clear();
            }
            tokio::time::timeout(Duration::from_secs(5), async {
                while host.used_bytes() != 0
                    || store.count.load(Ordering::SeqCst) != 0
                    || host.readers.available_permits() != reader_capacity
                {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            })
            .await
            .expect("last I/O holder did not release storage");
            assert!(store.state.lock().entries.is_empty());
            assert!(store.state.lock().pending.is_empty());
            assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
        }
    }
}
