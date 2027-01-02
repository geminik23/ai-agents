//! Exercise session replacement at the public API with isolated snapshots and no external providers.
use ai_agents_core::{AgentError, ChatMessage, Memory, MemorySnapshot, Result};
use ai_agents_llm::mock::MockLLMProvider;
use ai_agents_runtime::{Agent, AgentBuilder, RuntimeAgent};
use async_trait::async_trait;
use serde_json::json;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

const FLOW: &str = r#"
name: Review
system_prompt: Review the document
tools: []
states:
  initial: waiting
  states:
    waiting: {}
    review: {}
"#;

fn build() -> AgentBuilder {
    let mut model = MockLLMProvider::new("mock");
    model.set_response("received");
    AgentBuilder::from_yaml(FLOW).unwrap().llm(Arc::new(model))
}

async fn changed(agent: &RuntimeAgent, target: &str) -> ai_agents_core::AgentSnapshot {
    let mut candidate = agent.save_state().await.unwrap();
    candidate.state_machine.as_mut().unwrap().current_state = target.into();
    candidate.memory.messages = vec![ChatMessage::user("replacement")];
    candidate.context.insert("slot".into(), json!("evening"));
    candidate
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn direct_and_named_restore_validate_before_replacing_history() {
    use ai_agents_core::AgentStorage;
    use ai_agents_storage::SqliteStorage;

    for named in [false, true] {
        let agent = build().build().unwrap();
        let storage = SqliteStorage::in_memory().await.unwrap();
        agent.set_context("slot", json!("morning")).unwrap();
        agent.chat("original").await.unwrap();
        let before = agent.session_info();
        let state = agent.state_machine().unwrap().generation();
        let revision = agent.context_manager().revision();
        assert!(!agent.load_from(&storage, "absent").await.unwrap());
        for valid in [false, true] {
            let candidate = changed(&agent, if valid { "review" } else { "missing" }).await;
            let result = if named {
                storage.save("saved", &candidate).await.unwrap();
                agent
                    .load_from(&storage, "saved")
                    .await
                    .map(|found| assert!(found))
            } else {
                agent.restore_state(candidate).await
            };
            if valid {
                result.unwrap();
            } else {
                assert!(result.unwrap_err().to_string().contains("unknown state"));
            }
            let current = agent.save_state().await.unwrap();
            assert_eq!(
                current.memory.messages[0].content,
                if valid { "replacement" } else { "original" }
            );
            assert_eq!(
                current.context["slot"],
                if valid { "evening" } else { "morning" }
            );
            assert_eq!(
                current.state_machine.unwrap().current_state,
                if valid { "review" } else { "waiting" }
            );
            if valid {
                assert_ne!(agent.session_info().id, before.id);
                assert_eq!(agent.session_info().generation, before.generation + 1);
                assert_eq!(agent.session_info().storage_bound, named);
            } else {
                assert_eq!(agent.session_info(), before);
                assert_eq!(agent.state_machine().unwrap().generation(), state);
                assert_eq!(agent.context_manager().revision(), revision);
            }
        }
    }
}

#[tokio::test]
async fn active_stream_excludes_direct_restore() {
    let agent = build().build().unwrap();
    let candidate = changed(&agent, "review").await;
    let stream = agent.chat_stream_events("input").await.unwrap();
    let before = agent.session_info();
    assert!(agent.restore_state(candidate.clone()).await.is_err());
    assert_eq!(agent.session_info(), before);
    drop(stream);
    agent.restore_state(candidate).await.unwrap();
    assert_eq!(agent.current_state().as_deref(), Some("review"));
}

#[derive(Default)]
struct PartialMemory {
    messages: parking_lot::RwLock<Vec<ChatMessage>>,
    calls: AtomicUsize,
    local: bool,
    commit_gate: tokio::sync::Mutex<()>,
    fail_rollback: bool,
    ignore_rollback: bool,
    block: bool,
    pause_capture: std::sync::atomic::AtomicBool,
    release: tokio::sync::Notify,
    entered: tokio::sync::Notify,
}

#[async_trait]
impl Memory for PartialMemory {
    async fn add_message(&self, message: ChatMessage) -> Result<()> {
        self.messages.write().push(message);
        Ok(())
    }
    async fn get_messages(&self, _: Option<usize>) -> Result<Vec<ChatMessage>> {
        Ok(self.messages.read().clone())
    }
    async fn clear(&self) -> Result<()> {
        self.messages.write().clear();
        Ok(())
    }
    fn len(&self) -> usize {
        let _guard = self
            .commit_gate
            .try_lock()
            .expect("reentrant store read while prepared");
        self.messages.read().len()
    }
    async fn snapshot(&self) -> Result<MemorySnapshot> {
        if self.pause_capture.swap(false, Ordering::SeqCst) {
            self.entered.notify_one();
            self.release.notified().await;
        }
        Ok(MemorySnapshot::new(self.messages.read().clone()))
    }
    async fn restore(&self, snapshot: MemorySnapshot) -> Result<()> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst);
        if call != 0 && self.ignore_rollback {
            return Ok(());
        }
        *self.messages.write() = snapshot.messages;
        if call == 0 {
            self.entered.notify_one();
            if self.block {
                std::future::pending::<()>().await;
            }
            return Err(AgentError::MemoryError("private-candidate".into()));
        }
        if self.fail_rollback {
            return Err(AgentError::MemoryError("private-recovery".into()));
        }
        Ok(())
    }
}
#[async_trait]
impl ai_agents_memory::Memory for PartialMemory {
    fn prepare_session_restore(
        &self,
        candidate: &MemorySnapshot,
    ) -> Result<Option<ai_agents_memory::SessionRestoreCommit<'_>>> {
        if !self.local {
            return Ok(None);
        }
        let guard = self.commit_gate.try_lock().unwrap();
        if candidate.summary.is_some() {
            return Err(AgentError::MemoryError("private-candidate".into()));
        }
        let messages = candidate.messages.clone();
        Ok(Some(Box::new(move || {
            let _guard = guard;
            *self.messages.write() = messages;
        })))
    }
}

#[tokio::test]
async fn custom_prepare_redacts_rejection_and_never_reenters_a_locked_store() {
    let memory = Arc::new(PartialMemory {
        local: true,
        ..Default::default()
    });
    let agent = build().memory(memory.clone()).build().unwrap();
    let info = agent.session_info();
    let mut invalid = changed(&agent, "review").await;
    invalid.memory.summary = Some("private".into());
    let error = agent.restore_state(invalid).await.unwrap_err().to_string();
    assert!(
        error.contains("preparation") && !error.contains("private"),
        "{error}"
    );
    assert_eq!(agent.session_info(), info);
    agent
        .restore_state(changed(&agent, "review").await)
        .await
        .unwrap();
    assert_eq!(agent.session_info().message_count, 1);
    assert_eq!(memory.calls.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn partial_memory_failure_recovers_or_quarantines_the_runtime() {
    for (fail_rollback, ignore_rollback) in [(false, false), (true, false), (false, true)] {
        let memory = Arc::new(PartialMemory {
            fail_rollback,
            ignore_rollback,
            ..Default::default()
        });
        let agent = build().memory(memory.clone()).build().unwrap();
        agent.chat("original").await.unwrap();
        let before = agent.session_info();
        let error = agent
            .restore_state(changed(&agent, "review").await)
            .await
            .unwrap_err()
            .to_string();
        assert_eq!(memory.calls.load(Ordering::SeqCst), 2);
        assert!(!error.contains("private-"));
        if fail_rollback || ignore_rollback {
            assert!(
                error.contains("restore") && error.contains("rollback"),
                "{error}"
            );
            assert!(
                error.contains(if ignore_rollback {
                    "readback mismatch"
                } else {
                    "rollback failed (memory)"
                }),
                "{error}"
            );
            assert!(agent.chat("next").await.is_err());
            assert!(agent.save_state().await.is_err());
            assert!(agent.memory_context().await.is_err());
            assert_eq!(agent.session_info(), before);
            let resume = agent
                .resume_task(
                    "old",
                    1,
                    ai_agents_runtime::autonomy::TaskResumeInput::Continue,
                )
                .await;
            assert!(
                matches!(resume, Err(AgentError::Persistence(message)) if message.contains("rebuild"))
            );
            assert!(
                agent
                    .restore_state(ai_agents_core::AgentSnapshot::new("retry".into()))
                    .await
                    .is_err()
            );
        } else {
            assert_eq!(agent.session_info(), before);
            assert_eq!(
                agent.save_state().await.unwrap().memory.messages[0].content,
                "original"
            );
            agent.chat("next").await.unwrap();
        }
    }
}

#[tokio::test]
async fn dropped_partial_restore_prevents_mixed_session_reuse() {
    let memory = Arc::new(PartialMemory {
        block: true,
        ..Default::default()
    });
    struct Recipient;
    impl ai_agents_runtime::autonomy::DeliveryRecipient for Recipient {
        fn disclosure_revision(&self, _: ai_agents_runtime::autonomy::WorkStatus) -> u64 {
            0
        }
        fn authorize(
            &self,
            _: ai_agents_runtime::ConversationInfo,
            _: Option<&str>,
            _: Option<ai_agents_runtime::autonomy::WorkStatus>,
        ) -> bool {
            true
        }
    }
    let agent = Arc::new(build().memory(memory.clone()).build().unwrap());
    agent.chat("original").await.unwrap();
    let host = Arc::new(
        ai_agents_runtime::autonomy::IndependentWorkHost::new(
            agent.clone(),
            ai_agents_runtime::SharedBudget::new(Default::default()).unwrap(),
            1,
            1,
        )
        .unwrap(),
    );
    let session = host.connect_delivery(Arc::new(Recipient), 1).unwrap();
    assert!(session.pending().unwrap().is_none());
    let before = agent.session_info();
    let mut work = Box::pin(agent.restore_state(changed(&agent, "review").await));
    tokio::select! {
        result=&mut work=>panic!("unexpected restore result {result:?}"),
        _=memory.entered.notified()=>{},
        _=tokio::time::sleep(std::time::Duration::from_secs(3))=>panic!("restore never started"),
    }
    assert!(agent.save_state().await.is_err());
    assert_eq!(agent.session_info(), before);
    assert!(agent.chat("overlap").await.is_err());
    assert!(session.pending().is_err());
    drop(work);
    assert!(session.pending().is_err());
    assert_eq!(agent.session_info(), before);
    assert!(agent.chat("next").await.is_err());
    assert!(agent.chat_stream_events("next").await.is_err());
    assert!(agent.save_state_full().await.is_err());
    assert!(agent.memory_context().await.is_err());
    assert!(agent.reset().await.is_err());
    assert_eq!(memory.calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn enabled_component_decode_errors_preserve_state_and_history() {
    let config = format!(
        "{FLOW}
persona:
  identity: {{name: Mina, role: Editor, description: Review drafts}}
memory:
  relationships:
    enabled: true
    auto_update: {{enabled: false}}
    persistence: {{enabled: false}}
"
    );
    let agent = AgentBuilder::from_yaml(&config)
        .unwrap()
        .llm(Arc::new(MockLLMProvider::new("mock")))
        .build()
        .unwrap();
    let mut initial = agent.save_state().await.unwrap();
    initial.memory.messages.push(ChatMessage::user("original"));
    agent.restore_state(initial).await.unwrap();
    let before = agent.save_state().await.unwrap();
    assert!(before.relationships.is_some() && before.persona.is_some());
    let info = agent.session_info();
    let generation = agent.state_machine().unwrap().generation();
    let revision = agent.context_manager().revision();
    for component in ["persona", "relationship"] {
        let mut candidate = changed(&agent, "review").await;
        if component == "persona" {
            candidate.persona = Some(json!("private-invalid"));
        } else {
            candidate.persona.as_mut().unwrap()["config"]["identity"]["name"] = json!("Changed");
            candidate.relationships = Some(json!({"relationships":"private-invalid"}));
        }
        let error = agent
            .restore_state(candidate)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            error.contains(component) && !error.contains("private-invalid"),
            "{error}"
        );
        let after = agent.save_state().await.unwrap();
        assert_eq!(agent.state_machine().unwrap().generation(), generation);
        assert_eq!(agent.context_manager().revision(), revision);
        assert_eq!(agent.session_info(), info);
        assert_eq!(after.memory.messages[0].content, "original");
        assert_eq!(after.context, before.context);
        assert_eq!(
            after.persona.unwrap()["config"],
            before.persona.as_ref().unwrap()["config"]
        );
        assert_eq!(after.relationships, before.relationships);
    }
}

#[tokio::test]
async fn nested_paths_and_empty_state_keep_their_existing_meaning() {
    let config = FLOW.replace(
        "review: {}",
        "review:\n      initial: intro\n      states: {intro: {}, detail: {}}",
    );
    let agent = AgentBuilder::from_yaml(&config)
        .unwrap()
        .llm(Arc::new(MockLLMProvider::new("mock")))
        .build()
        .unwrap();
    agent
        .restore_state(changed(&agent, "review.detail").await)
        .await
        .unwrap();
    let generation = agent.state_machine().unwrap().generation();
    let mut next = changed(&agent, "").await;
    next.memory.messages = vec![ChatMessage::user("second")];
    agent.restore_state(next).await.unwrap();
    assert_eq!(agent.current_state().as_deref(), Some("review.detail"));
    assert_eq!(agent.state_machine().unwrap().generation(), generation);
    assert_eq!(
        agent.save_state().await.unwrap().memory.messages[0].content,
        "second"
    );
}

#[tokio::test]
async fn cancelled_or_stale_read_only_preparation_never_replaces_the_session() {
    for cancel in [true, false] {
        let memory = Arc::new(PartialMemory::default());
        let agent = build().memory(memory.clone()).build().unwrap();
        let before = agent.session_info();
        let candidate = changed(&agent, "review").await;
        memory.pause_capture.store(true, Ordering::SeqCst);
        let mut restore = Box::pin(agent.restore_state(candidate));
        tokio::select! {
            result = &mut restore => panic!("unexpected restore {result:?}"),
            _ = memory.entered.notified() => {},
            _ = tokio::time::sleep(std::time::Duration::from_secs(3)) => panic!("capture never started"),
        }
        assert!(agent.set_context("slot", json!("runtime")).is_err());
        if cancel {
            drop(restore);
        } else {
            agent.context_manager().set("slot", json!("host")).unwrap();
            memory.release.notify_one();
            assert!(restore.await.unwrap_err().to_string().contains("changed"));
            assert_eq!(agent.save_state().await.unwrap().context["slot"], "host");
        }
        assert_eq!(memory.calls.load(Ordering::SeqCst), 0);
        assert_eq!(agent.session_info(), before);
        agent.chat("usable").await.unwrap();
    }
}

#[tokio::test]
async fn busy_compacting_memory_rejects_replacement_and_releases_an_unused_commit() {
    use ai_agents_memory::{CompactingMemory, Memory as _, NoopSummarizer};
    let memory = Arc::new(CompactingMemory::with_default_config(Arc::new(
        NoopSummarizer,
    )));
    memory
        .add_message(ChatMessage::user("original"))
        .await
        .unwrap();
    let agent = build().memory(memory.clone()).build().unwrap();
    let before = agent.session_info();
    let mut candidate = changed(&agent, "review").await;
    candidate.memory.summary = Some("earlier".into());
    candidate.memory.summarized_count = 3;
    let held = memory
        .prepare_session_restore(&candidate.memory)
        .unwrap()
        .unwrap();
    let result = tokio::time::timeout(
        std::time::Duration::from_secs(3),
        agent.restore_state(candidate.clone()),
    )
    .await
    .unwrap();
    assert!(result.is_err());
    drop(held);
    assert_eq!(agent.session_info(), before);
    assert_eq!(
        agent.save_state().await.unwrap().memory.messages[0].content,
        "original"
    );
    agent.restore_state(candidate).await.unwrap();
    let after = agent.save_state().await.unwrap();
    assert_eq!(after.memory.messages[0].content, "replacement");
    assert_eq!(after.memory.summary.as_deref(), Some("earlier"));
    assert_eq!(after.memory.summarized_count, 3);
    assert_eq!(agent.current_state().as_deref(), Some("review"));
}
