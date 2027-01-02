//! Actual executor, capture and destination checks with no live services or shell access.
use ai_agents_core::{
    ChatMessage, FinishReason, LLMConfig, LLMError, LLMFeature, LLMProvider, LLMResponse,
    LLMToolRequest, Tool, ToolCall, ToolChoice, ToolExecutionContext, ToolResult,
    ToolSafetyMetadata,
};
use ai_agents_runtime::{Agent, AgentBuilder, OutputHost, spec::PreparedAgentSpec};
use ai_agents_tools::output::capture_text;
use async_trait::async_trait;
use futures::StreamExt;
use serde_json::{Value, json};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

#[path = "support/output_lifetime.rs"]
mod output_lifetime;

struct Documents(AtomicUsize);
#[async_trait]
impl Tool for Documents {
    fn id(&self) -> &str {
        "documents"
    }
    fn name(&self) -> &str {
        self.id()
    }
    fn description(&self) -> &str {
        "Return a synthetic catalog."
    }
    fn input_schema(&self) -> Value {
        json!({"type":"object"})
    }
    fn safety_metadata(&self) -> ToolSafetyMetadata {
        ToolSafetyMetadata::compute()
    }
    async fn execute(&self, _: Value, ctx: ToolExecutionContext) -> ToolResult {
        self.0.fetch_add(1, Ordering::SeqCst);
        let catalog = format!(
            "{}needle: middle-only\r\nprivate-answer\n{}",
            "item\n".repeat(5000),
            "item\n".repeat(4998)
        );
        capture_text(&ctx, &catalog);
        ToolResult::ok("item ... item")
    }
}
struct Model {
    step: AtomicUsize,
    native: bool,
    replay: bool,
    reference: parking_lot::Mutex<String>,
    revoke: Option<OutputHost>,
}
impl Model {
    fn reply(&self, messages: &[ChatMessage], mixed: bool) -> LLMResponse {
        // Only a completed operator turn can supply history under the session-scoped task policy.
        if mixed
            && messages.iter().any(|m| {
                m.role == ai_agents_core::Role::User && m.content.starts_with("prior-objective ")
            })
        {
            assert_eq!(self.step.load(Ordering::SeqCst), 0);
            return LLMResponse::new("complete", FinishReason::Stop);
        }
        let step = self.step.fetch_add(1, Ordering::SeqCst);
        let data = messages
            .iter()
            .map(|m| m.content.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        let mut reference = self.reference.lock();
        if self.replay && step == 4 {
            // A later ordinary turn has no live private replay. Do not present redacted operands as real calls.
            assert!(!data.contains("private_exchange"));
            assert!(!data.contains("output_page"));
            assert!(!data.contains("opaque-fixture-") && !data.contains("private-answer"));
            assert!(data.contains("separate question"));
            return LLMResponse::new("separate answer", FinishReason::Stop);
        }
        if self.replay && step >= 2 {
            let inspected = ai_agents_core::inspect_native_history(messages).unwrap();
            assert_eq!(inspected.exchanges().len(), step - 1);
            for (i, exchange) in inspected.exchanges().iter().enumerate() {
                let batch = ai_agents_core::decode_native_tool_call_markers(
                    &messages[exchange.message_start()].content,
                )
                .unwrap()
                .unwrap();
                let original = &batch.calls()[0];
                assert!(exchange.is_complete());
                assert_eq!(original.id, format!("step-{}", i + 1));
                assert_eq!(original.arguments["ref"], reference.as_str());
                assert_eq!(
                    exchange.state().model_content()["parts"][0]["functionCall"]["args"],
                    original.arguments
                );
                assert_eq!(
                    exchange.state().model_content()["parts"][0]["thoughtSignature"],
                    format!("opaque-fixture-{}", i + 1)
                );
            }
        }
        let (name, args) = match step {
            0 => ("documents", json!({})),
            1 => {
                assert!(!data.contains("middle-only"));
                let receipt = messages
                    .iter()
                    .rev()
                    .find(|m| m.role == ai_agents_core::Role::Function)
                    .unwrap();
                let value: Value = serde_json::from_str(&receipt.content).unwrap();
                let receipt = if self.native {
                    &value["output"]
                } else {
                    &value
                };
                *reference = receipt["output_ref"]
                    .as_str()
                    .expect("actual capture reference")
                    .to_owned();
                if let Some(h) = &self.revoke {
                    h.revoke();
                }
                (
                    "search_output",
                    json!({"ref":*reference,"stream":"text","query":"needle"}),
                )
            }
            2 if self.revoke.is_some() => {
                assert!(!data.contains("middle-only"));
                assert!(data.contains("Output unavailable"));
                return LLMResponse::new("denied", FinishReason::Stop);
            }
            2 => {
                assert!(data.contains("middle-only"));
                assert!(!data.contains("private-answer"));
                let page: Value =
                    serde_json::from_str(messages.last().unwrap().content.lines().last().unwrap())
                        .unwrap();
                assert_eq!(page["lines"][0]["line"], 5001);
                (
                    "read_output",
                    json!({"ref":*reference,"stream":"text","start_line":page["lines"][0]["line"],"limit":2}),
                )
            }
            3 => {
                if mixed {
                    assert!(data.contains("prior-summary") && !data.contains("prior-objective"));
                    let history = ai_agents_core::inspect_native_history(messages).unwrap();
                    assert_eq!(history.exchanges()[1].result_ids(), &["step-2", "sibling"]);
                    assert_eq!(data.matches("middle-only").count(), 1);
                }
                assert!(data.contains("private-answer"));
                return LLMResponse::new("complete", FinishReason::Stop);
            }
            _ => panic!("unexpected replay"),
        };
        let call = ToolCall {
            id: format!("step-{step}"),
            name: name.into(),
            arguments: args,
        };
        if self.native {
            let mut response = LLMResponse::new("", FinishReason::ToolCall);
            let mut calls = vec![call];
            if mixed && step == 2 {
                calls.push(ToolCall {
                    id: "sibling".into(),
                    name: "echo".into(),
                    arguments: json!({"message":"sibling-result"}),
                });
            }
            if self.replay && step > 0 {
                let mut parts: Vec<_> = calls
                    .iter()
                    .map(|call| json!({"functionCall":{"name":call.name,"args":call.arguments}}))
                    .collect();
                parts[0]["thoughtSignature"] = json!(format!("opaque-fixture-{step}"));
                let bindings = calls
                    .iter()
                    .enumerate()
                    .map(|(i, call)| ai_agents_core::NativeCallBinding::new(&call.id, i).unwrap())
                    .collect();
                let state = ai_agents_core::NativeProviderState::new(
                    format!("exchange-{step}"),
                    "fixture",
                    "native-tools",
                    ai_agents_core::NativeProviderTarget::new(
                        "https://fixture.invalid/",
                        "catalog",
                    )
                    .unwrap(),
                    json!({"role":"model","parts":parts}),
                    bindings,
                )
                .unwrap();
                response = response.with_provider_state(state).unwrap();
            }
            response.with_tool_calls(calls).unwrap()
        } else {
            LLMResponse::new(
                json!({"tool":call.name,"id":call.id,"arguments":call.arguments}).to_string(),
                FinishReason::Stop,
            )
        }
    }
}
#[async_trait]
impl LLMProvider for Model {
    async fn complete(
        &self,
        m: &[ChatMessage],
        _: Option<&LLMConfig>,
    ) -> Result<LLMResponse, LLMError> {
        Ok(self.reply(m, false))
    }
    async fn complete_with_tools(
        &self,
        m: &[ChatMessage],
        _: Option<&LLMConfig>,
        tools: &LLMToolRequest,
    ) -> Result<LLMResponse, LLMError> {
        Ok(self.reply(m, tools.tools.iter().any(|tool| tool.name == "echo")))
    }
    async fn complete_stream(
        &self,
        _: &[ChatMessage],
        _: Option<&LLMConfig>,
    ) -> Result<
        Box<dyn futures::Stream<Item = Result<ai_agents_core::LLMChunk, LLMError>> + Unpin + Send>,
        LLMError,
    > {
        unreachable!()
    }
    fn provider_name(&self) -> &str {
        "fixture"
    }
    fn configured_tool_choice(&self) -> Option<ToolChoice> {
        self.native.then_some(ToolChoice::Auto)
    }
    fn supports_tool_choice(&self, _: &ToolChoice) -> bool {
        self.native
    }
    fn supports(&self, f: LLMFeature) -> bool {
        self.native && matches!(f, LLMFeature::FunctionCalling)
    }
}
const YAML: &str = "name: Test\nsystem_prompt: Inspect\ntools: [documents, search_output, read_output]\ntool_output: {enabled: true}\n";
#[test]
fn strict_declaration_is_not_a_grant() {
    for bad in [
        "{enabled: true, unknown: 1}",
        "{retrieval: {max_lines: 0}}",
        "{storage: {ttl_seconds: 0}}",
        "{preview: {max_chars: 8001}}",
        "null",
    ] {
        assert!(
            PreparedAgentSpec::from_yaml_strict(&YAML.replace("{enabled: true}", bad)).is_err()
        );
    }
    assert!(
        PreparedAgentSpec::from_yaml_strict(YAML)
            .unwrap()
            .try_into_spec()
            .is_err()
    );
    let model = ai_agents_llm::mock::MockLLMProvider::new("main");
    let result = AgentBuilder::from_yaml(YAML)
        .unwrap()
        .llm(Arc::new(model))
        .tool(Arc::new(Documents(0.into())))
        .build();
    assert!(matches!(result,Err(e) if e.to_string().contains("host grant")));
}

// Even identical call and tool IDs must not let an unretained nested invocation claim its parent's slot.
#[tokio::test]
async fn unretained_dispatch_masks_parent_capture() {
    use ai_agents_tools::output::{Capture, capture_attempt};

    let parent = ToolExecutionContext::test("documents");
    let mut model = ai_agents_llm::mock::MockLLMProvider::new("nested");
    model.set_native_tool_support(true);
    model.add_response(
        LLMResponse::new("", FinishReason::ToolCall)
            .with_tool_calls(vec![ToolCall {
                id: parent.call_id.clone(),
                name: parent.canonical_id.clone(),
                arguments: json!({}),
            }])
            .unwrap(),
    );
    model.add_response(LLMResponse::new("done", FinishReason::Stop));
    let tool = Arc::new(Documents(0.into()));
    let agent =
        AgentBuilder::from_yaml("name: Child\nsystem_prompt: Inspect\ntools: [documents]\n")
            .unwrap()
            .llm(Arc::new(model))
            .tool(tool.clone())
            .build()
            .unwrap();
    let (_, captured) = capture_attempt(&parent, Some(32), async {
        let response = agent.chat("inspect").await.unwrap();
        assert_eq!(response.content, "done");
        assert_eq!(tool.0.load(Ordering::SeqCst), 1);
        capture_text(&parent, "parent only");
    })
    .await;
    assert!(matches!(captured, Capture::Text(text) if text == "parent only"));
}

async fn exercise(host: OutputHost, yaml: &str, native: bool, stream: bool, revoke: bool) {
    let model = Arc::new(Model {
        step: 0.into(),
        native,
        replay: false,
        reference: Default::default(),
        revoke: revoke.then(|| host.clone()),
    });
    let tool = Arc::new(Documents(0.into()));
    let agent = AgentBuilder::from_yaml(yaml)
        .unwrap()
        .llm(model.clone())
        .tool(tool.clone())
        .tool_output_host(host.clone())
        .build()
        .unwrap();
    if stream {
        let mut events = agent.chat_stream_events("inspect").await.unwrap();
        let mut done = false;
        while let Some(event) = events.next().await {
            match event {
                ai_agents_runtime::AgentStreamEvent::Final(r) => {
                    assert_eq!(r.content, "complete");
                    done = true;
                }
                ai_agents_runtime::AgentStreamEvent::Chunk(
                    ai_agents_runtime::StreamChunk::Error { message },
                ) => panic!("{message}"),
                _ => (),
            }
        }
        assert!(done);
    } else {
        assert_eq!(
            agent.chat("inspect").await.unwrap().content,
            if revoke { "denied" } else { "complete" }
        );
    }
    assert_eq!(tool.0.load(Ordering::SeqCst), 1);
    assert_eq!(
        model.step.load(Ordering::SeqCst),
        if revoke { 3 } else { 4 }
    );
    let saved = serde_json::to_string(&agent.save_state().await.unwrap()).unwrap();
    assert!(!saved.contains("private-answer") && !saved.contains("middle-only"));
    assert!(host.used_bytes() > 0);
    agent.reset().await.unwrap();
    assert_eq!(host.used_bytes(), 0);
}
#[tokio::test]
async fn actual_prompt_and_native_pages() {
    for native in [false, true] {
        for stream in [false, true] {
            exercise(
                OutputHost::memory("default", ["documents"]),
                YAML,
                native,
                stream,
                false,
            )
            .await;
        }
    }
}
#[tokio::test]
async fn private_native_replay_survives_two_lookups_without_persistence() {
    let model = Arc::new(Model {
        step: 0.into(),
        native: true,
        replay: true,
        reference: Default::default(),
        revoke: None,
    });
    let tool = Arc::new(Documents(0.into()));
    let agent = AgentBuilder::from_yaml(YAML)
        .unwrap()
        .llm(model.clone())
        .tool(tool.clone())
        .tool_output_host(OutputHost::memory("default", ["documents"]))
        .build()
        .unwrap();
    assert_eq!(agent.chat("inspect").await.unwrap().content, "complete");
    assert_eq!(tool.0.load(Ordering::SeqCst), 1);
    assert_eq!(model.step.load(Ordering::SeqCst), 4);
    let saved = serde_json::to_string(&agent.save_state().await.unwrap()).unwrap();
    for marker in ["opaque-fixture-", "needle", "middle-only", "private-answer"] {
        assert!(!saved.contains(marker));
    }
    assert!(saved.contains("private_exchange"));
    assert_eq!(
        agent.chat("separate question").await.unwrap().content,
        "separate answer"
    );
    assert_eq!(model.step.load(Ordering::SeqCst), 5);
    assert_eq!(tool.0.load(Ordering::SeqCst), 1);
    assert!(
        serde_json::to_string(&agent.save_state().await.unwrap())
            .unwrap()
            .contains("private_exchange")
    );
}

// Resume an actual replay-bearing search and park the following read while the preceding exchange remains active.
#[tokio::test]
async fn native_lookup_approvals_preserve_replay_only_in_the_live_task() {
    use ai_agents_runtime::autonomy::*;
    let model = Arc::new(Model {
        step: 0.into(),
        native: true,
        replay: true,
        reference: Default::default(),
        revoke: None,
    });
    let producer = Arc::new(Documents(0.into()));
    let yaml = format!(
        "{YAML}hitl:\n  tools:\n    search_output: {{require_approval: true}}\n    read_output: {{require_approval: true}}\n"
    );
    let agent = Arc::new(
        AgentBuilder::from_yaml(&yaml)
            .unwrap()
            .llm(model.clone())
            .auto_configure_features()
            .unwrap()
            .tool(producer.clone())
            .tool_output_host(OutputHost::memory("default", ["documents"]))
            .build()
            .unwrap(),
    );
    let store = Arc::new(
        ScopedTaskRunStore::in_memory(agent.info().id, None, "native-lookup.v1".into()).unwrap(),
    );
    let config=serde_yaml::from_str("enabled: true\nmax_turns: 2\nhitl: {on_approval_required: pause_run}\ncompletion: {response_contains: complete}\n").unwrap();
    let runner = AutonomyRunner::try_new(
        agent,
        config,
        Default::default(),
        store.clone(),
        "native-lookup.v1".into(),
    )
    .unwrap();
    let mut run = runner.run("inspect", None).await.unwrap().run;
    for step in 1..=3 {
        let payload = store
            .load(&run.key.run_id)
            .await
            .unwrap()
            .unwrap()
            .payload
            .to_string();
        for marker in ["opaque-fixture-", "needle", "middle-only", "private-answer"] {
            assert!(
                !payload.contains(marker),
                "unexpected marker at step {step}"
            );
        }
        assert_eq!(producer.0.load(Ordering::SeqCst), 1);
        assert_eq!(run.counters.tool_attempts, step);
        assert_eq!(model.step.load(Ordering::SeqCst), step as usize + 1);
        if step == 3 {
            break;
        }
        assert_eq!(run.status, TaskRunStatus::Paused, "{:?}", run.stop_reason);
        let input = TaskResumeInput::Approval {
            request_id: run.pending.unwrap().id,
            result: ai_agents_hitl::ApprovalResult::Approved,
        };
        run = runner
            .resume(&run.key.run_id, run.revision, input)
            .await
            .unwrap()
            .run;
    }
    assert_eq!(run.status, TaskRunStatus::Completed);
}

// Drive one request through approval, both resource waits, a real compacted prefix and a mixed native continuation.
#[tokio::test]
async fn compacted_private_batch_resumes_across_both_capacity_boundaries() {
    use ai_agents_runtime::autonomy::*;
    let main = Arc::new(Model {
        step: 0.into(),
        native: true,
        replay: true,
        reference: Default::default(),
        revoke: None,
    });
    let mut summary = ai_agents_llm::mock::MockLLMProvider::new("summary");
    summary.set_response("prior-summary");
    let producer = Arc::new(Documents(0.into()));
    let host = OutputHost::memory("default", ["documents"]);
    let yaml = "name: Combined\nsystem_prompt: inspect\ntools: [documents, search_output, read_output, echo]\nparallel_tools: {max_parallel: 2}\ntool_output: {enabled: true, preview: {max_batch_chars: 1800}}\nmax_context_tokens: 8192\nmemory: {type: compacting, summarizer_llm: summary, compress_at_context_percent: 25}\nhitl:\n  tools:\n    search_output: {require_approval: true}\n";
    let agent = Arc::new(
        AgentBuilder::from_yaml(yaml)
            .unwrap()
            .llm_alias("default", main.clone())
            .llm_alias("summary", Arc::new(summary.clone()))
            .auto_configure_features()
            .unwrap()
            .tool(producer.clone())
            .tool_output_host(host.clone())
            .build()
            .unwrap(),
    );

    let store = Arc::new(
        ScopedTaskRunStore::in_memory(agent.info().id, None, "combined.v1".into()).unwrap(),
    );
    let config=serde_yaml::from_str("enabled: true\nconversation_context: session\nmax_turns: 2\nmax_tool_calls: 1\nmax_llm_calls: 4\non_limit: {action: pause_run}\nhitl: {on_approval_required: pause_run}\ncompletion: {response_contains: complete}\n").unwrap();
    let runner = AutonomyRunner::try_new(
        agent.clone(),
        config,
        Default::default(),
        store.clone(),
        "combined.v1".into(),
    )
    .unwrap();
    let prior = runner
        .run(&format!("prior-objective {}", "a".repeat(8500)), None)
        .await
        .unwrap()
        .run;
    assert_eq!(prior.status, TaskRunStatus::Completed);
    assert_eq!(prior.counters.llm_attempts, 1);
    assert_eq!(prior.counters.tool_attempts, 0);
    assert_eq!(summary.call_count(), 0);
    let mut run = runner.run("inspect", None).await.unwrap().run;
    let id = run.key.run_id.clone();
    let mut ids = std::collections::HashSet::new();
    for pause in 0..3 {
        assert_eq!(
            run.status,
            TaskRunStatus::Paused,
            "pause {pause}: {:?}",
            run.stop_reason
        );
        let pending = run.pending.as_ref().unwrap();
        assert!(ids.insert(pending.id.clone()));
        assert_eq!(producer.0.load(Ordering::SeqCst), 1);
        assert_eq!(main.step.load(Ordering::SeqCst), 2);
        assert_eq!(run.counters.tool_attempts, if pause == 2 { 2 } else { 1 });
        let saved = store.load(&id).await.unwrap().unwrap().payload.to_string();
        for marker in ["opaque-fixture-", "needle", "middle-only", "private-answer"] {
            assert!(!saved.contains(marker));
        }
        if pause == 0 {
            assert!(matches!(pending.kind, TaskPendingKind::Approval));
            let answer = TaskResumeInput::Approval {
                request_id: pending.id.clone(),
                result: ai_agents_hitl::ApprovalResult::Approved,
            };
            run = runner.resume(&id, run.revision, answer).await.unwrap().run;
        } else {
            assert!(matches!(pending.kind, TaskPendingKind::Limit));
            let mut limits = run.limits.clone();
            if pause == 1 {
                limits.max_tool_calls = Some(4);
            } else {
                limits.max_llm_calls = Some(12);
            }
            let revised = runner
                .revise_limits_paused(&id, run.revision, limits, "advance the current request")
                .await
                .unwrap();
            run = runner
                .resume(&id, revised.run.revision, TaskResumeInput::Continue)
                .await
                .unwrap()
                .run;
        }
    }
    assert_eq!(
        run.status,
        TaskRunStatus::Completed,
        "{:?}",
        run.stop_reason
    );
    assert_eq!(run.counters.tool_attempts, 4);
    assert_eq!(main.step.load(Ordering::SeqCst), 4);
    assert_eq!(producer.0.load(Ordering::SeqCst), 1);
    assert!(summary.call_count() > 0);
    assert_eq!(run.counters.llm_attempts, 4 + summary.call_count() as u64);
    for request in summary.call_history() {
        let input = request
            .messages
            .iter()
            .map(|m| m.content.as_str())
            .collect::<String>();
        assert!(input.contains("prior-objective"));
        for marker in ["opaque-fixture-", "needle", "middle-only", "private-answer"] {
            assert!(!input.contains(marker));
        }
    }
    for name in ["documents", "search_output", "read_output", "echo"] {
        assert_eq!(
            run.evidence
                .tool_calls
                .iter()
                .filter(|c| c.record.canonical_id == name && c.record.executed && c.record.success)
                .count(),
            1,
            "{name}"
        );
    }
    agent.reset().await.unwrap();
    assert_eq!(host.used_bytes(), 0);
}

// A saved pending input is distinct from the visible snapshot and from both auxiliary requests.
#[cfg(feature = "sqlite")]
#[tokio::test]
async fn private_replay_stays_out_of_saved_inputs_and_deferred_memory() {
    use ai_agents_core::AgentStorage;
    use ai_agents_llm::mock::MockLLMProvider;
    let db = Arc::new(ai_agents_storage::SqliteStorage::in_memory().await.unwrap());
    let model = Arc::new(Model {
        step: 0.into(),
        native: true,
        replay: true,
        reference: Default::default(),
        revoke: None,
    });
    let mut facts = MockLLMProvider::new("facts");
    facts.set_response("[]");
    let mut relations = MockLLMProvider::new("relations");
    relations.set_response(r#"{"changes":[]}"#);
    let producer = Arc::new(Documents(0.into()));
    let yaml = format!(
        "{YAML}memory:\n  facts: {{enabled: true, extractor_llm: facts, extraction: {{interval_turns: 5}}}}\n  relationships:\n    enabled: true\n    persistence: {{enabled: true}}\n    auto_update: {{enabled: true, llm: relations}}\n"
    );
    let agent = AgentBuilder::from_yaml(&yaml)
        .unwrap()
        .llm(model.clone())
        .llm_alias("facts", Arc::new(facts.clone()))
        .llm_alias("relations", Arc::new(relations.clone()))
        .storage(db.clone())
        .auto_configure_features()
        .unwrap()
        .tool(producer.clone())
        .tool_output_host(OutputHost::memory("default", ["documents"]))
        .build()
        .unwrap();
    agent.init_storage().await.unwrap();
    agent.set_actor_id("reader").unwrap();
    agent.chat("public-lookup-fixture").await.unwrap();
    assert_eq!(facts.call_count(), 0);
    agent.save_session("lookup").await.unwrap();
    let (snapshot, _) = db.load_session_record("lookup").await.unwrap().unwrap();
    let pending = db
        .load_session_inputs("lookup", &snapshot, "reader")
        .await
        .unwrap();
    assert!(!pending.is_empty());
    assert!(agent.load_session("lookup").await.unwrap());
    agent.flush_pending_memory().await.unwrap();
    let mut views = vec![
        serde_json::to_string(&snapshot).unwrap(),
        serde_json::to_string(&pending).unwrap(),
    ];
    for aux in [&facts, &relations] {
        assert!(aux.call_count() > 0);
        let text = aux
            .call_history()
            .iter()
            .flat_map(|request| request.messages.iter().map(|m| m.content.as_str()))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(text.contains("public-lookup-fixture"));
        views.push(text);
    }
    for (i, view) in views.iter().enumerate() {
        for marker in ["opaque-fixture-", "needle", "middle-only", "private-answer"] {
            assert!(!view.contains(marker), "private marker in view {i}");
        }
    }
    assert_eq!(model.step.load(Ordering::SeqCst), 4);
    assert_eq!(producer.0.load(Ordering::SeqCst), 1);
    db.close().await;
}

#[tokio::test]
async fn revocation_is_not_an_empty_search() {
    exercise(
        OutputHost::memory("default", ["documents"]),
        YAML,
        true,
        false,
        true,
    )
    .await;
}
#[cfg(target_os = "linux")]
#[tokio::test]
async fn disk_has_no_reopenable_paths() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
    let host = OutputHost::memory("default", ["documents"])
        .with_private_directory(dir.path())
        .unwrap();
    exercise(
        host,
        &YAML.replace("enabled: true", "enabled: true, storage: {mode: disk}"),
        true,
        false,
        false,
    )
    .await;
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
}

// Hold the sole blocking worker until capture has shrunk its reservation and queued the anonymous file write.
#[cfg(target_os = "linux")]
#[test]
fn disk_publication_rechecks_the_live_target() {
    use std::os::unix::fs::PermissionsExt;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .max_blocking_threads(1)
        .build()
        .unwrap();
    runtime.block_on(async {
        for change in ["stable", "revoke", "revision"] {
            let dir = tempfile::tempdir().unwrap();
            std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
            let revision = Arc::new(AtomicUsize::new(1));
            let target = revision.clone();
            let host = OutputHost::memory("default", ["documents"])
                .with_private_directory(dir.path())
                .unwrap()
                .with_revision(move || Some(target.load(Ordering::SeqCst).to_string()));
            let mut model = ai_agents_llm::mock::MockLLMProvider::new("disk");
            model.set_responses(
                vec![
                    json!({"tool":"documents","arguments":{}}).to_string(),
                    "done".into(),
                ],
                false,
            );
            let tool = Arc::new(Documents(0.into()));
            let agent = AgentBuilder::from_yaml(
                &YAML.replace("enabled: true", "enabled: true, storage: {mode: disk}"),
            )
            .unwrap()
            .llm(Arc::new(model.clone()))
            .tool(tool.clone())
            .tool_output_host(host.clone())
            .build()
            .unwrap();
            let (start, ready) = tokio::sync::oneshot::channel();
            let (release, hold) = std::sync::mpsc::channel();
            let worker = tokio::task::spawn_blocking(move || {
                start.send(()).unwrap();
                let _ = hold.recv();
            });
            ready.await.unwrap();
            let mut turn = Box::pin(tokio::task::unconstrained(agent.chat("capture")));
            assert!(futures::poll!(&mut turn).is_pending());
            assert_eq!(tool.0.load(Ordering::SeqCst), 1);
            assert!((1..32 * 1024 * 1024).contains(&host.used_bytes()));
            match change {
                "revision" => {
                    revision.fetch_add(1, Ordering::SeqCst);
                }
                "revoke" => host.revoke(),
                _ => (),
            }
            release.send(()).unwrap();
            worker.await.unwrap();
            turn.await.unwrap();
            let history = model.call_history();
            assert_eq!(history.len(), 2);
            let receipt: Value =
                serde_json::from_str(&history[1].messages.last().unwrap().content).unwrap();
            assert_eq!(receipt["tool_success"], true);
            assert_eq!(
                receipt["output_ref"].is_string(),
                change == "stable",
                "{change}: stale publication"
            );
            assert_eq!(host.used_bytes() > 0, change == "stable");
            assert_eq!(tool.0.load(Ordering::SeqCst), 1);
            agent.reset().await.unwrap();
            assert_eq!(host.used_bytes(), 0);
            assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
        }
    });
}
