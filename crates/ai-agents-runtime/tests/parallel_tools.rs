//! Observe body entry separately from model proposals, hooks and committed result order.
use ai_agents_core::{
    FinishReason, LLMResponse, Tool, ToolCall, ToolCallClassification, ToolChoice,
    ToolExecutionContext, ToolResult, ToolSafetyMetadata,
};
use ai_agents_hitl::{ApprovalResult, CallbackHandler};
use ai_agents_llm::mock::MockLLMProvider;
use ai_agents_runtime::{Agent, AgentBuilder, AgentStreamEvent, RuntimeAgent};
use async_trait::async_trait;
use futures::StreamExt;
use parking_lot::Mutex;
use serde_json::{Value, json};
use std::{sync::Arc, time::Duration};
use tokio::sync::Notify;

#[derive(Default)]
struct Trace {
    events: Mutex<Vec<String>>,
    release: Notify,
    changed: Notify,
    records: Mutex<Vec<ai_agents_core::ToolExecutionRecord>>,
}

impl Trace {
    // Notify after publication so the observer can check progress without timing sleeps.
    fn event(&self, event: String) {
        self.events.lock().push(event);
        self.changed.notify_one();
    }

    // Only positive observations release the gate; the timeout bounds the entire turn.
    async fn wait(&self, event: &str) {
        while !self.events.lock().iter().any(|item| item == event) {
            self.changed.notified().await;
        }
    }
}

#[async_trait]
impl ai_agents_hooks::AgentHooks for Trace {
    // Preserve distinct logical hops even when their provider ID is identical.
    async fn on_tool_execution_record(&self, record: &ai_agents_core::ToolExecutionRecord) {
        self.records.lock().push(record.clone());
    }
}

struct Probe(&'static str, Arc<Trace>);

#[async_trait]
impl Tool for Probe {
    // Different registrations exercise fallback without changing the call ID.
    fn id(&self) -> &str {
        self.0
    }
    // Expose the same name to both protocols.
    fn name(&self) -> &str {
        self.id()
    }
    // This fixture has no external effects.
    fn description(&self) -> &str {
        "Return a synthetic result"
    }
    // Permit the approval handler to change the operation.
    fn input_schema(&self) -> Value {
        json!({"type":"object", "properties":{"write":{"type":"boolean"}}})
    }
    // Model a trusted host's default read operation.
    fn safety_metadata(&self) -> ToolSafetyMetadata {
        ToolSafetyMetadata::compute()
    }
    // The request can become exclusive after approval or on a successor hop.
    fn classify_call(&self, args: &Value) -> ToolCallClassification {
        let mut class = ToolCallClassification::from_metadata(&self.safety_metadata());
        if args["timeout"] == true {
            class.timeout_ms = Some(30);
        }
        if args["write"] == true || self.0 == "exclusive" {
            class.concurrency_safe = false;
            class.read_only = false;
            class.safely_retryable = false;
        }
        class
    }
    // Hold only the first body so both premature entry and a missed refill are observable.
    async fn execute(&self, args: Value, ctx: ToolExecutionContext) -> ToolResult {
        if args["capture"] == true {
            ai_agents_tools::output::capture_text(&ctx, self.0);
        }
        let id = ctx.call_id;
        let op = if ctx.classification.concurrency_safe {
            self.0
        } else {
            "write"
        };
        self.1.event(format!("{id}:{op}"));
        if args["yield"] == true {
            tokio::task::yield_now().await;
        }
        if id == "A" || args["hold"] == true {
            self.1.release.notified().await;
        }
        // Read at the end of the held operation to catch an early sibling write.
        if let Some(path) = args["fixture_path"].as_str() {
            assert_eq!(std::fs::read_to_string(path).unwrap(), "before");
        }
        self.1.event(format!("{id}:end"));
        if args["uncertain"] == true {
            return ToolResult::error_with_uncertain_effect("unsettled");
        }
        if self.0 == "fail" {
            return ToolResult::error("synthetic failure");
        }
        if let Some(allowed) = args.get("allowed") {
            return ToolResult::ok(json!({"allowed":allowed}).to_string());
        }
        ToolResult::ok(format!("result-{id}"))
    }
}

// Send identical calls through either the compatibility parser or the native exchange.
fn model(calls: &[(&str, &str, Value)], native: bool) -> MockLLMProvider {
    let mut model = MockLLMProvider::new("batch");
    if native {
        model.set_tool_choice(Some(ToolChoice::Required));
        model.add_response(
            LLMResponse::new("", FinishReason::ToolCall)
                .with_tool_calls(
                    calls
                        .iter()
                        .map(|(id, name, args)| ToolCall {
                            id: id.to_string(),
                            name: name.to_string(),
                            arguments: args.clone(),
                        })
                        .collect(),
                )
                .unwrap(),
        );
    } else {
        let batch = calls
            .iter()
            .map(|(id, name, args)| {
                let mut value = json!({"tool":name,"arguments":args});
                if !id.is_empty() {
                    value["id"] = json!(id);
                }
                value
            })
            .collect::<Vec<_>>();
        model.add_response(LLMResponse::new(
            json!(batch).to_string(),
            FinishReason::Stop,
        ));
    }
    model.add_response(LLMResponse::new("done", FinishReason::Stop));
    model
}

// Keep provider, grant and implementations independent so an ungranted fallback can be registered.
fn builder(trace: &Arc<Trace>, model: &MockLLMProvider, grant: &str, config: &str) -> AgentBuilder {
    let yaml = format!(
        "name: Batch\nsystem_prompt: test\ntools: [{grant}]\nparallel_tools: {{max_parallel: 2}}\n{config}"
    );
    let mut builder = AgentBuilder::from_yaml(&yaml)
        .unwrap()
        .llm(Arc::new(model.clone()))
        .hooks(trace.clone())
        .auto_configure_features()
        .unwrap();
    for name in ["probe", "review", "fail", "exclusive", "dependent"] {
        builder = builder.tool(Arc::new(Probe(name, trace.clone())));
    }
    builder
}

// Both public loops must commit the same authoritative turn.
async fn run(agent: &RuntimeAgent, stream: bool) -> ai_agents_runtime::AgentResponse {
    if !stream {
        return agent.chat("batch").await.unwrap();
    }
    let mut events = agent.chat_stream_events("batch").await.unwrap();
    while let Some(event) = events.next().await {
        if let AgentStreamEvent::Final(response) = event {
            return response;
        }
    }
    panic!("missing final response");
}

// Require positive evidence of two completions while A still holds the other slot.
#[tokio::test]
async fn parallel_tools_body_order() {
    for native in [false, true] {
        for stream in [false, true] {
            let trace = Arc::new(Trace::default());
            let model = model(
                &[
                    ("A", "probe", json!({})),
                    ("B", "probe", json!({})),
                    ("C", "probe", json!({})),
                ],
                native,
            );
            let agent = builder(&trace, &model, "probe", "").build().unwrap();
            let observe = async {
                trace.wait("C:end").await;
                assert_eq!(model.call_count(), 1);
                trace.release.notify_one();
            };
            let (response, ()) = tokio::time::timeout(Duration::from_secs(5), async {
                tokio::join!(biased; run(&agent,stream),observe)
            })
            .await
            .unwrap();
            assert_eq!(
                *trace.events.lock(),
                ["A:probe", "B:probe", "B:end", "C:probe", "C:end", "A:end"]
            );
            assert_eq!(
                response
                    .tool_calls
                    .unwrap()
                    .iter()
                    .map(|call| call.id.as_str())
                    .collect::<Vec<_>>(),
                ["A", "B", "C"]
            );
            let history = model.call_history();
            assert_eq!(history.len(), 2);
            let results = history[1]
                .messages
                .iter()
                .filter(|m| m.name.as_deref() == Some("probe"))
                .collect::<Vec<_>>();
            assert_eq!(results.len(), 3);
            for (message, id) in results.iter().zip(["A", "B", "C"]) {
                if native {
                    let markers =
                        ai_agents_core::decode_native_tool_result_markers(&message.content)
                            .unwrap()
                            .unwrap();
                    assert_eq!(markers.len(), 1);
                    assert_eq!(markers[0].id(), id);
                    assert_eq!(markers[0].output(), &json!(format!("result-{id}")));
                } else {
                    assert_eq!(message.content, format!("result-{id}"));
                }
            }
        }
    }
}

// A failed summary after a tool returns must not repeat the effect or publish a final success.
#[tokio::test]
async fn parallel_tools_compaction_error_after_effect_is_terminal() {
    use ai_agents_memory::{CompactingMemory, CompactingMemoryConfig, Summarizer};
    struct Fail;
    #[async_trait]
    impl Summarizer for Fail {
        async fn summarize(
            &self,
            _: &[ai_agents_core::ChatMessage],
        ) -> ai_agents_core::Result<String> {
            Err(ai_agents_core::AgentError::MemoryError(
                "forced summary error".into(),
            ))
        }
        async fn merge_summaries(&self, _: &[String]) -> ai_agents_core::Result<String> {
            unreachable!()
        }
    }
    for stream in [false, true] {
        let trace = Arc::new(Trace::default());
        let model = model(&[("B", "probe", json!({"write":true}))], false);
        let memory = Arc::new(CompactingMemory::new(
            Arc::new(Fail),
            CompactingMemoryConfig {
                compress_threshold: 2,
                max_recent_messages: 1,
                summarize_batch_size: 1,
                ..Default::default()
            },
        ));
        let agent = builder(&trace, &model, "probe", "")
            .memory(memory)
            .build()
            .unwrap();
        if stream {
            let mut events = agent.chat_stream_events("batch").await.unwrap();
            let mut error = false;
            while let Some(event) = events.next().await {
                match event {
                    AgentStreamEvent::Final(_) => panic!("premature final"),
                    AgentStreamEvent::Chunk(ai_agents_runtime::StreamChunk::Error { message }) => {
                        error = message.contains("forced summary error")
                    }
                    _ => (),
                }
            }
            assert!(error);
        } else {
            assert!(
                agent
                    .chat("batch")
                    .await
                    .unwrap_err()
                    .to_string()
                    .contains("forced summary error")
            );
        }
        assert_eq!(*trace.events.lock(), ["B:write", "B:end"]);
        assert_eq!(model.call_count(), 2);
        let messages = agent.memory_context().await.unwrap().messages;
        assert_eq!(messages.first().unwrap().content, "batch");
        assert_eq!(messages.last().unwrap().content, "done");
        assert_eq!(
            messages.iter().filter(|m| m.content == "result-B").count(),
            1
        );
    }
}

// Tiny history allocations must retain the original user and the complete response to an admitted call.
#[tokio::test]
async fn parallel_tools_continuation_preserves_live_input() {
    for native in [false, true] {
        for stream in [false, true] {
            let trace = Arc::new(Trace::default());
            let model = model(&[("B", "probe", json!({}))], native);
            let agent = builder(
                &trace,
                &model,
                "probe",
                "memory:\n  token_budget:\n    allocation: {recent_messages: 0}\n",
            )
            .build()
            .unwrap();
            run(&agent, stream).await;
            let requests = model.call_history();
            assert_eq!(requests.len(), 2);
            for request in &requests {
                assert_eq!(
                    request
                        .messages
                        .iter()
                        .filter(|m| m.role == ai_agents_core::Role::User && m.content == "batch")
                        .count(),
                    1
                );
            }
            assert!(
                requests[1]
                    .messages
                    .iter()
                    .any(|m| m.name.as_deref() == Some("probe"))
            );
            assert_eq!(*trace.events.lock(), ["B:probe", "B:end"]);
        }
    }
}

// Explicit collisions must fail before approval or effect; omitted IDs remain distinct.
#[tokio::test]
async fn parallel_tools_prompt_identity() {
    for id in ["collision", ""] {
        let trace = Arc::new(Trace::default());
        let model = model(&[(id, "probe", json!({})), (id, "probe", json!({}))], false);
        let agent = builder(&trace, &model, "probe", "").build().unwrap();
        let result = agent.chat("batch").await;
        if id.is_empty() {
            let calls = result.unwrap().tool_calls.unwrap();
            assert_eq!(calls.len(), 2);
            assert_ne!(calls[0].id, calls[1].id);
        } else {
            assert!(
                result
                    .unwrap_err()
                    .to_string()
                    .contains("Duplicate prompt tool call ID")
            );
            assert!(trace.events.lock().is_empty());
            assert_eq!(model.call_count(), 1);
        }
    }
}

// A real prior result grants C at proposal time; A's last publication decides final admission.
#[tokio::test]
async fn parallel_tools_history_boundary() {
    use ai_agents_core::{ToolCallSource, ToolExecutionRequest, ToolInvoker};
    for allowed in [false, true] {
        let trace = Arc::new(Trace::default());
        let model = model(
            &[
                ("A", "probe", json!({"allowed":allowed})),
                ("B", "probe", json!({"allowed":true})),
                ("C", "dependent", json!({})),
            ],
            true,
        );
        // A revoked grant means Required may still apply on the next decision.
        let mut model = model;
        model.set_tool_choice(Some(ToolChoice::Auto));
        let config = "states:\n  initial: active\n  states:\n    active:\n      tools:\n        - probe\n        - id: dependent\n          condition:\n            all:\n              - after_tool: probe\n              - tool_result: {tool: probe, result: {allowed: true}}\n";
        let agent = builder(&trace, &model, "probe, dependent", config)
            .build()
            .unwrap();
        let seed = agent
            .invoke_tool(ToolExecutionRequest::new(
                "seed",
                "probe",
                json!({"allowed":true}),
                ToolCallSource::Manual,
            ))
            .await
            .unwrap();
        assert!(seed.success);
        let observe = async {
            trace.wait("B:end").await;
            assert!(
                model.call_history()[0]
                    .request
                    .as_ref()
                    .unwrap()
                    .tools
                    .iter()
                    .any(|tool| tool.name == "dependent")
            );
            trace.release.notify_one();
        };
        tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(biased; run(&agent,false),observe)
        })
        .await
        .unwrap();
        let events = trace.events.lock();
        assert_eq!(
            events.iter().filter(|e| *e == "C:dependent").count(),
            usize::from(allowed),
            "{events:?}"
        );
        if allowed {
            assert!(events.ends_with(&["A:end".into(), "C:dependent".into(), "C:end".into()]));
        }
    }
}

// A queued operation must see revocation or an uncertain sibling before entering its body.
#[tokio::test]
async fn parallel_tools_wait_rechecks_authority() {
    for uncertain in [false, true] {
        let trace = Arc::new(Trace::default());
        let model = model(
            &[
                ("A", "probe", json!({"uncertain":uncertain})),
                ("B", "review", json!({"write":false})),
            ],
            false,
        );
        let evidence = trace.clone();
        let handler = CallbackHandler::new(move |_| {
            evidence.event("approved".into());
            ApprovalResult::Modified {
                changes: [("write".into(), json!(true))].into(),
            }
        });
        let agent = builder(
            &trace,
            &model,
            "probe, review",
            "hitl:\n  tools:\n    review: {require_approval: true}\n",
        )
        .approval_handler(Arc::new(handler))
        .build()
        .unwrap();
        let observe = async {
            trace.wait("approved").await;
            if !uncertain {
                agent.runtime_control().set_tool_scope(vec!["probe".into()]);
            }
            trace.release.notify_one();
        };
        tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(biased; run(&agent,false),observe)
        })
        .await
        .unwrap();
        assert_eq!(*trace.events.lock(), ["A:probe", "approved", "A:end"]);
        assert_eq!(agent.tool_call_history().len(), 2);
    }
}

// Exercise authorized and ungranted successors with a real retry on the original hop.
#[tokio::test]
async fn parallel_tools_fallback_grant() {
    for granted in [false, true] {
        let trace = Arc::new(Trace::default());
        let model = model(
            &[("A", "probe", json!({})), ("B", "fail", json!({}))],
            false,
        );
        let grant = if granted {
            "probe, fail, dependent"
        } else {
            "probe, fail"
        };
        let agent = builder(&trace,&model,grant,"error_recovery:\n  tools:\n    fail: {max_retries: 1, on_failure: {action: fallback, fallback_tool: dependent}}\n").build().unwrap();
        let observe = async {
            trace.wait("B:end").await;
            trace.release.notify_one();
        };
        tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(biased; run(&agent,false),observe)
        })
        .await
        .unwrap();
        let events = trace.events.lock();
        assert_eq!(events.iter().filter(|e| *e == "B:fail").count(), 2);
        assert_eq!(
            events.iter().filter(|e| *e == "B:dependent").count(),
            usize::from(granted),
            "{events:?}"
        );
        assert_eq!(agent.tool_call_history().len(), 3);
        let records = trace.records.lock();
        let hops: Vec<_> = records
            .iter()
            .filter(|record| record.call_id == "B")
            .collect();
        assert_eq!(hops.len(), 2);
        assert!(hops[0].executed && !hops[0].success);
        assert_eq!(hops[1].executed, granted);
        assert_eq!(hops[1].success, granted);
        assert!(matches!(
            hops[1].source,
            ai_agents_core::ToolCallSource::Fallback { .. }
        ));
        assert_eq!(
            model.call_history()[1]
                .messages
                .iter()
                .filter(|m| m.name.as_deref() == Some("fail"))
                .count(),
            1
        );
    }
}

// A safe retry and its authorized fallback share an ID but not retained bytes or a result reference.
#[tokio::test]
async fn output_attempts_do_not_overwrite_their_predecessor() {
    let trace = Arc::new(Trace::default());
    let model = model(&[("same", "fail", json!({"capture":true}))], false);
    let host = ai_agents_runtime::OutputHost::memory("default", ["fail", "dependent"]);
    let agent = builder(&trace, &model, "fail, dependent", "tool_output: {enabled: true}\nerror_recovery:\n  tools:\n    fail: {max_retries: 1, on_failure: {action: fallback, fallback_tool: dependent}}\n")
        .tool_output_host(host.clone()).build().unwrap();
    run(&agent, false).await;
    assert_eq!(host.used_bytes(), 2 * "fail".len() + "dependent".len());
    let records = trace.records.lock();
    assert_eq!(records.len(), 2);
    assert_eq!(records[0].call_id, records[1].call_id);
    let first = records[0].metadata["_retained_output"]["output_ref"]
        .as_str()
        .unwrap();
    let second = records[1].metadata["_retained_output"]["output_ref"]
        .as_str()
        .unwrap();
    assert_ne!(first, second);
    let request = model.last_call().unwrap();
    let result = &request.messages.last().unwrap().content;
    assert!(result.contains(second) && !result.contains(first));
}

// Compaction at both model positions must not replace the pending operation or the live objective.
#[tokio::test]
async fn pressure_across_approval_does_not_replay_a_tool_or_adopt_an_old_objective() {
    use ai_agents_runtime::autonomy::*;
    for revise in [false, true] {
        let trace = Arc::new(Trace::default());
        let main = model(&[("pending", "review", json!({}))], true);
        let mut helper = MockLLMProvider::new("summary");
        helper.set_response("four guests at 20:00");
        let agent = Arc::new(builder(&trace, &main, "review", "hitl:\n  tools:\n    review: {require_approval: true}\nmax_context_tokens: 4096\nmemory: {type: compacting, summarizer_llm: summary, compress_at_context_percent: 25, summarize_batch_size: 2, max_recent_messages: 2}\n")
            .llm_alias("summary", Arc::new(helper.clone()))
            .hooks(Arc::new(ai_agents_hooks::NoopHooks)).build().unwrap());
        let mut saved = agent.save_state().await.unwrap();
        for marker in ["four guests", "19:00", "instead 20:00", "protected text"] {
            saved
                .memory
                .messages
                .push(ai_agents_core::ChatMessage::user(format!(
                    "{marker} {}",
                    "x".repeat(2400)
                )));
            saved
                .memory
                .messages
                .push(ai_agents_core::ChatMessage::assistant("ack"));
        }
        agent.restore_state(saved).await.unwrap();
        let store = Arc::new(
            ScopedTaskRunStore::in_memory(agent.info().id, None, "pressure.v1".into()).unwrap(),
        );
        let config: AutonomyConfig = serde_yaml::from_str("enabled: true\nmax_turns: 3\nhitl: {on_approval_required: pause_run}\ncompletion: {response_contains: done}\n").unwrap();
        let runner = AutonomyRunner::try_new(
            agent,
            config,
            Default::default(),
            store,
            "pressure.v1".into(),
        )
        .unwrap();
        let paused = runner.run("S1-current", None).await.unwrap().run;
        assert_eq!(
            paused.status,
            TaskRunStatus::Paused,
            "{:?}",
            paused.stop_reason
        );
        assert!(trace.events.lock().is_empty());
        assert_eq!(helper.call_count(), 5);
        assert_eq!(main.call_count(), 1);
        let id = &paused.key.run_id;
        let (revision, input, objective) = if revise {
            let revised = runner
                .modify_objective_paused(id, paused.revision, "S2-current", "new target")
                .await
                .unwrap();
            (
                revised.run.revision,
                TaskResumeInput::Continue,
                "S2-current",
            )
        } else {
            (
                paused.revision,
                TaskResumeInput::Approval {
                    request_id: paused.pending.unwrap().id,
                    result: ApprovalResult::Approved,
                },
                "S1-current",
            )
        };
        let finished = runner.resume(id, revision, input).await.unwrap().run;
        assert_eq!(
            finished.status,
            TaskRunStatus::Completed,
            "{:?}",
            finished.stop_reason
        );
        assert_eq!(main.call_count(), 2);
        assert_eq!(
            finished.counters.llm_attempts,
            (main.call_count() + helper.call_count()) as u64
        );
        assert_eq!(
            trace
                .events
                .lock()
                .iter()
                .filter(|e| e.as_str() == "pending:review")
                .count(),
            usize::from(!revise)
        );
        let request = main.last_call().unwrap();
        for marker in ["four guests at 20:00", "protected text", objective] {
            assert!(
                request.messages.iter().any(|m| m.content.contains(marker)),
                "missing {marker}"
            );
        }
        for call in helper.call_history() {
            let input = &call.messages[0].content;
            assert!(
                !input.contains("-current")
                    && !input.contains("protected text")
                    && !input.contains("Autonomy controller")
            );
        }
    }
}

// The third call is outside the initial wave. A pause must not leave a fake checkpoint hole or replay B/C.
#[tokio::test]
async fn parallel_tools_resume_keeps_completed_siblings() {
    use ai_agents_runtime::autonomy::*;
    let trace = Arc::new(Trace::default());
    let model = model(
        &[
            ("paused", "review", json!({})),
            ("B", "probe", json!({})),
            ("C", "probe", json!({})),
        ],
        true,
    );
    let agent = Arc::new(
        builder(
            &trace,
            &model,
            "review, probe",
            "hitl:\n  tools:\n    review: {require_approval: true}\n",
        )
        // Task counters come from acknowledged storage, not ordinary observation hooks.
        .hooks(Arc::new(ai_agents_hooks::NoopHooks))
        .build()
        .unwrap(),
    );
    let store =
        Arc::new(ScopedTaskRunStore::in_memory(agent.info().id, None, "batch.v1".into()).unwrap());
    let config: AutonomyConfig = serde_yaml::from_str("enabled: true\nmax_turns: 3\nhitl: {on_approval_required: pause_run}\ncompletion: {response_contains: done}\n").unwrap();
    let runner = AutonomyRunner::try_new(
        agent,
        config,
        Default::default(),
        store.clone(),
        "batch.v1".into(),
    )
    .unwrap();
    let paused = runner.run("batch", None).await.unwrap();
    assert_eq!(paused.run.status, TaskRunStatus::Paused);
    assert_eq!(
        *trace.events.lock(),
        ["B:probe", "B:end", "C:probe", "C:end"]
    );
    let id = &paused.run.key.run_id;
    let snapshot = store.load(id).await.unwrap().unwrap();
    let payload: TaskCheckpointPayload = serde_json::from_value(snapshot.payload).unwrap();
    assert_eq!(payload.counters.tool_attempts, 2);
    assert_eq!(payload.counters.llm_attempts, 1);
    assert_eq!(payload.counters.charged_micro_usd, 0);
    let completed = runner
        .resume(
            id,
            snapshot.revision,
            TaskResumeInput::Approval {
                request_id: payload.pending.unwrap().id,
                result: ApprovalResult::Approved,
            },
        )
        .await
        .unwrap();
    assert_eq!(completed.run.status, TaskRunStatus::Completed);
    let saved: TaskCheckpointPayload =
        serde_json::from_value(store.load(id).await.unwrap().unwrap().payload).unwrap();
    assert_eq!(saved.counters.tool_attempts, 3);
    assert_eq!(saved.counters.llm_attempts, 2);
    assert_eq!(saved.counters.charged_micro_usd, 0);
    assert_eq!(
        *trace.events.lock(),
        [
            "B:probe",
            "B:end",
            "C:probe",
            "C:end",
            "paused:review",
            "paused:end"
        ]
    );
    assert_eq!(model.call_count(), 2);
}

// Post-transition prompt rejection continues with an error; native rejection closes the exchange first.
#[tokio::test]
async fn parallel_tools_rejection_paths() {
    for post in [false, true] {
        for native in [false, true] {
            let trace = Arc::new(Trace::default());
            let mut provider = model(
                &[("deny", "review", json!({})), ("B", "probe", json!({}))],
                native,
            );
            if native {
                provider.set_tool_choice(Some(ToolChoice::Auto));
            }
            let mut config = "hitl:\n  tools:\n    review: {require_approval: true}\n".to_owned();
            if post {
                config.push_str("states:\n  initial: intake\n  states:\n    intake:\n      prompt: intake\n      transitions:\n        - to: active\n          guard: {context: {route: {eq: active}}}\n    active: {prompt: active, llm: next}\n");
            }
            let mut build = builder(&trace, &provider, "review, probe", &config);
            if post {
                let mut initial = MockLLMProvider::new("initial");
                initial.set_response("intake");
                build = build
                    .llm(Arc::new(initial))
                    .llm_alias("next", Arc::new(provider.clone()));
            }
            let agent = build
                .approval_handler(Arc::new(CallbackHandler::new(|_| {
                    ApprovalResult::Rejected {
                        reason: Some("no".into()),
                    }
                })))
                .build()
                .unwrap();
            agent.set_context("route", json!("active")).unwrap();
            let outcome = agent.chat("batch").await;
            if post && native {
                assert!(matches!(
                    outcome,
                    Err(ai_agents_core::AgentError::HITLRejected(_))
                ));
            } else {
                let response = outcome.unwrap();
                if post {
                    assert_eq!(response.content, "done");
                } else {
                    assert_eq!(
                        response.tool_calls.unwrap().len(),
                        if native { 2 } else { 0 }
                    );
                }
            }
            assert_eq!(provider.call_count(), if post && !native { 2 } else { 1 });
            assert_eq!(*trace.events.lock(), ["B:probe", "B:end"]);
        }
    }
}

// Derive the peak from actual body lifetimes, including a last partial wave and an oversized limit.
#[tokio::test]
async fn parallel_tools_limits_and_mixed() {
    for (settings, mixed, peak) in [
        ("", false, 5),
        (
            "parallel_tools: {enabled: false, max_parallel: 0}",
            false,
            1,
        ),
        ("parallel_tools: {max_parallel: 1}", false, 1),
        ("parallel_tools: {max_parallel: 2}", false, 2),
        ("parallel_tools: {max_parallel: 2}", true, 1),
        ("parallel_tools: {max_parallel: 999999999}", false, 7),
    ] {
        let trace = Arc::new(Trace::default());
        let calls = ["0", "1", "2", "3", "4", "5", "6"]
            .map(|id| (id, "probe", json!({"write":mixed && id=="3","yield":true})));
        let model = model(&calls, false);
        let agent = AgentBuilder::from_yaml(&format!(
            "name: Limit\nsystem_prompt: test\ntools: [probe]\n{settings}"
        ))
        .unwrap()
        .llm(Arc::new(model.clone()))
        .tool(Arc::new(Probe("probe", trace.clone())))
        .build()
        .unwrap();
        let result = run(&agent, false).await;
        let mut active = 0;
        let mut observed = 0;
        for event in trace.events.lock().iter() {
            if event.ends_with(":end") {
                active -= 1;
            } else {
                active += 1;
                observed = observed.max(active);
            }
        }
        assert_eq!(active, 0);
        assert_eq!(observed, peak, "{settings} mixed={mixed}");
        assert_eq!(trace.events.lock().len(), 14);
        assert_eq!(
            result
                .tool_calls
                .unwrap()
                .iter()
                .map(|call| call.id.as_str())
                .collect::<Vec<_>>(),
            calls.each_ref().map(|c| c.0)
        );
    }
}

// A real invocation timeout must not release an exclusive successor on the strength of a dropped reader.
#[tokio::test]
async fn parallel_tools_timeout_blocks_write() {
    let trace = Arc::new(Trace::default());
    let model = model(
        &[
            ("A", "probe", json!({"timeout":true})),
            ("B", "fail", json!({})),
            ("C", "probe", json!({})),
        ],
        false,
    );
    let agent = builder(&trace,&model,"probe, fail, exclusive","error_recovery:\n  tools:\n    fail: {max_retries: 0, on_failure: {action: fallback, fallback_tool: exclusive}}\n").build().unwrap();
    tokio::time::timeout(Duration::from_secs(5), run(&agent, false))
        .await
        .unwrap();
    let records = trace.records.lock();
    assert!(
        records
            .iter()
            .any(|r| r.call_id == "A" && r.executed && r.timed_out)
    );
    for name in ["exclusive", "probe"] {
        assert!(
            records
                .iter()
                .any(|r| r.canonical_id == name && !r.executed && !r.success)
        );
    }
    assert_eq!(*trace.events.lock(), ["A:probe", "B:fail", "B:end"]);
}

// A dropped parent must not detach admitted bodies or poll another slot.
#[tokio::test]
async fn parallel_tools_drop_and_cancel() {
    for cancel in [false, true] {
        let trace = Arc::new(Trace::default());
        let model = model(
            &[
                ("A", "probe", json!({})),
                ("B", "probe", json!({"hold":true})),
                ("C", "probe", json!({})),
            ],
            false,
        );
        let agent = builder(&trace, &model, "probe", "").build().unwrap();
        let mut operation = Box::pin(agent.chat("batch"));
        tokio::select! { _ = trace.wait("B:probe") => {}, result=&mut operation => panic!("unexpected completion: {result:?}"), _=tokio::time::sleep(Duration::from_secs(5))=>panic!("no overlap") }
        if cancel {
            agent.runtime_control().cancel_all();
            let _ = tokio::time::timeout(Duration::from_secs(5), operation)
                .await
                .unwrap();
            assert_eq!(
                trace
                    .records
                    .lock()
                    .iter()
                    .filter(|r| r.cancelled && r.executed)
                    .count(),
                2
            );
        } else {
            drop(operation);
        }
        trace.release.notify_waiters();
        tokio::task::yield_now().await;
        assert_eq!(*trace.events.lock(), ["A:probe", "B:probe"]);
    }
}

struct HeldReview(Arc<Trace>);

#[async_trait]
impl ai_agents_hitl::ApprovalHandler for HeldReview {
    // An argument-specific policy can require review even when the proposal is a safe read.
    async fn request_approval(&self, _: ai_agents_hitl::ApprovalRequest) -> ApprovalResult {
        self.0.event("waiting".into());
        self.0.release.notified().await;
        self.0.event("approved".into());
        ApprovalResult::Approved
    }
}

// A pending review must not be mistaken for an independent reader when another slot frees up.
#[tokio::test]
async fn parallel_tools_operation_review_preserves_wave() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("batch.txt");
    std::fs::write(&path, "before").unwrap();
    let trace = Arc::new(Trace::default());
    let model = model(
        &[
            ("read", "file", json!({"operation":"read", "path":path})),
            ("B", "probe", json!({})),
            ("C", "probe", json!({})),
        ],
        true,
    );
    let policy = json!({"enabled":true, "tools":{"probe":{}, "file":{
        "read_paths":[dir.path()], "write_paths":[dir.path()], "operations":{"requires_approval":["read"]}}}});
    let agent = builder(
        &trace,
        &model,
        "probe, file",
        &format!("tool_security: {policy}\nhitl: {{}}\n"),
    )
    .approval_handler(Arc::new(HeldReview(trace.clone())))
    .build()
    .unwrap();
    let observe = async {
        trace.wait("waiting").await;
        trace.wait("B:end").await;
        trace.release.notify_one();
    };
    tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(biased; run(&agent, false), observe)
    })
    .await
    .unwrap();
    assert_eq!(
        *trace.events.lock(),
        [
            "waiting", "B:probe", "B:end", "approved", "C:probe", "C:end"
        ]
    );
    assert!(
        trace
            .records
            .lock()
            .iter()
            .any(|r| r.call_id == "read" && r.success && r.executed)
    );
}

// A real read-to-write approval must wait for the reader and cannot override an operation denial.
#[tokio::test]
async fn parallel_tools_file_approval_rechecks_operation() {
    for denied in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("batch.txt");
        std::fs::write(&path, "before").unwrap();
        let trace = Arc::new(Trace::default());
        let model = model(
            &[
                ("A", "probe", json!({"fixture_path":path})),
                ("B", "file", json!({"operation":"read", "path":path})),
            ],
            true,
        );
        let policy = json!({"enabled":true, "tools":{
            "probe":{},
            "file":{"read_paths":[dir.path()], "write_paths":[dir.path()], "require_confirmation":true,
                    "rate_limit":1, "operations":{"deny":if denied {vec!["write"]} else {vec![]}}}
        }});
        let approvals = trace.clone();
        let handler = CallbackHandler::new(move |_| {
            approvals.event("approved".into());
            ApprovalResult::Modified {
                changes: [
                    ("operation".into(), json!("write")),
                    ("content".into(), json!("after")),
                ]
                .into(),
            }
        });
        let config = format!("tool_security: {policy}\nhitl: {{}}\n");
        let agent = builder(&trace, &model, "probe, file", &config)
            .approval_handler(Arc::new(handler))
            .build()
            .unwrap();
        let observe = async {
            trace.wait("approved").await;
            assert_eq!(std::fs::read_to_string(&path).unwrap(), "before");
            trace.release.notify_one();
        };
        tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(biased; run(&agent, false), observe)
        })
        .await
        .unwrap();
        assert_eq!(*trace.events.lock(), ["A:probe", "approved", "A:end"]);
        let records = trace.records.lock();
        assert_eq!(records.len(), 2);
        let file = records.iter().find(|r| r.call_id == "B").unwrap();
        assert_eq!(file.arguments["operation"], "read");
        assert_eq!(file.executed_arguments["operation"], "write");
        assert_eq!(
            (file.executed, file.success),
            (!denied, !denied),
            "{:?}",
            file.policy
        );
        if denied {
            assert!(
                file.policy
                    .reason
                    .as_deref()
                    .unwrap()
                    .contains("Operation 'write' is blocked")
            );
        }
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            if denied { "before" } else { "after" }
        );
        assert_eq!(model.call_count(), 2);
    }
}

// The permission to overlap belongs to the actual operation, not the original model proposal.
#[tokio::test]
async fn parallel_tools_changed_operation() {
    for fallback in [false, true] {
        let trace = Arc::new(Trace::default());
        let name = if fallback { "fail" } else { "review" };
        let model = model(
            &[
                ("A", "probe", json!({})),
                ("B", name, json!({"write":false})),
            ],
            false,
        );
        let config = "hitl:\n  tools:\n    review: {require_approval: true}\nerror_recovery:\n  tools:\n    fail: {max_retries: 0, on_failure: {action: fallback, fallback_tool: exclusive}}\n";
        let evidence = trace.clone();
        let handler = CallbackHandler::new(move |_| {
            evidence.event("approved".into());
            ApprovalResult::Modified {
                changes: [("write".into(), json!(true))].into(),
            }
        });
        let agent = builder(&trace, &model, "probe, review, fail, exclusive", config)
            .approval_handler(Arc::new(handler))
            .build()
            .unwrap();
        let observe = async {
            trace
                .wait(if fallback { "B:end" } else { "approved" })
                .await;
            trace.release.notify_one();
        };
        tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(biased; run(&agent,false),observe)
        })
        .await
        .unwrap();
        let events = trace.events.lock();
        let pos = |s: &str| {
            events
                .iter()
                .position(|e| e == s)
                .unwrap_or_else(|| panic!("missing {s}: {events:?}"))
        };
        assert!(pos("A:end") < pos("B:write"), "{events:?}");
        assert_eq!(events.iter().filter(|e| *e == "B:write").count(), 1);
    }
}

// Unlike a pause in slot zero, this has both a committed prefix and a parked completed suffix.
#[tokio::test]
async fn output_slots_survive_a_middle_approval_without_repeating_the_prefix() {
    use ai_agents_runtime::autonomy::*;
    let trace = Arc::new(Trace::default());
    let model = model(
        &[
            ("first", "probe", json!({})),
            ("middle", "review", json!({})),
            ("last", "probe", json!({})),
        ],
        true,
    );
    let agent=Arc::new(builder(&trace,&model,"probe, review","tool_output: {enabled: true, preview: {max_batch_chars: 900}}\nhitl: {tools: {review: {require_approval: true}}}\n")
        .tool_output_host(ai_agents_runtime::OutputHost::memory("default",["probe"]))
        .hooks(Arc::new(ai_agents_hooks::NoopHooks)).build().unwrap());
    let store =
        Arc::new(ScopedTaskRunStore::in_memory(agent.info().id, None, "slots.v1".into()).unwrap());
    let config:AutonomyConfig=serde_yaml::from_str("enabled: true\nmax_turns: 3\nhitl: {on_approval_required: pause_run}\ncompletion: {response_contains: done}\n").unwrap();
    let runner = AutonomyRunner::try_new(
        agent,
        config,
        Default::default(),
        store.clone(),
        "slots.v1".into(),
    )
    .unwrap();
    let paused = runner.run("batch", None).await.unwrap();
    assert_eq!(paused.run.status, TaskRunStatus::Paused);
    let id = &paused.run.key.run_id;
    let snapshot = store.load(id).await.unwrap().unwrap();
    let payload: TaskCheckpointPayload = serde_json::from_value(snapshot.payload).unwrap();
    assert_eq!(payload.counters.tool_attempts, 2);
    let result = runner
        .resume(
            id,
            snapshot.revision,
            TaskResumeInput::Approval {
                request_id: payload.pending.unwrap().id,
                result: ApprovalResult::Approved,
            },
        )
        .await
        .unwrap();
    assert_eq!(result.run.status, TaskRunStatus::Completed);
    let events = trace.events.lock();
    for call in ["first:end", "middle:end", "last:end"] {
        assert_eq!(events.iter().filter(|event| *event == call).count(), 1);
    }
    let history = model.call_history();
    assert_eq!(history.len(), 2);
    let bodies: Vec<_> = history[1]
        .messages
        .iter()
        .filter(|m| m.role == ai_agents_core::Role::Function)
        .collect();
    assert_eq!(bodies.len(), 3);
    for (message, id) in bodies.iter().zip(["first", "middle", "last"]) {
        assert!(message.content.chars().count() <= 300);
        let value: Value = serde_json::from_str(&message.content).unwrap();
        assert_eq!(value["id"], id);
        if id != "middle" {
            assert_eq!(value["output"]["capture"], "unsupported");
        }
    }
}
