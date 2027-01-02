//! Real execution and pause boundaries; the command runner and providers only handle synthetic data.
use super::*;
use ai_agents_hitl::{ApprovalRequest, ApprovalResult, ApprovalTrigger, CallbackHandler};
use ai_agents_runtime::OutputHost;

const REVIEW: &str = "hitl:\n  tools:\n    search_output: {require_approval: true, approval_message: Review lookup}\n";
const QUERY: &str = "lookup-key";
const EXCERPT: &str = "middle-diagnostic";

fn task_runner(agent: RuntimeAgent, profile: &str) -> (AutonomyRunner, Arc<ScopedTaskRunStore>) {
    let identity = "private-lookup.v1";
    let store =
        Arc::new(ScopedTaskRunStore::in_memory(agent.info().id, None, identity.into()).unwrap());
    let config = serde_yaml::from_str(&format!(
        "enabled: true\nmax_turns: 3\non_limit: {{action: pause_run}}\ncompletion: {{response_contains: done}}\n{profile}"
    )).unwrap();
    let runner = AutonomyRunner::try_new(
        Arc::new(agent),
        config,
        Default::default(),
        store.clone(),
        identity.into(),
    )
    .unwrap();
    (runner, store)
}

// Check the acknowledged pause, not just the final journal after the batch has been retired.
async fn checkpoint(store: &ScopedTaskRunStore, run: &TaskRun) -> Value {
    let saved = store.load(&run.key.run_id).await.unwrap().unwrap();
    assert_eq!(saved.revision, run.revision);
    saved.payload
}

fn assert_private(payload: &Value) {
    let saved = payload.to_string();
    for marker in [QUERY, EXCERPT, "answer-from-range"] {
        assert!(
            !saved.contains(marker),
            "private lookup material in checkpoint: {marker}"
        );
    }
}

#[derive(Clone, Copy)]
enum Pause {
    Approval,
    ToolCapacity,
    ModelCapacity,
}

// Synchronous approval isolates a later tool admission refusal from parking the review itself.
async fn resume_lookup(pause: Pause) {
    let (review, profile) = match pause {
        Pause::Approval => (REVIEW, "hitl: {on_approval_required: pause_run}\n"),
        Pause::ToolCapacity => (REVIEW, "max_tool_calls: 1\n"),
        Pause::ModelCapacity => ("", "max_llm_calls: 2\n"),
    };
    let mut model = MockLLMProvider::new("lookup");
    model.set_response(
        json!({"id":"produce","tool":"command","arguments":{"argv":["fixture"]}}).to_string(),
    );
    let producer = Arc::new(CatalogCommand(0.into()));
    let reviews = Arc::new(AtomicUsize::new(0));
    let seen = reviews.clone();
    let handler = CallbackHandler::new(move |request: ApprovalRequest| {
        assert!(
            matches!(request.trigger, ApprovalTrigger::Tool {name, args} if name == "search_output" && args["query"] == QUERY)
        );
        seen.fetch_add(1, Ordering::SeqCst);
        ApprovalResult::Approved
    });
    let agent = AgentBuilder::from_yaml(&format!("{LOOKUP_YAML}{review}"))
        .unwrap()
        .llm(Arc::new(model.clone()))
        .auto_configure_features()
        .unwrap()
        .approval_handler(Arc::new(handler))
        .hooks(Arc::new(ReceiptScript(model.clone())))
        .tool_output_host(OutputHost::memory("default", ["command"]))
        .build()
        .unwrap();
    agent.set_command_runner(producer.clone());
    let (runner, store) = task_runner(agent, profile);
    let paused = runner.run("inspect", None).await.unwrap().run;
    let expected_reviews = usize::from(matches!(pause, Pause::ToolCapacity));
    assert_eq!(producer.0.load(Ordering::SeqCst), 1);
    assert_eq!(model.call_count(), 2);
    assert_eq!(reviews.load(Ordering::SeqCst), expected_reviews);
    assert_eq!(
        paused.counters.tool_attempts,
        if matches!(pause, Pause::ModelCapacity) {
            2
        } else {
            1
        }
    );
    assert_eq!(
        paused.status,
        TaskRunStatus::Paused,
        "stop: {:?}",
        paused.stop_reason
    );
    let pending = paused.pending.as_ref().unwrap();
    assert!(!pending.id.is_empty());
    assert_private(&checkpoint(&store, &paused).await);
    let id = &paused.key.run_id;
    let (revision, input) = match pause {
        Pause::Approval => {
            assert!(matches!(pending.kind, TaskPendingKind::Approval));
            let review = runner
                .task_interaction(id, paused.revision)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(review.request_id, pending.id);
            assert!(
                matches!(review.prompt, TaskHostPrompt::Approval{context,..} if context["query"]==QUERY && context["ref"].is_string())
            );
            (
                paused.revision,
                TaskResumeInput::Approval {
                    request_id: pending.id.clone(),
                    result: ApprovalResult::Approved,
                },
            )
        }
        Pause::ToolCapacity | Pause::ModelCapacity => {
            assert!(matches!(pending.kind, TaskPendingKind::Limit));
            let mut limits = paused.limits.clone();
            if matches!(pause, Pause::ToolCapacity) {
                limits.max_tool_calls = Some(2);
            } else {
                let search = &paused.evidence.tool_calls[1].record;
                assert!(
                    search.executed && search.success && search.canonical_id == "search_output"
                );
                limits.max_llm_calls = Some(3);
            }
            let revised = runner
                .revise_limits_paused(id, paused.revision, limits, "finish the pending operation")
                .await
                .unwrap();
            (revised.run.revision, TaskResumeInput::Continue)
        }
    };
    let done = runner.resume(id, revision, input).await.unwrap().run;
    assert_eq!(producer.0.load(Ordering::SeqCst), 1);
    assert_eq!(reviews.load(Ordering::SeqCst), expected_reviews);
    assert_eq!(done.counters.tool_attempts, 2);
    assert_eq!(done.counters.llm_attempts, 3);
    assert_eq!(done.evidence.tool_calls.len(), 2);
    let search = &done.evidence.tool_calls[1].record;
    assert!(search.executed && search.success && search.canonical_id == "search_output");
    assert_private(&checkpoint(&store, &done).await);
    let history = model.call_history();
    assert_eq!(history.len(), 3);
    for (i, request) in history.iter().enumerate() {
        let count: usize = request
            .messages
            .iter()
            .map(|m| m.content.matches(EXCERPT).count())
            .sum();
        assert_eq!(
            count,
            usize::from(i == 2),
            "wrong disclosure count at model request {i}"
        );
    }
    assert_eq!(done.status, TaskRunStatus::Completed);
}

// The same live decision must cross two different capacity boundaries without reauthorizing the original input.
#[tokio::test]
async fn modified_reader_reparks_before_execution_and_before_delivery() {
    let mut main = MockLLMProvider::new("repark");
    main.set_response(
        json!({"id":"produce","tool":"command","arguments":{"argv":["fixture"]}}).to_string(),
    );
    let producer = Arc::new(CatalogCommand(0.into()));
    let agent = AgentBuilder::from_yaml(&format!("{LOOKUP_YAML}{REVIEW}"))
        .unwrap()
        .llm(Arc::new(main.clone()))
        .auto_configure_features()
        .unwrap()
        .hooks(Arc::new(ReceiptScript(main.clone())))
        .tool_output_host(OutputHost::memory("default", ["command"]))
        .build()
        .unwrap();
    agent.set_command_runner(producer.clone());
    let (runner, store) = task_runner(
        agent,
        "hitl: {on_approval_required: pause_run}\nmax_tool_calls: 1\nmax_llm_calls: 2\n",
    );
    let first = runner.run("inspect", None).await.unwrap().run;
    let id = &first.key.run_id;
    let decision = TaskResumeInput::Approval {
        request_id: first.pending.as_ref().unwrap().id.clone(),
        result: ApprovalResult::modified(HashMap::from([("query".into(), json!(CHANGE))])),
    };
    let mut run = runner
        .resume(id, first.revision, decision.clone())
        .await
        .unwrap()
        .run;
    assert!(runner.resume(id, first.revision, decision).await.is_err());
    for attempts in [1, 2] {
        assert_eq!(run.status, TaskRunStatus::Paused, "{:?}", run.stop_reason);
        assert!(matches!(
            run.pending.as_ref().unwrap().kind,
            TaskPendingKind::Limit
        ));
        assert_eq!(run.counters.tool_attempts, attempts);
        assert_eq!(run.counters.llm_attempts, 2);
        assert_eq!(main.call_count(), 2);
        assert_private(&checkpoint(&store, &run).await);
        let mut limits = run.limits.clone();
        if attempts == 1 {
            limits.max_tool_calls = Some(2)
        } else {
            limits.max_llm_calls = Some(3)
        }
        let revised = runner
            .revise_limits_paused(id, run.revision, limits, "resume only this position")
            .await
            .unwrap();
        run = runner
            .resume(id, revised.run.revision, TaskResumeInput::Continue)
            .await
            .unwrap()
            .run;
    }
    assert_eq!(run.status, TaskRunStatus::Completed);
    assert_eq!(run.counters.tool_attempts, 2);
    assert_eq!(run.counters.llm_attempts, 3);
    assert_eq!(producer.0.load(Ordering::SeqCst), 1);
    let last = main.last_call().unwrap();
    assert!(last.messages.iter().any(|m| m.content.contains(CHANGE)));
    assert!(last.messages.iter().all(|m| !m.content.contains(EXCERPT)));
    assert_private(&checkpoint(&store, &run).await);
}

#[tokio::test]
async fn reader_approval_resumes_the_original_lookup() {
    resume_lookup(Pause::Approval).await;
}

// A revoked approval cannot expose even its prompt and must not claim the last cancellable revision.
#[tokio::test]
async fn revoked_reader_remains_cancellable_without_a_new_disclosure() {
    let mut model = MockLLMProvider::new("revocation");
    model.set_response(
        json!({"id":"produce","tool":"command","arguments":{"argv":["fixture"]}}).to_string(),
    );
    let host = OutputHost::memory("default", ["command"]);
    let producer = Arc::new(CatalogCommand(0.into()));
    let agent = AgentBuilder::from_yaml(&format!("{LOOKUP_YAML}{REVIEW}"))
        .unwrap()
        .llm(Arc::new(model.clone()))
        .auto_configure_features()
        .unwrap()
        .hooks(Arc::new(ReceiptScript(model.clone())))
        .tool_output_host(host.clone())
        .build()
        .unwrap();
    agent.set_command_runner(producer.clone());
    let (runner, store) = task_runner(agent, "hitl: {on_approval_required: pause_run}\n");
    let run = runner.run("inspect", None).await.unwrap().run;
    assert_eq!(run.status, TaskRunStatus::Paused);
    host.revoke();
    let id = &run.key.run_id;
    assert!(runner.task_interaction(id, run.revision).await.is_err());
    let input = TaskResumeInput::Approval {
        request_id: run.pending.as_ref().unwrap().id.clone(),
        result: ApprovalResult::Approved,
    };
    assert!(runner.resume(id, run.revision, input).await.is_err());
    assert_private(&checkpoint(&store, &run).await);
    let cancelled = runner.cancel_paused(id, run.revision).await.unwrap();
    assert_eq!(cancelled.run.status, TaskRunStatus::Cancelled);
    assert_eq!(cancelled.run.counters.tool_attempts, 1);
    assert_eq!(model.call_count(), 2);
    assert_eq!(producer.0.load(Ordering::SeqCst), 1);
    assert_private(&checkpoint(&store, &cancelled.run).await);
}

#[tokio::test]
async fn reader_tool_capacity_after_approval_keeps_the_review() {
    resume_lookup(Pause::ToolCapacity).await;
}

#[tokio::test]
async fn reader_model_capacity_before_dispatch_keeps_the_page() {
    resume_lookup(Pause::ModelCapacity).await;
}

// No entry is needed here: a route review happens before even an invalid private lookup may run.
async fn route_review(speculative: bool) {
    let route = if speculative {
        "when: ready\n          timing: parallel\n          requires_response: false"
    } else {
        "guard: 'true'"
    };
    let yaml = format!(
        "{LOOKUP_YAML}llm:\n  default: default\n  router: router\nruntime:\n  optimization:\n    enabled: {speculative}\n    speculative_state_transitions: {speculative}\n    max_speculative_llm_calls_per_turn: 2\n    max_parallel_runtime_tasks: 2\nhitl:\n  message_language: {{strategy: explicit, explicit: en}}\n  states:\n    ready: {{on_enter: require_approval, approval_message: Review state}}\nstates:\n  initial: active\n  states:\n    active:\n      transitions:\n        - to: ready\n          {route}\n    ready:\n      regenerate_on_enter: false\n"
    );
    let mut main = MockLLMProvider::new("main");
    let mut router = MockLLMProvider::new("router");
    router.set_response("1");
    main.set_responses(vec![json!({"id":"pending","tool":"search_output","arguments":{"ref":"private-nonexistent","stream":"stderr","query":QUERY}}).to_string(),"done".into()],false);
    let agent = AgentBuilder::from_yaml(&yaml)
        .unwrap()
        .llm_alias("default", Arc::new(main.clone()))
        .llm_alias("router", Arc::new(router.clone()))
        .auto_configure_features()
        .unwrap()
        .tool_output_host(OutputHost::memory("default", ["command"]))
        .build()
        .unwrap();
    let (runner, store) = task_runner(agent, "hitl: {on_approval_required: pause_run}\n");
    let run = runner.run("inspect", None).await.unwrap().run;
    assert_eq!(run.status, TaskRunStatus::Paused);
    assert_eq!(run.counters.tool_attempts, 0);
    assert_eq!(main.call_count(), 1);
    assert_eq!(router.call_count(), usize::from(speculative));
    let payload = checkpoint(&store, &run).await;
    let state = payload["adapters"]
        .as_array()
        .unwrap()
        .iter()
        .find(|a| a["id"] == "runtime.tool_batch")
        .unwrap();
    let position = state["state"]["interaction"].to_string();
    assert!(position.contains(if speculative {
        "speculative_selection"
    } else {
        "before_calls"
    }));
    assert_private(&payload);
    assert!(!position.contains("private-nonexistent"));
    let next = runner
        .resume(
            &run.key.run_id,
            run.revision,
            TaskResumeInput::Approval {
                request_id: run.pending.unwrap().id,
                result: ApprovalResult::Rejected { reason: None },
            },
        )
        .await
        .unwrap()
        .run;
    assert_eq!(next.counters.tool_attempts, 1);
    assert_eq!(main.call_count(), 2);
    assert_private(&checkpoint(&store, &next).await);
}

// The host advances its input generation on the reviewed effect, not on approval or on a lookup.
struct ReviewedChange {
    model: MockLLMProvider,
    lookup: bool,
    replay: bool,
    effects: AtomicUsize,
}

#[async_trait]
impl AgentHooks for ReviewedChange {
    fn task_providers(&self) -> Option<Vec<Arc<dyn ai_agents_core::LLMProvider>>> {
        Some(vec![])
    }

    async fn on_tool_execution_record(&self, record: &ToolExecutionRecord) {
        if record.canonical_id == "echo" {
            assert!(record.executed && record.success);
            self.effects.fetch_add(1, Ordering::SeqCst);
        } else if record.canonical_id == "command" {
            let mut model = self.model.clone();
            model.set_responses(vec![], false);
            if self.lookup {
                let reference = record.metadata["_retained_output"]["output_ref"]
                    .as_str()
                    .unwrap();
                model.add_response(native_decision(
                    "read_output",
                    json!({"ref":reference,"stream":"stderr","start_line":5002,"limit":1}),
                    self.replay,
                ));
            }
            model.add_response(native_decision(
                "echo",
                json!({"message":"reviewed"}),
                self.replay,
            ));
            model.add_response(LLMResponse::new("done", FinishReason::Stop));
        }
    }
}

// Each decision owns a distinct, complete exchange. The unsigned control uses its own provider from the start.
fn native_decision(name: &str, arguments: Value, replay: bool) -> LLMResponse {
    use ai_agents_core::{NativeCallBinding, NativeProviderState, NativeProviderTarget};
    let call = ToolCall {
        id: format!("call-{name}"),
        name: name.into(),
        arguments,
    };
    let mut response = LLMResponse::new("", FinishReason::ToolCall);
    if replay {
        let state = NativeProviderState::new(
            format!("exchange-{name}"), "openai", "responses",
            NativeProviderTarget::new("https://fixture.invalid/", "fixture").unwrap(),
            json!({"output":[{"type":"function_call","name":name,"call_id":call.id,"arguments":call.arguments.to_string()}]}),
            vec![NativeCallBinding::new(&call.id, 0).unwrap()],
        ).unwrap();
        response = response.with_provider_state(state).unwrap();
    }
    response.with_tool_calls(vec![call]).unwrap()
}

#[tokio::test]
async fn reviewed_change_after_lookup_preserves_batch_and_disclosure_boundaries() {
    use ai_agents_core::{LLMFeature, ToolChoice};
    for (lookup, replay, advance) in [
        (true, true, false),
        (false, true, true),
        (true, false, true),
        (true, true, true),
    ] {
        for stream in [false, true] {
            let mut model = MockLLMProvider::new("fixture");
            model.set_tool_choice(Some(ToolChoice::Auto));
            model.set_feature_support(LLMFeature::FunctionCalling, true);
            model.add_response(native_decision(
                "command",
                json!({"argv":["fixture"]}),
                replay,
            ));
            let script = Arc::new(ReviewedChange {
                model: model.clone(),
                lookup,
                replay,
                effects: 0.into(),
            });
            let source = script.clone();
            let host = OutputHost::memory("default", ["command"]).with_revision(move || {
                Some((advance && source.effects.load(Ordering::SeqCst) != 0).to_string())
            });
            let yaml = LOOKUP_YAML
                .replace("[command,", "[echo, command,")
                .replace("    read_output: {}", "    echo: {}\n    read_output: {}");
            let agent = AgentBuilder::from_yaml(&format!(
                "{yaml}hitl:\n  tools:\n    echo: {{require_approval: true}}\n"
            ))
            .unwrap()
            .llm(Arc::new(model.clone()))
            .auto_configure_features()
            .unwrap()
            .hooks(script.clone())
            .tool_output_host(host)
            .build()
            .unwrap();
            let producer = Arc::new(CatalogCommand(0.into()));
            agent.set_command_runner(producer.clone());
            let (runner, store) = task_runner(agent, "hitl: {on_approval_required: pause_run}\n");
            let paused = runner.run("inspect", None).await.unwrap().run;
            assert_eq!(paused.status, TaskRunStatus::Paused);
            let id = &paused.key.run_id;
            let request = paused.pending.as_ref().unwrap().id.clone();
            let input = TaskResumeInput::Approval {
                request_id: request.clone(),
                result: ApprovalResult::Approved,
            };
            assert_eq!(script.effects.load(Ordering::SeqCst), 0);
            assert_eq!(model.call_count(), 2 + usize::from(lookup));
            assert_eq!(
                model
                    .last_call()
                    .unwrap()
                    .messages
                    .iter()
                    .any(|m| m.content.contains("answer-from-range")),
                lookup
            );
            let result = if stream {
                let mut events = runner
                    .stream_operation(
                        TaskStreamOperation::Resume {
                            run_id: id.clone(),
                            revision: paused.revision,
                            input,
                        },
                        Default::default(),
                    )
                    .unwrap();
                while events.next_event().await.is_some() {}
                events.take_result().unwrap()
            } else {
                runner.resume(id, paused.revision, input).await
            };
            let saved = store.load(id).await.unwrap().unwrap();
            assert_private(&saved.payload);
            assert!(saved.payload["pending"].is_null());
            assert!(
                saved.payload["consumed_request_ids"]
                    .as_array()
                    .unwrap()
                    .contains(&json!(request))
            );
            assert_eq!(producer.0.load(Ordering::SeqCst), 1);
            assert_eq!(script.effects.load(Ordering::SeqCst), 1);
            if lookup && replay && advance {
                assert!(
                    matches!(&result, Err(ai_agents_core::AgentError::Config(reason)) if reason.contains("disclosure expired or revoked")),
                    "unexpected result: {result:?}"
                );
                assert_eq!(model.call_count(), 3);
            } else {
                assert_eq!(result.unwrap().run.status, TaskRunStatus::Completed);
                assert_eq!(model.call_count(), 3 + usize::from(lookup));
                assert!(
                    !model
                        .last_call()
                        .unwrap()
                        .messages
                        .iter()
                        .any(|m| m.content.contains("answer-from-range"))
                );
            }
        }
    }
}

// Both pages have completed when an intervening review parks. They belong to one logical batch, not the resume suffix.
#[tokio::test]
async fn mixed_private_pages_wait_for_an_ordered_batch_or_retire_on_rejection() {
    struct Mixed(MockLLMProvider);
    #[async_trait]
    impl AgentHooks for Mixed {
        fn task_providers(&self) -> Option<Vec<Arc<dyn ai_agents_core::LLMProvider>>> {
            Some(vec![])
        }
        async fn on_tool_execution_record(&self, record: &ToolExecutionRecord) {
            if record.canonical_id == "command" {
                let id = record.metadata["_retained_output"]["output_ref"]
                    .as_str()
                    .unwrap();
                self.0.clone().set_responses(vec![json!([
                    {"id":"search","tool":"search_output","arguments":{"ref":id,"stream":"stderr","query":QUERY}},
                    {"id":"review","tool":"echo","arguments":{"message":"reviewed"}},
                    {"id":"range","tool":"read_output","arguments":{"ref":id,"stream":"stderr","start_line":5002,"limit":1}}
                ]).to_string(),"done".into()],false);
            }
        }
    }
    for approved in [false, true] {
        let mut main = MockLLMProvider::new("mixed");
        main.set_response(
            json!({"id":"produce","tool":"command","arguments":{"argv":["fixture"]}}).to_string(),
        );
        let producer = Arc::new(CatalogCommand(0.into()));
        let yaml = LOOKUP_YAML
            .replace("[command,", "[echo, command,")
            .replace("    read_output: {}", "    echo: {}\n    read_output: {}")
            .replace(
                "tool_output: {enabled: true}",
                "tool_output: {enabled: true, preview: {max_batch_chars: 1800}}",
            );
        let agent = AgentBuilder::from_yaml(&format!(
            "{yaml}hitl:\n  tools:\n    echo: {{require_approval: true}}\n"
        ))
        .unwrap()
        .llm(Arc::new(main.clone()))
        .auto_configure_features()
        .unwrap()
        .hooks(Arc::new(Mixed(main.clone())))
        .tool_output_host(OutputHost::memory("default", ["command"]))
        .build()
        .unwrap();
        agent.set_command_runner(producer.clone());
        let (runner, store) = task_runner(agent, "hitl: {on_approval_required: pause_run}\n");
        let paused = runner.run("inspect", None).await.unwrap().run;
        assert_eq!(paused.status, TaskRunStatus::Paused);
        assert_eq!(paused.counters.tool_attempts, 3);
        assert_eq!(main.call_count(), 2);
        assert_private(&checkpoint(&store, &paused).await);
        let response = if approved {
            ApprovalResult::Approved
        } else {
            ApprovalResult::Rejected { reason: None }
        };
        let result = runner
            .resume(
                &paused.key.run_id,
                paused.revision,
                TaskResumeInput::Approval {
                    request_id: paused.pending.unwrap().id,
                    result: response,
                },
            )
            .await
            .unwrap()
            .run;
        assert_eq!(producer.0.load(Ordering::SeqCst), 1);
        assert_eq!(result.counters.tool_attempts, if approved { 4 } else { 3 });
        assert_private(&checkpoint(&store, &result).await);
        assert_eq!(main.call_count(), if approved { 3 } else { 2 });
        if approved {
            let last = main.last_call().unwrap();
            let excerpts = last
                .messages
                .iter()
                .filter(|m| m.content.contains(EXCERPT) || m.content.contains(CHANGE))
                .collect::<Vec<_>>();
            assert_eq!(excerpts.len(), 2);
            assert!(excerpts[0].content.contains(EXCERPT) && excerpts[1].content.contains(CHANGE));
            let size = last
                .messages
                .iter()
                .filter(|m| m.role == ai_agents_core::Role::Function)
                .skip(1)
                .chain(excerpts)
                .map(|m| m.content.chars().count())
                .sum::<usize>();
            assert!(size <= 1800);
            assert_eq!(result.status, TaskRunStatus::Completed);
        }
    }
}

#[tokio::test]
async fn reader_pending_transition_excludes_original_operands() {
    route_review(false).await;
}

#[tokio::test]
async fn reader_speculative_transition_excludes_private_draft() {
    route_review(true).await;
}

const CHANGE: &str = "answer-from-range";
const REJECTION: &str = "private-decline-note";

// Keep a real local review while varying only the secondary recipient of the original or modified input.
async fn direct_review(localize: bool, reject: bool) {
    use ai_agents_observability::{
        EventType, ExportConfig, ObservabilityConfig, ObservabilityManager, PrivacyConfig,
    };
    let dir = tempfile::tempdir().unwrap();
    let manager = ObservabilityManager::new(ObservabilityConfig {
        enabled: true,
        privacy: PrivacyConfig {
            include_tool_args: true,
            include_tool_outputs: true,
            max_text_chars: 4096,
            ..Default::default()
        },
        export: ExportConfig {
            path: dir.path().to_string_lossy().into_owned(),
            write_raw_events: true,
            ..Default::default()
        },
        ..Default::default()
    });
    let mut main = MockLLMProvider::new("main");
    main.set_response(
        json!({"id":"producer","tool":"command","arguments":{"argv":["fixture"]}}).to_string(),
    );
    let mut router = MockLLMProvider::new("router");
    router.set_response("Review lookup");
    let mut yaml = format!("{LOOKUP_YAML}{REVIEW}");
    if localize {
        yaml.push_str("  message_language:\n    strategy: llm_generate\n    llm_generate: {llm: router, include_context: true}\n");
    }
    let reviews = Arc::new(AtomicUsize::new(0));
    let count = reviews.clone();
    let handler = CallbackHandler::new(move |request: ApprovalRequest| {
        assert!(
            matches!(request.trigger,ApprovalTrigger::Tool { name, args } if name == "search_output" && args["query"] == QUERY && args["ref"].is_string())
        );
        count.fetch_add(1, Ordering::SeqCst);
        if reject {
            ApprovalResult::rejected_with_reason(REJECTION)
        } else {
            ApprovalResult::modified(HashMap::from([("query".into(), json!(CHANGE))]))
        }
    });
    let agent = AgentBuilder::from_yaml(&yaml)
        .unwrap()
        .llm_alias("default", Arc::new(main.clone()))
        .llm_alias("router", Arc::new(router.clone()))
        .auto_configure_features()
        .unwrap()
        .hooks(Arc::new(ReceiptScript(main.clone())))
        .approval_handler(Arc::new(handler))
        .observability(manager.clone())
        .tool_output_host(OutputHost::memory("default", ["command"]))
        .build()
        .unwrap();
    let producer = Arc::new(CatalogCommand(0.into()));
    agent.set_command_runner(producer.clone());
    let answer = agent.chat("inspect").await.unwrap();
    assert_eq!(producer.0.load(Ordering::SeqCst), 1);
    assert_eq!(reviews.load(Ordering::SeqCst), 1);
    assert_eq!(main.call_count(), if reject { 2 } else { 3 });
    let last = main.last_call().unwrap();
    assert_eq!(
        last.messages.iter().any(|m| m.content.contains(CHANGE)),
        !reject
    );
    assert!(!last.messages.iter().any(|m| m.content.contains(EXCERPT)));
    if localize {
        assert!(
            router
                .call_history()
                .iter()
                .flat_map(|r| &r.messages)
                .all(|m| !m.content.contains(QUERY) && !m.content.contains("\"ref\"")),
            "lookup arguments sent to localization model"
        );
    } else if reject {
        assert!(
            !answer.content.contains(REJECTION)
                && !serde_json::to_string(&agent.save_state().await.unwrap())
                    .unwrap()
                    .contains(REJECTION),
            "private review reason reached response or memory"
        );
    } else {
        let events = manager.raw_events();
        assert!(events.iter().any(
            |e| matches!(&e.event_type,EventType::HitlApproval {trigger} if trigger=="resolved")
        ));
        let observed = serde_json::to_string(&events).unwrap();
        assert!(
            !observed.contains(QUERY) && !observed.contains(CHANGE),
            "private operands in observation"
        );
        for path in manager.export().await.unwrap().paths {
            let data = std::fs::read_to_string(path).unwrap();
            assert!(!data.contains(QUERY) && !data.contains(CHANGE));
        }
    }
}

#[tokio::test]
async fn reader_localization_cannot_inherit_review_arguments() {
    direct_review(true, false).await;
}

#[tokio::test]
async fn reader_review_events_exclude_modified_and_original_arguments() {
    direct_review(false, false).await;
}

#[tokio::test]
async fn reader_rejection_does_not_publish_the_review_note() {
    direct_review(false, true).await;
}
