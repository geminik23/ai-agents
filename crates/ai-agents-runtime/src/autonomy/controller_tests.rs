#[path = "restoration_controller_tests.rs"]
mod restoration_tests;
use super::*;
use crate::{Agent, AgentBuilder};
use ai_agents_core::{Tool, ToolExecutionContext, ToolResult, ToolSafetyMetadata};
use async_trait::async_trait;
use serde_json::{Value, json};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

struct Validator {
    descriptor: AdapterDescriptor,
    mode: &'static str,
    callbacks: Arc<AtomicUsize>,
}
impl AutonomyValidator for Validator {
    fn descriptor(&self) -> &AdapterDescriptor {
        &self.descriptor
    }
    fn validate_config(&self, _: &Value) -> ai_agents_core::Result<()> {
        Ok(())
    }
    // A model batch exercises the same host callback boundary as tool and external observations.
    fn evaluate(&self, input: &ValidationInput<'_>) -> ai_agents_core::Result<ValidationDecision> {
        self.callbacks.fetch_add(1, Ordering::SeqCst);
        if (self.mode == "interpret"
            || (self.mode == "external_interpret"
                && input.previous.get("external_signal").is_some()))
            && input.observations.is_empty()
        {
            return Ok(ValidationDecision::NeedObservations {
                requests: ["first", "requirements", "last"]
                    .into_iter()
                    .map(|id| ValidationObservationRequest::Interpret {
                        id: id.into(),
                        config: serde_json::from_value(
                            json!({"criteria":["extract requirements"]}),
                        )
                        .unwrap(),
                        context: json!({}),
                        objective: "compare".into(),
                    })
                    .collect(),
                checkpoint: json!({}),
            });
        }
        if self.mode == "mutating_external" && input.observations.is_empty() {
            return Ok(ValidationDecision::NeedObservations {
                requests: vec![ValidationObservationRequest::Tool {
                    id: "mutation".into(),
                    tool: "mutate".into(),
                    arguments: json!({}),
                    host_binding: None,
                }],
                checkpoint: json!({}),
            });
        }
        if self.mode.contains("external")
            && (input.previous.get("external_signal").is_none()
                || (self.mode == "external_repeat"
                    && input.previous.get("external_signal") == Some(&json!(false))))
        {
            return Ok(ValidationDecision::AwaitExternal {
                binding: "ready".into(),
                checkpoint: json!({"retained":true}),
            });
        }
        if self.mode == "batch" && input.observations.is_empty() {
            return Ok(ValidationDecision::NeedObservations {
                requests: ["first", "second"]
                    .into_iter()
                    .map(|id| ValidationObservationRequest::Tool {
                        id: id.into(),
                        tool: "probe".into(),
                        arguments: json!({"value":id}),
                        host_binding: None,
                    })
                    .collect(),
                checkpoint: json!({}),
            });
        }
        if !self.mode.contains("external") && input.observations.is_empty() {
            return Ok(ValidationDecision::NeedObservations {
                requests: vec![ValidationObservationRequest::Tool {
                    id: "observe".into(),
                    tool: if self.mode.starts_with("fallback") {
                        "fail_probe"
                    } else if self.mode == "question" {
                        "ask_user"
                    } else {
                        "probe"
                    }
                    .into(),
                    arguments: if self.mode == "question" || self.mode == "fallback_question" {
                        json!({"question":"Select","options":["yes"],"allow_other":false})
                    } else {
                        json!({"value":1})
                    },
                    host_binding: if self.mode == "host" {
                        Some("fixed".into())
                    } else {
                        None
                    },
                }],
                checkpoint: json!({"retained":true}),
            });
        }
        let success = input.observations.values().all(|observation| !matches!(&observation.result, ObservationResult::Tool { record } if !record.success));
        Ok(ValidationDecision::Complete {
            outcome: if success {
                GateOutcome::Pass
            } else {
                GateOutcome::Fail
            },
            reason: "observed".into(),
            metrics: json!({}),
            evidence_refs: vec![],
        })
    }
}
struct Probe(Arc<AtomicUsize>);
#[async_trait]
impl Tool for Probe {
    fn id(&self) -> &str {
        "probe"
    }
    fn name(&self) -> &str {
        "probe"
    }
    fn description(&self) -> &str {
        "Count real observation invocations"
    }
    fn input_schema(&self) -> Value {
        json!({"type":"object"})
    }
    fn safety_metadata(&self) -> ToolSafetyMetadata {
        ToolSafetyMetadata {
            read_only: true,
            concurrency_safe: true,
            ..Default::default()
        }
    }
    async fn execute(&self, args: Value, _: ToolExecutionContext) -> ToolResult {
        self.0.fetch_add(1, Ordering::SeqCst);
        ToolResult::ok(args.to_string())
    }
}
struct FailProbe(Arc<AtomicUsize>);
#[async_trait]
impl Tool for FailProbe {
    fn id(&self) -> &str {
        "fail_probe"
    }
    fn name(&self) -> &str {
        "fail_probe"
    }
    fn description(&self) -> &str {
        "Count the failed original observation"
    }
    fn input_schema(&self) -> Value {
        json!({"type":"object"})
    }
    fn safety_metadata(&self) -> ToolSafetyMetadata {
        ToolSafetyMetadata {
            read_only: true,
            concurrency_safe: true,
            ..Default::default()
        }
    }
    async fn execute(&self, _: Value, _: ToolExecutionContext) -> ToolResult {
        self.0.fetch_add(1, Ordering::SeqCst);
        ToolResult::error("original observation failed")
    }
}

struct Mutation(Arc<AtomicUsize>);
#[async_trait]
impl Tool for Mutation {
    fn id(&self) -> &str {
        "mutate"
    }
    fn name(&self) -> &str {
        "mutate"
    }
    fn description(&self) -> &str {
        "Count a managed mutation"
    }
    fn input_schema(&self) -> Value {
        json!({"type":"object"})
    }
    fn safety_metadata(&self) -> ToolSafetyMetadata {
        ToolSafetyMetadata {
            read_only: false,
            ..Default::default()
        }
    }
    async fn execute(&self, _: Value, _: ToolExecutionContext) -> ToolResult {
        self.0.fetch_add(1, Ordering::SeqCst);
        ToolResult::ok("mutated")
    }
}
struct NoApproval;
#[async_trait]
impl ai_agents_hitl::ApprovalHandler for NoApproval {
    async fn request_approval(
        &self,
        _: ai_agents_hitl::ApprovalRequest,
    ) -> ai_agents_hitl::ApprovalResult {
        panic!("observation must park before polling the handler")
    }
}
pub(super) struct Fixture {
    pub(super) agent: Arc<crate::RuntimeAgent>,
    pub(super) runner: AutonomyRunner,
    pub(super) store: Arc<ScopedTaskRunStore>,
    pub(super) calls: Arc<AtomicUsize>,
    pub(super) callbacks: Arc<AtomicUsize>,
    pub(super) provider: Arc<super::runner_tests::RecordingProvider>,
    pub(super) config: AutonomyConfig,
}
// The real registry and executor run with exactly one model slot, so replay cannot accidentally pass.
pub(super) fn fixture(mode: &'static str) -> Fixture {
    fixture_configured(mode, |_| {})
}

// A well-formed prefix cannot complete a task or advance a managed observation batch.
#[tokio::test]
async fn validation_settlement_requires_complete_semantic_text() {
    use ai_agents_core::{FinishReason, LLMResponse, ToolCall};
    use ai_agents_llm::mock::MockLLMProvider;

    let mut mismatches = Vec::new();
    for interpret in [false, true] {
        let data = if interpret {
            "{}"
        } else {
            r#"{"overall_score":1.0}"#
        };
        for (variant, reply) in [
            ("stop", LLMResponse::new(data, FinishReason::Stop)),
            ("length", LLMResponse::new(data, FinishReason::Length)),
            (
                "filtered",
                LLMResponse::new(data, FinishReason::ContentFilter),
            ),
            ("tool", LLMResponse::new(data, FinishReason::ToolCall)),
            (
                "native",
                LLMResponse::new(data, FinishReason::Stop)
                    .with_tool_calls(vec![ToolCall {
                        id: "unexpected".into(),
                        name: "probe".into(),
                        arguments: json!({}),
                    }])
                    .unwrap(),
            ),
        ] {
            let mut provider = MockLLMProvider::new("semantic");
            provider.add_response(LLMResponse::new("done", FinishReason::Stop));
            provider.add_response(reply);
            let mut config = super::runner_tests::config(4);
            let mut ext = AutonomyExtensions::builtins();
            if interpret {
                ext.register_validator(Arc::new(Validator {
                    descriptor: AdapterDescriptor {
                        id: "host.observation".into(),
                        contract_version: 1,
                        needs_judge: true,
                        ..Default::default()
                    },
                    mode: "interpret",
                    callbacks: Arc::new(AtomicUsize::new(0)),
                }))
                .unwrap();
                config.defaults.validation = Some(
                    serde_yaml::from_str(
                        "checks: [{id: check, adapter: host.observation, config: {}}]",
                    )
                    .unwrap(),
                );
                config.defaults.completion = Some(CompletionGate::ValidatorPassed("check".into()));
                for _ in 0..2 {
                    provider.add_response(LLMResponse::new(data, FinishReason::Stop));
                }
            } else {
                config.defaults.completion =
                    Some(serde_yaml::from_str("judge: {criteria: [correct]}").unwrap());
            }
            let provider = Arc::new(provider);
            let agent = Arc::new(
                AgentBuilder::new()
                    .system_prompt("test")
                    .llm(provider.clone())
                    .autonomy_extensions(ext)
                    .build()
                    .unwrap(),
            );
            let store = Arc::new(
                ScopedTaskRunStore::in_memory(agent.info().id, None, "semantic.v1".into()).unwrap(),
            );
            let runner = AutonomyRunner::try_new(
                agent,
                config,
                Default::default(),
                store,
                "semantic.v1".into(),
            )
            .unwrap();
            let run = runner.run("compare", None).await.unwrap().run;
            let valid = variant == "stop";
            let expected = if valid {
                TaskRunStatus::Completed
            } else {
                TaskRunStatus::Failed
            };
            let calls = if valid && interpret { 4 } else { 2 };
            if run.status != expected
                || run.counters.llm_attempts != calls
                || provider.call_count() != calls as usize
                || run.counters.tool_attempts != 0
                || (!valid && run.stop_reason.as_deref() != Some("validation_invalid_result"))
            {
                mismatches.push((
                    interpret,
                    variant,
                    run.status,
                    run.stop_reason,
                    run.counters.llm_attempts,
                    provider.call_count(),
                ));
            }
        }
    }
    assert!(mismatches.is_empty(), "{mismatches:?}");
}

// Only a JSON object crosses the adapter boundary; its domain fields belong to the adapter.
#[tokio::test]
async fn validation_settlement_interpretation_shape() {
    for reply in ["{}", "[]", "not JSON"] {
        let f = fixture_replies("interpret", |_| {}, &["done", "{}", reply, "{}"]);
        let result = f.runner.run("compare", None).await.unwrap();
        let calls = if reply == "{}" { 4 } else { 3 };
        assert_eq!(result.run.counters.llm_attempts, calls);
        assert_eq!(f.provider.calls.load(Ordering::SeqCst), calls as usize);
        if reply == "{}" {
            assert_eq!(f.callbacks.load(Ordering::SeqCst), 2);
            assert_eq!(result.run.status, TaskRunStatus::Completed);
        } else {
            assert_eq!(f.callbacks.load(Ordering::SeqCst), 1);
            let saved = f.store.load(&result.run.key.run_id).await.unwrap().unwrap();
            let driver = saved.payload["adapters"]
                .as_array()
                .unwrap()
                .iter()
                .find_map(|a| a["state"].get("_task_validation_driver"))
                .unwrap();
            assert_eq!(driver["completed"].as_object().unwrap().len(), 1);
            assert_eq!(driver["completed"]["first"]["result"]["json"], "{}");
            assert_eq!(driver["failed_observation"], "requirements");
            assert_eq!(driver["pending_batch"], json!(["last"]));
            let decoded: ValidationDriverState = serde_json::from_value(driver.clone()).unwrap();
            assert!(decoded.failed_model_observation().is_err());
            assert!(decoded.validate_journal_successor(&decoded).is_err());
            assert_eq!(result.run.status, TaskRunStatus::Failed);
            assert_eq!(
                result.run.stop_reason.as_deref(),
                Some("validation_invalid_result")
            );
        }
    }
}

// Host evidence fixtures install frozen bindings before any runtime consumer captures the registry.
pub(super) fn fixture_configured(
    mode: &'static str,
    configure: impl FnOnce(&mut AutonomyExtensions),
) -> Fixture {
    fixture_replies(mode, configure, &["done", "ordinary"])
}

// Leave model routing and journal ownership in the production runner.
fn fixture_replies(
    mode: &'static str,
    configure: impl FnOnce(&mut AutonomyExtensions),
    replies: &[&str],
) -> Fixture {
    let calls = Arc::new(AtomicUsize::new(0));
    let callbacks = Arc::new(AtomicUsize::new(0));
    let mut extensions = AutonomyExtensions::builtins();
    extensions
        .register_validator(Arc::new(Validator {
            descriptor: AdapterDescriptor {
                id: "host.observation".into(),
                needs_judge: mode.ends_with("interpret"),
                contract_version: 1,
                tools: if mode == "mutating_external" {
                    vec!["mutate".into()]
                } else if mode.starts_with("external") {
                    vec![]
                } else {
                    vec![
                        if mode.starts_with("fallback") {
                            "fail_probe"
                        } else if mode == "question" {
                            "ask_user"
                        } else {
                            "probe"
                        }
                        .into(),
                    ]
                },
                conditions: if mode.contains("external") {
                    vec!["ready".into()]
                } else {
                    vec![]
                },
                ..Default::default()
            },
            mode,
            callbacks: callbacks.clone(),
        }))
        .unwrap();
    extensions
        .register_condition(HostConditionBinding {
            id: "ready".into(),
            version: 1,
            shape: ExternalSignalShape::Boolean,
        })
        .unwrap();
    if mode == "host" {
        extensions
            .register_host_validation(HostValidationBinding {
                id: "fixed".into(),
                validator: "host.observation".into(),
                version: 1,
                profile: None,
                scope: "task".into(),
                tool: "probe".into(),
                arguments: json!({"value":1}),
                require_approval: true,
            })
            .unwrap();
    }
    configure(&mut extensions);
    let provider = super::runner_tests::RecordingProvider::new(replies);
    let yaml = "name: Observation\nsystem_prompt: test\ntools: [probe, ask_user, mutate, fail_probe]\nerror_recovery:\n  tools:\n    fail_probe:\n      max_retries: 0\n      on_failure:\n        action: fallback\n        fallback_tool: probe\nhitl:\n  tools:\n    probe:\n      require_approval: true\n";
    // Opposite timeout results on the same probe distinguish mandatory host consent from configured HITL.
    let yaml = if mode == "host" {
        yaml.replace(
            "hitl:\n",
            "hitl:\n  default_timeout_seconds: 10\n  on_timeout: approve\n",
        )
    } else if mode == "fallback_question" {
        yaml.replace("fallback_tool: probe", "fallback_tool: ask_user")
    } else if mode == "external_tool_free" {
        yaml.replace("tools: [probe, ask_user, mutate, fail_probe]", "tools: []")
    } else {
        yaml.into()
    };
    let mut agent = AgentBuilder::from_yaml(&yaml)
        .unwrap()
        .llm(provider.clone())
        .auto_configure_features()
        .unwrap()
        .approval_handler(Arc::new(NoApproval))
        .autonomy_extensions(extensions)
        .tool(Arc::new(Probe(calls.clone())))
        .tool(Arc::new(FailProbe(calls.clone())))
        .tool(Arc::new(Mutation(calls.clone())))
        .build()
        .unwrap();
    if mode == "host" {
        agent = agent.with_declared_tool_ids(Some(vec![]));
    }
    let agent = Arc::new(agent);
    let store = Arc::new(
        ScopedTaskRunStore::in_memory(agent.info().id, None, "controller.v1".into()).unwrap(),
    );
    let mut config = super::runner_tests::config(if mode.ends_with("interpret") { 4 } else { 1 });
    config.defaults.max_tool_calls = Some(ai_agents_core::autonomy::AutonomyLimit::Finite(
        if mode == "batch" || mode.starts_with("fallback") {
            2
        } else {
            1
        },
    ));
    config.defaults.validation = Some(
        serde_yaml::from_str(
            if mode == "host" {
                "checks: [{id: check, adapter: host.observation, schedule: each_cycle, config: {host_binding: fixed}}]"
            } else {
                "checks: [{id: check, adapter: host.observation, schedule: each_cycle, config: {}}]"
            },
        )
        .unwrap(),
    );
    config.defaults.completion = Some(CompletionGate::ValidatorPassed("check".into()));
    config.defaults.hitl = Some(AutonomyHitlConfig {
        on_approval_required: Some(InteractionAction::PauseRun),
        on_user_question: Some(InteractionAction::PauseRun),
    });
    let runner = AutonomyRunner::try_new(
        agent.clone(),
        config.clone(),
        Default::default(),
        store.clone(),
        "controller.v1".into(),
    )
    .unwrap();
    Fixture {
        agent,
        runner,
        store,
        calls,
        callbacks,
        provider,
        config,
    }
}

#[tokio::test]
async fn controller_external_resume_preserves_turn_and_callback_positions() {
    let f = fixture("external");
    let paused = f.runner.run("objective", None).await.unwrap();
    assert_eq!(paused.run.status, TaskRunStatus::Paused);
    assert_eq!(f.callbacks.load(Ordering::SeqCst), 1);
    assert_eq!(f.provider.calls.load(Ordering::SeqCst), 1);
    let signal = ExternalSignal {
        request_id: paused.run.pending.as_ref().unwrap().id.clone(),
        event_id: "event".into(),
        target_revision: None,
        payload: json!(true),
    };
    let mut invalid = signal.clone();
    invalid.payload = json!("wrong shape");
    assert!(
        f.runner
            .resume(
                &paused.run.key.run_id,
                paused.run.revision,
                TaskResumeInput::ExternalSignal(invalid)
            )
            .await
            .is_err()
    );
    assert_eq!(
        f.store
            .load(&paused.run.key.run_id)
            .await
            .unwrap()
            .unwrap()
            .revision,
        paused.run.revision
    );
    let done = f
        .runner
        .resume(
            &paused.run.key.run_id,
            paused.run.revision,
            TaskResumeInput::ExternalSignal(signal.clone()),
        )
        .await
        .unwrap();
    assert_eq!(done.run.status, TaskRunStatus::Completed);
    assert_eq!(done.run.counters.turns, 1);
    assert_eq!(done.run.counters.llm_attempts, 1);
    assert_eq!(f.callbacks.load(Ordering::SeqCst), 2);
    assert!(
        f.runner
            .resume(
                &paused.run.key.run_id,
                paused.run.revision,
                TaskResumeInput::ExternalSignal(signal)
            )
            .await
            .is_err()
    );
    assert_eq!(f.agent.chat("follow-up").await.unwrap().content, "ordinary");
}

#[tokio::test]
async fn controller_observation_resume_preserves_actual_request_and_admission() {
    for mode in ["approval", "host", "question"] {
        let f = fixture(mode);
        let paused = f.runner.run("objective", None).await.unwrap();
        assert_eq!(
            paused.run.status,
            TaskRunStatus::Paused,
            "{:?}",
            paused.run.stop_reason
        );
        assert_eq!(f.calls.load(Ordering::SeqCst), 0);
        assert_eq!(f.callbacks.load(Ordering::SeqCst), 1);
        assert_eq!(paused.run.counters.tool_attempts, 0);
        let request_id = paused.run.pending.as_ref().unwrap().id.clone();
        let input = if mode == "question" {
            TaskResumeInput::UserAnswer {
                request_id,
                answer: json!({"answered":true,"selected":["yes"]}),
            }
        } else {
            TaskResumeInput::Approval {
                request_id,
                result: ai_agents_hitl::ApprovalResult::Approved,
            }
        };
        let result = f
            .runner
            .resume(&paused.run.key.run_id, paused.run.revision, input)
            .await;
        assert!(
            result.is_ok(),
            "mode={mode} error={:?} revision={}",
            result.as_ref().err(),
            f.store
                .load(&paused.run.key.run_id)
                .await
                .unwrap()
                .unwrap()
                .revision
        );
        let mut done = result.unwrap();
        if mode == "host" {
            assert_eq!(done.run.status, TaskRunStatus::Paused);
            assert_eq!(done.run.counters.tool_attempts, 0);
            assert_eq!(f.callbacks.load(Ordering::SeqCst), 1);
            assert_eq!(f.calls.load(Ordering::SeqCst), 0);
            done = f
                .runner
                .resume(
                    &done.run.key.run_id,
                    done.run.revision,
                    TaskResumeInput::Approval {
                        request_id: done.run.pending.as_ref().unwrap().id.clone(),
                        result: ai_agents_hitl::ApprovalResult::Approved,
                    },
                )
                .await
                .unwrap();
        }
        assert_eq!(
            done.run.status,
            TaskRunStatus::Completed,
            "mode={mode} {:?}",
            done.run.stop_reason
        );
        assert_eq!(done.run.counters.tool_attempts, 1);
        assert_eq!(done.run.counters.llm_attempts, 1);
        assert_eq!(done.run.counters.turns, 1);
        assert_eq!(f.callbacks.load(Ordering::SeqCst), 2);
        assert_eq!(f.provider.calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            f.calls.load(Ordering::SeqCst),
            usize::from(mode != "question")
        );
    }
}

#[tokio::test]
async fn controller_cancel_does_not_invoke_parked_work() {
    for mode in ["external", "approval", "host", "question"] {
        let f = fixture(mode);
        let paused = f.runner.run("objective", None).await.unwrap();
        assert_eq!(paused.run.status, TaskRunStatus::Paused);
        let cancelled = f
            .runner
            .cancel_paused(&paused.run.key.run_id, paused.run.revision)
            .await
            .unwrap();
        assert_eq!(cancelled.run.status, TaskRunStatus::Cancelled);
        assert_eq!(f.calls.load(Ordering::SeqCst), 0);
        assert_eq!(f.callbacks.load(Ordering::SeqCst), 1);
        assert_eq!(f.agent.chat("follow-up").await.unwrap().content, "ordinary");
    }
}

#[tokio::test]
async fn controller_fallback_observation_resumes_actual_hop_without_original_replay() {
    for mode in ["fallback", "fallback_question"] {
        let f = fixture(mode);
        let first = f.runner.run("objective", None).await.unwrap();
        assert_eq!(
            first.run.status,
            TaskRunStatus::Paused,
            "{:?}",
            first.run.stop_reason
        );
        assert_eq!(f.calls.load(Ordering::SeqCst), 1);
        assert_eq!(first.run.counters.tool_attempts, 1);
        assert_eq!(f.callbacks.load(Ordering::SeqCst), 1);
        let id = first.run.pending.as_ref().unwrap().id.clone();
        let input = if mode == "fallback" {
            TaskResumeInput::Approval {
                request_id: id,
                result: ai_agents_hitl::ApprovalResult::Approved,
            }
        } else {
            TaskResumeInput::UserAnswer {
                request_id: id,
                answer: json!({"answered":true,"selected":["yes"]}),
            }
        };
        let done = f
            .runner
            .resume(&first.run.key.run_id, first.run.revision, input)
            .await
            .unwrap();
        assert_eq!(
            done.run.status,
            TaskRunStatus::Completed,
            "{:?}",
            done.run.stop_reason
        );
        assert_eq!(
            f.calls.load(Ordering::SeqCst),
            if mode == "fallback" { 2 } else { 1 }
        );
        assert_eq!(done.run.counters.tool_attempts, 2);
        assert_eq!(done.run.counters.llm_attempts, 1);
        assert_eq!(done.run.counters.turns, 1);
        assert_eq!(f.callbacks.load(Ordering::SeqCst), 2);
    }
}

#[tokio::test]
async fn controller_batch_resumes_remaining_observations_without_callback_reentry() {
    let f = fixture("batch");
    let first = f.runner.run("objective", None).await.unwrap();
    let second = f
        .runner
        .resume(
            &first.run.key.run_id,
            first.run.revision,
            TaskResumeInput::Approval {
                request_id: first.run.pending.as_ref().unwrap().id.clone(),
                result: ai_agents_hitl::ApprovalResult::Approved,
            },
        )
        .await
        .unwrap();
    assert_eq!(second.run.status, TaskRunStatus::Paused);
    assert_eq!(f.calls.load(Ordering::SeqCst), 1);
    assert_eq!(f.callbacks.load(Ordering::SeqCst), 1);
    assert_eq!(second.run.counters.tool_attempts, 1);
    assert_ne!(
        first.run.pending.as_ref().unwrap().id,
        second.run.pending.as_ref().unwrap().id
    );
    assert!(
        f.runner
            .resume(
                &first.run.key.run_id,
                first.run.revision,
                TaskResumeInput::Approval {
                    request_id: first.run.pending.as_ref().unwrap().id.clone(),
                    result: ai_agents_hitl::ApprovalResult::Approved,
                }
            )
            .await
            .is_err()
    );
    let done = f
        .runner
        .resume(
            &second.run.key.run_id,
            second.run.revision,
            TaskResumeInput::Approval {
                request_id: second.run.pending.as_ref().unwrap().id.clone(),
                result: ai_agents_hitl::ApprovalResult::Approved,
            },
        )
        .await
        .unwrap();
    assert_eq!(done.run.status, TaskRunStatus::Completed);
    assert_eq!(f.calls.load(Ordering::SeqCst), 2);
    assert_eq!(f.callbacks.load(Ordering::SeqCst), 2);
    assert_eq!(f.provider.calls.load(Ordering::SeqCst), 1);
    assert_eq!(done.run.counters.tool_attempts, 2);
}

#[tokio::test]
async fn controller_signal_after_mutation_preserves_attempt_and_effect_identity() {
    let f = fixture("mutating_external");
    let paused = f.runner.run("objective", None).await.unwrap();
    assert_eq!(paused.run.status, TaskRunStatus::Paused);
    assert_eq!(f.calls.load(Ordering::SeqCst), 1);
    assert_eq!(f.callbacks.load(Ordering::SeqCst), 2);
    let done = f
        .runner
        .resume(
            &paused.run.key.run_id,
            paused.run.revision,
            TaskResumeInput::ExternalSignal(ExternalSignal {
                request_id: paused.run.pending.as_ref().unwrap().id.clone(),
                event_id: "event".into(),
                target_revision: None,
                payload: json!(true),
            }),
        )
        .await
        .unwrap();
    assert_eq!(done.run.status, TaskRunStatus::Completed);
    assert_eq!(f.calls.load(Ordering::SeqCst), 1);
    assert_eq!(f.callbacks.load(Ordering::SeqCst), 3);
    assert_eq!(done.run.counters.tool_attempts, 1);
    assert_eq!(done.run.counters.turns, 1);
}

#[tokio::test]
async fn controller_oversized_signal_rejects_before_claim_and_valid_signal_still_resumes() {
    let f = fixture("external");
    let paused = f.runner.run("objective", None).await.unwrap();
    assert!(
        f.runner
            .resume(
                &paused.run.key.run_id,
                paused.run.revision,
                TaskResumeInput::ExternalSignal(ExternalSignal {
                    request_id: paused.run.pending.as_ref().unwrap().id.clone(),
                    event_id: "x".repeat(70_000),
                    target_revision: None,
                    payload: json!(true),
                })
            )
            .await
            .is_err()
    );
    assert_eq!(
        f.store
            .load(&paused.run.key.run_id)
            .await
            .unwrap()
            .unwrap()
            .revision,
        paused.run.revision
    );
    assert_eq!(f.callbacks.load(Ordering::SeqCst), 1);
    let done = f
        .runner
        .resume(
            &paused.run.key.run_id,
            paused.run.revision,
            TaskResumeInput::ExternalSignal(ExternalSignal {
                request_id: paused.run.pending.as_ref().unwrap().id.clone(),
                event_id: "valid".into(),
                target_revision: None,
                payload: json!(true),
            }),
        )
        .await
        .unwrap();
    assert_eq!(done.run.status, TaskRunStatus::Completed);
}
