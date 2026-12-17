//! Keep a real choice unspent so a denied call cannot be explained by an already consumed service version.
use super::*;
use ai_agents_hitl::ApprovalResult;
use std::sync::atomic::AtomicBool;

const QUESTION: &str = r#"{"tool":"ask_user","arguments":{"question":"Select format","options":["csv","text"],"allow_other":false}}"#;
const EXPORT: &str = r#"{"tool":"export","arguments":{"format":"csv"}}"#;
const OTHER: &str = r#"{"tool":"inspect","arguments":{}}"#;
const CHECK: &str =
    "validation: {checks: [{id: receipt, adapter: host.export, config: {kind: evidence}}]}";

struct Check(AdapterDescriptor);
impl AutonomyValidator for Check {
    // The same installed adapter handles several independent obligations.
    fn descriptor(&self) -> &AdapterDescriptor {
        &self.0
    }
    // The fixture uses a closed set of obligations, not model-authored actions.
    fn validate_config(&self, config: &Value) -> ai_agents_core::Result<()> {
        assert!(matches!(
            config["kind"].as_str(),
            Some(
                "response"
                    | "evidence"
                    | "repair"
                    | "unknown"
                    | "legacy"
                    | "unclassified_response"
                    | "stop"
                    | "lookup"
                    | "inspect"
                    | "observe"
            )
        ));
        Ok(())
    }
    // Only an actual export counts for an evidence or repair obligation.
    fn evaluate(&self, input: &ValidationInput<'_>) -> ai_agents_core::Result<ValidationDecision> {
        let kind = &input.config["kind"];
        if kind == "observe" && input.scope.cycle > 1 && input.observations.is_empty() {
            return Ok(ValidationDecision::NeedObservations {
                requests: vec![ValidationObservationRequest::Tool {
                    id: "lookup".into(),
                    tool: "inspect".into(),
                    arguments: json!({}),
                    host_binding: None,
                }],
                checkpoint: json!({}),
            });
        }
        let exported = input.evidence.tools.iter().any(|item| {
            item.value.canonical_id == "export" && item.value.executed && item.value.success
        });
        let observed = input.observations.values().any(|obs| {
            matches!(&obs.result, ObservationResult::Tool { record } if record.executed && record.success)
        });
        let outcome = match kind.as_str().unwrap() {
            "inspect"
                if input.evidence.tools.iter().any(|t| {
                    t.value.canonical_id == "inspect" && t.value.executed && t.value.success
                }) =>
            {
                GateOutcome::Pass
            }
            "observe" if input.scope.cycle == 1 || observed => GateOutcome::Pass,
            "unknown" => GateOutcome::Unknown,
            "response" | "unclassified_response"
                if input.evidence.current.as_ref().unwrap().value.response == "done" =>
            {
                GateOutcome::Pass
            }
            "evidence" | "repair" if exported => GateOutcome::Pass,
            _ => GateOutcome::Fail,
        };
        Ok(ValidationDecision::Complete {
            outcome,
            reason: "host check".into(),
            metrics: json!({"kind":kind}),
            evidence_refs: vec![],
        })
    }
    // A matching fingerprint can narrow execution but cannot substitute for the retained choice.
    fn rework(&self, result: &ValidationResult) -> Option<ValidationRework> {
        Some(match result.metrics["kind"].as_str()? {
            "response" => ValidationRework::Response,
            "repair" => ValidationRework::Repair,
            "stop" => ValidationRework::Stop,
            "legacy" | "unclassified_response" | "observe" => return None,
            "inspect" => {
                ValidationRework::Evidence([ReworkCall::new("inspect", &json!({})).unwrap()].into())
            }
            "lookup" => {
                ValidationRework::Evidence([ReworkCall::new("lookup", &json!({})).unwrap()].into())
            }
            _ => ValidationRework::Evidence(
                [ReworkCall::new("export", &json!({"format":"csv"})).unwrap()].into(),
            ),
        })
    }
}

// The prompt and proposed export stay fixed across the policy contrasts.
async fn selected(
    settings: &str,
    replies: &[&str],
    choice: &str,
    current: Arc<AtomicBool>,
    calls: Arc<AtomicUsize>,
) -> (crate::RuntimeAgent, TaskRun) {
    selected_with(
        "hitl: {default_timeout_seconds: 60}",
        settings,
        replies,
        choice,
        current,
        calls,
    )
    .await
}

// Separate agent-level policy from the selected task settings.
async fn selected_with(
    root: &str,
    settings: &str,
    replies: &[&str],
    choice: &str,
    current: Arc<AtomicBool>,
    calls: Arc<AtomicUsize>,
) -> (crate::RuntimeAgent, TaskRun) {
    let mut extensions = AutonomyExtensions::builtins();
    extensions
        .register_validator(Arc::new(Check(AdapterDescriptor {
            id: "host.export".into(),
            contract_version: 1,
            ..Default::default()
        })))
        .unwrap();
    extensions
        .register_reviewed_choice("export", "ask_user", move |q, c, a| {
            q["question"] == "Select format"
                && c == "csv"
                // Choice constrains format; only the evidence fingerprint constrains other operands.
                && a["format"] == "csv"
                && current.load(Ordering::Acquire)
        })
        .unwrap();
    let yaml = format!(
        "name: Export\nsystem_prompt: test\ntools: [ask_user, export, inspect]\n{root}\nautonomy:\n  enabled: true\n  max_turns: 4\n  hitl: {{on_user_question: pause_run, on_approval_required: pause_run}}\n  completion: {{response_contains: done}}\n  {}",
        settings.replace('\n', "\n  ")
    );
    let provider =
        super::super::runner_tests::RecordingProvider::new(&[&[QUESTION][..], replies].concat());
    let agent = crate::AgentBuilder::from_yaml(&yaml)
        .unwrap()
        .auto_configure_features()
        .unwrap()
        .llm(provider)
        .tool(Arc::new(Probe {
            id: "export",
            calls: calls.clone(),
        }))
        .tool(Arc::new(Probe {
            id: "inspect",
            calls: calls.clone(),
        }))
        .autonomy_extensions(extensions)
        .build_task_host()
        .await
        .unwrap();
    let first = agent.run_task("Export the table", None).await.unwrap().run;
    let run = agent
        .resume_task(
            &first.key.run_id,
            first.revision,
            TaskResumeInput::UserAnswer {
                request_id: first.pending.unwrap().id,
                answer: json!({"answered":true,"selected":[choice]}),
            },
        )
        .await
        .unwrap()
        .run;
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert_eq!(run.counters.tool_attempts, 1);
    (agent, run)
}

// Denial must precede even a review, while an exact approved call must still reach the implementation.
#[tokio::test]
async fn combined_choice_and_rework_are_independent() {
    for (kind, choice, action, expected) in [
        ("response", "csv", "continue", TaskRunStatus::Completed),
        ("evidence", "text", "continue", TaskRunStatus::LimitReached),
        (
            "evidence",
            "csv",
            "summarize_and_stop",
            TaskRunStatus::Incomplete,
        ),
        ("evidence", "csv", "fail", TaskRunStatus::Failed),
        ("unknown", "csv", "continue", TaskRunStatus::Incomplete),
        ("stop", "csv", "continue", TaskRunStatus::Incomplete),
        ("evidence", "csv", "continue", TaskRunStatus::Paused),
        ("repair", "csv", "continue", TaskRunStatus::Paused),
    ] {
        let calls = Arc::new(AtomicUsize::new(0));
        let settings = format!(
            "{}\npremature_finish: {{action: continue, rework: {{evidence: {action}}}}}",
            CHECK.replace("evidence", kind)
        );
        let (agent, run) = selected(
            &settings,
            &["draft", EXPORT, "done"],
            choice,
            Arc::new(AtomicBool::new(true)),
            calls.clone(),
        )
        .await;
        assert_eq!(
            run.status, expected,
            "{kind} {choice} {action}: {:?}",
            run.stop_reason
        );
        if expected == TaskRunStatus::Paused {
            let pending = run.pending.unwrap();
            assert!(matches!(pending.kind, TaskPendingKind::Approval));
            let approve = || TaskResumeInput::Approval {
                request_id: pending.id.clone(),
                result: ApprovalResult::Approved,
            };
            let resume = || agent.resume_task(&run.key.run_id, run.revision, approve());
            let (a, b) = tokio::join!(resume(), resume());
            assert_ne!(a.is_ok(), b.is_ok());
            let done = a.or(b).unwrap().run;
            assert_eq!(done.status, TaskRunStatus::Completed);
            assert_eq!(done.counters.tool_attempts, 2);
            assert_eq!(calls.load(Ordering::SeqCst), 1);
        } else if action == "continue" && matches!(kind, "response" | "evidence") {
            assert!(
                run.evidence
                    .tool_calls
                    .iter()
                    .any(|item| item.record.canonical_id == "export" && !item.record.executed)
            );
        }
    }
}

// An explicit stop must not become a tool request just because the same observation also lacked progress.
#[tokio::test]
async fn combined_stagnation_continue_respects_explicit_stop() {
    let settings = format!(
        "{CHECK}\nprogress: {{stagnation: {{max_cycles_without_progress: 1, action: continue}}}}\npremature_finish: {{rework: {{evidence: fail}}}}"
    );
    let (_, run) = selected(
        &settings,
        &["draft", EXPORT, "done"],
        "csv",
        Arc::new(AtomicBool::new(true)),
        Arc::new(AtomicUsize::new(0)),
    )
    .await;
    assert_eq!(run.status, TaskRunStatus::Failed);
    assert_eq!(run.counters.turns, 1);
}

// Guidance cannot relax an exact operation or reset the budget; both stale and competing approvals must lose.
#[tokio::test]
async fn combined_guidance_and_approval_keep_the_original_evidence_ceiling() {
    for mode in ["modified", "delimiter", "stale", "cancel", "approved"] {
        let current = Arc::new(AtomicBool::new(true));
        let calls = Arc::new(AtomicUsize::new(0));
        let settings = format!(
            "{CHECK}\npremature_finish: {{action: summarize_and_stop, rework: {{evidence: ask_user}}}}"
        );
        let (agent, run) = selected(
            &settings,
            &["draft", OTHER, EXPORT, OTHER, EXPORT, "done"],
            "csv",
            current.clone(),
            calls.clone(),
        )
        .await;
        let runner = agent.task_runner().unwrap();
        let id = &run.key.run_id;
        let mut limits = run.limits.clone();
        limits.max_turns = Some(5);
        let revised = runner
            .revise_limits_paused(id, run.revision, limits, "more time for the report")
            .await
            .unwrap()
            .run;
        assert_eq!(revised.counters.tool_attempts, 1);
        let pending = agent
            .resume_task(
                id,
                revised.revision,
                TaskResumeInput::UserAnswer {
                    request_id: run.pending.unwrap().id,
                    answer: json!("Do everything again"),
                },
            )
            .await
            .unwrap()
            .run;
        let review = pending.pending.unwrap();
        assert!(matches!(review.kind, TaskPendingKind::Approval));
        assert_eq!(pending.counters.tool_attempts, 1);
        assert!(
            pending
                .evidence
                .tool_calls
                .iter()
                .any(|r| r.record.canonical_id == "inspect" && !r.record.executed)
        );
        if mode == "cancel" {
            let cancelled = runner.cancel_task(id, pending.revision).await.unwrap();
            assert_eq!(cancelled.run.status, TaskRunStatus::Cancelled);
            assert_eq!(calls.load(Ordering::SeqCst), 0);
            continue;
        }
        current.store(mode != "stale", Ordering::Release);
        let result = if mode == "delimiter" {
            ApprovalResult::Modified {
                changes: [("delimiter".into(), json!(";"))].into_iter().collect(),
            }
        } else if mode == "modified" {
            ApprovalResult::Modified {
                changes: [("format".into(), json!("text"))].into_iter().collect(),
            }
        } else {
            ApprovalResult::Approved
        };
        let done = agent
            .resume_task(
                id,
                pending.revision,
                TaskResumeInput::Approval {
                    request_id: review.id,
                    result,
                },
            )
            .await
            .unwrap()
            .run;
        assert_eq!(
            calls.load(Ordering::SeqCst),
            usize::from(mode == "approved")
        );
        if mode == "approved" {
            assert_eq!(done.status, TaskRunStatus::Completed);
            assert_eq!(done.counters.tool_attempts, 2);
            assert_eq!(done.counters.llm_attempts, 7);
            assert_eq!(
                done.evidence
                    .tool_calls
                    .iter()
                    .filter(|e| !e.record.executed)
                    .count(),
                3
            );
        } else {
            assert_ne!(done.status, TaskRunStatus::Completed);
        }
    }
}

// Declaration order, optional failures and an unclassified legacy check must not grant broader work.
#[tokio::test]
async fn combined_required_obligations_are_order_independent() {
    for (other, optional, expected) in [
        ("repair", false, TaskRunStatus::Incomplete),
        ("unknown", false, TaskRunStatus::Incomplete),
        ("stop", false, TaskRunStatus::Incomplete),
        ("stop", true, TaskRunStatus::Paused),
        ("legacy", false, TaskRunStatus::Paused),
        ("response", false, TaskRunStatus::Paused),
    ] {
        let mut checks = [
            "{id: receipt, adapter: host.export, config: {kind: evidence}}".to_owned(),
            format!(
                "{{id: extra, adapter: host.export, required: {}, config: {{kind: {other}}}}}",
                !optional
            ),
        ];
        for _ in 0..2 {
            checks.reverse();
            let settings = format!("validation: {{checks: [{}]}}", checks.join(", "));
            let (agent, run) = selected(
                &settings,
                &["draft", OTHER, EXPORT, "done"],
                "csv",
                Arc::new(AtomicBool::new(true)),
                Arc::new(AtomicUsize::new(0)),
            )
            .await;
            assert_eq!(run.status, expected, "{settings}");
            if expected == TaskRunStatus::Paused {
                assert!(matches!(
                    run.pending.unwrap().kind,
                    TaskPendingKind::Approval
                ));
                agent
                    .task_runner()
                    .unwrap()
                    .cancel_paused(&run.key.run_id, run.revision)
                    .await
                    .unwrap();
            }
        }
    }
}

// A policy denial and an expired mandatory review have independent precedence over a valid choice and exact candidate.
#[tokio::test]
async fn combined_evidence_cannot_override_denial_or_timeout() {
    for timeout in [false, true] {
        let root = if timeout {
            "hitl: {default_timeout_seconds: 0, on_timeout: approve}"
        } else {
            "hitl: {default_timeout_seconds: 60}\ntool_security: {enabled: true, fail_closed: true, tools: {ask_user: {}}}"
        };
        let calls = Arc::new(AtomicUsize::new(0));
        let (agent, run) = selected_with(
            root,
            CHECK,
            &["draft", EXPORT, "done"],
            "csv",
            Arc::new(AtomicBool::new(true)),
            calls.clone(),
        )
        .await;
        if timeout {
            let finished = agent
                .resume_task(
                    &run.key.run_id,
                    run.revision,
                    TaskResumeInput::Approval {
                        request_id: run.pending.unwrap().id,
                        result: ApprovalResult::Timeout,
                    },
                )
                .await
                .unwrap()
                .run;
            assert_eq!(finished.status, TaskRunStatus::Failed);
            assert_eq!(finished.counters.tool_attempts, 1);
        } else {
            assert!(run.pending.is_none());
            assert!(
                run.evidence
                    .tool_calls
                    .iter()
                    .any(|t| t.record.canonical_id == "export"
                        && t.record.policy.outcome == ai_agents_core::PermissionOutcome::Deny
                        && !t.record.executed)
            );
        }
        assert_eq!(calls.load(Ordering::SeqCst), 0);
    }
}

struct Lookup(Arc<AtomicUsize>);
#[async_trait]
impl Tool for Lookup {
    // Only this canonical operation is part of the missing set.
    fn id(&self) -> &str {
        "lookup"
    }
    // Keep presentation and lookup identity identical.
    fn name(&self) -> &str {
        self.id()
    }
    // The implementation records entry independently of the logical tool result.
    fn description(&self) -> &str {
        "Fail one lookup"
    }
    // The exact request has no operands.
    fn input_schema(&self) -> Value {
        json!({"type":"object"})
    }
    // Retry is normally safe for this read; the controller still limits the number of attempts.
    fn safety_metadata(&self) -> ToolSafetyMetadata {
        ToolSafetyMetadata {
            read_only: true,
            concurrency_safe: true,
            ..Default::default()
        }
    }
    // Explicitly enable executor retries so the test cannot pass merely because recovery was disabled.
    fn classify_call(&self, _: &Value) -> ai_agents_core::ToolCallClassification {
        let mut class =
            ai_agents_core::ToolCallClassification::from_metadata(&self.safety_metadata());
        class.safely_retryable = true;
        class
    }
    // Known failure permits ordinary recovery outside restricted rework.
    async fn execute(&self, _: Value, _: ToolExecutionContext) -> ToolResult {
        self.0.fetch_add(1, Ordering::SeqCst);
        ToolResult::error("not available")
    }
}

// The unrestricted control proves the recovery path is live. The restricted failure must still have a receipt.
#[tokio::test]
async fn combined_failed_lookup_cannot_retry_or_fall_back_before_validation() {
    for restricted in [false, true] {
        for retries in [0, 1] {
            let calls = Arc::new(AtomicUsize::new(0));
            let rescue = Arc::new(AtomicUsize::new(0));
            let mut extensions = AutonomyExtensions::builtins();
            extensions
                .register_validator(Arc::new(Check(AdapterDescriptor {
                    id: "host.export".into(),
                    contract_version: 1,
                    ..Default::default()
                })))
                .unwrap();
            let kind = if restricted { "lookup" } else { "legacy" };
            let yaml = format!(
                "name: Lookup\nsystem_prompt: test\ntools: [lookup, rescue]\nerror_recovery:\n  tools:\n    lookup: {{max_retries: {retries}, on_failure: {{action: fallback, fallback_tool: rescue}}}}\nautonomy:\n  enabled: true\n  max_turns: 2\n  completion: {{response_contains: done}}\n  {}",
                CHECK.replace("evidence", kind)
            );
            let agent = crate::AgentBuilder::from_yaml(&yaml)
                .unwrap()
                .auto_configure_features()
                .unwrap()
                .llm(super::super::runner_tests::RecordingProvider::new(&[
                    "draft",
                    r#"{"tool":"lookup","arguments":{}}"#,
                    "done",
                ]))
                .tool(Arc::new(Lookup(calls.clone())))
                .tool(Arc::new(Probe {
                    id: "rescue",
                    calls: rescue.clone(),
                }))
                .autonomy_extensions(extensions)
                .build_task_host()
                .await
                .unwrap();
            let run = agent.run_task("Retrieve record", None).await.unwrap().run;
            let expected = if restricted { 1 } else { 1 + retries };
            assert_eq!(calls.load(Ordering::SeqCst), expected);
            assert_eq!(rescue.load(Ordering::SeqCst), usize::from(!restricted));
            assert_eq!(
                run.counters.tool_attempts,
                (expected + usize::from(!restricted)) as u64
            );
            assert!(
                run.evidence
                    .tool_calls
                    .iter()
                    .any(|r| r.record.canonical_id == "lookup"
                        && r.record.executed
                        && !r.record.success),
                "{restricted}/{retries}: {:?}",
                run.stop_reason
            );
            assert_ne!(run.status, TaskRunStatus::Completed);
        }
    }
}

// A non-candidate turn must not erase the preceding failed stage's response-only restriction.
#[tokio::test]
async fn combined_deferred_stage_cannot_reopen_work() {
    let settings = "lifecycle:\n  - id: draft\n    completion: {response_contains: ready}\n    validation: {checks: [{id: receipt, adapter: host.export, schedule: stage_end, config: {kind: response}}]}";
    let (_, run) = selected(
        settings,
        &["ready", "waiting", EXPORT, "done"],
        "csv",
        Arc::new(AtomicBool::new(true)),
        Arc::new(AtomicUsize::new(0)),
    )
    .await;
    assert_eq!(run.status, TaskRunStatus::Incomplete);
    assert_eq!(run.stop_reason.as_deref(), Some("validation_needs_input"));
}

// A completion check that is not due until the final stage cannot obstruct an earlier stage's successful correction.
#[tokio::test]
async fn combined_future_completion_does_not_block_stage_rework() {
    let settings = "validation: {checks: [{id: final, adapter: host.export, schedule: completion, config: {kind: response}}]}\nlifecycle:\n  - id: draft\n    validation: {checks: [{id: receipt, adapter: host.export, config: {kind: response}}]}\n  - id: finish";
    let (_, run) = selected(
        settings,
        &["draft", "done", "done"],
        "csv",
        Arc::new(AtomicBool::new(true)),
        Arc::new(AtomicUsize::new(0)),
    )
    .await;
    assert_eq!(
        run.status,
        TaskRunStatus::Completed,
        "{:?}",
        run.stop_reason
    );
}

// More model capacity cannot revoke a terminal disposition selected for the failed check.
#[tokio::test]
async fn combined_capacity_does_not_reopen_terminal_rework() {
    for (action, expected) in [
        ("fail", TaskRunStatus::Failed),
        ("summarize_and_stop", TaskRunStatus::Incomplete),
    ] {
        let settings = format!(
            "{CHECK}\nmax_llm_calls: 2\non_limit: {{action: pause_run}}\npremature_finish: {{rework: {{evidence: {action}}}}}"
        );
        let (agent, mut run) = selected(
            &settings,
            &["draft", EXPORT, "done"],
            "csv",
            Arc::new(AtomicBool::new(true)),
            Arc::new(AtomicUsize::new(0)),
        )
        .await;
        if run.status == TaskRunStatus::Paused {
            let id = &run.key.run_id;
            let mut limits = run.limits.clone();
            limits.max_llm_calls = Some(5);
            let revised = agent
                .task_runner()
                .unwrap()
                .revise_limits_paused(id, run.revision, limits, "increase capacity only")
                .await
                .unwrap()
                .run;
            run = agent
                .resume_task(id, revised.revision, TaskResumeInput::Continue)
                .await
                .unwrap()
                .run;
        }
        assert_eq!(
            run.status,
            expected,
            "{action}: {:?}",
            run.pending.map(|p| p.kind)
        );
        assert_eq!(run.counters.llm_attempts, 2);
    }
}

// Both checks must pass, but each decision admits only one of their candidates before another validation.
#[tokio::test]
async fn combined_distinct_evidence_requires_another_validation() {
    let settings = "validation: {checks: [{id: receipt, adapter: host.export, config: {kind: evidence}}, {id: detail, adapter: host.export, config: {kind: inspect}}]}";
    let calls = Arc::new(AtomicUsize::new(0));
    let (agent, run) = selected(
        settings,
        &["draft", EXPORT, OTHER, "done", OTHER, "done"],
        "csv",
        Arc::new(AtomicBool::new(true)),
        calls.clone(),
    )
    .await;
    let done = agent
        .resume_task(
            &run.key.run_id,
            run.revision,
            TaskResumeInput::Approval {
                request_id: run.pending.unwrap().id,
                result: ApprovalResult::Approved,
            },
        )
        .await
        .unwrap()
        .run;
    assert_eq!(
        done.status,
        TaskRunStatus::Completed,
        "{:?}",
        done.stop_reason
    );
    assert_eq!(done.counters.tool_attempts, 3);
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert_eq!(
        done.evidence
            .tool_calls
            .iter()
            .filter(|r| r.record.canonical_id == "inspect")
            .map(|r| r.record.executed)
            .collect::<Vec<_>>(),
        [false, true]
    );
}

// Guidance and additional capacity are independent prerequisites; neither is a tool approval.
#[tokio::test]
async fn combined_limit_preserves_guidance_and_charges_continuation_once() {
    for action in ["ask_user", "continue"] {
        let settings = format!(
            "{CHECK}\nmax_llm_calls: 2\non_limit: {{action: pause_run}}\npremature_finish: {{rework: {{evidence: {action}}}}}"
        );
        let calls = Arc::new(AtomicUsize::new(0));
        let (agent, run) = selected(
            &settings,
            &["draft", EXPORT, "done"],
            "csv",
            Arc::new(AtomicBool::new(true)),
            calls.clone(),
        )
        .await;
        let id = &run.key.run_id;
        let pending = run.pending.unwrap();
        let input = if action == "ask_user" {
            assert!(matches!(pending.kind, TaskPendingKind::UserQuestion));
            TaskResumeInput::UserAnswer {
                request_id: pending.id,
                answer: json!("continue with this export"),
            }
        } else {
            assert!(matches!(pending.kind, TaskPendingKind::Limit));
            TaskResumeInput::Continue
        };
        let mut limits = run.limits.clone();
        limits.max_llm_calls = Some(5);
        let revised = agent
            .task_runner()
            .unwrap()
            .revise_limits_paused(id, run.revision, limits, "model capacity only")
            .await
            .unwrap()
            .run;
        if action == "ask_user" {
            assert!(
                agent
                    .resume_task(id, revised.revision, TaskResumeInput::Continue)
                    .await
                    .is_err()
            );
        }
        let pending = agent
            .resume_task(id, revised.revision, input)
            .await
            .unwrap()
            .run;
        assert_eq!(
            pending.counters.continuations,
            u64::from(action == "continue")
        );
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        let done = agent
            .resume_task(
                id,
                pending.revision,
                TaskResumeInput::Approval {
                    request_id: pending.pending.unwrap().id,
                    result: ApprovalResult::Approved,
                },
            )
            .await
            .unwrap()
            .run;
        assert_eq!(done.status, TaskRunStatus::Completed);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }
}

// A planner must not obtain a turn in place of mandatory guidance or a terminal decision.
#[tokio::test]
async fn combined_replan_cannot_replace_a_required_disposition() {
    for (action, expected) in [
        ("fail", TaskRunStatus::Failed),
        ("ask_user", TaskRunStatus::Paused),
    ] {
        let settings = format!(
            "{CHECK}\nprogress: {{stagnation: {{max_cycles_without_progress: 1, action: replan, max_replans: 1}}}}\npremature_finish: {{rework: {{evidence: {action}}}}}"
        );
        let (_, run) = selected(
            &settings,
            &["draft", "plan", EXPORT, "done"],
            "csv",
            Arc::new(AtomicBool::new(true)),
            Arc::new(AtomicUsize::new(0)),
        )
        .await;
        assert_eq!(run.status, expected);
        assert_eq!(run.counters.llm_attempts, 2);
        if action == "ask_user" {
            assert!(matches!(
                run.pending.unwrap().kind,
                TaskPendingKind::UserQuestion
            ));
        }
    }
}

// An actual nested runtime cannot spend the coordinator's exact operation, even with matching arguments.
#[tokio::test]
async fn combined_child_cannot_borrow_coordinator_evidence() {
    for restricted in [false, true] {
        let calls = Arc::new(AtomicUsize::new(0));
        let provider = super::super::runner_tests::RecordingProvider::new(&[OTHER, "done"]);
        let child =
            crate::AgentBuilder::from_yaml("name: Child\nsystem_prompt: test\ntools: [inspect]")
                .unwrap()
                .llm(provider.clone())
                .tool(Arc::new(Probe {
                    id: "inspect",
                    calls: calls.clone(),
                }))
                .build()
                .unwrap();
        let (parent, execution) = super::super::child_tests::execution(3).await;
        if restricted {
            let work = ValidationRework::Evidence(
                [ReworkCall::new("inspect", &json!({})).unwrap()].into(),
            );
            let mut scope = super::super::evaluation_tests::scope();
            scope.key = execution.acknowledged_snapshot().key;
            execution.update(move |payload| {
                payload.evidence.records.push(TaskEvidenceRecord { run_id:"children".into(),sequence:1,stage:None,attempt:None,origin:"controller".into(),data:json!({"scope":scope,"decision":"continue","rework":{"work":work,"checks":["proof"],"attempts":0}})});
                Ok(())
            }).await.unwrap();
        }
        assert!(execution.rework_allows(&parent, "inspect", &json!({}), false));
        scope_execution(execution.clone(), child.chat("inspect"))
            .await
            .unwrap();
        let data: TaskCheckpointPayload =
            serde_json::from_value(execution.load_owned().await.unwrap().payload).unwrap();
        assert_eq!(data.children.len(), 1);
        assert_eq!(data.counters.tool_attempts, u64::from(!restricted));
        assert_eq!(calls.load(Ordering::SeqCst), usize::from(!restricted));
        assert_eq!(provider.calls.load(Ordering::SeqCst), 2);
        super::super::child_tests::finish(&parent, &execution).await;
    }
}

// A validator uses the same tool boundary. A blocked required observation cannot count as a pass.
#[tokio::test]
async fn combined_validation_tool_cannot_escape_response_only() {
    for kind in ["unclassified_response", "response"] {
        let calls = Arc::new(AtomicUsize::new(0));
        let mut extensions = AutonomyExtensions::builtins();
        extensions
            .register_validator(Arc::new(Check(AdapterDescriptor {
                id: "host.export".into(),
                contract_version: 1,
                tools: vec!["inspect".into()],
                ..Default::default()
            })))
            .unwrap();
        let yaml = format!(
            "name: Observe\nsystem_prompt: test\ntools: [inspect]\nautonomy:\n  enabled: true\n  max_turns: 2\n  completion: {{response_contains: done}}\n  validation: {{checks: [{{id: first, adapter: host.export, config: {{kind: {kind}}}}}, {{id: proof, adapter: host.export, config: {{kind: observe}}}}]}}"
        );
        let agent = crate::AgentBuilder::from_yaml(&yaml)
            .unwrap()
            .llm(super::super::runner_tests::RecordingProvider::new(&[
                "draft", "done",
            ]))
            .tool(Arc::new(Probe {
                id: "inspect",
                calls: calls.clone(),
            }))
            .autonomy_extensions(extensions)
            .build_task_host()
            .await
            .unwrap();
        let run = agent.run_task("verify", None).await.unwrap().run;
        assert_eq!(
            calls.load(Ordering::SeqCst),
            usize::from(kind == "unclassified_response")
        );
        assert_eq!(
            run.counters.tool_attempts,
            u64::from(kind == "unclassified_response")
        );
        assert_eq!(
            run.status == TaskRunStatus::Completed,
            kind == "unclassified_response"
        );
        assert!(
            run.evidence
                .tool_calls
                .iter()
                .any(|t| t.record.canonical_id == "inspect"
                    && t.record.executed == (kind == "unclassified_response"))
        );
    }
}

// Supersession preserves charged work, not the previous objective's answer or pending grant.
#[tokio::test]
async fn combined_new_objective_cannot_spend_previous_choice() {
    let calls = Arc::new(AtomicUsize::new(0));
    let (agent, run) = selected(
        CHECK,
        &["draft", EXPORT, EXPORT, "done"],
        "csv",
        Arc::new(AtomicBool::new(true)),
        calls.clone(),
    )
    .await;
    let runner = agent.task_runner().unwrap();
    let id = &run.key.run_id;
    let revised = runner
        .modify_objective_paused(id, run.revision, "Different export", "change target")
        .await
        .unwrap()
        .run;
    assert_eq!(json!(run.counters), json!(revised.counters));
    assert!(
        runner
            .resume(
                id,
                revised.revision,
                TaskResumeInput::Approval {
                    request_id: run.pending.unwrap().id,
                    result: ApprovalResult::Approved
                }
            )
            .await
            .is_err()
    );
    let result = runner
        .resume(id, revised.revision, TaskResumeInput::Continue)
        .await
        .unwrap()
        .run;
    assert_eq!(result.counters.tool_attempts, 1);
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert_ne!(result.status, TaskRunStatus::Completed);
    assert!(
        result
            .evidence
            .tool_calls
            .iter()
            .any(|t| t.record.canonical_id == "export" && !t.record.executed)
    );
}

// A non-resumable limit already closes work; the original limit status remains visible to callers.
#[tokio::test]
async fn combined_terminal_capacity_preserves_existing_status() {
    for (limit, expected) in [
        ("fail", TaskRunStatus::Failed),
        ("summarize_and_stop", TaskRunStatus::LimitReached),
    ] {
        let settings = format!(
            "{}\nmax_llm_calls: 2\non_limit: {{action: {limit}}}",
            CHECK.replace("evidence", "unknown")
        );
        let (_, run) = selected(
            &settings,
            &["draft"],
            "csv",
            Arc::new(AtomicBool::new(true)),
            Arc::new(AtomicUsize::new(0)),
        )
        .await;
        assert_eq!(run.status, expected);
        assert_eq!(run.counters.llm_attempts, 2);
    }
}

// Stagnation cannot refill the configured forced-continuation allowance.
#[tokio::test]
async fn combined_stagnation_cannot_refill_continuations() {
    let settings = format!(
        "{CHECK}\nprogress: {{stagnation: {{max_cycles_without_progress: 1, action: continue}}}}\npremature_finish: {{max_continuations: 1, rework: {{evidence: continue}}}}"
    );
    let (_, run) = selected(
        &settings,
        &["draft", "still missing", EXPORT],
        "csv",
        Arc::new(AtomicBool::new(true)),
        Arc::new(AtomicUsize::new(0)),
    )
    .await;
    assert_eq!(run.status, TaskRunStatus::LimitReached);
    assert_eq!(run.stop_reason.as_deref(), Some("continuation_capacity"));
    assert_eq!(run.counters.continuations, 1);
    assert_eq!(run.counters.llm_attempts, 3);
}
