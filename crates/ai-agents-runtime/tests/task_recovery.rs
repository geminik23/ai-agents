//! Exercise the task controller using trusted, in-memory hosts and captured provider requests.
use ai_agents_core::{ChatMessage, FinishReason, LLMResponse, ToolExecutionContext};
use ai_agents_hooks::AgentHooks;
use ai_agents_llm::mock::MockLLMProvider;
use ai_agents_runtime::{AgentBuilder, RuntimeAgent, autonomy::*};
use ai_agents_tools::{CommandExecutionState, CommandRequest, CommandResponse, CommandRunner};
use async_trait::async_trait;
use serde_json::{Value, json};
use std::sync::{
    Arc, Mutex, Weak,
    atomic::{AtomicUsize, Ordering},
};

#[derive(Default)]
struct ReportHost(AtomicUsize);
#[async_trait]
impl CommandRunner for ReportHost {
    async fn run_command(&self, _: CommandRequest, _: ToolExecutionContext) -> CommandResponse {
        self.0.fetch_add(1, Ordering::SeqCst);
        CommandResponse {
            execution_state: CommandExecutionState::Finished,
            success: true,
            exit_code: Some(0),
            termination: "exited".into(),
            stdout: "report available".into(),
            ..Default::default()
        }
    }
}

struct RequiredReport(AdapterDescriptor);
impl AutonomyValidator for RequiredReport {
    fn descriptor(&self) -> &AdapterDescriptor {
        &self.0
    }
    fn validate_config(&self, _: &Value) -> ai_agents_core::Result<()> {
        Ok(())
    }
    fn evaluate(&self, input: &ValidationInput<'_>) -> ai_agents_core::Result<ValidationDecision> {
        if input.config.get("fixed") == Some(&Value::Bool(true)) && input.scope.cycle > 1 {
            if let Some(o) = input.observations.get("check") {
                let confirmed = matches!(&o.result,ObservationResult::Tool{record}
                    if tool_record_eligible(record) && record.success && record.canonical_id=="command");
                return Ok(ValidationDecision::Complete {
                    outcome: if confirmed {
                        GateOutcome::Pass
                    } else {
                        GateOutcome::Fail
                    },
                    reason: "fixed report".into(),
                    metrics: json!({}),
                    evidence_refs: Vec::new(),
                });
            }
            return Ok(ValidationDecision::NeedObservations {
                requests: vec![ValidationObservationRequest::Tool {
                    id: "check".into(),
                    tool: "command".into(),
                    arguments: json!({"argv":["report"],"cwd":"."}),
                    host_binding: Some("report-check".into()),
                }],
                checkpoint: Value::Null,
            });
        }
        let available = input.evidence.tools.iter().any(|o| {
            o.complete
                && o.identity.eligible(input.scope, false, true)
                && tool_record_eligible(&o.value)
                && o.value.canonical_id == "command"
                && o.value.executed_arguments == json!({"argv":["report"],"cwd":"."})
                && serde_json::from_str::<Value>(&o.value.output)
                    .is_ok_and(|v| v["stdout"] == "report available")
        });
        Ok(ValidationDecision::Complete {
            outcome: if available {
                GateOutcome::Pass
            } else {
                GateOutcome::Fail
            },
            reason: "private report details".into(),
            metrics: json!({}),
            evidence_refs: vec![],
        })
    }
    fn rework(&self, _: &ValidationResult) -> Option<ValidationRework> {
        Some(ValidationRework::Evidence(
            [ReworkCall::new("command", &json!({"argv":["report"],"cwd":"."})).unwrap()].into(),
        ))
    }
}

struct ChangeRunner {
    agent: Mutex<Weak<RuntimeAgent>>,
    replacement: Arc<ReportHost>,
    entries: AtomicUsize,
}

#[async_trait]
impl AgentHooks for ChangeRunner {
    fn task_providers(&self) -> Option<Vec<Arc<dyn ai_agents_core::LLMProvider>>> {
        Some(vec![])
    }
    async fn on_llm_start(&self, _: &[ChatMessage]) {
        if self.entries.fetch_add(1, Ordering::SeqCst) == 1
            && let Some(agent) = self.agent.lock().unwrap().upgrade()
        {
            agent.set_command_runner(self.replacement.clone());
        }
    }
}

#[tokio::test]
async fn exact_evidence_cannot_transfer_to_a_replacement_command_runner() {
    for replace in [false, true] {
        let original = Arc::new(ReportHost::default());
        let hook = Arc::new(ChangeRunner {
            agent: Default::default(),
            replacement: Default::default(),
            entries: AtomicUsize::new(0),
        });
        let mut registry = AutonomyExtensions::builtins();
        registry
            .register_validator(Arc::new(RequiredReport(AdapterDescriptor {
                id: "host.report".into(),
                contract_version: 1,
                ..Default::default()
            })))
            .unwrap();
        let mut provider = MockLLMProvider::new("report");
        for reply in [
            "not ready",
            r#"{"id":"report","tool":"command","arguments":{"argv":["report"]}}"#,
            "ready",
        ] {
            provider.add_response(LLMResponse::new(reply, FinishReason::Stop));
        }
        let agent = Arc::new(
            AgentBuilder::from_yaml(
                r#"
name: Report
system_prompt: Report readiness.
tools: [command]
tool_security:
  enabled: true
  tools:
    command:
      allow_without_confirmation: true
      allowed_commands: [{argv: [report]}]
      working_dirs: [.]
"#,
            )
            .unwrap()
            .llm(Arc::new(provider))
            .hooks(hook.clone())
            .autonomy_extensions(registry)
            .auto_configure_features()
            .unwrap()
            .build()
            .unwrap(),
        );
        agent.set_command_runner(original.clone());
        if replace {
            *hook.agent.lock().unwrap() = Arc::downgrade(&agent);
        }
        let config: AutonomyConfig = serde_yaml::from_str(
            r#"
enabled: true
max_turns: 2
max_llm_calls: 3
max_tool_calls: 1
validation:
  checks: [{id: report, adapter: host.report}]
completion: {validator_passed: report}
premature_finish: {action: fail, rework: {evidence: continue}}
"#,
        )
        .unwrap();
        let store = Arc::new(
            ScopedTaskRunStore::in_memory(agent.info().id, None, "report.v1".into()).unwrap(),
        );
        let run =
            AutonomyRunner::try_new(agent, config, Default::default(), store, "report.v1".into())
                .unwrap()
                .run("Check the report.", None)
                .await
                .unwrap()
                .run;
        assert_eq!(hook.replacement.0.load(Ordering::SeqCst), 0);
        assert_eq!(
            original.0.load(Ordering::SeqCst),
            usize::from(!replace),
            "{:?}",
            run.stop_reason
        );
        assert_eq!(
            run.status == TaskRunStatus::Completed,
            !replace,
            "{:?}",
            run.stop_reason
        );
        assert!(hook.entries.load(Ordering::SeqCst) >= 2);
    }
}

// The work model must actually change how it obtains the document after the one admitted plan.
#[derive(Default)]
struct Archive {
    selected: Mutex<Vec<String>>,
    available: bool,
}

impl HostRevisionSource for Archive {
    fn revision(&self) -> ai_agents_core::Result<String> {
        Ok("private-edition".into())
    }
}

#[async_trait]
impl ai_agents_core::Tool for Archive {
    fn id(&self) -> &str {
        "find_section"
    }
    fn name(&self) -> &str {
        self.id()
    }
    fn description(&self) -> &str {
        "Verify one section of the operator's archive"
    }
    fn input_schema(&self) -> Value {
        json!({"type":"object","properties":{"index":{"type":"string"}}})
    }
    fn safety_metadata(&self) -> ai_agents_core::ToolSafetyMetadata {
        ai_agents_core::ToolSafetyMetadata::compute()
    }
    async fn execute(&self, args: Value, _: ToolExecutionContext) -> ai_agents_core::ToolResult {
        let index = args["index"].as_str().unwrap().to_string();
        self.selected.lock().unwrap().push(index.clone());
        ai_agents_core::ToolResult::ok(if self.available && index == "alternate" {
            "section-ok"
        } else {
            "no-match"
        })
    }
}

struct VerifySection(AdapterDescriptor);
impl AutonomyValidator for VerifySection {
    fn descriptor(&self) -> &AdapterDescriptor {
        &self.0
    }
    fn validate_config(&self, _: &Value) -> ai_agents_core::Result<()> {
        Ok(())
    }
    fn evaluate(&self, input: &ValidationInput<'_>) -> ai_agents_core::Result<ValidationDecision> {
        let proof = input.evidence.tools.iter().rev().find(|o| {
            o.complete
                && o.identity.eligible(input.scope, true, true)
                && tool_record_eligible(&o.value)
                && o.value.canonical_id == "find_section"
                && o.value.success
        });
        let outcome = match proof.map(|o| o.value.output.as_str()) {
            Some("section-ok") => GateOutcome::Pass,
            Some("no-match") => GateOutcome::Fail,
            _ => GateOutcome::Unknown,
        };
        Ok(ValidationDecision::Complete {
            outcome,
            reason: "private expected passage".into(),
            metrics: json!({"answer":"not disclosed"}),
            evidence_refs: vec![],
        })
    }
    fn rework(&self, _: &ValidationResult) -> Option<ValidationRework> {
        Some(ValidationRework::Repair)
    }
    fn working_context(&self, _: &Value, _: &ValidationResult) -> Option<TaskWorkingContext> {
        Some(TaskWorkingContext::default().with_reason(ValidationReason::CheckFailed))
    }
    fn verified_attempt(&self, result: &ValidationResult) -> Option<VerifiedAttempt> {
        let found = result.outcome == GateOutcome::Pass;
        VerifiedAttempt::new(
            &json!(["section", 7]),
            u32::from(found),
            u32::from(!found),
            &json!("no_match"),
        )
        .ok()
    }
}

#[derive(Default)]
struct PlannerFixture {
    plans: AtomicUsize,
    work: Mutex<Vec<Value>>,
}
#[async_trait]
impl ai_agents_core::LLMProvider for PlannerFixture {
    fn provider_name(&self) -> &str {
        "task-fixture"
    }
    fn supports(&self, _: ai_agents_core::LLMFeature) -> bool {
        false
    }
    fn priced_capability_identity(&self) -> Option<String> {
        Some("fixture.v1".into())
    }
    fn request_cost_bound(
        &self,
        request: &ProviderRequest<'_>,
    ) -> Result<Option<ProviderCostBound>, ai_agents_core::LLMError> {
        Ok(Some(ProviderCostBound {
            provider_identity: "fixture.v1".into(),
            pricing_identity: "fixed.v1".into(),
            request_id: request.request_id.into(),
            max_micro_usd: 10,
        }))
    }
    fn settle_request_cost(
        &self,
        bound: &ProviderCostBound,
        _: &LLMResponse,
    ) -> Result<Option<ProviderCostSettlement>, ai_agents_core::LLMError> {
        Ok(Some(ProviderCostSettlement {
            bound: bound.clone(),
            charged_micro_usd: 10,
        }))
    }
    async fn complete_stream(
        &self,
        _: &[ChatMessage],
        _: Option<&ai_agents_core::LLMConfig>,
    ) -> Result<
        Box<
            dyn futures::Stream<Item = Result<ai_agents_core::LLMChunk, ai_agents_core::LLMError>>
                + Unpin
                + Send,
        >,
        ai_agents_core::LLMError,
    > {
        Err(ai_agents_core::LLMError::Other("unexpected stream".into()))
    }
    async fn complete(
        &self,
        messages: &[ChatMessage],
        _: Option<&ai_agents_core::LLMConfig>,
    ) -> Result<LLMResponse, ai_agents_core::LLMError> {
        let input = serde_json::to_string(messages).unwrap();
        for secret in [
            "private-edition",
            "private expected passage",
            "not disclosed",
        ] {
            assert!(!input.contains(secret));
        }
        let next = messages
            .iter()
            .find(|m| m.content.starts_with("Autonomy controller instruction"));
        let Some(controller) = next else {
            self.plans.fetch_add(1, Ordering::SeqCst);
            assert!(!input.contains("working_context") && !input.contains("check_failed"));
            return Ok(LLMResponse::new(
                r#"{"steps":[{"id":"alternative","description":"Use alternate index","action_type":"think","action_target":"reason","dependencies":[]}]}"#,
                FinishReason::Stop,
            ));
        };
        let view: Value =
            serde_json::from_str(controller.content.split_once('\n').unwrap().1).unwrap();
        let mut work = self.work.lock().unwrap();
        let next = if work.len().is_multiple_of(2) {
            let method = if view["instruction"]
                .as_str()
                .unwrap()
                .contains("Use alternate index")
            {
                "alternate"
            } else {
                "first"
            };
            json!({"id":format!("index-{}",work.len()),"tool":"find_section","arguments":{"index":method}}).to_string()
        } else {
            "Completed".into()
        };
        work.push(view);
        Ok(LLMResponse::new(next, FinishReason::Stop))
    }
}

#[tokio::test]
async fn repeated_failure_replans_once_and_changes_the_real_operation_under_original_limits() {
    for (available, pause) in [(false, false), (true, false), (true, true)] {
        let model = Arc::new(PlannerFixture::default());
        let archive = Arc::new(Archive {
            available,
            ..Default::default()
        });
        let mut ext = AutonomyExtensions::builtins();
        ext.register_validator(Arc::new(VerifySection(AdapterDescriptor {
            id: "host.section".into(),
            contract_version: 1,
            requires_host_revision: true,
            ..Default::default()
        })))
        .unwrap();
        ext.register_validation_target("review", "archive", archive.clone())
            .unwrap();
        let agent = Arc::new(
            AgentBuilder::new()
                .llm(model.clone())
                .system_prompt("Find the section.")
                .tool(archive.clone())
                .autonomy_extensions(ext)
                .build()
                .unwrap(),
        );
        let cost = if pause { "0.000040" } else { "0.000090" };
        let config = serde_yaml::from_str(&format!(
            r#"
enabled: true
max_turns: 4
max_llm_calls: 9
max_tool_calls: 4
max_wall_time_seconds: 360
max_cost_usd: "{cost}"
on_limit: {{action: pause_run}}
validation:
  checks: [{{id: review,adapter: host.section}}]
completion: {{validator_passed: review}}
premature_finish: {{action: fail, rework: {{repair: continue}}}}
progress:
  adapter: builtin.evidence
  config: {{compare_attempts: review}}
  stagnation: {{max_cycles_without_progress: 2, action: replan, max_replans: 1, on_exhausted: stop}}
"#
        ))
        .unwrap();
        let store = Arc::new(
            ScopedTaskRunStore::in_memory(agent.info().id, None, "archive.v1".into()).unwrap(),
        );
        let runner = AutonomyRunner::try_new(
            agent,
            config,
            AutonomyHostCeilings {
                max_cost_usd: Some(UsdAmount::parse("0.000090").unwrap()),
                ..Default::default()
            },
            store.clone(),
            "archive.v1".into(),
        )
        .unwrap();
        let mut run = runner.run("Verify section seven.", None).await.unwrap().run;
        if pause {
            assert_eq!(run.status, TaskRunStatus::Paused, "{:?}", run.stop_reason);
            assert_eq!(run.progress.replans, 1);
            assert_eq!(model.plans.load(Ordering::SeqCst), 0);
            assert_eq!(*archive.selected.lock().unwrap(), ["first", "first"]);
            assert_eq!(run.counters.charged_micro_usd, 40);
            let deadline = run.clocks.expires_at;
            let mut limits = run.limits.clone();
            limits.max_micro_usd = Some(90);
            let resumed = runner
                .revise_limits_paused(
                    &run.key.run_id,
                    run.revision,
                    limits,
                    "allow the pending plan",
                )
                .await
                .unwrap();
            run = runner
                .resume(
                    &resumed.run.key.run_id,
                    resumed.run.revision,
                    TaskResumeInput::Continue,
                )
                .await
                .unwrap()
                .run;
            assert_eq!(deadline, run.clocks.expires_at);
        }
        assert_eq!(
            *archive.selected.lock().unwrap(),
            ["first", "first", "alternate"],
            "{:?}",
            run.stop_reason
        );
        assert_eq!(
            run.status,
            if available {
                TaskRunStatus::Completed
            } else {
                TaskRunStatus::Incomplete
            },
            "{:?}",
            run.stop_reason
        );
        if !available {
            assert_eq!(run.stop_reason.as_deref(), Some("no_progress"));
        }
        assert_eq!(model.plans.load(Ordering::SeqCst), 1);
        assert_eq!(run.progress.replans, 1);
        assert_eq!(run.progress.observation_sequence, 3);
        assert_eq!(run.counters.llm_attempts, 7);
        assert_eq!(run.counters.charged_micro_usd, 70);
        assert_eq!(run.counters.tool_attempts, 3);
        let work = model.work.lock().unwrap();
        assert_eq!(work.len(), 6);
        let last = &work[4]["working_context"];
        assert_eq!(last["rework_ceiling"], "repair");
        assert_eq!(last["checks"][0]["reason"], "check_failed");
        assert_eq!(last["checks"][0]["attempt"]["relation"], "repeated");
        assert_eq!(last["checks"][0]["attempt"]["consecutive"], 2);
        assert!(work[5].get("working_context").is_none());
    }
}

// The host's fixed operation is never added to the model-facing grant.
#[tokio::test]
async fn fixed_validation_only_command_keeps_its_own_binding() {
    let original = Arc::new(ReportHost::default());
    let mut registry = AutonomyExtensions::builtins();
    registry
        .register_validator(Arc::new(RequiredReport(AdapterDescriptor {
            id: "host.report".into(),
            contract_version: 1,
            tools: vec!["command".into()],
            ..Default::default()
        })))
        .unwrap();
    registry
        .register_host_validation(HostValidationBinding {
            id: "report-check".into(),
            validator: "host.report".into(),
            version: 1,
            profile: None,
            scope: "task".into(),
            tool: "command".into(),
            arguments: json!({"argv":["report"],"cwd":"."}),
            require_approval: false,
        })
        .unwrap();
    let mut provider = MockLLMProvider::new("report");
    provider.set_responses(vec!["not ready".into(), "ready".into()], false);
    let agent = Arc::new(
        AgentBuilder::from_yaml(
            r#"
name: Report
system_prompt: Report readiness.
tools: [command]
tool_security:
  enabled: true
  tools:
    command:
      allow_without_confirmation: true
      allowed_commands: [{argv: [report]}]
      working_dirs: [.]
"#,
        )
        .unwrap()
        .llm(Arc::new(provider))
        .autonomy_extensions(registry)
        .auto_configure_features()
        .unwrap()
        .build()
        .unwrap()
        .with_declared_tool_ids(Some(vec![])),
    );
    agent.set_command_runner(original.clone());
    let config: AutonomyConfig = serde_yaml::from_str(
        r#"
enabled: true
max_turns: 2
max_llm_calls: 3
max_tool_calls: 1
validation:
  checks: [{id: report, adapter: host.report, config: {fixed: true, host_binding: report-check}}]
completion: {validator_passed: report}
premature_finish: {action: fail, rework: {evidence: continue}}
"#,
    )
    .unwrap();
    let store =
        Arc::new(ScopedTaskRunStore::in_memory(agent.info().id, None, "report.v1".into()).unwrap());
    let run = AutonomyRunner::try_new(agent, config, Default::default(), store, "report.v1".into())
        .unwrap()
        .run("Check the report.", None)
        .await
        .unwrap()
        .run;
    assert_eq!(
        original.0.load(Ordering::SeqCst),
        1,
        "{:?} {:?}",
        run.stop_reason,
        run.evidence
            .tool_calls
            .iter()
            .map(|t| &t.record.output)
            .collect::<Vec<_>>()
    );
    assert_eq!(run.status, TaskRunStatus::Completed);
}

// Both host slots stay live. Merely checking that the old one remains valid cannot select its executable.
#[derive(Debug)]
struct LiveSlot;
impl TaskFinalAdmission for LiveSlot {
    fn validate(&self) -> ai_agents_core::Result<()> {
        Ok(())
    }
}

struct Index {
    label: &'static str,
    calls: Arc<Mutex<Vec<&'static str>>>,
    switch: Option<Arc<AtomicUsize>>,
}
#[async_trait]
impl ai_agents_core::Tool for Index {
    fn id(&self) -> &str {
        "find_section"
    }
    fn name(&self) -> &str {
        self.id()
    }
    fn description(&self) -> &str {
        "Look up the approved section"
    }
    fn input_schema(&self) -> Value {
        json!({"type":"object"})
    }
    fn safety_metadata(&self) -> ai_agents_core::ToolSafetyMetadata {
        ai_agents_core::ToolSafetyMetadata::compute()
    }
    fn bind_host_operation(&self) -> Option<ai_agents_core::HostToolBinding> {
        let n = self.switch.as_ref()?.load(Ordering::SeqCst);
        let selected = Self {
            label: if n < 2 { "selected" } else { "other" },
            calls: self.calls.clone(),
            switch: None,
        };
        Some(ai_agents_core::HostToolBinding {
            operation: "lookup",
            unavailable: "offline",
            tool: Arc::new(selected),
            guard: Arc::new(LiveSlot),
        })
    }
    async fn execute(&self, _: Value, _: ToolExecutionContext) -> ai_agents_core::ToolResult {
        self.calls.lock().unwrap().push(self.label);
        ai_agents_core::ToolResult::ok("section-ok")
    }
}

struct SwitchIndex(Arc<AtomicUsize>);
#[async_trait]
impl AgentHooks for SwitchIndex {
    fn task_providers(&self) -> Option<Vec<Arc<dyn ai_agents_core::LLMProvider>>> {
        Some(vec![])
    }
    async fn on_llm_start(&self, _: &[ChatMessage]) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

struct LookupOnly(VerifySection);
impl AutonomyValidator for LookupOnly {
    fn descriptor(&self) -> &AdapterDescriptor {
        self.0.descriptor()
    }
    fn validate_config(&self, _: &Value) -> ai_agents_core::Result<()> {
        Ok(())
    }
    fn evaluate(&self, input: &ValidationInput<'_>) -> ai_agents_core::Result<ValidationDecision> {
        let mut decision = self.0.evaluate(input)?;
        if let ValidationDecision::Complete { outcome, .. } = &mut decision
            && *outcome == GateOutcome::Unknown
        {
            *outcome = GateOutcome::Fail;
        }
        Ok(decision)
    }
    fn rework(&self, _: &ValidationResult) -> Option<ValidationRework> {
        Some(ValidationRework::Evidence(
            [ReworkCall::new("find_section", &json!({})).unwrap()].into(),
        ))
    }
}

#[tokio::test]
async fn two_live_backends_do_not_exchange_their_evidence_operation() {
    let mut model = MockLLMProvider::new("index");
    model.set_responses(
        vec![
            "missing".into(),
            r#"{"id":"retrieve","tool":"find_section","arguments":{}}"#.into(),
            "done".into(),
        ],
        false,
    );
    let switch = Arc::new(AtomicUsize::new(0));
    let calls = Arc::new(Mutex::new(vec![]));
    let mut extensions = AutonomyExtensions::builtins();
    extensions
        .register_validator(Arc::new(LookupOnly(VerifySection(AdapterDescriptor {
            id: "host.index".into(),
            contract_version: 1,
            ..Default::default()
        }))))
        .unwrap();
    let agent = Arc::new(
        AgentBuilder::new()
            .system_prompt("Review")
            .llm(Arc::new(model))
            .hooks(Arc::new(SwitchIndex(switch.clone())))
            .tool(Arc::new(Index {
                label: "unbound",
                switch: Some(switch),
                calls: calls.clone(),
            }))
            .autonomy_extensions(extensions)
            .build()
            .unwrap(),
    );
    let config = serde_yaml::from_str(
        r#"
enabled: true
max_turns: 2
max_llm_calls: 3
max_tool_calls: 1
validation:
  checks: [{id: check, adapter: host.index}]
completion: {validator_passed: check}
premature_finish: {action: fail, rework: {evidence: continue}}
"#,
    )
    .unwrap();
    let store =
        Arc::new(ScopedTaskRunStore::in_memory(agent.info().id, None, "index.v1".into()).unwrap());
    let run = AutonomyRunner::try_new(agent, config, Default::default(), store, "index.v1".into())
        .unwrap()
        .run("Look up the section.", None)
        .await
        .unwrap()
        .run;
    assert_eq!(
        run.status,
        TaskRunStatus::Completed,
        "{:?}",
        run.stop_reason
    );
    assert_eq!(*calls.lock().unwrap(), ["selected"]);
}
