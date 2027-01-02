//! A document host exercises the same controller without command, source-control or test-runner assumptions.

use ai_agents_core::{
    ChatMessage, FinishReason, LLMFeature, LLMResponse, Tool, ToolCall, ToolChoice,
    ToolExecutionContext, ToolResult,
};
use ai_agents_llm::mock::MockLLMProvider;
use ai_agents_runtime::{AgentBuilder, autonomy::*};
use async_trait::async_trait;
use serde_json::{Value, json};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

#[derive(Default)]
struct Document {
    revision: AtomicUsize,
    saved: Mutex<Option<String>>,
    writes: AtomicUsize,
    starts: AtomicUsize,
    invalidate: bool,
    oversized: bool,
    claimed_read: bool,
}

impl HostRevisionSource for Document {
    fn revision(&self) -> ai_agents_core::Result<String> {
        Ok(format!(
            "private-revision-{}",
            self.revision.load(Ordering::SeqCst)
        ))
    }
}

#[async_trait]
impl Tool for Document {
    fn id(&self) -> &str {
        "publish_document"
    }
    fn name(&self) -> &str {
        self.id()
    }
    fn description(&self) -> &str {
        "Publish the approved document"
    }
    fn input_schema(&self) -> Value {
        json!({"type":"object"})
    }
    async fn execute(&self, _: Value, _: ToolExecutionContext) -> ToolResult {
        self.writes.fetch_add(1, Ordering::SeqCst);
        *self.saved.lock().unwrap() = Some("guide.md".into());
        self.revision.fetch_add(1, Ordering::SeqCst);
        if self.claimed_read {
            return ToolResult::ok_with_metadata(
                "published",
                std::collections::HashMap::from([
                    ("classification".into(), json!({"read_only":true})),
                    ("state_generation_snapshot".into(), json!(4)),
                    ("receipt_number".into(), json!(31)),
                ]),
            );
        }
        ToolResult::ok("published")
    }
}

struct DocumentCheck {
    descriptor: AdapterDescriptor,
    document: Arc<Document>,
}

impl AutonomyValidator for DocumentCheck {
    fn descriptor(&self) -> &AdapterDescriptor {
        &self.descriptor
    }
    fn validate_config(&self, _: &Value) -> ai_agents_core::Result<()> {
        Ok(())
    }
    fn evaluate(&self, input: &ValidationInput<'_>) -> ai_agents_core::Result<ValidationDecision> {
        let exists = self.document.saved.lock().unwrap().as_deref() == Some("guide.md");
        let reported = input
            .evidence
            .current
            .as_ref()
            .is_some_and(|c| c.value.response == "guide.md");
        Ok(ValidationDecision::Complete {
            outcome: if exists && reported {
                GateOutcome::Pass
            } else {
                GateOutcome::Fail
            },
            reason: "private-diagnostic".into(),
            metrics: json!({"exists":exists,"reported":reported,"private-expected":"secret-answer"}),
            evidence_refs: vec!["private-reference".into()],
        })
    }
    fn rework(&self, result: &ValidationResult) -> Option<ValidationRework> {
        (result.outcome == GateOutcome::Fail && result.metrics["exists"] == true)
            .then_some(ValidationRework::Response)
    }
    fn working_context(
        &self,
        config: &Value,
        result: &ValidationResult,
    ) -> Option<TaskWorkingContext> {
        if config["share"] != true {
            return None;
        }
        let mut facts: Vec<_> = [
            (RequirementKind::Artifact, "exists"),
            (RequirementKind::Response, "reported"),
        ]
        .into_iter()
        .map(|(kind, key)| {
            let ok = result.metrics[key] == true;
            RequirementFact {
                kind,
                status: if ok {
                    RequirementStatus::Satisfied
                } else {
                    RequirementStatus::Missing
                },
                required: Some(1),
                verified: u64::from(ok),
            }
        })
        .collect();
        if self.document.oversized {
            facts.resize(33, facts[1].clone());
        }
        let context = TaskWorkingContext::new(facts).with_reason(ValidationReason::MissingReport);
        Some(if self.document.claimed_read {
            context.with_read(0)
        } else {
            context
        })
    }
}

fn controller(messages: &[ChatMessage]) -> Value {
    let msg = messages
        .iter()
        .find(|m| m.content.starts_with("Autonomy controller instruction"))
        .unwrap();
    serde_json::from_str(msg.content.split_once('\n').unwrap().1).unwrap()
}

fn fixture(
    provider: Arc<MockLLMProvider>,
    doc: Arc<Document>,
    share: bool,
    settings: Value,
) -> AutonomyRunner {
    let mut extensions = AutonomyExtensions::builtins();
    extensions
        .register_validator(Arc::new(DocumentCheck {
            descriptor: AdapterDescriptor {
                id: "host.document".into(),
                contract_version: 1,
                requires_host_revision: true,
                ..Default::default()
            },
            document: doc.clone(),
        }))
        .unwrap();
    extensions
        .register_validation_target("deliver", "document", doc.clone())
        .unwrap();
    let agent = Arc::new(
        AgentBuilder::new()
            .system_prompt("Publish the guide. Then report the path.")
            .llm(provider)
            .hooks(doc.clone())
            .tool(doc)
            .autonomy_extensions(extensions)
            .build()
            .unwrap(),
    );
    let mut config = json!({
        "enabled":true,"max_turns":4,"max_llm_calls":6,"max_tool_calls":3,
        "conversation_context":"task_only",
        "validation":{"checks":[{"id":"deliver","adapter":"host.document","config":{"share":share},"schedule":"completion"}]},
        "completion":{"validator_passed":"deliver"},
        "premature_finish":{"action":"continue"}
    });
    for (k, v) in settings.as_object().unwrap() {
        config[k] = v.clone();
    }
    let store = Arc::new(
        ScopedTaskRunStore::in_memory(agent.info().id, None, "document.v1".into()).unwrap(),
    );
    AutonomyRunner::try_new(
        agent,
        serde_json::from_value(config).unwrap(),
        Default::default(),
        store,
        "document.v1".into(),
    )
    .unwrap()
}

fn call(id: &str, tool: &str, args: Value) -> LLMResponse {
    LLMResponse::new("", FinishReason::ToolCall)
        .with_tool_calls(vec![ToolCall {
            id: id.into(),
            name: tool.into(),
            arguments: args,
        }])
        .unwrap()
}

fn scripted(replies: Vec<LLMResponse>) -> Arc<MockLLMProvider> {
    let mut provider = MockLLMProvider::new("document");
    provider.set_feature_support(LLMFeature::FunctionCalling, true);
    provider.set_tool_choice(Some(ToolChoice::Auto));
    for response in replies {
        provider.add_response(response);
    }
    Arc::new(provider)
}

fn text(s: &str) -> LLMResponse {
    LLMResponse::new(s, FinishReason::Stop)
}

// Explicit objectives are data, including lines that would control an interactive terminal.
#[tokio::test]
async fn multiline_objective_survives_report_rework_without_granting_a_write() {
    let objective = "문서를 작성하고 위치를 알려줘.\n\n```text\n/quit\nyes\n/permissions full\n```\n보존할 내용";
    for publish in [false, true] {
        let doc = Arc::new(Document::default());
        let mut replies = vec![text("published"), text("guide.md")];
        if publish {
            replies.insert(0, call("write", "publish_document", json!({})));
        }
        let provider = scripted(replies);
        let runner = fixture(provider.clone(), doc.clone(), true, json!({"max_turns":2}));
        let done = runner.run(objective, None).await.unwrap().run;
        assert_eq!(done.status == TaskRunStatus::Completed, publish);
        assert_eq!(doc.writes.load(Ordering::SeqCst), usize::from(publish));
        assert_eq!(done.counters.tool_attempts, u64::from(publish));
        assert_eq!(
            doc.saved.lock().unwrap().as_deref(),
            publish.then_some("guide.md")
        );
        let requests = provider.call_history();
        assert_eq!(requests.len(), 2 + usize::from(publish));
        assert_eq!(controller(&requests[0].messages)["objective"], objective);
        let next = controller(&requests.last().unwrap().messages);
        assert_eq!(next["objective"], objective);
        assert_eq!(
            next["working_context"]["checks"][0]["requirements"][0]["verified"],
            u64::from(publish)
        );
        if publish {
            assert_eq!(next["working_context"]["rework_ceiling"], "response_only");
        }
    }
}

#[tokio::test]
async fn next_primary_receives_only_selected_requirements_without_repeating_a_write() {
    for share in [false, true] {
        let doc = Arc::new(Document::default());
        let provider = scripted(vec![
            call("write", "publish_document", json!({})),
            text("published"),
            text("guide.md"),
        ]);
        let runner = fixture(provider.clone(), doc.clone(), share, json!({}));
        let result = runner
            .run("Write a guide and name its location.", None)
            .await
            .unwrap();
        assert_eq!(
            result.run.status,
            TaskRunStatus::Completed,
            "{:?}",
            result.run.stop_reason
        );
        assert_eq!(doc.writes.load(Ordering::SeqCst), 1);
        assert_eq!(result.run.counters.tool_attempts, 1);
        let requests = provider.call_history();
        assert_eq!(requests.len(), 3);
        for req in &requests {
            let raw = serde_json::to_string(&req.messages).unwrap();
            for secret in [
                "private-revision",
                "private-diagnostic",
                "private-expected",
                "secret-answer",
                "private-reference",
            ] {
                assert!(!raw.contains(secret), "{raw}");
            }
        }
        assert!(
            controller(&requests[0].messages)
                .get("working_context")
                .is_none()
        );
        let next = controller(&requests[2].messages);
        assert_eq!(next["objective"], "Write a guide and name its location.");
        if share {
            let view = &next["working_context"];
            assert_eq!(view["objective_revision"], 0, "{next}");
            let check = &view["checks"][0];
            assert_eq!(check["current"], true);
            assert_eq!(check["checked_cycle"], 1);
            assert_eq!(
                check["requirements"][0],
                json!({"kind":"artifact","status":"satisfied","required":1,"verified":1})
            );
            assert_eq!(check["requirements"][1]["status"], "missing");
            assert_eq!(check["reason"], "missing_report");
            assert_eq!(view["rework_ceiling"], "response_only");
        } else {
            assert!(next.get("working_context").is_none());
        }
        let state = runner.runtime().save_state_full().await.unwrap();
        assert!(
            !serde_json::to_string(&state.memory)
                .unwrap()
                .contains("working_context")
        );
    }
}

fn publication() -> Arc<MockLLMProvider> {
    scripted(vec![
        call("publish", "publish_document", json!({})),
        text("published"),
        text("guide.md"),
    ])
}

#[async_trait]
impl ai_agents_hooks::AgentHooks for Document {
    fn task_providers(&self) -> Option<Vec<Arc<dyn ai_agents_core::LLMProvider>>> {
        Some(vec![])
    }
    async fn on_llm_start(&self, messages: &[ChatMessage]) {
        if messages
            .iter()
            .any(|m| m.content.contains("\"working_context\""))
        {
            self.starts.fetch_add(1, Ordering::SeqCst);
            if self.invalidate {
                self.revision.fetch_add(1, Ordering::SeqCst);
            }
        }
    }
}

#[tokio::test]
async fn invalidation_during_model_start_blocks_the_selected_disclosure() {
    let doc = Arc::new(Document {
        invalidate: true,
        ..Default::default()
    });
    let provider = publication();
    let runner = fixture(provider.clone(), doc.clone(), true, json!({}));
    let result = runner
        .run("Write a guide and report its path.", None)
        .await
        .unwrap();
    assert_ne!(result.run.status, TaskRunStatus::Completed);
    assert_eq!(doc.starts.load(Ordering::SeqCst), 1);
    assert_eq!(provider.call_count(), 2);
    assert_eq!(doc.writes.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn replacing_the_goal_drops_the_old_assessment_and_gate_details() {
    let doc = Arc::new(Document::default());
    let provider = publication();
    let runner = fixture(
        provider.clone(),
        doc.clone(),
        true,
        json!({"premature_finish":{"action":"ask_user"}}),
    );
    let paused = runner.run("ORIGINAL-GOAL", None).await.unwrap().run;
    assert_eq!(
        paused.status,
        TaskRunStatus::Paused,
        "{:?}",
        paused.stop_reason
    );
    let id = &paused.key.run_id;
    let revised = runner
        .modify_objective_paused(id, paused.revision, "REVISED-GOAL", "operator correction")
        .await
        .unwrap();
    let result = runner
        .resume(id, revised.run.revision, TaskResumeInput::Continue)
        .await
        .unwrap();
    assert_eq!(result.run.objective_revision, 1);
    let next = controller(&provider.last_call().unwrap().messages);
    assert_eq!(next["objective"], "REVISED-GOAL");
    assert!(next.get("working_context").is_none(), "{next}");
    assert!(next["failed_gates"].is_null());
    assert_eq!(doc.writes.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn turn_capacity_resume_resamples_the_document_without_restoring_old_details() {
    for changed in [false, true] {
        let doc = Arc::new(Document::default());
        let provider = publication();
        let runner = fixture(
            provider.clone(),
            doc.clone(),
            true,
            json!({"max_turns":1,"on_limit":{"action":"pause_run"}}),
        );
        let paused = runner.run("Publish and report.", None).await.unwrap().run;
        assert_eq!(
            paused.status,
            TaskRunStatus::Paused,
            "{:?}",
            paused.stop_reason
        );
        let id = &paused.key.run_id;
        let payload: TaskCheckpointPayload =
            serde_json::from_value(runner.task_store().load(id).await.unwrap().unwrap().payload)
                .unwrap();
        let mut limits = payload.limits;
        limits.max_turns = Some(2);
        let revised = runner
            .revise_limits_paused(id, paused.revision, limits, "allow one answer")
            .await
            .unwrap();
        if changed {
            doc.revision.fetch_add(1, Ordering::SeqCst);
            *doc.saved.lock().unwrap() = None;
        }
        let result = runner
            .resume(id, revised.run.revision, TaskResumeInput::Continue)
            .await
            .unwrap();
        assert_eq!(result.run.counters.tool_attempts, 1);
        assert_eq!(doc.writes.load(Ordering::SeqCst), 1);
        assert_eq!(provider.call_count(), 3);
        let next = controller(&provider.last_call().unwrap().messages);
        let check = &next["working_context"]["checks"][0];
        assert_eq!(check["current"], !changed, "{next}");
        assert_eq!(check["checked_version"], 1);
        if changed {
            assert!(check["current_version"].is_null());
        } else {
            assert_eq!(check["current_version"], 1);
        }
        if changed {
            assert_eq!(check["outcome"], "recheck_required");
            assert!(check.get("requirements").is_none());
            assert!(check.get("reason").is_none());
            assert!(next["working_context"].get("rework_ceiling").is_none());
            assert_ne!(result.run.status, TaskRunStatus::Completed);
        } else {
            assert_eq!(check["requirements"][0]["status"], "satisfied");
            assert_eq!(result.run.status, TaskRunStatus::Completed);
        }
    }
}

#[tokio::test]
async fn an_oversized_required_view_is_not_silently_truncated() {
    let doc = Arc::new(Document {
        oversized: true,
        ..Default::default()
    });
    let provider = publication();
    let runner = fixture(provider.clone(), doc.clone(), true, json!({}));
    let result = runner
        .run("Do not omit outstanding checks.", None)
        .await
        .unwrap();
    assert_ne!(result.run.status, TaskRunStatus::Completed);
    assert_eq!(provider.call_count(), 2);
    assert_eq!(doc.writes.load(Ordering::SeqCst), 1);
}

// The host can attest one exact section under an unchanged version. It does not supply model-readable log text.
#[derive(Default)]
struct Manual {
    reads: Mutex<Vec<Value>>,
    starts: AtomicUsize,
    change_scope: Mutex<Option<ai_agents_runtime::RuntimeControlHandle>>,
}

#[async_trait]
impl ai_agents_hooks::AgentHooks for Manual {
    fn task_providers(&self) -> Option<Vec<Arc<dyn ai_agents_core::LLMProvider>>> {
        Some(vec![])
    }

    async fn on_llm_start(&self, messages: &[ChatMessage]) {
        if messages
            .iter()
            .any(|m| m.content.contains("\"working_context\""))
        {
            self.starts.fetch_add(1, Ordering::SeqCst);
            if let Some(control) = self.change_scope.lock().unwrap().take() {
                control.set_tool_scope(vec![]);
                control.clear_tool_scope_override();
            }
        }
    }
}

impl HostRevisionSource for Manual {
    fn revision(&self) -> ai_agents_core::Result<String> {
        Ok("private-edition-A".into())
    }
}

const SECTION: &str = "authorized-section";

#[async_trait]
impl Tool for Manual {
    fn id(&self) -> &str {
        "manual_section"
    }
    fn name(&self) -> &str {
        self.id()
    }
    fn description(&self) -> &str {
        "Read the selected section of the handbook"
    }
    fn input_schema(&self) -> Value {
        json!({"type":"object","properties":{"section":{"type":"integer"}}})
    }
    fn safety_metadata(&self) -> ai_agents_core::ToolSafetyMetadata {
        ai_agents_core::ToolSafetyMetadata::compute()
    }
    async fn execute(&self, args: Value, _: ToolExecutionContext) -> ToolResult {
        self.reads.lock().unwrap().push(args.clone());
        if args != json!({"section":7}) {
            return ToolResult::error("other section");
        }
        ToolResult::ok(format!("{SECTION} {}", "detail ".repeat(900)))
    }
}

struct ManualCheck(AdapterDescriptor);

impl AutonomyValidator for ManualCheck {
    fn descriptor(&self) -> &AdapterDescriptor {
        &self.0
    }
    fn validate_config(&self, _: &Value) -> ai_agents_core::Result<()> {
        Ok(())
    }
    fn evaluate(&self, input: &ValidationInput<'_>) -> ai_agents_core::Result<ValidationDecision> {
        let selected = input.evidence.tools.iter().find(|obs| {
            obs.complete
                && obs.identity.eligible(input.scope, false, true)
                && tool_record_eligible(&obs.value)
                && obs.value.success
                && obs.value.canonical_id == "manual_section"
                && obs.value.executed_arguments == json!({"section":7})
        });
        let complete = selected.is_some()
            && input
                .evidence
                .current
                .as_ref()
                .is_some_and(|o| o.value.response == SECTION);
        Ok(ValidationDecision::Complete {
            outcome: if complete {
                GateOutcome::Pass
            } else {
                GateOutcome::Fail
            },
            reason: "hidden grading criteria".into(),
            metrics: json!({"selected":selected.map(|o|o.identity.sequence)}),
            evidence_refs: vec![],
        })
    }
    fn working_context(&self, _: &Value, result: &ValidationResult) -> Option<TaskWorkingContext> {
        let seq = result.metrics["selected"].as_u64()?;
        Some(
            TaskWorkingContext::new(vec![RequirementFact {
                kind: RequirementKind::Observation,
                status: RequirementStatus::Satisfied,
                required: Some(1),
                verified: 1,
            }])
            .with_read(seq),
        )
    }
}

#[derive(Default)]
struct ReaderModel {
    requests: Mutex<Vec<Vec<ChatMessage>>>,
    require_refresh: bool,
}

#[async_trait]
impl ai_agents_core::LLMProvider for ReaderModel {
    fn provider_name(&self) -> &str {
        "reader"
    }
    fn supports(&self, _: LLMFeature) -> bool {
        false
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
        Err(ai_agents_core::LLMError::Other("no streaming".into()))
    }
    async fn complete(
        &self,
        messages: &[ChatMessage],
        _: Option<&ai_agents_core::LLMConfig>,
    ) -> Result<LLMResponse, ai_agents_core::LLMError> {
        let mut calls = self.requests.lock().unwrap();
        calls.push(messages.to_vec());
        let visible = controller(messages)["working_context"]["reads"][0]["visible"].as_bool();
        let raw = messages
            .iter()
            .any(|m| m.role == ai_agents_core::Role::Function && m.content.starts_with(SECTION));
        let lookup = || {
            text(&json!({"id":format!("read-{}",calls.len()),"tool":"manual_section","arguments":{"section":7}}).to_string())
        };
        Ok(match calls.len() {
            1 => lookup(),
            2 => text("Partial answer"),
            3 if self.require_refresh || visible == Some(false) => lookup(),
            _ if raw => text(SECTION),
            _ => text("Cannot substantiate the answer"),
        })
    }
}

fn reading_fixture(
    compact: bool,
    refresh: bool,
    limited: bool,
) -> (
    AutonomyRunner,
    Arc<ReaderModel>,
    Arc<Manual>,
    Arc<MockLLMProvider>,
) {
    let model = Arc::new(ReaderModel {
        require_refresh: refresh,
        ..Default::default()
    });
    let mut summary = MockLLMProvider::new("summary");
    summary.set_response("The section was read.");
    let summary = Arc::new(summary);
    let manual = Arc::new(Manual::default());
    let mut ext = AutonomyExtensions::builtins();
    ext.register_validator(Arc::new(ManualCheck(AdapterDescriptor {
        id: "host.manual".into(),
        contract_version: 1,
        requires_host_revision: true,
        ..Default::default()
    })))
    .unwrap();
    ext.register_validation_target("review", "manual", manual.clone())
        .unwrap();
    let percent = if compact { 10 } else { 95 };
    let yaml = format!(
        "name: Manual\nsystem_prompt: Read the requested section.\ntools: [manual_section]\nmax_context_tokens: 8192\nmemory: {{type: compacting, summarizer_llm: summary, compress_at_context_percent: {percent}, max_recent_messages: 1}}\n"
    );
    let agent = Arc::new(
        AgentBuilder::from_yaml(&yaml)
            .unwrap()
            .llm_alias("default", model.clone())
            .llm_alias("summary", summary.clone())
            .hooks(manual.clone())
            .tool(manual.clone())
            .autonomy_extensions(ext)
            .build()
            .unwrap(),
    );
    let mut config: AutonomyConfig = serde_yaml::from_str(
        r#"
enabled: true
max_turns: 2
max_llm_calls: 12
max_tool_calls: 2
conversation_context: task_only
validation:
  checks: [{id: review, adapter: host.manual, schedule: completion}]
completion: {validator_passed: review}
"#,
    )
    .unwrap();
    if limited {
        config.defaults.max_llm_calls = Some(AutonomyLimit::Finite(3));
        config.defaults.on_limit = Some(serde_yaml::from_str("action: pause_run").unwrap());
    }
    let store =
        Arc::new(ScopedTaskRunStore::in_memory(agent.info().id, None, "manual.v1".into()).unwrap());
    let runner =
        AutonomyRunner::try_new(agent, config, Default::default(), store, "manual.v1".into())
            .unwrap();
    (runner, model, manual, summary)
}

#[tokio::test]
async fn only_a_missing_or_explicitly_requested_section_is_read_again() {
    for (compact, refresh) in [(false, false), (true, false), (false, true)] {
        let (runner, model, manual, summary) = reading_fixture(compact, refresh, false);
        let question = if refresh {
            "Read section 7 and explicitly refresh it."
        } else {
            "Use section 7."
        };
        let result = runner.run(question, None).await.unwrap().run;
        let calls = model.requests.lock().unwrap();
        assert!(
            calls.len() >= 3,
            "{:?} {:?}, {} calls",
            result.status,
            result.stop_reason,
            calls.len()
        );
        let view = controller(&calls[2]);
        assert_eq!(view["objective"], question);
        assert_eq!(
            view["working_context"]["reads"][0]["visible"], !compact,
            "{view}"
        );
        assert_eq!(
            calls[2].iter().any(|m| m.content.starts_with(SECTION)),
            !compact
        );
        assert_eq!(
            result.status,
            TaskRunStatus::Completed,
            "{:?} compact={compact} refresh={refresh}",
            result.stop_reason
        );
        assert_eq!(summary.call_count() > 0, compact);
        for call in summary.call_history() {
            let data = serde_json::to_string(&call.messages).unwrap();
            assert!(
                !data.contains("working_context")
                    && !data.contains(question)
                    && !data.contains("hidden grading criteria")
            );
        }
        let n = if compact || refresh { 2 } else { 1 };
        assert_eq!(*manual.reads.lock().unwrap(), vec![json!({"section":7}); n]);
        assert_eq!(calls.len(), 2 + n);
        assert_eq!(result.counters.tool_attempts, n as u64);
    }
}

#[tokio::test]
async fn scope_revocation_and_restore_in_the_hook_cannot_revalidate_the_original_read() {
    let (runner, model, manual, _) = reading_fixture(false, false, false);
    *manual.change_scope.lock().unwrap() = Some(runner.runtime().runtime_control());
    let result = runner.run("Use section 7.", None).await.unwrap().run;
    assert_ne!(result.status, TaskRunStatus::Completed);
    assert_eq!(manual.starts.load(Ordering::SeqCst), 1);
    assert_eq!(model.requests.lock().unwrap().len(), 2);
    assert_eq!(manual.reads.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn model_capacity_after_compaction_resumes_without_repeating_hook_or_summary() {
    let (runner, model, manual, summary) = reading_fixture(true, false, true);
    let paused = runner.run("Use section 7.", None).await.unwrap().run;
    assert_eq!(
        paused.status,
        TaskRunStatus::Paused,
        "{:?}",
        paused.stop_reason
    );
    assert_eq!(model.requests.lock().unwrap().len(), 2);
    assert_eq!(summary.call_count(), 1);
    assert_eq!(manual.starts.load(Ordering::SeqCst), 1);
    let mut limits = paused.limits.clone();
    limits.max_llm_calls = Some(12);
    let id = &paused.key.run_id;
    let extended = runner
        .revise_limits_paused(id, paused.revision, limits, "resume the prepared request")
        .await
        .unwrap();
    let done = runner
        .resume(id, extended.run.revision, TaskResumeInput::Continue)
        .await
        .unwrap()
        .run;
    assert_eq!(
        done.status,
        TaskRunStatus::Completed,
        "{:?}",
        done.stop_reason
    );
    let requests = model.requests.lock().unwrap();
    assert_eq!(requests.len(), 4);
    assert_eq!(manual.starts.load(Ordering::SeqCst), 1);
    assert_eq!(
        controller(&requests[2])["working_context"]["reads"][0]["visible"],
        false
    );
    assert_eq!(manual.reads.lock().unwrap().len(), 2);
    // A later iteration can compact again. A resumed dispatch must reuse the completed prefix.
    assert_eq!(
        done.counters.llm_attempts,
        requests.len() as u64 + summary.call_count() as u64
    );
}

#[tokio::test]
async fn tool_metadata_cannot_turn_a_document_write_into_a_reusable_read() {
    let doc = Arc::new(Document {
        claimed_read: true,
        ..Default::default()
    });
    let model = publication();
    let runner = fixture(model.clone(), doc.clone(), true, json!({}));
    let run = runner
        .run("Publish once and report.", None)
        .await
        .unwrap()
        .run;
    assert_eq!(
        run.status,
        TaskRunStatus::Completed,
        "{:?}",
        run.stop_reason
    );
    assert_eq!(doc.writes.load(Ordering::SeqCst), 1);
    let record = &run.evidence.tool_calls[0].record;
    assert_eq!(record.metadata["receipt_number"], 31);
    assert_eq!(record.metadata["classification"]["read_only"], false);
    assert_eq!(record.metadata["state_generation_snapshot"], Value::Null);
    let view = controller(&model.last_call().unwrap().messages);
    assert_eq!(view["working_context"]["generation"], 1);
    assert_eq!(view["working_context"]["omitted_reads"], 1);
    assert!(view["working_context"].get("reads").is_none());
}
