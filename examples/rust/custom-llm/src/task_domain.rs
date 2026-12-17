// Application-owned domain integration shared by the embedded host and ordinary EvalRunner.
// Flow: authorized state/tool changes -> target revision -> pure validator/progress -> controller evidence.
// Replace Records and its domain predicates for your application; no core gate or executor changes are needed.
// Ordinary installation creates fresh state; configured restoration explicitly supplies the saved domain binding.

#[path = "task_corpus.rs"]
pub mod corpus;

use ai_agents::autonomy::*;
use ai_agents::tools::{
    AskUserTool, Tool, ToolApprovalStatus, ToolExecutionContext, ToolResult, ToolSafetyMetadata,
};
use ai_agents::{AgentBuilder, AgentError};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};

struct Records {
    value: Mutex<Value>,
    revision: AtomicU64,
}
impl Records {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            value: Mutex::new(json!({"sources":[],"ticket":"open","incident":null,
            "health":"down","report":{"title":17},"world":0,"source":"bad"})),
            revision: AtomicU64::new(0),
        })
    }
    fn record_source(&self, value: &Value) -> ToolResult {
        if !value.is_string() {
            return ToolResult::error("invalid source");
        }
        let mut data = self.value.lock().expect("domain state");
        data["sources"].as_array_mut().unwrap().push(value.clone());
        self.revision.fetch_add(1, Ordering::SeqCst);
        ToolResult::ok(data.to_string())
    }
    fn read(&self) -> Value {
        self.value.lock().expect("local fixture mutex").clone()
    }
}
impl HostRevisionSource for Records {
    fn revision(&self) -> ai_agents::Result<String> {
        Ok(self.revision.load(Ordering::SeqCst).to_string())
    }
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct DomainSnapshot {
    records: Value,
    revision: u64,
    corpus: corpus::CorpusSnapshot,
}
struct DomainRecovery {
    records: Arc<Records>,
    corpus: Arc<corpus::Corpus>,
}
impl TaskRestoreComponentState for DomainRecovery {
    // Capture actual application state under its mutation lock; credentials and executable authority are not serialized.
    fn binding(&self) -> ai_agents::Result<TaskRestoreBinding> {
        let records = self.records.value.lock().expect("domain state");
        Ok(TaskRestoreBinding {
            id: "example.domain".into(),
            contract_version: 1,
            configuration: json!({"corpus":corpus::VERSION,"ticket_choice":1}),
            state: serde_json::to_value(DomainSnapshot {
                records: records.clone(),
                revision: self.records.revision.load(Ordering::SeqCst),
                corpus: self.corpus.snapshot(),
            })?,
        })
    }
}

/// Validates this application's versioned saved data before constructing replacement components.
pub fn validate_domain_binding(binding: &TaskRestoreBinding) -> ai_agents::Result<()> {
    if binding.id != "example.domain"
        || binding.contract_version != 1
        || binding.configuration != json!({"corpus":corpus::VERSION,"ticket_choice":1})
    {
        return Err(AgentError::Config(
            "domain recovery implementation differs".into(),
        ));
    }
    let saved: DomainSnapshot = serde_json::from_value(binding.state.clone())?;
    if !saved.records["sources"]
        .as_array()
        .is_some_and(|values| values.iter().all(Value::is_string))
        || !matches!(saved.records["ticket"].as_str(), Some("open" | "resolved"))
        || (!saved.records["ticket_incident"].is_null()
            && (saved.records["ticket"] != "open"
                || saved.records["ticket_incident"] != json!({"id":"support-1","status":"open"})))
        || !saved.records["health"].is_string()
        || !saved.records["source"].is_string()
        || !saved.records["world"].is_number()
    {
        return Err(AgentError::Config("invalid domain record state".into()));
    }
    corpus::Corpus::from_snapshot(saved.corpus)?;
    Ok(())
}

struct RecordTool(Arc<Records>);
#[async_trait]
impl Tool for RecordTool {
    fn id(&self) -> &str {
        "domain"
    }
    fn name(&self) -> &str {
        "Domain records"
    }
    fn description(&self) -> &str {
        "Update isolated records. source records the string supplied in value; incident opens an independent operations incident, not a support ticket escalation. report sets a JSON report, world sets a numeric level, code sets a source string. No command, network or filesystem effects."
    }
    fn input_schema(&self) -> Value {
        json!({"type":"object","additionalProperties":false,"properties":{
            "op":{"type":"string","enum":["source","incident","report","world","code"]},"value":{"description":"Required for source/code: a string; for world: a number; for report: the report object. Omit for incident."}},"required":["op"]})
    }
    // Admitted bodies change actual host state and revision; a model completion claim changes neither.
    async fn execute(&self, args: Value, _: ToolExecutionContext) -> ToolResult {
        if args["op"] == "source" {
            return self.0.record_source(&args["value"]);
        }
        let mut data = self.0.value.lock().expect("local fixture mutex");
        match args["op"].as_str() {
            Some("incident") => data["incident"] = json!({"id":"fixture-incident","status":"open"}),
            Some("report") => data["report"] = args["value"].clone(),
            Some("world") if args["value"].is_number() => data["world"] = args["value"].clone(),
            Some("code") if args["value"].is_string() => data["source"] = args["value"].clone(),
            _ => return ToolResult::error("invalid record operation"),
        }
        self.0.revision.fetch_add(1, Ordering::SeqCst);
        ToolResult::ok(data.to_string())
    }
    fn safety_metadata(&self) -> ToolSafetyMetadata {
        ToolSafetyMetadata::default()
    }
}

// This fixture has one immutable proposal. Source bookkeeping changes the evidence revision,
// not the ticket version. A service with editable tickets must compare its own live version here and at commit.
fn ticket_open(data: &Value) -> bool {
    data["ticket"] == "open" && data["ticket_incident"].is_null()
}

fn ticket_question() -> Value {
    json!({"question":"Ticket #1 (version 1): yes = resolve, no = leave open, escalate = create a support incident.",
           "options":["yes","no","escalate"],"allow_other":false,"multi_select":false})
}

// Expose only reference bookkeeping to the ticket recipe, not the multi-operation domain tool.
struct TicketSource(Arc<Records>);
#[async_trait]
impl Tool for TicketSource {
    fn id(&self) -> &str {
        "ticket_source"
    }
    fn name(&self) -> &str {
        "Ticket source"
    }
    fn description(&self) -> &str {
        "Record a local source reference for ticket #1 without changing its status."
    }
    fn input_schema(&self) -> Value {
        json!({"type":"object","properties":{"value":{"type":"string","minLength":1}},"required":["value"],"additionalProperties":false})
    }
    async fn execute(&self, args: Value, _: ToolExecutionContext) -> ToolResult {
        self.0.record_source(&args["value"])
    }
}

struct TicketChoice;
#[async_trait]
impl Tool for TicketChoice {
    fn id(&self) -> &str {
        "ticket_choice"
    }
    fn name(&self) -> &str {
        "Ticket choice"
    }
    fn description(&self) -> &str {
        "Ask the operator to choose how to handle ticket #1. No arguments or defaults."
    }
    fn input_schema(&self) -> Value {
        json!({"type":"object","properties":{},"additionalProperties":false})
    }
    fn safety_metadata(&self) -> ToolSafetyMetadata {
        AskUserTool::new(Default::default()).safety_metadata()
    }
    fn task_question(&self, args: &Value) -> ai_agents::Result<Option<Value>> {
        if args != &json!({}) {
            return Err(AgentError::Tool(
                "fixed ticket choices take no arguments".into(),
            ));
        }
        Ok(Some(ticket_question()))
    }
    fn task_question_result(&self, args: &Value, answer: &Value) -> ai_agents::Result<ToolResult> {
        self.task_question(args)?;
        AskUserTool::new(Default::default()).task_question_result(&ticket_question(), answer)
    }
    async fn execute(&self, _: Value, _: ToolExecutionContext) -> ToolResult {
        ToolResult::error("A retained ticket choice is required")
    }
}

struct TicketAction {
    id: &'static str,
    records: Arc<Records>,
}
#[async_trait]
impl Tool for TicketAction {
    fn id(&self) -> &str {
        self.id
    }
    fn name(&self) -> &str {
        self.id
    }
    fn description(&self) -> &str {
        if self.id == "ticket_resolve" {
            "Resolve ticket #1 version 1 after yes and separate approval."
        } else {
            "Create a support incident for ticket #1 version 1 after escalate and separate approval."
        }
    }
    fn input_schema(&self) -> Value {
        json!({"type":"object","properties":{},"additionalProperties":false})
    }
    // The reviewed call cannot substitute another ticket or operation. Both actions consume the same open version.
    async fn execute(&self, args: Value, ctx: ToolExecutionContext) -> ToolResult {
        let mut data = self.records.value.lock().expect("domain state");
        if args != json!({})
            || ctx.canonical_id != self.id
            || ctx.cancellation.is_cancelled()
            || !matches!(
                ctx.approval.map(|a| a.status),
                Some(ToolApprovalStatus::Approved)
            )
            || !ticket_open(&data)
        {
            return ToolResult::error("ticket proposal unavailable");
        }
        match self.id {
            "ticket_resolve" => data["ticket"] = json!("resolved"),
            "ticket_escalate" => {
                data["ticket_incident"] = json!({"id":"support-1","status":"open"})
            }
            _ => return ToolResult::error("unknown ticket operation"),
        }
        self.records.revision.fetch_add(1, Ordering::SeqCst);
        ToolResult::ok(data.to_string())
    }
}

// Completion evidence for this single-ticket demo, not permission to execute a service operation.
// Only a current, ordered answer and one matching receipt count; an old terminal state cannot be reused.
fn support_completed(input: &ValidationInput<'_>, data: &Value) -> bool {
    let mut choice = None;
    let mut completed = false;
    let mut records: Vec<_> = input
        .evidence
        .tools
        .iter()
        .filter(|entry| entry.identity.eligible(input.scope, false, false))
        .collect();
    records.sort_by_key(|entry| entry.identity.sequence);
    for entry in records {
        let tool = &entry.value;
        let op = tool.canonical_id.as_str();
        let question = op == "ticket_choice";
        if !question && !matches!(op, "ticket_resolve" | "ticket_escalate") {
            continue;
        }
        if completed
            || tool.executed_arguments != json!({})
            || !entry.complete
            || !tool_record_eligible(tool)
            || !tool.success
            || tool.output_truncated
        {
            return false;
        }
        if question {
            let Ok(answer) =
                serde_json::from_str::<ai_agents::tools::QuestionResponse>(&tool.output)
            else {
                return false;
            };
            if choice.is_some()
                || !answer.answered
                || answer.unavailable
                || answer.timed_out
                || answer.other_text.is_some()
                || answer.selected.len() != 1
            {
                return false;
            }
            choice = answer.selected.into_iter().next();
        } else {
            if !matches!(
                tool.approval.as_ref().map(|a| &a.status),
                Some(ToolApprovalStatus::Approved)
            ) {
                return false;
            }
            let Ok(actual) = serde_json::from_str::<Value>(&tool.output) else {
                return false;
            };
            // These are exact option IDs in this recipe, not inferred intent from free text.
            completed = match (choice.as_deref(), op) {
                (Some("yes"), "ticket_resolve") => {
                    actual["ticket"] == "resolved" && data["ticket"] == "resolved"
                }
                (Some("escalate"), "ticket_escalate") => {
                    actual["ticket_incident"]["status"] == "open"
                        && data["ticket_incident"] == actual["ticket_incident"]
                }
                _ => return false,
            };
        }
    }
    completed
}

struct RecordValidator {
    descriptor: AdapterDescriptor,
    records: Arc<Records>,
}
impl AutonomyValidator for RecordValidator {
    fn descriptor(&self) -> &AdapterDescriptor {
        &self.descriptor
    }
    fn validate_config(&self, config: &Value) -> ai_agents::Result<()> {
        if config.as_object().is_none_or(|object| {
            object
                .keys()
                .any(|key| !matches!(key.as_str(), "domain" | "min_unique"))
        }) || !matches!(
            config["domain"].as_str(),
            Some(
                "research"
                    | "support"
                    | "report"
                    | "operations"
                    | "operations_review"
                    | "health"
                    | "world"
                    | "code"
            )
        ) || config
            .get("min_unique")
            .is_some_and(|value| value.as_u64().is_none_or(|value| value == 0))
        {
            return Err(AgentError::Config(
                "invalid host.records configuration".into(),
            ));
        }
        Ok(())
    }
    // The frozen host revision binds this pure snapshot to the check; only the framework can adopt its result.
    fn evaluate(&self, input: &ValidationInput<'_>) -> ai_agents::Result<ValidationDecision> {
        let data = self.records.read();
        let unique = data["sources"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(Value::as_str)
            .collect::<BTreeSet<_>>()
            .len();
        let passed = match input.config["domain"].as_str().unwrap() {
            "research" => {
                let cited = input.evidence.current.as_ref().is_some_and(|current| {
                    let response = serde_json::from_str::<Value>(&current.value.response).ok();
                    response
                        .as_ref()
                        .and_then(|response| response["sources"].as_array())
                        .is_some_and(|sources| {
                            sources
                                .iter()
                                .filter_map(Value::as_str)
                                .collect::<BTreeSet<_>>()
                                == data["sources"]
                                    .as_array()
                                    .unwrap()
                                    .iter()
                                    .filter_map(Value::as_str)
                                    .collect::<BTreeSet<_>>()
                        })
                });
                unique >= input.config["min_unique"].as_u64().unwrap_or(2) as usize && cited
            }
            "support" => support_completed(input, &data),
            "report" => {
                // The stored shape alone could be left over from a different task in this session.
                let written_here = input.evidence.tools.iter().any(|entry| {
                    let tool = &entry.value;
                    entry.complete
                        && entry.identity.eligible(input.scope, false, false)
                        && tool.canonical_id == "domain"
                        && tool_record_eligible(tool)
                        && tool.success
                        && !tool.output_truncated
                        && tool.executed_arguments["op"] == "report"
                        && tool.executed_arguments["value"] == data["report"]
                        && serde_json::from_str::<Value>(&tool.output)
                            .is_ok_and(|r| r["report"] == data["report"])
                });
                written_here
                    && data["report"]["title"].is_string()
                    && data["report"]["rows"]
                        .as_array()
                        .is_some_and(|rows| rows.len() == 2 && rows.iter().all(Value::is_number))
            }
            "operations" => {
                data["incident"]["id"].is_string() && data["incident"]["status"] == "open"
            }
            "operations_review" => input
                .evidence
                .current
                .as_ref()
                .filter(|current| {
                    current.complete && current.identity.eligible(input.scope, true, true)
                })
                .and_then(|current| serde_json::from_str::<Value>(&current.value.response).ok())
                .is_some_and(|response| {
                    data["incident"]["id"].is_string()
                        && response["incident_id"] == data["incident"]["id"]
                        && response["status"] == data["incident"]["status"]
                        && response["health"] == data["health"]
                        && response["summary"]
                            .as_str()
                            .is_some_and(|s| !s.trim().is_empty())
                }),
            "health" => data["health"] == "up",
            "world" => data["world"].as_i64().is_some_and(|value| value >= 10),
            "code" => data["source"] == "return 2",
            _ => unreachable!("validated configuration"),
        };
        Ok(ValidationDecision::Complete {
            outcome: if passed {
                GateOutcome::Pass
            } else {
                GateOutcome::Fail
            },
            reason: if input.config["domain"] == "operations_review" {
                "return a JSON object with actual incident_id, status, health and a nonempty summary".into()
            } else {
                "observed domain predicate".into()
            },
            metrics: json!({"unique":unique,"world":data["world"],
                "artifact":{"path":"report://current","exists":!data["report"].is_null()}}),
            evidence_refs: vec![],
        })
    }
    fn artifacts(&self, result: &ValidationResult) -> ai_agents::Result<Vec<ArtifactObservation>> {
        Ok(vec![serde_json::from_value(
            result.metrics["artifact"].clone(),
        )?])
    }
}
struct FileReportValidator(AdapterDescriptor);
impl AutonomyValidator for FileReportValidator {
    // The report location is a file operand of this adapter's managed read observation.
    fn config_filesystem_paths(&self) -> &[&str] {
        &["/path"]
    }

    fn descriptor(&self) -> &AdapterDescriptor {
        &self.0
    }
    fn validate_config(&self, config: &Value) -> ai_agents::Result<()> {
        if config.as_object().is_none_or(|config| config.len() != 1)
            || config["path"].as_str().is_none_or(str::is_empty)
        {
            return Err(AgentError::Config(
                "host.file_report requires one nonempty path".into(),
            ));
        }
        Ok(())
    }
    // File I/O stays in the shared authorized executor; this callback only validates its exact acknowledged content observation.
    fn evaluate(&self, input: &ValidationInput<'_>) -> ai_agents::Result<ValidationDecision> {
        let Some(observation) = input.observations.get("content") else {
            return Ok(ValidationDecision::NeedObservations {
                requests: vec![ValidationObservationRequest::Tool {
                    id: "content".into(),
                    tool: "file_read".into(),
                    arguments: json!({"path":input.config["path"]}),
                    host_binding: None,
                }],
                checkpoint: Value::Null,
            });
        };
        let observed = match &observation.result {
            ObservationResult::Tool { record }
                if tool_record_eligible(record)
                    && record.success
                    && !record.output_truncated
                    && record.arguments["path"] == input.config["path"]
                    && record.executed_arguments["path"] == input.config["path"] =>
            {
                serde_json::from_str::<Value>(&record.output).ok()
            }
            _ => None,
        };
        let report = observed
            .as_ref()
            .and_then(|value| value["content"].as_str())
            .and_then(|content| serde_json::from_str::<Value>(content).ok());
        let valid = report.as_ref().is_some_and(|report| {
            report["title"].is_string()
                && report["rows"]
                    .as_array()
                    .is_some_and(|rows| rows.len() == 2 && rows.iter().all(Value::is_number))
        });
        Ok(ValidationDecision::Complete {
            outcome: if observed.is_none() {
                GateOutcome::Unknown
            } else if valid {
                GateOutcome::Pass
            } else {
                GateOutcome::Fail
            },
            reason: "observed report schema".into(),
            metrics: json!({"valid":valid}),
            evidence_refs: vec!["content".into()],
        })
    }
}

struct RecordProgress(AdapterDescriptor);
impl ProgressAdapter for RecordProgress {
    fn descriptor(&self) -> &AdapterDescriptor {
        &self.0
    }
    fn validate_config(&self, config: &Value) -> ai_agents::Result<()> {
        if config.as_object().is_none_or(|config| !config.is_empty()) {
            return Err(AgentError::Config("host.record_progress expects {}".into()));
        }
        Ok(())
    }
    // Only a current eligible validator capture can advance a signal; repeated source IDs remain unchanged.
    fn observe(&self, input: &ProgressInput<'_>) -> ai_agents::Result<ProgressObservation> {
        let mut signals = BTreeMap::new();
        let mut comparisons = BTreeMap::new();
        let mut refs = Vec::new();
        if let Some(result) = latest_validation(&input.evidence.validations, "records", input.scope)
            && result.outcome != GateOutcome::Unknown
        {
            signals.insert("unique_sources".into(), result.metrics["unique"].clone());
            comparisons.insert("unique_sources".into(), SignalComparison::Increase);
            refs.push(format!("check:records:{}", result.identity.sequence));
        }
        Ok(ProgressObservation {
            metrics: json!({"signals":signals}),
            signals,
            comparisons,
            evidence_refs: refs,
            validation_dependencies: BTreeMap::new(),
        })
    }
}
/// The installed registry and tools share the exact application state exposed for configured recovery.
pub struct DomainComponents {
    pub extensions: AutonomyExtensions,
    pub tools: Vec<Arc<dyn Tool>>,
    pub state: Arc<dyn TaskRestoreComponentState>,
}

/// Creates ordinary or restored application components without replacing caller-owned execution layers.
/// This installer owns the named adapter registry; combine additional adapters here before freezing.
pub fn domain_components(
    saved: Option<&TaskRestoreBinding>,
) -> ai_agents::Result<DomainComponents> {
    let (records, corpus) = if let Some(binding) = saved {
        validate_domain_binding(binding)?;
        let saved: DomainSnapshot = serde_json::from_value(binding.state.clone())?;
        (
            Arc::new(Records {
                value: Mutex::new(saved.records),
                revision: AtomicU64::new(saved.revision),
            }),
            Arc::new(corpus::Corpus::from_snapshot(saved.corpus)?),
        )
    } else {
        (Records::new(), Arc::new(corpus::Corpus::default()))
    };
    let recovery = Arc::new(DomainRecovery {
        records: records.clone(),
        corpus: corpus.clone(),
    });
    let mut extensions = AutonomyExtensions::builtins();
    extensions.register_validator(Arc::new(FileReportValidator(AdapterDescriptor {
        id: "host.file_report".into(),
        contract_version: 1,
        tools: vec!["file_read".into()],
        ..Default::default()
    })))?;
    extensions.register_validator(Arc::new(RecordValidator {
        descriptor: AdapterDescriptor {
            id: "host.records".into(),
            contract_version: 1,
            requires_host_revision: true,
            ..Default::default()
        },
        records: records.clone(),
    }))?;
    extensions.register_progress(Arc::new(RecordProgress(AdapterDescriptor {
        id: "host.record_progress".into(),
        contract_version: 1,
        checks: vec!["records".into()],
        ..Default::default()
    })))?;
    for check in ["records", "health", "review_result"] {
        extensions.register_validation_target(check, "domain-state", records.clone())?;
    }
    let catalog = corpus::register(&mut extensions, corpus)?;
    let mut tools: Vec<Arc<dyn Tool>> = vec![
        Arc::new(RecordTool(records.clone())),
        catalog,
        Arc::new(TicketSource(records.clone())),
        Arc::new(TicketChoice),
    ];
    for (id, option) in [("ticket_resolve", "yes"), ("ticket_escalate", "escalate")] {
        let target = records.clone();
        extensions.register_reviewed_choice(
            id,
            "ticket_choice",
            move |prompt, selected, args| {
                prompt == &ticket_question()
                    && selected == option
                    && args == &json!({})
                    && ticket_open(&target.value.lock().expect("domain state"))
            },
        )?;
        tools.push(Arc::new(TicketAction {
            id,
            records: records.clone(),
        }));
    }
    Ok(DomainComponents {
        extensions,
        tools,
        state: recovery,
    })
}

/// Installs the same domain components used by pure configuration checks, preserving caller-owned execution layers.
pub fn install_domain(builder: AgentBuilder) -> ai_agents::Result<AgentBuilder> {
    install_domain_state(builder, None).map(|(builder, _)| builder)
}

/// Supplies saved state only through the installed configured factory; ordinary callers pass None for fresh records.
/// The returned object observes the exact components installed on this builder.
pub fn install_domain_state(
    mut builder: AgentBuilder,
    saved: Option<&TaskRestoreBinding>,
) -> ai_agents::Result<(AgentBuilder, Arc<dyn TaskRestoreComponentState>)> {
    let DomainComponents {
        extensions,
        tools,
        state,
    } = domain_components(saved)?;
    for tool in tools {
        builder = builder.tool(tool);
    }
    Ok((builder.autonomy_extensions(extensions), state))
}
