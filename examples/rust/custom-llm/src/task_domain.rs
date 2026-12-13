// Application-owned domain integration shared by the embedded host and ordinary EvalRunner.
// Flow: authorized state/tool changes -> target revision -> pure validator/progress -> controller evidence.
// Replace Records and its domain predicates for your application; no core gate or executor changes are needed.
// Ordinary installation creates fresh state; configured restoration explicitly supplies the saved domain binding.

#[path = "task_corpus.rs"]
pub mod corpus;

use ai_agents::autonomy::*;
use ai_agents::tools::{Tool, ToolExecutionContext, ToolResult, ToolSafetyMetadata};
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
            configuration: json!({"corpus":corpus::VERSION}),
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
        || binding.configuration != json!({"corpus":corpus::VERSION})
    {
        return Err(AgentError::Config(
            "domain recovery implementation differs".into(),
        ));
    }
    let saved: DomainSnapshot = serde_json::from_value(binding.state.clone())?;
    if !saved.records["sources"]
        .as_array()
        .is_some_and(|values| values.iter().all(Value::is_string))
        || !saved.records["ticket"].is_string()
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
        "Update isolated records. source records the string supplied in value; resolve marks the ticket resolved; incident opens an escalation. report sets a JSON report, world sets a numeric level, code sets a source string. No command, network or filesystem effects."
    }
    fn input_schema(&self) -> Value {
        json!({"type":"object","additionalProperties":false,"properties":{
            "op":{"type":"string","enum":["source","resolve","incident","report","world","code"]},"value":{"description":"Required for source/code: a string; for world: a number; for report: the report object. Omit for resolve/incident."}},"required":["op"]})
    }
    // Admitted bodies change actual host state and revision; a model completion claim changes neither.
    async fn execute(&self, args: Value, _: ToolExecutionContext) -> ToolResult {
        let mut data = self.0.value.lock().expect("local fixture mutex");
        match args["op"].as_str() {
            Some("source") if args["value"].is_string() => data["sources"]
                .as_array_mut()
                .unwrap()
                .push(args["value"].clone()),
            Some("resolve") => data["ticket"] = json!("resolved"),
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
        let op = tool.executed_arguments["op"].as_str();
        let question = tool.canonical_id == "ask_user";
        if !question
            && !(tool.canonical_id == "domain" && matches!(op, Some("resolve" | "incident")))
        {
            continue;
        }
        if completed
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
                || !tool.executed_arguments["default"].is_null()
                || answer.selected.len() != 1
            {
                return false;
            }
            choice = answer.selected.into_iter().next();
        } else {
            let Ok(actual) = serde_json::from_str::<Value>(&tool.output) else {
                return false;
            };
            // These are exact option IDs in this recipe, not inferred intent from free text.
            completed = match (choice.as_deref(), op) {
                (Some("yes"), Some("resolve")) => {
                    actual["ticket"] == "resolved" && data["ticket"] == "resolved"
                }
                (Some("escalate"), Some("incident")) => {
                    actual["incident"]["status"] == "open" && data["incident"] == actual["incident"]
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
    Ok(DomainComponents {
        extensions,
        tools: vec![Arc::new(RecordTool(records)), catalog],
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
