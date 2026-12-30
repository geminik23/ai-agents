//! Compact, validator-selected facts for the coordinator's next main request.

use super::*;
use ai_agents_core::{AgentError, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::sync::Arc;

/// The type of an obligation, independent of the language, tool or workflow that produces it.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum RequirementKind {
    /// A domain assertion such as a named test.
    Check,
    /// A process outcome, which need not establish a successful check.
    Process,
    /// A verified output of the requested work.
    Artifact,
    /// A requested change to the target.
    Change,
    /// A required statement in the answer.
    Response,
    /// An observation required by the task.
    Observation,
}

/// What the host established about one requirement at validation time.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum RequirementStatus {
    /// All required occurrences were verified.
    Satisfied,
    /// The required operation or answer is missing.
    Missing,
    /// Some of the requested occurrences still need evidence.
    Incomplete,
    /// The current check produced a definite negative result.
    Failed,
    /// The source changed after the check.
    StaleSource,
    /// The artifact changed after the check.
    StaleArtifact,
    /// The available evidence cannot establish a result.
    Unavailable,
}

/// An adapter-approved fact in the order of the task's requirements.
/// Neither an observed count nor a reported failure grants a tool call.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RequirementFact {
    /// What was checked.
    pub kind: RequirementKind,
    /// A structural verdict, never a free-form reason or an expected answer.
    pub status: RequirementStatus,
    /// Number of distinct required outcomes, when established.
    pub required: Option<u64>,
    /// Number of qualifying occurrences on the checked version.
    pub verified: u64,
}

/// A validator-approved public explanation, independent of the permission to act on it.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ValidationReason {
    /// A required operation has no verified result yet.
    MissingEvidence,
    /// Some of the requested repetitions are still missing.
    InsufficientAttempts,
    /// The last required check definitively failed on the current target.
    CheckFailed,
    /// A requested change is not yet present.
    MissingChange,
    /// The source has changed since an earlier observation.
    StaleSource,
    /// The checked artifact has been replaced.
    StaleArtifact,
    /// The verified effect still needs to be reported.
    MissingReport,
    /// A reported value disagrees with a confirmed result.
    ReportMismatch,
    /// Verification is inconclusive or a required observation is unavailable.
    Unverified,
    /// The task has multiple incompatible requirements for the next action.
    ConflictingRequirements,
}

/// Explicit disclosure by an installed validator to the next primary request only.
/// Builders can select confirmed read observations without copying their arguments or output.
#[derive(Default, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskWorkingContext {
    requirements: Vec<RequirementFact>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reason: Option<ValidationReason>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    reads: Vec<ReadSelection>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    lookups: Vec<OutputSelection>,
}

// A selection names only the producing observation. A serialized reference cannot select another output.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct OutputSelection {
    sequence: u64,
    stream: String,
    start_line: usize,
    limit: usize,
}

// These are references into the host's acknowledged transcript, not arguments for a new tool call.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReadSelection {
    sequence: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    lines: Option<[u64; 2]>,
}

impl TaskWorkingContext {
    /// Select public structural facts. The runtime rejects an oversized required set before dispatch.
    pub fn new(requirements: Vec<RequirementFact>) -> Self {
        Self {
            requirements,
            ..Default::default()
        }
    }

    /// Include a public cause with current evidence. This never sets or widens the rework ceiling.
    pub fn with_reason(mut self, reason: ValidationReason) -> Self {
        self.reason = Some(reason);
        self
    }

    /// Request an advisory line lookup for an earlier producer, without reading or repeating it.
    /// Use a captured stream (text, stdout or stderr), a one-based start and a positive line limit.
    /// The host must permit the original output and the selected primary model. Ordinary reader policy still applies.
    pub fn with_output_lines(
        mut self,
        sequence: u64,
        stream: &str,
        start_line: usize,
        limit: usize,
    ) -> Self {
        self.lookups.push(OutputSelection {
            sequence,
            stream: stream.into(),
            start_line,
            limit,
        });
        self
    }

    /// Identify an acknowledged tool observation by its evaluation sequence, never by a model-supplied ID.
    /// The host must have verified the exact requested range, source revision and current disclosure policy.
    /// Only the selected observation's presence in the final request is reported. No call is authorized or suppressed.
    pub fn with_read(mut self, sequence: u64) -> Self {
        self.reads.push(ReadSelection {
            sequence,
            lines: None,
        });
        self
    }

    /// Select a complete one-based inclusive line range verified by this host.
    /// The model receives the range and its visibility, never the path or file contents from this selection.
    pub fn with_lines(mut self, sequence: u64, first: u64, last: u64) -> Self {
        self.reads.push(ReadSelection {
            sequence,
            lines: Some([first, last]),
        });
        self
    }
}

// A bounded ephemeral view. Checkpoints retain the original acknowledged evidence, never a second transcript.
pub(crate) struct WorkingSet {
    pub(crate) view: Value,
    pub(crate) scope: EvaluationScope,
    pub(crate) targets: Arc<dyn TaskFinalAdmission>,
    pub(crate) epoch: u64,
    pub(crate) reads: Vec<WorkingRead>,
    pub(crate) lookups: Vec<Value>,
}

// Selected by a revision-bound host, then compared with the exact run's model-facing transcript after compaction.
pub(crate) struct WorkingRead {
    pub(crate) sequence: u64,
    pub(crate) tool: String,
    pub(crate) canonical: String,
    pub(crate) call: String,
    pub(crate) policy: u64,
    pub(crate) registry: u64,
    pub(crate) control: u64,
    pub(crate) state: Option<u64>,
    lines: Option<[u64; 2]>,
    unique_prompt_result: bool,
    output: String,
}

impl BoundAutonomyProfile {
    // Select the last acknowledged cycle of this objective and stage.
    // Rebind on capacity or guidance resume instead of inheriting a previous disclosure from the checkpoint.
    pub(crate) fn working_context(
        &self,
        scope: &EvaluationScope,
        evidence: &EvaluationEvidence,
        prior: &TaskCheckpointPayload,
        epoch: u64,
    ) -> Result<Option<WorkingSet>> {
        let Some(record) = prior
            .evidence
            .records
            .iter()
            .rev()
            .find(|r| r.origin == "controller")
        else {
            return Ok(None);
        };
        if record.run_id != scope.key.run_id
            || record.sequence.checked_add(1) != Some(scope.cycle)
            || record.stage != scope.stage
            || record.data["scope"]["objective_revision"] != scope.objective_revision
        {
            return Ok(None);
        }
        let mut checks = Vec::new();
        let mut explain = false;
        let mut reads = Vec::new();
        let mut omitted = 0usize;
        let mut lookups = Vec::new();
        let mut total = 0usize;
        for (index, check) in self.checks.iter().enumerate() {
            if !check.available
                || !check.check.required.unwrap_or(true)
                || check
                    .stage
                    .as_ref()
                    .is_some_and(|s| Some(s) != scope.stage.as_ref())
            {
                continue;
            }
            let id = &check.check.id;
            let Some(result) = evidence
                .validations
                .iter()
                .filter(|r| {
                    r.check_id == *id
                        && r.identity.key == scope.key
                        && r.identity.objective_revision == scope.objective_revision
                })
                .max_by_key(|r| (r.identity.cycle, r.identity.sequence))
            else {
                continue;
            };
            let identity = &result.identity;
            if identity.cycle != record.sequence
                || identity.stage != scope.stage
                || identity.config_identity != check.config_identity
                || identity.attempt.is_none()
                || identity.attempt.as_ref() != scope.validation_attempts.get(id)
                || identity.target.as_deref() != self.extensions.validation_target(id)
            {
                continue;
            }
            let Some(context) = check
                .adapter
                .working_context(check.check.config.as_ref().unwrap_or(&Value::Null), result)
            else {
                continue;
            };
            // The adapter may select data, never replace the validation sealed in the controller journal.
            let source = serde_json::to_value(result)?;
            if !record.data["validations"]
                .as_array()
                .is_some_and(|r| r.contains(&source))
            {
                return Err(TaskRunStorageError::InvalidCheckpoint.into());
            }
            let eligible = latest_validation(&evidence.validations, id, scope)
                .is_some_and(|r| std::ptr::eq(r, result));
            let mut entry = json!({
                "check": index + 1,
                "checked_cycle": identity.cycle,
                "checked_generation": identity.mutation_generation,
                "current": eligible,
            });
            // The host token may identify a private path or revision. Only compare opaque values internally.
            if let Some(target) = &identity.target
                && let Some(checked) = &identity.target_revision
                && let Some(current) = scope.target_revisions.get(target)
            {
                let version = |revision: &str| {
                    evidence
                        .validations
                        .iter()
                        .filter(|r| {
                            r.identity.key == scope.key
                                && r.identity.objective_revision == scope.objective_revision
                                && r.identity.target.as_ref() == Some(target)
                        })
                        .position(|r| r.identity.target_revision.as_deref() == Some(revision))
                        .map(|i| i + 1)
                };
                entry["checked_version"] = json!(version(checked));
                entry["current_version"] = json!(version(current));
            }
            if eligible {
                total = total.saturating_add(context.requirements.len());
                if total > 32
                    || context.requirements.iter().any(|r| {
                        r.required.is_some_and(|n| {
                            n == 0
                                || r.verified > n
                                || (r.verified == n) != (r.status == RequirementStatus::Satisfied)
                        })
                    })
                {
                    return Err(AgentError::Config(
                        "invalid or excessive working context requirements".into(),
                    ));
                }
                entry["outcome"] = json!(result.outcome);
                entry["requirements"] = json!(context.requirements);
                if result.outcome == GateOutcome::Fail
                    && let Some(reason) = context.reason
                {
                    entry["reason"] = json!(reason);
                    // A verified comparison belongs only to this check and this exact acknowledged result.
                    if self.attempt_check() == Some(id.as_str())
                        && let Some(observation) = evidence.progress.as_ref()
                        && observation.complete
                        && observation.identity.eligible(scope, false, true)
                        && observation.identity.cycle == identity.cycle
                        && observation.identity.validation_dependencies.get(id)
                            == Some(&result.proof_identity()?)
                        && let Some(summary) =
                            super::attempts::public_comparison(&observation.value)
                    {
                        entry["attempt"] = summary;
                    }
                    explain = true;
                }
                for selection in context.reads {
                    if reads.len() + lookups.len() >= 8 || identity.target_revision.is_none() {
                        omitted += 1;
                        continue;
                    }
                    if let Some(read) = select_read(evidence, scope, selection) {
                        reads.push(read);
                    } else {
                        omitted += 1;
                    }
                }
                for selected in context.lookups {
                    if reads.len() + lookups.len() < 8
                        && let Some(args) = select_output(evidence, scope, selected)
                    {
                        lookups.push(args);
                    } else {
                        omitted += 1;
                    }
                }
            } else {
                // A newer target, upstream proof or mutation revokes all old details, even a previous success.
                entry["outcome"] = json!("recheck_required");
            }
            checks.push(entry);
        }
        if checks.is_empty() {
            return Ok(None);
        }
        let mut view = json!({
            "objective_revision":scope.objective_revision,
            "generation":scope.mutation_generation,
            "checks":checks
        });
        // The combined controller decision can be narrower than any one adapter's suggestion.
        // Never turn an individual diagnosis into an operation, or reveal the set of candidate fingerprints.
        if explain && let Some(data) = record.data.get("rework") {
            let class = match serde_json::from_value::<ValidationRework>(data["work"].clone())? {
                ValidationRework::Response => "response_only",
                ValidationRework::Evidence(_)
                    if data["attempts"] == prior.counters.tool_attempts =>
                {
                    "one_evidence_attempt"
                }
                ValidationRework::Evidence(_) => "evidence_attempt_used",
                ValidationRework::Repair => "repair",
                ValidationRework::Clarify => "clarify",
                ValidationRework::Stop => "stop",
            };
            view["rework_ceiling"] = json!(class);
        }
        if omitted != 0 {
            view["omitted_reads"] = json!(omitted);
        }
        if !reads.is_empty() {
            view["reads"] = json!(
                reads
                    .iter()
                    .map(|r| {
                        // Reserve the larger boolean until the final provider history is known.
                        let mut item = json!({"sequence":r.sequence,"visible":false});
                        if let Some(range) = r.lines {
                            item["lines"] = json!(range);
                        }
                        item
                    })
                    .collect::<Vec<_>>()
            );
        }
        if !lookups.is_empty() {
            view["lookups"] = json!(lookups);
        }
        if serde_json::to_vec(&view)?.len() > 8192 {
            return Err(AgentError::Config(
                "working context exceeds its request bound".into(),
            ));
        }
        Ok(Some(WorkingSet {
            view,
            scope: scope.clone(),
            epoch,
            reads,
            lookups,
            targets: Arc::new(super::host_evidence::HostEvidenceAdmission {
                extensions: self.extensions.clone(),
                scope: scope.clone(),
            }),
        }))
    }
}

// Both display paths require one unambiguous, acknowledged result from this coordinator.
fn selected_operation<'a>(
    evidence: &'a EvaluationEvidence,
    scope: &EvaluationScope,
    sequence: u64,
) -> Option<&'a ai_agents_core::ToolExecutionRecord> {
    let mut selected = evidence
        .tools
        .iter()
        .filter(|obs| obs.identity.sequence == sequence);
    let obs = selected.next()?;
    let record = &obs.value;
    (selected.next().is_none()
        && obs.complete
        && obs.identity.eligible(scope, false, true)
        && obs.identity.stage == scope.stage
        && tool_record_eligible(record)
        && record.success
        && matches!(record.source, ai_agents_core::ToolCallSource::Model)
        && record.metadata.get("_task_runtime_id")?.as_str()? == scope.key.agent_id
        && record.metadata.get("_task_child_operation")?.is_null()
        && !evidence
            .tools
            .iter()
            .any(|other| !std::ptr::eq(other, obs) && other.value.call_id == record.call_id))
    .then_some(record)
}

// Only the host-issued reference is a candidate. The current output store must still bind it to a live source.
fn select_output(
    evidence: &EvaluationEvidence,
    scope: &EvaluationScope,
    request: OutputSelection,
) -> Option<Value> {
    let record = selected_operation(evidence, scope, request.sequence)?;
    let receipt = record.metadata.get("_retained_output")?;
    let reference = receipt["output_ref"].as_str()?;
    if receipt["capture"] != "complete"
        || reference.len() != 36
        || !matches!(request.stream.as_str(), "text" | "stdout" | "stderr")
        || request.start_line == 0
        || request.limit == 0
    {
        return None;
    }
    Some(
        json!({"ref":reference,"stream":request.stream,"start_line":request.start_line,"limit":request.limit}),
    )
}

// A source version must come from the validator. The ordinary tool envelope only identifies the attempted operation.
fn select_read(
    evidence: &EvaluationEvidence,
    scope: &EvaluationScope,
    selection: ReadSelection,
) -> Option<WorkingRead> {
    let ReadSelection { sequence, lines } = selection;
    if lines.is_some_and(|[first, last]| first == 0 || first > last) {
        return None;
    }
    let record = selected_operation(evidence, scope, sequence)?;
    if record.output_truncated
        || record.metadata.get("classification")?["read_only"] != true
        || record.metadata.contains_key("_retained_output")
        || crate::runtime::tool_output::READERS.contains(&record.canonical_id.as_str())
        || record.output.is_empty()
    {
        return None;
    }
    Some(WorkingRead {
        sequence,
        tool: record.requested_name.clone(),
        canonical: record.canonical_id.clone(),
        call: record.call_id.clone(),
        lines,
        policy: record.policy_version,
        registry: record.registry_version,
        control: record.runtime_config_version,
        state: serde_json::from_value(record.metadata.get("state_generation_snapshot")?.clone())
            .ok()?,
        // A different scope or range can return identical text and survive compaction in place of this one.
        unique_prompt_result: !evidence.tools.iter().any(|other| {
            !std::ptr::eq(&other.value, record)
                && other.value.requested_name == record.requested_name
                && other.value.output == record.output
        }),
        output: record.output.clone(),
    })
}

impl WorkingRead {
    // A summary, reference or identical user quotation is not a delivered tool result.
    // Native history supplies a call ID. For the prompt protocol the original result must be unambiguous.
    pub(crate) fn visible(&self, messages: &[ai_agents_core::ChatMessage], run: &str) -> bool {
        messages
            .iter()
            .filter(|msg| {
                if !matches!(
                    msg.role,
                    ai_agents_core::Role::Function | ai_agents_core::Role::Tool
                ) || msg
                    .provenance
                    .as_ref()
                    .is_none_or(|p| p.run_id != run || p.operator_input)
                    || msg.name.as_deref() != Some(&self.tool)
                {
                    return false;
                }
                match ai_agents_core::decode_native_tool_result_markers(&msg.content) {
                    Ok(Some(results)) => results.iter().any(|r| {
                        r.id() == self.call
                            && r.tool() == self.tool
                            && r.output()
                                == &serde_json::from_str::<Value>(&self.output)
                                    .unwrap_or_else(|_| Value::String(self.output.clone()))
                    }),
                    Ok(None) => self.unique_prompt_result && msg.content == self.output,
                    Err(_) => false,
                }
            })
            .take(2)
            .count()
            == 1
    }
}

// An unrelated result may have identical bytes and be the only message left after compaction.
#[test]
fn read_presence_requires_the_same_owner_and_unambiguous_source() {
    use super::evaluation_tests::{identity, record, scope};
    use ai_agents_core::{ChatMessage, ToolCall, ToolCallSource, encode_native_tool_result_marker};
    let scope = scope();
    let mut value = record("catalog", json!({"section":7}), json!({"line":"same"}));
    value.source = ToolCallSource::Model;
    value
        .metadata
        .insert("_task_runtime_id".into(), json!(scope.key.agent_id));
    value
        .metadata
        .insert("_task_child_operation".into(), Value::Null);
    value
        .metadata
        .insert("classification".into(), json!({"read_only":true}));
    value
        .metadata
        .insert("state_generation_snapshot".into(), Value::Null);
    let mut evidence = EvaluationEvidence::default();
    let mut line = ChatMessage::function("catalog", &value.output);
    line.provenance = Some(ai_agents_core::message::MessageProvenance {
        run_id: scope.key.run_id.clone(),
        operator_input: false,
    });
    evidence.tools.push(ScopedObservation {
        identity: identity(&scope),
        complete: true,
        value,
    });
    let selection = ReadSelection {
        sequence: 1,
        lines: Some([7, 7]),
    };
    let first = select_read(&evidence, &scope, selection.clone()).unwrap();
    assert!(first.visible(std::slice::from_ref(&line), "run"));
    assert!(!first.visible(std::slice::from_ref(&line), "other"));
    assert!(!first.visible(&[ChatMessage::system(&line.content)], "run"));
    let mut other = evidence.tools[0].clone();
    other.identity.sequence = 2;
    other.value.executed_arguments = json!({"section":8});
    other.value.call_id = "other".into();
    evidence.tools.push(other);
    let ambiguous = select_read(&evidence, &scope, selection.clone()).unwrap();
    assert!(!ambiguous.visible(std::slice::from_ref(&line), "run"));
    for chosen in &evidence.tools {
        let tool = &chosen.value;
        line.content = encode_native_tool_result_marker(
            &ToolCall {
                id: tool.call_id.clone(),
                name: tool.requested_name.clone(),
                arguments: tool.executed_arguments.clone(),
            },
            tool.model_output_value(),
        )
        .unwrap();
        assert_eq!(
            ambiguous.visible(std::slice::from_ref(&line), "run"),
            chosen.identity.sequence == 1
        );
    }
    evidence.tools[0].value.output_truncated = true;
    assert!(select_read(&evidence, &scope, selection.clone()).is_none());
    evidence.tools[0].value.output_truncated = false;
    evidence.tools[0].identity.objective_revision += 1;
    assert!(select_read(&evidence, &scope, selection).is_none());
}
