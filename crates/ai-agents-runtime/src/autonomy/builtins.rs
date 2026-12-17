//! Built-in pure validators request I/O from the managed observation driver.

use super::*;
use ai_agents_core::autonomy::{JudgeGate, PathAssertion};
use ai_agents_core::{AgentError, Result};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CommandConfig {
    command: String,
    #[serde(default)]
    cwd: Option<String>,
    #[serde(default)]
    expected_exit: i32,
    #[serde(default)]
    timeout_ms: Option<u64>,
    #[serde(default)]
    host_binding: Option<String>,
}
#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct DiagnosticsConfig {
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    severity: Option<String>,
    #[serde(default)]
    host_binding: Option<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ArtifactConfig {
    path: String,
    #[serde(default)]
    host_binding: Option<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EvidenceConfig {
    assertion: PathAssertion,
    #[serde(default)]
    validator: Option<String>,
}

// Only these validators require the corresponding installed host operation rather than an ordinary callable tool.
pub(crate) fn fixed_host_operation(adapter: &str) -> Option<&'static str> {
    match adapter {
        "builtin.command" => Some("command"),
        "builtin.diagnostics" => Some("diagnostics"),
        _ => None,
    }
}

pub struct BuiltinValidator {
    descriptor: AdapterDescriptor,
    kind: String,
}
impl BuiltinValidator {
    /// Descriptors declare exactly the observations each built-in may request.
    pub fn new(kind: &str) -> Self {
        Self {
            descriptor: AdapterDescriptor {
                id: format!("builtin.{kind}"),
                contract_version: 1,
                checks: vec![],
                tools: if kind == "artifact" {
                    vec!["file_info".into()]
                } else if matches!(kind, "command" | "diagnostics") {
                    vec![kind.into()]
                } else {
                    vec![]
                },
                needs_judge: kind == "judge",
                ..Default::default()
            },
            kind: kind.into(),
        }
    }
}
// Conflicting process fields or explicit not-started/uncertain work cannot turn an otherwise eligible command record into completion proof.
// Legacy observations without execution state retain their existing exit/timeout predicate; this check never grants execution authority.
pub(super) fn command_output_consistent(output: &Value) -> bool {
    let timeout_consistent = output
        .get("timed_out")
        .is_none_or(|value| value.as_bool() == Some(false));
    let success_consistent = match output.get("success") {
        None => true,
        Some(value) => match (
            value.as_bool(),
            output.get("exit_code").and_then(Value::as_i64),
        ) {
            (Some(success), Some(code)) => success == (code == 0),
            (Some(_), None) => true,
            _ => false,
        },
    };
    let execution_consistent = output
        .get("execution_state")
        .is_none_or(|value| matches!(value.as_str(), Some("finished" | "unspecified")));
    timeout_consistent && success_consistent && execution_consistent
}

// Result caps may be lowered by policy without changing the query, but narrowed severity or changed paths cannot prove the original check.
// Direct gates can ask about any severity, so only an actual canonical all-severity query supplies their shared observation.
// Match the tool's ASCII case normalization without relaxing the fixed host permit's separate exact-argument contract.
pub(super) fn diagnostics_query_matches(
    requested: &Value,
    record: &ai_agents_core::ToolExecutionRecord,
) -> bool {
    record.canonical_id == "diagnostics"
        && requested.get("path").and_then(Value::as_str).unwrap_or(".")
            == record
                .executed_arguments
                .get("path")
                .and_then(Value::as_str)
                .unwrap_or(".")
        && requested
            .get("severity")
            .and_then(Value::as_str)
            .unwrap_or("all")
            .eq_ignore_ascii_case("all")
        && record
            .executed_arguments
            .get("severity")
            .and_then(Value::as_str)
            .unwrap_or("all")
            .eq_ignore_ascii_case("all")
}

// Both completion consumers count the same recognized severities and reject contradictory explicit totals.
// Missing count remains compatible with existing host observations, but malformed data never becomes a zero count.
pub(super) fn diagnostics_counts(
    output: &Value,
) -> Option<std::collections::BTreeMap<String, usize>> {
    let mut counts = std::collections::BTreeMap::from([
        ("error".into(), 0),
        ("warning".into(), 0),
        ("info".into(), 0),
        ("hint".into(), 0),
        ("all".into(), 0),
    ]);
    for item in output.get("diagnostics")?.as_array()? {
        let severity = item.get("severity")?.as_str()?;
        if severity == "all" {
            return None;
        }
        *counts.get_mut(severity)? += 1;
        *counts.get_mut("all")? += 1;
    }
    if output
        .get("count")
        .is_some_and(|count| count.as_u64() != Some(counts["all"] as u64))
    {
        return None;
    }
    Some(counts)
}

impl AutonomyValidator for BuiltinValidator {
    /// Implementations cannot change identity after registry binding.
    fn descriptor(&self) -> &AdapterDescriptor {
        &self.descriptor
    }
    // These operands are passed to the command runner or filesystem observation tool.
    fn config_filesystem_paths(&self) -> &[&str] {
        match self.kind.as_str() {
            "command" => &["/cwd"],
            "diagnostics" | "artifact" => &["/path"],
            _ => &[],
        }
    }
    /// Framework-owned built-in config remains strict; command timeouts must fit the shared executor's accepted range.
    fn validate_config(&self, config: &Value) -> Result<()> {
        bounded_value(config, 16_384)?;
        match self.kind.as_str() {
            "command" => {
                let config: CommandConfig = serde_json::from_value(config.clone())
                    .map_err(|_| AgentError::Config("invalid command validator config".into()))?;
                if config.command.trim().is_empty() {
                    return Err(AgentError::Config("empty validation command".into()));
                }
                if config.timeout_ms.is_some_and(|timeout| {
                    timeout == 0 || timeout > ai_agents_core::MAX_TOOL_TIMEOUT_MS
                }) {
                    return Err(AgentError::Config(
                        "invalid validation command timeout".into(),
                    ));
                }
            }
            "diagnostics" => {
                let config: DiagnosticsConfig =
                    serde_json::from_value(config.clone()).map_err(|_| {
                        AgentError::Config("invalid diagnostics validator config".into())
                    })?;
                if config.severity.as_ref().is_some_and(|s| {
                    !matches!(s.as_str(), "error" | "warning" | "info" | "hint" | "all")
                }) {
                    return Err(AgentError::Config("invalid diagnostic severity".into()));
                }
            }
            "judge" => {
                let config: JudgeGate = serde_json::from_value(config.clone())
                    .map_err(|_| AgentError::Config("invalid judge config".into()))?;
                ai_agents_core::autonomy::CompletionGate::Judge(config)
                    .validate()
                    .map_err(AgentError::Config)?;
            }
            "artifact" => {
                let config: ArtifactConfig = serde_json::from_value(config.clone())?;
                if config.path.trim().is_empty() || config.path.len() > 4096 {
                    return Err(AgentError::Config("invalid artifact path".into()));
                }
            }
            "evidence" => {
                let config: EvidenceConfig = serde_json::from_value(config.clone())
                    .map_err(|_| AgentError::Config("invalid evidence validator config".into()))?;
                ai_agents_core::autonomy::CompletionGate::ContextPath(config.assertion)
                    .validate()
                    .map_err(AgentError::Config)?;
            }
            _ => return Err(AgentError::Config("unknown builtin validator".into())),
        }
        Ok(())
    }
    /// Denied, unavailable, partial and stale observations cannot become passing validation.
    /// A configured command timeout belongs to the same original operation as its command and working directory.
    /// Truncated command and diagnostics envelopes cannot establish original response validity; malformed untruncated hosts remain errors.
    /// Diagnostics must retain their canonical all-severity query, not just compatible JSON from modified arguments or a fallback.
    fn evaluate(&self, input: &ValidationInput<'_>) -> Result<ValidationDecision> {
        self.validate_config(input.config)?;
        let complete = |outcome, metrics| ValidationDecision::Complete {
            outcome,
            reason: match outcome {
                GateOutcome::Pass => "verified",
                GateOutcome::Fail => "validation_failed",
                GateOutcome::Unknown => "observation_unavailable",
            }
            .into(),
            metrics,
            evidence_refs: input.observations.keys().cloned().collect(),
        };
        if self.kind == "evidence" {
            let config: EvidenceConfig = serde_json::from_value(input.config.clone())?;
            let root = if let Some(id) = config.validator {
                latest_validation(&input.evidence.validations, &id, input.scope)
                    .filter(|r| r.outcome != GateOutcome::Unknown)
                    .map(|r| json!({"metrics":r.metrics}))
            } else {
                input
                    .evidence
                    .current
                    .as_ref()
                    .filter(|o| o.complete && o.identity.eligible(input.scope, true, true))
                    .map(|o| o.value.context.clone())
            };
            return Ok(complete(
                root.as_ref().map_or(GateOutcome::Unknown, |root| {
                    match_path(root, &config.assertion)
                }),
                json!({}),
            ));
        }
        if let Some(observation) = input.observations.get("observe") {
            return match (&*self.kind, &observation.result) {
                ("artifact", ObservationResult::Tool { record }) => {
                    let config: ArtifactConfig = serde_json::from_value(input.config.clone())?;
                    let output: Value = serde_json::from_str(&record.output).unwrap_or(Value::Null);
                    let valid = super::evidence::executed(record)
                        && record.success
                        && !record.output_truncated
                        && record.canonical_id == "file_info"
                        && record
                            .executed_arguments
                            .get("path")
                            .and_then(Value::as_str)
                            == Some(config.path.as_str())
                        && output.get("path").and_then(Value::as_str) == Some(config.path.as_str());
                    let Some(exists) = output
                        .get("exists")
                        .and_then(Value::as_bool)
                        .filter(|_| valid)
                    else {
                        return Ok(complete(GateOutcome::Unknown, json!({})));
                    };
                    Ok(complete(
                        if exists {
                            GateOutcome::Pass
                        } else {
                            GateOutcome::Fail
                        },
                        json!({"artifact":{"path":config.path,"exists":exists}}),
                    ))
                }
                ("command", ObservationResult::Tool { record }) => {
                    if !super::evidence::executed(record) {
                        return Ok(complete(GateOutcome::Unknown, json!({})));
                    }
                    let config: CommandConfig = serde_json::from_value(input.config.clone())?;
                    let output: Value = serde_json::from_str(&record.output).map_err(|_| {
                        if record.output_truncated {
                            AgentError::Config(
                                "command observation exceeded the output limit; original result validity is unknown".into(),
                            )
                        } else {
                            AgentError::Config("malformed command observation output".into())
                        }
                    })?;
                    let code = output.get("exit_code").and_then(Value::as_i64);
                    let unchanged = record
                        .executed_arguments
                        .get("command")
                        .and_then(Value::as_str)
                        == Some(&config.command)
                        && record.executed_arguments.get("cwd").and_then(Value::as_str)
                            == Some(config.cwd.as_deref().unwrap_or("."))
                        && record
                            .executed_arguments
                            .get("argv")
                            .is_none_or(|v| v.as_array().is_some_and(Vec::is_empty))
                        && record
                            .executed_arguments
                            .get("env")
                            .is_none_or(|v| v.as_object().is_some_and(serde_json::Map::is_empty))
                        && config.timeout_ms.is_none_or(|timeout| {
                            record
                                .executed_arguments
                                .get("timeout_ms")
                                .and_then(Value::as_u64)
                                == Some(timeout)
                        });
                    let eligible = unchanged
                        && command_output_consistent(&output)
                        && super::evidence::executed(record)
                        && record.canonical_id == "command"
                        && output.get("termination").and_then(Value::as_str) == Some("exited")
                        && !record.output_truncated;
                    Ok(complete(
                        if !eligible || code.is_none() {
                            GateOutcome::Unknown
                        } else if code == Some(i64::from(config.expected_exit)) {
                            GateOutcome::Pass
                        } else {
                            GateOutcome::Fail
                        },
                        json!({"exit_code":code}),
                    ))
                }
                ("diagnostics", ObservationResult::Tool { record }) => {
                    let config: DiagnosticsConfig = serde_json::from_value(input.config.clone())?;
                    if !super::evidence::executed(record) {
                        return Ok(complete(GateOutcome::Unknown, json!({})));
                    }
                    let output: Value = serde_json::from_str(&record.output).map_err(|_| {
                        if record.output_truncated {
                            AgentError::Config(
                                "diagnostics observation exceeded the output limit; original result validity is unknown".into(),
                            )
                        } else {
                            AgentError::Config("malformed diagnostics observation output".into())
                        }
                    })?;
                    let available = output.get("available").and_then(Value::as_bool) == Some(true)
                        && output.get("truncated").and_then(Value::as_bool) == Some(false)
                        && output.get("message").is_none_or(Value::is_null);
                    let Some(_) = output.get("diagnostics").and_then(Value::as_array) else {
                        return Ok(complete(GateOutcome::Unknown, json!({})));
                    };
                    let requested =
                        json!({"path": config.path.as_deref().unwrap_or("."), "severity":"all"});
                    if !diagnostics_query_matches(&requested, record) {
                        return Ok(complete(GateOutcome::Unknown, json!({})));
                    }
                    if !available
                        || !super::evidence::executed(record)
                        || !record.success
                        || record.output_truncated
                    {
                        return Ok(complete(GateOutcome::Unknown, json!({})));
                    }
                    let counts = diagnostics_counts(&output).ok_or_else(|| {
                        AgentError::Config("invalid diagnostic observation item".into())
                    })?;
                    let count = counts[config.severity.as_deref().unwrap_or("error")];
                    Ok(complete(
                        if count == 0 {
                            GateOutcome::Pass
                        } else {
                            GateOutcome::Fail
                        },
                        json!({"count":count}),
                    ))
                }
                ("judge", ObservationResult::Judge { score }) => {
                    let config: JudgeGate = serde_json::from_value(input.config.clone())?;
                    Ok(complete(
                        if *score >= config.pass_threshold.unwrap_or(0.8) {
                            GateOutcome::Pass
                        } else {
                            GateOutcome::Fail
                        },
                        json!({"score":score,"judge_config_identity":canonical_identity(&serde_json::to_value(&config)?)?}),
                    ))
                }
                _ => Err(AgentError::Config(
                    "builtin observation kind mismatch".into(),
                )),
            };
        }
        let request = match self.kind.as_str() {
            "artifact" => {
                let config: ArtifactConfig = serde_json::from_value(input.config.clone())?;
                ValidationObservationRequest::Tool {
                    id: "observe".into(),
                    tool: "file_info".into(),
                    arguments: json!({"path":config.path}),
                    host_binding: config.host_binding,
                }
            }
            "command" => {
                let config: CommandConfig = serde_json::from_value(input.config.clone())?;
                let mut arguments = json!({"command":config.command,"cwd":config.cwd.unwrap_or_else(|| ".".into())});
                if let Some(timeout) = config.timeout_ms {
                    arguments["timeout_ms"] = json!(timeout);
                }
                ValidationObservationRequest::Tool {
                    id: "observe".into(),
                    tool: "command".into(),
                    arguments,
                    host_binding: config.host_binding,
                }
            }
            "diagnostics" => {
                let config: DiagnosticsConfig = serde_json::from_value(input.config.clone())?;
                ValidationObservationRequest::Tool {
                    id: "observe".into(),
                    tool: "diagnostics".into(),
                    arguments: json!({"path":config.path.unwrap_or_else(|| ".".into()),"severity":"all","max_results":200}),
                    host_binding: config.host_binding,
                }
            }
            "judge" => {
                let config: JudgeGate = serde_json::from_value(input.config.clone())?;
                let Some(current) = input
                    .evidence
                    .current
                    .as_ref()
                    .filter(|o| o.complete && o.identity.eligible(input.scope, true, true))
                else {
                    return Ok(complete(GateOutcome::Unknown, json!({})));
                };
                ValidationObservationRequest::Judge {
                    id: "observe".into(),
                    config,
                    response: current.value.response.clone(),
                    objective: "Evaluate the configured criteria".into(),
                }
            }
            _ => return Err(AgentError::Config("unknown observation builtin".into())),
        };
        Ok(ValidationDecision::NeedObservations {
            requests: vec![request],
            checkpoint: json!({"requested":true}),
        })
    }

    /// Only a verified file-info result projects existence; an unknown or malformed observation supplies no artifact proof.
    fn artifacts(&self, result: &ValidationResult) -> Result<Vec<ArtifactObservation>> {
        if self.kind != "artifact" || result.outcome == GateOutcome::Unknown {
            return Ok(Vec::new());
        }
        Ok(vec![serde_json::from_value(
            result.metrics["artifact"].clone(),
        )?])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // An absent timeout preserves existing validation while explicit values stay within executor bounds.
    #[test]
    fn command_validator_checks_optional_timeout_bounds() {
        let validator = BuiltinValidator::new("command");
        assert!(
            validator
                .validate_config(&json!({"command":"check"}))
                .is_ok()
        );
        assert!(
            validator
                .validate_config(&json!({"command":"check","timeout_ms":45000}))
                .is_ok()
        );
        assert!(
            validator
                .validate_config(&json!({"command":"check","timeout_ms":0}))
                .is_err()
        );
        assert!(
            validator
                .validate_config(
                    &json!({"command":"check","timeout_ms":ai_agents_core::MAX_TOOL_TIMEOUT_MS + 1})
                )
                .is_err()
        );
    }
}
