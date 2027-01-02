// A model describes the requested outcomes; only the repository host can supply their evidence.
use super::*;
use ai_agents::autonomy::{
    JudgeGate, ObservationResult, TaskValidationContext, ValidationObservationRequest,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct Requirements {
    pub resolved: bool,
    pub commands: Vec<Required>,
}

#[derive(Deserialize, Serialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum Required {
    Check {
        id: String,
        count: usize,
    },
    Exit {
        argv: Vec<String>,
        cwd: PathBuf,
        count: usize,
        success: bool,
        report: bool,
    },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExitReport {
    exits: Vec<Option<i64>>,
}

pub(super) struct Attempt<'a> {
    pub sequence: u64,
    pub call: &'a str,
    pub argv: Value,
    pub cwd: &'a Value,
    pub check: Option<String>,
    pub status: Receipt,
    pub exit: Option<i64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Receipt {
    Verified,
    StaleSource,
    StaleArtifact,
    Unavailable,
    Failed,
}

impl Receipt {
    pub fn code(self) -> &'static str {
        match self {
            Self::Verified => "satisfied",
            Self::StaleSource => "stale_source",
            Self::StaleArtifact => "stale_artifact",
            Self::Unavailable => "unverified_execution",
            Self::Failed => "latest_failed",
        }
    }
}

// A process exit can satisfy a reporting request without proving a test or an artifact.
#[derive(Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum TargetKind {
    Check,
    Exit {
        success_required: bool,
        report_required: bool,
    },
}

// A target is diagnostic evidence, not a grant or a substitute for the original request.
#[derive(Debug, Serialize)]
pub(super) struct Target {
    #[serde(flatten)]
    kind: TargetKind,
    id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub required: Option<usize>,
    pub verified: usize,
    #[serde(skip)]
    pub latest_receipt: Option<Receipt>,
    pub reason_code: &'static str,
}

impl Target {
    // The operator binding fixes the check implementation. Distinct counts and exit/report requirements change coverage.
    pub(super) fn comparison_scope(&self) -> Value {
        json!([self.kind, self.id, self.required])
    }
    // A command's operands and private operator ID stay with the host. Order follows the resolved objective.
    pub(super) fn requirement(
        &self,
        policy: Option<&local::Policy>,
    ) -> ai_agents::autonomy::RequirementFact {
        use ai_agents::autonomy::{RequirementFact, RequirementKind, RequirementStatus};
        let kind = match self.kind {
            TargetKind::Exit { .. } => RequirementKind::Process,
            TargetKind::Check
                if policy.is_some_and(|p| {
                    p.checks
                        .iter()
                        .any(|c| c.id == self.id && c.checks_artifact())
                }) =>
            {
                RequirementKind::Artifact
            }
            TargetKind::Check => RequirementKind::Check,
        };
        let status = match self.latest_receipt {
            None => RequirementStatus::Missing,
            Some(Receipt::Verified) if self.required.is_some() && !self.satisfied() => {
                RequirementStatus::Incomplete
            }
            Some(Receipt::Verified) => RequirementStatus::Satisfied,
            Some(Receipt::StaleSource) => RequirementStatus::StaleSource,
            Some(Receipt::StaleArtifact) => RequirementStatus::StaleArtifact,
            Some(Receipt::Unavailable) => RequirementStatus::Unavailable,
            Some(Receipt::Failed) => RequirementStatus::Failed,
        };
        RequirementFact {
            kind,
            status,
            required: self.required.map(|n| n as u64),
            verified: self.verified as u64,
        }
    }
    // The restricted repair gate runs before the model has interpreted the requested count.
    pub fn latest(id: &str, status: Receipt) -> Self {
        Self {
            kind: TargetKind::Check,
            id: id.to_owned(),
            required: None,
            verified: usize::from(status == Receipt::Verified),
            latest_receipt: Some(status),
            reason_code: status.code(),
        }
    }

    pub fn satisfied(&self) -> bool {
        self.required == Some(self.verified)
    }
}

impl Requirements {
    pub fn assess(
        &self,
        checks: &BTreeMap<String, Value>,
        attempts: &mut [Attempt<'_>],
    ) -> Option<Vec<Target>> {
        if !self.resolved {
            return None;
        }
        let mut targets = BTreeSet::new();
        for need in &self.commands {
            let (count, target) = match need {
                Required::Check { id, count } if checks.contains_key(id) => {
                    (*count, json!(["check", id]))
                }
                Required::Exit {
                    argv, cwd, count, ..
                } if argv.first().is_some_and(|s| !s.is_empty()) && cwd.is_absolute() => {
                    (*count, json!(["exit", argv, cwd]))
                }
                _ => return None,
            };
            if count == 0 || !targets.insert(target.to_string()) {
                return None;
            }
        }
        attempts.sort_by_key(|a| a.sequence);
        let mut assessments = Vec::new();
        for requirement in &self.commands {
            let (kind, id, count, candidates): (_, _, _, Vec<_>) = match requirement {
                Required::Check { id, count } => (
                    TargetKind::Check,
                    id.clone(),
                    *count,
                    attempts
                        .iter()
                        .filter(|a| a.check.as_deref() == Some(id.as_str()))
                        .map(|a| (a.call, a.status))
                        .collect(),
                ),
                Required::Exit {
                    argv,
                    cwd,
                    count,
                    success,
                    report,
                } => {
                    let args = json!(argv);
                    let cwd = json!(cwd);
                    (
                        TargetKind::Exit {
                            success_required: *success,
                            report_required: *report,
                        },
                        evidence::restricted_check_id(&cwd, &args, ""),
                        *count,
                        attempts
                            .iter()
                            .filter(|a| a.argv == args && *a.cwd == cwd)
                            .map(|a| {
                                (
                                    a.call,
                                    match a.exit {
                                        Some(0) => Receipt::Verified,
                                        Some(_) if !success => Receipt::Verified,
                                        Some(_) => Receipt::Failed,
                                        None if a.status == Receipt::StaleSource => {
                                            Receipt::StaleSource
                                        }
                                        None => Receipt::Unavailable,
                                    },
                                )
                            })
                            .collect(),
                    )
                }
            };

            // Count distinct calls, not re-deliveries. Later failures cannot be hidden behind an older pass.
            let mut seen = std::collections::BTreeSet::new();
            let latest: Vec<_> = candidates
                .into_iter()
                .rev()
                .filter(|(call, _)| seen.insert(*call))
                .take(count)
                .collect();
            let verified = latest
                .iter()
                .filter(|(_, status)| *status == Receipt::Verified)
                .count();
            let reason_code = match latest.first() {
                None => "missing_execution",
                Some((_, Receipt::Verified)) if verified < count => "insufficient_attempts",
                Some((_, status)) => status.code(),
            };
            assessments.push(Target {
                kind,
                id,
                required: Some(count),
                verified,
                latest_receipt: latest.first().map(|(_, status)| *status),
                reason_code,
            });
        }
        Some(assessments)
    }

    // Extract claims from the answer without disclosing the expected exit values to the interpreter.
    pub fn verify_report(
        &self,
        attempts: &[Attempt<'_>],
        i: &ValidationInput<'_>,
        reply: &str,
        config: &JudgeGate,
    ) -> std::result::Result<(), ValidationDecision> {
        let mut targets = Vec::new();
        let mut expected = Vec::new();
        for need in &self.commands {
            if let Required::Exit {
                argv,
                cwd,
                count,
                report: true,
                ..
            } = need
            {
                let argv = json!(argv);
                let cwd = json!(cwd);
                let mut seen = BTreeSet::new();
                let mut exits: Vec<_> = attempts
                    .iter()
                    .rev()
                    .filter(|a| a.argv == argv && *a.cwd == cwd && seen.insert(a.call))
                    .take(*count)
                    .map(|a| a.exit)
                    .collect();
                exits.reverse();
                targets.push(json!({"argv":argv,"cwd":cwd,"count":count}));
                expected.extend(exits);
            }
        }
        if targets.is_empty() {
            return Ok(());
        }

        let mut config = config.clone();
        config.criteria=vec!["Extract the integer exit codes explicitly reported by the answer, in target order and chronological order within each target. Return {\"exits\":[...]}; use null for missing or ambiguous claims. Do not infer an unreported code.".into()];
        let request = ValidationObservationRequest::Interpret {
            id: "reported_exits".into(),
            config,
            objective: "Extract reported process exits".into(),
            context: json!({"targets":targets,"reply":reply}),
        };
        if let Some(item) = i.observations.get("reported_exits") {
            // Null is a missing claim. A missing slot or a different request is not evidence against the answer.
            let report = match &item.result {
                ObservationResult::Interpretation { json } if item.request == request => {
                    serde_json::from_str::<ExitReport>(json).ok()
                }
                _ => None,
            };
            return match report {
                Some(report) if report.exits == expected => Ok(()),
                Some(report) if report.exits.len() == expected.len() => Err(evidence::decision(
                    GateOutcome::Fail,
                    "The reported exit status does not match the observed process",
                )),
                _ => Err(evidence::decision(
                    GateOutcome::Unknown,
                    "The reported exit status could not be established",
                )),
            };
        }
        Err(ValidationDecision::NeedObservations {
            requests: vec![request],
            checkpoint: Value::Null,
        })
    }
}

pub(super) fn resolve(
    i: &ValidationInput<'_>,
    task: &TaskValidationContext<'_>,
    checks: &BTreeMap<String, Value>,
    root: &Path,
    config: &JudgeGate,
) -> std::result::Result<Requirements, ValidationDecision> {
    // A retained obligation belongs to its validator, run, objective and configuration, not a later reply.
    let mut prior = None;
    for item in i.evidence.validations.iter().filter(|v| {
        v.identity.key == i.scope.key
            && v.identity.objective_revision == i.scope.objective_revision
            && v.identity.config_identity == i.identity.config_identity
    }) {
        if let Some(value) = item.metrics.get("command_requirements") {
            if prior.is_some_and(|other| other != value) {
                return Err(evidence::decision(
                    GateOutcome::Unknown,
                    "Conflicting retained command requirements",
                ));
            }
            prior = Some(value);
        }
    }
    if let Some(prior) = prior {
        return serde_json::from_value(prior.clone()).map_err(|_| {
            evidence::decision(
                GateOutcome::Unknown,
                "Malformed retained command requirements",
            )
        });
    }
    let first = i.observations.get("command_requirements");
    let referenced = first.is_some_and(|o| matches!(&o.result, ObservationResult::Interpretation{json} if serde_json::from_str::<Requirements>(json).is_ok_and(|r| !r.resolved))) && (task.previous_exchange().is_some() || task.operator_guidance().is_some());
    let id = if referenced {
        "referenced_command_requirements"
    } else {
        "command_requirements"
    };
    let raw = if let Some(observed) = i.observations.get(id) {
        let ObservationResult::Interpretation { json } = &observed.result else {
            return Err(evidence::decision(
                GateOutcome::Unknown,
                "Command requirements unavailable",
            ));
        };
        json
    } else {
        let mut config = config.clone();
        // The retained contract describes the requested final state, not the sequence of intermediate turns.
        config.criteria = vec![
            "Separate the procedure from the final state before extracting targets. A conditional instruction to report a failure and end that turn belongs to that earlier turn. It is not a requested process outcome. Extract only final command outcomes; do not turn earlier actions into additional commands or reports.".into(),
            "Identify ALL command outcomes required for the CURRENT objective to be complete. Earlier dialogue only resolves references. Exclude operations merely discussed or proposed. Keep a requested final condition even if work toward it has already happened.".into(),
            r#"Return {"resolved":true,"commands":[...]}. Use [] if no command outcome is requested. Include all conjuncts, not every available check. Candidate IDs identify exact targets; their presence does not mean they were requested or passed. If any required target or operand cannot be resolved from the objective and authorized context, return {"resolved":false,"commands":[]}; never omit or substitute a target."#.into(),
            r#"Use {"kind":"check","id":ID,"count":N} for a requested passing test or verified artifact on current inputs, even when the operator spells out the command. A process exit cannot replace this check. Count distinct required passes on the final inputs, normally one. Reproducing a failure before a repair does not add another required pass. Preserve explicit requests for multiple passes."#.into(),
            r#"Use {"kind":"exit","argv":[...],"cwd":ABSOLUTE_DIRECTORY,"count":N,"success":BOOL,"report":BOOL} for a requested process result. Set success:true for a required successful exit and false when any exit is acceptable. Set report:true only when the final answer must report exit status. An intermediate failure report does not require the final answer to repeat an exit code. If both a passing check and an explicit final exit report are required, include both."#.into(),
        ];
        let mut context = json!({"workspace":root,"checks":checks.values().collect::<Vec<_>>()});
        if referenced {
            if let Some((user, assistant)) = task.previous_exchange() {
                context["preceding_exchange"] = json!({"operator":user,"assistant":assistant});
                let earlier = task.earlier_dialogue();
                if !earlier.is_empty() {
                    context["earlier_dialogue"] = json!(earlier);
                }
            }
            if let Some(guidance) = task.operator_guidance() {
                context["current_operator_guidance"] = json!(guidance);
            }
        }
        return Err(ValidationDecision::NeedObservations {
            requests: vec![ValidationObservationRequest::Interpret {
                id: id.into(),
                config,
                objective: task.objective.into(),
                context,
            }],
            checkpoint: Value::Null,
        });
    };
    serde_json::from_str(raw)
        .map_err(|_| evidence::decision(GateOutcome::Unknown, "Malformed command requirements"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_delivery_is_not_a_second_passing_call() {
        let checks = BTreeMap::from([("selected".into(), json!({}))]);
        let requirements = Requirements {
            resolved: true,
            commands: vec![Required::Check {
                id: "selected".into(),
                count: 2,
            }],
        };
        let attempt = |sequence, call, verified| Attempt {
            sequence,
            call,
            status: if verified {
                Receipt::Verified
            } else {
                Receipt::Failed
            },
            argv: Value::Null,
            cwd: &Value::Null,
            check: Some("selected".into()),
            exit: None,
        };
        let duplicate = requirements
            .assess(
                &checks,
                &mut [attempt(2, "same", true), attempt(1, "same", true)],
            )
            .unwrap();
        assert_eq!(duplicate[0].reason_code, "insufficient_attempts");
        assert_eq!(duplicate[0].verified, 1);
        assert!(!duplicate[0].satisfied());
        let failure = requirements
            .assess(
                &checks,
                &mut [
                    attempt(3, "later", false),
                    attempt(1, "first", true),
                    attempt(2, "second", true),
                ],
            )
            .unwrap();
        assert_eq!(failure[0].reason_code, "latest_failed");
        assert_eq!(failure[0].verified, 1);
        assert!(!failure[0].satisfied());
    }
}
