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
    pub verified: bool,
    pub exit: Option<i64>,
}

impl Requirements {
    pub fn matches(
        &self,
        checks: &BTreeMap<String, Value>,
        attempts: &mut [Attempt<'_>],
    ) -> Option<bool> {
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
        for requirement in &self.commands {
            let (count, candidates): (usize, Vec<_>) = match requirement {
                Required::Check { id, count } => (
                    *count,
                    attempts
                        .iter()
                        .filter(|a| a.check.as_deref() == Some(id.as_str()))
                        .map(|a| (a.call, a.verified))
                        .collect(),
                ),
                Required::Exit {
                    argv,
                    cwd,
                    count,
                    success,
                    ..
                } => {
                    let args = json!(argv);
                    let cwd = json!(cwd);
                    (
                        *count,
                        attempts
                            .iter()
                            .filter(|a| a.argv == args && *a.cwd == cwd)
                            .map(|a| (a.call, a.exit.is_some_and(|e| !success || e == 0)))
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
            if latest.len() != count || latest.iter().any(|(_, ok)| !ok) {
                return Some(false);
            }
        }
        Some(true)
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
        if let Some(item) = i.observations.get("reported_exits") {
            return match &item.result {
                ObservationResult::Interpretation { json }
                    if serde_json::from_str::<ExitReport>(json)
                        .is_ok_and(|report| report.exits == expected) =>
                {
                    Ok(())
                }
                _ => Err(evidence::decision(
                    GateOutcome::Fail,
                    "The reported exit status does not match the observed process",
                )),
            };
        }
        let mut config = config.clone();
        config.criteria=vec!["Extract the integer exit codes explicitly reported by the answer, in target order and chronological order within each target. Return {\"exits\":[...]}; use null for missing or ambiguous claims. Do not infer an unreported code.".into()];
        Err(ValidationDecision::NeedObservations {
            requests: vec![ValidationObservationRequest::Interpret {
                id: "reported_exits".into(),
                config,
                objective: "Extract reported process exits".into(),
                context: json!({"targets":targets,"reply":reply}),
            }],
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
        config.criteria = vec![r#"Describe ALL command outcomes required NOW by the operator, not operations merely discussed, proposed or already performed. Earlier dialogue only resolves references. Return {"resolved":true,"commands":[...]}. Use [] if no command outcome is requested. Use {"kind":"check","id":ID,"count":N} for a requested passing check on the current inputs, or {"kind":"exit","argv":[...],"cwd":ABSOLUTE_DIRECTORY,"count":N,"success":BOOL,"report":BOOL} for a process result. Candidate IDs identify exact targets; their presence does not mean they were requested or passed. An unknown required target stays unresolved; never omit it or substitute a different target. Set report:true when the exit status must be reported in the answer. Use success:false for truthful exit reporting regardless of status; true only for a requested successful exit. Do not substitute exit success for a test or artifact. Each entry describes the latest N distinct requested invocations, normally 1. Include all conjuncts, not every available check. Resolve exact operands from the objective and authorized context; if not resolvable return {"resolved":false,"commands":[]}."#.into()];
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
            verified,
            argv: Value::Null,
            cwd: &Value::Null,
            check: Some("selected".into()),
            exit: None,
        };
        assert_eq!(
            requirements.matches(
                &checks,
                &mut [attempt(2, "same", true), attempt(1, "same", true)]
            ),
            Some(false)
        );
        assert_eq!(
            requirements.matches(
                &checks,
                &mut [
                    attempt(3, "later", false),
                    attempt(1, "first", true),
                    attempt(2, "second", true)
                ]
            ),
            Some(false)
        );
    }
}
