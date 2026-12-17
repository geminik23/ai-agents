//! Restrictions from acknowledged required checks, independent of the model's proposed next action.

use super::*;
use ai_agents_core::Result;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

/// An exact operation fingerprint, not a tool grant or an executable command.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
pub struct ReworkCall(String);

impl ReworkCall {
    /// Bind a canonical tool and all its normalized arguments without copying operands into controller messages.
    pub fn new(tool: &str, arguments: &Value) -> Result<Self> {
        let canonical = canonical_identity(&serde_json::json!([tool, arguments]))?;
        Ok(Self(format!("{:x}", Sha256::digest(canonical.as_bytes()))))
    }
}

/// The next safe work class for a failed required validation. This never changes completion or grants authority.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ValidationRework {
    /// A historical requirement can no longer be satisfied in this objective.
    Stop,
    /// Require clarification or stop. Guidance alone cannot authorize a tool.
    Clarify,
    /// Revise the response using existing evidence only.
    Response,
    /// Allow one of the missing exact operations, then require another validation before further effects.
    Evidence(BTreeSet<ReworkCall>),
    /// Actual repair is needed under the existing host, tool and approval policies.
    Repair,
}

// Capacity, progress and lifecycle decisions share a single interpretation of the selected policy.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ReworkDisposition {
    Irreversible,
    Stop(TaskRunStatus, &'static str),
    Guidance,
    Continue,
}

impl ValidationRework {
    // Lifecycle transitions have their own bounded repair contract. Missing prerequisites still apply.
    pub(super) fn disposition(
        &self,
        policy: Option<&PrematureFinishConfig>,
        transition: bool,
        exhausted: bool,
    ) -> Option<ReworkDisposition> {
        use ReworkDisposition::{Continue, Guidance, Stop};
        if matches!(self, Self::Stop) {
            return Some(ReworkDisposition::Irreversible);
        }
        if transition && !matches!(self, Self::Clarify) {
            return None;
        }
        Some(match self.action(policy) {
            PrematureFinishAction::SummarizeAndStop => Stop(
                TaskRunStatus::Incomplete,
                match self {
                    Self::Clarify => "validation_needs_input",
                    _ => "premature_finish",
                },
            ),
            PrematureFinishAction::Fail => Stop(TaskRunStatus::Failed, "premature_finish"),
            PrematureFinishAction::Continue if exhausted => {
                Stop(TaskRunStatus::LimitReached, "continuation_capacity")
            }
            PrematureFinishAction::Continue => Continue,
            PrematureFinishAction::AskUser => Guidance,
        })
    }

    // A missing prerequisite takes precedence over response editing. Conflicting action classes cannot widen scope.
    fn combine(self, other: Self) -> Self {
        use ValidationRework::*;
        match (self, other) {
            (Stop, _) | (_, Stop) => Stop,
            (Clarify, _) | (_, Clarify) => Clarify,
            (Response, next) | (next, Response) => next,
            (Evidence(mut a), Evidence(b)) => {
                a.extend(b);
                Evidence(a)
            }
            (Repair, Repair) => Repair,
            _ => Clarify,
        }
    }

    // YAML chooses how to proceed within the ceiling. It cannot turn an uncertain result into automatic execution.
    pub(super) fn action(&self, policy: Option<&PrematureFinishConfig>) -> PrematureFinishAction {
        use PrematureFinishAction::*;
        let fallback = policy.and_then(|p| p.action).unwrap_or(Continue);
        let actions = policy.and_then(|p| p.rework.as_ref());
        match self {
            Self::Stop => SummarizeAndStop,
            Self::Clarify if fallback == Continue => SummarizeAndStop,
            Self::Clarify => fallback,
            Self::Response => actions.and_then(|a| a.response).unwrap_or(fallback),
            Self::Evidence(_) => actions.and_then(|a| a.evidence).unwrap_or(fallback),
            Self::Repair => actions.and_then(|a| a.repair).unwrap_or(fallback),
        }
    }
}

impl BoundAutonomyProfile {
    // Only the actual installed adapter can interpret its own eligible result. No diagnostic strings are executable.
    pub(super) fn rework(
        &self,
        scope: &EvaluationScope,
        evidence: &EvaluationEvidence,
        prior: &TaskCheckpointPayload,
    ) -> (Option<ValidationRework>, BTreeSet<String>) {
        // Remember which checks imposed the ceiling, not all checks that might run in a later stage.
        // A deferred or stale owner cannot release its restriction just because another check ran.
        let previous = restriction(
            prior
                .evidence
                .records
                .iter()
                .filter(|r| r.origin == "controller")
                .map(|r| &r.data),
            scope.objective_revision,
        )
        .map(|(_, work)| work);
        let mut owners = BTreeSet::new();
        let work = self
            .checks
            .iter()
            .filter(|c| c.check.required.unwrap_or(true))
            .filter_map(|check| {
                let id = &check.check.id;
                let result = latest_validation(&evidence.validations, id, scope)
                    .filter(|r| r.identity.cycle == scope.cycle);
                if result.is_some_and(|r| r.outcome == GateOutcome::Pass) {
                    return None;
                }
                let classified = result.and_then(|r| check.adapter.rework(r));
                // Older decisions have no owner list. Require fresh proof rather than guessing ownership.
                if classified.is_none()
                    && !previous.is_some_and(|p| {
                        p["checks"]
                            .as_array()
                            .is_none_or(|ids| ids.is_empty() || ids.iter().any(|v| v == id))
                    })
                {
                    return None;
                }
                owners.insert(id.clone());
                let (Some(result), Some(work)) = (result, classified) else {
                    return Some(ValidationRework::Clarify);
                };
                Some(match work {
                    _ if result.outcome == GateOutcome::Unknown => ValidationRework::Clarify,
                    ValidationRework::Evidence(ref calls) if calls.is_empty() => {
                        ValidationRework::Clarify
                    }
                    _ => work,
                })
            })
            .reduce(ValidationRework::combine);
        (work, owners)
    }
}

// The controller record is append-only and shared across pause, process reconstruction and descendant attempts.
// Old objectives retain their audit history, never their restrictions or their authority to perform an operation.
pub(super) fn restriction<'a>(
    records: impl DoubleEndedIterator<Item = &'a Value>,
    goal: u64,
) -> Option<(&'a Value, &'a Value)> {
    let data = records
        .rev()
        .find(|data| data.get("scope").is_some() && data.get("decision").is_some())?;
    if data["scope"]["objective_revision"] != goal {
        return None;
    }
    data.get("rework").map(|work| (&data["scope"], work))
}

// Admission is serialized with accounting. A retry, sibling or resumed batch cannot spend the same evidence slot twice.
pub(super) fn permits(
    value: &Value,
    attempts: u64,
    tool: &str,
    args: &Value,
    dispatched: bool,
) -> bool {
    match serde_json::from_value::<ValidationRework>(value["work"].clone()) {
        Ok(ValidationRework::Repair) => true,
        Ok(ValidationRework::Evidence(calls)) => {
            value["attempts"]
                .as_u64()
                .and_then(|n| n.checked_add(u64::from(dispatched)))
                == Some(attempts)
                && ReworkCall::new(tool, args).is_ok_and(|call| calls.contains(&call))
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // An answer cannot replace a missing observation. An unrecoverable obligation overrides both.
    #[test]
    fn rework_combines_obligations_without_authorizing_another_target() {
        use ValidationRework::*;
        let args = json!({"section":3,"path":"document"});
        let evidence = Evidence(BTreeSet::from([ReworkCall::new("inspect", &args).unwrap()]));
        assert_eq!(Response.combine(evidence.clone()), evidence);
        assert_eq!(evidence.clone().combine(Repair), Clarify);
        assert_eq!(evidence.clone().combine(Clarify).combine(Stop), Stop);
        let record = json!({"scope":{"objective_revision":1},"decision":{},"rework":{"work":evidence,"attempts":3}});
        let (_, work) = restriction([&record].into_iter(), 1).unwrap();
        assert!(restriction([&record].into_iter(), 2).is_none());
        assert!(permits(
            work,
            3,
            "inspect",
            &json!({"path":"document","section":3}),
            false
        ));
        assert!(!permits(
            work,
            3,
            "inspect",
            &json!({"path":"other","section":3}),
            false
        ));
        assert!(!permits(work, 3, "write", &args, false));
        assert!(permits(work, 4, "inspect", &args, true));
        assert!(!permits(work, 4, "inspect", &args, false));
        assert!(!permits(&Value::Null, 3, "inspect", &args, false));
    }

    // Per-class actions inherit independently. No YAML action may turn a lost obligation into an effect.
    #[test]
    fn rework_policy_merges_without_relaxing_terminal_outcomes() {
        use PrematureFinishAction::*;
        let config: AutonomyConfig = serde_yaml::from_str(
            "enabled: true
completion: {response_contains: verified}
premature_finish: {action: ask_user, rework: {response: continue}}
profiles:
  strict:
    premature_finish: {rework: {repair: fail}}",
        )
        .unwrap();
        let profile = resolve_profile(
            &config,
            AutonomyScope::Task,
            Some("strict"),
            None,
            None,
            Some("verify"),
            &Default::default(),
        )
        .unwrap();
        let policy = profile.settings.premature_finish.as_ref();
        assert_eq!(ValidationRework::Response.action(policy), Continue);
        assert_eq!(ValidationRework::Repair.action(policy), Fail);
        assert_eq!(ValidationRework::Clarify.action(policy), AskUser);
        assert_eq!(ValidationRework::Clarify.action(None), SummarizeAndStop);
        assert_eq!(ValidationRework::Stop.action(policy), SummarizeAndStop);
        assert!(parse_task_overrides("premature_finish: {rework: {unknown: continue}}").is_err());
    }
}
