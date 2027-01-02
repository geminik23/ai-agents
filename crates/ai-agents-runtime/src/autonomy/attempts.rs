//! Compare one host-verified work scope across attempts without storing operands, logs or an unbounded history.

use super::*;
use ai_agents_core::{AgentError, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::cmp::Reverse;
use std::collections::BTreeMap;

// Fingerprints are comparison keys only. No key is a tool grant, a proof of completion or a live revision source.
fn fingerprint(value: &Value) -> Result<String> {
    bounded_value(value, 65_536)?;
    Ok(format!(
        "{:x}",
        Sha256::digest(canonical_identity(value)?.as_bytes())
    ))
}

/// A validator's comparable measurement on a fixed set of required operations.
/// Only return a measurement for complete evidence. A smaller sample must never inherit a larger scope.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VerifiedAttempt {
    coverage: String,
    milestone: u32,
    remaining: u32,
    failure: String,
    stale: bool,
}

impl VerifiedAttempt {
    /// Bind normalized operations, targets, coverage and requested counts in `coverage`.
    /// A higher verified milestone wins, then fewer remaining failures at that same milestone.
    /// The normalized failure identity distinguishes repeated and changed failures without awarding novelty.
    pub fn new(coverage: &Value, milestone: u32, remaining: u32, failure: &Value) -> Result<Self> {
        if coverage.is_null() || coverage.as_array().is_some_and(Vec::is_empty) {
            return Err(AgentError::Config(
                "attempt comparison requires a work scope".into(),
            ));
        }
        Ok(Self {
            coverage: fingerprint(coverage)?,
            milestone,
            remaining,
            failure: fingerprint(failure)?,
            stale: false,
        })
    }

    /// An obsolete check needs fresh proof. Its old successes do not advance the current attempt.
    pub fn needs_revalidation(mut self) -> Self {
        self.stale = true;
        self
    }

    // Scope and cause are compared separately so changing the failure alone cannot refill the progress counter.
    fn score(&self) -> (u32, Reverse<u32>) {
        (self.milestone, Reverse(self.remaining))
    }
}

// Use the same population bound as ordinary progress signals. Never evict a best score to admit a new stage.
const MAX_STAGES: usize = 64;

// A lifecycle repair can revisit this stage. Retain only its population, last confirmed version and best score.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StageProgress {
    scope: String,
    revision: String,
    best: Option<(u32, Reverse<u32>)>,
}

// Only consecutive attempts on the active stage can establish a repeated failure.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct AttemptHistory {
    stages: BTreeMap<String, StageProgress>,
    stage: String,
    failure: String,
    previous: Option<(u32, Reverse<u32>)>,
    repeated: u64,
    stale: bool,
}

impl AttemptHistory {
    // Preserve the high-water mark across a missing observation but never claim an uninterrupted repeat.
    fn gap(&mut self) {
        self.repeated = 0;
        self.previous = None;
        self.stale = false;
    }

    // Check bounded storage even when a host supplies a hand-built checkpoint.
    pub(super) fn valid(&self, sequence: u64) -> bool {
        let digest = |s: &str| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit());
        self.repeated <= sequence
            && (self.repeated > 0) == self.previous.is_some()
            && !(self.stale && self.previous.is_some())
            && self.stages.len() <= MAX_STAGES
            && self.stages.len() as u64 <= sequence
            && digest(&self.failure)
            && self.stages.iter().all(|(stage, progress)| {
                digest(stage) && digest(&progress.scope) && digest(&progress.revision)
            })
            && self.stages.get(&self.stage).is_some_and(|progress| {
                self.previous
                    .is_none_or(|p| progress.best.is_some_and(|best| p <= best))
            })
    }
}

// Compare only inside the active objective. An unrelated check or a changed population is incomparable.
fn assess(
    history: &mut Option<AttemptHistory>,
    current: Option<(&ValidationResult, VerifiedAttempt)>,
) -> Result<(ProgressDelta, Value)> {
    let Some((result, attempt)) = current else {
        if let Some(h) = history {
            h.gap();
        }
        return Ok((ProgressDelta::Unknown, json!({"relation":"unverified"})));
    };
    if [&attempt.coverage, &attempt.failure]
        .iter()
        .any(|s| s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit()))
    {
        return Err(AgentError::Config("invalid attempt measurement".into()));
    }
    let id = &result.identity;
    let stage = fingerprint(&json!(id.stage))?;
    let scope = fingerprint(&json!([
        id.key,
        id.objective_revision,
        id.stage,
        result.check_id,
        id.config_identity,
        id.target,
        attempt.coverage
    ]))?;
    // Host revisions identify external changes more precisely than the conservative tool mutation count.
    let revision = match &id.target_revision {
        Some(revision) => fingerprint(&json!(revision))?,
        None => fingerprint(&json!(id.mutation_generation))?,
    };
    let first = history.is_none();
    // A lifecycle transition starts a separate population. Changing stages alone earns no credit.
    // Within a stage, keep the original population even if later observations omit failing targets.
    let h = history.get_or_insert_with(|| AttemptHistory {
        stages: BTreeMap::new(),
        stage: stage.clone(),
        failure: attempt.failure.clone(),
        previous: None,
        repeated: 0,
        stale: false,
    });
    let changed_stage = stage != h.stage;
    if changed_stage {
        h.gap();
        if h.stages.len() == MAX_STAGES && !h.stages.contains_key(&stage) {
            return Ok((ProgressDelta::Unknown, json!({"relation":"stage_capacity"})));
        }
        h.stage.clone_from(&stage);
    }
    let progress = h.stages.entry(stage).or_insert_with(|| StageProgress {
        scope: scope.clone(),
        revision: revision.clone(),
        best: None,
    });
    if scope != progress.scope {
        h.gap();
        return Ok((
            ProgressDelta::Unknown,
            json!({"relation":"different_scope"}),
        ));
    }
    let new_version = progress.revision != revision;
    let score = attempt.score();
    let repeat = h.previous == Some(score) && !new_version && h.failure == attempt.failure;
    let (delta, relation) = if attempt.stale {
        (ProgressDelta::Unknown, "needs_revalidation")
    } else if changed_stage {
        (ProgressDelta::Unknown, "baseline")
    } else if h.stale
        && new_version
        && attempt.milestone > 0
        && progress.best.is_none_or(|best| score >= best)
    {
        (ProgressDelta::Advanced, "revalidated")
    } else if progress
        .best
        .map_or(attempt.milestone > 0, |best| score > best)
    {
        (ProgressDelta::Advanced, "advanced")
    } else if first {
        (ProgressDelta::Unchanged, "baseline")
    } else if h.previous.is_some_and(|last| score < last) {
        (ProgressDelta::Regressed, "regressed")
    } else if new_version {
        (ProgressDelta::Unchanged, "changed_version")
    } else if repeat {
        (ProgressDelta::Unchanged, "repeated")
    } else if h.previous.is_some() && h.failure != attempt.failure {
        (ProgressDelta::Unchanged, "different_failure")
    } else {
        (ProgressDelta::Unchanged, "no_new_progress")
    };
    if !attempt.stale && progress.best.is_none_or(|best| score > best) {
        progress.best = Some(score);
    }
    h.repeated = if attempt.stale {
        0
    } else if repeat {
        h.repeated.saturating_add(1)
    } else {
        1
    };
    h.previous = (!attempt.stale).then_some(score);
    h.stale = attempt.stale;
    h.failure = attempt.failure;
    // An obsolete check cannot replace the last confirmed version or earn another refresh on the same input.
    if !attempt.stale {
        progress.revision = revision;
    }
    Ok((
        delta,
        json!({"relation":relation,"consecutive":h.repeated,"version_changed":new_version}),
    ))
}

impl BoundAutonomyProfile {
    /// Observe and commit one controller cycle, including any opt-in comparison of verified attempts.
    /// A validator chooses what is comparable. The existing progress owner charges stagnation and replanning.
    pub fn record_progress(
        &self,
        scope: &EvaluationScope,
        evidence: &EvaluationEvidence,
        state: &mut ProgressState,
    ) -> Result<ProgressObservation> {
        let mut observation = self.observe_progress(scope, evidence)?;
        if let Some(id) = self.attempt_check() {
            let check = self
                .checks
                .iter()
                .find(|c| c.check.id == id)
                .ok_or_else(|| AgentError::Config("missing progress check".into()))?;
            let current = latest_validation(&evidence.validations, id, scope)
                .filter(|r| {
                    r.identity.cycle == scope.cycle
                        && r.identity.stage == scope.stage
                        && r.outcome != GateOutcome::Unknown
                        && observation.validation_dependencies.contains_key(id)
                })
                .and_then(|r| check.adapter.verified_attempt(r).map(|v| (r, v)));
            let mut history = state.attempts.clone();
            let (delta, details) = assess(&mut history, current)?;
            if delta != ProgressDelta::Unknown
                && let Some(h) = &history
                && let Some((milestone, _)) = h.previous
            {
                observation
                    .signals
                    .insert("verified_milestone".into(), json!(milestone));
                observation
                    .comparisons
                    .insert("verified_milestone".into(), SignalComparison::Increase);
                observation.metrics["signals"] = json!(observation.signals);
            }
            observation.metrics["attempt"] = details;
            state.observe_attempt(scope, &observation, delta, history)?;
        } else {
            state.observe(scope, &observation)?;
        }
        Ok(observation)
    }

    // Other progress adapters keep their opaque configuration and original comparison rules.
    pub(super) fn attempt_check(&self) -> Option<&str> {
        if self.progress.descriptor().id != "builtin.evidence" {
            return None;
        }
        self.progress_config.get("compare_attempts")?.as_str()
    }
}

// The work model may see a fixed relation and count, never a progress adapter's opaque metrics.
pub(super) fn public_comparison(value: &Value) -> Option<Value> {
    let summary = &value["metrics"]["attempt"];
    let relation = summary["relation"].as_str()?;
    if !matches!(
        relation,
        "advanced"
            | "baseline"
            | "regressed"
            | "changed_version"
            | "repeated"
            | "different_failure"
            | "no_new_progress"
            | "revalidated"
    ) {
        return None;
    }
    Some(
        json!({"relation":relation,"consecutive":summary["consecutive"].as_u64()?,
        "version_changed":summary["version_changed"].as_bool()?}),
    )
}

// Compare complete observations on a fixed population, including a rejection of shorter input.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::autonomy::evaluation_tests::{identity, scope};
    use ProgressDelta::*;

    // The actual test profile is outside the measurement. Only the host knows what its stages mean.
    fn sample(stage: u32, remaining: u32, kind: &str) -> VerifiedAttempt {
        VerifiedAttempt::new(
            &json!({"operation":"verify","targets":["guide","index"]}),
            stage,
            remaining,
            &json!(kind),
        )
        .unwrap()
    }

    // A target label is private and only used for comparing observations from one known binding.
    fn result(version: &str) -> ValidationResult {
        let mut id = identity(&scope());
        id.target = Some("input".into());
        id.target_revision = Some(version.into());
        ValidationResult {
            identity: id,
            check_id: "validation".into(),
            outcome: GateOutcome::Fail,
            reason: "private".into(),
            metrics: json!({}),
            evidence_refs: vec![],
        }
    }

    // A different failure or changed source alone gives no high-water credit.
    #[test]
    fn comparable_errors_and_phases_advance_without_rewarding_edits_or_smaller_samples() {
        let mut h = None;
        for (version, stage, count, kind, delta, trend) in [
            ("a", 0, 32, "compile", Unchanged, "baseline"),
            ("a", 0, 32, "compile", Unchanged, "repeated"),
            ("b", 0, 32, "compile", Unchanged, "changed_version"),
            ("b", 0, 32, "different", Unchanged, "different_failure"),
            ("b", 0, 8, "compile", Advanced, "advanced"),
            ("c", 0, 1, "compile", Advanced, "advanced"),
            ("d", 1, 4, "checks", Advanced, "advanced"),
            ("d", 0, 1, "compile", Regressed, "regressed"),
            ("d", 1, 4, "checks", Unchanged, "different_failure"),
        ] {
            let (actual, view) =
                assess(&mut h, Some((&result(version), sample(stage, count, kind)))).unwrap();
            assert_eq!((actual, view["relation"].as_str()), (delta, Some(trend)));
        }
        let stages = h.as_ref().unwrap().stages.clone();
        for changed in [
            json!({"operation":"verify","targets":["guide"]}),
            json!({"operation":"scan","targets":["guide","index"]}),
        ] {
            let smaller = VerifiedAttempt::new(&changed, 2, 0, &Value::Null).unwrap();
            assert_eq!(
                assess(&mut h, Some((&result("d"), smaller))).unwrap().0,
                Unknown
            );
        }
        assert_eq!(assess(&mut h, None).unwrap().0, Unknown);
        assert_eq!(h.as_ref().unwrap().stages, stages);
        assert_eq!(
            assess(&mut h, Some((&result("d"), sample(1, 4, "checks"))))
                .unwrap()
                .0,
            Unchanged
        );
        assert_eq!(h.unwrap().repeated, 1);
    }

    // A new stage must establish its own baseline even when its first count looks better than the last.
    #[test]
    fn later_stage_can_advance_only_after_a_comparable_baseline() {
        let mut h = None;
        let mut check = result("r1");
        for (stage, remaining, expected) in [
            ("compile", 9, Advanced),
            ("tests", 3, Unknown),
            ("tests", 3, Unchanged),
            ("tests", 1, Advanced),
            ("compile", 0, Unknown),
            ("tests", 9, Unknown),
            ("tests", 1, Unchanged),
            ("tests", 0, Advanced),
        ] {
            check.identity.stage = Some(stage.into());
            assert_eq!(
                assess(&mut h, Some((&check, sample(1, remaining, stage))))
                    .unwrap()
                    .0,
                expected
            );
        }
    }

    // Beyond the bound, missing comparisons cannot evict the high-water mark of an earlier stage.
    #[test]
    fn stage_capacity_preserves_previous_scores_after_restore() {
        let mut h = None;
        let mut check = result("r1");
        for n in 0..=MAX_STAGES {
            check.identity.stage = Some(n.to_string());
            let (delta, _) = assess(&mut h, Some((&check, sample(1, 1, "work")))).unwrap();
            assert_eq!(delta, if n == 0 { Advanced } else { Unknown });
        }
        let saved = serde_json::to_value(&h).unwrap();
        bounded_value(&saved, 65_536).unwrap();
        let mut restored: Option<AttemptHistory> = serde_json::from_value(saved).unwrap();
        assert!(restored.as_ref().unwrap().valid(MAX_STAGES as u64 + 1));
        check.identity.stage = Some("0".into());
        for (count, expected) in [(9, Unknown), (1, Unchanged), (0, Advanced)] {
            assert_eq!(
                assess(&mut restored, Some((&check, sample(1, count, "work"))))
                    .unwrap()
                    .0,
                expected
            );
        }
    }

    // A legitimate repeat must add a distinct verified outcome. A replay at the same count cannot refresh progress.
    #[test]
    fn requested_repetition_and_revalidation_are_distinct_from_replaying_the_same_proof() {
        let mut h = None;
        let one = sample(1, 1, "needed");
        let two = sample(2, 0, "verified");
        assert_eq!(
            assess(&mut h, Some((&result("a"), one.clone()))).unwrap().0,
            Advanced
        );
        assert_eq!(
            assess(&mut h, Some((&result("a"), one))).unwrap().0,
            Unchanged
        );
        assert_eq!(
            assess(&mut h, Some((&result("a"), two.clone()))).unwrap().0,
            Advanced
        );
        for expected in [Advanced, Unchanged] {
            let stale = sample(0, 2, "stale").needs_revalidation();
            assert_eq!(
                assess(&mut h, Some((&result("b"), stale))).unwrap().0,
                Unknown
            );
            let (current, view) = assess(&mut h, Some((&result("b"), two.clone()))).unwrap();
            assert_eq!(current, expected);
            if current == Advanced {
                assert_eq!(view["relation"], "revalidated");
            }
        }
    }

    // The optional cursor is bounded, survives an exact restore and retires on a goal change.
    #[test]
    fn attempt_history_preserves_stagnation_and_never_refills_the_replan_allowance() {
        let mut scope = scope();
        let mut progress = ProgressState::new(scope.clone());
        progress.replans = 1;
        let observation = ProgressObservation {
            metrics: json!({}),
            signals: Default::default(),
            comparisons: Default::default(),
            evidence_refs: vec![],
            validation_dependencies: Default::default(),
        };
        for cycle in 1..=3 {
            scope.cycle = cycle;
            let mut next = progress.attempts.clone();
            let (delta, _) = assess(
                &mut next,
                Some((&result("old-target"), sample(0, 2, "unchanged"))),
            )
            .unwrap();
            progress
                .observe_attempt(&scope, &observation, delta, next)
                .unwrap();
            let saved = serde_json::to_value(&progress).unwrap();
            assert!(!saved.to_string().contains("old-target"));
            progress = ProgressState::restore(saved, &scope).unwrap();
            assert_eq!(progress.cycles_without_progress, cycle);
            assert_eq!(progress.attempts.as_ref().unwrap().repeated, cycle);
        }
        let mut invalid = serde_json::to_value(&progress).unwrap();
        invalid["attempts"]["repeated"] = json!(10);
        assert!(ProgressState::restore(invalid, &scope).is_err());
        scope.objective_revision += 1;
        progress.revise_objective(scope);
        assert!(progress.attempts.is_none());
        assert_eq!((progress.sequence, progress.replans), (3, 1));
    }
}
