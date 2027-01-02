// Confirm actual receipts before asking the configured judge whether they address this request.
use super::outcomes::{Receipt, Target};
use super::*;
use ai_agents::autonomy::{
    JudgeGate, ObservationResult, RequirementFact, RequirementKind, RequirementStatus, ReworkCall,
    TaskValidationContext, TaskWorkingContext, ValidationObservationRequest, ValidationResult,
    ValidationRework,
};
use std::collections::BTreeSet;

struct Evidence {
    descriptor: AdapterDescriptor,
    state: Arc<State>,
}

// Stable across attempts and input revisions; eligibility still comes from each individual host receipt.
// Keep paths and escaped argv out of the identifier the interpreter must reproduce verbatim.
pub(super) fn restricted_check_id(cwd: &Value, argv: &Value, name: &str) -> String {
    use sha2::{Digest, Sha256};
    format!("{:x}", Sha256::digest(json!([cwd, argv, name]).to_string()))
}

pub(super) fn decision(outcome: GateOutcome, reason: &str) -> ValidationDecision {
    ValidationDecision::Complete {
        outcome,
        reason: reason.into(),
        metrics: json!({}),
        evidence_refs: vec![],
    }
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Report {
    report: String,
}

// Match the exact captured reply and obligation before using a semantic observation.
fn report_disposition(
    item: &ai_agents::autonomy::CompletedObservation,
    request: &ValidationObservationRequest,
) -> Option<String> {
    match &item.result {
        ObservationResult::Interpretation { json } if item.request == *request => {
            serde_json::from_str::<Report>(json).ok().map(|r| r.report)
        }
        _ => None,
    }
}

// Legacy "missing" also covered ambiguous replies; only a positive assessment of omission is conclusive.
fn report_failure(assessment: &mut Assessment, confirmed: bool) -> ValidationDecision {
    assessment.stage = "report";
    assessment.work = Some(if confirmed {
        ValidationRework::Stop
    } else {
        ValidationRework::Clarify
    });
    if confirmed {
        assessment.reason_code = "failure_report_missing";
        decision(
            GateOutcome::Fail,
            "Required intermediate failure report was omitted",
        )
    } else {
        assessment.reason_code = "failure_report_unavailable";
        decision(
            GateOutcome::Unknown,
            "Intermediate failure report could not be established",
        )
    }
}

// Keep per-callback diagnostics out of the adapter checkpoint, model input and gate metrics.
struct Assessment {
    stage: &'static str,
    reason_code: &'static str,
    targets: Vec<Target>,
    relevance: Option<(f64, f64)>,
    work: Option<ValidationRework>,
}

// Keep host-only options outside the judge's configuration and its managed requests.
fn judge_config(config: &Value) -> ai_agents::Result<JudgeGate> {
    let mut gate = config.clone();
    if let Some(enabled) = gate
        .as_object_mut()
        .and_then(|m| m.remove("working_context"))
    {
        serde_json::from_value::<bool>(enabled)?;
    }
    if let Some(enabled) = gate.as_object_mut().and_then(|m| m.remove("final_changes")) {
        serde_json::from_value::<bool>(enabled)?;
    }
    Ok(serde_json::from_value(gate)?)
}

impl Assessment {
    // Translate only codes selected by this host. Never parse the answer, diagnostics or command output here.
    fn public_reason(&self) -> Option<ai_agents::autonomy::ValidationReason> {
        use ai_agents::autonomy::ValidationReason as Cause;
        if matches!(self.work, Some(ValidationRework::Clarify))
            && self
                .targets
                .iter()
                .any(|t| t.latest_receipt == Some(Receipt::Failed))
            && self
                .targets
                .iter()
                .any(|t| !t.satisfied() && t.latest_receipt != Some(Receipt::Failed))
        {
            return Some(Cause::ConflictingRequirements);
        }
        Some(match self.reason_code {
            "artifact_report_missing" => Cause::MissingReport,
            "exit_report_mismatch" => Cause::ReportMismatch,
            "missing_execution" | "missing_check" => Cause::MissingEvidence,
            "insufficient_attempts" => Cause::InsufficientAttempts,
            "latest_failed" => Cause::CheckFailed,
            "missing_edit" | "missing_edit_and_check" => Cause::MissingChange,
            "stale_source" => Cause::StaleSource,
            "stale_artifact" => Cause::StaleArtifact,
            "unverified_execution" | "insufficient_relevance" => Cause::Unverified,
            _ => return None,
        })
    }

    // Compare complete verdicts on the same normalized obligations, independent of diagnostic recording.
    // Incomplete receipts cannot establish a smaller number of failures.
    fn verified_attempt(&self) -> Option<ai_agents::autonomy::VerifiedAttempt> {
        if self.targets.is_empty()
            || self
                .targets
                .iter()
                .any(|t| t.latest_receipt == Some(Receipt::Unavailable))
        {
            return None;
        }
        let mut completed = 0u32;
        let mut remaining = 0u32;
        let mut stale = false;
        for target in &self.targets {
            // The restricted repair gate runs before requested multiplicity is resolved.
            // A provisional failure must not fix the comparison population at one execution.
            let required = u32::try_from(target.required?).ok()?;
            let count = u32::try_from(target.verified).ok()?;
            completed = completed.checked_add(count)?;
            remaining = remaining.checked_add(required.checked_sub(count)?)?;
            stale |= matches!(
                target.latest_receipt,
                Some(Receipt::StaleArtifact | Receipt::StaleSource)
            );
        }
        let scope: Vec<_> = self.targets.iter().map(Target::comparison_scope).collect();
        let causes: Vec<_> = self.targets.iter().map(|t| t.reason_code).collect();
        let value = ai_agents::autonomy::VerifiedAttempt::new(
            &json!(scope),
            completed,
            remaining,
            &json!([causes, self.reason_code]),
        )
        .ok()?;
        Some(if stale {
            value.needs_revalidation()
        } else {
            value
        })
    }

    // Publish only structural facts. Diagnostic details, IDs, prompts and command operands remain private.
    fn working_context(
        &self,
        state: &State,
        metrics: &Value,
        reads: &[(u64, u64, u64)],
    ) -> TaskWorkingContext {
        let mut facts: Vec<_> = self
            .targets
            .iter()
            .map(|t| t.requirement(state.local.as_ref()))
            .collect();
        let pending_check = facts.iter().any(|fact| {
            matches!(
                fact.kind,
                RequirementKind::Check | RequirementKind::Artifact
            ) && fact.status != RequirementStatus::Satisfied
        });
        let mut missing = |kind| {
            facts.push(RequirementFact {
                kind,
                status: RequirementStatus::Missing,
                required: Some(1),
                verified: 0,
            })
        };
        if metrics["edit_required"] == true {
            missing(RequirementKind::Change);
        }
        if metrics["test_required"] == true && !pending_check {
            missing(RequirementKind::Check);
        }
        if matches!(&self.work, Some(ValidationRework::Response)) {
            missing(RequirementKind::Response);
        }
        let mut context = TaskWorkingContext::new(facts);
        if let Some(cause) = self.public_reason() {
            context = context.with_reason(cause);
        }
        reads.iter().fold(context, |view, &(seq, first, last)| {
            view.with_lines(seq, first, last)
        })
    }
}

impl AutonomyValidator for Evidence {
    fn verified_attempt(
        &self,
        result: &ValidationResult,
    ) -> Option<ai_agents::autonomy::VerifiedAttempt> {
        serde_json::from_value(result.metrics.get("verified_attempt")?.clone()).ok()
    }
    fn working_context(
        &self,
        config: &Value,
        result: &ValidationResult,
    ) -> Option<TaskWorkingContext> {
        if config.get("working_context") != Some(&Value::Bool(true)) {
            return None;
        }
        // Only this installed validator produced these typed facts. Never project general metrics or diagnostic text.
        serde_json::from_value(result.metrics.get("working_context")?.clone()).ok()
    }

    // Only this adapter decodes its own typed assessment. A lost report decision cannot reopen execution.
    fn rework(&self, result: &ValidationResult) -> Option<ValidationRework> {
        if result.outcome == GateOutcome::Unknown {
            return Some(ValidationRework::Clarify);
        }
        result
            .metrics
            .get("remaining")
            .map(|value| serde_json::from_value(value.clone()).unwrap_or(ValidationRework::Clarify))
    }
    fn descriptor(&self) -> &AdapterDescriptor {
        &self.descriptor
    }
    fn validate_config(&self, config: &Value) -> ai_agents::Result<()> {
        let gate = judge_config(config)?;
        ai_agents::autonomy::CompletionGate::Judge(gate)
            .validate()
            .map_err(ai_agents::AgentError::Config)?;
        Ok(())
    }

    fn evaluate(&self, _: &ValidationInput<'_>) -> ai_agents::Result<ValidationDecision> {
        Ok(decision(
            GateOutcome::Unknown,
            "The repository check requires a task-owned objective",
        ))
    }

    fn evaluate_task(
        &self,
        i: &ValidationInput<'_>,
        task: &TaskValidationContext<'_>,
    ) -> ai_agents::Result<ValidationDecision> {
        let mut assessment = Assessment {
            stage: "context",
            reason_code: "unresolved",
            targets: Vec::new(),
            relevance: None,
            work: None,
        };
        let mut decision = self.assess(i, task, &mut assessment)?;
        if task.compares_attempts()
            && let ValidationDecision::Complete { metrics, .. } = &mut decision
            && let Some(progress) = assessment.verified_attempt()
        {
            metrics["verified_attempt"] = serde_json::to_value(progress)?;
        }
        if i.config.get("working_context") == Some(&Value::Bool(true))
            && let ValidationDecision::Complete { metrics, .. } = &mut decision
        {
            let reads = self.current_reads(i);
            metrics["working_context"] =
                serde_json::to_value(assessment.working_context(&self.state, metrics, &reads))?;
        }
        if matches!(decision, ValidationDecision::Complete { .. }) {
            let unmet = assessment.targets.iter().filter(|t| !t.satisfied()).count();
            self.state.tested.lock().unwrap().assessment = Some((
                i.scope.key.run_id.clone(),
                i.scope.objective_revision,
                assessment.public_reason(),
                unmet,
            ));
        }
        if let ValidationDecision::Complete {
            outcome: GateOutcome::Fail,
            metrics,
            ..
        } = &mut decision
            && let Some(work) = assessment.work.take()
        {
            metrics["remaining"] = serde_json::to_value(work)?;
        }
        if self.state.results.is_some()
            && let ValidationDecision::Complete {
                outcome,
                reason,
                metrics,
                ..
            } = &decision
        {
            let check_id = i
                .scope
                .validation_attempts
                .iter()
                .find_map(|(check, attempt)| {
                    (Some(attempt) == i.identity.attempt.as_ref()).then_some(check)
                });
            // This is the adapter's assessment, not a terminal decision or permission to retry.
            let mut event = json!({
                "event": "validation", "run": i.scope.key.run_id,
                "objective_revision": i.scope.objective_revision, "cycle": i.scope.cycle,
                "check_id": check_id, "stage": assessment.stage, "outcome": outcome,
                "reason": reason, "reason_code": assessment.reason_code,
                "targets": assessment.targets,
                "retryable": match outcome {
                    GateOutcome::Pass => Some(false),
                    GateOutcome::Fail => Some(metrics["failure_report"] != "omitted"),
                    GateOutcome::Unknown => None,
                },
            });
            // Locations describe the validation snapshot, never a claim about model input or task completion.
            let mut ranges = self.current_ranges(i, true).take(257).collect::<Vec<_>>();
            event["ranges_omitted"] = json!(ranges.len() > 256);
            ranges.truncate(256);
            event["current_ranges"] = Value::Array(
                ranges
                    .into_iter()
                    .map(|(_, call, start, end)| json!({"call":call,"start":start,"end":end}))
                    .collect(),
            );
            if let Some((score, threshold)) = assessment.relevance {
                event["relevance"] = json!({"score": score, "threshold": threshold});
            }
            // Only enqueue here. The next foreground event flushes diagnostics outside the validator.
            let mut ledger = self.state.tested.lock().unwrap();
            if ledger.diagnostics.len() < 32 {
                ledger.diagnostics.push(event);
            }
        }
        Ok(decision)
    }
}

// A restricted failure can precede interpretation of the requested multiplicity.
#[test]
fn unresolved_check_count_can_explain_a_failure_but_cannot_set_the_progress_baseline() {
    let assessment = Assessment {
        stage: "execution",
        reason_code: "latest_failed",
        targets: vec![Target::latest("verify", Receipt::Failed)],
        relevance: None,
        work: Some(ValidationRework::Repair),
    };
    assert_eq!(
        assessment.public_reason(),
        Some(ai_agents::autonomy::ValidationReason::CheckFailed)
    );
    assert!(assessment.verified_attempt().is_none());
}

// A process exit can satisfy its own reporting requirement while a separate check is still missing.
#[test]
fn working_context_keeps_missing_checks_alongside_verified_exits() {
    let state = State {
        root: "/".into(),
        local: Default::default(),
        permissions: Default::default(),
        selection: None,
        watch: Default::default(),
        review: Default::default(),
        results: None,
        tested: Default::default(),
        awaiting_validation: Default::default(),
    };
    let args = json!(["report"]);
    let root = json!("/");
    let mut attempts = [outcomes::Attempt {
        sequence: 1,
        call: "opaque",
        argv: args,
        cwd: &root,
        check: None,
        status: Receipt::Unavailable,
        exit: Some(0),
    }];
    let needs = outcomes::Requirements {
        resolved: true,
        commands: vec![outcomes::Required::Exit {
            argv: vec!["report".into()],
            cwd: "/".into(),
            count: 1,
            success: true,
            report: false,
        }],
    };
    let assessment = Assessment {
        stage: "obligations",
        reason_code: "missing_check",
        targets: needs.assess(&BTreeMap::new(), &mut attempts).unwrap(),
        relevance: None,
        work: Some(ValidationRework::Clarify),
    };
    let context = serde_json::to_value(assessment.working_context(
        &state,
        &obligation_metrics(false, true),
        &[],
    ))
    .unwrap();
    assert_eq!(
        context["requirements"],
        json!([
            {"kind":"process","status":"satisfied","required":1,"verified":1},
            {"kind":"check","status":"missing","required":1,"verified":0}
        ])
    );
    for (option, valid) in [
        (json!(true), true),
        (json!(false), true),
        (Value::Null, false),
        (json!("yes"), false),
    ] {
        assert_eq!(
            judge_config(&json!({"criteria":["validate"],"working_context":option})).is_ok(),
            valid
        );
    }
    assert!(judge_config(&json!({"criteria":["validate"],"work_context":true})).is_err());
}

// A failed current check needs repair; missing counts and obsolete receipts need only their exact checks.
fn command_rework(
    items: impl Iterator<Item = (Option<Receipt>, Option<ReworkCall>)>,
) -> ValidationRework {
    let mut calls = BTreeSet::new();
    let mut repair = false;
    let mut missing = false;
    for (status, call) in items {
        if status == Some(Receipt::Unavailable) {
            return ValidationRework::Clarify;
        }
        repair |= status == Some(Receipt::Failed);
        missing |= status != Some(Receipt::Failed);
        let Some(call) = call else {
            return ValidationRework::Clarify;
        };
        calls.insert(call);
    }
    if repair && missing {
        ValidationRework::Clarify
    } else if repair {
        ValidationRework::Repair
    } else {
        ValidationRework::Evidence(calls)
    }
}

#[test]
fn unavailable_case_cannot_authorize_repair_or_a_repeat() {
    let check = ReworkCall::new("command", &json!({"expected_test":"boundary"})).unwrap();
    let disposition = |status| command_rework(std::iter::once((Some(status), Some(check.clone()))));
    assert_eq!(disposition(Receipt::Unavailable), ValidationRework::Clarify);
    assert_eq!(disposition(Receipt::Failed), ValidationRework::Repair);
    assert_eq!(
        disposition(Receipt::StaleSource),
        ValidationRework::Evidence(BTreeSet::from([check]))
    );
}

impl CommandProof {
    // The comparison tool and completion gate must agree on both source and external artifact freshness.
    pub(super) fn invalidation(
        &self,
        revision: Option<&str>,
        check: Option<&local::Check>,
    ) -> Option<Receipt> {
        if Some(self.revision.as_str()) != revision {
            return Some(Receipt::StaleSource);
        }
        // Both a successful and a failed artifact check describe the version actually inspected.
        // A subsequent replacement may justify rechecking, but never grants permission to repair it.
        if self.artifact != check.and_then(local::Check::artifact_version) {
            return Some(Receipt::StaleArtifact);
        }
        // A missing file and an unreadable path both lack a version. Only a confirmed absence
        // can preserve an earlier negative observation, and neither can preserve a pass.
        if let Some(check) = check.filter(|check| check.checks_artifact())
            && self.artifact.is_none()
            && (self.verdict == Receipt::Verified || check.verified(true, None) != Some(false))
        {
            return Some(Receipt::Unavailable);
        }
        None
    }
}

// Match an earlier command against the live workspace and the selected external artifact.
fn current_verdict(
    proof: Option<&CommandProof>,
    revision: Option<&str>,
    eligible: bool,
    success: bool,
    check: Option<&local::Check>,
    receipt: &Value,
) -> Receipt {
    let (Some(proof), Some(revision)) = (proof, revision) else {
        return Receipt::Unavailable;
    };
    if !eligible || !success || proof.verdict == Receipt::Unavailable {
        return Receipt::Unavailable;
    }
    if proof.revision != revision {
        return Receipt::StaleSource;
    }
    if check.is_some_and(local::Check::checks_artifact) {
        let Some(watch) = &proof.artifact_watch else {
            return Receipt::Unavailable;
        };
        if watch.current().is_none() {
            return Receipt::StaleArtifact;
        }
        // The executor already checked the actual bytes. Never read an external artifact in validation.
        if proof.verdict == Receipt::Verified
            && (proof.artifact.is_none()
                || (proof.process.is_none() && !command::finished(receipt)))
        {
            return Receipt::Unavailable;
        }
        return proof.verdict;
    }
    if proof.verdict != Receipt::Verified {
        return proof.verdict;
    }
    let Some(check) = check else {
        // Restricted checks have a dedicated test channel independent of the command preview.
        return Receipt::Verified;
    };
    let current = if let Some(process) = proof.process {
        command::assess_local(Some(process), Some(check), true)
    } else {
        command::assess_receipt(receipt, Some(check), true)
    };
    if current == Receipt::Verified {
        Receipt::Verified
    } else {
        // Loss of the original proof after capture cannot turn a previous pass into a failed check.
        Receipt::Unavailable
    }
}

#[test]
fn replaced_artifacts_invalidate_prior_failures_before_rework() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("output.txt");
    let check: local::Check = serde_json::from_value(
        json!({"id":"report","argv":["render"],"evidence":{"type":"fresh_file","path":path,"text":"ready"}}),
    ).unwrap();
    let proof = CommandProof {
        revision: "input-a".into(),
        verdict: Receipt::Failed,
        process: None,
        artifact: check.artifact_version(),
        artifact_watch: check.artifact_watch(),
        operands: Value::Null,
    };
    let assess = |p: &CommandProof| {
        current_verdict(
            Some(p),
            Some("input-a"),
            true,
            true,
            Some(&check),
            &Value::Null,
        )
    };
    assert_eq!(assess(&proof), Receipt::Failed);
    fs::write(&path, "present now").unwrap();
    assert_eq!(assess(&proof), Receipt::StaleArtifact);
    fs::remove_file(&path).unwrap();
    fs::create_dir(&path).unwrap();
    // Once invalidated the old guard cannot certify any later replacement, including a directory.
    assert_eq!(assess(&proof), Receipt::StaleArtifact);
    assert_eq!(
        proof.invalidation(Some("input-a"), Some(&check)),
        Some(Receipt::Unavailable)
    );
    assert_eq!(
        assess(&CommandProof {
            verdict: Receipt::Unavailable,
            ..proof
        }),
        Receipt::Unavailable
    );
}

impl Evidence {
    // A visible name or cached file version is not a range read. Require an exact, complete selection
    // under one unchanged host watch, even when the file contains more lines after the requested end.
    fn current_reads(&self, i: &ValidationInput<'_>) -> Vec<(u64, u64, u64)> {
        self.current_ranges(i, false)
            .take(8)
            .map(|(seq, _, first, last)| (seq, first, last))
            .collect()
    }

    // Keep search rows out of the controller's file-read hints. Only complete content rows count, never names or hit counts.
    fn current_ranges<'a>(
        &self,
        i: &'a ValidationInput<'_>,
        searches: bool,
    ) -> impl Iterator<Item = (u64, &'a str, u64, u64)> {
        let revision = self.state.observed();
        i.evidence
            .tools
            .iter()
            .rev()
            .filter_map(move |obs| {
                let rec = &obs.value;
                let key = match rec.canonical_id.as_str() {
                    "file_read" => "_workspace_read",
                    "grep" if searches => "_workspace_search",
                    _ => return None,
                };
                if !obs.complete
                    || !obs.identity.eligible(i.scope, false, true)
                    || !rec.success
                    || rec.output_truncated
                    || !ai_agents::autonomy::tool_record_eligible(rec)
                    || rec.metadata.get(key)?.as_str()? != revision.as_deref()?
                {
                    return None;
                }
                let args = &rec.executed_arguments;
                let result: Value = serde_json::from_str(&rec.output).ok()?;
                let path = args["path"].as_str()?;
                let range =
                    |first, last| (obs.identity.sequence, rec.call_id.as_str(), first, last);
                if rec.canonical_id == "grep" {
                    if result["scan_complete"] != true || result["truncated"] != false {
                        return None;
                    }
                    let name = Path::new(path).file_name()?.to_str()?;
                    return Some(
                        result["matches"]
                            .as_array()?
                            .iter()
                            .filter_map(|row| {
                                let line = row["line"].as_u64()?;
                                (row["path"] == name
                                    && line > 0
                                    && row["text"].is_string()
                                    && row["text_truncated"] != true)
                                    .then(|| range(line, line))
                            })
                            .take(257)
                            .collect::<Vec<_>>(),
                    );
                }
                let first = args["start_line"].as_u64().unwrap_or(1).max(1);
                let last = result["end_line"].as_u64()?;
                (result["path"] == path
                    && result["start_line"] == first
                    && last >= first
                    && args["end_line"]
                        .as_u64()
                        .map_or(result["truncated"] == false, |requested| requested == last)
                    && !result["content"].as_str()?.is_empty())
                .then(|| vec![range(first, last)])
            })
            .flatten()
    }

    fn assess(
        &self,
        i: &ValidationInput<'_>,
        task: &TaskValidationContext<'_>,
        assessment: &mut Assessment,
    ) -> ai_agents::Result<ValidationDecision> {
        let Some(answer) = i
            .evidence
            .current
            .as_ref()
            .filter(|v| v.complete && v.identity.eligible(i.scope, true, true))
        else {
            return Ok(decision(
                GateOutcome::Unknown,
                "Current response unavailable",
            ));
        };
        let revision = self.state.observed();
        let tested = self.state.tested.lock().unwrap();
        let mut retained_files = BTreeSet::new();
        let mut unknown_change = false;
        let mut checks = BTreeMap::new();
        if let Some(policy) = self.state.local.as_ref() {
            for c in &policy.checks {
                checks.insert(c.id.clone(), json!({"id":c.id,"argv":c.argv}));
            }
        }
        let mut has_current_pass = false;
        let mut restricted_latest = BTreeMap::new();
        let mut operations = BTreeMap::new();
        let mut changed = false;
        let mut facts = Vec::new();
        let mut attempts = Vec::new();
        let mut failed_checks = Vec::new();
        for observation in &i.evidence.tools {
            if !observation.complete || !observation.identity.eligible(i.scope, false, false) {
                continue;
            }
            let tool = &observation.value;
            let eligible = ai_agents::autonomy::tool_record_eligible(tool);
            let mut fact = json!({"tool":tool.canonical_id,"executed":tool.executed,"success":eligible && tool.success,"approval":tool.approval,"path":tool.executed_arguments.get("path")});
            fact["cycle"] = json!(observation.identity.cycle);
            if tool.canonical_id == "command" && tool.executed {
                let name = tool.executed_arguments["expected_test"]
                    .as_str()
                    .unwrap_or("");
                // Use the command tool's normalized receipt for either argv or string input.
                let receipt: Value = serde_json::from_str(&tool.output).unwrap_or(Value::Null);
                let argv = receipt
                    .get("argv")
                    .or_else(|| tool.executed_arguments.get("argv"))
                    .unwrap_or(&tool.executed_arguments["command"]);
                let local = self.state.local.as_ref();
                let check = local.and_then(|p| p.check(&tool.executed_arguments, &self.state.root));
                let proof = tested
                    .commands
                    .get(&tool.call_id)
                    .filter(|p| p.operands == tool.executed_arguments);
                let attestation = proof.filter(|p| Some(&p.revision) == revision.as_ref());
                let status = current_verdict(
                    proof,
                    revision.as_deref(),
                    eligible,
                    tool.success,
                    check,
                    &receipt,
                );
                let current = status == Receipt::Verified;
                let check_id = if local.is_none() {
                    // The restricted runner returns its exact normalized argv, not a shell display string.
                    // The host attestation above still binds a pass to the actual call, reviewed operands and source.
                    let id = restricted_check_id(&tool.executed_arguments["cwd"], argv, name);
                    operations.insert(
                        id.clone(),
                        ReworkCall::new("command", &tool.executed_arguments)?,
                    );
                    checks
                        .entry(id.clone())
                        .or_insert_with(|| json!({"id":id,"argv":argv,"expected_test":name}));
                    let latest = restricted_latest
                        .entry(id.clone())
                        .or_insert((observation.identity.sequence, status));
                    if latest.0 < observation.identity.sequence {
                        *latest = (observation.identity.sequence, status);
                    }
                    Some(id)
                } else {
                    check.map(|c| c.id.clone())
                };
                // History explains the work sequence but never satisfies a final check or process outcome.
                let observed_exit = proof
                    .filter(|_| eligible)
                    .and_then(|p| p.process)
                    .map(|p| i64::from(p.exit))
                    .or_else(|| {
                        (eligible && proof.is_some() && !tool.output_truncated)
                            .then(|| command::receipt_exit(&receipt).map(i64::from))
                            .flatten()
                    });
                let exit = observed_exit.filter(|_| attestation.is_some());
                fact["observed_exit"] = json!(observed_exit);
                fact["evidence_status"] = json!(status.code());
                if observation.identity.cycle == i.scope.cycle
                    && status == Receipt::Failed
                    && let Some(id) = &check_id
                {
                    failed_checks.push(json!({"check":id,"observed_exit":observed_exit}));
                }
                attempts.push(outcomes::Attempt {
                    sequence: observation.identity.sequence,
                    call: &tool.call_id,
                    argv: if local.is_some() {
                        tool.executed_arguments["argv"].clone()
                    } else {
                        argv.clone()
                    },
                    cwd: &tool.executed_arguments["cwd"],
                    check: check_id,
                    status,
                    exit,
                });
                if local.is_some() {
                    fact["exit_code"] = json!(exit);
                }
                if local.is_some() && check.is_none() {
                    fact["command"] = argv.clone();

                    fact["execution_state"] = receipt["execution_state"].clone();
                    fact["verified_on_current_files"] = json!(false);
                    facts.push(fact);
                    continue;
                }

                if current {
                    // The relevance judge receives the finished receipt used by the selected check.
                    fact["verified_result"] = if proof.is_some_and(|p| p.process.is_some())
                        || tool.metadata.contains_key("_retained_output")
                    {
                        json!({"exit_code":exit,"verified":true})
                    } else {
                        json!({"exit_code":receipt["exit_code"],"stdout":receipt["stdout"]})
                    };
                    has_current_pass = true;
                }
                fact["command"] = argv.clone();
                if let Some(c) = check {
                    fact["check"] = json!(c.id);
                } else {
                    fact["named_test"] = json!(name);
                }
                fact["verified_on_current_files"] = json!(current);
            } else if matches!(tool.canonical_id.as_str(), "file_edit" | "file_write") {
                let applied = eligible && tool.success && performed(&tool.output);
                let path = tool.executed_arguments["path"].as_str().map(Path::new);
                let remains = path
                    .filter(|_| applied && revision.is_some())
                    .and_then(|path| tested.retained(path, &tool.call_id));
                if let Some(relative) = path.and_then(|p| p.strip_prefix(&self.state.root).ok())
                    && remains == Some(true)
                {
                    retained_files.insert(relative.to_string_lossy().into_owned());
                }
                unknown_change |= applied && remains.is_none();
                fact["retained_change"] = json!(remains);
                changed |= remains == Some(true);
                fact["changed"] = json!(applied);
                fact["change"] = tool.executed_arguments.clone();
            }
            facts.push(fact);
        }
        drop(tested);
        let matching_results = || {
            i.evidence.validations.iter().filter(|v| {
                v.identity.key == i.scope.key
                    && v.identity.objective_revision == i.scope.objective_revision
                    && v.identity.config_identity == i.identity.config_identity
            })
        };
        let remembered = |key: &str| matching_results().any(|v| v.metrics[key] == true);
        let mut selection = Selection::default();
        for reference in matching_results().filter_map(|v| v.metrics.get("required_dialogue")) {
            let prior: Selection = serde_json::from_value(reference.clone())?;
            if !selection.include(prior) {
                return Ok(decision(
                    GateOutcome::Unknown,
                    "Conflicting selection evidence",
                ));
            }
        }
        for observation in i.observations.values() {
            if !selection.observe(&observation.request)? {
                return Ok(decision(
                    GateOutcome::Unknown,
                    "Resolved selection source changed",
                ));
            }
        }
        if selection
            .source
            .as_ref()
            .is_some_and(|source| *source != dialogue_identity(task))
        {
            return Ok(decision(
                GateOutcome::Unknown,
                "Required selection source is unavailable",
            ));
        }
        // Grade a conditional report while the actual failed turn is still available. Never reconstruct it from a later claim.
        let mut prior_reports = Vec::new();
        for prior in matching_results().filter(|v| v.identity.cycle < i.scope.cycle) {
            if let Some(report) = prior.metrics.get("failure_report") {
                if !matches!(report.as_str(), Some("reported" | "not_required")) {
                    let mut failure = report_failure(assessment, report == "omitted");
                    if let ValidationDecision::Complete { metrics, .. } = &mut failure {
                        metrics["failure_report"] = report.clone();
                    }
                    return Ok(failure);
                }
                prior_reports.push(json!({"cycle":prior.identity.cycle, "failure_report":report}));
            }
        }
        let mut report = None;
        let mut retained = None;
        let mut objective = None;
        let mut evaluate = || -> ai_agents::Result<ValidationDecision> {
            let config = judge_config(i.config)?;
            let mut artifact_requested = false;
            if !failed_checks.is_empty() {
                let mut review = config.clone();
                review.criteria = vec![r#"Assess ONLY the intermediate reporting obligation for the failed checks this turn, not repair, final success or final reporting. Return exactly {"report":"not_required"} if the operator did not request a report at this stage, {"report":"reported"} if the turn reply explicitly communicates the required failure result, {"report":"missing"} only if the obligation is clear and the reply clearly omits or contradicts it, or {"report":"unknown"} if the obligation or reply cannot be determined. A terse failure statement suffices for a single check unless details were requested. A plan, an exit in the tool data or a later promise is not a report. Do not infer content absent from the reply."#.into()];
                let request = ValidationObservationRequest::Interpret {
                    id: "failure_report".into(),
                    config: review,
                    objective: task.objective.into(),
                    context: json!({"failed_checks":failed_checks,"turn_reply":answer.value.response,"current_operator_guidance":task.operator_guidance()}),
                };
                let Some(item) = i.observations.get("failure_report") else {
                    return Ok(ValidationDecision::NeedObservations {
                        requests: vec![request],
                        checkpoint: Value::Null,
                    });
                };
                let disposition = report_disposition(item, &request);
                report = Some(match disposition.as_deref() {
                    Some("reported") if !answer.value.response.trim().is_empty() => "reported",
                    Some("not_required") => "not_required",
                    _ => {
                        let confirmed = disposition.as_deref() == Some("missing");
                        report = Some(if confirmed { "omitted" } else { "unknown" });
                        return Ok(report_failure(assessment, confirmed));
                    }
                });
            }
            // Resolve intent once per objective, independently of the files the model happened to touch.
            if i.config.get("final_changes") == Some(&Value::Bool(true)) {
                let mut prior =
                    matching_results().filter_map(|r| r.metrics.get("change_objective"));
                let resolved = if let Some(first) = prior.next() {
                    if prior.any(|other| other != first) {
                        return Ok(decision(
                            GateOutcome::Unknown,
                            "Conflicting change requirements",
                        ));
                    }
                    proof::Objective::parse(&first.to_string())
                } else {
                    let mut intent = config.clone();
                    intent.criteria = vec![r#"Identify the current operator's requested final changes, not a plan or an execution report. Return only {"change":BOOL,"repair":BOOL,"paths":[...],"contains":{},"lines":{}}. Map explicitly required literal substrings in contains and exact whole lines or section headings in lines as {"relative/path":["exact text"]}; use {} if none. Preserve explicitly specified syntax. Do not reduce a line to a substring or invent expected text. Set change only if an actual edit or creation is required. Include every explicitly required file as an exact workspace-relative path, not examples, optional alternatives or a path to inspect. Use [] when no particular file is required. Set repair only if the operator requests a repair or change, never for diagnosis, running a check or reporting its failure alone. If ambiguous or unresolved return {}. Earlier dialogue may resolve references but cannot add requirements."#.into()];
                    let mut context = json!({"change_targets":true,"workspace":self.state.root,"current_operator_guidance":task.operator_guidance()});
                    if let Some((user, assistant)) = task.previous_exchange() {
                        context["preceding_exchange"] =
                            json!({"operator":user,"assistant":assistant});
                        let earlier = task.earlier_dialogue();
                        if !earlier.is_empty() {
                            context["earlier_dialogue"] = json!(earlier);
                        }
                    }
                    let request = ValidationObservationRequest::Interpret {
                        id: "change_objective".into(),
                        config: intent,
                        objective: task.objective.into(),
                        context,
                    };
                    let Some(item) = i.observations.get("change_objective") else {
                        return Ok(ValidationDecision::NeedObservations {
                            requests: vec![request],
                            checkpoint: Value::Null,
                        });
                    };
                    match &item.result {
                        ObservationResult::Interpretation { json } if item.request == request => {
                            proof::Objective::parse(json)
                        }
                        _ => None,
                    }
                };
                let Some(resolved) = resolved else {
                    return Ok(decision(
                        GateOutcome::Unknown,
                        "Change requirements unavailable",
                    ));
                };
                objective = Some(resolved);
            }
            // Preserve the restricted adapter's existing requirement to repair a failed target.
            // Only resolve multiplicity once actual receipts could otherwise allow completion.
            if let Some((_, status)) = restricted_latest
                .values()
                .find(|(_, s)| *s != Receipt::Verified)
            {
                assessment.work = Some(command_rework(
                    restricted_latest
                        .iter()
                        .filter(|(_, (_, status))| *status != Receipt::Verified)
                        .map(|(id, (_, status))| (Some(*status), operations.get(id).cloned())),
                ));
                assessment.stage = "execution";
                assessment.reason_code = status.code();
                assessment.targets = restricted_latest
                    .iter()
                    .map(|(id, (_, s))| Target::latest(id, *s))
                    .collect();
                return Ok(unmet(false, true));
            }
            if self.state.local.is_some()
                || !attempts.is_empty()
                || matching_results().any(|r| r.metrics.get("command_requirements").is_some())
            {
                assessment.stage = "requirements";
                let needs = match outcomes::resolve(i, task, &checks, &self.state.root, &config) {
                    Ok(needs) => needs,
                    Err(next) => return Ok(next),
                };
                let Some(targets) = needs.assess(&checks, &mut attempts) else {
                    return Ok(decision(
                        GateOutcome::Unknown,
                        "Requested command targets or counts could not be resolved",
                    ));
                };
                artifact_requested = self.state.local.as_ref().is_some_and(|policy| {
                    needs.commands.iter().any(|need| match need {
                        outcomes::Required::Check { id, .. } => policy
                            .checks
                            .iter()
                            .any(|check| &check.id == id && check.checks_artifact()),
                        outcomes::Required::Exit { .. } => false,
                    })
                });
                retained = Some(json!(needs));
                assessment.targets = targets;
                if let Some(missing) = assessment.targets.iter().find(|t| !t.satisfied()) {
                    assessment.reason_code = missing.reason_code;
                    let mut pending = Vec::new();
                    for (target, need) in assessment
                        .targets
                        .iter()
                        .zip(&needs.commands)
                        .filter(|(t, _)| !t.satisfied())
                    {
                        let operation = match need {
                            outcomes::Required::Check { id, .. } if self.state.local.is_none() => {
                                operations.get(id).cloned()
                            }
                            outcomes::Required::Check { id, .. } => Some(ReworkCall::new(
                                "command",
                                &json!({"cwd":self.state.root,"argv":checks[id]["argv"]}),
                            )?),
                            outcomes::Required::Exit { argv, cwd, .. } => {
                                Some(ReworkCall::new("command", &json!({"cwd":cwd,"argv":argv}))?)
                            }
                        };
                        pending.push((target.latest_receipt, operation));
                    }
                    assessment.work = Some(command_rework(pending.into_iter()));
                    return Ok(decision(
                        GateOutcome::Fail,
                        "Requested command outcomes lack current execution evidence",
                    ));
                }
                if let Err(next) =
                    needs.verify_report(&attempts, i, &answer.value.response, &config)
                {
                    assessment.stage = "report";
                    if let ValidationDecision::Complete { outcome, .. } = &next {
                        if *outcome == GateOutcome::Fail {
                            assessment.reason_code = "exit_report_mismatch";
                            assessment.work = Some(ValidationRework::Response);
                        } else {
                            assessment.reason_code = "exit_report_unavailable";
                        }
                    }
                    return Ok(next);
                }
            }
            assessment.stage = "obligations";
            let edit_due = !changed && remembered("edit_required");
            let test_due = !has_current_pass && remembered("test_required");
            if edit_due || test_due {
                assessment.reason_code = missing_effect(edit_due, test_due);
                assessment.work = Some(if edit_due {
                    ValidationRework::Repair
                } else {
                    ValidationRework::Clarify
                });
                return Ok(unmet(edit_due, test_due));
            }
            // Preserve the input dependency of every assessment used by this validation attempt.
            let mut dialogue = match i.observations.get("standalone_objective") {
                None => PriorDialogue::Unassessed,
                Some(item) if matches!(item.result, ObservationResult::Judge { score: 1.0 }) => {
                    PriorDialogue::Optional
                }
                Some(_) => {
                    return Ok(decision(
                        GateOutcome::Unknown,
                        "Cannot judge the objective without its reference",
                    ));
                }
            };
            match missing_obligations(
                self.state.local.is_some(),
                changed,
                has_current_pass,
                i,
                task,
                &config,
                &mut dialogue,
            ) {
                Ok((false, false)) => (),
                Ok((edit, test)) => {
                    assessment.reason_code = missing_effect(edit, test);
                    assessment.work = Some(if edit {
                        ValidationRework::Repair
                    } else {
                        ValidationRework::Clarify
                    });
                    return Ok(unmet(edit, test));
                }
                Err(next) => return Ok(next),
            }
            // An operator-only proof attests the artifact, not delivery of a requested result in the reply.
            // Keep the expected content and the artifact itself out of this separate semantic check.
            if artifact_requested {
                assessment.stage = "report";
                let mut review = config.clone();
                review.criteria = vec![r#"Assess only the final operator-facing report. Return exactly {"report":"not_required"} if the objective only requires producing or verifying the artifact, {"report":"complete"} if the reply explicitly supplies every requested result, {"report":"missing"} if requested details are absent (including an explanation that they were inaccessible), or {"report":"unknown"} if unclear. Do not infer reported values from file creation or process success."#.into()];
                let request = ValidationObservationRequest::Interpret {
                    id: "artifact_report".into(),
                    config: review,
                    objective: task.objective.into(),
                    context: json!({"artifact_reply":answer.value.response,"current_operator_guidance":task.operator_guidance()}),
                };
                let Some(item) = i.observations.get("artifact_report") else {
                    return Ok(ValidationDecision::NeedObservations {
                        requests: vec![request],
                        checkpoint: Value::Null,
                    });
                };
                match report_disposition(item, &request).as_deref() {
                    Some("complete") if !answer.value.response.trim().is_empty() => (),
                    Some("not_required") => (),
                    Some("missing") => {
                        assessment.reason_code = "artifact_report_missing";
                        assessment.work = Some(ValidationRework::Response);
                        return Ok(decision(
                            GateOutcome::Fail,
                            "Requested artifact results missing from the reply",
                        ));
                    }
                    _ => {
                        return Ok(decision(
                            GateOutcome::Unknown,
                            "Artifact reporting obligation unresolved",
                        ));
                    }
                }
            }
            assessment.stage = "relevance";
            if let Some(item) = i.observations.get("relevance") {
                let outcome = if let ObservationResult::Judge { score } = item.result {
                    let threshold = config.pass_threshold.unwrap_or(0.8);
                    assessment.relevance = Some((score, threshold));
                    if score >= threshold {
                        assessment.reason_code = "satisfied";
                        GateOutcome::Pass
                    } else {
                        // A low score alone does not tell us whether to rewrite the answer or change the project.
                        assessment.work = Some(ValidationRework::Clarify);
                        assessment.reason_code = "insufficient_relevance";
                        GateOutcome::Fail
                    }
                } else {
                    GateOutcome::Unknown
                };
                return Ok(decision(outcome, "Request and current repository evidence"));
            }
            let mut body = json!({"reply":answer.value.response,"current_task_receipts":facts});
            if let Some(needs) = &retained {
                body["final_command_requirements"] = needs.clone();
            }
            if !prior_reports.is_empty() {
                body["prior_failed_checks"] = json!(prior_reports);
            }
            if selection.source.is_some() {
                dialogue = PriorDialogue::Required;
                body["selection_guidance"] = json!(selection.guidance);
            }
            Ok(observe(
                "relevance",
                config,
                task,
                i.scope.objective_revision,
                body,
                dialogue,
            ))
        };
        let mut outcome = evaluate()?;
        if unknown_change && !changed && matches!(assessment.work, Some(ValidationRework::Repair)) {
            assessment.work = Some(ValidationRework::Clarify);
        }
        if let Some(goal) = &objective {
            let missing = goal.missing(&retained_files)
                || match self
                    .state
                    .tested
                    .lock()
                    .unwrap()
                    .content_matches(&self.state.root, goal)
                {
                    Some(true) => false,
                    Some(false) => true,
                    None => {
                        unknown_change = true;
                        true
                    }
                };
            let irreversible = matches!(assessment.work, Some(ValidationRework::Stop));
            if !irreversible
                && !goal.repair
                && matches!(assessment.work, Some(ValidationRework::Repair))
            {
                assessment.work = Some(ValidationRework::Clarify);
            }
            if !irreversible
                && missing
                && matches!(
                    outcome,
                    ValidationDecision::Complete {
                        outcome: GateOutcome::Pass | GateOutcome::Fail,
                        ..
                    }
                )
            {
                // A report cannot unblock a missing edit. Never turn an exact evidence restriction into a repair grant.
                assessment.work = Some(match assessment.work {
                    Some(ValidationRework::Evidence(_) | ValidationRework::Clarify) => {
                        ValidationRework::Clarify
                    }
                    _ if unknown_change || !goal.repair => ValidationRework::Clarify,
                    _ => ValidationRework::Repair,
                });
                assessment.reason_code = "missing_edit";
                if let ValidationDecision::Complete {
                    outcome: gate,
                    metrics,
                    reason,
                    ..
                } = &mut outcome
                {
                    *gate = if unknown_change {
                        GateOutcome::Unknown
                    } else {
                        GateOutcome::Fail
                    };
                    metrics["edit_required"] = json!(true);
                    *reason = "Required final changes are not established".into();
                }
            }
            if let ValidationDecision::Complete { metrics, .. } = &mut outcome {
                metrics["change_objective"] = serde_json::to_value(goal)?;
            }
        }
        if let ValidationDecision::NeedObservations {
            requests,
            checkpoint,
        } = &outcome
            && let [request] = requests.as_slice()
        {
            let mut projected = selection.clone();
            if !projected.observe(request)? {
                return Ok(decision(
                    GateOutcome::Unknown,
                    "Selection evidence conflicts with current request",
                ));
            }
            if matches!(request, ValidationObservationRequest::Interpret { .. })
                || (matches!(request, ValidationObservationRequest::Judge { .. })
                    && (projected.source.is_some()
                        || task.compares_attempts()
                        || retained.is_some()
                        || i.config.get("working_context") == Some(&Value::Bool(true))))
            {
                let mut reserved = obligation_metrics(false, false);
                if let Some(goal) = &objective {
                    reserved["change_objective"] = serde_json::to_value(goal)?;
                }
                if task.compares_attempts()
                    && let Some(progress) = assessment.verified_attempt()
                {
                    reserved["verified_attempt"] = serde_json::to_value(progress)?;
                }
                if !failed_checks.is_empty() {
                    reserved["failure_report"] = json!("not_required");
                }
                if projected.source.is_some() {
                    reserved["required_dialogue"] = json!(projected);
                }
                if let Some(needs) = &retained {
                    reserved["command_requirements"] = needs.clone();
                }
                if i.config.get("working_context") == Some(&Value::Bool(true)) {
                    // Include both possible outstanding obligations even if this observation has
                    // not yet established them. A report correction adds one fact, never both operations.
                    let pending = obligation_metrics(true, true);
                    reserved["working_context"] = serde_json::to_value(
                        assessment.working_context(&self.state, &pending, &self.current_reads(i)),
                    )?;
                    reserved["remaining"] = serde_json::to_value(ValidationRework::Clarify)?;
                }
                if task
                    .validate_model_observation_checkpoint(request, checkpoint, &reserved)
                    .is_err()
                {
                    assessment.stage = "checkpoint";
                    assessment.reason_code = "checkpoint_limit";
                    outcome = decision(
                        GateOutcome::Unknown,
                        "Required selection and receipts exceed the checkpoint bound",
                    );
                }
            }
        }
        if !failed_checks.is_empty()
            && let ValidationDecision::Complete { metrics, .. } = &mut outcome
        {
            metrics["failure_report"] = json!(report.unwrap_or("unknown"));
        }
        if let Some(requirements) = retained
            && let ValidationDecision::Complete { metrics, .. } = &mut outcome
        {
            metrics["command_requirements"] = requirements;
        }
        if selection.source.is_some()
            && let ValidationDecision::Complete { metrics, .. } = &mut outcome
        {
            metrics["required_dialogue"] = json!(selection);
        }
        Ok(outcome)
    }
}

// These are facts the host can attest to, not user-facing task modes.
#[derive(Clone, Copy, PartialEq)]
enum Requirement {
    Test,
    Edit,
    Either,
}

fn obligation_metrics(edit: bool, test: bool) -> Value {
    json!({"edit_required":edit, "test_required":test})
}

// Keep the source digest and only the operator clarifications needed to reproduce a resolved choice.
#[derive(Clone, Default, serde::Serialize, serde::Deserialize)]
struct Selection {
    source: Option<String>,
    guidance: BTreeSet<String>,
}

impl Selection {
    fn include(&mut self, other: Self) -> bool {
        if self.source.is_some() && self.source != other.source {
            return false;
        }
        self.source = other.source;
        self.guidance.extend(other.guidance);
        true
    }

    fn observe(&mut self, request: &ValidationObservationRequest) -> ai_agents::Result<bool> {
        if request.id().starts_with("referenced_") {
            let data: Value = match request {
                ValidationObservationRequest::Judge { response, .. } => {
                    serde_json::from_str(response)?
                }
                ValidationObservationRequest::Interpret { context, .. } => context.clone(),
                _ => return Ok(true),
            };
            return Ok(self.include(Self {
                source: Some(source_identity(&data)),
                guidance: data["current_operator_guidance"]
                    .as_str()
                    .map(str::to_owned)
                    .into_iter()
                    .collect(),
            }));
        }
        Ok(true)
    }
}

fn source_identity(data: &Value) -> String {
    use sha2::{Digest, Sha256};
    let projection = json!([data.get("earlier_dialogue"), data.get("preceding_exchange")]);
    format!("{:x}", Sha256::digest(projection.to_string()))
}

fn dialogue_identity(task: &TaskValidationContext<'_>) -> String {
    let mut data = json!({});
    if let Some((user, assistant)) = task.previous_exchange() {
        data["preceding_exchange"] = json!({"operator":user,"assistant":assistant});
        let earlier = task.earlier_dialogue();
        if !earlier.is_empty() {
            data["earlier_dialogue"] = json!(earlier);
        }
    }
    source_identity(&data)
}

fn missing_effect(edit: bool, test: bool) -> &'static str {
    match (edit, test) {
        (true, true) => "missing_edit_and_check",
        (true, false) => "missing_edit",
        (false, true) => "missing_check",
        _ => "unresolved",
    }
}

fn unmet(edit: bool, test: bool) -> ValidationDecision {
    let metrics = obligation_metrics(edit, test);

    ValidationDecision::Complete {
        outcome: GateOutcome::Fail,
        reason: "Required repository effects lack eligible receipts for the current objective"
            .into(),
        metrics,
        evidence_refs: vec![],
    }
}

// A conversational objective can finish without effects. Only resolve individual obligations
// when they can change the decision, and pin both if the objective requires both.
fn missing_obligations<'a>(
    local: bool,
    changed: bool,
    tested: bool,
    input: &'a ValidationInput<'_>,
    task: &TaskValidationContext<'_>,
    config: &JudgeGate,
    dialogue: &mut PriorDialogue<'a>,
) -> std::result::Result<(bool, bool), ValidationDecision> {
    let mut check = |kind: Requirement| kind.assess(local, input, task, config, dialogue);
    if !changed && !tested && !check(Requirement::Either)? {
        return Ok((false, false));
    }
    let edit_due = !changed && check(Requirement::Edit)?;
    let test_due = if tested {
        false
    } else {
        match check(Requirement::Test) {
            Ok(due) => due,
            // Failing the known edit obligation remains sound even if the other requirement is unresolved.
            Err(ValidationDecision::Complete {
                outcome: GateOutcome::Unknown,
                ..
            }) if edit_due => false,
            Err(next) => return Err(next),
        }
    };
    if !changed && !tested && !edit_due && !test_due {
        return Err(decision(
            GateOutcome::Unknown,
            "Inconsistent assessment of required repository effects",
        ));
    }
    Ok((edit_due, test_due))
}

impl Requirement {
    fn assess<'a>(
        self,
        local: bool,
        i: &'a ValidationInput<'_>,
        task: &TaskValidationContext<'_>,
        config: &JudgeGate,
        dialogue: &mut PriorDialogue<'a>,
    ) -> std::result::Result<bool, ValidationDecision> {
        let (id, action) = match self {
            Self::Test if local => (
                "test_requirement",
                "verifying a successful test or a built artifact with current host evidence",
            ),
            Self::Either if local => (
                "effect_requirement",
                "changing repository files or verifying tests or build artifacts",
            ),
            Self::Test => ("test_requirement", "running repository tests"),
            Self::Edit => (
                "edit_requirement",
                "changing repository file contents, including documentation",
            ),
            Self::Either => (
                "effect_requirement",
                "changing repository file contents or executing repository tests (or both)",
            ),
        };
        let reference = format!("referenced_{id}");
        let first = i.observations.get(id);
        let resolved = i.observations.get(&reference);
        if let Some(observation) = resolved
            && let ValidationObservationRequest::Judge { response, .. } = &observation.request
        {
            match dialogue {
                PriorDialogue::Bound(sources) => sources.push(response),
                _ => *dialogue = PriorDialogue::Bound(vec![response]),
            }
        }
        // Only the joint negative below certifies both a standalone target and no required effect.
        // An answer about one missing effect cannot make the target's source optional.
        if self == Self::Either
            && *dialogue == PriorDialogue::Unassessed
            && first
                .is_some_and(|item| matches!(item.result, ObservationResult::Judge { score: 0.0 }))
        {
            *dialogue = PriorDialogue::Optional;
        }
        match resolved.or(first).map(|o| &o.result) {
            Some(ObservationResult::Judge { score: 0.0 }) => Ok(false),
            Some(ObservationResult::Judge { score: 1.0 }) => Ok(true),
            _ if first.is_none()
                || (resolved.is_none()
                    && (task.operator_guidance().is_some()
                        || task.previous_exchange().is_some())) =>
            {
                // This observation deliberately omits the candidate and tool output. Asking it to
                // verify fulfillment would make an explicit read look like an unresolved reference.
                let mut predicate = config.clone();
                predicate.criteria = vec![format!(
                    "Classify the current request, not the answer or the evidence. The response field contains classification metadata, not an attempted answer. Set overall_score to 1 if the operator requires {action} now, or 0 if not. Discussion, previous work and deferred actions do not require that effect now. Return 0.5 if the requested action or target is unclear, including an unresolved reference to earlier dialogue. Use earlier dialogue only to resolve references. Missing workspace contents or results do not by themselves make the request ambiguous."
                )];
                if self == Self::Either && first.is_none() {
                    predicate.criteria.push("Return 0 only if neither effect is required and the request can be understood without earlier dialogue. If earlier dialogue is needed to identify the requested answer or target, return 0.5 even for discussion only.".into());
                }
                let (id, dialogue) = if first.is_some() {
                    (reference.as_str(), PriorDialogue::Required)
                } else {
                    (id, PriorDialogue::Omit)
                };
                Err(observe(
                    id,
                    predicate,
                    task,
                    i.scope.objective_revision,
                    json!({}),
                    dialogue,
                ))
            }
            _ => Err(decision(
                GateOutcome::Unknown,
                "Required repository effects could not be resolved",
            )),
        }
    }
}

#[derive(PartialEq)]
enum PriorDialogue<'a> {
    Unassessed,
    Omit,
    Optional,
    Required,
    Bound(Vec<&'a str>),
}

// Preserve the current objective, revision and receipts. Prior dialogue is optional and is the first
// thing omitted when a managed observation would exceed the framework's serialized request bound.
fn observe(
    id: &str,
    config: JudgeGate,
    task: &TaskValidationContext<'_>,
    revision: u64,
    mut body: Value,
    dialogue: PriorDialogue<'_>,
) -> ValidationDecision {
    body["observation"] = json!(id);
    body["objective_revision"] = json!(revision);
    let request = |data: &Value| ValidationObservationRequest::Judge {
        id: id.to_owned(),
        config: config.clone(),
        objective: task.objective.to_owned(),
        response: data.to_string(),
    };
    if dialogue != PriorDialogue::Omit
        && let Some((user, assistant)) = task.previous_exchange()
    {
        let earlier = task.earlier_dialogue();
        if !earlier.is_empty() {
            body["earlier_dialogue"] = json!(earlier);
        }
        body["preceding_exchange"] = json!({"operator":user,"assistant":assistant});
    }
    if dialogue != PriorDialogue::Omit
        && let Some(guidance) = task.operator_guidance()
    {
        body["current_operator_guidance"] = json!(guidance);
    }
    // Reentry after a pause may see a different memory projection. The acknowledged lookup
    // identifies exactly which source material was used to resolve this attempt's objective.
    if let PriorDialogue::Bound(sources) = &dialogue {
        let retained = sources.iter().all(|source| {
            serde_json::from_str::<Value>(source).is_ok_and(|lookup| {
                [
                    "preceding_exchange",
                    "earlier_dialogue",
                    "current_operator_guidance",
                ]
                .iter()
                .all(|field| lookup.get(*field) == body.get(*field))
            })
        });
        if !retained {
            return decision(
                GateOutcome::Unknown,
                "Resolved reference is no longer available",
            );
        }
    }
    if dialogue == PriorDialogue::Required
        && body.get("preceding_exchange").is_none()
        && task.operator_guidance().is_none()
        && body["selection_guidance"]
            .as_array()
            .is_none_or(Vec::is_empty)
    {
        return decision(
            GateOutcome::Unknown,
            "No prior exchange available for the required reference",
        );
    }
    // Both boolean flags may need publishing on the next round; false has the larger JSON encoding.
    let reserved_metrics = obligation_metrics(false, false);
    let fits = |r: &ValidationObservationRequest| {
        task.validate_judge_checkpoint(r, &Value::Null, &reserved_metrics)
            .is_ok()
    };
    let mut observation = request(&body);
    if !fits(&observation) {
        // A fully receipted operation may never have needed an effect assessment. Before removing
        // history, establish that the requested target is intelligible without that history.
        if dialogue == PriorDialogue::Unassessed && body.get("preceding_exchange").is_some() {
            let mut standalone = config;
            standalone.criteria = vec!["Return 1 only if the current objective identifies what would satisfy it without earlier conversation, otherwise return 0.".into()];
            return observe(
                "standalone_objective",
                standalone,
                task,
                revision,
                json!({}),
                PriorDialogue::Omit,
            );
        }
        if dialogue != PriorDialogue::Optional
            || body
                .as_object_mut()
                .unwrap()
                .remove("preceding_exchange")
                .is_none()
        {
            return decision(
                GateOutcome::Unknown,
                "Required judge evidence exceeds the checkpoint bound",
            );
        }
        body.as_object_mut().unwrap().remove("earlier_dialogue");
        body["preceding_exchange_omitted"] = json!(true);
        observation = request(&body);
        if !fits(&observation) {
            return decision(
                GateOutcome::Unknown,
                "Current objective and evidence exceed the checkpoint bound",
            );
        }
    }
    ValidationDecision::NeedObservations {
        requests: vec![observation],
        checkpoint: Value::Null,
    }
}

pub(super) fn install_checks(
    ext: &mut AutonomyExtensions,
    state: Arc<State>,
    check_ids: impl IntoIterator<Item = String>,
) -> ai_agents::Result<()> {
    ext.register_validator(Arc::new(Evidence {
        descriptor: AdapterDescriptor {
            id: "repository.receipts".into(),
            contract_version: 1,
            needs_judge: true,
            requires_host_revision: true,
            ..Default::default()
        },
        state: state.clone(),
    }))?;
    for id in check_ids {
        ext.register_validation_target(&id, "repository", state.clone())?;
    }
    Ok(())
}
