// Confirm actual receipts before asking the configured judge whether they address this request.
use super::*;
use ai_agents::autonomy::{
    JudgeGate, ObservationResult, TaskValidationContext, ValidationObservationRequest,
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

impl AutonomyValidator for Evidence {
    fn descriptor(&self) -> &AdapterDescriptor {
        &self.descriptor
    }
    fn validate_config(&self, config: &Value) -> ai_agents::Result<()> {
        let gate: JudgeGate = serde_json::from_value(config.clone())?;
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
        let revision = self.state.current();
        let tested = self.state.tested.lock().unwrap();
        let mut checks = BTreeMap::new();
        if let Some(policy) = &self.state.local {
            for c in &policy.checks {
                checks.insert(c.id.clone(), json!({"id":c.id,"argv":c.argv}));
            }
        }
        let mut has_current_pass = false;
        let mut restricted_latest = BTreeMap::new();
        let mut changed = false;
        let mut facts = Vec::new();
        let mut attempts = Vec::new();
        for observation in &i.evidence.tools {
            if !observation.complete || !observation.identity.eligible(i.scope, false, false) {
                continue;
            }
            let tool = &observation.value;
            let eligible = ai_agents::autonomy::tool_record_eligible(tool);
            let mut fact = json!({"tool":tool.canonical_id,"executed":tool.executed,"success":eligible && tool.success,"approval":tool.approval,"path":tool.executed_arguments.get("path")});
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
                let attestation = tested.get(&tool.call_id).filter(|proof| {
                    Some(&proof.revision) == revision.as_ref()
                        && proof.operands == tool.executed_arguments
                });
                let current = eligible
                    && tool.success
                    && attestation.is_some_and(|proof| {
                        proof.passed
                            && proof.artifact == check.and_then(local::Check::artifact_version)
                    })
                    && check
                        .map_or_else(|| command::passed(&receipt, name), |c| c.matches(&receipt));
                let check_id = if local.is_none() {
                    // The restricted runner returns its exact normalized argv, not a shell display string.
                    // The host attestation above still binds a pass to the actual call, reviewed operands and source.
                    let id = restricted_check_id(&tool.executed_arguments["cwd"], argv, name);
                    checks
                        .entry(id.clone())
                        .or_insert_with(|| json!({"id":id,"argv":argv,"expected_test":name}));
                    let latest = restricted_latest
                        .entry(id.clone())
                        .or_insert((observation.identity.sequence, current));
                    if latest.0 < observation.identity.sequence {
                        *latest = (observation.identity.sequence, current);
                    }
                    Some(id)
                } else {
                    check.map(|c| c.id.clone())
                };
                let exit = (eligible
                    && attestation.is_some()
                    && receipt["execution_state"] == "finished"
                    && receipt["termination"] == "exited")
                    .then(|| receipt["exit_code"].as_i64())
                    .flatten();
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
                    verified: current,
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
                    fact["verified_result"] =
                        json!({"exit_code":receipt["exit_code"],"stdout":receipt["stdout"]});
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
                changed |= applied;
                fact["changed"] = json!(applied);
                fact["change"] = tool.executed_arguments.clone();
            }
            facts.push(fact);
        }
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
        let mut retained = None;
        let mut evaluate = || -> ai_agents::Result<ValidationDecision> {
            let config: JudgeGate = serde_json::from_value(i.config.clone())?;
            // Preserve the restricted adapter's existing requirement to repair a failed target.
            // Only resolve multiplicity once actual receipts could otherwise allow completion.
            if restricted_latest.values().any(|(_, pass)| !pass) {
                return Ok(unmet(false, true));
            }
            if self.state.local.is_some()
                || !attempts.is_empty()
                || matching_results().any(|r| r.metrics.get("command_requirements").is_some())
            {
                let needs = match outcomes::resolve(i, task, &checks, &self.state.root, &config) {
                    Ok(needs) => needs,
                    Err(next) => return Ok(next),
                };
                let proven = needs.matches(&checks, &mut attempts);
                if proven.is_some() {
                    retained = Some(json!(needs));
                }
                match proven {
                    Some(true) => {
                        if let Err(next) =
                            needs.verify_report(&attempts, i, &answer.value.response, &config)
                        {
                            return Ok(next);
                        }
                    }
                    Some(false) => {
                        return Ok(decision(
                            GateOutcome::Fail,
                            "Requested command outcomes lack current execution evidence",
                        ));
                    }
                    None => {
                        return Ok(decision(
                            GateOutcome::Unknown,
                            "Requested command targets or counts could not be resolved",
                        ));
                    }
                }
            }
            let edit_due = !changed && remembered("edit_required");
            let test_due = !has_current_pass && remembered("test_required");
            if edit_due || test_due {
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
                Ok((edit, test)) => return Ok(unmet(edit, test)),
                Err(next) => return Ok(next),
            }
            if let Some(item) = i.observations.get("relevance") {
                let outcome = match item.result {
                    ObservationResult::Judge { score }
                        if score >= config.pass_threshold.unwrap_or(0.8) =>
                    {
                        GateOutcome::Pass
                    }
                    ObservationResult::Judge { .. } => GateOutcome::Fail,
                    _ => GateOutcome::Unknown,
                };
                return Ok(decision(outcome, "Request and current repository evidence"));
            }
            let mut body = json!({"reply":answer.value.response,"current_task_receipts":facts});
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
                    && (projected.source.is_some() || retained.is_some()))
            {
                let mut reserved = obligation_metrics(false, false);
                if projected.source.is_some() {
                    reserved["required_dialogue"] = json!(projected);
                }
                if let Some(needs) = &retained {
                    reserved["command_requirements"] = needs.clone();
                }
                if task
                    .validate_model_observation_checkpoint(request, checkpoint, &reserved)
                    .is_err()
                {
                    outcome = decision(
                        GateOutcome::Unknown,
                        "Required selection and receipts exceed the checkpoint bound",
                    );
                }
            }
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
        if self.state.local.is_some()
            && self.state.results.is_some()
            && let ValidationDecision::Complete {
                outcome, reason, ..
            } = &outcome
        {
            self.state.record(json!({"event":"validation","outcome":outcome,"reason":reason,"objective_revision":i.scope.objective_revision}));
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
                let mut predicate = config.clone();
                predicate.criteria = vec![format!(
                    "Set the JSON overall_score field to 1 if the CURRENT operator objective requires {action} now, or 0 otherwise. Distinguish requested actions from discussion, previous work, or deferred actions. Use 0.5 whenever a reference needed to evaluate fulfillment cannot be resolved from the supplied data, even if the type of action is obvious. Use preceding dialogue only to resolve that reference."
                )];
                if self == Self::Either && first.is_none() {
                    predicate.criteria.push("A zero score certifies BOTH that this objective is self-contained for judging its answer and that neither effect is required. If earlier dialogue is needed to identify the requested answer or target, return 0.5 even for discussion only.".into());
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
