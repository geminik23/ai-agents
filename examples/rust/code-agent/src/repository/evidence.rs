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

fn decision(outcome: GateOutcome, reason: &str) -> ValidationDecision {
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
        let mut required = BTreeSet::new();
        let mut passed = BTreeSet::new();
        let mut facts = Vec::new();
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
                let contract = (argv.to_string(), name.to_string());
                required.insert(contract.clone());
                let current = eligible
                    && tool.success
                    && revision.is_some()
                    && command::passed(&receipt, name)
                    && tested.get(&tool.call_id) == revision.as_ref();
                if current {
                    passed.insert(contract);
                }
                fact["command"] = argv.clone();
                fact["named_test"] = json!(name);
                fact["verified_on_current_files"] = json!(current);
            } else if matches!(tool.canonical_id.as_str(), "file_edit" | "file_write") {
                fact["changed"] = json!(eligible && tool.success && performed(&tool.output));
                fact["change"] = tool.executed_arguments.clone();
            }
            facts.push(fact);
        }
        let needs_receipt = || ValidationDecision::Complete {
            outcome: GateOutcome::Fail,
            reason: "The objective requires a matching passing test on the current source".into(),
            metrics: json!({"test_required":true}),
            evidence_refs: vec![],
        };
        if !required.is_subset(&passed) {
            return Ok(needs_receipt());
        }
        let config: JudgeGate = serde_json::from_value(i.config.clone())?;
        if passed.is_empty() {
            // An acknowledged obligation survives guidance and rework, but never a different objective.
            if i.evidence.validations.iter().any(|v| {
                v.identity.key == i.scope.key
                    && v.identity.objective_revision == i.scope.objective_revision
                    && v.identity.config_identity == i.identity.config_identity
                    && v.metrics["test_required"] == true
            }) {
                return Ok(needs_receipt());
            }
            // First interpret the active objective in isolation. Previous work may resolve an ambiguous
            // reference, but a previous request to run tests cannot impose that requirement on a new task.
            let requirement = i.observations.get("test_requirement");
            let contextual = i.observations.get("referenced_test_requirement");
            match contextual.or(requirement).map(|o| &o.result) {
                Some(ObservationResult::Judge { score: 0.0 }) => (),
                Some(ObservationResult::Judge { score: 1.0 }) => return Ok(needs_receipt()),
                _ if requirement.is_none()
                    || (contextual.is_none() && task.previous_exchange().is_some()) =>
                {
                    let resolve_reference = requirement.is_some();
                    let mut predicate = config.clone();
                    predicate.criteria = vec![concat!(
                        "Classify only the action requested by the CURRENT objective. Set the JSON overall_score ",
                        "field to 1 for a request to execute tests now, or 0 for a request for other work. ",
                        "Discussing tests, deferring them, or documenting a previously verified change does not ",
                        "request a new test. If the objective cannot be understood without missing context, ",
                        "set overall_score to 0.5. Use preceding dialogue only to identify a referenced action."
                    ).into()];
                    let id = if resolve_reference {
                        "referenced_test_requirement"
                    } else {
                        "test_requirement"
                    };
                    return Ok(observe(
                        id,
                        predicate,
                        task,
                        i.identity,
                        json!({}),
                        if resolve_reference {
                            PriorDialogue::Required
                        } else {
                            PriorDialogue::Omit
                        },
                    ));
                }
                _ => {
                    return Ok(decision(
                        GateOutcome::Unknown,
                        "Test requirement could not be resolved",
                    ));
                }
            }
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
        Ok(observe(
            "relevance",
            config,
            task,
            i.identity,
            json!({"reply":answer.value.response,"current_task_receipts":facts}),
            PriorDialogue::Optional,
        ))
    }
}

#[derive(PartialEq)]
enum PriorDialogue {
    Omit,
    Optional,
    Required,
}

// Preserve the current objective, revision and receipts. Prior dialogue is optional and is the first
// thing omitted when a managed observation would exceed the framework's serialized request bound.
fn observe(
    id: &str,
    config: JudgeGate,
    task: &TaskValidationContext<'_>,
    identity: &ai_agents::autonomy::EvidenceIdentity,
    mut body: Value,
    dialogue: PriorDialogue,
) -> ValidationDecision {
    body["observation"] = json!(id);
    body["objective_revision"] = json!(identity.objective_revision);
    let request = |data: &Value| ValidationObservationRequest::Judge {
        id: id.to_owned(),
        config: config.clone(),
        objective: task.objective.to_owned(),
        response: data.to_string(),
    };
    if dialogue != PriorDialogue::Omit
        && let Some((user, assistant)) = task.previous_exchange()
    {
        body["preceding_exchange"] = json!({"operator":user,"assistant":assistant});
    }
    let mut observation = request(&body);
    if dialogue == PriorDialogue::Required
        && (body.get("preceding_exchange").is_none()
            || observation.validate_size(identity).is_err())
    {
        return decision(
            GateOutcome::Unknown,
            "Cannot resolve the reference within the managed observation bound",
        );
    }
    if observation.validate_size(identity).is_err() {
        if body
            .as_object_mut()
            .unwrap()
            .remove("preceding_exchange")
            .is_some()
        {
            body["preceding_exchange_omitted"] = json!(true);
            observation = request(&body);
        }
        if observation.validate_size(identity).is_err() {
            return decision(
                GateOutcome::Unknown,
                "Current objective and evidence exceed the managed observation bound",
            );
        }
    }
    ValidationDecision::NeedObservations {
        requests: vec![observation],
        checkpoint: Value::Null,
    }
}

pub(super) fn install(
    ext: &mut AutonomyExtensions,
    state: Arc<State>,
    check_id: &str,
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
    ext.register_validation_target(check_id, "repository", state)?;
    Ok(())
}
