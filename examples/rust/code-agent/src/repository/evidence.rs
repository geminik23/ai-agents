// Confirm actual receipts before asking the configured judge whether they address this request.
use super::*;
use ai_agents::autonomy::{JudgeGate, ObservationResult, ValidationObservationRequest};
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

    fn evaluate(&self, i: &ValidationInput<'_>) -> ai_agents::Result<ValidationDecision> {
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
        if !required.is_subset(&passed) {
            return Ok(decision(
                GateOutcome::Fail,
                "A reviewed test has no matching pass on the current source",
            ));
        }
        let config: JudgeGate = serde_json::from_value(i.config.clone())?;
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
        let conversation = self.state.conversation.lock().unwrap();
        let objective = conversation.last().cloned().unwrap_or_default();
        let response = json!({"preceding_conversation":conversation.split_last().map(|(_,history)|history),"reply":answer.value.response,"current_task_receipts":facts});
        Ok(ValidationDecision::NeedObservations {
            requests: vec![ValidationObservationRequest::Judge {
                id: "relevance".into(),
                config,
                objective,
                response: response.to_string(),
            }],
            checkpoint: Value::Null,
        })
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
