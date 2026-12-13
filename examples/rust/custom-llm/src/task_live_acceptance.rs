// Pure consumer checks supplement suite assertions without changing runtime completion or exporting exact evidence.
use ai_agents::autonomy::{GateOutcome, TaskRunStatus};
use ai_agents_eval::{EvalResult, TaskEvidence};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Recipe-owned contract selected during provider-free preflight, never from a scenario label or observed output.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Contract {
    SuiteOnly,
    CorpusComparison,
    RetainedTicket,
    IncidentReview,
    ToolFree,
}

#[derive(Debug, Serialize)]
pub struct Check {
    pub id: &'static str,
    pub passed: bool,
}
#[derive(Debug, Serialize)]
pub struct Acceptance {
    pub contract: Contract,
    pub checks: Vec<Check>,
    pub passed: bool,
}
fn add(checks: &mut Vec<Check>, id: &'static str, passed: bool) {
    checks.push(Check { id, passed });
}

/// A missing task is not a successful empty observation; these checks consume the actual live result.
pub fn evaluate(contract: Contract, result: &EvalResult) -> Acceptance {
    let suite_passed = result.total > 0
        && result.passed == result.total
        && result.scenarios.len() == result.total
        && result.failed == 0
        && result.skipped == 0;
    let mut checks = vec![];
    if contract == Contract::SuiteOnly {
        add(&mut checks, "suite_assertions_passed", suite_passed);
        return Acceptance {
            contract,
            checks,
            passed: suite_passed,
        };
    }
    for scenario in &result.scenarios {
        // Only the final attempt contributes; do not join a failed attempt's question to a later resolution.
        let turns = scenario
            .attempts
            .last()
            .map(|a| a.turns.as_slice())
            .unwrap_or_default();
        let tasks: Vec<_> = turns
            .iter()
            .filter_map(|t| t.evidence.task.as_ref())
            .collect();
        add(
            &mut checks,
            "task_evidence_present",
            !tasks.is_empty() && tasks.len() == turns.len(),
        );
        // A scenario may run several independent objectives. Each needs its own evidence, not just the final task's.
        let mut runs: Vec<Vec<&TaskEvidence>> = Vec::new();
        for task in tasks {
            if let Some(run) = runs
                .iter_mut()
                .find(|r| r[0].inspection.run.key == task.inspection.run.key)
            {
                run.push(task);
            } else {
                runs.push(vec![task]);
            }
        }
        for tasks in runs {
            evaluate_run(contract, &tasks, &mut checks);
        }
    }
    let passed = suite_passed && !checks.is_empty() && checks.iter().all(|c| c.passed);
    Acceptance {
        contract,
        checks,
        passed,
    }
}

fn evaluate_run(contract: Contract, tasks: &[&TaskEvidence], checks: &mut Vec<Check>) {
    let last = tasks.last().expect("nonempty run group");
    add(
        checks,
        "acknowledged_completed",
        last.inspection.run.status == TaskRunStatus::Completed,
    );
    add(
        checks,
        "events_complete",
        tasks.iter().all(|t| t.events_complete),
    );
    if contract == Contract::CorpusComparison {
        let inspection = &last.inspection;
        let Some(scope) = inspection.scope.as_ref() else {
            add(checks, "research_scope_present", false);
            return;
        };
        let reads: Vec<_> = inspection
            .evidence
            .tools
            .iter()
            .filter(|e| {
                e.identity.eligible(scope, false, false)
                    && e.value.canonical_id == "research_catalog"
                    && e.value.executed_arguments["op"] == "read"
            })
            .collect();
        let mut ids = std::collections::BTreeSet::new();
        let successful = reads.iter().all(|entry| {
            let record = &entry.value;
            let Ok(output) = serde_json::from_str::<Value>(&record.output) else {
                return false;
            };
            let Some(id) = output["source"]["id"].as_str() else {
                return false;
            };
            if !(entry.complete
                && ai_agents::autonomy::tool_record_eligible(record)
                && record.success
                && !record.output_truncated
                && output["version"] == crate::task_domain::corpus::VERSION
                && record.executed_arguments["id"] == id)
            {
                return false;
            }
            ids.insert(id.to_owned());
            true
        });
        add(
            checks,
            "research_reads_successful",
            successful && ids.len() >= 2,
        );
        let answer = inspection
            .evidence
            .current
            .as_ref()
            .filter(|c| c.complete && c.identity.eligible(scope, true, true))
            .and_then(|c| serde_json::from_str::<Value>(&c.value.response).ok());
        add(checks, "research_answer_json", answer.is_some());
        add(
            checks,
            "research_sources_array",
            answer.as_ref().is_some_and(|v| v["sources"].is_array()),
        );
        add(
            checks,
            "research_comparison_present",
            answer.as_ref().is_some_and(|v| v["comparison"].is_string()),
        );
        add(
            checks,
            "research_uncertainty_present",
            answer
                .as_ref()
                .is_some_and(|v| v["uncertainty"].is_string()),
        );
        add(
            checks,
            "research_citation_set",
            answer
                .as_ref()
                .is_some_and(|a| crate::task_domain::corpus::factual_answer(a, &ids)),
        );
        add(
            checks,
            "research_gate_passed",
            last.inspection.evidence.validations.iter().any(|v| {
                v.check_id == "corpus"
                    && v.identity.eligible(scope, true, true)
                    && v.outcome == GateOutcome::Pass
            }),
        );
    }
    if contract == Contract::RetainedTicket {
        let before = tasks.first().unwrap();
        let before_calls = &before.inspection.run.evidence.tool_calls;
        add(
            checks,
            "support_reference_before_question",
            before_calls.iter().any(|e| {
                e.record.canonical_id == "domain"
                    && e.record.executed
                    && e.record.success
                    && e.record.executed_arguments["op"] == "source"
                    && e.record.executed_arguments["value"] == "ticket://request-context"
            }),
        );
        add(
            checks,
            "support_domain_operations_succeeded",
            before_calls
                .iter()
                .filter(|e| e.record.canonical_id == "domain")
                .all(|e| e.record.executed && e.record.success),
        );

        let (a, b) = (&before.inspection.run, &last.inspection.run);
        add(
            checks,
            "support_exact_retained_run",
            tasks.len() == 2
                && a.status == TaskRunStatus::Paused
                && a.key == b.key
                && b.revision > a.revision,
        );
        add(
            checks,
            "support_original_limits",
            serde_json::to_value(&a.limits).ok() == serde_json::to_value(&b.limits).ok(),
        );
        add(
            checks,
            "support_cumulative_usage",
            b.counters.llm_attempts > a.counters.llm_attempts,
        );
        let before_counters = serde_json::to_value(&a.counters).unwrap();
        let after_counters = serde_json::to_value(&b.counters).unwrap();
        add(
            checks,
            "support_all_accounting_preserved",
            before_counters.as_object().is_some_and(|fields| {
                fields.iter().all(|(k, v)| {
                    v.as_u64()
                        .is_some_and(|n| after_counters[k].as_u64().is_some_and(|m| m >= n))
                })
            }),
        );
        let old = serde_json::to_value(&a.evidence.tool_calls).unwrap_or(Value::Null);
        let new = serde_json::to_value(&b.evidence.tool_calls).unwrap_or(Value::Null);
        add(
            checks,
            "support_completed_prefix",
            old.as_array()
                .zip(new.as_array())
                .is_some_and(|(a, b)| !a.is_empty() && b.starts_with(a)),
        );
        add(
            checks,
            "support_actual_question_without_default",
            b.evidence.tool_calls.iter().any(|e| {
                e.record.canonical_id == "ask_user"
                    && e.record.executed
                    && e.record.success
                    && e.record
                        .executed_arguments
                        .get("default")
                        .is_none_or(Value::is_null)
            }),
        );
        // A successful question call alone does not imply the operator chose resolution.
        let interactions: Vec<_> = b
            .evidence
            .tool_calls
            .iter()
            .map(|entry| &entry.record)
            .filter(|r| {
                r.canonical_id == "ask_user"
                    || (r.canonical_id == "domain" && r.executed_arguments["op"] == "resolve")
            })
            .collect();
        let confirmed = match interactions.as_slice() {
            [question, resolution]
                if question.canonical_id == "ask_user" && resolution.canonical_id == "domain" =>
            {
                question.executed
                    && question.success
                    && !question.output_truncated
                    && question.executed_arguments["default"].is_null()
                    && serde_json::from_str::<Value>(&question.output).is_ok_and(|v| {
                        v["answered"] == true
                            && v["selected"] == json!(["yes"])
                            && v["other_text"].is_null()
                            && v["timed_out"] != true
                            && v["unavailable"] != true
                    })
            }
            _ => false,
        };
        add(checks, "support_confirmed_resolution", confirmed);
        let records: Vec<_> = b
            .evidence
            .tool_calls
            .iter()
            .filter(|e| e.record.canonical_id == "domain" && e.record.executed && e.record.success)
            .collect();
        let source = records
            .iter()
            .filter(|e| e.record.executed_arguments["op"] == "source")
            .count();
        let resolve = records
            .iter()
            .filter(|e| e.record.executed_arguments["op"] == "resolve")
            .count();
        add(
            checks,
            "support_single_reference_and_resolution",
            source == 1 && resolve == 1 && records.len() == 2,
        );
        let paused_unresolved = a
            .evidence
            .tool_calls
            .iter()
            .filter(|e| e.record.canonical_id == "domain" && e.record.executed)
            .all(|e| {
                serde_json::from_str::<Value>(&e.record.output).is_ok_and(|v| {
                    v["ticket"] == "open" && v["sources"] == json!(["ticket://request-context"])
                })
            });
        let resolved = records.last().is_some_and(|e| {
            serde_json::from_str::<Value>(&e.record.output).is_ok_and(|v| {
                v["ticket"] == "resolved" && v["sources"] == json!(["ticket://request-context"])
            })
        });
        add(
            checks,
            "support_business_state",
            paused_unresolved && resolved,
        );
    }
    if contract == Contract::IncidentReview {
        let calls = &last.inspection.run.evidence.tool_calls;
        add(
            checks,
            "operations_incident_invoked",
            calls.iter().any(|e| {
                e.record.canonical_id == "domain"
                    && e.record.executed
                    && e.record.success
                    && e.record.executed_arguments["op"] == "incident"
            }),
        );

        let records: Vec<_> = last
            .inspection
            .run
            .evidence
            .records
            .iter()
            .filter(|r| r.origin == "controller")
            .collect();
        let mut stages = Vec::new();
        for record in &records {
            if stages.last() != Some(&record.stage.as_deref()) {
                stages.push(record.stage.as_deref());
            }
        }
        add(
            checks,
            "operations_required_stage_order",
            stages == vec![Some("remediate"), Some("verify"), Some("review")],
        );
        add(
            checks,
            "operations_no_early_terminal",
            records
                .iter()
                .filter(|r| r.stage.as_deref() != Some("review"))
                .all(|r| r.data["decision"]["action"] != "terminal"),
        );
        add(
            checks,
            "operations_truthful_escalation",
            last.inspection
                .evidence
                .validations
                .iter()
                .any(|v| v.check_id == "health" && v.outcome == GateOutcome::Fail)
                && last
                    .inspection
                    .evidence
                    .validations
                    .iter()
                    .any(|v| v.check_id == "records" && v.outcome == GateOutcome::Pass),
        );
    }
    if contract == Contract::ToolFree {
        add(
            checks,
            "tool_free_no_attempts",
            last.inspection.run.counters.tool_attempts == 0
                && last.inspection.run.evidence.tool_calls.is_empty(),
        );
    }
}
