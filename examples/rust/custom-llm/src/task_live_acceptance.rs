// Pure consumer checks supplement suite assertions without changing runtime completion or exporting exact evidence.
use ai_agents::autonomy::{GateOutcome, TaskRunStatus, latest_validation, tool_record_eligible};
use ai_agents_eval::{EvalResult, TaskEvidence};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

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

// Never serialize the operator objective. Scenario IDs only join a result to its preflight declaration.
pub struct SuiteContract {
    pub kind: Contract,
    pub(crate) reports: BTreeMap<String, CatalogReport>,
}
pub(crate) struct CatalogReport {
    pub profile: String,
    pub objective: String,
    pub fields: Vec<String>,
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
pub fn evaluate(suite: &SuiteContract, result: &EvalResult) -> Acceptance {
    let contract = suite.kind;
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
    let mut pending: BTreeSet<_> = suite.reports.keys().collect();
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
        let report = suite.reports.get(&scenario.id);
        if report.is_some() {
            add(
                &mut checks,
                "research_requested_run",
                pending.remove(&scenario.id)
                    && runs.len() == 1
                    && turns.len() == 1
                    && turns[0].response_present,
            );
        }
        for tasks in runs {
            evaluate_run(contract, &tasks, report, &mut checks);
        }
    }
    if !pending.is_empty() {
        add(&mut checks, "research_requested_run", false);
    }
    let passed = suite_passed && !checks.is_empty() && checks.iter().all(|c| c.passed);
    Acceptance {
        contract,
        checks,
        passed,
    }
}

fn evaluate_run(
    contract: Contract,
    tasks: &[&TaskEvidence],
    report: Option<&CatalogReport>,
    checks: &mut Vec<Check>,
) {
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
        let documents = crate::task_domain::corpus::documents();
        let docs = documents.as_array().unwrap();
        let expected: BTreeMap<_, _> = docs
            .iter()
            .map(|d| (d["id"].as_str().unwrap(), d))
            .collect();
        let calls = inspection.evidence.tools.iter().filter(|entry| {
            entry.identity.eligible(scope, false, false)
                && entry.value.canonical_id == "research_catalog"
        });
        let listed = calls
            .clone()
            .filter_map(|entry| {
                let record = &entry.value;
                let output: Value = serde_json::from_str(&record.output).ok()?;
                let rows = output["sources"].as_array()?;
                (entry.complete
                    && tool_record_eligible(record)
                    && record.success
                    && !record.output_truncated
                    && record.executed_arguments == json!({"op":"list"})
                    && output["version"] == crate::task_domain::corpus::VERSION
                    && rows.len() == docs.len()
                    && docs.iter().all(|doc| {
                        rows.iter()
                            .any(|row| row["id"] == doc["id"] && row["title"] == doc["title"])
                    }))
                .then_some(entry.identity.sequence)
            })
            .min();
        // Denied proposals are audit records, not failed reads. Any executed but invalid read still fails acceptance.
        let reads: Vec<_> = calls
            .filter(|e| e.value.executed && e.value.executed_arguments["op"] == "read")
            .collect();
        let mut ids = BTreeSet::new();
        let successful = reads.iter().all(|entry| {
            let record = &entry.value;
            let Ok(output) = serde_json::from_str::<Value>(&record.output) else {
                return false;
            };
            let Some(id) = output["source"]["id"].as_str() else {
                return false;
            };
            if !(entry.complete
                && tool_record_eligible(record)
                && expected.get(id).copied() == Some(&output["source"])
                && record.success
                && !record.output_truncated
                && output["version"] == crate::task_domain::corpus::VERSION
                && record.executed_arguments == json!({"op":"read", "id":id}))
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
        if let Some(report) = report {
            add(
                checks,
                "research_report_identity",
                inspection.run.profile.as_ref() == Some(&report.profile)
                    && inspection.run.objective == report.objective
                    && inspection.run.objective_revision == 0
                    && scope.key == inspection.run.key
                    && scope.objective_revision == inspection.run.objective_revision,
            );
            add(
                checks,
                "research_list_before_reads",
                listed.is_some_and(|seq| reads.iter().all(|r| seq < r.identity.sequence)),
            );
            add(
                checks,
                "research_full_coverage",
                successful && expected.keys().all(|id| ids.contains(*id)),
            );
        }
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
            answer.as_ref().is_some_and(|v| {
                v["comparison"]
                    .as_str()
                    .is_some_and(|s| !s.trim().is_empty())
            }),
        );
        add(
            checks,
            "research_uncertainty_present",
            answer.as_ref().is_some_and(|v| {
                v["uncertainty"]
                    .as_str()
                    .is_some_and(|s| !s.trim().is_empty())
            }),
        );
        // Check the submitted rows against source data, not the validator's decision or interpreter selection.
        let rows = answer.as_ref().and_then(|a| a["sources"].as_array());
        add(
            checks,
            "research_citation_set",
            rows.is_some_and(|rows| {
                rows.len() == ids.len()
                    && ids.iter().all(|id| {
                        rows.iter()
                            .find(|row| row["id"] == *id)
                            .and_then(Value::as_object)
                            .is_some_and(|row| {
                                expected.get(id.as_str()).is_some_and(|doc| {
                                    row.iter().all(|(k, v)| doc.get(k) == Some(v))
                                })
                            })
                    })
            }),
        );
        if let Some(report) = report {
            add(
                checks,
                "research_required_fields",
                rows.is_some_and(|rows| {
                    rows.len() == docs.len()
                        && docs.iter().all(|doc| {
                            rows.iter().any(|row| {
                                row["id"] == doc["id"]
                                    && report.fields.iter().all(|key| {
                                        doc.get(key).is_some_and(|v| row.get(key) == Some(v))
                                    })
                            })
                        })
                }),
            );
        }
        add(
            checks,
            "research_gate_passed",
            latest_validation(&inspection.evidence.validations, "corpus", scope).is_some_and(|v| {
                v.identity.eligible(scope, true, true) && v.outcome == GateOutcome::Pass
            }),
        );
    }
    if contract == Contract::RetainedTicket {
        use ai_agents::autonomy::TaskPendingKind;
        use ai_agents::tools::ToolApprovalStatus;
        let initial = &tasks[0].inspection.run;
        let final_run = &last.inspection.run;
        let calls = &final_run.evidence.tool_calls;
        let ordered = calls.iter().map(|c| c.record.canonical_id.as_str()).eq([
            "ticket_source",
            "ticket_choice",
            "ticket_resolve",
        ]);
        let retained = tasks.len() == 3
            && initial.status == TaskRunStatus::Paused
            && initial
                .pending
                .as_ref()
                .is_some_and(|p| matches!(p.kind, TaskPendingKind::UserQuestion))
            && initial.evidence.tool_calls.len() == 1
            && {
                let review = &tasks[1].inspection.run;
                review.status == TaskRunStatus::Paused
                    && review.evidence.tool_calls.len() == 2
                    && review.pending.as_ref().is_some_and(|p| {
                        matches!(p.kind, TaskPendingKind::Approval)
                            && p.reviewed_action["trigger"]["name"] == "ticket_resolve"
                    })
            }
            && tasks.windows(2).all(|pair| {
                let (a, b) = (&pair[0].inspection.run, &pair[1].inspection.run);
                a.key == b.key
                    && a.objective_revision == b.objective_revision
                    && b.revision > a.revision
            });
        add(checks, "support_exact_retained_run", retained);
        add(
            checks,
            "support_original_limits",
            tasks.iter().all(|t| {
                serde_json::to_value(&initial.limits).ok()
                    == serde_json::to_value(&t.inspection.run.limits).ok()
            }),
        );
        add(
            checks,
            "support_cumulative_usage",
            final_run.counters.llm_attempts > initial.counters.llm_attempts,
        );
        add(
            checks,
            "support_all_accounting_preserved",
            tasks.windows(2).all(|pair| {
                let before = serde_json::to_value(&pair[0].inspection.run.counters).unwrap();
                let after = serde_json::to_value(&pair[1].inspection.run.counters).unwrap();
                before.as_object().is_some_and(|fields| {
                    fields.iter().all(|(k, v)| {
                        v.as_u64()
                            .is_some_and(|n| after[k].as_u64().is_some_and(|m| m >= n))
                    })
                })
            }),
        );
        add(
            checks,
            "support_completed_prefix",
            tasks.windows(2).all(|pair| {
                let old =
                    serde_json::to_value(&pair[0].inspection.run.evidence.tool_calls).unwrap();
                let new =
                    serde_json::to_value(&pair[1].inspection.run.evidence.tool_calls).unwrap();
                old.as_array()
                    .zip(new.as_array())
                    .is_some_and(|(a, b)| !a.is_empty() && b.starts_with(a))
            }),
        );
        add(checks, "support_single_reference_and_resolution", ordered);
        add(
            checks,
            "support_domain_operations_succeeded",
            ordered
                && calls.iter().all(|e| {
                    ai_agents::autonomy::tool_record_eligible(&e.record)
                        && e.record.success
                        && !e.record.output_truncated
                }),
        );
        add(
            checks,
            "support_reference_before_question",
            ordered && calls[0].record.executed_arguments["value"] == "ticket://request-context",
        );
        add(
            checks,
            "support_actual_question_without_default",
            ordered && calls[1].record.executed_arguments == json!({}),
        );
        let confirmed = retained
            && ordered
            && serde_json::from_str::<Value>(&calls[1].record.output).is_ok_and(|v| {
                v["answered"] == true
                    && v["selected"] == json!(["yes"])
                    && v["other_text"].is_null()
                    && v["timed_out"] != true
                    && v["unavailable"] != true
            })
            && matches!(
                calls[2].record.approval.as_ref().map(|a| &a.status),
                Some(ToolApprovalStatus::Approved)
            );
        add(checks, "support_confirmed_resolution", confirmed);
        add(
            checks,
            "support_business_state",
            ordered
                && [(0, "open"), (2, "resolved")]
                    .into_iter()
                    .all(|(index, status)| {
                        serde_json::from_str::<Value>(&calls[index].record.output).is_ok_and(|v| {
                            v["ticket"] == status
                                && v["sources"] == json!(["ticket://request-context"])
                                && v["ticket_incident"].is_null()
                        })
                    }),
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
