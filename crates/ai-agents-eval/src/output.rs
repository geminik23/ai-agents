use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

use crate::Result;
use crate::suite::{EvalResult, ScenarioStatus};

impl EvalResult {
    /// The CLI and on-disk summary share an additive view without changing public result literals.
    pub fn summary_json(&self) -> serde_json::Result<String> {
        #[derive(serde::Serialize)]
        struct Summary<'a> {
            #[serde(flatten)]
            result: &'a EvalResult,
            #[serde(skip_serializing_if = "Option::is_none")]
            provider_usage: Option<ai_agents_observability::ProviderUsage>,
        }
        serde_json::to_string_pretty(&Summary {
            result: self,
            provider_usage: self.provider_usage(),
        })
    }
}

pub fn write_outputs(result: &EvalResult, output_dir: &Path, write_junit: bool) -> Result<()> {
    fs::create_dir_all(output_dir)?;
    fs::write(output_dir.join("summary.json"), result.summary_json()?)?;
    fs::write(output_dir.join("summary.md"), render_summary(result))?;
    fs::write(output_dir.join("failures.md"), render_failures(result))?;
    write_jsonl(result, &output_dir.join("per_scenario.jsonl"))?;
    if write_junit {
        fs::write(output_dir.join("junit.xml"), render_junit(result))?;
    }
    Ok(())
}

fn write_jsonl(result: &EvalResult, path: &Path) -> Result<()> {
    let mut file = File::create(path)?;
    for scenario in &result.scenarios {
        writeln!(file, "{}", serde_json::to_string(scenario)?)?;
    }
    Ok(())
}

fn render_summary(result: &EvalResult) -> String {
    let mut out = String::new();
    out.push_str(&format!("# Eval Results: {}\n\n", result.suite));
    out.push_str(&format!("Agent: `{}`\n\n", result.agent));
    out.push_str(&format!(
        "Passed: {}/{} ({:.1}%) | Failed: {} | Skipped: {}\n\n",
        result.passed,
        result.total,
        if result.total == 0 {
            0.0
        } else {
            result.passed as f64 / result.total as f64 * 100.0
        },
        result.failed,
        result.skipped
    ));
    out.push_str(&format!(
        "Duration: {}ms | Avg latency: {:.1}ms/turn\n\n",
        result.duration_ms, result.metrics.avg_latency_ms
    ));
    if let Some(usage) = result.provider_usage() {
        out.push_str("## Observed provider usage\n\nEach call counts once. Mixed calls are included in Reported. Provider includes live and recorded invocations. Simulation includes mock and replay. These groups overlap the Agent and Judge rows.\n\n");
        out.push_str("| Scope | Calls | Reported / estimated / missing | Mixed | Priced | HTTP attempts | Unknown attempts | Estimated USD | Known components USD |\n|---|---|---|---|---|---|---|---|---|\n");
        let money = |amount: Option<f64>| {
            amount.map_or_else(|| "unknown".to_owned(), |value| format!("{value:.8}"))
        };
        for (name, row) in [
            ("Agent", &usage.agent),
            ("Judge", &usage.judge),
            ("Provider", &usage.provider),
            ("Simulation", &usage.simulation),
            ("Total", &usage.total),
        ] {
            let partial = if row.partial || usage.observations_incomplete {
                " (partial)"
            } else {
                ""
            };
            out.push_str(&format!(
                "| {name} | {} | {} / {} / {} | {} | {}/{} | {} | {} | {}{partial} | {} |\n",
                row.calls,
                row.reported,
                row.estimated,
                row.missing,
                row.mixed,
                row.priced,
                row.calls,
                row.known_http_attempts,
                row.unknown_attempt_calls,
                money(row.estimated_usd),
                money(row.subtotal_usd)
            ));
        }
        out.push_str("\nKnown components are a subtotal of eligible counts at configured rates. They can overlap the estimate and exclude simulated calls, text estimates and model mismatches. Do not add the two columns. Neither represents an invoice.\n\n");
    }
    out.push_str("## Scenarios\n\n| Scenario | Status | Attempts | Duration |\n|----------|--------|----------|----------|\n");
    for scenario in &result.scenarios {
        out.push_str(&format!(
            "| `{}` | {} | {} | {}ms |\n",
            scenario.id,
            status_label(&scenario.status),
            scenario.attempts.len(),
            scenario.duration_ms
        ));
    }
    if result.metrics.observed_task_runs > 0 {
        out.push_str("\n## Task observations\n\nThese are acknowledged operation snapshots, not inferred cleanup or current completion permits.\n\n| Scenario | Attempt | Operation | Status | Revision | Events complete |\n|---|---|---|---|---|---|\n");
        for scenario in &result.scenarios {
            for attempt in &scenario.attempts {
                for turn in &attempt.turns {
                    for (operation, task) in turn
                        .task
                        .iter()
                        .map(|task| (turn.index.to_string(), task))
                        .chain(turn.interactions.iter().filter_map(|interaction| {
                            interaction.task.as_ref().map(|task| {
                                (
                                    format!("{}:control:{}", turn.index, interaction.index),
                                    task,
                                )
                            })
                        }))
                    {
                        out.push_str(&format!(
                            "| `{}` | {} | {} | {:?} | {} | {} |\n",
                            scenario.id,
                            attempt.attempt,
                            operation,
                            task.display.summary.status,
                            task.display.summary.revision,
                            task.events_complete
                        ));
                    }
                    for interaction in turn
                        .interactions
                        .iter()
                        .filter(|interaction| interaction.task.is_none())
                    {
                        if let Some(outcome) = &interaction.outcome {
                            out.push_str(&format!(
                                "| `{}` | {} | {}:control:{}:ack | {:?} | {} | {} |\n",
                                scenario.id,
                                attempt.attempt,
                                turn.index,
                                interaction.index,
                                outcome.status,
                                outcome.revision,
                                interaction.events_complete
                            ));
                        }
                    }
                }
            }
        }
    }
    out
}

fn render_failures(result: &EvalResult) -> String {
    let mut out = String::new();
    out.push_str(&format!("# Eval Failures: {}\n\n", result.suite));
    for scenario in &result.scenarios {
        if !scenario.status.is_failed() && !scenario.status.is_error() {
            continue;
        }
        out.push_str(&format!("## {}\n\n", scenario.id));
        out.push_str(&format!("Status: {}\n\n", status_label(&scenario.status)));
        if let Some(attempt) = scenario.attempts.last() {
            for turn in &attempt.turns {
                let failed: Vec<_> = turn
                    .assertion_results
                    .iter()
                    .filter(|r| !r.passed)
                    .collect();
                if failed.is_empty() && turn.runtime_error.is_none() {
                    continue;
                }
                out.push_str(&format!("### Turn {}\n\n", turn.index + 1));
                out.push_str(&format!("Input: `{}`\n\n", turn.input.value));
                if turn.response_present {
                    out.push_str(&format!("Response: `{}`\n\n", turn.response.value));
                } else {
                    out.push_str("Response: _absent_\n\n");
                }
                if let Some(error) = &turn.runtime_error {
                    out.push_str(&format!("Runtime error: `{}`\n\n", error.value));
                }
                for assertion in failed {
                    out.push_str(&format!(
                        "- `{}` failed: expected `{}`, actual `{}`\n",
                        assertion.assertion, assertion.expected, assertion.actual
                    ));
                }
                out.push('\n');
            }
        }
    }
    out
}

fn render_junit(result: &EvalResult) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "<testsuite name=\"{}\" tests=\"{}\" failures=\"{}\" skipped=\"{}\">\n",
        escape_xml(&result.suite),
        result.total,
        result.failed,
        result.skipped
    ));
    for scenario in &result.scenarios {
        out.push_str(&format!(
            "  <testcase name=\"{}\">\n",
            escape_xml(&scenario.id)
        ));
        match &scenario.status {
            ScenarioStatus::Passed => {}
            ScenarioStatus::Skipped { reason } => {
                out.push_str(&format!(
                    "    <skipped message=\"{}\" />\n",
                    escape_xml(reason.as_deref().unwrap_or("skipped"))
                ));
            }
            ScenarioStatus::Failed { reason } => {
                out.push_str(&format!(
                    "    <failure message=\"{}\" />\n",
                    escape_xml(reason)
                ));
            }
            ScenarioStatus::Error { message } => {
                out.push_str(&format!(
                    "    <error message=\"{}\" />\n",
                    escape_xml(message)
                ));
            }
        }
        let tasks: Vec<_> = scenario
            .attempts
            .iter()
            .flat_map(|attempt| &attempt.turns)
            .filter_map(|turn| turn.task.as_ref())
            .collect();
        if !tasks.is_empty() {
            let text = tasks
                .iter()
                .map(|task| {
                    format!(
                        "task status={:?} revision={} events_complete={}",
                        task.display.summary.status,
                        task.display.summary.revision,
                        task.events_complete
                    )
                })
                .collect::<Vec<_>>()
                .join("\n");
            out.push_str(&format!(
                "    <system-out>{}</system-out>\n",
                escape_xml(&text)
            ));
        }
        out.push_str("  </testcase>\n");
    }
    out.push_str("</testsuite>\n");
    out
}

fn status_label(status: &ScenarioStatus) -> String {
    match status {
        ScenarioStatus::Passed => "passed".to_string(),
        ScenarioStatus::Failed { reason } => format!("failed: {}", reason),
        ScenarioStatus::Skipped { reason } => {
            format!("skipped: {}", reason.as_deref().unwrap_or("skipped"))
        }
        ScenarioStatus::Error { message } => format!("error: {}", message),
    }
}

fn escape_xml(input: &str) -> String {
    input
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::redaction::RedactedString;
    use crate::suite::{AttemptResult, EvalResult, ScenarioResult, ScenarioStatus, TurnResult};

    fn result() -> EvalResult {
        EvalResult {
            schema_version: 1,
            suite: "suite".to_string(),
            agent: "agent.yaml".to_string(),
            total: 1,
            passed: 1,
            failed: 0,
            skipped: 0,
            duration_ms: 1,
            scenarios: vec![ScenarioResult {
                id: "scenario".to_string(),
                name: None,
                tags: Vec::new(),
                language: None,
                status: ScenarioStatus::Passed,
                failure_category: None,
                flaky: false,
                attempts: vec![AttemptResult {
                    attempt: 0,
                    turns: vec![TurnResult {
                        interactions: Vec::new(),
                        task: None,
                        index: 0,
                        input: RedactedString::redacted("[redacted]"),
                        response: RedactedString::redacted("[redacted]"),
                        response_present: true,
                        runtime_error: None,
                        state: None,
                        metadata: None,
                        evidence: crate::evidence::TurnEvidence {
                            task: None,
                            response_metadata: Some(
                                serde_json::json!({"secret":"should-not-serialize"}),
                            ),
                            state: None,
                            state_history: Vec::new(),
                            context: serde_json::json!({"secret":"should-not-serialize"}),
                            tool_executions: Vec::new(),
                            approvals: Vec::new(),
                            llm_requests: Vec::new(),
                            skill: None,
                            disambiguation: None,
                            facts: None,
                            relationship: None,
                            persona: None,
                            orchestration: None,
                            observability: None,
                        },
                        assertion_results: Vec::new(),
                        latency_ms: 1,
                        observability_span_id: None,
                    }],
                    status: ScenarioStatus::Passed,
                    duration_ms: 1,
                }],
                duration_ms: 1,
                retries_used: 0,
            }],
            metrics: crate::metrics::EvalMetrics::default(),
            observability: None,
        }
    }

    #[test]
    fn failure_output_renders_absent_response_and_redacted_runtime_error() {
        let mut result = result();
        let scenario = &mut result.scenarios[0];
        scenario.status = ScenarioStatus::Error {
            message: "[redacted]".to_string(),
        };
        let turn = &mut scenario.attempts[0].turns[0];
        turn.response = RedactedString::plain("");
        turn.response_present = false;
        turn.runtime_error = Some(RedactedString::redacted("[redacted]"));
        let output = render_failures(&result);
        assert!(output.contains("Response: _absent_"));
        assert!(output.contains("Runtime error: `[redacted]`"));
    }

    #[test]
    fn json_outputs_omit_raw_evidence() {
        let dir = std::env::temp_dir().join(format!(
            "ai_agents_eval_output_test_{}",
            uuid::Uuid::new_v4()
        ));
        write_outputs(&result(), &dir, true).unwrap();
        let summary = std::fs::read_to_string(dir.join("summary.json")).unwrap();
        let per_scenario = std::fs::read_to_string(dir.join("per_scenario.jsonl")).unwrap();
        assert!(!summary.contains("should-not-serialize"));
        assert!(!per_scenario.contains("should-not-serialize"));
        assert!(dir.join("junit.xml").exists());
        let _ = std::fs::remove_dir_all(dir);
    }
}
