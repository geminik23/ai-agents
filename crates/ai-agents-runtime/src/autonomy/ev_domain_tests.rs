//! Streaming domains use the same real host mutations, revision sources and validators as runtime acceptance.
use super::*;
use futures::StreamExt;

// Keep the host check outside the completion expression so only required aggregation can veto a passing score.
#[tokio::test]
async fn required_health_is_independent_of_the_judge_gate() {
    use GateOutcome::{Fail, Pass, Unknown};
    for (health, required, score, expected_health, expected_score, completed) in [
        (Some("up"), true, 0.80, Pass, Pass, true),
        (Some("down"), true, 0.80, Fail, Pass, false),
        (None, true, 0.80, Unknown, Pass, false),
        (Some("down"), false, 0.80, Fail, Pass, true),
        (Some("up"), true, 0.79, Pass, Fail, false),
    ] {
        let state = DomainState::new();
        state.data.lock()["health"] = json!(health);
        let reply = json!({"overall_score":score}).to_string();
        let agent = domain_agent(
            state.clone(),
            RecordingProvider::new(&["ready", &reply]),
            false,
        );
        let yaml = format!(
            "validation:\n  checks:\n    - {{id: health, adapter: host.records, required: {required}, config: {{domain: health}}}}\n    - {{id: quality, adapter: builtin.judge, config: {{criteria: [Clear], pass_threshold: 0.8}}}}\ncompletion: {{validator_passed: quality}}\npremature_finish: {{action: summarize_and_stop}}\n"
        );
        let (runner, _) = runner(agent, config(&yaml), false).await;
        let result = runner.run("Report health", None).await.unwrap();
        assert_eq!(result.run.counters.llm_attempts, 2);
        assert_eq!(state.observed.lock().len(), 1);
        let inspection = runner
            .task_inspection(&result.run.key.run_id, result.run.revision)
            .await
            .unwrap();
        let scope = inspection.scope.as_ref().unwrap();
        let results = &inspection.evidence.validations;
        for (id, expected) in [("health", expected_health), ("quality", expected_score)] {
            let check = latest_validation(results, id, scope).unwrap();
            assert_eq!(check.identity.cycle, scope.cycle);
            assert_eq!(check.outcome, expected);
        }
        assert_eq!(
            inspection.run.status,
            if completed {
                TaskRunStatus::Completed
            } else {
                TaskRunStatus::Incomplete
            }
        );
        assert_eq!(result.final_response.unwrap().content == "ready", completed);
        if completed && required {
            // Keep the actual passing judge receipt fixed while replacing only the host proof.
            let mut replaced = results.clone();
            let mut newer = latest_validation(results, "health", scope).unwrap().clone();
            newer.identity.sequence += 1;
            newer.outcome = Fail;
            replaced.push(newer);
            assert_eq!(
                latest_validation(&replaced, "health", scope)
                    .unwrap()
                    .outcome,
                Fail
            );
            let mut changed = scope.clone();
            changed
                .target_revisions
                .insert("business-state".into(), "newer".into());
            assert!(latest_validation(&replaced, "health", &changed).is_none());
            assert_eq!(
                latest_validation(&replaced, "quality", &changed)
                    .unwrap()
                    .outcome,
                Pass
            );
        }
    }
}

// The shared controller publishes real validation/progress across distinct domains without requiring todos or local files.
#[tokio::test]
async fn ev_real_domain_validation_and_repair_streams() {
    for &sqlite in crate::autonomy::continuation_test_support::backends() {
        for (domain, op) in [
            (
                "report",
                json!({"op":"report","value":{"title":"verified","rows":[1,2]}}),
            ),
            ("operations", json!({"op":"incident"})),
            ("world", json!({"op":"world","value":10})),
            ("code", json!({"op":"code","value":"return 2"})),
        ] {
            let state = DomainState::new();
            let call = json!({"tool":"domain","arguments":op}).to_string();
            let provider =
                RecordingProvider::new(&["unproven claim", &call, "host state repaired"]);
            let agent = domain_agent(state.clone(), provider.clone(), false);
            let yaml = format!(
                "validation:\n  checks: [{{id: records, adapter: host.records, config: {{domain: {domain}}}}}]\ncompletion: {{validator_passed: records}}\n"
            );
            let (runner, store) = runner(agent, config(&yaml), sqlite).await;
            let mut stream = runner
                .stream_operation(
                    TaskStreamOperation::Run {
                        objective: "verify real host state".into(),
                        profile: None,
                    },
                    TaskStreamConfig { capacity: 1 },
                )
                .unwrap();
            let mut events = vec![];
            while let Some(event) = stream.next().await {
                events.push(event);
            }
            let result = stream.take_result().unwrap().unwrap();
            assert_eq!(result.run.status, TaskRunStatus::Completed, "{domain}");
            assert_eq!(state.effects.load(Ordering::SeqCst), 1);
            assert_eq!(provider.calls.load(Ordering::SeqCst), 3);
            assert!(
                events
                    .iter()
                    .any(|e| e.kind == TaskRunEventKind::ValidationCompleted
                        && e.data["outcome"] == "fail")
            );
            assert!(
                events
                    .iter()
                    .any(|e| e.kind == TaskRunEventKind::ValidationCompleted
                        && e.data["outcome"] == "pass")
            );
            assert!(
                events.iter().any(
                    |e| e.kind == TaskRunEventKind::ToolCompleted && e.data["executed"] == true
                )
            );
            assert_eq!(events.last().unwrap().kind, TaskRunEventKind::TaskCompleted);
            assert_eq!(
                store
                    .load(&result.run.key.run_id)
                    .await
                    .unwrap()
                    .unwrap()
                    .revision,
                result.run.revision
            );
        }
    }
}

// Duplicate sources are not new progress; semantic judge calls remain on the same admitted ledger in event mode.
#[tokio::test]
async fn ev_research_deduplication_and_judge_share_real_evidence() {
    let state = DomainState::new();
    let provider = RecordingProvider::new(&[
        r#"{"tool":"domain","arguments":{"op":"source","value":"A"}}"#,
        "source A",
        "{\"overall_score\":0.9}",
        r#"{"tool":"domain","arguments":{"op":"source","value":"A"}}"#,
        "duplicate A",
        "{\"overall_score\":0.9}",
        r#"{"tool":"domain","arguments":{"op":"source","value":"B"}}"#,
        "sources A,B",
        "{\"overall_score\":0.9}",
    ]);
    let agent = domain_agent(state.clone(), provider.clone(), false);
    let config = config(
        "validation:\n  checks: [{id: records, adapter: host.records, config: {domain: research}}, {id: quality, adapter: builtin.judge, config: {criteria: [grounded sources], pass_threshold: 0.8}}]\ncompletion: {all: [{validator_passed: records}, {validator_passed: quality}]}\nprogress:\n  adapter: builtin.evidence\n  config:\n    signals: [{id: sources, validator: records, path: metrics.unique, comparison: increase}]\n",
    );
    let (runner, _) = runner(agent, config, false).await;
    let mut stream = runner.run_stream("two distinct sources", None).unwrap();
    let mut events = vec![];
    while let Some(event) = stream.next().await {
        events.push(event);
    }
    let result = stream.take_result().unwrap().unwrap();
    assert_eq!(result.run.status, TaskRunStatus::Completed);
    assert_eq!(result.run.counters.llm_attempts, 9);
    assert_eq!(state.effects.load(Ordering::SeqCst), 3);
    let deltas: Vec<_> = events
        .iter()
        .filter(|e| e.kind == TaskRunEventKind::ProgressObserved)
        .map(|e| e.data["delta"].clone())
        .collect();
    assert_eq!(
        deltas,
        vec![json!("unchanged"), json!("unchanged"), json!("advanced")]
    );
    assert!(
        !serde_json::to_string(&events)
            .unwrap()
            .contains("two distinct sources")
    );
}
