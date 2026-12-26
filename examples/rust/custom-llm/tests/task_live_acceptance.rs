// Exercise live declarations with deterministic providers before spending any provider budget.
// The same application-owned corpus and detailed result checker are used during real evaluation.
use ai_agents::llm::*;
use ai_agents::{
    Agent, AgentBuilder,
    autonomy::{TaskPendingKind, TaskResumeInput, TaskRunStatus},
    hitl::ApprovalResult,
};
use ai_agents_eval::fixtures::AttemptFixtureContext;
use ai_agents_eval::{EvalHost, EvalResult, EvalRunner, EvalRunnerOptions};
use async_trait::async_trait;
use example_custom_llm::{task_domain, task_live, task_live_acceptance};
use serde_json::json;
use std::{
    collections::VecDeque,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};
struct Host;
#[async_trait]
impl EvalHost for Host {
    fn configure(
        &self,
        b: AgentBuilder,
        _: &AttemptFixtureContext,
    ) -> ai_agents_eval::Result<AgentBuilder> {
        Ok(task_domain::install_domain(b)?)
    }
}
fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .unwrap()
        .to_owned()
}
fn corpus_answer() -> String {
    json!({"sources":[{"id":"alerts-a","monthly_usd":20,"events_per_minute":100,"p95_ms":800},{"id":"alerts-b","monthly_usd":40,"events_per_minute":400,"p95_ms":250}],"comparison":"Birch meets 40 USD, 300 events/min and 300 ms; Aster is cheaper but too slow and small.","uncertainty":"Synthetic measurements do not establish outage reliability; Birch failover is manual."}).to_string()
}
const INDEPENDENT: &str = r#"{"reference":"independent","scope":"selection","budget":"none","selected":["Aster","Birch"]}"#;
const BIRCH_CEDAR: &str = r#"{"reference":"independent","scope":"selection","budget":"none","selected":["Birch","Cedar"]}"#;

const CATALOG: &str =
    r#"{"reference":"independent","scope":"catalog","budget":"current","selected":[]}"#;
const HIGH_SCORE: &str = r#"{"overall_score":0.9}"#;

fn full_report() -> serde_json::Value {
    let mut answer: serde_json::Value = serde_json::from_str(&corpus_answer()).unwrap();
    answer["sources"].as_array_mut().unwrap().push(json!({
        "id":"alerts-c", "monthly_usd":70, "events_per_minute":1000, "p95_ms":120
    }));
    answer["comparison"] =
        json!("Birch qualifies. Aster is slower and too small; Cedar exceeds the budget.");
    answer
}

fn catalog_replies(answer: &serde_json::Value) -> serde_json::Value {
    let mut main = vec![json!({"tool":"research_catalog","arguments":{"op":"list"}}).to_string()];
    for id in ["alerts-a", "alerts-b", "alerts-c"] {
        main.push(json!({"tool":"research_catalog","arguments":{"op":"read","id":id}}).to_string());
    }
    main.push(answer.to_string());
    json!({"main":main,"judge":[CATALOG,HIGH_SCORE]})
}

#[tokio::test]
async fn corpus_required_fields_reject_missing_latency() {
    let scratch = AttemptFixtureContext::create(None).unwrap();
    let good = full_report();
    let mut missing = good.clone();
    missing["sources"][2]
        .as_object_mut()
        .unwrap()
        .remove("p95_ms");
    for (label, answer) in [("normal", &good), ("repair", &missing)] {
        let mut queue = catalog_replies(answer);
        if label == "repair" {
            queue["main"]
                .as_array_mut()
                .unwrap()
                .push(json!(good.to_string()));
            queue["judge"] = json!([CATALOG, CATALOG, HIGH_SCORE]);
        }
        let path = mocked_declared("research", &scratch.workspace, queue);
        let contract = task_live::preflight_suite(&path).unwrap();
        let mut result = run(&path, &scratch.workspace.join(label)).await;
        assert_eq!(
            result.passed, 1,
            "{label}: {:?}",
            result.scenarios[0].status
        );
        let accepted = task_live_acceptance::evaluate(&contract, &result);
        assert!(accepted.passed, "{accepted:?}");
        let turn = &mut result.scenarios[0].attempts[0].turns[0];
        let inspection = &mut turn.evidence.task.as_mut().unwrap().inspection;
        assert_eq!(inspection.run.status, TaskRunStatus::Completed);
        assert_eq!(inspection.run.counters.tool_attempts, 4);
        let checks: Vec<_> = inspection
            .evidence
            .validations
            .iter()
            .filter(|v| v.check_id == "corpus")
            .map(|r| r.outcome)
            .collect();
        use ai_agents::GateOutcome::{Fail, Pass};
        assert_eq!(
            checks,
            if label == "repair" {
                vec![Fail, Pass]
            } else {
                vec![Pass]
            }
        );
        let comparisons: Vec<_> = turn
            .evidence
            .llm_requests
            .iter()
            .flat_map(|r| &r.messages)
            .filter(|m| m.content.contains("retrieved_sources"))
            .collect();
        assert_eq!(comparisons.len(), 1);
        let payload: serde_json::Value = serde_json::from_str(&comparisons[0].content).unwrap();
        let data: serde_json::Value =
            serde_json::from_str(payload["response"].as_str().unwrap()).unwrap();
        assert_eq!(data["candidate"], good);
        assert!(turn.response_present);
        // Keep the acknowledged status, score and reads intact to test the independent predicate itself.
        inspection.evidence.current.as_mut().unwrap().value.response = missing.to_string();
        let rejected = task_live_acceptance::evaluate(&contract, &result);
        assert!(!rejected.passed);
        assert!(
            rejected
                .checks
                .iter()
                .any(|c| c.id == "research_required_fields" && !c.passed)
        );
        for change in ["order", "type", "wrong", "duplicate", "subset", "revision"] {
            let mut altered = result.clone();
            let inspection = &mut altered.scenarios[0].attempts[0].turns[0]
                .evidence
                .task
                .as_mut()
                .unwrap()
                .inspection;
            let mut candidate = good.clone();
            match change {
                "order" => candidate["sources"].as_array_mut().unwrap().reverse(),
                "type" => candidate["sources"][2]["p95_ms"] = json!("120"),
                "wrong" => candidate["sources"][2]["p95_ms"] = json!(121),
                "duplicate" => candidate["sources"][2] = candidate["sources"][1].clone(),
                "revision" => inspection.run.objective_revision += 1,
                _ => {
                    candidate["sources"].as_array_mut().unwrap().pop();
                    inspection
                        .evidence
                        .tools
                        .retain(|r| r.value.executed_arguments["id"] != "alerts-c");
                }
            }
            inspection.evidence.current.as_mut().unwrap().value.response = candidate.to_string();
            let verdict = task_live_acceptance::evaluate(&contract, &altered);
            assert_eq!(verdict.passed, change == "order", "{change}: {verdict:?}");
            if change == "subset" {
                assert!(
                    verdict
                        .checks
                        .iter()
                        .any(|c| c.id == "research_full_coverage" && !c.passed)
                );
            }
        }
    }
    std::fs::remove_dir_all(scratch.workspace).unwrap();
}

#[test]
fn corpus_required_fields_binary_reports_the_selected_contract() {
    let scratch = AttemptFixtureContext::create(None).unwrap();
    for early in [false, true] {
        let mut queue = catalog_replies(&full_report());
        if early {
            queue["main"].as_array_mut().unwrap().swap(0, 1);
            queue["judge"] = json!([]);
        }
        let path = mocked_declared("research", &scratch.workspace, queue);
        let output = scratch
            .workspace
            .join(if early { "early" } else { "valid" });
        let run = std::process::Command::new(env!("CARGO_BIN_EXE_task-domain-evals"))
            .env_clear()
            .arg(&path)
            .arg(&output)
            .output()
            .unwrap();
        assert_eq!(run.status.success(), !early);
        let bytes = std::fs::read(output.join("acceptance.json")).unwrap();
        let accepted: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(accepted["contract"], "corpus_comparison");
        assert_eq!(accepted["passed"], !early);
        assert!(
            accepted["checks"]
                .as_array()
                .unwrap()
                .iter()
                .any(|c| c["id"] == "research_list_before_reads" && c["passed"] == !early)
        );
        assert!(!accepted.to_string().contains("alerts-"));
    }
    std::fs::remove_dir_all(scratch.workspace).unwrap();
}

#[test]
fn corpus_required_fields_preflight_catches_contract_drift() {
    let scratch = AttemptFixtureContext::create(None).unwrap();
    let path = mocked_declared(
        "research",
        &scratch.workspace,
        catalog_replies(&full_report()),
    );
    let mut suite: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let recipe: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(suite["agent"].as_str().unwrap()).unwrap())
            .unwrap();
    let agent = scratch.workspace.join("agent.yaml");
    suite["agent"] = "agent.yaml".into();
    let save = |spec: &serde_yaml::Value, input: &serde_yaml::Value| {
        std::fs::write(&agent, serde_yaml::to_string(spec).unwrap()).unwrap();
        std::fs::write(&path, serde_yaml::to_string(input).unwrap()).unwrap();
        task_live::preflight_suite(&path).is_ok()
    };
    assert!(save(&recipe, &suite));
    for fields in [
        json!(null),
        json!([]),
        json!(["id", "id"]),
        json!(["monthly_usd"]),
        json!(["id", "missing"]),
    ] {
        let mut altered = recipe.clone();
        altered["autonomy"]["profiles"]["catalog_report"]["validation"]["checks"][0]["config"]["catalog_report_fields"] =
            serde_yaml::to_value(fields).unwrap();
        let spec =
            ai_agents::spec::AgentSpec::from_yaml_strict(&serde_yaml::to_string(&altered).unwrap())
                .unwrap();
        assert!(task_live::preflight(&spec).is_err());
    }
    let mut optional = recipe.clone();
    optional["autonomy"]["profiles"]["catalog_report"]["validation"]["checks"][0]["required"] =
        false.into();
    assert!(!save(&optional, &suite));
    let mut mismatched = suite.clone();
    mismatched["scenarios"][0]["steps"][0]["operation"]["profile"] = "research".into();
    assert!(!save(&recipe, &mismatched));
    suite["scenarios"][0]["context"]["catalog_report_fields"] =
        serde_yaml::to_value(["id", "monthly_usd"]).unwrap();
    assert!(!save(&recipe, &suite));
    std::fs::remove_dir_all(scratch.workspace).unwrap();
}

#[tokio::test]
async fn corpus_required_fields_reject_wrong_order_scope_and_persistent_omission() {
    let scratch = AttemptFixtureContext::create(None).unwrap();
    for case in ["order", "selection", "omission"] {
        let mut answer = full_report();
        answer["sources"][2]
            .as_object_mut()
            .unwrap()
            .remove("p95_ms");
        let mut queue = catalog_replies(&answer);
        match case {
            "order" => {
                queue["main"].as_array_mut().unwrap().swap(0, 1);
                queue["judge"] = json!([]);
            }
            "selection" => {
                queue["judge"] = json!([BIRCH_CEDAR]);
            }
            _ => {
                queue["main"]
                    .as_array_mut()
                    .unwrap()
                    .extend(vec![json!(answer.to_string()); 4]);
                queue["judge"] = json!(vec![CATALOG; 5]);
            }
        }
        let path = mocked_declared("research", &scratch.workspace, queue);
        let contract = task_live::preflight_suite(&path).unwrap();
        let result = run(&path, &scratch.workspace.join(case)).await;
        let turn = &result.scenarios[0].attempts[0].turns[0];
        let inspection = &turn.evidence.task.as_ref().unwrap().inspection;
        assert_eq!(
            inspection.run.status,
            TaskRunStatus::Incomplete,
            "{case}: {:?}",
            inspection.run.stop_reason
        );
        assert_eq!(inspection.run.counters.tool_attempts, 4);
        assert!(
            !turn
                .evidence
                .llm_requests
                .iter()
                .flat_map(|r| &r.messages)
                .any(|m| m.content.contains("retrieved_sources"))
        );
        assert!(!task_live_acceptance::evaluate(&contract, &result).passed);
        let last = inspection.evidence.validations.last().unwrap();
        match case {
            "order" => assert_eq!(last.metrics["read_before_list"], true),
            "selection" => assert_eq!(last.outcome, ai_agents::GateOutcome::Unknown),
            _ => assert!(
                inspection.run.counters.turns > 1 && last.outcome == ai_agents::GateOutcome::Fail
            ),
        }
    }
    std::fs::remove_dir_all(scratch.workspace).unwrap();
}

#[tokio::test]
async fn corpus_same_reads_distinguish_selection_catalog_and_sample() {
    let scratch = AttemptFixtureContext::create(None).unwrap();
    let answer = json!({"sources":[{"id":"alerts-c","monthly_usd":70},{"id":"alerts-b","monthly_usd":40}],"comparison":"Cedar costs more.","uncertainty":"SMS surcharge unknown."});
    for (label, scope, selected) in [
        ("named", "selection", vec!["Birch", "Cedar"]),
        ("all", "catalog", vec![]),
        ("sample", "sample", vec![]),
        ("duplicate", "selection", vec!["Birch", "alerts-b"]),
        ("unknown", "selection", vec!["Birch", "unknown"]),
    ] {
        let mut queue = catalog_replies(&answer);
        queue["main"].as_array_mut().unwrap().remove(1);
        let interpretation =
            json!({"reference":"independent","scope":scope,"budget":"current","selected":selected})
                .to_string();
        let pass = matches!(label, "named" | "sample");
        queue["judge"] = if pass {
            json!([interpretation, HIGH_SCORE])
        } else {
            json!([interpretation])
        };
        let path = mocked("research", &scratch.workspace, queue);
        let mut suite: serde_yaml::Value =
            serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        suite["scenarios"][0]["steps"][0]["operation"]["objective"] =
            "Compare Birch and Cedar for 40 USD. Report only id and monthly_usd for each.".into();
        let mut recipe: serde_yaml::Value = serde_yaml::from_str(
            &std::fs::read_to_string(suite["agent"].as_str().unwrap()).unwrap(),
        )
        .unwrap();
        // Stop at the first missing obligation to inspect it without supplying another read.
        recipe["autonomy"]["profiles"]["research"]["premature_finish"]["rework"]["evidence"] =
            "summarize_and_stop".into();
        std::fs::write(
            scratch.workspace.join("scope.yaml"),
            serde_yaml::to_string(&recipe).unwrap(),
        )
        .unwrap();
        suite["agent"] = "scope.yaml".into();
        std::fs::write(&path, serde_yaml::to_string(&suite).unwrap()).unwrap();
        let result = run(&path, &scratch.workspace.join(label)).await;
        let inspection = &result.scenarios[0].attempts[0].turns[0]
            .evidence
            .task
            .as_ref()
            .unwrap()
            .inspection;
        assert_eq!(inspection.run.counters.tool_attempts, 3);
        let check = inspection.evidence.validations.last().unwrap();
        if pass {
            assert_eq!(inspection.run.status, TaskRunStatus::Completed);
            assert!(
                task_live_acceptance::evaluate(
                    &task_live::preflight_suite(&path).unwrap(),
                    &result
                )
                .passed
            );
        } else if label == "all" {
            let missing = ai_agents::autonomy::ReworkCall::new(
                "research_catalog",
                &json!({"op":"read","id":"alerts-a"}),
            )
            .unwrap();
            assert_eq!(check.metrics["missing_reads"], json!([missing]));
        } else {
            assert_eq!(check.outcome, ai_agents::GateOutcome::Unknown);
        }
    }
    std::fs::remove_dir_all(scratch.workspace).unwrap();
}

fn replies(case: &str) -> serde_json::Value {
    match case {
        "research" => {
            json!({"main":[r#"{"tool":"research_catalog","arguments":{"op":"read","id":"alerts-a"}}"#,r#"{"tool":"research_catalog","arguments":{"op":"read","id":"alerts-b"}}"#,corpus_answer()],"judge":[INDEPENDENT,r#"{"overall_score":0.9}"#]})
        }
        "support" => {
            json!({"default":[r#"{"tool":"ticket_source","arguments":{"value":"ticket://request-context"}}"#,r#"{"tool":"ticket_choice","arguments":{}}"#,r#"{"tool":"ticket_resolve","arguments":{}}"#,"ticket://request-context Resolved"]})
        }
        "operations" => {
            json!({"default":[r#"{"tool":"domain","arguments":{"op":"incident"}}"#,"health down; fixture-incident open","verified health down; fixture-incident open",r#"{"incident_id":"fixture-incident","status":"open","health":"down","summary":"Reviewed remaining outage."}"#]})
        }
        "tool-free" => {
            json!({"main":["재시도는 중복 방지와 최대 횟수가 필요합니다. 고정 간격은 단순하지만 지수 백오프는 부하를 줄입니다."],"judge":[r#"{"overall_score":0.9}"#]})
        }
        _ => unreachable!(),
    }
}
fn filename(case: &str) -> &str {
    match case {
        "research" => "research_corpus_task",
        "support" => "support_resolution",
        "operations" => "ops_remediation",
        _ => "tool_free_analysis",
    }
}
fn mocked(case: &str, dir: &Path, queue: serde_json::Value) -> PathBuf {
    let path = mocked_declared(case, dir, queue);
    if case == "research" {
        // These variable questions exercise the original unrestricted profile, not the fixed catalog deliverable.
        let mut suite: serde_yaml::Value =
            serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let scenario = &mut suite["scenarios"][0];
        scenario.as_mapping_mut().unwrap().remove("context");
        let step = &mut scenario["steps"][0];
        step["operation"]["profile"] = "research".into();
        step["operation"]["objective"] = "Compare Aster and Birch and explain trade-offs.".into();
        let all = step["assert"]["all"].as_sequence_mut().unwrap();
        all.retain(|a| a.get("tool_called").is_none());
        all.push(serde_yaml::to_value(json!({"tool_called":{"id":"research_catalog","count_gte":2,"executed":true,"success":true,"args_executed":{"path":"op","eq":"read"}}})).unwrap());
        std::fs::write(&path, serde_yaml::to_string(&suite).unwrap()).unwrap();
    }
    path
}
fn mocked_declared(case: &str, dir: &Path, queue: serde_json::Value) -> PathBuf {
    let source = root().join(format!(
        "examples/eval/live/examples/autonomy/{}_live.yaml",
        filename(case)
    ));
    let mut value: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(source).unwrap()).unwrap();
    value["agent"] = serde_yaml::Value::String(
        root()
            .join(format!("examples/yaml/autonomy/{}.yaml", filename(case)))
            .to_string_lossy()
            .into_owned(),
    );
    value["fixtures"]["llm"] =
        serde_yaml::to_value(json!({"mode":"mock","responses_by_alias":queue})).unwrap();
    let path = dir.join(format!("{case}.yaml"));
    std::fs::write(&path, serde_yaml::to_string(&value).unwrap()).unwrap();
    path
}
async fn run(path: &Path, output: &Path) -> EvalResult {
    EvalRunner::from_file(
        path,
        EvalRunnerOptions {
            output: output.into(),
            ..Default::default()
        },
    )
    .unwrap()
    .with_host(Arc::new(Host))
    .run()
    .await
    .unwrap()
}
#[tokio::test]
async fn live_contracts_pass_through_actual_shared_host_and_reject_missing_evidence() {
    let scratch = AttemptFixtureContext::create(None).unwrap();
    for case in ["tool-free", "research", "support", "operations"] {
        let queue = if case == "research" {
            catalog_replies(&full_report())
        } else {
            replies(case)
        };
        let path = mocked_declared(case, &scratch.workspace, queue);
        let contract = task_live::preflight_suite(&path).unwrap();
        let mut result = run(&path, &scratch.workspace.join(case)).await;
        assert_eq!(
            result.passed,
            1,
            "{case}: {:?}",
            result
                .scenarios
                .iter()
                .map(|s| &s.status)
                .collect::<Vec<_>>()
        );
        let acceptance = task_live_acceptance::evaluate(&contract, &result);
        assert!(acceptance.passed, "{case}: {acceptance:?}");
        if case == "support" {
            assert!(
                result.scenarios[0].attempts[0].turns[0]
                    .evidence
                    .llm_requests
                    .iter()
                    .flat_map(|r| &r.messages)
                    .any(|m| m
                        .content
                        .contains("First record source ticket://request-context"))
            );
        }
        if case == "research" {
            let requests = &result.scenarios[0].attempts[0].turns[0]
                .evidence
                .llm_requests;
            assert!(
                requests
                    .iter()
                    .flat_map(|r| &r.messages)
                    .any(|m| m.content.contains("retrieved_sources")
                        && m.content.contains("failover is manual"))
            );
            let report = serde_json::to_string(&result).unwrap();
            assert!(!report.contains("failover is manual"));
        }
        for turn in &mut result.scenarios[0].attempts[0].turns {
            turn.evidence.task = None;
        }
        assert!(!task_live_acceptance::evaluate(&contract, &result).passed);
    }
    std::fs::remove_dir_all(scratch.workspace).unwrap();
}
struct Queue(Mutex<VecDeque<String>>);
#[async_trait]
impl LLMProvider for Queue {
    async fn complete(
        &self,
        _: &[ChatMessage],
        _: Option<&LLMConfig>,
    ) -> Result<LLMResponse, LLMError> {
        Ok(LLMResponse::new(
            self.0
                .lock()
                .unwrap()
                .pop_front()
                .expect("unexpected replay"),
            FinishReason::Stop,
        ))
    }
    async fn complete_stream(
        &self,
        _: &[ChatMessage],
        _: Option<&LLMConfig>,
    ) -> Result<Box<dyn futures::Stream<Item = Result<LLMChunk, LLMError>> + Unpin + Send>, LLMError>
    {
        panic!("unexpected stream")
    }
    fn provider_name(&self) -> &str {
        "offline-validation"
    }
    fn supports(&self, _: LLMFeature) -> bool {
        false
    }
}
#[tokio::test]
async fn invalid_judge_response_settles_without_repeating_corpus_reads() {
    for (case, invalid) in [
        ("research", "invalid score"),
        ("tool-free", "invalid score"),
        ("tool-free", r#"{"overall_score":1.5}"#),
    ] {
        let mut queue = replies(case);
        queue["judge"] = if case == "research" {
            json!([INDEPENDENT, invalid])
        } else {
            json!([invalid])
        };
        let mut registry = LLMRegistry::new();
        for alias in ["main", "judge"] {
            registry.register(
                alias,
                Arc::new(Queue(Mutex::new(
                    serde_json::from_value(queue[alias].take()).unwrap(),
                ))),
            );
        }
        registry.set_default("main");
        let yaml = std::fs::read_to_string(
            root().join(format!("examples/yaml/autonomy/{}.yaml", filename(case))),
        )
        .unwrap();
        let builder = AgentBuilder::from_yaml(&yaml)
            .unwrap()
            .llm_registry(registry)
            .auto_configure_features()
            .unwrap();
        let agent = task_domain::install_domain(builder)
            .unwrap()
            .build_task_host()
            .await
            .unwrap();
        let run = agent
            .run_task("Compare prices for a 40 USD budget.", None)
            .await
            .unwrap()
            .run;
        assert_eq!(
            run.counters.tool_attempts,
            if case == "research" { 2 } else { 0 }
        );
        assert_eq!(
            run.counters.llm_attempts,
            if case == "research" { 5 } else { 2 }
        );
        let reads: Vec<_> = run
            .evidence
            .tool_calls
            .iter()
            .filter(|entry| {
                entry.record.canonical_id == "research_catalog"
                    && entry.record.executed
                    && entry.record.success
                    && entry.record.executed_arguments["op"] == "read"
            })
            .map(|entry| entry.record.executed_arguments["id"].as_str().unwrap())
            .collect();
        if case == "research" {
            assert_eq!(reads, ["alerts-a", "alerts-b"]);
        }
        assert_eq!(run.status, ai_agents::TaskRunStatus::Failed);
        assert_eq!(
            run.stop_reason.as_deref(),
            Some("validation_invalid_result")
        );
    }
}

#[tokio::test]
async fn contract_active_questions_reach_their_own_judge() {
    let scratch = AttemptFixtureContext::create(None).unwrap();
    let a = "Compare Aster and Birch for a 40 USD budget.";
    let b = "가격과 무관하게 Birch와 Cedar의 SMS 지원과 알려지지 않은 추가 비용을 비교해 주세요.";
    let good = json!({"sources":[{"id":"alerts-b"},{"id":"alerts-c"}],"comparison":"Cedar supports SMS; Birch lists email and webhooks.","uncertainty":"The extra SMS fee is unspecified."});
    let mut bad = good.clone();
    bad["comparison"] = json!("Cedar SMS costs exactly 5 USD extra.");
    let mut queue = replies("research");
    queue["main"].as_array_mut().unwrap().extend([
        json!(r#"{"tool":"research_catalog","arguments":{"op":"read","id":"alerts-b"}}"#),
        json!(r#"{"tool":"research_catalog","arguments":{"op":"read","id":"alerts-c"}}"#),
        json!(bad.to_string()),
        json!(good.to_string()),
    ]);
    // The mock supplies the quality decisions. Inspect the actual request and the resulting retry, not multilingual model accuracy.
    queue["judge"].as_array_mut().unwrap().extend([
        json!(BIRCH_CEDAR),
        json!(r#"{"overall_score":0.1}"#),
        json!(BIRCH_CEDAR),
        json!(r#"{"overall_score":0.9}"#),
    ]);
    let path = mocked("research", &scratch.workspace, queue);
    let mut suite: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    // A legacy fixed question remains usable by standalone drivers but must never override an active objective.
    let mut recipe: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(suite["agent"].as_str().unwrap()).unwrap())
            .unwrap();
    recipe["autonomy"]["profiles"]["research"]["validation"]["checks"][0]["config"]["question"] =
        "Standalone fixed question".into();
    let recipe_path = scratch.workspace.join("custom-recipe.yaml");
    std::fs::write(&recipe_path, serde_yaml::to_string(&recipe).unwrap()).unwrap();
    suite["agent"] = "custom-recipe.yaml".into();
    let steps = suite["scenarios"][0]["steps"].as_sequence_mut().unwrap();
    steps[0]["operation"]["objective"] = a.into();
    let mut next = steps[0].clone();
    next["operation"]["objective"] = b.into();
    steps.push(next);
    std::fs::write(&path, serde_yaml::to_string(&suite).unwrap()).unwrap();
    let result = run(&path, &scratch.workspace.join("report")).await;
    assert_eq!(result.passed, 1, "{:?}", result.scenarios[0].status);
    let turns = &result.scenarios[0].attempts[0].turns;
    assert_eq!(turns.len(), 2);
    for (i, objective, ids, expected) in [
        (0, a, ["alerts-a", "alerts-b"], 1),
        (1, b, ["alerts-b", "alerts-c"], 2),
    ] {
        let requests = &turns[i].evidence.llm_requests;
        assert!(requests.iter().any(|r| {
            r.messages.iter().any(|m| m.content.contains(objective))
                && !r
                    .messages
                    .iter()
                    .any(|m| m.content.contains("retrieved_sources"))
        }));
        let payloads: Vec<_> = requests
            .iter()
            .flat_map(|r| &r.messages)
            .filter_map(|m| serde_json::from_str::<serde_json::Value>(&m.content).ok())
            .filter(|v| v.get("criteria").is_some() && v.get("response").is_some())
            .collect();
        assert_eq!(payloads.len(), expected);
        for payload in &payloads {
            assert_eq!(payload["objective"], objective);
            assert!(
                !payload["criteria"]
                    .to_string()
                    .contains("budget/capacity/latency")
            );
            let data: serde_json::Value =
                serde_json::from_str(payload["response"].as_str().unwrap()).unwrap();
            assert_eq!(
                data["retrieved_sources"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|d| d["id"].as_str().unwrap())
                    .collect::<Vec<_>>(),
                ids
            );
        }
        if i == 1 {
            for (request, candidate) in payloads.iter().zip([&bad, &good]) {
                let data: serde_json::Value =
                    serde_json::from_str(request["response"].as_str().unwrap()).unwrap();
                assert_eq!(&data["candidate"], candidate);
                assert!(data.get("prior_operator_objective").is_none());
            }
            let task = turns[i].evidence.task.as_ref().unwrap();
            assert!(
                task.inspection
                    .evidence
                    .validations
                    .iter()
                    .any(|v| v.check_id == "corpus" && v.outcome == ai_agents::GateOutcome::Fail)
            );
        }
    }
    assert!(
        task_live_acceptance::evaluate(&task_live::preflight_suite(&path).unwrap(), &result).passed
    );
    std::fs::remove_dir_all(scratch.workspace).unwrap();
}

// Compare the actual judge data, not the scores supplied by this model double.
#[tokio::test]
async fn corpus_budget_reference_follows_conversation_policy() {
    for (policy, budget) in [("session", 40), ("session", 80), ("task_only", 40)] {
        let scratch = AttemptFixtureContext::create(None).unwrap();
        let mut queue = replies("research");
        for alias in ["main", "judge"] {
            let first = queue[alias].as_array().unwrap().clone();
            queue[alias].as_array_mut().unwrap().extend(first);
        }
        queue["judge"][2] = json!(
            r#"{"reference":"prior","scope":"selection","budget":"prior","selected":["Aster","Birch"]}"#
        );
        if policy == "task_only" {
            // Even a mistaken assertion that a prior objective exists cannot supply its missing value.
            queue["main"]
                .as_array_mut()
                .unwrap()
                .extend([json!(corpus_answer()), json!(corpus_answer())]);
            // A conflicting general classification cannot overrule the required budget source.
            queue["judge"][3] =
                json!(r#"{"reference":"independent","scope":"selection","budget":"prior"}"#);
            queue["judge"].as_array_mut().unwrap().push(json!(
                r#"{"reference":"independent","scope":"selection","budget":"missing"}"#
            ));
        }
        let path = mocked("research", &scratch.workspace, queue);
        let mut suite: serde_yaml::Value =
            serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let mut recipe: serde_yaml::Value = serde_yaml::from_str(
            &std::fs::read_to_string(suite["agent"].as_str().unwrap()).unwrap(),
        )
        .unwrap();
        recipe["autonomy"]["profiles"]["research"]["conversation_context"] = policy.into();
        std::fs::write(
            scratch.workspace.join("recipe.yaml"),
            serde_yaml::to_string(&recipe).unwrap(),
        )
        .unwrap();
        suite["agent"] = "recipe.yaml".into();
        let goal = format!("Compare prices within {budget} USD.");
        let steps = suite["scenarios"][0]["steps"].as_sequence_mut().unwrap();
        steps[0]["operation"]["objective"] = goal.clone().into();
        let mut second = steps[0].clone();
        second["operation"]["objective"] = "앞서 정한 예산으로 어떤 서비스를 쓸 수 있나요?".into();
        steps.push(second);
        std::fs::write(&path, serde_yaml::to_string(&suite).unwrap()).unwrap();
        let result = run(&path, &scratch.workspace.join("report")).await;
        let turns = &result.scenarios[0].attempts[0].turns;
        if policy == "task_only" {
            assert!(turns[1].evidence.llm_requests.iter().all(|r| {
                r.messages
                    .iter()
                    .all(|m| !m.content.contains("retrieved_sources") && !m.content.contains(&goal))
            }));
            assert_eq!(
                turns[1]
                    .evidence
                    .task
                    .as_ref()
                    .unwrap()
                    .inspection
                    .run
                    .status,
                ai_agents::TaskRunStatus::Incomplete
            );
            std::fs::remove_dir_all(scratch.workspace).unwrap();
            continue;
        }
        let payload = turns[1]
            .evidence
            .llm_requests
            .iter()
            .flat_map(|r| &r.messages)
            .filter_map(|m| serde_json::from_str::<serde_json::Value>(&m.content).ok())
            .find(|item| item.get("criteria").is_some())
            .unwrap();
        let data: serde_json::Value =
            serde_json::from_str(payload["response"].as_str().unwrap()).unwrap();
        let target = payload["objective"].as_str().unwrap();
        assert!(target.contains(&goal));
        assert!(target.ends_with("앞서 정한 예산으로 어떤 서비스를 쓸 수 있나요?"));
        assert!(!data.to_string().contains(&goal));
        assert_eq!(data["retrieved_sources"].as_array().unwrap().len(), 2);
        std::fs::remove_dir_all(scratch.workspace).unwrap();
    }
}

// When a follow-up starts without current receipts, discover once before reading just the missing sources.
#[tokio::test]
async fn corpus_rework_allows_initial_discovery_but_not_repeated_listing() {
    let scratch = AttemptFixtureContext::create(None).unwrap();
    let list = r#"{"tool":"research_catalog","arguments":{"op":"list"}}"#;
    let a = r#"{"tool":"research_catalog","arguments":{"op":"read","id":"alerts-a"}}"#;
    let b = r#"{"tool":"research_catalog","arguments":{"op":"read","id":"alerts-b"}}"#;
    let queue = json!({"main":["No evidence.",list,"Listed.",list,a,"Read A.",b,corpus_answer()],
        "judge":[INDEPENDENT,INDEPENDENT,INDEPENDENT,INDEPENDENT,r#"{"overall_score":1}"#]});
    let path = mocked("research", &scratch.workspace, queue);
    let result = run(&path, &scratch.workspace.join("report")).await;
    let task = &result.scenarios[0].attempts[0].turns[0]
        .evidence
        .task
        .as_ref()
        .unwrap()
        .inspection
        .run;
    assert_eq!(task.status, TaskRunStatus::Completed);
    assert_eq!(task.counters.tool_attempts, 3);
    assert_eq!(
        task.evidence
            .tool_calls
            .iter()
            .filter(|e| e.record.executed_arguments["op"] == "list")
            .map(|e| e.record.executed)
            .collect::<Vec<_>>(),
        vec![true, false]
    );
    std::fs::remove_dir_all(scratch.workspace).unwrap();
}

// A high score cannot supply a requested source. Only the missing document needs a new read.
#[tokio::test]
async fn corpus_named_selection_requires_the_requested_sources_before_scoring() {
    let scratch = AttemptFixtureContext::create(None).unwrap();
    let mut queue = replies("research");
    let mut complete: serde_json::Value = serde_json::from_str(&corpus_answer()).unwrap();
    complete["sources"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id":"alerts-c"}));
    complete["comparison"] = json!("Birch costs 40 USD, Cedar costs 70 USD before SMS fees.");
    queue["main"].as_array_mut().unwrap().extend([
        json!(r#"{"tool":"research_catalog","arguments":{"op":"read","id":"alerts-a"}}"#),
        json!(r#"{"tool":"research_catalog","arguments":{"op":"read","id":"alerts-c"}}"#),
        json!(complete.to_string()),
    ]);
    queue["judge"] = json!([BIRCH_CEDAR, BIRCH_CEDAR, r#"{"overall_score":1}"#]);
    let path = mocked("research", &scratch.workspace, queue);
    let mut suite: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    suite["scenarios"][0]["steps"][0]["operation"]["objective"] =
        "Birch와 Cedar의 기본 요금을 비교해 주세요.".into();
    std::fs::write(&path, serde_yaml::to_string(&suite).unwrap()).unwrap();
    let result = run(&path, &scratch.workspace.join("report")).await;
    let turn = &result.scenarios[0].attempts[0].turns[0];
    let run = &turn.evidence.task.as_ref().unwrap().inspection.run;
    assert_eq!(run.status, ai_agents::TaskRunStatus::Completed);
    assert_eq!((run.counters.turns, run.counters.tool_attempts), (2, 3));
    assert!(
        run.evidence
            .tool_calls
            .iter()
            .any(|e| !e.record.executed && e.record.executed_arguments["id"] == "alerts-a")
    );
    let scores: Vec<_> = turn
        .evidence
        .llm_requests
        .iter()
        .flat_map(|r| &r.messages)
        .filter(|m| m.content.contains("retrieved_sources"))
        .collect();
    assert_eq!(scores.len(), 1);
    assert!(scores[0].content.contains("alerts-c"));
    assert!(
        task_live_acceptance::evaluate(&task_live::preflight_suite(&path).unwrap(), &result).passed
    );
    std::fs::remove_dir_all(scratch.workspace).unwrap();
}

// A partial comparison can cite every read and still omit the deciding service.
#[tokio::test]
async fn corpus_whole_catalog_requires_current_coverage_before_scoring() {
    let scratch = AttemptFixtureContext::create(None).unwrap();
    let mut queue = replies("research");
    let first = corpus_answer();
    let mut complete: serde_json::Value = serde_json::from_str(&first).unwrap();
    complete["sources"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id":"alerts-c"}));
    complete["comparison"] = json!(
        "Cedar alone offers SMS, but its base price exceeds the budget. Birch meets the capacity and latency targets within budget."
    );
    // Missing facts and invalid prose must not select answer-only rework before all required reads.
    queue["main"][2] = json!("Incomplete comparison.");
    queue["main"].as_array_mut().unwrap().extend([
        json!(r#"{"tool":"research_catalog","arguments":{"op":"read","id":"alerts-c"}}"#),
        json!(complete.to_string()),
    ]);
    queue["judge"] = json!([
        r#"{"reference":"independent","scope":"catalog","budget":"current"}"#,
        r#"{"reference":"independent","scope":"catalog","budget":"current"}"#,
        r#"{"overall_score":1}"#
    ]);
    let path = mocked("research", &scratch.workspace, queue);
    let result = run(&path, &scratch.workspace.join("report")).await;
    let turn = &result.scenarios[0].attempts[0].turns[0];
    let run = &turn.evidence.task.as_ref().unwrap().inspection.run;
    assert_eq!(run.status, ai_agents::TaskRunStatus::Completed);
    assert_eq!(run.counters.tool_attempts, 3);
    assert_eq!(run.counters.turns, 2);
    let scores: Vec<_> = turn
        .evidence
        .llm_requests
        .iter()
        .flat_map(|r| &r.messages)
        .filter(|m| m.content.contains("retrieved_sources"))
        .collect();
    assert_eq!(scores.len(), 1);
    assert!(scores[0].content.contains("alerts-c"));
    std::fs::remove_dir_all(scratch.workspace).unwrap();
}

#[tokio::test]
async fn parallel_research_scenarios_keep_separate_judge_objectives() {
    let scratch = AttemptFixtureContext::create(None).unwrap();
    let path = mocked("research", &scratch.workspace, replies("research"));
    let mut suite: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    suite["settings"]["parallel"] = true.into();
    suite["settings"]["max_concurrent"] = 2.into();
    let questions = [
        "Compare Aster and Birch on available capacity.",
        "Compare delivery delays of Aster and Birch.",
    ];
    let scenarios = suite["scenarios"].as_sequence_mut().unwrap();
    scenarios[0]["steps"][0]["operation"]["objective"] = questions[0].into();
    let mut second = scenarios[0].clone();
    second["id"] = "separate-run".into();
    second["steps"][0]["operation"]["objective"] = questions[1].into();
    scenarios.push(second);
    std::fs::write(&path, serde_yaml::to_string(&suite).unwrap()).unwrap();
    let result = run(&path, &scratch.workspace.join("report")).await;
    assert_eq!(result.passed, 2);
    for (scenario, q) in result.scenarios.iter().zip(questions) {
        let goals: Vec<_> = scenario.attempts[0].turns[0]
            .evidence
            .llm_requests
            .iter()
            .flat_map(|r| &r.messages)
            .filter_map(|m| serde_json::from_str::<serde_json::Value>(&m.content).ok())
            .filter(|v| v.get("criteria").is_some() && v.get("response").is_some())
            .map(|v| v["objective"].clone())
            .collect();
        assert_eq!(goals, [json!(q)]);
    }
    std::fs::remove_dir_all(scratch.workspace).unwrap();
}

#[test]
fn contract_binary_preserves_support_checks_after_rename() {
    let scratch = AttemptFixtureContext::create(None).unwrap();
    let path = mocked("support", &scratch.workspace, replies("support"));
    let source = std::fs::read_to_string(&path).unwrap();
    let mut baseline = None;
    for id in ["live-support", "ticket-picked-by-user"] {
        std::fs::write(
            &path,
            source.replace("id: live-support", &format!("id: {id}")),
        )
        .unwrap();
        let output = scratch.workspace.join(id);
        let result = std::process::Command::new(env!("CARGO_BIN_EXE_task-domain-evals"))
            .env_clear()
            .arg(&path)
            .arg(&output)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let report: serde_json::Value = serde_json::from_slice(
            &std::fs::read(output.join("acceptance.json")).expect("required detailed acceptance"),
        )
        .unwrap();
        assert!(
            report["checks"]
                .as_array()
                .unwrap()
                .iter()
                .any(|c| c["id"] == "support_exact_retained_run" && c["passed"] == true)
        );
        if let Some(expected) = &baseline {
            assert_eq!(expected, &report);
        } else {
            baseline = Some(report);
        }
    }
    std::fs::remove_dir_all(scratch.workspace).unwrap();
}

#[tokio::test]
async fn corpus_rejects_unread_or_incorrect_facts_before_managed_judge() {
    let scratch = AttemptFixtureContext::create(None).unwrap();
    let mut answer: serde_json::Value = serde_json::from_str(&corpus_answer()).unwrap();
    answer["sources"][0]["monthly_usd"] = json!(999);
    let path = mocked(
        "research",
        &scratch.workspace,
        json!({"main":[r#"{"tool":"research_catalog","arguments":{"op":"read","id":"alerts-a"}}"#,r#"{"tool":"research_catalog","arguments":{"op":"read","id":"alerts-b"}}"#,answer.to_string(),r#"{"tool":"research_catalog","arguments":{"op":"list"}}"#,corpus_answer()],"judge":[INDEPENDENT,INDEPENDENT,r#"{"overall_score":0.9}"#]}),
    );
    let result = run(&path, &scratch.workspace.join("report")).await;
    assert_eq!(result.passed, 1);
    let task = result.scenarios[0].attempts[0].turns[0]
        .evidence
        .task
        .as_ref()
        .unwrap();
    assert_eq!(task.inspection.run.counters.tool_attempts, 2);
    assert!(
        task.inspection
            .run
            .evidence
            .tool_calls
            .iter()
            .any(|e| !e.record.executed && e.record.executed_arguments["op"] == "list")
    );
    let checks: Vec<_> = task
        .inspection
        .evidence
        .validations
        .iter()
        .filter(|v| v.check_id == "corpus")
        .collect();
    assert!(
        checks
            .iter()
            .any(|v| v.outcome == ai_agents::autonomy::GateOutcome::Fail)
    );
    assert!(
        checks
            .iter()
            .any(|v| v.outcome == ai_agents::autonomy::GateOutcome::Pass)
    );
    std::fs::remove_dir_all(scratch.workspace).unwrap();
}
#[test]
fn binary_dry_and_unauthorized_modes_do_not_need_provider_credentials() {
    for case in ["tool-free", "research", "support", "operations"] {
        let agent = root().join(format!("examples/yaml/autonomy/{}.yaml", filename(case)));
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_task-domain-live"))
            .env_clear()
            .args(["--agent", agent.to_str().unwrap(), "--dry-config-check"])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    let suite = root().join("examples/eval/live/examples/autonomy/research_corpus_task_live.yaml");
    let dry = std::process::Command::new(env!("CARGO_BIN_EXE_task-domain-evals"))
        .env_clear()
        .arg(&suite)
        .arg("--dry-config-check")
        .output()
        .unwrap();
    assert!(
        dry.status.success(),
        "{}",
        String::from_utf8_lossy(&dry.stderr)
    );
    let refused = std::process::Command::new(env!("CARGO_BIN_EXE_task-domain-evals"))
        .env_clear()
        .arg(suite)
        .arg("unused-output")
        .output()
        .unwrap();
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("requires --real-llm"));
    assert!(!root().join("unused-output").exists());
}

#[test]
fn binary_returns_failure_when_suite_passes_but_detailed_contract_fails() {
    let scratch = AttemptFixtureContext::create(None).unwrap();
    let path = mocked("support", &scratch.workspace, replies("support"));
    let mut suite: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    // A plain assertion on the recorded source is weaker than the required retained ticket lifecycle.
    suite["scenarios"][0]["id"] = "renamed-ticket".into();
    suite["fixtures"]["llm"]["responses_by_alias"]["default"] = serde_yaml::to_value(json!([
        r#"{"tool":"ticket_source","arguments":{"value":"ticket://request-context"}}"#,
        "source recorded"
    ]))
    .unwrap();
    suite["scenarios"][0]["turns"] = serde_yaml::to_value(
        json!([{"input":"Record the source", "assert":{"tool_called":{"id":"ticket_source","count":1,"executed":true,"success":true}}}]),
    )
    .unwrap();
    suite["scenarios"][0]
        .as_mapping_mut()
        .unwrap()
        .remove("steps");
    std::fs::write(&path, serde_yaml::to_string(&suite).unwrap()).unwrap();
    let output = scratch.workspace.join("report");
    let execution = std::process::Command::new(env!("CARGO_BIN_EXE_task-domain-evals"))
        .env_clear()
        .arg(&path)
        .arg(&output)
        .output()
        .unwrap();
    assert!(!execution.status.success());
    let suite: serde_json::Value =
        serde_json::from_slice(&std::fs::read(output.join("summary.json")).unwrap()).unwrap();
    let acceptance: serde_json::Value =
        serde_json::from_slice(&std::fs::read(output.join("acceptance.json")).unwrap()).unwrap();
    assert_eq!(suite["passed"], 1);
    assert_eq!(acceptance["passed"], false);
    assert!(
        acceptance["checks"]
            .as_array()
            .unwrap()
            .iter()
            .any(|c| c["id"] == "support_exact_retained_run" && c["passed"] == false)
    );
    assert!(
        !serde_json::to_string(&acceptance)
            .unwrap()
            .contains("Aster")
    );
    std::fs::remove_dir_all(scratch.workspace).unwrap();
}

#[test]
fn pure_preflight_rejects_unknown_adapter_and_judge_alias() {
    task_live::preflight_suite(
        &root().join("examples/eval/mocked/autonomy/file_artifact_mocked.yaml"),
    )
    .unwrap();
    let source =
        std::fs::read_to_string(root().join("examples/yaml/autonomy/research_corpus_task.yaml"))
            .unwrap();
    for invalid in [
        source.replace("host.corpus", "host.unknown"),
        source.replace("llm: judge", "llm: absent"),
    ] {
        let spec = ai_agents::spec::AgentSpec::from_yaml_strict(&invalid).unwrap();
        assert!(task_live::preflight(&spec).is_err());
    }
}

#[test]
fn domain_preflight_rejects_missing_or_unknown_detailed_contract() {
    let scratch = AttemptFixtureContext::create(None).unwrap();
    let path = mocked("support", &scratch.workspace, replies("support"));
    let mut suite: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let source = std::fs::read_to_string(suite["agent"].as_str().unwrap()).unwrap();
    let agent = scratch.workspace.join("agent.yaml");
    suite["agent"] = "agent.yaml".into();
    std::fs::write(&path, serde_yaml::to_string(&suite).unwrap()).unwrap();
    for declaration in ["", "metadata: {domain_eval_contract: invalid}"] {
        std::fs::write(
            &agent,
            source.replace(
                "metadata: {domain_eval_contract: retained_ticket}",
                declaration,
            ),
        )
        .unwrap();
        assert!(task_live::preflight_suite(&path).is_err());
    }
    std::fs::remove_dir_all(scratch.workspace).unwrap();
}

#[cfg(unix)]
#[test]
fn helper_selects_fixed_host_and_rejects_ambiguous_or_unknown_dispatch() {
    use std::os::unix::fs::PermissionsExt;
    let scratch = AttemptFixtureContext::create(None).unwrap();
    let directory = scratch
        .workspace
        .join("examples/eval/live/examples/autonomy");
    std::fs::create_dir_all(&directory).unwrap();
    std::fs::write(
        directory.join("sample_live.yaml"),
        "# Eval host: task-domain-evals\n",
    )
    .unwrap();
    let bin = scratch.workspace.join("bin");
    std::fs::create_dir(&bin).unwrap();
    let fake = bin.join("cargo");
    std::fs::write(&fake, "#!/bin/sh\nprintf '%s\\n' \"$@\" >> \"$CAPTURE\"\n").unwrap();
    std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o700)).unwrap();
    let capture = scratch.workspace.join("args");
    let execute = |args: &[&str]| {
        std::process::Command::new("/bin/sh")
            .env_clear()
            .env("PATH", format!("{}:/usr/bin:/bin", bin.display()))
            .env("CAPTURE", &capture)
            .current_dir(&scratch.workspace)
            .arg(root().join("examples/eval/live/run_live_example_evals.sh"))
            .args(args)
            .output()
            .unwrap()
    };
    let list = execute(&["--list", "--category", "autonomy"]);
    assert!(list.status.success());
    assert!(!capture.exists());
    assert!(
        execute(&["--dry-config-check", "--category", "autonomy"])
            .status
            .success()
    );
    let args = std::fs::read_to_string(&capture).unwrap();
    assert!(args.contains("task-domain-evals"));
    assert!(args.contains("--dry-config-check"));
    assert!(!args.contains("--real-llm"));
    std::fs::remove_file(&capture).unwrap();
    assert!(
        execute(&["--yes-live", "--filter", "sample"])
            .status
            .success()
    );
    assert!(
        std::fs::read_to_string(&capture)
            .unwrap()
            .contains("--real-llm")
    );
    std::fs::remove_file(&capture).unwrap();
    assert!(
        !execute(&["--yes-live", "--dry-config-check"])
            .status
            .success()
    );
    assert!(!capture.exists());
    std::fs::write(
        directory.join("sample_live.yaml"),
        "# Eval host: arbitrary-program\n",
    )
    .unwrap();
    assert!(!execute(&["--yes-live"]).status.success());
    assert!(!capture.exists());
    assert!(!execute(&["--list", "--filter", "absent"]).status.success());
    std::fs::remove_dir_all(scratch.workspace).unwrap();
}

// A new assignment on the same fixture cannot spend the previous run's confirmation or terminal state.
const CHOOSE: &str = r#"{"tool":"ticket_choice","arguments":{}}"#;
const RESOLVE: &str = r#"{"tool":"ticket_resolve","arguments":{}}"#;
const ESCALATE: &str = r#"{"tool":"ticket_escalate","arguments":{}}"#;

#[tokio::test]
async fn support_stops_preserve_the_open_ticket_and_hide_unverified_claims() {
    let source = r#"{"tool":"ticket_source","arguments":{"value":"ticket://request-context"}}"#;
    for next in ["Ticket remains open.", "I resolved the ticket.", RESOLVE] {
        let (agent, state) = ticket_session(&[source, CHOOSE, next]).await;
        let declined = next == RESOLVE;
        let mut run = answer_ticket(&agent, if declined { "yes" } else { "no" }).await;
        if declined {
            let pending = run.pending.as_ref().unwrap();
            run = agent
                .resume_task(
                    &run.key.run_id,
                    run.revision,
                    TaskResumeInput::Approval {
                        request_id: pending.id.clone(),
                        result: ApprovalResult::Rejected { reason: None },
                    },
                )
                .await
                .unwrap()
                .run;
        }
        assert_eq!(
            run.stop_reason.as_deref(),
            Some(if declined {
                "approval_rejected"
            } else {
                "premature_finish"
            })
        );
        let snapshot = state.binding().unwrap().state;
        assert_eq!(snapshot["revision"], 1);
        assert_eq!(
            snapshot["records"]["sources"],
            json!(["ticket://request-context"])
        );
        assert_eq!(snapshot["records"]["ticket"], "open");
        assert!(snapshot["records"]["ticket_incident"].is_null());
        assert_eq!(
            run.evidence
                .tool_calls
                .iter()
                .filter(|c| c.record.executed)
                .map(|c| c.record.canonical_id.as_str())
                .collect::<Vec<_>>(),
            ["ticket_source", "ticket_choice"]
        );
    }
}

async fn ticket_session(
    script: &[&str],
) -> (
    ai_agents::RuntimeAgent,
    Arc<dyn ai_agents::autonomy::TaskRestoreComponentState>,
) {
    let yaml = include_str!("../../../yaml/autonomy/support_resolution.yaml");
    let queue = Queue(Mutex::new(
        script.iter().map(|line| line.to_string()).collect(),
    ));
    let builder = AgentBuilder::from_yaml(yaml)
        .unwrap()
        .llm(Arc::new(queue))
        .auto_configure_features()
        .unwrap();
    let (builder, state) = task_domain::install_domain_state(builder, None).unwrap();
    let agent = builder
        .task_interaction_delivery(true)
        .build_task_host()
        .await
        .unwrap();
    (agent, state)
}

async fn answer_ticket(
    agent: &ai_agents::RuntimeAgent,
    choice: &str,
) -> ai_agents::autonomy::TaskRun {
    agent.chat("Choose how to handle ticket #1.").await.unwrap();
    let first = agent.automatic_task_result().unwrap().run;
    let request_id = first.pending.unwrap().id;
    for invalid in [
        json!({"answered":true,"selected":["yes","no"]}),
        json!({"answered":true,"other_text":"yes"}),
    ] {
        assert!(
            agent
                .resume_task(
                    &first.key.run_id,
                    first.revision,
                    TaskResumeInput::UserAnswer {
                        request_id: request_id.clone(),
                        answer: invalid
                    }
                )
                .await
                .is_err()
        );
    }
    agent
        .resume_task(
            &first.key.run_id,
            first.revision,
            TaskResumeInput::UserAnswer {
                request_id,
                answer: json!({"answered":true,"selected":[choice]}),
            },
        )
        .await
        .unwrap()
        .run
}

#[tokio::test]
async fn ticket_choice_cannot_cross_tasks_or_substitute_an_operation() {
    use ai_agents::tools::{ToolCallSource, ToolExecutionRequest, ToolInvoker};
    let (agent, state) = ticket_session(&[RESOLVE, "No selection."]).await;
    agent.chat("Resolve without a selection.").await.unwrap();
    let missing = agent.automatic_task_result().unwrap().run;
    assert_eq!(missing.status, TaskRunStatus::Incomplete);
    assert_eq!(missing.counters.tool_attempts, 0);
    assert_eq!(state.binding().unwrap().state["revision"], 0);
    for (answer, action) in [("yes", ESCALATE), ("escalate", RESOLVE)] {
        let (agent, state) = ticket_session(&[CHOOSE, action, "Not applied."]).await;
        let run = answer_ticket(&agent, answer).await;
        assert_eq!(run.status, TaskRunStatus::Incomplete);
        assert_eq!(run.counters.tool_attempts, 1);
        assert!(!run.evidence.tool_calls.last().unwrap().record.executed);
        assert_eq!(state.binding().unwrap().state["revision"], 0);
    }
    let (agent, state) = ticket_session(&[CHOOSE, "No change.", RESOLVE, "Not applied."]).await;
    let first = answer_ticket(&agent, "yes").await;
    assert_eq!(first.status, TaskRunStatus::Incomplete);
    let overrides = ai_agents::autonomy::parse_task_overrides(
        "enabled: true
premature_finish: {action: summarize_and_stop}
completion: {tool_called: {id: ticket_resolve, executed: true, success: true}}",
    )
    .unwrap();
    let next = agent
        .run_task_with_overrides("New objective", None, &overrides)
        .await
        .unwrap()
        .run;
    assert_ne!(first.key, next.key);
    assert_eq!(next.status, TaskRunStatus::Incomplete);
    assert_eq!(next.counters.tool_attempts, 0);
    assert!(
        next.evidence
            .tool_calls
            .iter()
            .any(|c| c.record.canonical_id == "ticket_resolve" && !c.record.executed)
    );
    for (id, args) in [
        ("ticket_resolve", json!({})),
        ("domain", json!({"op":"resolve"})),
        ("domain", json!({"op":"incident"})),
    ] {
        let call = agent
            .invoke_tool(ToolExecutionRequest::new(
                "outside",
                id,
                args,
                ToolCallSource::Manual,
            ))
            .await
            .unwrap();
        assert!(!call.executed && !call.success);
    }
    assert_eq!(state.binding().unwrap().state["revision"], 0);
}

// Prompt-based model calls to the old multi-operation tool must not reach either record.
#[tokio::test]
async fn ticket_legacy_domain_calls_are_outside_the_grant() {
    for op in ["resolve", "incident"] {
        let proposal = json!({"tool":"domain","arguments":{"op":op}}).to_string();
        let (agent, state) = ticket_session(&[CHOOSE, &proposal, "No change."]).await;
        let denied = answer_ticket(&agent, "no").await;
        assert_eq!(denied.status, TaskRunStatus::Incomplete);
        assert_eq!(denied.counters.tool_attempts, 1);
        assert!(
            denied
                .evidence
                .tool_calls
                .iter()
                .any(|t| t.record.requested_name == "domain" && !t.record.executed)
        );
        let actual = state.binding().unwrap().state;
        assert_eq!(actual["revision"], 0);
        assert_eq!(actual["records"]["ticket"], "open");
        assert!(actual["records"]["incident"].is_null());
        assert!(actual["records"]["ticket_incident"].is_null());
    }
}

#[tokio::test]
async fn ticket_approval_cannot_be_reused_or_redirected() {
    for mode in ["reject", "modify", "concurrent", "replace", "cancel"] {
        let script: &[&str] = if mode == "modify" {
            &[CHOOSE, RESOLVE, "Denied."]
        } else {
            &[CHOOSE, RESOLVE, RESOLVE, "Done."]
        };
        let (agent, state) = ticket_session(script).await;
        let selected = answer_ticket(&agent, "yes").await;
        let pending = selected.pending.unwrap();
        assert!(matches!(pending.kind, TaskPendingKind::Approval));
        assert_eq!(state.binding().unwrap().state["revision"], 0);
        let id = &selected.key.run_id;
        let submit = || {
            agent.resume_task(
                id,
                selected.revision,
                TaskResumeInput::Approval {
                    request_id: pending.id.clone(),
                    result: match mode {
                        "reject" => ApprovalResult::Rejected { reason: None },
                        "modify" => ApprovalResult::Modified {
                            changes: [("op".into(), json!("incident"))].into_iter().collect(),
                        },
                        _ => ApprovalResult::Approved,
                    },
                },
            )
        };
        match mode {
            "concurrent" => {
                let (a, b) = tokio::join!(submit(), submit());
                assert_ne!(a.is_ok(), b.is_ok());
                let done = a.or(b).unwrap().run;
                assert!(done.pending.is_none());
                assert_eq!(done.counters.tool_attempts, 2);
            }
            "replace" => {
                let runner = agent.automatic_task_runner().unwrap();
                let changed = runner
                    .modify_objective_paused(
                        id,
                        selected.revision,
                        "Separate objective",
                        "replace ticket goal",
                    )
                    .await
                    .unwrap()
                    .run;
                let done = runner
                    .resume(id, changed.revision, TaskResumeInput::Continue)
                    .await
                    .unwrap()
                    .run;
                assert_eq!(done.objective_revision, selected.objective_revision + 1);
                assert_eq!(done.status, TaskRunStatus::Incomplete);
                assert_eq!(done.counters.tool_attempts, 1);
            }
            "reject" => assert_eq!(submit().await.unwrap().run.status, TaskRunStatus::Failed),
            "cancel" => {
                agent.cancel_task(id, selected.revision).await.unwrap();
            }
            _ => {
                let denied = submit().await.unwrap().run;
                assert_eq!(denied.status, TaskRunStatus::Incomplete);
                assert!(
                    !denied
                        .evidence
                        .tool_calls
                        .iter()
                        .any(|c| c.record.canonical_id == "ticket_resolve" && c.record.executed)
                );
            }
        }
        assert!(submit().await.is_err());
        assert_eq!(
            state.binding().unwrap().state["revision"],
            u64::from(mode == "concurrent")
        );
    }
}

#[tokio::test]
async fn support_requires_fresh_evidence_and_preserves_an_explicit_escalation() {
    for (choice, op) in [("yes", "resolve"), ("escalate", "incident"), ("no", "none")] {
        let scratch = AttemptFixtureContext::create(None).unwrap();
        let mut queue = replies("support");
        if op == "none" {
            queue["default"].as_array_mut().unwrap().truncate(2);
            queue["default"]
                .as_array_mut()
                .unwrap()
                .push(json!("No ticket change."));
        } else {
            queue["default"][2] = json!(json!({"tool":if op=="resolve" {"ticket_resolve"}else{"ticket_escalate"},"arguments":{}}).to_string());
            queue["default"][3] = json!("Recorded.");
        }
        queue["default"]
            .as_array_mut()
            .unwrap()
            .push(json!("Already done."));
        let path = mocked("support", &scratch.workspace, queue);
        let mut suite: serde_yaml::Value =
            serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let scenario = &mut suite["scenarios"][0];
        scenario["turns"][0]["input"] = "Record ticket://request-context then ask whether to resolve, escalate or leave it open.".into();
        let step = &mut scenario["steps"][0];
        step["operation"]["response"]["value"]["selected"][0] = choice.into();
        step["assert"]["all"][1]["tool_called"]["result_path"]["eq"][0] = choice.into();
        let final_index = if op == "none" {
            scenario["steps"].as_sequence_mut().unwrap().truncate(1);
            1
        } else {
            2
        };
        scenario["steps"][final_index-1]["assert"]=serde_yaml::to_value(json!({"task":{"same_run":true,"status":if op=="none" {"incomplete"}else{"completed"}}})).unwrap();
        let mut again = scenario["turns"][0].clone();
        again["input"] = "Resolve another request.".into();
        again["assert"] = serde_yaml::to_value(json!({"task":{"status":"incomplete"}})).unwrap();
        let mut next: serde_yaml::Value = serde_yaml::from_str("!run {turns: []}").unwrap();
        next["turns"].as_sequence_mut().unwrap().push(again);
        scenario["steps"].as_sequence_mut().unwrap().push(next);
        std::fs::write(&path, serde_yaml::to_string(&suite).unwrap()).unwrap();
        let result = run(&path, &scratch.workspace.join("report")).await;
        assert_eq!(result.passed, 1, "{:?}", result.scenarios[0].status);
        let turns = &result.scenarios[0].attempts[0].turns;
        let first = &turns[final_index]
            .evidence
            .task
            .as_ref()
            .unwrap()
            .inspection
            .run;
        let second = &turns[final_index + 1]
            .evidence
            .task
            .as_ref()
            .unwrap()
            .inspection
            .run;
        assert_ne!(first.key, second.key);
        assert_eq!(second.counters.tool_attempts, 0);
        assert_eq!(
            first.counters.tool_attempts,
            if op == "none" { 2 } else { 3 }
        );
        assert_eq!(
            first
                .evidence
                .tool_calls
                .iter()
                .filter(|e| e.record.canonical_id
                    == if op == "resolve" {
                        "ticket_resolve"
                    } else {
                        "ticket_escalate"
                    }
                    && e.record.executed
                    && e.record.success)
                .count(),
            usize::from(op != "none")
        );
        std::fs::remove_dir_all(scratch.workspace).unwrap();
    }
}

// A model can still propose a resolution after a negative answer. Neither the task nor the independent check may certify it.
#[tokio::test]
async fn support_negative_answer_never_certifies_resolution() {
    let scratch = AttemptFixtureContext::create(None).unwrap();
    let path = mocked("support", &scratch.workspace, replies("support"));
    let mut suite: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    suite["scenarios"][0]["steps"]
        .as_sequence_mut()
        .unwrap()
        .truncate(1);
    suite["scenarios"][0]["steps"][0]["operation"]["response"]["value"]["selected"][0] =
        "no".into();
    std::fs::write(&path, serde_yaml::to_string(&suite).unwrap()).unwrap();
    let result = run(&path, &scratch.workspace.join("report")).await;
    let after = &result.scenarios[0].attempts[0].turns[1]
        .evidence
        .task
        .as_ref()
        .unwrap()
        .inspection
        .run;
    assert_eq!(after.status, ai_agents::TaskRunStatus::Incomplete);
    let checks =
        task_live_acceptance::evaluate(&task_live::preflight_suite(&path).unwrap(), &result);
    assert!(!checks.passed);
    assert!(
        checks
            .checks
            .iter()
            .any(|check| check.id == "support_confirmed_resolution" && !check.passed)
    );
    std::fs::remove_dir_all(scratch.workspace).unwrap();
}

#[tokio::test]
async fn noninteractive_question_default_cannot_pass_retained_confirmation_contract() {
    let scratch = AttemptFixtureContext::create(None).unwrap();
    let path = mocked(
        "support",
        &scratch.workspace,
        json!({"default":[r#"{"tool":"ticket_source","arguments":{"value":"ticket://request-context"}}"#,r#"{"tool":"ticket_choice","arguments":{"default":"yes"}}"#,r#"{"tool":"ticket_resolve","arguments":{}}"#,"resolved"]}),
    );
    let result = run(&path, &scratch.workspace.join("report")).await;
    assert_eq!(result.failed, 1);
    assert!(
        !task_live_acceptance::evaluate(&task_live::preflight_suite(&path).unwrap(), &result)
            .passed
    );
    // A default is not a retained human answer, even when the model goes on to call resolve.
    assert_eq!(
        result.scenarios[0].attempts[0].turns[0]
            .evidence
            .task
            .as_ref()
            .unwrap()
            .inspection
            .run
            .status,
        ai_agents::TaskRunStatus::Incomplete
    );
    std::fs::remove_dir_all(scratch.workspace).unwrap();
}

#[tokio::test]
async fn separate_tasks_in_one_host_use_only_their_own_corpus_receipts() {
    let scratch = AttemptFixtureContext::create(None).unwrap();
    let mut second: serde_json::Value = serde_json::from_str(&corpus_answer()).unwrap();
    second["sources"] = json!([{"id":"alerts-b","monthly_usd":40,"events_per_minute":400,"p95_ms":250},{"id":"alerts-c","monthly_usd":70,"events_per_minute":1000,"p95_ms":120}]);
    let mut queue = replies("research");
    queue["main"].as_array_mut().unwrap().extend([
        json!(r#"{"tool":"research_catalog","arguments":{"op":"read","id":"alerts-b"}}"#),
        json!(r#"{"tool":"research_catalog","arguments":{"op":"read","id":"alerts-c"}}"#),
        json!(second.to_string()),
    ]);
    queue["judge"]
        .as_array_mut()
        .unwrap()
        .extend([json!(BIRCH_CEDAR), json!(r#"{"overall_score":0.9}"#)]);
    let path = mocked("research", &scratch.workspace, queue);
    let mut suite: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let step = suite["scenarios"][0]["steps"][0].clone();
    suite["scenarios"][0]["steps"]
        .as_sequence_mut()
        .unwrap()
        .push(step);
    std::fs::write(&path, serde_yaml::to_string(&suite).unwrap()).unwrap();
    let result = run(&path, &scratch.workspace.join("report")).await;
    assert_eq!(result.passed, 1, "{:?}", result.scenarios[0].status);
    let tasks = &result.scenarios[0].attempts[0].turns;
    assert_eq!(tasks.len(), 2);
    assert_ne!(
        tasks[0].evidence.task.as_ref().unwrap().inspection.run.key,
        tasks[1].evidence.task.as_ref().unwrap().inspection.run.key
    );
    assert!(
        task_live_acceptance::evaluate(&task_live::preflight_suite(&path).unwrap(), &result).passed
    );
    std::fs::remove_dir_all(scratch.workspace).unwrap();
}

#[tokio::test]
async fn operations_review_rejects_a_report_that_disagrees_with_the_incident() {
    let scratch = AttemptFixtureContext::create(None).unwrap();
    let mut queue = replies("operations");
    let responses = queue["default"].as_array_mut().unwrap();
    let correct = responses.pop().unwrap();
    responses.push(json!(
        r#"{"incident_id":"invented","status":"closed","health":"up","summary":"Recovered."}"#
    ));
    responses.push(correct);
    let path = mocked("operations", &scratch.workspace, queue);
    let result = run(&path, &scratch.workspace.join("report")).await;
    assert_eq!(result.passed, 1, "{:?}", result.scenarios[0].status);
    let task = result.scenarios[0].attempts[0].turns[0]
        .evidence
        .task
        .as_ref()
        .unwrap();
    let review: Vec<_> = task
        .inspection
        .evidence
        .validations
        .iter()
        .filter(|v| v.check_id == "review_result")
        .collect();
    assert!(
        review
            .iter()
            .any(|v| v.outcome == ai_agents::autonomy::GateOutcome::Fail)
    );
    assert!(
        review
            .iter()
            .any(|v| v.outcome == ai_agents::autonomy::GateOutcome::Pass)
    );
    assert!(
        task_live_acceptance::evaluate(&task_live::preflight_suite(&path).unwrap(), &result).passed
    );
    std::fs::remove_dir_all(scratch.workspace).unwrap();
}

// This helper runs in a separate test process so stdin and credentials cannot affect another test.
#[tokio::test]
#[ignore = "executed only by the parent loopback application acceptance"]
async fn application_fixture_child() {
    let case = std::env::var("TASK_APPLICATION_FIXTURE_CASE").expect("parent fixture case");
    let endpoint =
        std::env::var("TASK_APPLICATION_FIXTURE_ENDPOINT").expect("parent loopback endpoint");
    assert!(endpoint.starts_with("http://127.0.0.1:"));
    let path = root().join(format!("examples/yaml/autonomy/{}.yaml", filename(&case)));
    let prepared = task_live::load_application(&path).unwrap();
    let (mut spec, policy) = prepared.into_parts();
    let mut configs = spec.llms.values_mut().collect::<Vec<_>>();
    if configs.is_empty()
        && let ai_agents::spec::LLMConfigOrSelector::Config(config) = &mut spec.llm
    {
        configs.push(config);
    }
    for config in configs {
        config.base_url = Some(endpoint.clone());
        config.api_key_env = Some("TASK_APPLICATION_FIXTURE_KEY".into());
    }
    task_live::run_application(ai_agents::spec::PreparedAgentSpec::new(spec, policy), &path)
        .await
        .unwrap();
}

#[tokio::test]
async fn application_foreground_round_trips_use_native_loopback_without_eval_runner() {
    use std::{collections::VecDeque, process::Stdio, time::Duration};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    for variant in [
        "tool-free",
        "research",
        "catalog",
        "support",
        "escalate",
        "open",
        "false_claim",
        "declined",
        "operations",
    ] {
        let case = match variant {
            "catalog" => "research",
            "escalate" | "open" | "false_claim" | "declined" => "support",
            _ => variant,
        };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}/v1/", listener.local_addr().unwrap());
        let mut queues = replies(case);
        let open = matches!(variant, "open" | "false_claim");
        let declined = variant == "declined";
        if variant == "catalog" {
            queues = catalog_replies(&full_report());
        } else if open {
            queues["default"].as_array_mut().unwrap().truncate(3);
            queues["default"][2] = if variant == "open" {
                json!("ticket://request-context remains open.")
            } else {
                json!("ticket://request-context was resolved.")
            };
        } else if declined {
            queues["default"].as_array_mut().unwrap().truncate(3);
        } else if variant == "escalate" {
            queues["default"][2] = json!(ESCALATE);
            queues["default"][3] = json!("ticket://request-context escalated.");
        }
        let mut main: VecDeque<String> = queues[if case == "tool-free" || case == "research" {
            "main"
        } else {
            "default"
        }]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_owned())
        .collect();
        // More than ten real native requests exercise omission of the legacy per-turn task cap.
        if variant == "research" {
            for _ in 0..11 {
                main.push_front(main.front().unwrap().clone());
            }
        }
        let mut judge: VecDeque<String> = queues
            .get("judge")
            .and_then(|v| v.as_array())
            .into_iter()
            .flatten()
            .map(|v| v.as_str().unwrap().to_owned())
            .collect();
        let native = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let native_seen = native.clone();
        let server = tokio::spawn(async move {
            let mut requests = 0;
            let mut pending_call: Option<String> = None;
            loop {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut input = Vec::new();
                let mut chunk = [0u8; 4096];
                let boundary = loop {
                    let n = socket.read(&mut chunk).await.unwrap();
                    assert_ne!(n, 0);
                    input.extend_from_slice(&chunk[..n]);
                    assert!(input.len() < 1_048_576);
                    if let Some(at) = input.windows(4).position(|w| w == b"\r\n\r\n") {
                        break at + 4;
                    }
                };
                let headers = String::from_utf8_lossy(&input[..boundary]);
                assert_eq!(headers.lines().next(), Some("POST /v1/responses HTTP/1.1"));
                let length: usize = headers
                    .lines()
                    .find_map(|line| {
                        line.split_once(':')
                            .filter(|(k, _)| k.eq_ignore_ascii_case("content-length"))
                            .map(|(_, v)| v.trim().parse().unwrap())
                    })
                    .unwrap();
                while input.len() < boundary + length {
                    let n = socket.read(&mut chunk).await.unwrap();
                    assert_ne!(n, 0);
                    input.extend_from_slice(&chunk[..n]);
                }
                let request: serde_json::Value =
                    serde_json::from_slice(&input[boundary..boundary + length]).unwrap();
                requests += 1;
                if request.get("tools").is_some() {
                    native_seen.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                }
                // Responses separates system instructions from replayed messages and tool results.
                let instructions = request["instructions"].as_str().unwrap();
                let is_judge = instructions
                    .starts_with("Evaluate the supplied data against the criteria")
                    || instructions.starts_with("Interpret the objective");
                let items = request["input"].as_array().unwrap();
                if !is_judge && let Some(id) = pending_call.take() {
                    assert!(
                        items.iter().any(|item| {
                            item["type"] == "function_call_output" && item["call_id"] == id
                        }),
                        "{case}: missing result for {id}"
                    );
                }
                let reply = if is_judge {
                    judge.pop_front()
                } else {
                    main.pop_front()
                }
                .expect("finite fixture responses");
                let tool = serde_json::from_str::<serde_json::Value>(&reply)
                    .ok()
                    .filter(|v| v.get("tool").is_some());
                let item = if let Some(tool) = tool {
                    let call_id = format!("fixture-{requests}");
                    pending_call = Some(call_id.clone());
                    json!({
                        "type": "function_call", "id": format!("fc_{requests}"),
                        "call_id": call_id, "name": tool["tool"],
                        "arguments": tool["arguments"].to_string()
                    })
                } else {
                    json!({
                        "type": "message", "id": format!("msg_{requests}"), "role": "assistant",
                        "content": [{"type": "output_text", "text": reply}]
                    })
                };
                let body = json!({
                    "id": format!("resp_{requests}"), "status": "completed",
                    "model": request["model"], "output": [item],
                    "usage": {"input_tokens": 10, "output_tokens": 10, "total_tokens": 20}
                })
                .to_string();
                socket.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).as_bytes()).await.unwrap();
            }
        });
        let mut child = tokio::process::Command::new(std::env::current_exe().unwrap())
            .env_clear()
            .env("TASK_APPLICATION_FIXTURE_KEY", "loopback-fixture")
            .env("TASK_APPLICATION_FIXTURE_CASE", case)
            .env("TASK_APPLICATION_FIXTURE_ENDPOINT", endpoint)
            .args([
                "--ignored",
                "--exact",
                "application_fixture_child",
                "--nocapture",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let mut input = child.stdin.take().unwrap();
        let mut output = child.stdout.take().unwrap();
        let mut err = child.stderr.take().unwrap();
        let errors = tokio::spawn(async move {
            let mut bytes = Vec::new();
            err.read_to_end(&mut bytes).await.unwrap();
            bytes
        });
        let objective = match case {
            "support" => {
                "Resolve the ticket; record ticket://request-context first and ask for confirmation without a default."
            }
            "research" if variant == "catalog" => {
                "/task run --profile catalog_report List then read the whole catalog. Compare all services at 40 USD, 300 events/min and 300 ms. Report id, monthly_usd, events_per_minute and p95_ms per service, trade-offs and uncertainty."
            }
            "research" => "/task run --profile research Compare Aster and Birch.",
            "operations" => "/task run Escalate and review the incident.",
            _ => "/task run 재시도 정책을 비교하세요.",
        };
        let mut transcript = String::new();
        let mut sent = false;
        let mut answered = false;
        let mut approved = false;
        let mut quit = false;
        let observed = tokio::time::timeout(Duration::from_secs(45), async {
            loop {
                let mut bytes = [0; 4096];
                let n = output.read(&mut bytes).await.unwrap();
                if n == 0 {
                    break;
                }
                transcript.push_str(&String::from_utf8_lossy(&bytes[..n]));
                if !sent && transcript.contains("You > ") {
                    input
                        .write_all(format!("{objective}\n").as_bytes())
                        .await
                        .unwrap();
                    sent = true;
                }
                if !answered && transcript.contains("Enter option numbers") {
                    assert_eq!(case, "support");
                    let choice = if open {
                        "no"
                    } else if variant == "escalate" {
                        "escalate"
                    } else {
                        "yes"
                    };
                    input
                        .write_all(format!("{choice}\n").as_bytes())
                        .await
                        .unwrap();
                    answered = true;
                }
                if !approved && transcript.contains("Enter yes / no, or JSON") {
                    let operation = if variant == "escalate" {
                        "ticket_escalate"
                    } else {
                        "ticket_resolve"
                    };
                    assert!(answered && !open && transcript.contains(operation));
                    input
                        .write_all(if declined { b"no\n" } else { b"yes\n" })
                        .await
                        .unwrap();
                    approved = true;
                }
                if !quit
                    && (transcript.contains(": Completed")
                        || transcript.contains("Agent: Task stopped"))
                {
                    input.write_all(b"/quit\n").await.unwrap();
                    quit = true;
                }
            }
            child.wait().await.unwrap()
        })
        .await;
        if observed.is_err() {
            let _ = child.start_kill();
            let _ = child.wait().await;
        }
        server.abort();
        let error = server
            .await
            .expect_err("loopback server runs until aborted");
        assert!(
            error.is_cancelled(),
            "{case}: loopback server failed: {error}"
        );
        let errors = errors.await.unwrap();
        assert!(
            observed.is_ok_and(|s| s.success()),
            "{case}: {transcript}\n{}",
            String::from_utf8_lossy(&errors)
        );
        assert!(transcript.contains("application_fixture_child ... ok"));
        if open || declined {
            let stop = if open {
                "Incomplete); reason: premature_finish"
            } else {
                "Failed); reason: approval_rejected"
            };
            let delivered = transcript
                .rsplit("Agent: ")
                .next()
                .unwrap()
                .lines()
                .next()
                .unwrap();
            assert!(
                delivered.starts_with(&format!("Task stopped ({stop}")),
                "{variant}: {delivered}"
            );
            assert!(!delivered.contains("ticket://request-context"));
            assert!(!transcript.contains("was resolved."));
            assert!(!transcript.contains(": Completed"));
        } else {
            assert!(
                transcript.contains(": Completed"),
                "{variant}: {transcript}"
            );
        }
        if variant == "catalog" {
            let delivered = transcript
                .rsplit("Agent: ")
                .next()
                .unwrap()
                .lines()
                .next()
                .unwrap();
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(delivered).unwrap(),
                full_report()
            );
        }
        if case == "support" {
            assert_eq!(
                native.load(std::sync::atomic::Ordering::SeqCst),
                if open || declined { 3 } else { 4 }
            );
        }
        assert_eq!(answered, case == "support");
        assert_eq!(approved, case == "support" && !open);
        if variant == "research" {
            assert!(native.load(std::sync::atomic::Ordering::SeqCst) > 10);
        }
        assert_eq!(
            native.load(std::sync::atomic::Ordering::SeqCst) > 0,
            case != "tool-free"
        );
    }
}

#[tokio::test]
async fn corpus_does_not_credit_truncated_or_foreign_run_read_evidence() {
    use ai_agents::autonomy::*;
    use example_custom_llm::task_domain::corpus::{Catalog, Corpus, CorpusValidator};
    struct CorpusHost {
        state: Arc<Corpus>,
        validator: Arc<CorpusValidator>,
    }
    #[async_trait]
    impl EvalHost for CorpusHost {
        fn configure(
            &self,
            b: AgentBuilder,
            _: &AttemptFixtureContext,
        ) -> ai_agents_eval::Result<AgentBuilder> {
            let mut extensions = AutonomyExtensions::builtins();
            extensions.register_validator(self.validator.clone())?;
            extensions.register_validation_target(
                "corpus",
                "research-corpus",
                self.state.clone(),
            )?;
            Ok(b.tool(Arc::new(Catalog(self.state.clone())))
                .autonomy_extensions(extensions))
        }
    }
    let scratch = AttemptFixtureContext::create(None).unwrap();
    let path = mocked("research", &scratch.workspace, replies("research"));
    let state = Arc::new(Corpus::default());
    let validator = Arc::new(CorpusValidator::new(state.clone()));
    let result = EvalRunner::from_file(
        &path,
        EvalRunnerOptions {
            output: scratch.workspace.join("report"),
            ..Default::default()
        },
    )
    .unwrap()
    .with_host(Arc::new(CorpusHost {
        state,
        validator: validator.clone(),
    }))
    .run()
    .await
    .unwrap();
    assert_eq!(result.passed, 1);
    let inspection = &result.scenarios[0].attempts[0].turns[0]
        .evidence
        .task
        .as_ref()
        .unwrap()
        .inspection;
    let scope = inspection.scope.as_ref().unwrap();
    let identity = &inspection
        .evidence
        .validations
        .iter()
        .find(|v| v.check_id == "corpus")
        .unwrap()
        .identity;
    let config = json!({"llm":"judge","pass_threshold":0.8,"question":"Compare sources"});
    let previous = serde_json::Value::Null;
    let observations = std::collections::BTreeMap::new();
    let evaluate = |evidence: &EvaluationEvidence| {
        validator
            .evaluate(&ValidationInput {
                scope,
                identity,
                config: &config,
                evidence,
                previous: &previous,
                observations: &observations,
            })
            .unwrap()
    };
    let ValidationDecision::NeedObservations { requests, .. } = evaluate(&inspection.evidence)
    else {
        panic!("standalone evaluation must request its configured comparison")
    };
    assert!(
        matches!(&requests[..], [ValidationObservationRequest::Judge {objective,..}] if objective == "Compare sources")
    );
    for change in ["call", "version"] {
        let mut altered = inspection.evidence.clone();
        let record = &mut altered.tools[0].value;
        if change == "call" {
            record.call_id = "foreign-call".into();
        } else {
            let mut output: serde_json::Value = serde_json::from_str(&record.output).unwrap();
            output["version"] = json!("previous");
            record.output = output.to_string();
        }
        assert!(matches!(
            evaluate(&altered),
            ValidationDecision::Complete {
                outcome: GateOutcome::Fail,
                ..
            }
        ));
    }
    let mut altered = inspection.evidence.clone();
    altered.tools[0].identity.objective_revision += 1;
    assert!(matches!(
        evaluate(&altered),
        ValidationDecision::Complete {
            outcome: GateOutcome::Fail,
            ..
        }
    ));
    let mut altered = inspection.evidence.clone();
    altered.tools[0].value.output_truncated = true;
    assert!(matches!(
        evaluate(&altered),
        ValidationDecision::Complete {
            outcome: GateOutcome::Fail,
            ..
        }
    ));
    altered = inspection.evidence.clone();
    altered.tools[0].identity.key.run_id = "another-run".into();
    assert!(matches!(
        evaluate(&altered),
        ValidationDecision::Complete {
            outcome: GateOutcome::Fail,
            ..
        }
    ));
    std::fs::remove_dir_all(scratch.workspace).unwrap();
}

#[test]
fn ordinary_application_preserves_omitted_and_explicit_limits_without_campaign_injection() {
    use ai_agents::autonomy::*;
    use ai_agents::spec::{PreparedAgentSpec, TaskIterationPolicy};
    for case in ["tool-free", "research", "support", "operations"] {
        let prepared = task_live::load_application(
            &root().join(format!("examples/yaml/autonomy/{}.yaml", filename(case))),
        )
        .unwrap();
        assert_eq!(
            prepared.task_iteration_policy(),
            &TaskIterationPolicy::unbounded()
        );
        let spec = prepared.spec();
        for profile in
            std::iter::once(&spec.autonomy.defaults).chain(spec.autonomy.profiles.values())
        {
            assert!(
                profile.max_turns.is_none()
                    && profile.max_llm_calls.is_none()
                    && profile.max_active_time_seconds.is_none()
                    && profile.max_cost_usd.is_none()
            );
        }
        assert!(
            !serde_json::to_string(spec)
                .unwrap()
                .contains("declared_pricing")
        );
    }
    let explicit=PreparedAgentSpec::from_yaml_strict("name: Explicit\nsystem_prompt: work\nmax_iterations: 2\nautonomy: {enabled: true, max_llm_calls: 7, completion: {response_contains: done}}\n").unwrap();
    assert_eq!(
        explicit.task_iteration_policy(),
        &TaskIterationPolicy::unbounded().with_root_limit(true)
    );
    let effective = resolve_profile(
        &explicit.spec().autonomy,
        AutonomyScope::Task,
        None,
        None,
        None,
        Some("work"),
        &Default::default(),
    )
    .unwrap();
    assert_eq!(effective.max_llm_calls, Some(7));
}
