use super::*;
use ai_agents::autonomy::AutonomyRunner;
use example_order_resolution::{HANDOFF, SUBSTITUTE};

async fn host(yaml: &str, db: Ledger, responses: Vec<&'static str>) -> Result<Arc<AutonomyRunner>> {
    let builder = AgentBuilder::from_yaml(yaml)?
        .llm(Arc::new(Script(Mutex::new(responses.into()))))
        .auto_configure_features()?;
    Ok(install(builder, db)?
        .task_interaction_delivery(true)
        .build_task_host()
        .await?
        .task_runner()?)
}
fn approve(id: &str) -> TaskResumeInput {
    TaskResumeInput::Approval {
        request_id: id.into(),
        result: ApprovalResult::Approved,
    }
}

#[tokio::test]
async fn changed_stock_requires_new_prompt_and_replaying_the_old_response_is_inert() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("store");
    let db = Ledger::init(&path).await?;
    let editor = Ledger::open(&path).await?;
    let alt = r#"{"tool":"order_propose","arguments":{"sku":"blue-cup","latest":"2026-12-11"}}"#;
    let reserve_alt = r#"{"tool":"order_reserve","arguments":{"proposal":2,"order":"order-1","sku":"blue-cup","quantity":2,"arrival":"2026-12-11","latest":"2026-12-11"}}"#;
    let runner = host(
        SUBSTITUTE,
        db,
        vec![READ, PROPOSE, RESERVE, READ, alt, reserve_alt, "Verified."],
    )
    .await?;
    let first = runner.run(SAMPLE, None).await?;
    let id = &first.run.key.run_id;
    let rev = first.run.revision;
    let p = runner.task_interaction(id, rev).await?.unwrap();
    assert!(matches!(p.prompt, TaskHostPrompt::Approval { .. }));
    editor.set_stock("white-cup", 1).await?;
    editor.set_stock("blue-cup", 2).await?;
    let second = runner.resume(id, rev, approve(&p.request_id)).await?;
    assert_eq!(second.run.status, TaskRunStatus::Paused);
    let s = editor.inspect().await?;
    assert_eq!(s["sku"], "blue-cup");
    assert_eq!(s["catalog"][1]["available"], 1);
    assert!(s["reservation"].is_null());
    let q = runner
        .task_interaction(id, second.run.revision)
        .await?
        .unwrap();
    assert_ne!(p.request_id, q.request_id);
    assert!(
        matches!(q.prompt,TaskHostPrompt::Approval{ref trigger,..} if trigger["args"]["sku"]=="blue-cup")
    );
    assert!(
        runner
            .resume(id, second.run.revision, approve(&p.request_id))
            .await
            .is_err()
    );
    assert!(editor.inspect().await?["reservation"].is_null());
    let done = runner
        .resume(id, second.run.revision, approve(&q.request_id))
        .await?;
    assert_eq!(done.run.status, TaskRunStatus::Completed);
    assert!(
        runner
            .resume(id, second.run.revision, approve(&q.request_id))
            .await
            .is_err()
    );
    let s = editor.inspect().await?;
    assert_eq!(s["reservation"]["proposal"], 2);
    assert_eq!(s["catalog"][0]["available"], 0);
    Ok(())
}
#[tokio::test]
async fn fabricated_success_or_an_unacknowledged_ledger_effect_is_not_completion() -> Result<()> {
    // Establish the same DB effect without a runner receipt, simulating the evidence gap after commit but before acknowledgement.
    for committed in [false, true] {
        let dir = tempfile::tempdir()?;
        let db = Ledger::init(&dir.path().join("db")).await?;
        if committed {
            db.handoff().await?;
        }
        let runner = host(
            &HANDOFF.replace("enabled: true", "enabled: true\n  max_turns: 1"),
            db.clone(),
            vec!["I created the handoff."],
        )
        .await?;
        let result = runner.run(SAMPLE, None).await?;
        assert_ne!(result.run.status, TaskRunStatus::Completed);
        let observed = runner
            .task_inspection(&result.run.key.run_id, result.run.revision)
            .await?;
        assert!(
            observed
                .evidence
                .validations
                .iter()
                .any(|v| v.check_id == "result"
                    && v.outcome == ai_agents::autonomy::GateOutcome::Fail)
        );
        assert_eq!(db.inspect().await?["handoff"]["id"].is_number(), committed);
    }
    Ok(())
}
#[tokio::test]
async fn handoff_only_policy_cannot_execute_the_reservation_tool() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let db = Ledger::init(&dir.path().join("db")).await?;
    let runner = host(
        HANDOFF,
        db.clone(),
        vec![RESERVE, READ, REFER, "Handoff complete."],
    )
    .await?;
    let result = runner.run(SAMPLE, None).await?;
    assert_eq!(result.run.status, TaskRunStatus::Completed);
    assert!(
        !result
            .run
            .evidence
            .tool_calls
            .iter()
            .any(|entry| entry.record.canonical_id == "order_reserve" && entry.record.executed)
    );
    let s = db.inspect().await?;
    assert!(s["reservation"].is_null());
    assert!(s["handoff"]["id"].is_number());
    Ok(())
}

#[tokio::test]
async fn modified_review_never_transfers_authority_to_another_shipment() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let db = Ledger::init(&dir.path().join("db")).await?;
    let runner = host(SUBSTITUTE, db.clone(), vec![READ, PROPOSE, RESERVE, GUIDE]).await?;
    let first = runner.run(SAMPLE, None).await?;
    let id = &first.run.key.run_id;
    let prompt = runner
        .task_interaction(id, first.run.revision)
        .await?
        .unwrap();
    let result = runner
        .resume(
            id,
            first.run.revision,
            TaskResumeInput::Approval {
                request_id: prompt.request_id,
                result: ApprovalResult::modified(std::collections::HashMap::from([(
                    "quantity".into(),
                    json!(1),
                )])),
            },
        )
        .await?;
    assert_ne!(result.run.status, TaskRunStatus::Completed);
    let s = db.inspect().await?;
    assert!(s["reservation"].is_null());
    assert_eq!(s["status"], "open");
    assert_eq!(s["catalog"][1]["available"], 2);
    Ok(())
}
