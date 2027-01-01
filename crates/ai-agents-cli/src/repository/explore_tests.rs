use super::*;
use ai_agents::autonomy::{TaskRunStatus, WorkOutcome};
use ai_agents::llm::{FinishReason, LLMResponse, SharedBudget, SharedBudgetLimits};
use ai_agents_llm::mock::MockLLMProvider;
use tokio::{
    sync::Semaphore,
    time::{Duration, timeout},
};

const YAML: &str = r#"name: Inspect
system_prompt: Investigate selected files.
llm: {provider: openai, model: fixture}
tools: [file_read, grep, workspace_changes]
context: {workspace_root: {type: runtime, required: true}}
tool_security: {enabled: true, fail_closed: true}
autonomy: {enabled: true, max_turns: 4, max_llm_calls: 4, completion: {response_contains: done}}
states: {initial: work, states: {work: {}}}
"#;

// The foreground has a broader grant; its command runner and mutation bindings must not be inherited.
fn foreground() -> Result<IndependentWorkHost> {
    let mut model = MockLLMProvider::new("chat");
    model.set_responses(vec!["first".into(), "second".into()], false);
    let agent = AgentBuilder::new()
        .system_prompt("chat")
        .llm(Arc::new(model))
        .tool(Arc::new(ai_agents::tools::FileWriteTool::new()))
        .build()?;
    Ok(IndependentWorkHost::new(
        Arc::new(agent),
        SharedBudget::new(SharedBudgetLimits {
            max_tool_calls: Some(8),
            max_llm_calls: Some(8),
            ..Default::default()
        })?,
        2,
        8,
    )?)
}

struct InvestigationRecipient<F>(F);
impl<F: Fn(WorkStatus) -> Option<String> + Send + Sync> ai_agents::autonomy::DeliveryRecipient
    for InvestigationRecipient<F>
{
    fn authorize(
        &self,
        _: ai_agents::ConversationInfo,
        _: Option<&str>,
        _: Option<WorkStatus>,
    ) -> bool {
        true
    }
    fn disclosure_revision(&self, _: WorkStatus) -> u64 {
        0
    }
    fn report(&self, work: WorkStatus, _: &WorkOutcome) -> Option<String> {
        (self.0)(work)
    }
}

// Changing the index without touching the selected file must retire the original observation, even after ABA.
#[tokio::test]
async fn explore_index_change_expires_evidence() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let file = root.join("notes.txt");
    fs::write(&file, "original")?;
    let git = |args: &[&str]| -> Result<()> {
        let status = std::process::Command::new("git")
            .current_dir(root)
            .env_remove("GIT_DIR")
            .env_remove("GIT_WORK_TREE")
            .env_remove("GIT_INDEX_FILE")
            .args(["--no-pager", "-c", "core.hooksPath=/dev/null"])
            .args(args)
            .status()?;
        assert!(status.success());
        Ok(())
    };
    git(&["init", "-q"])?;
    git(&["add", "--", "notes.txt"])?;
    git(&[
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "--no-gpg-sign",
        "-qm",
        "fixture",
    ])?;
    fs::write(&file, "second")?;
    let host = foreground()?;
    let yaml = YAML.replace("workspace_changes", "git_diff");
    let worker = Investigation::prepare(
        &host,
        &yaml,
        root,
        vec!["notes.txt".into()],
        Arc::new(MockLLMProvider::new("unused")),
    )
    .await?;
    let id = worker.lookup("compare", "git_diff", json!({"path":file,"staged":true}))?;
    let done = timeout(Duration::from_secs(10), host.wait(id)).await??;
    assert!(worker.evidence(done).is_ok());
    let index = root.join(".git/index");
    let previous = fs::read(&index)?;
    git(&["add", "--", "notes.txt"])?;
    fs::write(index, previous)?;
    assert!(worker.evidence(done).is_err());
    assert!(host.outcome(id).is_err());
    assert!(host.shutdown().await.is_empty());
    Ok(())
}

#[tokio::test]
async fn explore_direct_read_binds_effective_limits() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("notes.txt");
    fs::write(&path, "intro\nneedle\n")?;
    let host = foreground()?;
    let provider = Arc::new(MockLLMProvider::new("unused"));
    let yaml = YAML.replace(
        "fail_closed: true",
        "fail_closed: true, tools: {grep: {max_file_size_bytes: 2048}}",
    );
    for (key, limit) in [("default", 2048), ("narrow", 128)] {
        let worker = Investigation::prepare(
            &host,
            &yaml,
            dir.path(),
            vec!["notes.txt".into()],
            provider.clone(),
        )
        .await?;
        let mut args = json!({"path":path,"pattern":"needle","output_mode":"content"});
        if key == "narrow" {
            args["max_file_size_bytes"] = json!(limit);
        }
        let job = worker.lookup(key, "grep", args.clone())?;
        host.wait(job).await?;
        let WorkOutcome::Read(record) = host.outcome(job)? else {
            panic!("expected a direct read")
        };
        args["max_file_size_bytes"] = json!(limit);
        assert!(
            record.executed && record.success,
            "{:?}",
            record.policy.outcome
        );
        assert_eq!(record.executed_arguments, args);
        assert_eq!(worker.evidence(host.status(job)?)?.lines[0].1, 2);
        args["pattern"] = json!("other");
        assert!(worker.lookup(key, "grep", args).is_err());
    }
    assert_eq!(provider.call_count(), 0);
    assert!(host.shutdown().await.is_empty());
    Ok(())
}

#[tokio::test]
async fn explore_real_file_while_chatting() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let file = dir.path().join("notes.txt");
    fs::write(&file, "intro\nneedle\nend\n")?;
    let host = Arc::new(foreground()?);
    let provider = Arc::new(MockLLMProvider::new("unused"));
    let worker = Investigation::prepare(
        &host,
        YAML,
        dir.path(),
        vec!["notes.txt".into()],
        provider.clone(),
    )
    .await?;
    let entered = Arc::new(Semaphore::new(0));
    let release = Arc::new(Semaphore::new(0));
    *worker
        .state
        .selection
        .as_ref()
        .unwrap()
        .body_gate
        .lock()
        .unwrap() = Some((entered.clone(), release.clone()));
    let args = json!({"path":file,"pattern":"needle","output_mode":"content"});
    let goal = host.delivery_goal(None, std::time::Instant::now() + Duration::from_secs(30))?;
    let recipient = Arc::new(InvestigationRecipient(worker.reporter()));
    let endpoint = host.connect_delivery(recipient.clone(), 2)?;
    let id = worker.lookup("find", "grep", args.clone())?;
    host.bind_delivery(goal, id)?;
    timeout(Duration::from_secs(10), async {
        entered.acquire().await.unwrap().forget();
        assert_eq!(worker.lookup("find", "grep", args).unwrap(), id);
        assert_eq!(host.chat("one").await.unwrap().content, "first");
        assert_eq!(host.chat("two").await.unwrap().content, "second");
        assert_eq!(host.status(id).unwrap().phase, WorkPhase::Running);
        assert!(worker.observations.by_attempt.lock().unwrap().is_none());
        assert!(host.outcome(id).is_err());
        release.add_permits(1);
        let done = host.wait(id).await.unwrap();
        assert_eq!(done.phase, WorkPhase::Finished(TaskRunStatus::Completed));
        let notice = endpoint.wait().await.unwrap();
        let (attempt, text) = endpoint.present(notice).unwrap();
        assert!(text.contains("Repository reads: 1; line ranges: 1"));
        assert!(!text.contains("needle") && !text.contains("notes.txt"));
        endpoint.displayed(attempt).unwrap();
        let retry = host.connect_delivery(recipient, 2).unwrap();
        let queued = retry.wait().await.unwrap();
        let evidence = worker.evidence(done).unwrap();
        assert_eq!(evidence.lines.len(), 1);
        assert_eq!(evidence.lines[0].1, 2);
        assert!(!evidence.target_revision.is_empty());
        assert_eq!(host.budget().snapshot().tool_calls, 1);
        assert_eq!(provider.call_count(), 0);
        fs::write(&file, "changed").unwrap();
        fs::write(&file, "intro\nneedle\nend\n").unwrap();
        assert!(worker.evidence(done).is_err());
        assert!(retry.present(queued).is_err());
        assert_eq!(retry.pending().unwrap(), None);
        assert!(host.outcome(id).is_err());
        assert!(host.shutdown().await.is_empty());
    })
    .await?;
    Ok(())
}

// Release the original reader only after the corrected result has reached its recipient.
#[tokio::test]
async fn corrected_investigation_keeps_the_new_line_when_the_old_scan_finishes_last() -> Result<()>
{
    let dir = tempfile::tempdir()?;
    let file = dir.path().join("selected.txt");
    fs::write(&file, "old\ncurrent\n")?;
    let host = Arc::new(foreground()?);
    let model = Arc::new(MockLLMProvider::new("unused"));
    let prepare = || {
        Investigation::prepare(
            &host,
            YAML,
            dir.path(),
            vec!["selected.txt".into()],
            model.clone(),
        )
    };
    let first = prepare().await?;
    let second = prepare().await?;
    let entered = Arc::new(Semaphore::new(0));
    let release = Arc::new(Semaphore::new(0));
    *first
        .state
        .selection
        .as_ref()
        .unwrap()
        .body_gate
        .lock()
        .unwrap() = Some((entered.clone(), release.clone()));
    let args = |pattern| json!({"path":file,"pattern":pattern,"output_mode":"content"});
    let expires = std::time::Instant::now() + Duration::from_secs(30);
    let goal = host.delivery_goal(None, expires)?;
    let endpoint =
        host.connect_delivery(Arc::new(InvestigationRecipient(second.locations())), 1)?;
    let old = first.lookup("first", "grep", args("old"))?;
    host.bind_delivery(goal, old)?;
    timeout(Duration::from_secs(10), async {
        entered.acquire().await.unwrap().forget();
        assert_eq!(host.chat("one").await.unwrap().content, "first");
        assert_eq!(host.chat("two").await.unwrap().content, "second");
        let next = host
            .delivery_goal(Some((goal, Some(host.status(old).unwrap()))), expires)
            .unwrap();
        let new = second.lookup("second", "grep", args("current")).unwrap();
        host.bind_delivery(next, new).unwrap();
        let notice = endpoint.wait().await.unwrap();
        assert_eq!(notice.work().id, new);
        let (attempt, report) = endpoint.present(notice).unwrap();
        assert!(report.contains("lines 2"));
        endpoint.displayed(attempt).unwrap();
        assert_eq!(host.status(old).unwrap().phase, WorkPhase::Running);
        release.add_permits(1);
        let late = host.wait(old).await.unwrap();
        assert_eq!(first.evidence(late).unwrap().lines[0].1, 1);
        assert!(endpoint.pending().unwrap().is_none());
        assert_eq!(host.delivery_status(next).unwrap().unwrap().id, new);
        assert_eq!(host.budget().snapshot().tool_calls, 2);
        assert_eq!(model.call_count(), 0);
        assert!(host.shutdown().await.is_empty());
    })
    .await?;
    Ok(())
}

// A completed model turn on a replacement file cannot borrow an undelivered read from the original.
#[tokio::test]
async fn replaced_document_with_no_read_cannot_deliver_a_stale_report() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let file = dir.path().join("notes.txt");
    fs::write(&file, "first")?;
    let host = Arc::new(foreground()?);
    let mut model = MockLLMProvider::new("fixture");
    model.set_response("done");
    let provider = Arc::new(model);
    let prepare = || {
        Investigation::prepare(
            &host,
            YAML,
            dir.path(),
            vec!["notes.txt".into()],
            provider.clone(),
        )
    };
    let first = prepare().await?;
    let expiry = std::time::Instant::now() + Duration::from_secs(30);
    let goal = host.delivery_goal(None, expiry)?;
    let old = first.lookup("v1", "file_read", json!({"path":file}))?;
    host.bind_delivery(goal, old)?;
    let seen = timeout(Duration::from_secs(10), host.wait(old)).await??;
    assert_eq!(first.evidence(seen)?.reads.len(), 1);
    let reporters = Arc::new(std::sync::Mutex::new(vec![first.reporter()]));
    let sources = reporters.clone();
    let recipient = InvestigationRecipient(move |work| {
        sources
            .lock()
            .unwrap()
            .iter()
            .find_map(|report| report(work))
    });
    let endpoint = host.connect_delivery(Arc::new(recipient), 2)?;
    let stale = endpoint.pending()?.unwrap();
    assert!(first.reporter()(seen).is_some());
    fs::write(&file, "replacement")?;
    let next = host.delivery_goal(Some((goal, Some(seen))), expiry)?;
    let second = prepare().await?;
    reporters.lock().unwrap().push(second.reporter());
    let id = second.investigate("v2", "Check the replacement".into())?;
    host.bind_delivery(next, id)?;
    let current = timeout(Duration::from_secs(10), host.wait(id)).await??;
    assert_eq!(current.phase, WorkPhase::Finished(TaskRunStatus::Completed));
    assert!(second.evidence(current).is_err());
    let notice = endpoint.pending()?.unwrap();
    assert_eq!(notice.work().id, id);
    assert!(endpoint.present(stale).is_err());
    let (attempt, text) = endpoint.present(notice)?;
    assert!(!attempt.includes_report() && text.contains("no verified report"));
    endpoint.displayed(attempt)?;
    fs::write(&file, "first")?;
    assert!(first.evidence(seen).is_err());
    assert!(!endpoint.visible(attempt));
    assert!(endpoint.acknowledge(attempt).is_err());
    assert_eq!(host.budget().snapshot().tool_calls, 1);
    assert_eq!(provider.call_count(), 1);
    assert!(host.shutdown().await.is_empty());
    Ok(())
}

#[tokio::test]
async fn explore_cancel_after_body_entry_never_replays() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let file = dir.path().join("notes.txt");
    fs::write(&file, "needle")?;
    let host = foreground()?;
    let worker = Investigation::prepare(
        &host,
        YAML,
        dir.path(),
        vec!["notes.txt".into()],
        Arc::new(MockLLMProvider::new("unused")),
    )
    .await?;
    let entered = Arc::new(Semaphore::new(0));
    let release = Arc::new(Semaphore::new(0));
    *worker
        .state
        .selection
        .as_ref()
        .unwrap()
        .body_gate
        .lock()
        .unwrap() = Some((entered.clone(), release.clone()));
    let id = worker.lookup("cancel", "grep", json!({"path":file,"pattern":"needle"}))?;
    timeout(Duration::from_secs(10), entered.acquire())
        .await??
        .forget();
    host.cancel(host.status(id)?)?;
    let stopped = timeout(Duration::from_secs(10), host.wait(id)).await??;
    assert_eq!(stopped.phase, WorkPhase::RecoveryRequired);
    assert!(worker.evidence(stopped).is_err());
    assert_eq!(host.shutdown().await, vec![id]);
    assert_eq!(host.budget().snapshot().tool_calls, 1);
    // The synthetic gate never started a scan, child process or external service.
    host.acknowledge_read_cleanup(stopped)?;
    assert!(host.shutdown().await.is_empty());
    Ok(())
}

#[tokio::test]
async fn explore_rejects_effects_and_unselected_paths() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let file = dir.path().join("notes.txt");
    let other = dir.path().join("other");
    fs::write(&file, "original")?;
    fs::write(&other, "excluded")?;
    let host = foreground()?;
    let provider = Arc::new(MockLLMProvider::new("unused"));
    for id in ["file_edit", "file_write", "command"] {
        let yaml = YAML.replace("grep", id);
        assert!(
            Investigation::prepare(
                &host,
                &yaml,
                dir.path(),
                vec!["notes.txt".into()],
                provider.clone()
            )
            .await
            .is_err()
        );
    }
    for (key, tool, path) in [
        ("other", "file_read", other),
        ("directory", "grep", dir.path().to_owned()),
        ("status", "workspace_changes", file.clone()),
    ] {
        let worker = Investigation::prepare(
            &host,
            YAML,
            dir.path(),
            vec!["notes.txt".into()],
            provider.clone(),
        )
        .await?;
        for id in ["file_edit", "file_write", "command"] {
            assert!(worker.lookup("effect", id, json!({"path":file})).is_err());
        }
        let args = if tool == "grep" {
            json!({"path":path,"pattern":"excluded"})
        } else {
            json!({"path":path})
        };
        let id = worker.lookup(key, tool, args)?;
        let done = timeout(Duration::from_secs(10), host.wait(id)).await??;
        let WorkOutcome::Read(record) = host.outcome(id)? else {
            panic!()
        };
        assert_eq!(record.success, key == "status");
        assert!(!record.output.contains("excluded"));
        assert_eq!(worker.evidence(done).is_ok(), key == "status");
        worker.revoke();
        assert!(host.outcome(id).is_err());
    }
    assert_eq!(fs::read_to_string(file)?, "original");
    assert_eq!(host.budget().snapshot().command_calls, 0);
    assert_eq!(provider.call_count(), 0);
    assert!(host.shutdown().await.is_empty());
    Ok(())
}

#[tokio::test]
async fn explore_bound_model_must_produce_real_read_evidence() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let file = dir.path().join("notes.txt");
    fs::write(&file, "original\n")?;
    let host = foreground()?;
    for read in [true, false] {
        let mut model = MockLLMProvider::new("fixture");
        if read {
            model.add_response(
                LLMResponse::new("", FinishReason::ToolCall).with_tool_calls(vec![
                    serde_json::from_value(
                        json!({"id":"read","name":"file_read","arguments":{"path":file}}),
                    )?,
                ])?,
            );
        }
        model.add_response(LLMResponse::new("done", FinishReason::Stop));
        let worker = Investigation::prepare(
            &host,
            YAML,
            dir.path(),
            vec!["notes.txt".into()],
            Arc::new(model),
        )
        .await?;
        let id = worker.investigate(if read { "read" } else { "claim" }, "inspect notes".into())?;
        let done = timeout(Duration::from_secs(10), host.wait(id)).await??;
        assert_eq!(done.phase, WorkPhase::Finished(TaskRunStatus::Completed));
        assert_eq!(worker.evidence(done).is_ok(), read);
    }
    assert_eq!(host.budget().snapshot().tool_calls, 1);
    assert!(host.shutdown().await.is_empty());
    Ok(())
}
