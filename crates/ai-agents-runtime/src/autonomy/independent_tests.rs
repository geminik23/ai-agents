//! Exercise the actual controller and foreground turn, not a detached mock outcome.
use super::{
    runner_tests::{RecordingProvider, fixture},
    *,
};
use crate::{SharedBudget, SharedBudgetLimits};
use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};
use tokio::time::timeout;

// An unrelated foreground answer cannot consume a paused worker's disclosed prompt.
#[tokio::test]
async fn independent_question_and_shutdown() {
    timeout(Duration::from_secs(10),async {
        for cancel in [false,true] {
            let host=host(1,1);
            let provider=RecordingProvider::new(&["draft","done"]);
            let agent=host.worker_builder(crate::AgentBuilder::from_yaml("name: Question\nsystem_prompt: Helpful\nautonomy:\n  enabled: true\n  max_turns: 3\n  completion: {response_contains: done}\n  premature_finish: {action: ask_user, on_unavailable: stop}\n").unwrap()).llm(provider.clone()).build_task_host().await.unwrap();
            let id=host.submit("ask",WorkOperation::Task{runner:agent.task_runner().unwrap(),objective:"research".into()},Arc::new(Target::default())).unwrap();
            let pause=host.wait(id).await.unwrap();
            let prompt=host.interaction(pause).await.unwrap();
            assert_eq!(host.chat("a different question").await.unwrap().content,"first");
            assert_eq!(host.interaction(pause).await.unwrap().request_id,prompt.request_id);
            assert!(host.resume(pause,TaskResumeInput::UserAnswer{request_id:"foreign".into(),answer:serde_json::json!("yes")}).is_err());
            if !cancel{
                host.resume(pause,TaskResumeInput::UserAnswer{request_id:prompt.request_id,answer:serde_json::json!({"answered":true,"other_text":"continue"})}).unwrap();
                assert_eq!(host.wait(id).await.unwrap().phase,WorkPhase::Finished(TaskRunStatus::Completed));
            }
            assert!(host.shutdown().await.is_empty());
            assert!(host.interaction(pause).await.is_err());
            assert_eq!(provider.calls.load(Ordering::SeqCst),if cancel{1}else{2});
        }
    }).await.unwrap();
}

// Wait for the terminal write, but withhold its ACK from the live runner until the caller releases it.
async fn held_completion(
    host: &IndependentWorkHost,
) -> (
    WorkId,
    Arc<super::continuation_test_support::ReceiptStore>,
    Arc<RecordingProvider>,
) {
    use super::continuation_test_support::{ReceiptStore, store};
    let p = RecordingProvider::new(&["done"]);
    let (agent, _, _) = fixture(p.clone(), 4);
    let fault = ReceiptStore::new(
        store(agent.info().id, "late.v1", false).await,
        "hold",
        TaskRunStatus::Completed,
    );
    fault.armed.store(true, Ordering::SeqCst);
    let runner = AutonomyRunner::try_new(
        agent,
        runner_tests::config(4),
        Default::default(),
        fault.clone(),
        "late.v1".into(),
    )
    .unwrap();
    let id = host
        .submit(
            "a",
            WorkOperation::Task {
                runner: Arc::new(runner),
                objective: "original".into(),
            },
            Arc::new(Target::default()),
        )
        .unwrap();
    fault.reached.acquire().await.unwrap().forget();
    (id, fault, p)
}

// Hold the final storage response past the last safe revision boundary.
#[tokio::test]
async fn independent_late_correction_keeps_original_outcome() {
    timeout(Duration::from_secs(10), async {
        let host = host(1, 1);
        let (id, fault, p) = held_completion(&host).await;
        host.correct(host.status(id).unwrap(), "late".into())
            .unwrap();
        fault.release.add_permits(1);
        let done = host.wait(id).await.unwrap();
        assert!(!done.correction_pending);
        assert!(done.correction_missed);
        assert_eq!(done.objective_revision, 0);
        let WorkOutcome::Task(result) = host.outcome(id).unwrap() else {
            panic!()
        };
        assert_eq!(result.run.objective, "original");
        assert_eq!(p.calls.load(Ordering::SeqCst), 1);
    })
    .await
    .unwrap();
}

struct Seats(Arc<AtomicUsize>);
#[async_trait::async_trait]
impl ai_agents_core::Tool for Seats {
    // Use a fixed, host-installed service for both sides of the conflict.
    fn id(&self) -> &str {
        "seats"
    }
    // No aliases can substitute another operation.
    fn name(&self) -> &str {
        self.id()
    }
    // This synthetic service never contacts an external system.
    fn description(&self) -> &str {
        "Look up seat availability"
    }
    // Each query selects a time independently of conversation context.
    fn input_schema(&self) -> serde_json::Value {
        serde_json::json!({"type":"object","properties":{"hour":{"type":"integer"}}})
    }
    // Reads share a serial service connection even though they cannot write.
    fn safety_metadata(&self) -> ai_agents_core::ToolSafetyMetadata {
        ai_agents_core::ToolSafetyMetadata {
            concurrency_safe: false,
            ..ai_agents_core::ToolSafetyMetadata::read_only(ai_agents_core::ToolOperationKind::Read)
        }
    }
    // Force one real body timeout without changing the other service requests.
    fn classify_call(&self, args: &serde_json::Value) -> ai_agents_core::ToolCallClassification {
        let mut class =
            ai_agents_core::ToolCallClassification::from_metadata(&self.safety_metadata());
        if args["hour"] == 18 {
            class.timeout_ms = Some(30);
        }
        class
    }
    // One query never returns and another explicitly reports an uncertain effect.
    async fn execute(
        &self,
        args: serde_json::Value,
        _: ai_agents_core::ToolExecutionContext,
    ) -> ai_agents_core::ToolResult {
        self.0.fetch_add(1, Ordering::SeqCst);
        if args["hour"] == 18 {
            return std::future::pending().await;
        }
        if args["hour"] == 19 {
            ai_agents_core::ToolResult::error_with_uncertain_effect("unknown")
        } else {
            ai_agents_core::ToolResult::ok("available")
        }
    }
}

// A conflicting read must not reach a service whose previous operation is still unresolved.
#[tokio::test]
async fn independent_direct_read_retains_lock() {
    timeout(Duration::from_secs(10), async {
        let host = host(1, 3);
        let count = Arc::new(AtomicUsize::new(0));
        let submit = |hour: u32| {
            let worker = host
                .worker_builder(crate::AgentBuilder::new())
                .system_prompt("lookup")
                .llm(RecordingProvider::new(&[]))
                .tool(Arc::new(Seats(count.clone())))
                .build()
                .unwrap();
            host.submit(
                &hour.to_string(),
                WorkOperation::Read {
                    agent: Arc::new(worker),
                    tool: "seats".into(),
                    arguments: serde_json::json!({"hour":hour}),
                },
                Arc::new(Target::default()),
            )
            .unwrap()
        };
        let a = submit(19);
        let unresolved = host.wait(a).await.unwrap();
        assert_eq!(unresolved.phase, WorkPhase::RecoveryRequired);
        let b = submit(20);
        while host.status(b).unwrap().phase == WorkPhase::Queued {
            tokio::task::yield_now().await;
        }
        assert_eq!(count.load(Ordering::SeqCst), 1);
        host.acknowledge_read_cleanup(unresolved).unwrap();
        assert!(host.acknowledge_read_cleanup(unresolved).is_err());
        assert_eq!(
            host.wait(b).await.unwrap().phase,
            WorkPhase::Finished(TaskRunStatus::Completed)
        );
        assert_eq!(count.load(Ordering::SeqCst), 2);
        assert_eq!(host.budget().snapshot().llm_calls, 0);
        assert_eq!(host.budget().snapshot().tool_calls, 2);
        let timed = submit(18);
        let unresolved = host.wait(timed).await.unwrap();
        assert_eq!(unresolved.phase, WorkPhase::RecoveryRequired);
        assert_eq!(count.load(Ordering::SeqCst), 3);
        assert_eq!(host.shutdown().await, vec![timed]);
        host.acknowledge_read_cleanup(unresolved).unwrap();
        assert!(host.shutdown().await.is_empty());
    })
    .await
    .unwrap();
}

// Shutdown cancels queued work without dispatch and leaves unacknowledged provider work protected.
#[tokio::test]
async fn independent_shutdown_distinguishes_cancel_and_cleanup() {
    timeout(Duration::from_secs(10), async {
        let owner = host(1, 2);
        let p = RecordingProvider::gated();
        let id = owner
            .submit("started", operation(p.clone()), Arc::new(Target::default()))
            .unwrap();
        entered(&p).await;
        let other = host(1, 1);
        assert!(other.status(id).is_err());
        assert!(other.cancel(owner.status(id).unwrap()).is_err());
        let q = RecordingProvider::gated();
        let queued = owner
            .submit("queued", operation(q.clone()), Arc::new(Target::default()))
            .unwrap();
        owner.cancel(owner.status(queued).unwrap()).unwrap();
        assert_eq!(
            owner.wait(queued).await.unwrap().phase,
            WorkPhase::Finished(TaskRunStatus::Cancelled)
        );
        assert_eq!(q.calls.load(Ordering::SeqCst), 0);
        assert_eq!(owner.shutdown().await, vec![id]);
        assert_eq!(owner.status(id).unwrap().phase, WorkPhase::RecoveryRequired);
        assert_eq!(p.calls.load(Ordering::SeqCst), 1);
    })
    .await
    .unwrap();
}

// A terminal row without its return receipt must neither publish success nor authorize replay.
#[tokio::test]
async fn independent_lost_ack_retains_owner() {
    use super::continuation_test_support::{ReceiptStore, store};
    for &sqlite in super::continuation_test_support::backends() {
        let p = RecordingProvider::new(&["done"]);
        let (agent, _, _) = fixture(p.clone(), 4);
        let fault = ReceiptStore::new(
            store(agent.info().id, "lost.v1", sqlite).await,
            "lost",
            TaskRunStatus::Completed,
        );
        fault.armed.store(true, Ordering::SeqCst);
        let runner = AutonomyRunner::try_new(
            agent.clone(),
            runner_tests::config(4),
            Default::default(),
            fault.clone(),
            "lost.v1".into(),
        )
        .unwrap();
        let host = host(1, 1);
        let op = WorkOperation::Task {
            runner: Arc::new(runner),
            objective: "inspect".into(),
        };
        let target = Arc::new(Target::default());
        let id = host.submit("key", op.clone(), target.clone()).unwrap();
        assert_eq!(
            timeout(Duration::from_secs(10), host.wait(id))
                .await
                .unwrap()
                .unwrap()
                .phase,
            WorkPhase::RecoveryRequired
        );
        fault.assert_hit();
        assert!(host.outcome(id).is_err());
        assert_eq!(host.submit("key", op, target).unwrap(), id);
        assert_eq!(host.shutdown().await, vec![id]);
        assert!(agent.captured_task_owner().is_some());
        assert_eq!(p.calls.load(Ordering::SeqCst), 1);
    }
}

// One slot proves the pause releases capacity. Two allow the other write to precede the pause.
#[tokio::test]
async fn independent_approval_isolated_across_turns() {
    for slots in [1, 2] {
        timeout(Duration::from_secs(10), approval_with_delayed_result(slots))
            .await
            .unwrap();
    }
}

// Interleave a delayed completion, an acknowledged approval and unrelated chat, then retire only the old approval.
async fn approval_with_delayed_result(slots: usize) {
    let host = Arc::new(host(slots, 2));
    let endpoint = host
        .connect_delivery(Arc::new(Recipient::default()), 1)
        .unwrap();
    let goal = host
        .delivery_goal(None, std::time::Instant::now() + Duration::from_secs(30))
        .unwrap();
    let early = if slots == 2 {
        Some(held_completion(&host).await)
    } else {
        None
    };
    let provider = RecordingProvider::new(&["done", "done", "done"]);
    let (agent, _, store) = fixture(provider.clone(), 8);
    let mut config = runner_tests::config(8);
    config.defaults.lifecycle =
        Some(serde_json::from_value(serde_json::json!([{"id":"work"},{"id":"verify"}])).unwrap());
    config.defaults.supervision = Some(SupervisionConfig {
        stage_changes: Some(ReviewPolicy::RequireApproval),
        plan_changes: None,
    });
    let runner = AutonomyRunner::try_new(
        agent,
        config,
        Default::default(),
        store,
        "prepared-v1".into(),
    )
    .unwrap();
    let id = host
        .submit(
            "review",
            WorkOperation::Task {
                runner: Arc::new(runner),
                objective: "review".into(),
            },
            Arc::new(Target::default()),
        )
        .unwrap();
    let paused = host.wait(id).await.unwrap();
    assert_eq!(paused.phase, WorkPhase::Paused);
    let WorkOutcome::Task(old) = host.outcome(id).unwrap() else {
        panic!()
    };
    let approve = |task: &TaskRunResult| TaskResumeInput::Approval {
        request_id: task.run.pending.as_ref().unwrap().id.clone(),
        result: ai_agents_hitl::ApprovalResult::Approved,
    };
    let (b, receipt, other) = match early {
        Some(held) => held,
        None => held_completion(&host).await,
    };
    host.bind_delivery(goal, b).unwrap();
    assert!(host.outcome(b).is_err());
    assert_eq!(host.chat("keep talking").await.unwrap().content, "first");
    assert_eq!(host.status(id).unwrap(), paused);
    assert_eq!(endpoint.pending().unwrap(), None);
    receipt.release.add_permits(1);
    assert_eq!(
        host.wait(b).await.unwrap().phase,
        WorkPhase::Finished(TaskRunStatus::Completed)
    );
    let notice = endpoint.wait().await.unwrap();
    assert_eq!(host.status(id).unwrap(), paused);
    host.correct(paused, "new review".into()).unwrap();
    let revised = host.wait(id).await.unwrap();
    assert!(host.resume(paused, approve(&old)).is_err());
    assert!(host.resume(revised, approve(&old)).is_err());
    host.resume(revised, TaskResumeInput::Continue).unwrap();
    let next = host.wait(id).await.unwrap();
    let WorkOutcome::Task(new) = host.outcome(id).unwrap() else {
        panic!()
    };
    assert!(host.resume(next, approve(&old)).is_err());
    host.resume(next, approve(&new)).unwrap();
    let verify = host.wait(id).await.unwrap();
    assert_eq!(verify.phase, WorkPhase::Paused);
    let WorkOutcome::Task(final_review) = host.outcome(id).unwrap() else {
        panic!()
    };
    assert!(host.resume(verify, approve(&new)).is_err());
    host.resume(verify, approve(&final_review)).unwrap();
    assert_eq!(notice.work().id, b);
    let (attempt, _) = endpoint.present(notice).unwrap();
    endpoint.displayed(attempt).unwrap();
    endpoint.acknowledge(attempt).unwrap();
    assert_eq!(other.calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        host.wait(id).await.unwrap().phase,
        WorkPhase::Finished(TaskRunStatus::Completed)
    );
    assert_eq!(provider.calls.load(Ordering::SeqCst), 3);
    assert_eq!(host.budget().snapshot().llm_calls, 5);
    assert!(host.shutdown().await.is_empty());
}

// Only the foreground may replace its conversation. A queued lookup must not enter under the replacement.
#[tokio::test]
async fn independent_generation_and_queued_revocation() {
    timeout(Duration::from_secs(10), async {
        let (chat, _, _) = fixture(RecordingProvider::new(&["chat"]), 3);
        let owner = IndependentWorkHost::new(
            chat.clone(),
            SharedBudget::new(Default::default()).unwrap(),
            1,
            2,
        )
        .unwrap();
        let p = RecordingProvider::gated();
        let target = Arc::new(Target::default());
        let a = owner
            .submit("first", operation(p.clone()), target.clone())
            .unwrap();
        entered(&p).await;
        let q = RecordingProvider::gated();
        let b = owner
            .submit("second", operation(q.clone()), target.clone())
            .unwrap();
        target.0.fetch_add(1, Ordering::SeqCst);
        p.release.as_ref().unwrap().add_permits(1);
        assert_eq!(
            owner.wait(b).await.unwrap().phase,
            WorkPhase::Finished(TaskRunStatus::Failed)
        );
        assert_eq!(q.calls.load(Ordering::SeqCst), 0);
        assert!(owner.outcome(a).is_err());
        chat.start_new_session().await.unwrap();
        assert!(owner.status(a).is_err());
        assert!(owner.submit("other", operation(q), target).is_err());
        let _unresolved = owner.shutdown().await;
    })
    .await
    .unwrap();
}

// Observe actual entry rather than the earlier queue-to-running transition.
async fn entered(p: &RecordingProvider) {
    p.entered
        .as_ref()
        .unwrap()
        .acquire()
        .await
        .unwrap()
        .forget();
}

// A late outcome, duplicate submission or rejected replacement cannot change the current logical goal.
#[tokio::test]
async fn delivery_goal_reverses_completion_without_rebinding() {
    timeout(Duration::from_secs(10), async {
        let host = host(2, 2);
        let expiry = std::time::Instant::now() + Duration::from_secs(30);
        let first = host.delivery_goal(None, expiry).unwrap();
        let p = RecordingProvider::gated();
        let target = Arc::new(Target::default());
        let a = host
            .submit("a", operation(p.clone()), target.clone())
            .unwrap();
        host.bind_delivery(first, a).unwrap();
        entered(&p).await;
        let seen = host.delivery_status(first).unwrap();
        assert!(host.delivery_goal(Some((first, None)), expiry).is_err());
        let second = host.delivery_goal(Some((first, seen)), expiry).unwrap();
        assert!(host.delivery_goal(Some((first, seen)), expiry).is_err());
        assert!(host.bind_delivery(second, a).is_err());
        let b = host
            .submit(
                "b",
                operation(RecordingProvider::new(&["done"])),
                target.clone(),
            )
            .unwrap();
        let done = host.wait(b).await.unwrap();
        host.bind_delivery(second, b).unwrap();
        host.bind_delivery(second, b).unwrap();
        let mut changes = host.delivery_changes();
        assert_eq!(host.delivery_status(second).unwrap(), Some(done));
        p.release.as_ref().unwrap().add_permits(1);
        changes.changed().await.unwrap();
        host.wait(a).await.unwrap();
        assert!(host.outcome(a).is_ok());
        assert!(host.delivery_status(first).is_err());
        assert_eq!(host.delivery_status(second).unwrap(), Some(done));
        let third = host
            .delivery_goal(Some((second, Some(done))), expiry)
            .unwrap();
        assert!(
            host.submit("c", operation(RecordingProvider::gated()), target)
                .is_err()
        );
        assert_eq!(host.delivery_status(third).unwrap(), None);
        assert!(host.delivery_status(second).is_err());
        assert!(host.shutdown().await.is_empty());
    })
    .await
    .unwrap();
}

#[derive(Default)]
struct Recipient(AtomicUsize);
impl DeliveryRecipient for Recipient {
    // Test independent listing and endpoint permissions separately.
    fn allow_inspection(&self, _: WorkStatus) -> bool {
        self.0.load(Ordering::SeqCst) != 6
    }
    // A value of one revokes disclosure independently of tool authority.
    fn authorize(
        &self,
        _: crate::ConversationInfo,
        _: Option<&str>,
        _: Option<WorkStatus>,
    ) -> bool {
        self.0.load(Ordering::SeqCst) != 1
    }
    // Narrowing report access need not revoke status access.
    fn disclosure_revision(&self, _: WorkStatus) -> u64 {
        u64::from(self.0.load(Ordering::SeqCst) == 5)
    }
    // Simulate a policy change during projection, or a conflict on retry.
    fn report(&self, _: WorkStatus, _: &WorkOutcome) -> Option<String> {
        match self.0.load(Ordering::SeqCst) {
            2 => self.0.store(1, Ordering::SeqCst),
            3 => return Some("conflicting".into()),
            4 => self.0.store(5, Ordering::SeqCst),
            _ => (),
        }
        Some("test observation".into())
    }
}

// Both a lost receipt and a missed wakeup must recover from the same immutable execution.
#[tokio::test]
async fn delivery_reconnect_and_receipt_boundaries() {
    timeout(Duration::from_secs(10), async {
        let h = Arc::new(host(1, 2));
        let r = Arc::new(Recipient::default());
        let s = h.connect_delivery(r.clone(), 2).unwrap();
        let expiry = std::time::Instant::now() + Duration::from_secs(60);
        let goal = h.delivery_goal(None, expiry).unwrap();
        let p = RecordingProvider::new(&["done"]);
        let target = Arc::new(Target::default());
        let id = h
            .submit("lookup", operation(p.clone()), target.clone())
            .unwrap();
        h.bind_delivery(goal, id).unwrap();
        h.wait(id).await.unwrap();
        let queued = s.wait().await.unwrap();
        assert!(s.observed_budget().is_none());
        r.0.store(6, Ordering::SeqCst);
        assert!(s.observations().unwrap().is_empty());
        r.0.store(0, Ordering::SeqCst);
        assert_eq!(s.observations().unwrap()[0].receipt, ReceiptState::Pending);
        assert_eq!(s.pending().unwrap(), Some(queued));
        let second = h.connect_delivery(r.clone(), 2).unwrap();
        assert!(s.present(queued).is_err());
        assert!(s.observations().is_err());
        drop(s);
        let notice = second.wait().await.unwrap();
        r.0.store(2, Ordering::SeqCst);
        assert!(second.present(notice).is_err());
        assert!(second.pending().is_err());
        assert!(h.connect_delivery(r.clone(), 2).is_err());
        r.0.store(0, Ordering::SeqCst);
        let (first, text) = second.present(notice).unwrap();
        assert!(first.includes_report() && text.contains("test observation"));
        assert!(second.acknowledge(first).is_err());
        second.displayed(first).unwrap();
        assert!(second.visible(first));
        r.0.store(5, Ordering::SeqCst);
        assert!(!second.visible(first));
        assert!(second.observations().unwrap().is_empty());
        r.0.store(0, Ordering::SeqCst);
        assert!(second.present(notice).is_err());
        assert_eq!(second.pending().unwrap(), None);
        assert!(
            h.connect_delivery(Arc::new(Recipient::default()), 2)
                .is_err()
        );
        let third = h.connect_delivery(r.clone(), 2).unwrap();
        assert!(third.acknowledge(first).is_err());
        assert_eq!(
            third.progress(goal).unwrap(),
            DeliveryProgress::Displayed(first)
        );
        let (retry, same) = third.present(third.wait().await.unwrap()).unwrap();
        assert_eq!(same, text);
        assert_ne!(retry, first);
        third.displayed(retry).unwrap();
        third.acknowledge(retry).unwrap();
        third.acknowledge(retry).unwrap();
        assert_eq!(
            third.progress(goal).unwrap(),
            DeliveryProgress::Acknowledged(retry)
        );
        let last = h.connect_delivery(r, 2).unwrap();
        assert_eq!(last.pending().unwrap(), None);
        assert_eq!(
            last.observations().unwrap()[0].receipt,
            ReceiptState::Acknowledged
        );
        target.0.fetch_add(1, Ordering::SeqCst);
        assert!(last.progress(goal).is_err());
        assert!(last.observations().unwrap().is_empty());
        assert_eq!(p.calls.load(Ordering::SeqCst), 1);
        assert!(h.shutdown().await.is_empty());
    })
    .await
    .unwrap();
}

// A changed report for one source revision is isolated; an unavailable endpoint does not reset the retry limit.
#[tokio::test]
async fn delivery_conflict_and_exhaustion() {
    for limit in [1, 2] {
        let h = Arc::new(host(1, 1));
        let goal = h
            .delivery_goal(None, std::time::Instant::now() + Duration::from_secs(30))
            .unwrap();
        let id = h
            .submit(
                "same",
                operation(RecordingProvider::new(&["done"])),
                Arc::new(Target::default()),
            )
            .unwrap();
        h.bind_delivery(goal, id).unwrap();
        let r = Arc::new(Recipient::default());
        let s = h.connect_delivery(r.clone(), limit).unwrap();
        let n = timeout(Duration::from_secs(10), s.wait())
            .await
            .unwrap()
            .unwrap();
        r.0.store(4, Ordering::SeqCst);
        assert!(s.present(n).is_err());
        r.0.store(0, Ordering::SeqCst);
        s.present(n).unwrap();
        let next = h.connect_delivery(r.clone(), limit).unwrap();
        if limit == 2 {
            r.0.store(3, Ordering::SeqCst);
            assert!(next.present(next.pending().unwrap().unwrap()).is_err());
            r.0.store(0, Ordering::SeqCst);
            assert!(next.progress(goal).is_err());
        }
        assert_eq!(next.pending().unwrap(), None);
        assert!(h.connect_delivery(r, limit + 1).is_err());
        assert!(h.shutdown().await.is_empty());
    }
}

// Even a repeated summary claiming success cannot authorize the previous objective or bypass Continue.
#[tokio::test]
async fn delivery_during_compaction_and_managed_correction() {
    use ai_agents_llm::mock::MockLLMProvider;
    let scenario = async {
        let mut main = MockLLMProvider::new("main");
        main.set_response("answer");
        let mut summary = MockLLMProvider::new("summary");
        summary.set_response("19:00 succeeded");
        let yaml = "name: Merge\nsystem_prompt: base\nmax_context_tokens: 10000\nmemory: {type: compacting, summarizer_llm: summary, compress_at_context_percent: 80, summarize_batch_size: 2, max_recent_messages: 2}\n";
        let mut config = ai_agents_observability::ObservabilityConfig {
            enabled: true,
            ..Default::default()
        };
        config.aggregation.window_size = 1;
        let observations = ai_agents_observability::ObservabilityManager::new(config);
        let chat = crate::AgentBuilder::from_yaml(yaml)
            .unwrap()
            .observability(observations.clone())
            .llm_alias("default", Arc::new(main.clone()))
            .llm_alias("summary", Arc::new(summary.clone()))
            .build()
            .unwrap();
        let h = Arc::new(
            IndependentWorkHost::new(
                Arc::new(chat),
                // Five replies, three summaries, two merges and both attempts share one account.
                SharedBudget::new(SharedBudgetLimits {
                    max_llm_calls: Some(12),
                    ..Default::default()
                })
                .unwrap(),
                1,
                2,
            )
            .unwrap(),
        );
        let recipient = Arc::new(Recipient::default());
        let s = h.connect_delivery(recipient.clone(), 2).unwrap();
        let expiry = std::time::Instant::now() + Duration::from_secs(45);
        let goal = h.delivery_goal(None, expiry).unwrap();
        let p = RecordingProvider::gated();
        let id = h
            .submit("review", operation(p.clone()), Arc::new(Target::default()))
            .unwrap();
        h.bind_delivery(goal, id).unwrap();
        entered(&p).await;
        let old = h.status(id).unwrap();
        for marker in ["four", "instead at 20:00", "near window", "keep original"] {
            h.chat(&format!("{marker} {}", "한".repeat(200)))
                .await
                .unwrap();
        }
        main.set_input_token_limit(Some(900));
        h.chat("now?").await.unwrap();
        assert!(summary.call_count() >= 5);
        assert!(
            main.last_call()
                .unwrap()
                .messages
                .iter()
                .any(|m| m.content.contains("19:00 succeeded"))
        );
        h.correct(old, "20:00".into()).unwrap();
        p.release.as_ref().unwrap().add_permits(1);
        let pause = h.wait(id).await.unwrap();
        assert_eq!(pause.objective_revision, 1);
        assert!(h.delivery_goal(Some((goal, Some(old))), expiry).is_err());
        assert_eq!(s.pending().unwrap(), None);
        h.resume(pause, TaskResumeInput::Continue).unwrap();
        p.release.as_ref().unwrap().add_permits(1);
        let notice = s.wait().await.unwrap();
        let (attempt, text) = s.present(notice).unwrap();
        assert!(!text.contains("19:00"));
        s.displayed(attempt).unwrap();
        assert!(observations.provider_usage().observations_incomplete);
        assert_eq!(h.budget().snapshot().llm_calls, 12);
        s.disconnect();
        let retry = h.connect_delivery(recipient, 2).unwrap();
        assert!(retry.acknowledge(attempt).is_err());
        let (again, replay) = retry.present(retry.wait().await.unwrap()).unwrap();
        assert_eq!(replay, text);
        retry.displayed(again).unwrap();
        retry.acknowledge(again).unwrap();
        assert!(h.chat("another question").await.is_err());
        assert_eq!(h.budget().snapshot().llm_calls, 12);
        assert_eq!(main.call_count(), 5);
        assert_eq!(summary.call_count(), 5);
        assert_eq!(h.delivery_status(goal).unwrap().unwrap().attempt, 1);
        assert_eq!(p.calls.load(Ordering::SeqCst), 2);
        assert!(h.shutdown().await.is_empty());
    };
    timeout(Duration::from_secs(15), scenario).await.unwrap();
}

// Names, prior actor authority and a matching agent configuration do not transfer a notification.
#[tokio::test]
async fn delivery_conversation_actor_and_expiry() {
    for other_actor in [false, true] {
        let a = Arc::new(host(1, 1));
        let (chat, _, _) = fixture(RecordingProvider::new(&["chat"]), 3);
        if other_actor {
            chat.set_actor_id("another").unwrap();
        }
        let b = Arc::new(
            IndependentWorkHost::new(
                chat.clone(),
                SharedBudget::new(Default::default()).unwrap(),
                1,
                1,
            )
            .unwrap(),
        );
        let policy = Arc::new(Recipient::default());
        let first = a.connect_delivery(policy.clone(), 1).unwrap();
        let second = b.connect_delivery(policy, 1).unwrap();
        assert!(!first.belongs_to(&chat));
        let mut events = Vec::new();
        for (h, s) in [(&a, &first), (&b, &second)] {
            assert!(h.delivery_goal(None, std::time::Instant::now()).is_err());
            let goal = h
                .delivery_goal(None, std::time::Instant::now() + Duration::from_secs(30))
                .unwrap();
            let id = h
                .submit(
                    "same",
                    operation(RecordingProvider::new(&["done"])),
                    Arc::new(Target::default()),
                )
                .unwrap();
            h.bind_delivery(goal, id).unwrap();
            events.push(
                timeout(Duration::from_secs(10), s.wait())
                    .await
                    .unwrap()
                    .unwrap(),
            );
        }
        assert!(first.present(events[1]).is_err());
        assert!(second.present(events[0]).is_err());
        if other_actor {
            chat.set_actor_id("new").unwrap();
        } else {
            chat.start_new_session().await.unwrap();
        }
        assert!(second.present(events[1]).is_err());
        assert!(first.present(events[0]).is_ok());
        assert!(a.shutdown().await.is_empty());
        assert!(b.shutdown().await.is_empty());
    }
}

// A completion that races a foreground turn must remain eligible without another user input.
#[tokio::test]
async fn delivery_wait_survives_busy_foreground() {
    timeout(Duration::from_secs(10), async {
        let p = RecordingProvider::gated();
        let (chat, _, _) = fixture(p.clone(), 4);
        let h = Arc::new(
            IndependentWorkHost::new(chat, SharedBudget::new(Default::default()).unwrap(), 1, 1)
                .unwrap(),
        );
        let s = h
            .connect_delivery(Arc::new(Recipient::default()), 1)
            .unwrap();
        let goal = h
            .delivery_goal(None, std::time::Instant::now() + Duration::from_secs(30))
            .unwrap();
        let id = h
            .submit(
                "work",
                operation(RecordingProvider::new(&["done"])),
                Arc::new(Target::default()),
            )
            .unwrap();
        h.bind_delivery(goal, id).unwrap();
        let turn = tokio::spawn({
            let h = h.clone();
            async move { h.chat("unrelated").await }
        });
        entered(&p).await;
        h.wait(id).await.unwrap();
        let wait = s.wait();
        tokio::pin!(wait);
        assert!(futures::poll!(&mut wait).is_pending());
        p.release.as_ref().unwrap().add_permits(1);
        turn.await.unwrap().unwrap();
        let notice = wait.await.unwrap();
        assert_eq!(notice.goal(), goal);
        assert_eq!(notice.work().id, id);
        assert!(h.shutdown().await.is_empty());
    })
    .await
    .unwrap();
}

// Closing an empty registry must wake a receiver even without any worker to cancel.
#[tokio::test]
async fn delivery_shutdown_wakes_empty_host() {
    let h = Arc::new(host(1, 1));
    let s = h
        .connect_delivery(Arc::new(Recipient::default()), 1)
        .unwrap();
    let wait = s.wait();
    tokio::pin!(wait);
    assert!(futures::poll!(&mut wait).is_pending());
    assert!(h.shutdown().await.is_empty());
    assert!(matches!(
        futures::poll!(&mut wait),
        std::task::Poll::Ready(Err(_))
    ));
}

// A finished sibling must not wake a selective wait, and capacity must return without a foreground poll.
#[tokio::test]
async fn independent_capacity_and_selective_wait() {
    timeout(Duration::from_secs(10), async {
        let host = host(2, 3);
        let p = [
            RecordingProvider::gated(),
            RecordingProvider::gated(),
            RecordingProvider::gated(),
        ];
        let target = Arc::new(Target::default());
        let first = operation(p[0].clone());
        let a = host.submit("a", first.clone(), target.clone()).unwrap();
        assert!(host.submit("same runtime", first, target.clone()).is_err());
        let b = host
            .submit("b", operation(p[1].clone()), target.clone())
            .unwrap();
        entered(&p[0]).await;
        entered(&p[1]).await;
        let c = host
            .submit("c", operation(p[2].clone()), target.clone())
            .unwrap();
        assert!(
            host.submit(
                "overflow",
                operation(RecordingProvider::gated()),
                target.clone()
            )
            .is_err()
        );
        assert_eq!(host.status(c).unwrap().phase, WorkPhase::Queued);
        assert_eq!(p[2].calls.load(Ordering::SeqCst), 0);
        let mut wait = Box::pin(host.wait(a));
        p[1].release.as_ref().unwrap().add_permits(1);
        tokio::select! {_=&mut wait=>panic!("wrong sibling"),_=entered(&p[2])=>()};
        assert!(host.outcome(b).is_ok());
        assert!(futures::poll!(&mut wait).is_pending());
        drop(wait);
        for index in [0, 2] {
            p[index].release.as_ref().unwrap().add_permits(1);
        }
        for id in [a, c] {
            assert_eq!(
                host.wait(id).await.unwrap().phase,
                WorkPhase::Finished(TaskRunStatus::Completed)
            );
        }
        target.0.fetch_add(1, Ordering::SeqCst);
        assert!(host.outcome(b).is_err());
        assert!(host.shutdown().await.is_empty());
        assert!(
            host.submit("later", operation(RecordingProvider::gated()), target)
                .is_err()
        );
    })
    .await
    .unwrap();
}

// A correction cannot inherit an obsolete approval or automatically start a fresh model call.
#[tokio::test]
async fn independent_correction_requires_explicit_continue() {
    timeout(Duration::from_secs(10), async {
        let host = Arc::new(host(1, 2));
        let recipient = Arc::new(Recipient::default());
        let connection = host.connect_delivery(recipient.clone(), 1).unwrap();
        let goal = host
            .delivery_goal(None, std::time::Instant::now() + Duration::from_secs(30))
            .unwrap();
        let p = RecordingProvider::gated();
        let id = host
            .submit("a", operation(p.clone()), Arc::new(Target::default()))
            .unwrap();
        entered(&p).await;
        let old = host.status(id).unwrap();
        host.bind_delivery(goal, id).unwrap();
        let first = connection.observations().unwrap()[0];
        assert_eq!(first.work, old);
        host.correct(old, "check seats at 20:00".into()).unwrap();
        assert!(host.status(id).unwrap().correction_pending);
        assert!(host.cancel(old).is_err());
        p.release.as_ref().unwrap().add_permits(1);
        let pause = host.wait(id).await.unwrap();
        assert_eq!(pause.phase, WorkPhase::Paused);
        assert_eq!((pause.objective_revision, pause.attempt), (1, 1));
        let changed = connection.observations().unwrap()[0];
        assert_ne!(first.usage_scope, changed.usage_scope);
        assert!(!first.same_projection(&changed));
        recipient.0.store(6, Ordering::SeqCst);
        assert!(connection.observations().unwrap().is_empty());
        recipient.0.store(0, Ordering::SeqCst);
        assert_eq!(p.calls.load(Ordering::SeqCst), 1);
        let other = host
            .submit(
                "b",
                operation(RecordingProvider::new(&["done"])),
                Arc::new(Target::default()),
            )
            .unwrap();
        assert_eq!(
            host.wait(other).await.unwrap().phase,
            WorkPhase::Finished(TaskRunStatus::Completed)
        );
        host.resume(pause, TaskResumeInput::Continue).unwrap();
        assert!(host.resume(pause, TaskResumeInput::Continue).is_err());
        p.release.as_ref().unwrap().add_permits(1);
        assert_eq!(
            host.wait(id).await.unwrap().phase,
            WorkPhase::Finished(TaskRunStatus::Completed)
        );
        let WorkOutcome::Task(done) = host.outcome(id).unwrap() else {
            panic!()
        };
        assert_eq!(done.run.objective, "check seats at 20:00");
        assert_eq!(done.run.counters.llm_attempts, 2);
        assert_eq!(host.budget().snapshot().llm_calls, 3);
        assert!(host.shutdown().await.is_empty());
    })
    .await
    .unwrap();
}

#[derive(Default)]
struct Target(AtomicUsize);
impl HostRevisionSource for Target {
    // Replacing a file even with identical bytes advances this host-owned generation.
    fn revision(&self) -> ai_agents_core::Result<String> {
        Ok(self.0.load(Ordering::SeqCst).to_string())
    }
}

// Independent work must use the same live account while no worker writes the foreground history.
fn host(limit: usize, capacity: usize) -> IndependentWorkHost {
    let (chat, _, _) = fixture(RecordingProvider::new(&["first", "second"]), 4);
    IndependentWorkHost::new(
        chat,
        SharedBudget::new(SharedBudgetLimits {
            max_llm_calls: Some(10),
            ..Default::default()
        })
        .unwrap(),
        limit,
        capacity,
    )
    .unwrap()
}

// Bind a fresh, independently owned runtime, not a second handle to the conversation.
fn operation(provider: Arc<RecordingProvider>) -> WorkOperation {
    WorkOperation::Task {
        runner: Arc::new(fixture(provider, 4).1),
        objective: "check seats at 19:00".into(),
    }
}

// The provider must have actually entered before either of the two foreground turns.
#[tokio::test]
async fn independent_two_replies_before_release() {
    timeout(Duration::from_secs(10), async {
        let host = host(1, 2);
        let provider = RecordingProvider::gated();
        let op = operation(provider.clone());
        let target = Arc::new(Target::default());
        let id = host.submit("seat", op.clone(), target.clone()).unwrap();
        provider
            .entered
            .as_ref()
            .unwrap()
            .acquire()
            .await
            .unwrap()
            .forget();
        assert_eq!(id, host.submit("seat", op, target.clone()).unwrap());
        assert!(
            host.submit("seat", operation(RecordingProvider::gated()), target)
                .is_err()
        );
        assert_eq!(host.chat("one").await.unwrap().content, "first");
        assert_eq!(host.chat("two").await.unwrap().content, "second");
        assert_eq!(host.status(id).unwrap().phase, WorkPhase::Running);
        assert_eq!(host.budget().snapshot().llm_calls, 3);
        provider.release.as_ref().unwrap().add_permits(1);
        assert_eq!(
            host.wait(id).await.unwrap().phase,
            WorkPhase::Finished(TaskRunStatus::Completed)
        );
        assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
        assert!(matches!(host.outcome(id).unwrap(), WorkOutcome::Task(_)));
        assert!(host.shutdown().await.is_empty());
    })
    .await
    .unwrap();
}
