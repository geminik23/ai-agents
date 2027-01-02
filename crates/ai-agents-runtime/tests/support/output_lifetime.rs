//! Pause a real catalog lookup before approval or after execution but before provider admission.
use super::*;
use ai_agents_core::{AgentError, Result};
use ai_agents_hitl::ApprovalResult;
use ai_agents_runtime::{RuntimeAgent, autonomy::*, spec::AgentSpec};
use std::time::Duration;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Wait {
    Producer,
    Reader,
    Delivery,
}

struct Paused {
    runner: AutonomyRunner,
    store: Arc<ScopedTaskRunStore>,
    host: OutputHost,
    model: Arc<Model>,
    producer: Arc<Documents>,
    run: TaskRun,
}

impl Paused {
    async fn start(wait: Wait, ttl: u64, replay: bool) -> Self {
        let mut yaml = YAML.replace(
            "enabled: true",
            &format!("enabled: true, storage: {{ttl_seconds: {ttl}}}"),
        );
        if wait != Wait::Delivery {
            let tool = if wait == Wait::Producer {
                "documents"
            } else {
                "search_output"
            };
            yaml.push_str(&format!(
                "hitl:\n  tools:\n    {tool}: {{require_approval: true}}\n"
            ));
        }
        let host = OutputHost::memory("default", ["documents"]);
        let model = Arc::new(Model {
            step: 0.into(),
            native: replay,
            replay,
            reference: Default::default(),
            revoke: None,
        });
        let producer = Arc::new(Documents(0.into()));
        let agent = Arc::new(
            AgentBuilder::from_yaml(&yaml)
                .unwrap()
                .llm(model.clone())
                .auto_configure_features()
                .unwrap()
                .tool(producer.clone())
                .tool_output_host(host.clone())
                .build()
                .unwrap(),
        );
        let key = "private-pause.v1";
        let store =
            Arc::new(ScopedTaskRunStore::in_memory(agent.info().id, None, key.into()).unwrap());
        let profile = serde_yaml::from_str("enabled: true\nmax_turns: 2\nmax_llm_calls: 2\nhitl: {on_approval_required: pause_run}\non_limit: {action: pause_run}\ncompletion: {response_contains: complete}\n").unwrap();
        let runner = AutonomyRunner::try_new(
            agent,
            profile,
            Default::default(),
            store.clone(),
            key.into(),
        )
        .unwrap();
        let run = runner.run("inspect", None).await.unwrap().run;
        assert_eq!(
            run.status,
            TaskRunStatus::Paused,
            "{wait:?}: {:?}",
            run.stop_reason
        );
        let pending = run.pending.as_ref().unwrap();
        assert!(matches!(
            (wait, pending.kind),
            (Wait::Delivery, TaskPendingKind::Limit)
                | (Wait::Producer | Wait::Reader, TaskPendingKind::Approval)
        ));
        assert_eq!(
            run.counters.tool_attempts,
            match wait {
                Wait::Producer => 0,
                Wait::Reader => 1,
                Wait::Delivery => 2,
            }
        );
        assert_eq!(
            model.step.load(Ordering::SeqCst),
            if wait == Wait::Producer { 1 } else { 2 }
        );
        assert_eq!(
            producer.0.load(Ordering::SeqCst),
            usize::from(wait != Wait::Producer)
        );
        if wait == Wait::Delivery {
            let reader = &run.evidence.tool_calls[1].record;
            assert!(reader.executed && reader.success && reader.canonical_id == "search_output");
        }
        if wait != Wait::Producer {
            assert!(host.used_bytes() > 0);
        }
        Self {
            runner,
            store,
            host,
            model,
            producer,
            run,
        }
    }

    async fn snapshot(&self) -> Value {
        let snapshot = self
            .store
            .load(&self.run.key.run_id)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(snapshot.status, TaskRunStatus::Paused);
        assert_eq!(snapshot.revision, self.run.revision);
        assert!(snapshot.owner_token.is_none());
        let data = snapshot.payload.to_string();
        for marker in ["needle", "private-answer", "middle-only", "opaque-fixture-"] {
            assert!(!data.contains(marker));
        }
        snapshot.payload
    }

    async fn cancel(self) {
        let cancelled = self
            .runner
            .cancel_paused(&self.run.key.run_id, self.run.revision)
            .await
            .unwrap()
            .run;
        assert_eq!(cancelled.status, TaskRunStatus::Cancelled);
        assert_eq!(
            cancelled.counters.tool_attempts,
            self.run.counters.tool_attempts
        );
        assert_eq!(
            cancelled.counters.llm_attempts,
            self.run.counters.llm_attempts
        );
        assert_eq!(self.model.step.load(Ordering::SeqCst), 2);
        assert_eq!(self.producer.0.load(Ordering::SeqCst), 1);
    }
}

// Capture-only host: proving a preclaim rejection must not require staging a replacement runtime.
struct CaptureHost(AtomicUsize);
#[async_trait]
impl TaskRestoreHost for CaptureHost {
    fn identity(&self) -> (String, u32) {
        ("catalog-fixture".into(), 1)
    }
    fn now(&self) -> Result<chrono::DateTime<chrono::Utc>> {
        Ok(chrono::Utc::now())
    }
    fn reconstruction_budget(&self) -> Duration {
        Duration::from_secs(5)
    }
    fn runtime_binding(
        &self,
        _: &RuntimeAgent,
        _: Option<&AgentSpec>,
    ) -> Result<TaskRestoreBinding> {
        Ok(TaskRestoreBinding {
            id: "catalog-fixture".into(),
            contract_version: 1,
            configuration: json!({"model":"catalog","producer":"documents"}),
            state: Value::Null,
        })
    }
    fn provider_binding(
        &self,
        providers: &ai_agents_llm::LLMRegistry,
    ) -> Result<TaskRestoreBinding> {
        Ok(TaskRestoreBinding {
            id: "catalog-provider".into(),
            contract_version: 1,
            configuration: json!({"aliases":providers.aliases(),"model":"catalog"}),
            state: Value::Null,
        })
    }
    fn validate_manifest(&self, manifest: &TaskRestoreManifest) -> Result<()> {
        assert_eq!(manifest.host, self.identity());
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
    async fn stage(&self, _: &TaskRestoreManifest) -> Result<TaskRestoreGraph> {
        panic!("capture cannot run restoration")
    }
}

// Even an ordinary approval cannot serialize a live shared account or consume the pending decision.
#[tokio::test]
async fn shared_budget_rejects_restart_without_consuming_approval() {
    let budget = ai_agents_runtime::SharedBudget::new(ai_agents_runtime::SharedBudgetLimits {
        max_llm_calls: Some(1),
        ..Default::default()
    })
    .unwrap();
    let f = budget
        .scope(Paused::start(Wait::Producer, 1800, false))
        .await;
    let host = CaptureHost(0.into());
    let before = f.snapshot().await;
    let error = f
        .runner
        .checkpoint_for_restore(&f.run.key.run_id, f.run.revision, &host)
        .await
        .unwrap_err();
    assert!(error.to_string().contains("shared budget"));
    assert_eq!(host.0.load(Ordering::SeqCst), 0);
    assert_eq!(before, f.snapshot().await);
    // This pause precedes the producer, unlike the reader/delivery fixtures.
    let cancelled = f
        .runner
        .cancel_paused(&f.run.key.run_id, f.run.revision)
        .await
        .unwrap()
        .run;
    assert_eq!(cancelled.status, TaskRunStatus::Cancelled);
    assert_eq!(
        (
            cancelled.counters.llm_attempts,
            cancelled.counters.tool_attempts
        ),
        (1, 0)
    );
    assert_eq!(f.model.step.load(Ordering::SeqCst), 1);
    assert_eq!(f.producer.0.load(Ordering::SeqCst), 0);
    assert_eq!(budget.snapshot().llm_calls, 1);
}

#[tokio::test]
async fn restart_refuses_private_waits_without_consuming_the_live_pause() {
    for (wait, replay) in [
        (Wait::Producer, false),
        (Wait::Reader, false),
        (Wait::Delivery, false),
        (Wait::Reader, true),
        (Wait::Delivery, true),
    ] {
        let f = Paused::start(wait, 1800, replay).await;
        let host = CaptureHost(0.into());
        let before = f.snapshot().await;
        let result = f
            .runner
            .checkpoint_for_restore(&f.run.key.run_id, f.run.revision, &host)
            .await;
        if wait == Wait::Producer {
            let prepared = result.unwrap().run;
            assert_eq!(prepared.status, TaskRunStatus::Paused);
            assert!(prepared.revision > f.run.revision && host.0.load(Ordering::SeqCst) > 0);
            assert_eq!(f.producer.0.load(Ordering::SeqCst), 0);
            f.runner
                .cancel_paused(&prepared.key.run_id, prepared.revision)
                .await
                .unwrap();
            continue;
        }
        let error = result.unwrap_err();
        assert!(
            matches!(&error,AgentError::Config(s) if s.contains("private output")),
            "{wait:?}: {error}"
        );
        assert_eq!(host.0.load(Ordering::SeqCst), 0);
        assert_eq!(before, f.snapshot().await);
        f.cancel().await;
    }
}

// A changed capacity ceiling cannot renew the prior output, even for a structurally valid continuation.
async fn expired_wait(wait: Wait, replay: bool) {
    let mut f = Paused::start(wait, 1, replay).await;
    let id = &f.run.key.run_id;
    let response = if wait == Wait::Delivery {
        let mut limits = f.run.limits.clone();
        limits.max_llm_calls = Some(4);
        f.run = f
            .runner
            .revise_limits_paused(id, f.run.revision, limits, "allow pending dispatch")
            .await
            .unwrap()
            .run;
        TaskResumeInput::Continue
    } else {
        let prompt = f
            .runner
            .task_interaction(id, f.run.revision)
            .await
            .unwrap()
            .unwrap();
        assert!(
            matches!(prompt.prompt,TaskHostPrompt::Approval{context,..} if context["query"]=="needle")
        );
        TaskResumeInput::Approval {
            request_id: prompt.request_id,
            result: ApprovalResult::Approved,
        }
    };
    let before = f.snapshot().await;
    tokio::time::timeout(Duration::from_secs(5), async {
        while f.host.used_bytes() != 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("TTL did not release the stored output");
    let id = &f.run.key.run_id;
    if wait == Wait::Reader {
        assert!(
            f.runner.task_interaction(id, f.run.revision).await.is_err(),
            "expired private review was still visible"
        );
    }
    let outcome = f.runner.resume(id, f.run.revision, response).await;
    assert!(
        matches!(
            outcome,
            Err(AgentError::TaskRunStorage(
                TaskRunStorageError::NotResumable
            ))
        ),
        "expired wait was not rejected before claim"
    );
    assert_eq!(before, f.snapshot().await);
    f.cancel().await;
}

#[tokio::test]
async fn expired_review_cannot_authorize_a_reader() {
    expired_wait(Wait::Reader, false).await;
}

#[tokio::test]
async fn expired_native_review_cannot_authorize_a_reader() {
    expired_wait(Wait::Reader, true).await;
}

#[tokio::test]
async fn expired_delivery_cannot_consume_the_capacity_pause() {
    expired_wait(Wait::Delivery, false).await;
}

#[tokio::test]
async fn expired_native_replay_cannot_consume_the_capacity_pause() {
    expired_wait(Wait::Delivery, true).await;
}
