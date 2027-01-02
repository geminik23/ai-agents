//! Ordinary host limits must follow the actual provider request across framework-owned task boundaries.
#![cfg(feature = "sqlite")]

use ai_agents_core::{
    AgentInfo, AgentStorage, ChatMessage, LLMChunk, LLMConfig, LLMError, LLMFeature, LLMProvider,
    LLMResponse, autonomy::InvocationAdmission,
};
use ai_agents_llm::{mock::MockLLMProvider, scope_invocation_admission};
use ai_agents_runtime::{Agent, AgentBuilder, RuntimeAgent, SharedBudget, SharedBudgetLimits};
use ai_agents_storage::SqliteStorage;
use async_trait::async_trait;
use parking_lot::Mutex;
use serde_json::Value;
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
};
use std::time::Duration;
use tokio::sync::Notify;

#[derive(Default)]
struct Host {
    limit: usize,
    attempts: AtomicUsize,
    priced: bool,
    denied: AtomicBool,
    expired: AtomicBool,
    pause_admission: bool,
    lose_settlement: bool,
    entered: Notify,
    release: Notify,
    unused: Mutex<Vec<String>>,
    costs: Mutex<Vec<ai_agents_core::autonomy::ProviderCostSettlement>>,
    settled: Mutex<Vec<String>>,
    abandoned: Mutex<Vec<String>>,
}

impl Host {
    fn limited(limit: usize) -> Arc<Self> {
        Arc::new(Self {
            limit,
            ..Default::default()
        })
    }
}

#[async_trait]
impl InvocationAdmission for Host {
    fn requires_priced_llm(&self) -> bool {
        self.priced
    }
    async fn admit_llm(&self) -> Result<String, LLMError> {
        let attempt = self.attempts.fetch_add(1, SeqCst);
        if attempt >= self.limit {
            self.denied.store(true, SeqCst);
            return Err(LLMError::Other("host limit".into()));
        }
        if self.pause_admission && attempt == 1 {
            self.entered.notify_one();
            self.release.notified().await;
        }
        Ok(attempt.to_string())
    }

    fn remaining_duration(&self) -> Option<Duration> {
        self.expired.load(SeqCst).then_some(Duration::ZERO)
    }

    async fn settle_priced_llm(
        &self,
        id: &str,
        result: Value,
        cost: Option<ai_agents_core::autonomy::ProviderCostSettlement>,
    ) -> Result<(), LLMError> {
        if let Some(cost) = cost {
            self.costs.lock().push(cost);
        }
        self.settle_llm(id, result).await
    }

    async fn settle_llm(&self, id: &str, result: Value) -> Result<(), LLMError> {
        if result["not_invoked"] == true {
            self.unused.lock().push(id.into());
        }
        if self.lose_settlement && id == "1" {
            self.entered.notify_one();
            self.release.notified().await;
            return Err(LLMError::Other("lost settlement".into()));
        }
        self.settled.lock().push(id.to_owned());
        Ok(())
    }

    fn abandon_llm(&self, id: &str) {
        self.abandoned.lock().push(id.to_owned());
    }

    fn execution_stopped(&self) -> bool {
        self.denied.load(SeqCst)
    }
}

fn model(name: &str, reply: &str) -> Arc<MockLLMProvider> {
    let mut model = MockLLMProvider::new(name);
    model.set_response(reply);
    Arc::new(model)
}

async fn notes(
    main: Arc<dyn LLMProvider>,
    helper: Arc<dyn LLMProvider>,
    mode: &str,
) -> RuntimeAgent {
    let yaml = format!(
        r#"
name: Notes
system_prompt: Record preferences
memory:
  facts: {{enabled: true, auto_extract: true, extractor_llm: auxiliary}}
runtime:
  optimization:
    enabled: true
    post_turn:
      facts: {{mode: {mode}}}
"#
    );
    let agent = AgentBuilder::from_yaml(&yaml)
        .unwrap()
        .llm(main)
        .llm_alias("auxiliary", helper)
        .storage(Arc::new(SqliteStorage::in_memory().await.unwrap()))
        .auto_configure_features()
        .unwrap()
        .build()
        .unwrap();
    agent.init_storage().await.unwrap();
    agent.set_actor_id("client").unwrap();
    agent
}

// Queueing work cannot replace the host account. A rejected optional tail leaves the user turn intact.
#[tokio::test]
async fn shared_budget_follows_ordinary_background_and_nested_scopes() {
    for limit in 1..=2 {
        let budget = SharedBudget::new(SharedBudgetLimits {
            max_llm_calls: Some(limit),
            ..Default::default()
        })
        .unwrap();
        let main = model("primary", "done");
        let helper = model("facts", "[]");
        let agent = notes(main.clone(), helper.clone(), "background").await;
        let drained = budget
            .scope(budget.scope(async {
                agent.chat("Remember").await.unwrap();
                agent.flush_background_tasks().await
            }))
            .await;
        assert_eq!(drained.is_err(), limit == 1);
        assert_eq!(main.call_count(), 1);
        assert_eq!(helper.call_count() as u64, limit - 1);
        assert_eq!(budget.snapshot().llm_calls, limit);
    }
}

// A refusal by either owner consumes neither the shared slot nor a provider entry.
#[tokio::test]
async fn shared_budget_releases_only_unused_slots_and_survives_new_conversations() {
    let budget = SharedBudget::new(SharedBudgetLimits {
        max_llm_calls: Some(1),
        ..Default::default()
    })
    .unwrap();
    let p = model("main", "answer");
    let agent = AgentBuilder::new()
        .system_prompt("test")
        .llm(p.clone())
        .build()
        .unwrap();
    let reject = Host::limited(0);
    assert!(
        budget
            .scope(scope_invocation_admission(reject, agent.chat("refused")))
            .await
            .is_err()
    );
    assert_eq!(budget.snapshot().llm_calls, 0);
    for policy in [
        SharedBudgetLimits {
            max_llm_calls: Some(0),
            ..Default::default()
        },
        SharedBudgetLimits {
            max_active_seconds: Some(0),
            ..Default::default()
        },
        SharedBudgetLimits {
            max_wall_seconds: Some(0),
            ..Default::default()
        },
    ] {
        let narrower = SharedBudget::new(policy).unwrap();
        assert!(
            budget
                .scope(narrower.scope(agent.chat("denied")))
                .await
                .is_err()
        );
        assert_eq!(budget.snapshot().llm_calls, 0);
    }
    assert_eq!(p.call_count(), 0);
    budget.scope(agent.chat("allowed")).await.unwrap();
    agent.start_new_session().await.unwrap();
    assert!(budget.scope(agent.chat("still exhausted")).await.is_err());
    assert_eq!(p.call_count(), 1);
    assert_eq!(budget.snapshot().llm_calls, 1);
}

#[tokio::test]
async fn ordinary_fact_limits_are_independent_of_scheduling_mode() {
    let mut mismatches = Vec::new();
    for cap in 0..=2 {
        for mode in ["inline_serial", "inline_parallel", "background"] {
            let host = Host::limited(cap);
            let main = model("main", "noted");
            let facts = model("facts", "[]");
            let agent = notes(main.clone(), facts.clone(), mode).await;
            let (chat, flush) = scope_invocation_admission(host.clone(), async {
                let chat = agent.chat("I prefer evening service").await;
                (chat, agent.flush_background_tasks().await)
            })
            .await;
            assert_eq!(chat.is_ok(), cap > 0);

            let actual = (
                flush.is_err(),
                main.call_count(),
                facts.call_count(),
                host.attempts.load(SeqCst),
                host.denied.load(SeqCst),
                host.settled.lock().clone(),
            );
            let expected = (
                cap == 1 && mode == "background",
                usize::from(cap > 0),
                usize::from(cap == 2),
                if cap == 0 { 1 } else { 2 },
                cap < 2,
                (0..cap).map(|id| id.to_string()).collect::<Vec<_>>(),
            );
            if actual != expected {
                mismatches.push((mode, cap, actual, expected));
            }
            assert!(host.abandoned.lock().is_empty());
        }
    }
    assert!(mismatches.is_empty(), "{mismatches:?}");
}

#[tokio::test]
async fn direct_and_shared_registries_install_admission_before_freezing_handles() {
    use ai_agents_runtime::spawner::AgentSpawner;
    let mut bypass = Vec::new();
    for source in ["direct", "shared", "observed", "managed"] {
        for limit in [0, 1] {
            let provider = model("shared", "answer");
            let mut providers = ai_agents_llm::LLMRegistry::new();
            let handle: Arc<dyn LLMProvider> = if source == "managed" {
                ai_agents_llm::managed_provider(provider.clone())
            } else {
                provider.clone()
            };
            providers.register("default", handle.clone());
            let child = if source == "direct" {
                Arc::new(
                    RuntimeAgent::try_new(
                        AgentInfo::new("direct", "direct", "1"),
                        Arc::new(providers),
                        Arc::new(ai_agents_memory::InMemoryStore::new(8)),
                        Arc::new(ai_agents_tools::ToolRegistry::new()),
                        vec![],
                        "respond".into(),
                        3,
                    )
                    .unwrap(),
                )
            } else {
                let spawner = if source == "observed" {
                    AgentSpawner::new().with_shared_observed_llms(providers)
                } else {
                    AgentSpawner::new().with_shared_llms(providers)
                };
                let installed = spawner.llm_registry().unwrap().default().unwrap();
                let child = spawner
                    .spawn_from_yaml("name: helper\nsystem_prompt: respond\n")
                    .await
                    .unwrap()
                    .agent;
                assert!(Arc::ptr_eq(
                    &installed,
                    &child.llm_registry().default().unwrap()
                ));
                child
            };
            if source == "managed" {
                assert!(Arc::ptr_eq(
                    &handle,
                    &child.llm_registry().default().unwrap()
                ));
            }
            let host = Host::limited(limit);
            let result = scope_invocation_admission(host.clone(), child.chat("request")).await;
            if result.is_ok() != (limit == 1)
                || provider.call_count() != limit
                || host.settled.lock().len() != limit
            {
                bypass.push((
                    source,
                    limit,
                    provider.call_count(),
                    host.settled.lock().len(),
                ));
            }
        }
    }
    assert!(bypass.is_empty(), "{bypass:?}");
}

#[tokio::test]
async fn broadcast_and_concurrent_workers_inherit_the_initiating_host() {
    use ai_agents_runtime::{
        orchestration::concurrent,
        spawner::{AgentRegistry, SpawnedAgent},
        spec::AgentSpec,
    };
    use ai_agents_state::{AggregationConfig, ConcurrentAgentRef, PartialFailureAction};
    let mut bypass = Vec::new();
    for broadcast in [true, false] {
        for limit in [0, 2] {
            let registry = AgentRegistry::new();
            let provider = model("shared", "answer");
            let mut agents = vec![];
            for name in ["a", "b"] {
                let agent = AgentBuilder::new()
                    .system_prompt("respond")
                    .llm(provider.clone())
                    .build()
                    .unwrap();
                registry
                    .register(SpawnedAgent::from_runtime(
                        name.into(),
                        agent,
                        AgentSpec::default(),
                    ))
                    .await
                    .unwrap();
                agents.push(ConcurrentAgentRef::Id(name.into()));
            }
            let host = Host::limited(limit);
            let delivered = scope_invocation_admission(host.clone(), async {
                if broadcast {
                    registry
                        .broadcast("parent", "question")
                        .await
                        .into_iter()
                        .all(|(_, r)| r.is_ok())
                } else {
                    let config: AggregationConfig = serde_yaml::from_str("strategy: all").unwrap();
                    concurrent(
                        &registry,
                        "question",
                        &agents,
                        &config,
                        None,
                        None,
                        None,
                        PartialFailureAction::Abort,
                        None,
                    )
                    .await
                    .is_ok()
                }
            })
            .await;
            if delivered != (limit > 0)
                || provider.call_count() != limit
                || host.settled.lock().len() != limit
            {
                bypass.push((
                    broadcast,
                    limit,
                    provider.call_count(),
                    host.settled.lock().len(),
                ));
            }
        }
    }
    assert!(bypass.is_empty(), "{bypass:?}");
}

#[derive(Default)]
struct Unpriced {
    calls: AtomicUsize,
    stall: bool,
    entered: Notify,
    release: Notify,
}

#[async_trait]
impl LLMProvider for Unpriced {
    async fn complete(
        &self,
        _: &[ChatMessage],
        _: Option<&LLMConfig>,
    ) -> Result<LLMResponse, LLMError> {
        self.calls.fetch_add(1, SeqCst);
        if self.stall {
            self.entered.notify_one();
            self.release.notified().await;
        }
        Ok(LLMResponse::new("[]", ai_agents_core::FinishReason::Stop))
    }
    async fn complete_stream(
        &self,
        _: &[ChatMessage],
        _: Option<&LLMConfig>,
    ) -> Result<Box<dyn futures::Stream<Item = Result<LLMChunk, LLMError>> + Send + Unpin>, LLMError>
    {
        unreachable!()
    }
    fn provider_name(&self) -> &str {
        "unpriced"
    }
    fn supports(&self, _: LLMFeature) -> bool {
        false
    }
}

#[tokio::test]
async fn required_pricing_cannot_fall_back_to_unpriced_admission() {
    for mode in ["inline_serial", "background"] {
        let host = Arc::new(Host {
            limit: 2,
            priced: true,
            ..Default::default()
        });
        let main = model("mock", "noted");
        let facts = Arc::new(Unpriced::default());
        let agent = notes(main.clone(), facts.clone(), mode).await;
        let flush = scope_invocation_admission(host.clone(), async {
            agent.chat("priced").await.unwrap();
            agent.flush_background_tasks().await
        })
        .await;
        assert_eq!(main.call_count(), 1);
        assert_eq!(facts.calls.load(SeqCst), 0, "{mode}");
        assert_eq!(&*host.unused.lock(), &["1"]);
        assert_eq!(host.costs.lock().len(), 1);
        assert_eq!(flush.is_err(), mode == "background");
        assert!(host.abandoned.lock().is_empty());
    }
}

async fn reached(signal: &Notify) {
    tokio::time::timeout(Duration::from_secs(5), signal.notified())
        .await
        .expect("worker did not reach the expected barrier");
}

#[tokio::test]
async fn shared_provider_uses_the_correct_host_and_retries_only_pending_actor_input() {
    let primary = model("shared-main", "noted");
    let shared = model(
        "shared-helper",
        r#"[{"category":"decision","content":"Chose green","confidence":0.9}]"#,
    );
    let denied = Host::limited(1);
    let allowed = Host::limited(2);
    let a = notes(primary.clone(), shared.clone(), "background").await;
    let b = notes(primary.clone(), shared.clone(), "background").await;
    b.set_actor_id("other").unwrap();
    let (left, right) = tokio::join!(
        scope_invocation_admission(denied.clone(), async {
            a.chat("left-marker").await.unwrap();
            a.flush_background_tasks().await
        }),
        scope_invocation_admission(allowed.clone(), async {
            b.chat("right-marker").await.unwrap();
            b.flush_background_tasks().await
        })
    );
    assert!(left.is_err());
    right.unwrap();
    assert_eq!(&*denied.settled.lock(), &["0"]);
    assert_eq!(&*allowed.settled.lock(), &["0", "1"]);
    assert_eq!(primary.call_count(), 2);
    assert_eq!(shared.call_count(), 1);
    let request = &shared.last_call().unwrap().messages[0].content;
    assert!(request.contains("right-marker") && !request.contains("left-marker"));
    assert!(a.actor_facts().is_empty());
    assert_eq!(b.actor_facts().len(), 1);

    // Draining twice does no model work. A separate retry must use the newly supplied approval.
    a.flush_background_tasks().await.unwrap();
    let retry = Host::limited(1);
    a.set_actor_id("other").unwrap();
    scope_invocation_admission(retry.clone(), a.flush_pending_memory())
        .await
        .unwrap();
    assert_eq!(retry.attempts.load(SeqCst), 0);
    a.set_actor_id("client").unwrap();
    scope_invocation_admission(retry.clone(), async {
        a.flush_pending_memory().await.unwrap();
        a.flush_pending_memory().await.unwrap();
    })
    .await;
    assert_eq!(&*retry.settled.lock(), &["0"]);
    assert_eq!(shared.call_count(), 2);
    let request = &shared.last_call().unwrap().messages[0].content;
    assert!(request.contains("left-marker") && !request.contains("right-marker"));
    assert_eq!(a.actor_facts().len(), 1);
}

#[tokio::test]
async fn late_approval_rechecks_live_authority_before_first_poll() {
    for condition in ["scope-return", "scope-drop", "revoked", "deadline"] {
        let host = Arc::new(Host {
            limit: 2,
            pause_admission: true,
            ..Default::default()
        });
        let facts = model("facts", "[]");
        let agent = notes(model("main", "ok"), facts.clone(), "background").await;
        let owner_paused = Notify::new();
        let work = scope_invocation_admission(host.clone(), async {
            agent.chat("pause").await.unwrap();
            reached(&host.entered).await;
            match condition {
                "scope-return" => return,
                "scope-drop" => {
                    owner_paused.notify_one();
                    std::future::pending::<()>().await;
                }
                "revoked" => host.denied.store(true, SeqCst),
                _ => host.expired.store(true, SeqCst),
            }
            host.release.notify_one();
            assert!(agent.flush_background_tasks().await.is_err());
        });
        if condition == "scope-drop" {
            // Poll to an acknowledged admission barrier before dropping the initiating future.
            let mut pinned = Box::pin(work);
            tokio::select! {
                _=&mut pinned=>panic!("owner finished early"),
                _=reached(&owner_paused)=>{}
            }
            drop(pinned);
        } else {
            work.await;
        }
        if condition.starts_with("scope-") {
            host.release.notify_one();
            assert!(agent.flush_background_tasks().await.is_err());
        }
        assert_eq!(facts.call_count(), 0, "{condition}");
        assert_eq!(&*host.settled.lock(), &["0", "1"], "{condition}");
        assert_eq!(&*host.unused.lock(), &["1"], "{condition}");
        assert!(host.abandoned.lock().is_empty());
    }
}

#[tokio::test]
async fn closing_admission_does_not_refund_dispatched_or_unacknowledged_work() {
    for condition in ["closed", "cancelled", "lost-response"] {
        let host = Arc::new(Host {
            limit: 2,
            lose_settlement: condition == "lost-response",
            ..Default::default()
        });
        let helper = Arc::new(Unpriced {
            stall: condition != "lost-response",
            ..Default::default()
        });
        let agent = notes(model("main", "ok"), helper.clone(), "background").await;
        scope_invocation_admission(host.clone(), async {
            agent.chat("inspect").await.unwrap();
            if condition == "lost-response" {
                reached(&host.entered).await;
            } else {
                reached(&helper.entered).await;
            }
        })
        .await;
        match condition {
            "lost-response" => host.release.notify_one(),
            "cancelled" => host.denied.store(true, SeqCst),
            _ => helper.release.notify_one(),
        }
        let flush = tokio::time::timeout(Duration::from_secs(5), agent.flush_background_tasks())
            .await
            .unwrap();
        assert_eq!(helper.calls.load(SeqCst), 1);
        assert!(host.unused.lock().is_empty());
        if condition == "closed" {
            flush.unwrap();
            assert_eq!(&*host.settled.lock(), &["0", "1"]);
            assert!(host.abandoned.lock().is_empty());
        } else {
            assert!(flush.is_err(), "{condition}");
            assert_eq!(&*host.settled.lock(), &["0"]);
            assert_eq!(&*host.abandoned.lock(), &["1"]);
        }
    }
}

#[tokio::test]
async fn expired_queued_work_cannot_borrow_the_draining_hosts_authority() {
    let helper = model("facts", "[]");
    let agent = AgentBuilder::from_yaml(
        r#"
name: Queue
system_prompt: Record preferences
memory:
  facts: {enabled: true, extractor_llm: auxiliary}
runtime:
  optimization:
    enabled: true
    post_turn:
      facts: {mode: background, await_before_next_turn: never}
"#,
    )
    .unwrap()
    .llm(model("main", "ok"))
    .llm_alias("auxiliary", helper.clone())
    .storage(Arc::new(SqliteStorage::in_memory().await.unwrap()))
    .auto_configure_features()
    .unwrap()
    .build()
    .unwrap();
    agent.init_storage().await.unwrap();
    agent.set_actor_id("client").unwrap();
    let first = Arc::new(Host {
        limit: 2,
        pause_admission: true,
        ..Default::default()
    });
    let queued = Host::limited(2);
    let draining = Host::limited(1);
    scope_invocation_admission(first.clone(), async {
        agent.chat("first-only").await.unwrap();
        reached(&first.entered).await;
        scope_invocation_admission(queued.clone(), agent.chat("queued-only"))
            .await
            .unwrap();
        first.release.notify_one();
        assert!(
            scope_invocation_admission(draining.clone(), agent.flush_background_tasks())
                .await
                .is_err()
        );
    })
    .await;
    assert_eq!(helper.call_count(), 1);
    assert_eq!(&*first.settled.lock(), &["0", "1"]);
    assert_eq!(queued.attempts.load(SeqCst), 1);
    assert_eq!(draining.attempts.load(SeqCst), 0);
    let first_prompt = &helper.last_call().unwrap().messages[0].content;
    assert!(first_prompt.contains("first-only") && !first_prompt.contains("queued-only"));
    scope_invocation_admission(draining.clone(), agent.flush_pending_memory())
        .await
        .unwrap();
    assert_eq!(&*draining.settled.lock(), &["0"]);
    assert_eq!(helper.call_count(), 2);
    let retry = &helper.last_call().unwrap().messages[0].content;
    assert!(!retry.contains("first-only") && retry.contains("queued-only"));
}

const UPDATE: &str = r#"{"changes":[{"dimension":"trust","perspective":"agent_to_actor","delta":0.1,"confidence":1.0}]}"#;

// Raw evaluators injected after construction cannot promise that their provider respects shared limits.
#[tokio::test]
async fn shared_budget_requires_managed_relationship_bindings() {
    use ai_agents_relationships::{RelationshipConfig, RelationshipEvaluator, RelationshipManager};
    for managed in [false, true] {
        let primary = model("main", "ok");
        let raw = model("relations", UPDATE);
        let helper: Arc<dyn LLMProvider> = if managed {
            ai_agents_llm::managed_provider(raw.clone())
        } else {
            raw.clone()
        };
        let mut config = RelationshipConfig {
            enabled: true,
            ..Default::default()
        };
        config.auto_update.enabled = true;
        config.persistence.enabled = false;
        let manager = RelationshipManager::from_config_with_evaluator(
            config,
            Some(Arc::new(RelationshipEvaluator::new(helper))),
        )
        .unwrap();
        let agent = AgentBuilder::new()
            .system_prompt("help")
            .llm(primary.clone())
            .build()
            .unwrap()
            .with_relationships(Arc::new(manager));
        agent.set_actor_id("person").unwrap();
        let budget = SharedBudget::new(SharedBudgetLimits {
            max_llm_calls: Some(2),
            ..Default::default()
        })
        .unwrap();
        let result = budget.scope(agent.chat("hello")).await;
        assert_eq!(result.is_ok(), managed, "{result:?}");
        assert_eq!(primary.call_count(), usize::from(managed));
        assert_eq!(raw.call_count(), usize::from(managed));
        assert_eq!(budget.snapshot().llm_calls, if managed { 2 } else { 0 });
    }
}

#[tokio::test]
async fn relationship_approval_controls_the_persisted_interaction() {
    let db = Arc::new(SqliteStorage::in_memory().await.unwrap());
    let relations = model("relations", UPDATE);
    let agent = AgentBuilder::from_yaml(
        r#"
name: Room
system_prompt: Record progress
memory:
  relationships:
    enabled: true
    persistence: {enabled: true}
    auto_update: {enabled: true, llm: relations}
runtime:
  optimization:
    enabled: true
    post_turn:
      relationships: {mode: background}
"#,
    )
    .unwrap()
    .llm(model("main", "noted"))
    .llm_alias("relations", relations.clone())
    .storage(db.clone())
    .auto_configure_features()
    .unwrap()
    .build()
    .unwrap();
    agent.init_storage().await.unwrap();
    agent.set_actor_id("client").unwrap();
    let host = Host::limited(1);
    scope_invocation_admission(host.clone(), async {
        agent.chat("one").await.unwrap();
        assert!(agent.flush_background_tasks().await.is_err());
    })
    .await;
    assert_eq!(relations.call_count(), 0);
    assert!(
        db.load_relationship("Room", "client")
            .await
            .unwrap()
            .is_none()
    );
    let retry = Host::limited(1);
    scope_invocation_admission(retry.clone(), agent.flush_pending_memory())
        .await
        .unwrap();
    assert_eq!(&*retry.settled.lock(), &["0"]);
    assert_eq!(relations.call_count(), 1);
    assert_eq!(
        db.load_relationship("Room", "client")
            .await
            .unwrap()
            .unwrap()["interaction_count"],
        1
    );
}

#[tokio::test]
async fn inline_overflow_and_queued_work_share_a_single_limit() {
    let db = Arc::new(SqliteStorage::in_memory().await.unwrap());
    let relations = model("rel", UPDATE);
    let facts = Arc::new(Unpriced {
        stall: true,
        ..Default::default()
    });
    let agent = AgentBuilder::from_yaml(
        r#"
name: Room
system_prompt: Record progress
memory:
  facts: {enabled: true, extractor_llm: facts}
  relationships:
    enabled: true
    persistence: {enabled: true}
    auto_update: {enabled: true, llm: relations}
runtime:
  optimization:
    enabled: true
    post_turn:
      max_background_tasks: 1
      on_background_overflow: run_inline
      facts: {mode: background}
      relationships: {mode: background}
"#,
    )
    .unwrap()
    .llm(model("main", "noted"))
    .llm_alias("facts", facts.clone())
    .llm_alias("relations", relations.clone())
    .storage(db.clone())
    .auto_configure_features()
    .unwrap()
    .build()
    .unwrap();
    agent.init_storage().await.unwrap();
    agent.set_actor_id("client").unwrap();
    let host = Host::limited(3);
    scope_invocation_admission(host.clone(), async {
        tokio::time::timeout(Duration::from_secs(5), agent.chat("one"))
            .await
            .unwrap()
            .unwrap();
        reached(&facts.entered).await;
        // The only queue slot is held by facts. Relationship persistence completed inline.
        assert_eq!(relations.call_count(), 1);
        assert_eq!(
            db.load_relationship("Room", "client")
                .await
                .unwrap()
                .unwrap()["interaction_count"],
            1
        );
        assert_eq!(host.settled.lock().len(), 2);
        facts.release.notify_one();
        agent.flush_background_tasks().await.unwrap();
    })
    .await;
    assert_eq!(host.attempts.load(SeqCst), 3);
    let mut receipts = host.settled.lock().clone();
    receipts.sort();
    assert_eq!(receipts, ["0", "1", "2"]);
}

#[tokio::test]
async fn a_priced_summary_uses_the_selected_alias_and_its_own_receipt() {
    let main = model("model", "answer");
    let summary = model("summarizer", "ordered coffee");
    let agent = AgentBuilder::from_yaml(
        r#"
name: Compact
system_prompt: Help
memory:
  type: compacting
  compress_threshold: 2
  max_recent_messages: 1
  summarize_batch_size: 1
  summarizer_llm: summary
"#,
    )
    .unwrap()
    .llm_alias("default", main.clone())
    .llm_alias("summary", ai_agents_llm::managed_provider(summary.clone()))
    .auto_configure_features()
    .unwrap()
    .build()
    .unwrap();
    let host = Arc::new(Host {
        limit: 2,
        priced: true,
        ..Default::default()
    });
    scope_invocation_admission(host.clone(), agent.chat("coffee"))
        .await
        .unwrap();
    assert_eq!((main.call_count(), summary.call_count()), (1, 1));
    assert_eq!(host.attempts.load(SeqCst), 2);
    assert_eq!(&*host.settled.lock(), &["0", "1"]);
    assert!(agent.memory_context().await.unwrap().summarized_count > 0);
    let costs = host.costs.lock();
    assert_eq!(costs.len(), 2);
    assert_ne!(costs[0].bound.request_id, costs[1].bound.request_id);
    assert!(costs.iter().all(
        |cost| cost.bound.provider_identity == "builtin.mock.v1" && cost.charged_micro_usd == 0
    ));
}

#[tokio::test]
async fn managed_background_attempts_stay_on_the_task_ledger() {
    use ai_agents_runtime::autonomy::{
        AutonomyConfig, AutonomyRunner, ScopedTaskRunStore, TaskRunStatus,
    };
    let outer = Host::limited(2);
    let primary = model("main", "done");
    let helper = model("facts", "[]");
    let agent = Arc::new(notes(primary.clone(), helper.clone(), "background").await);
    let config: AutonomyConfig = serde_yaml::from_str(
        "enabled: true\nconversation_context: task_only\ncompletion: {response_not_empty: true}\n",
    )
    .unwrap();
    let store = Arc::new(
        ScopedTaskRunStore::in_memory(agent.info().id, Some("client".into()), "scope".into())
            .unwrap(),
    );
    let runner =
        AutonomyRunner::try_new(agent, config, Default::default(), store, "scope".into()).unwrap();
    let result = scope_invocation_admission(outer.clone(), runner.run("remember", None))
        .await
        .unwrap();
    assert_eq!(
        result.run.status,
        TaskRunStatus::Completed,
        "{:?}",
        result.run.stop_reason
    );
    assert_eq!(result.run.counters.llm_attempts, 2);
    assert_eq!((primary.call_count(), helper.call_count()), (1, 1));
    assert_eq!(outer.attempts.load(SeqCst), 0);
}
