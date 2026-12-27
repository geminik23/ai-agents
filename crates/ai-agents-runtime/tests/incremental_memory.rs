//! Actual maintenance requests and durable effects, with no network providers.
#![cfg(feature = "sqlite")]
use ai_agents_core::{
    AgentError, AgentSnapshot, AgentStorage, ChatMessage, FinishReason, KeyFact, LLMResponse,
    Result, StorageCapability,
};
use ai_agents_facts::{CategoryDefinition, FactExtractor, FactStore, FactsConfig};
use ai_agents_llm::mock::MockLLMProvider;
use ai_agents_runtime::{Agent, AgentBuilder, RuntimeAgent};
use ai_agents_storage::SqliteStorage;
use futures::StreamExt;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use tokio::sync::Notify;

const FACT: &str = r#"[{"category":"decision","content":"Chose green","confidence":0.9}]"#;
const CHANGE: &str = r#"{"changes":[{"dimension":"trust","perspective":"agent_to_actor","delta":0.1,"confidence":1.0}],"notable_event":{"description":"confirmed","significance":1}}"#;

fn model(name: &str, reply: &str) -> Arc<MockLLMProvider> {
    let mut m = MockLLMProvider::new(name);
    m.set_response(reply);
    Arc::new(m)
}

async fn room(
    storage: Arc<dyn AgentStorage>,
    facts: Arc<MockLLMProvider>,
    interval: usize,
    relations: Option<Arc<MockLLMProvider>>,
) -> RuntimeAgent {
    let mut yaml = format!(
        "name: Room\nsystem_prompt: shared\nmemory:\n  max_messages: 2\n  facts: {{enabled: true, extractor_llm: facts, extraction: {{interval_turns: {interval}}}}}\n"
    );
    if relations.is_some() {
        yaml.push_str("  relationships:\n    enabled: true\n    persistence: {enabled: true}\n    auto_update: {enabled: true, llm: relations}\n");
    }
    let mut builder = AgentBuilder::from_yaml(&yaml)
        .unwrap()
        .llm(model("main", "answer"))
        .llm_alias("facts", facts)
        .storage(storage);
    if let Some(router) = relations {
        builder = builder.llm_alias("relations", router);
    }
    let agent = builder.auto_configure_features().unwrap().build().unwrap();
    agent.init_storage().await.unwrap();
    agent.set_actor_id("one").unwrap();
    agent
}

#[tokio::test]
async fn interval_survives_eviction_manual_extraction_and_streaming() {
    let db = Arc::new(SqliteStorage::in_memory().await.unwrap());
    let facts = model("facts", "[]");
    let agent = room(db.clone(), facts.clone(), 3, None).await;
    agent.chat("earliest").await.unwrap();
    agent.extract_facts(1).await.unwrap();
    agent.chat("middle").await.unwrap();
    assert_eq!(facts.call_count(), 1);
    let events = agent
        .chat_stream_events("latest")
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await;
    assert!(matches!(
        events.last(),
        Some(ai_agents_runtime::AgentStreamEvent::Final(_))
    ));
    assert_eq!(facts.call_count(), 2);
    let request = &facts.last_call().unwrap().messages[0].content;
    for marker in ["earliest", "middle", "latest"] {
        assert_eq!(request.matches(marker).count(), 1);
    }
    assert!(
        !agent
            .save_state()
            .await
            .unwrap()
            .memory
            .messages
            .iter()
            .any(|m| m.content == "earliest")
    );
    agent.chat("leftover").await.unwrap();
    agent.flush_pending_memory().await.unwrap();
    agent.flush_pending_memory().await.unwrap();
    assert_eq!(facts.call_count(), 3);
    assert!(
        !facts.last_call().unwrap().messages[0]
            .content
            .contains("earliest")
    );
    db.close().await;
}

#[tokio::test]
async fn pending_named_session_survives_reopen_and_settles_all_aliases() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("memory.db");
    let facts = model("facts", FACT);
    let db = Arc::new(SqliteStorage::new(path.to_str().unwrap()).await.unwrap());
    let agent = room(db.clone(), facts.clone(), 5, None).await;
    agent.chat("pending-21").await.unwrap();
    agent.save_session("first").await.unwrap();
    agent.save_session("alias").await.unwrap();
    assert_eq!(facts.call_count(), 0);
    drop(agent);
    db.close().await;
    let db = Arc::new(SqliteStorage::new(path.to_str().unwrap()).await.unwrap());
    let agent = room(db.clone(), facts.clone(), 5, None).await;
    assert!(agent.load_session("first").await.unwrap());
    agent.flush_pending_memory().await.unwrap();
    assert!(
        facts.last_call().unwrap().messages[0]
            .content
            .contains("pending-21")
    );
    assert!(agent.load_session("alias").await.unwrap());
    agent.flush_pending_memory().await.unwrap();
    assert_eq!(facts.call_count(), 1);
    assert_eq!(db.load_facts("Room", "one").await.unwrap().len(), 1);
    agent.chat("erase-22").await.unwrap();
    agent.save_session("erase").await.unwrap();
    agent.delete_actor_data("one").await.unwrap();
    assert!(!agent.load_session("erase").await.unwrap());
    agent.flush_pending_memory().await.unwrap();
    assert_eq!(facts.call_count(), 1);
    db.close().await;
}

#[tokio::test]
async fn partial_generation_is_not_a_receipt_for_either_consumer() {
    for fail_facts in [true, false] {
        let db = Arc::new(SqliteStorage::in_memory().await.unwrap());
        let mut facts = MockLLMProvider::new("facts");
        let mut rel = MockLLMProvider::new("relations");
        for partial in [true, false] {
            facts.add_response(LLMResponse::new(
                FACT,
                if partial && fail_facts {
                    FinishReason::Length
                } else {
                    FinishReason::Stop
                },
            ));
            rel.add_response(LLMResponse::new(
                CHANGE,
                if partial && !fail_facts {
                    FinishReason::Length
                } else {
                    FinishReason::Stop
                },
            ));
        }
        let (facts, rel) = (Arc::new(facts), Arc::new(rel));
        let agent = room(db.clone(), facts.clone(), 1, Some(rel.clone())).await;
        agent.chat("event-1").await.unwrap();
        assert_eq!(
            db.load_facts("Room", "one").await.unwrap().is_empty(),
            fail_facts
        );
        assert_eq!(
            db.load_relationship("Room", "one").await.unwrap().is_some(),
            fail_facts
        );
        agent.flush_pending_memory().await.unwrap();
        assert_eq!(facts.call_count(), if fail_facts { 2 } else { 1 });
        assert_eq!(rel.call_count(), if fail_facts { 1 } else { 2 });
        assert_eq!(db.load_facts("Room", "one").await.unwrap().len(), 1);
        let state = db.load_relationship("Room", "one").await.unwrap().unwrap();
        assert_eq!(state["interaction_count"], 1);
        db.close().await;
    }
}

#[derive(Default)]
struct Delayed {
    started: Notify,
    release: Notify,
    calls: parking_lot::Mutex<Vec<Vec<String>>>,
    fail: bool,
}
#[async_trait::async_trait]
impl FactExtractor for Delayed {
    async fn extract(
        &self,
        messages: &[ChatMessage],
        _: &[KeyFact],
        _: Option<&str>,
        _: &[CategoryDefinition],
    ) -> Result<Vec<KeyFact>> {
        let first = {
            let mut calls = self.calls.lock();
            calls.push(messages.iter().map(|m| m.content.clone()).collect());
            calls.len() == 1
        };
        if first {
            self.started.notify_one();
            self.release.notified().await;
            if self.fail {
                return Err(AgentError::LLM("retry".into()));
            }
        }
        Ok(Vec::new())
    }
}

#[tokio::test]
async fn never_wait_reselects_after_predecessor_and_preserves_reset_boundary() {
    for (fail, reset) in [(false, false), (true, false), (true, true)] {
        let db = Arc::new(SqliteStorage::in_memory().await.unwrap());
        let delayed = Arc::new(Delayed {
            fail,
            ..Default::default()
        });
        let cfg = FactsConfig {
            enabled: true,
            ..Default::default()
        };
        let agent = AgentBuilder::from_yaml("name: Room\nsystem_prompt: shared\nruntime:\n  optimization:\n    enabled: true\n    post_turn:\n      facts: {mode: background, await_before_next_turn: never}\n").unwrap()
            .llm(model("main", "answer")).storage(db.clone()).build().unwrap()
            .with_facts(Arc::new(FactStore::new(db.clone(), "Room".into(),cfg.clone())),Some(delayed.clone()),None,Some(cfg));
        agent.set_actor_id("one").unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(10), async {
            agent.chat("first").await.unwrap();
            delayed.started.notified().await;
            assert!(agent.start_new_session().await.is_err());
            if reset {
                agent.reset().await.unwrap();
            }
            agent.chat("second").await.unwrap();
            delayed.release.notify_one();
            let _ = agent.flush_background_tasks().await;
        })
        .await
        .unwrap();
        let calls = delayed.calls.lock().clone();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[1].iter().any(|m| m == "first"), fail && !reset);
        assert!(calls[1].iter().any(|m| m == "second"));
        db.close().await;
    }
}

#[derive(Default)]
struct Receipts {
    facts: AtomicUsize,
    changes: AtomicUsize,
    events: AtomicUsize,
}

#[async_trait::async_trait]
impl ai_agents_hooks::AgentHooks for Receipts {
    async fn on_facts_extracted(&self, _: &str, _: &[KeyFact]) {
        self.facts.fetch_add(1, Ordering::SeqCst);
    }
    async fn on_relationship_change(
        &self,
        _: &str,
        _: &[ai_agents_relationships::DimensionChange],
    ) {
        self.changes.fetch_add(1, Ordering::SeqCst);
    }
    async fn on_notable_event(&self, _: &str, _: &ai_agents_relationships::RelationshipEvent) {
        self.events.fetch_add(1, Ordering::SeqCst);
    }
}

struct LostReceipt {
    inner: SqliteStorage,
    fail_readback: std::sync::atomic::AtomicBool,
    facts: AtomicUsize,
    relationships: AtomicUsize,
}
#[async_trait::async_trait]
impl AgentStorage for LostReceipt {
    fn supports(&self, cap: StorageCapability) -> bool {
        self.inner.supports(cap)
    }
    async fn save(&self, id: &str, snapshot: &AgentSnapshot) -> Result<()> {
        self.inner.save(id, snapshot).await
    }
    async fn load(&self, id: &str) -> Result<Option<AgentSnapshot>> {
        self.inner.load(id).await
    }
    async fn delete(&self, id: &str) -> Result<()> {
        self.inner.delete(id).await
    }
    async fn list_sessions(&self) -> Result<Vec<String>> {
        self.inner.list_sessions().await
    }
    async fn load_facts(&self, agent: &str, actor: &str) -> Result<Vec<KeyFact>> {
        if self.facts.load(Ordering::SeqCst) != 0
            && self.fail_readback.swap(false, Ordering::SeqCst)
        {
            return Err(AgentError::Persistence("lost readback".into()));
        }
        self.inner.load_facts(agent, actor).await
    }
    async fn save_facts(&self, agent: &str, actor: &str, rows: &[KeyFact]) -> Result<()> {
        if self.facts.fetch_add(1, Ordering::SeqCst) == 0
            && !self.fail_readback.load(Ordering::SeqCst)
        {
            self.inner.save_facts(agent, actor, &rows[..1]).await?;
            return Err(AgentError::Persistence("lost facts ACK".into()));
        }
        assert_eq!(rows.len(), 1, "only the missing row should be committed");
        self.inner.save_facts(agent, actor, rows).await
    }
    async fn load_relationship(
        &self,
        agent: &str,
        actor: &str,
    ) -> Result<Option<serde_json::Value>> {
        self.inner.load_relationship(agent, actor).await
    }
    async fn save_relationship(
        &self,
        agent: &str,
        actor: &str,
        value: &serde_json::Value,
    ) -> Result<()> {
        self.inner.save_relationship(agent, actor, value).await?;
        if self.relationships.fetch_add(1, Ordering::SeqCst) == 0 {
            return Err(AgentError::Persistence("lost relationship ACK".into()));
        }
        Ok(())
    }
}

#[tokio::test]
async fn lost_storage_receipts_do_not_repeat_extraction_or_apply_another_delta() {
    let db = Arc::new(LostReceipt {
        inner: SqliteStorage::in_memory().await.unwrap(),
        fail_readback: false.into(),
        facts: 0.into(),
        relationships: 0.into(),
    });
    let facts = model("facts", FACT);
    let rel = model("relations", CHANGE);
    let receipts = Arc::new(Receipts::default());
    let counts = || {
        [&receipts.facts, &receipts.changes, &receipts.events]
            .map(|count| count.load(Ordering::SeqCst))
    };
    let agent = room(db.clone(), facts.clone(), 1, Some(rel.clone()))
        .await
        .with_hooks(receipts.clone());
    agent.chat("confirmed").await.unwrap();
    assert_eq!(counts(), [0, 0, 0]);
    let before = db.load_relationship("Room", "one").await.unwrap().unwrap();
    assert!(agent.actor_facts().is_empty());
    agent.flush_pending_memory().await.unwrap();
    agent.flush_pending_memory().await.unwrap();
    assert_eq!(counts(), [1, 1, 1]);
    let after = db.load_relationship("Room", "one").await.unwrap().unwrap();
    assert_eq!(before["dimensions"], after["dimensions"]);
    assert_eq!(before["notable_events"], after["notable_events"]);
    assert_eq!(agent.actor_facts().len(), 1);
    assert_eq!(db.load_facts("Room", "one").await.unwrap().len(), 1);
    assert_eq!((facts.call_count(), rel.call_count()), (1, 1));
    assert_eq!(
        db.facts.load(Ordering::SeqCst),
        1,
        "a durably confirmed row needs no second write"
    );
    db.inner.close().await;
}

#[tokio::test]
async fn failed_extraction_survives_real_compaction_and_does_not_consume_a_summary() {
    let db = Arc::new(SqliteStorage::in_memory().await.unwrap());
    let mut extractor = MockLLMProvider::new("facts");
    extractor.set_responses(vec!["bad".into(), "[]".into(), "[]".into()], false);
    let facts = Arc::new(extractor);
    let summary = model("summary", "SYNTHETIC-SUMMARY");
    let agent = AgentBuilder::from_yaml("name: Compact\nsystem_prompt: chat\nmemory:\n  type: compacting\n  compress_threshold: 2\n  max_recent_messages: 1\n  summarize_batch_size: 1\n  summarizer_llm: summary\n  facts: {enabled: true, extractor_llm: facts}\n").unwrap()
        .llm_alias("default", model("main", "done")).llm_alias("summary", summary.clone()).llm_alias("facts",facts.clone()).storage(db.clone()).auto_configure_features().unwrap().build().unwrap();
    agent.init_storage().await.unwrap();
    agent.set_actor_id("one").unwrap();
    agent.chat("OPERATOR-1").await.unwrap();
    assert!(agent.memory_context().await.unwrap().summarized_count > 0);
    agent.chat("OPERATOR-2").await.unwrap();
    let second = &facts.last_call().unwrap().messages[0].content;
    assert!(second.contains("OPERATOR-1") && second.contains("OPERATOR-2"));
    assert!(!second.contains("SYNTHETIC-SUMMARY"));
    agent.chat("OPERATOR-3").await.unwrap();
    assert!(
        !facts.last_call().unwrap().messages[0]
            .content
            .contains("OPERATOR-2")
    );
    db.close().await;
}

#[tokio::test]
async fn task_input_is_not_delayed_by_chat_interval_or_shared_with_another_run() {
    use ai_agents_runtime::autonomy::*;
    let db = Arc::new(SqliteStorage::in_memory().await.unwrap());
    let facts = model("facts", "[]");
    let agent = Arc::new(room(db.clone(), facts.clone(), 5, None).await);
    let config: AutonomyConfig = serde_yaml::from_str(
        "enabled: true\nconversation_context: task_only\ncompletion: {response_not_empty: true}\n",
    )
    .unwrap();
    let store = Arc::new(
        ScopedTaskRunStore::in_memory(agent.info().id, Some("one".into()), "actor-scope".into())
            .unwrap(),
    );
    let runner = AutonomyRunner::try_new(
        agent,
        config,
        Default::default(),
        store,
        "actor-scope".into(),
    )
    .unwrap();
    for objective in ["TASK-1", "TASK-2"] {
        let result = runner.run(objective, None).await.unwrap();
        assert_eq!(
            result.run.status,
            TaskRunStatus::Completed,
            "{:?}",
            result.run.stop_reason
        );
        assert_eq!(result.run.counters.llm_attempts, 2);
        assert!(
            facts.last_call().unwrap().messages[0]
                .content
                .contains(objective)
        );
    }
    assert_eq!(facts.call_count(), 2);
    assert!(
        !facts.last_call().unwrap().messages[0]
            .content
            .contains("TASK-1")
    );
    db.close().await;
}

#[test]
fn strict_interval_is_not_lost_in_a_legacy_projection() {
    use ai_agents_runtime::spec::PreparedAgentSpec;
    for value in ["0", "257", "-1", "null", "'5'", "1, extra: true"] {
        let yaml = format!(
            "name: F\nsystem_prompt: test\nmemory:\n  facts: {{enabled: true, extraction: {{interval_turns: {value}}}}}\n"
        );
        assert!(
            PreparedAgentSpec::from_yaml_strict(&yaml).is_err(),
            "{value}"
        );
    }
    let prepared = PreparedAgentSpec::from_yaml_strict("name: F\nsystem_prompt: chat\nmemory:\n  facts: {enabled: true, extraction: {interval_turns: 5}}\n").unwrap();
    assert_eq!(prepared.fact_interval(), 5);
    assert!(prepared.try_into_spec().is_err());
}

#[tokio::test]
async fn suspended_turn_consumes_only_original_operator_input_on_resume() {
    use ai_agents_core::{LLMFeature, ToolCall, ToolChoice};
    use ai_agents_runtime::autonomy::*;
    use serde_json::json;
    let db = Arc::new(SqliteStorage::in_memory().await.unwrap());
    let facts = model("facts", "[]");
    let mut main = MockLLMProvider::new("main");
    main.set_tool_choice(Some(ToolChoice::Auto));
    main.set_feature_support(LLMFeature::FunctionCalling, true);
    main.add_response(
        LLMResponse::new("", FinishReason::ToolCall)
            .with_tool_calls(vec![ToolCall {
                id: "confirmation".into(),
                name: "ask_user".into(),
                arguments: json!({"question":"CONTROL-72?","options":["yes"],"allow_other":false}),
            }])
            .unwrap(),
    );
    main.add_response(LLMResponse::new("done", FinishReason::Stop));
    let agent = Arc::new(AgentBuilder::from_yaml("name: Paused\nsystem_prompt: chat\ntools: [ask_user]\nmemory:\n  facts: {enabled: true, extractor_llm: facts}\n").unwrap()
        .llm(Arc::new(main)).llm_alias("facts", facts.clone()).storage(db.clone()).auto_configure_features().unwrap().build().unwrap());
    agent.init_storage().await.unwrap();
    agent.set_actor_id("one").unwrap();
    let config: AutonomyConfig = serde_yaml::from_str("enabled: true\nconversation_context: task_only\nhitl: {on_user_question: pause_run}\ncompletion: {response_contains: done}\n").unwrap();
    let store = Arc::new(
        ScopedTaskRunStore::in_memory(agent.info().id, Some("one".into()), "resume".into())
            .unwrap(),
    );
    let runner =
        AutonomyRunner::try_new(agent, config, Default::default(), store, "resume".into()).unwrap();
    let paused = runner.run("ACTUAL-68", None).await.unwrap();
    assert_eq!(paused.run.status, TaskRunStatus::Paused);
    assert_eq!(facts.call_count(), 0);
    let result = runner
        .resume(
            &paused.run.key.run_id,
            paused.run.revision,
            TaskResumeInput::UserAnswer {
                request_id: paused.run.pending.unwrap().id,
                answer: json!({"answered":true,"selected":["yes"]}),
            },
        )
        .await
        .unwrap();
    assert_eq!(
        result.run.status,
        TaskRunStatus::Completed,
        "{:?}",
        result.run.stop_reason
    );
    assert_eq!(facts.call_count(), 1);
    let prompt = &facts.last_call().unwrap().messages[0].content;
    assert_eq!(prompt.matches("ACTUAL-68").count(), 1);
    assert!(!prompt.contains("CONTROL-72"));
    assert_eq!(result.run.counters.llm_attempts, 3);
    db.close().await;
}

#[tokio::test]
async fn returning_actor_drains_distinct_spans_without_disclosing_other_input() {
    let db = Arc::new(SqliteStorage::in_memory().await.unwrap());
    let facts = model("facts", "[]");
    let agent = room(db.clone(), facts.clone(), 2, None).await;
    agent.chat("A-early").await.unwrap();
    agent.chat_as_actor("two", "B-private").await.unwrap();
    agent.chat("A-return").await.unwrap();
    let history = facts.call_history();
    assert_eq!(history.len(), 2);
    assert!(history[0].messages[0].content.contains("A-early"));
    assert!(!history[0].messages[0].content.contains("A-return"));
    assert!(history[1].messages[0].content.contains("A-return"));
    assert!(!history[1].messages[0].content.contains("A-early"));
    assert!(
        history
            .iter()
            .all(|call| !call.messages[0].content.contains("B-private"))
    );
    agent.delete_actor_data("two").await.unwrap();
    agent.set_actor_id("two").unwrap();
    agent.flush_pending_memory().await.unwrap();
    assert_eq!(facts.call_count(), 2);
    db.close().await;
}

#[tokio::test]
async fn relationship_reference_is_separate_and_no_change_does_not_score_again() {
    let db = Arc::new(SqliteStorage::in_memory().await.unwrap());
    let mut rel = MockLLMProvider::new("relations");
    rel.set_responses(vec![CHANGE.into(), r#"{"changes":[]}"#.into()], false);
    let rel = Arc::new(rel);
    let agent = room(db.clone(), model("facts", "[]"), 1, Some(rel.clone())).await;
    agent.chat("EVENT-72").await.unwrap();
    let original = db.load_relationship("Room", "one").await.unwrap().unwrap();
    agent.chat("FOLLOWUP-5").await.unwrap();
    let latest = db.load_relationship("Room", "one").await.unwrap().unwrap();
    let prompt = &rel.last_call().unwrap().messages[0].content;
    let (reference, target) = prompt
        .split_once("Evaluate changes only for the new conversation below.")
        .unwrap();
    assert!(reference.contains("EVENT-72") && !target.contains("EVENT-72"));
    assert!(target.contains("FOLLOWUP-5"));
    assert_eq!(original["dimensions"], latest["dimensions"]);
    assert_eq!(original["notable_events"], latest["notable_events"]);
    assert_eq!(latest["interaction_count"], 2);
    db.close().await;
}

#[tokio::test]
async fn partial_storage_retries_only_missing_ids_and_duplicate_only_input_settles() {
    let db = Arc::new(LostReceipt {
        inner: SqliteStorage::in_memory().await.unwrap(),
        fail_readback: false.into(),
        facts: 0.into(),
        relationships: 0.into(),
    });
    let facts = model(
        "facts",
        r#"[{"category":"decision","content":"Chose green","confidence":0.9},{"category":"agreement","content":"Confirmed Monday","confidence":0.8}]"#,
    );
    let agent = room(db.clone(), facts.clone(), 1, None).await;
    agent.chat("first-input").await.unwrap();
    let partial = db.load_facts("Room", "one").await.unwrap();
    assert_eq!(partial.len(), 1);
    assert!(agent.actor_facts().is_empty());
    agent.flush_pending_memory().await.unwrap();
    let complete = agent.actor_facts();
    assert_eq!(complete.len(), 2);
    assert!(complete.iter().any(|row| row.id == partial[0].id));
    assert_eq!(facts.call_count(), 1);
    agent.chat("duplicate-only").await.unwrap();
    agent.flush_pending_memory().await.unwrap();
    assert_eq!(facts.call_count(), 2);
    assert_eq!(db.facts.load(Ordering::SeqCst), 2);
    agent.chat("fresh-input").await.unwrap();
    assert!(
        !facts.last_call().unwrap().messages[0]
            .content
            .contains("duplicate-only")
    );
    db.inner.close().await;
}

#[tokio::test]
async fn late_empty_receipt_cannot_consume_the_twenty_first_turn() {
    let db = Arc::new(SqliteStorage::in_memory().await.unwrap());
    let delayed = Arc::new(Delayed::default());
    let cfg = FactsConfig {
        enabled: true,
        ..Default::default()
    };
    let agent = AgentBuilder::from_yaml("name: Room\nsystem_prompt: shared\nmemory:\n  facts: {enabled: true, extraction: {interval_turns: 20}}\nruntime:\n  optimization:\n    enabled: true\n    post_turn:\n      facts: {mode: background, await_before_next_turn: never}\n").unwrap()
        .llm(model("main", "answer")).storage(db.clone()).build().unwrap()
        .with_facts(Arc::new(FactStore::new(db.clone(), "Room".into(),cfg.clone())),Some(delayed.clone()),None,Some(cfg));
    agent.set_actor_id("one").unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        for _ in 0..19 {
            agent.chat("repeated").await.unwrap();
        }
        agent.flush_background_tasks().await.unwrap();
        assert!(delayed.calls.lock().is_empty());
        agent.chat("twenty").await.unwrap();
        delayed.started.notified().await;
        agent.chat("twenty-one").await.unwrap();
        delayed.release.notify_one();
        agent.flush_background_tasks().await.unwrap();
        assert_eq!(delayed.calls.lock().len(), 1);
        agent.flush_pending_memory().await.unwrap();
    })
    .await
    .unwrap();
    let calls = delayed.calls.lock().clone();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].iter().filter(|s| *s == "repeated").count(), 19);
    assert!(calls[0].iter().any(|s| s == "twenty"));
    assert!(!calls[0].iter().any(|s| s == "twenty-one"));
    assert_eq!(calls[1], ["twenty-one", "answer"]);
    db.close().await;
}

#[tokio::test]
async fn dropped_stream_never_publishes_a_draft_and_manual_only_does_not_batch() {
    for auto in [true, false] {
        let db = Arc::new(SqliteStorage::in_memory().await.unwrap());
        let facts = model("facts", "[]");
        let mut main = MockLLMProvider::new("main");
        main.set_response("answer");
        main.set_latency(60_000);
        let agent = AgentBuilder::from_yaml(&format!("name: Room\nsystem_prompt: test\nmemory:\n  facts: {{enabled: true, auto_extract: {auto}, extractor_llm: facts}}\n")).unwrap()
            .llm(Arc::new(main.clone())).llm_alias("facts",facts.clone()).storage(db.clone()).auto_configure_features().unwrap().build().unwrap();
        agent.init_storage().await.unwrap();
        agent.set_actor_id("one").unwrap();
        let mut stream = agent.chat_stream_events("unsealed").await.unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while main.call_count() == 0 {
                tokio::select! { _ = stream.next() => panic!("unexpected early stream event"), _ = tokio::task::yield_now() => {} }
            }
        }).await.unwrap();
        drop(stream);
        main.set_latency(0);
        agent.chat("committed").await.unwrap();
        agent.flush_pending_memory().await.unwrap();
        assert_eq!(facts.call_count(), usize::from(auto));
        if !auto {
            agent.extract_facts(2).await.unwrap();
        }
        let prompt = &facts.last_call().unwrap().messages[0].content;
        assert!(prompt.contains("committed") && !prompt.contains("unsealed"));
        db.close().await;
    }
}

#[tokio::test]
async fn tool_round_trip_is_retryable_without_replaying_the_tool() {
    use ai_agents_core::{
        LLMFeature, Tool, ToolCall, ToolChoice, ToolExecutionContext, ToolResult,
        ToolSafetyMetadata,
    };
    use serde_json::{Value, json};
    struct Probe(AtomicUsize);
    #[async_trait::async_trait]
    impl Tool for Probe {
        fn id(&self) -> &str {
            "probe"
        }
        fn name(&self) -> &str {
            self.id()
        }
        fn description(&self) -> &str {
            "Return synthetic text"
        }
        fn input_schema(&self) -> Value {
            json!({"type":"object"})
        }
        fn safety_metadata(&self) -> ToolSafetyMetadata {
            ToolSafetyMetadata::compute()
        }
        async fn execute(&self, _: Value, _: ToolExecutionContext) -> ToolResult {
            self.0.fetch_add(1, Ordering::SeqCst);
            ToolResult::ok("PROBE-RESULT-17")
        }
    }
    let probe = Arc::new(Probe(0.into()));
    let db = Arc::new(SqliteStorage::in_memory().await.unwrap());
    let mut main = MockLLMProvider::new("main");
    main.set_tool_choice(Some(ToolChoice::Auto));
    main.set_feature_support(LLMFeature::FunctionCalling, true);
    let call = ToolCall {
        id: "t1".into(),
        name: "probe".into(),
        arguments: json!({}),
    };
    main.add_response(
        LLMResponse::new("", FinishReason::ToolCall)
            .with_tool_calls(vec![call.clone()])
            .unwrap(),
    );
    for text in ["result", "second"] {
        main.add_response(LLMResponse::new(text, FinishReason::Stop));
    }
    let mut facts = MockLLMProvider::new("facts");
    facts.add_response(
        LLMResponse::new(FACT, FinishReason::Stop)
            .with_tool_calls(vec![call])
            .unwrap(),
    );
    facts.add_response(LLMResponse::new("[]", FinishReason::Stop));
    let facts = Arc::new(facts);
    let agent = AgentBuilder::from_yaml("name: Room\nsystem_prompt: test\ntools: [probe]\nmemory:\n  facts: {enabled: true, extractor_llm: facts}\n").unwrap().llm(Arc::new(main)).llm_alias("facts", facts.clone()).storage(db.clone()).auto_configure_features().unwrap().tool(probe.clone()).build().unwrap();
    agent.init_storage().await.unwrap();
    agent.set_actor_id("one").unwrap();
    agent.chat("first-question").await.unwrap();
    assert!(db.load_facts("Room", "one").await.unwrap().is_empty());
    agent.chat("next-question").await.unwrap();
    agent.flush_pending_memory().await.unwrap();
    assert_eq!(probe.0.load(Ordering::SeqCst), 1);
    assert_eq!(facts.call_count(), 2);
    let request = &facts.last_call().unwrap().messages[0].content;
    for marker in ["first-question", "PROBE-RESULT-17", "next-question"] {
        assert_eq!(request.matches(marker).count(), 1);
    }
    db.close().await;
}

#[tokio::test]
async fn failed_readback_recovers_the_persisted_identity_without_a_second_write() {
    let db = Arc::new(LostReceipt {
        inner: SqliteStorage::in_memory().await.unwrap(),
        fail_readback: true.into(),
        facts: 0.into(),
        relationships: 0.into(),
    });
    let facts = model("facts", FACT);
    let agent = room(db.clone(), facts.clone(), 1, None).await;
    agent.chat("persisted").await.unwrap();
    assert!(!db.fail_readback.load(Ordering::SeqCst));
    assert!(agent.actor_facts().is_empty());
    let original = db.inner.load_facts("Room", "one").await.unwrap();
    agent.flush_pending_memory().await.unwrap();
    assert_eq!(agent.actor_facts()[0].id, original[0].id);
    assert_eq!(facts.call_count(), 1);
    assert_eq!(db.facts.load(Ordering::SeqCst), 1);
    db.inner.close().await;
}

#[tokio::test]
async fn a_single_oversized_turn_is_not_sent_or_consumed() {
    let db = Arc::new(SqliteStorage::in_memory().await.unwrap());
    let mut router = MockLLMProvider::new("facts");
    router.set_input_token_limit(Some(1));
    router.set_response("[]");
    let facts = Arc::new(router.clone());
    let agent = room(db.clone(), facts.clone(), 1, None).await;
    agent.chat("KEEP-ME-42").await.unwrap();
    assert!(agent.flush_pending_memory().await.is_err());
    assert_eq!(facts.call_count(), 0);
    router.set_input_token_limit(Some(8192));
    agent.flush_pending_memory().await.unwrap();
    assert_eq!(facts.call_count(), 1);
    assert!(
        facts.last_call().unwrap().messages[0]
            .content
            .contains("KEEP-ME-42")
    );
    db.close().await;
}
