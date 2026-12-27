//! Exercise the public chat and storage boundaries with synthetic records and no provider traffic.
use ai_agents_core::{ChatMessage, Memory, Role};
use ai_agents_llm::mock::MockLLMProvider;
use ai_agents_runtime::{Agent, AgentBuilder};
use futures::StreamExt;
use std::sync::Arc;

struct PanicOnInput;

#[async_trait::async_trait]
impl ai_agents_hooks::AgentHooks for PanicOnInput {
    async fn on_message_received(&self, _: &str) {
        panic!("private-panic-marker")
    }
}

#[tokio::test]
async fn ordinary_join_failure_keeps_its_declared_slot() {
    use ai_agents_runtime::{
        orchestration::concurrent,
        spawner::{AgentRegistry, SpawnedAgent},
        spec::AgentSpec,
    };
    use ai_agents_state::{ConcurrentAgentRef, PartialFailureAction};
    for (abort, minimum, all_fail) in [
        (true, 2, false),
        (false, 2, false),
        (false, 3, false),
        (false, 0, true),
    ] {
        let registry = AgentRegistry::new();
        let mut agents = Vec::new();
        for id in ["first", "broken", "third"] {
            let mut mock = MockLLMProvider::new(id);
            mock.set_response(id);
            let mut builder = AgentBuilder::new()
                .system_prompt("base")
                .llm(Arc::new(mock));
            if all_fail || id == "broken" {
                builder = builder.hooks(Arc::new(PanicOnInput));
            }
            let spec = AgentSpec {
                name: id.into(),
                system_prompt: "base".into(),
                ..Default::default()
            };
            registry
                .register(SpawnedAgent::from_runtime(
                    id.into(),
                    builder.build().unwrap(),
                    spec,
                ))
                .await
                .unwrap();
            agents.push(ConcurrentAgentRef::Id(id.into()));
        }
        let config = serde_yaml::from_str("strategy: first_wins").unwrap();
        let policy = if abort {
            PartialFailureAction::Abort
        } else {
            PartialFailureAction::ProceedWithAvailable
        };
        let result = concurrent(
            &registry,
            "question",
            &agents,
            &config,
            None,
            Some(minimum),
            None,
            policy,
            None,
        )
        .await;
        if abort || minimum == 3 || all_fail {
            assert!(result.is_err());
            continue;
        }
        let result = result.unwrap();
        assert_eq!(result.response.content, "first");
        assert_eq!(result.agent_results.len(), 3);
        let failure = &result.agent_results[1];
        assert_eq!(failure.agent_id, "broken");
        assert!(!failure.success);
        assert!(
            !failure
                .error
                .as_ref()
                .unwrap()
                .contains("private-panic-marker")
        );
        use ai_agents_core::{Tool, ToolExecutionContext};
        use ai_agents_runtime::{orchestration::tools::ConcurrentAskTool, spawner::AgentSpawner};
        let registry = Arc::new(registry);
        let mut llms = ai_agents_llm::LLMRegistry::new();
        llms.register("default", provider());
        llms.register("router", provider());
        let tool = ConcurrentAskTool::new(registry.clone(), Arc::new(llms));
        let output = tool.execute(serde_json::json!({"agents":["first","broken","third"],"question":"ask","aggregation":"first_wins"}), ToolExecutionContext::test("concurrent_ask")).await;
        assert!(output.success, "{}", output.output);
        let body: serde_json::Value = serde_json::from_str(&output.output).unwrap();
        assert_eq!(body["agent_results"][1]["agent_id"], "broken");
        assert_eq!(body["agent_results"][1]["success"], false);
        assert!(!output.output.contains("private-panic-marker"));
        let parent = AgentBuilder::from_yaml("name: Parent\nsystem_prompt: shared\nstates:\n  initial: ask\n  states:\n    ask:\n      concurrent:\n        agents: [first, broken, third]\n        aggregation: {strategy: first_wins}\n        min_required: 2\n        on_partial_failure: proceed_with_available\n").unwrap().llm(provider()).build().unwrap().with_spawner_handles(Arc::new(AgentSpawner::new()), registry);
        let reply = parent.chat("state").await.unwrap();
        let metadata = reply.metadata.unwrap();
        let failed = &metadata["orchestration"]["agents"][1];
        assert_eq!(failed["id"], "broken");
        assert_eq!(failed["success"], false);
        assert_eq!(failed["error"], "participant panicked");
    }
}

#[tokio::test]
async fn first_wins_waits_for_reverse_completion_and_keeps_ordinary_errors() {
    use ai_agents_runtime::{
        orchestration::concurrent,
        spawner::{AgentRegistry, SpawnedAgent},
        spec::AgentSpec,
    };
    use ai_agents_state::{ConcurrentAgentRef, PartialFailureAction};
    struct Order(Arc<tokio::sync::Notify>, bool);
    #[async_trait::async_trait]
    impl ai_agents_hooks::AgentHooks for Order {
        async fn on_message_received(&self, _: &str) {
            if self.1 {
                self.0.notified().await;
            }
        }
        async fn on_response(&self, _: &ai_agents_core::AgentResponse) {
            if !self.1 {
                self.0.notify_one();
            }
        }
    }
    let gate = Arc::new(tokio::sync::Notify::new());
    let registry = AgentRegistry::new();
    let mut agents = vec![];
    for id in ["first", "error", "last"] {
        let mut model = MockLLMProvider::new(id);
        if id == "error" {
            model.set_error("unavailable");
        } else {
            model.set_response(id);
        }
        let mut builder = AgentBuilder::new()
            .system_prompt("base")
            .llm(Arc::new(model));
        if id != "error" {
            builder = builder.hooks(Arc::new(Order(gate.clone(), id == "first")));
        }
        let spec = AgentSpec {
            name: id.into(),
            system_prompt: "base".into(),
            ..Default::default()
        };
        registry
            .register(SpawnedAgent::from_runtime(
                id.into(),
                builder.build().unwrap(),
                spec,
            ))
            .await
            .unwrap();
        agents.push(ConcurrentAgentRef::Id(id.into()));
    }
    let config = serde_yaml::from_str("strategy: first_wins").unwrap();
    let result = tokio::time::timeout(
        std::time::Duration::from_secs(10),
        concurrent(
            &registry,
            "question",
            &agents,
            &config,
            None,
            Some(2),
            None,
            PartialFailureAction::ProceedWithAvailable,
            None,
        ),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(result.response.content, "first");
    assert_eq!(
        result
            .agent_results
            .iter()
            .map(|r| (r.agent_id.as_str(), r.success))
            .collect::<Vec<_>>(),
        [("first", true), ("error", false), ("last", true)]
    );
}

#[derive(Default)]
struct Events(parking_lot::Mutex<Vec<ai_agents_memory::MemoryCompressEvent>>);
#[async_trait::async_trait]
impl ai_agents_hooks::AgentHooks for Events {
    async fn on_memory_compress(&self, event: &ai_agents_memory::MemoryCompressEvent) {
        self.0.lock().push(event.clone());
    }
}
struct Summary(bool);
#[async_trait::async_trait]
impl ai_agents_memory::Summarizer for Summary {
    async fn summarize(&self, _: &[ChatMessage]) -> ai_agents_core::Result<String> {
        if self.0 {
            return Err(ai_agents_core::AgentError::MemoryError(
                "summary failed".into(),
            ));
        }
        Ok("한글 요약이 더 길어지는 예시입니다. ".repeat(10))
    }
    async fn merge_summaries(&self, _: &[String]) -> ai_agents_core::Result<String> {
        Err(ai_agents_core::AgentError::MemoryError(
            "merge failed".into(),
        ))
    }
}

#[tokio::test]
async fn compression_failure_is_terminal_without_replay() {
    use ai_agents_memory::{CompactingMemory, CompactingMemoryConfig};
    use ai_agents_runtime::{AgentStreamEvent, StreamChunk};
    for merge in [false, true] {
        for stream in [false, true] {
            let memory = Arc::new(CompactingMemory::new(
                Arc::new(Summary(!merge)),
                CompactingMemoryConfig {
                    compress_threshold: 2,
                    max_recent_messages: 1,
                    summarize_batch_size: 1,
                    ..Default::default()
                },
            ));
            if merge {
                memory
                    .restore(
                        ai_agents_core::MemorySnapshot::default().with_summary("previous".into()),
                    )
                    .await
                    .unwrap();
            }
            let model = provider();
            let agent = AgentBuilder::new()
                .system_prompt("base")
                .llm(model.clone())
                .memory(memory.clone())
                .build()
                .unwrap();
            if stream {
                let mut events = agent.chat_stream_events("Q").await.unwrap();
                let mut error = false;
                while let Some(event) = events.next().await {
                    match event {
                        AgentStreamEvent::Final(_) => panic!("unexpected final"),
                        AgentStreamEvent::Chunk(StreamChunk::Error { message }) => {
                            error = message.contains("failed")
                        }
                        _ => {}
                    }
                }
                assert!(error);
            } else {
                assert!(
                    agent
                        .chat("Q")
                        .await
                        .unwrap_err()
                        .to_string()
                        .contains("failed")
                );
            }
            assert_eq!(model.call_count(), 1);
            let messages = memory.get_messages(None).await.unwrap();
            assert_eq!(
                messages
                    .iter()
                    .map(|m| (m.role, m.content.as_str()))
                    .collect::<Vec<_>>(),
                [(Role::User, "Q"), (Role::Assistant, "received")]
            );
            assert_eq!(memory.summary().as_deref(), merge.then_some("previous"));
        }
    }
}

#[tokio::test]
async fn overflow_measures_each_merge_against_its_own_prefix() {
    use ai_agents_memory::{
        CompactingMemory, CompactingMemoryConfig, MemoryTokenBudget, OverflowStrategy,
        estimate_tokens,
    };
    struct Small;
    #[async_trait::async_trait]
    impl ai_agents_memory::Summarizer for Small {
        async fn summarize(&self, _: &[ChatMessage]) -> ai_agents_core::Result<String> {
            Ok("요약".into())
        }
        async fn merge_summaries(&self, _: &[String]) -> ai_agents_core::Result<String> {
            Ok("merged".into())
        }
    }
    let memory = Arc::new(CompactingMemory::new(
        Arc::new(Small),
        CompactingMemoryConfig {
            compress_threshold: 2,
            max_recent_messages: 1,
            summarize_batch_size: 1,
            ..Default::default()
        },
    ));
    let first = "old ".repeat(70);
    let second = "prior ".repeat(60);
    memory.add_message(ChatMessage::user(&first)).await.unwrap();
    memory
        .add_message(ChatMessage::assistant(&second))
        .await
        .unwrap();
    let hooks = Arc::new(Events::default());
    let agent = AgentBuilder::new()
        .system_prompt("test")
        .llm(provider())
        .memory(memory)
        .hooks(hooks.clone())
        .build()
        .unwrap()
        .with_memory_token_budget(MemoryTokenBudget {
            total: 40,
            overflow_strategy: OverflowStrategy::SummarizeMore,
            ..Default::default()
        });
    agent.chat("current").await.unwrap();
    let events = hooks.0.lock();
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].summary_tokens_before, estimate_tokens(&first));
    assert_eq!(events[0].summary_tokens_after, estimate_tokens("요약"));
    assert_eq!(
        events[1].summary_tokens_before,
        estimate_tokens("요약") + estimate_tokens(&second)
    );
    assert_eq!(events[1].summary_tokens_after, estimate_tokens("merged"));
}

#[tokio::test]
async fn custom_memory_never_substitutes_missing_or_ambiguous_input() {
    use ai_agents_memory::{CompressResult, Memory as ExtendedMemory};
    struct Custom(usize, parking_lot::Mutex<Vec<ChatMessage>>);
    #[async_trait::async_trait]
    impl Memory for Custom {
        async fn add_message(&self, m: ChatMessage) -> ai_agents_core::Result<()> {
            self.1.lock().extend(std::iter::repeat_n(m, self.0));
            Ok(())
        }
        async fn get_messages(&self, _: Option<usize>) -> ai_agents_core::Result<Vec<ChatMessage>> {
            Ok(self.1.lock().clone())
        }
        async fn clear(&self) -> ai_agents_core::Result<()> {
            self.1.lock().clear();
            Ok(())
        }
        fn len(&self) -> usize {
            self.1.lock().len()
        }
        async fn restore(&self, s: ai_agents_core::MemorySnapshot) -> ai_agents_core::Result<()> {
            *self.1.lock() = s.messages;
            Ok(())
        }
    }
    #[async_trait::async_trait]
    impl ExtendedMemory for Custom {
        async fn compress(
            &self,
            _: Option<&dyn ai_agents_memory::Summarizer>,
        ) -> ai_agents_core::Result<CompressResult> {
            Ok(CompressResult::Compressed {
                messages_summarized: 1,
                new_summary_length: 12,
                tokens_saved: 0,
            })
        }
    }
    for copies in [0, 2] {
        let model = provider();
        let memory = Arc::new(Custom(copies, Default::default()));
        let (outcome, event) = memory.compress_observed().await.unwrap();
        assert!(matches!(outcome, CompressResult::Compressed { .. }) && event.is_none());
        let agent = AgentBuilder::new()
            .system_prompt("test")
            .llm(model.clone())
            .memory(memory)
            .build()
            .unwrap();
        // A legacy backend may mutate before returning a clear error. Never use it as a transactional reset.
        agent.set_context("keep", serde_json::json!(true)).unwrap();
        let before = agent.session_info();
        assert!(matches!(
            agent.start_new_session().await,
            Err(ai_agents_core::AgentError::MemoryError(_))
        ));
        assert_eq!(agent.session_info(), before);
        assert_eq!(agent.get_context()["keep"], true);
        assert!(matches!(
            agent.chat("same").await,
            Err(ai_agents_core::AgentError::MemoryError(_))
        ));
        assert_eq!(model.call_count(), 0);
    }
}

#[tokio::test]
async fn compression_events_use_comparable_token_estimates() {
    use ai_agents_memory::{CompactingMemory, CompactingMemoryConfig, estimate_tokens};
    let hooks = Arc::new(Events::default());
    let memory = Arc::new(CompactingMemory::new(
        Arc::new(Summary(false)),
        CompactingMemoryConfig {
            compress_threshold: 2,
            max_recent_messages: 1,
            summarize_batch_size: 1,
            ..Default::default()
        },
    ));
    let agent = AgentBuilder::new()
        .system_prompt("base")
        .llm(provider())
        .hooks(hooks.clone())
        .memory(memory.clone())
        .build()
        .unwrap();
    agent.chat("hello").await.unwrap();
    let events = hooks.0.lock();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].summary_tokens_before, estimate_tokens("hello"));
    assert_eq!(
        events[0].summary_tokens_after,
        estimate_tokens(&memory.summary().unwrap())
    );
}

fn provider() -> Arc<MockLLMProvider> {
    let mut mock = MockLLMProvider::new("memory-contract");
    mock.set_response("received");
    Arc::new(mock)
}

#[tokio::test]
async fn current_question_survives_allocation_and_recovery() {
    let question = "CURRENT-17";
    let cost = ai_agents_memory::estimate_message_tokens(&ChatMessage::user(question));
    for stream in [false, true] {
        for recent in [0, 1, cost, 4096] {
            let model = provider();
            let yaml = format!(
                "name: Budget\nsystem_prompt: base\nmemory:\n  token_budget:\n    total: 50000\n    allocation: {{recent_messages: {recent}}}\nerror_recovery:\n  llm:\n    on_context_overflow: {{action: truncate, keep_recent: 0}}\n"
            );
            let memory = Arc::new(ai_agents_memory::InMemoryStore::new(20));
            memory
                .add_message(ChatMessage::user(question))
                .await
                .unwrap();
            memory
                .add_message(ChatMessage::assistant("obsolete ".repeat(1000)))
                .await
                .unwrap();
            let agent = AgentBuilder::from_yaml(&yaml)
                .unwrap()
                .memory(memory)
                .llm(model.clone())
                .max_context_tokens(512)
                .auto_configure_features()
                .unwrap()
                .build()
                .unwrap();
            if stream {
                let mut events = agent.chat_stream_events(question).await.unwrap();
                let mut finals = 0;
                while let Some(event) = events.next().await {
                    match event {
                        ai_agents_runtime::AgentStreamEvent::Final(_) => finals += 1,
                        ai_agents_runtime::AgentStreamEvent::Chunk(
                            ai_agents_runtime::StreamChunk::Error { message },
                        ) => panic!("{message}"),
                        _ => {}
                    }
                }
                assert_eq!(finals, 1);
            } else {
                agent.chat(question).await.unwrap();
            }
            assert_eq!(model.call_count(), 1);
            let request = model.last_call().unwrap();
            assert_eq!(
                request
                    .messages
                    .iter()
                    .filter(|m| m.role == Role::User && m.content == question)
                    .count(),
                1,
                "{stream} {recent}"
            );
            assert!(
                !request
                    .messages
                    .iter()
                    .any(|m| m.content.contains("obsolete"))
            );
        }
    }
}

#[tokio::test]
async fn overflow_counts_live_input_once_in_recent_tail() {
    for keep in [Some(1usize), Some(4), Some(10), None] {
        for action in ["truncate", "summarize"] {
            let memory = Arc::new(ai_agents_memory::InMemoryStore::new(32));
            memory
                .add_message(ChatMessage::assistant("discard ".repeat(1000)))
                .await
                .unwrap();
            for i in 1..keep.unwrap_or(10) {
                memory
                    .add_message(ChatMessage::user(format!("prior-{i}")))
                    .await
                    .unwrap();
            }
            let main = provider();
            let summary = provider();
            let mut registry = ai_agents_llm::LLMRegistry::new();
            registry.register("default", main.clone());
            registry.register("summary", summary.clone());
            let option = keep
                .map(|n| format!(", keep_recent: {n}"))
                .unwrap_or_default();
            let role = if action == "summarize" {
                ", summarizer_llm: summary"
            } else {
                ""
            };
            let yaml = format!(
                "name: Tail\nsystem_prompt: base\nerror_recovery:\n  llm:\n    on_context_overflow: {{action: {action}{role}{option}}}\n"
            );
            let agent = AgentBuilder::from_yaml(&yaml)
                .unwrap()
                .memory(memory)
                .llm_registry(registry)
                .max_context_tokens(512)
                .auto_configure_features()
                .unwrap()
                .build()
                .unwrap();
            agent.chat("current").await.unwrap();
            let request = main.last_call().unwrap();
            assert_eq!(request.messages.last().unwrap().content, "current");
            assert_eq!(
                request
                    .messages
                    .iter()
                    .filter(|m| m.role == Role::User)
                    .count(),
                keep.unwrap_or(10)
            );
            assert!(
                !request
                    .messages
                    .iter()
                    .any(|m| m.content.contains("discard"))
            );
            if action == "summarize" {
                let calls = summary.last_call().unwrap();
                assert!(calls.messages.iter().any(|m| m.content.contains("discard")));
                assert!(
                    !calls.messages.iter().any(
                        |m| m.content.contains("prior-") || m.content.contains("User: current")
                    )
                );
            }
        }
    }
}

#[tokio::test]
async fn overflow_summarizes_only_past_questions() {
    let main = provider();
    let mut summary = MockLLMProvider::new("summary");
    summary.set_response("previous summary");
    let summary = Arc::new(summary);
    let mut registry = ai_agents_llm::LLMRegistry::new();
    registry.register("default", main.clone());
    registry.register("summary", summary.clone());
    let memory = Arc::new(ai_agents_memory::InMemoryStore::new(20));
    memory
        .add_message(ChatMessage::user("OLD-10 ".repeat(1000)))
        .await
        .unwrap();
    let agent=AgentBuilder::from_yaml("name: Limit\nsystem_prompt: base\nerror_recovery:\n  llm:\n    on_context_overflow: {action: summarize, summarizer_llm: summary, max_summary_tokens: 64, keep_recent: 0}\n").unwrap().memory(memory).llm_registry(registry).max_context_tokens(512).auto_configure_features().unwrap().build().unwrap();
    agent.chat("CURRENT-17").await.unwrap();
    assert_eq!(summary.call_count(), 1);
    assert!(
        !summary
            .last_call()
            .unwrap()
            .messages
            .iter()
            .any(|m| m.content.contains("CURRENT-17"))
    );
    assert_eq!(main.call_count(), 1);
    let request = main.last_call().unwrap();
    assert!(
        request
            .messages
            .iter()
            .any(|m| m.content.contains("previous summary"))
    );
    assert_eq!(request.messages.last().unwrap().content, "CURRENT-17");
}

#[tokio::test]
async fn oversized_current_question_is_not_replaced_with_empty_history() {
    let model = provider();
    let agent = AgentBuilder::from_yaml("name: Limit\nsystem_prompt: base\nerror_recovery:\n  llm:\n    on_context_overflow: {action: truncate, keep_recent: 0}\n").unwrap().llm(model.clone()).max_context_tokens(512).auto_configure_features().unwrap().build().unwrap();
    assert!(agent.chat(&"mandatory ".repeat(1000)).await.is_err());
    assert_eq!(model.call_count(), 0);
}

#[cfg(feature = "sqlite")]
mod sqlite {
    use super::*;
    use ai_agents_core::{AgentStorage, FactCategory, KeyFact};
    use ai_agents_storage::SqliteStorage;

    async fn seeded() -> (tempfile::TempDir, Arc<SqliteStorage>) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("facts.db");
        let db = SqliteStorage::new(path.to_str().unwrap()).await.unwrap();
        let mut rows = vec![];
        for (category, text) in [
            (FactCategory::UserPreference, "PREF-17"),
            (FactCategory::UserContext, "CTX-28"),
            (FactCategory::Decision, "DEC-39"),
            (FactCategory::Agreement, "AGR-40"),
            (FactCategory::Custom("theme".into()), "THEME-51"),
        ] {
            rows.push(KeyFact {
                id: text.into(),
                actor_id: Some("one".into()),
                category,
                content: text.into(),
                confidence: 1.0,
                salience: 1.0,
                extracted_at: chrono::Utc::now(),
                last_accessed: None,
                source_message_id: None,
                source_language: None,
            });
        }
        db.save_facts("Demo", "one", &rows).await.unwrap();
        db.close().await;
        (
            dir,
            Arc::new(SqliteStorage::new(path.to_str().unwrap()).await.unwrap()),
        )
    }

    #[tokio::test]
    async fn selected_facts_reach_only_the_intended_request() {
        let (_dir, db) = seeded().await;
        for template in ["actor_facts", "context.actor_facts"] {
            for (selection, expected) in [
                ("{}", "11111"),
                ("{mode: all}", "11111"),
                ("{mode: category}", "00000"),
                ("{mode: category, categories: []}", "00000"),
                ("{mode: category, categories: [user_preference]}", "10000"),
                ("{mode: category, categories: [user_context]}", "01000"),
                (
                    "{mode: category, categories: [preference, context, user_context]}",
                    "11000",
                ),
                (
                    "{mode: category, categories: [decision, agreement, theme]}",
                    "00111",
                ),
                ("{mode: category, categories: [other_theme]}", "00000"),
                ("{mode: on_demand}", "00000"),
            ] {
                let yaml = format!(
                    "name: Demo\nsystem_prompt: 'facts: {{{{ {template} }}}}'\nmemory:\n  token_budget: {{allocation: {{facts: 0}}}}\n  actor_memory:\n    enabled: true\n    injection: {selection}\n"
                );
                let model = provider();
                let agent = AgentBuilder::from_yaml(&yaml)
                    .unwrap()
                    .storage(db.clone())
                    .llm(model.clone())
                    .build()
                    .unwrap();
                agent.init_storage().await.unwrap();
                agent.set_actor_id("one").unwrap();
                agent.chat("QUESTION").await.unwrap();
                assert_eq!(model.call_count(), 1);
                let request = model.last_call().unwrap();
                assert!(
                    request
                        .messages
                        .iter()
                        .any(|m| m.role == Role::User && m.content == "QUESTION")
                );
                for (marker, count) in ["PREF-17", "CTX-28", "DEC-39", "AGR-40", "THEME-51"]
                    .into_iter()
                    .zip(expected.bytes())
                {
                    let actual: usize = request
                        .messages
                        .iter()
                        .map(|m| m.content.matches(marker).count())
                        .sum();
                    assert_eq!(actual, usize::from(count - b'0'), "{selection} {marker}");
                }
                assert_eq!(agent.actor_facts().len(), 5);
            }
        }
        db.close().await;
    }

    #[tokio::test]
    async fn facts_budget_expiry_and_host_values_are_independent() {
        let (_dir, db) = seeded().await;
        let mut expired = db.load_facts("Demo", "one").await.unwrap()[0].clone();
        expired.extracted_at -= chrono::Duration::days(3);
        expired.id = "expired".into();
        expired.content = "EXPIRED-22".into();
        expired.category = FactCategory::UserPreference;
        db.save_facts("Demo", "one", &[expired]).await.unwrap();
        for template in ["actor_facts", "context.actor_facts"] {
            for (actor, inject, budget, host, count) in [
                ("one", true, 3, false, 1),
                ("one", true, 6, false, 2),
                ("two", true, 6, false, 0),
                ("one", false, 6, false, 0),
                ("one", false, 6, true, 0),
            ] {
                let yaml = format!(
                    "name: Demo\nsystem_prompt: 'facts: {{{{ {template} }}}}'\nmemory:\n  token_budget: {{allocation: {{facts: {budget}}}}}\n  facts: {{enabled: true, auto_extract: false, inject_in_context: {inject}}}\n  actor_memory:\n    enabled: true\n    privacy: {{retention_days: 1}}\n    injection: {{mode: category, categories: [user_preference, user_context], max_tokens: 1}}\n"
                );
                let model = provider();
                let agent = AgentBuilder::from_yaml(&yaml)
                    .unwrap()
                    .llm(model.clone())
                    .storage(db.clone())
                    .build()
                    .unwrap();
                agent.set_actor_id(actor).unwrap();
                if host {
                    agent
                        .set_context("actor_facts", serde_json::json!("HOST-62"))
                        .unwrap();
                }
                agent.chat("CHECK").await.unwrap();
                assert_eq!(model.call_count(), 1);
                let request = model.last_call().unwrap();
                assert_eq!(request.messages.last().unwrap().content, "CHECK");
                let prompt = &request.messages[0].content;
                assert_eq!(
                    prompt.matches("PREF-17").count() + prompt.matches("CTX-28").count(),
                    count,
                    "{prompt}"
                );
                assert_eq!(prompt.contains("HOST-62"), host);
                assert!(!prompt.contains("EXPIRED-22") && !prompt.contains("DEC-39"));
            }
        }
        db.close().await;
    }

    #[tokio::test]
    async fn actor_deletion_excludes_pending_relationship_writes_even_after_reset() {
        use ai_agents_relationships::{
            Relationship, RelationshipConfig, RelationshipDimensionDefinition,
            RelationshipEvaluation, RelationshipEvaluatorTrait, RelationshipManager,
        };
        use tokio::sync::Notify;
        #[derive(Default)]
        struct Gate {
            entered: Notify,
            release: Notify,
        }
        #[async_trait::async_trait]
        impl RelationshipEvaluatorTrait for Gate {
            async fn evaluate_turn(
                &self,
                _: &Relationship,
                messages: &[ChatMessage],
                _: &std::collections::HashMap<String, RelationshipDimensionDefinition>,
            ) -> ai_agents_core::Result<RelationshipEvaluation> {
                assert_eq!(messages[0].content, "private input");
                self.entered.notify_one();
                self.release.notified().await;
                Ok(RelationshipEvaluation::default())
            }
        }
        let db = Arc::new(SqliteStorage::in_memory().await.unwrap());
        let gate = Arc::new(Gate::default());
        let config: RelationshipConfig = serde_yaml::from_str(
            "enabled: true\npersistence: {enabled: true}\nauto_update: {enabled: true}",
        )
        .unwrap();
        let manager = Arc::new(
            RelationshipManager::from_config_with_evaluator(config, Some(gate.clone())).unwrap(),
        );
        let agent = AgentBuilder::from_yaml("name: Room\nsystem_prompt: base\nruntime:\n  optimization:\n    enabled: true\n    post_turn:\n      relationships: {mode: background, await_before_next_turn: same_actor}\n").unwrap().llm(provider()).storage(db.clone()).build().unwrap().with_relationships(manager.clone());
        tokio::time::timeout(std::time::Duration::from_secs(10), async {
            agent.chat_as_actor("one", "private input").await.unwrap();
            gate.entered.notified().await;
            agent.reset().await.unwrap();
            assert!(agent.delete_actor_data("one").await.is_err());
            gate.release.notify_one();
            agent.flush_background_tasks_for_actor("one").await.unwrap();
            assert!(db.load_relationship("Room", "one").await.unwrap().is_some());
            agent.delete_actor_data("one").await.unwrap();
            assert!(manager.get("one").is_none());
            assert!(db.load_relationship("Room", "one").await.unwrap().is_none());
        })
        .await
        .unwrap();
        db.close().await;
    }

    #[tokio::test]
    async fn relationship_inputs_follow_actor_without_reset() {
        for mode in ["inline_serial", "background"] {
            let db = Arc::new(SqliteStorage::in_memory().await.unwrap());
            let mut evaluator = MockLLMProvider::new("relationship");
            evaluator.set_response(r#"{"changes":[]}"#);
            let evaluator = Arc::new(evaluator);
            let yaml = format!(
                "name: Room\nsystem_prompt: shared\nmemory:\n  relationships:\n    enabled: true\n    persistence: {{enabled: true}}\n    auto_update: {{enabled: true, llm: router}}\nruntime:\n  optimization:\n    enabled: true\n    post_turn:\n      relationships: {{mode: {mode}}}\n"
            );
            let agent = AgentBuilder::from_yaml(&yaml)
                .unwrap()
                .llm_alias("default", provider())
                .llm_alias("router", evaluator.clone())
                .storage(db.clone())
                .auto_configure_features()
                .unwrap()
                .build()
                .unwrap();
            agent.chat_as_actor("one", "ROOM-10").await.unwrap();
            agent.chat_as_actor("two", "SECOND-20").await.unwrap();
            agent.flush_background_tasks().await.unwrap();
            let calls = evaluator.call_history();
            assert_eq!(calls.len(), 2);
            for (actor, own, other) in [
                ("one", "ROOM-10", "SECOND-20"),
                ("two", "SECOND-20", "ROOM-10"),
            ] {
                let call = calls
                    .iter()
                    .find(|c| c.messages.iter().any(|m| m.content.contains(own)))
                    .unwrap();
                assert!(!call.messages.iter().any(|m| m.content.contains(other)));
                assert!(db.load_relationship("Room", actor).await.unwrap().is_some());
            }
            db.close().await;
        }
    }

    #[tokio::test]
    async fn missing_actor_does_not_reuse_previous_binding() {
        let (_dir, db) = seeded().await;
        let model = provider();
        let agent=AgentBuilder::from_yaml("name: Demo\nsystem_prompt: 'facts: {{ actor_facts }}'\nmemory:\n  actor_memory:\n    enabled: true\n    identification: {method: from_context, context_path: player.id}\n").unwrap().storage(db.clone()).llm(model.clone()).build().unwrap();
        agent.init_storage().await.unwrap();
        for value in [
            serde_json::json!({}),
            serde_json::json!({"id":null}),
            serde_json::json!({"id":17}),
            serde_json::json!({"id":" "}),
        ] {
            agent
                .set_context("player", serde_json::json!({"id":"one"}))
                .unwrap();
            agent.chat("ROOM-10").await.unwrap();
            assert!(
                model.last_call().unwrap().messages[0]
                    .content
                    .contains("PREF-17")
            );
            agent.set_context("player", value).unwrap();
            agent.chat("guest").await.unwrap();
            assert_eq!(agent.actor_id(), None);
            let request = model.last_call().unwrap();
            assert!(
                !request
                    .messages
                    .iter()
                    .any(|m| m.content.contains("PREF-17"))
            );
            assert!(request.messages.iter().any(|m| m.content == "ROOM-10"));
        }
        db.close().await;
    }

    #[tokio::test]
    async fn legacy_import_reopens_without_a_grant_and_file_reports_partial_save() {
        use ai_agents_core::AgentSnapshot;
        use ai_agents_runtime::spawner::NamespacedStorage;
        use ai_agents_storage::{FileStorage, SqliteMetadata};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("legacy.db");
        let db = Arc::new(SqliteStorage::new(path.to_str().unwrap()).await.unwrap());
        let mut old = AgentSnapshot::new("Reviewer".into());
        old.memory
            .messages
            .push(ChatMessage::user("verified question"));
        db.save_with_metadata("worker/review", &old, &SqliteMetadata::default())
            .await
            .unwrap();
        let child = NamespacedStorage::new(db.clone(), "worker");
        assert!(child.load("review").await.is_err());
        assert!(child.list_sessions().await.unwrap().is_empty());
        let child = child.with_verified_legacy("review", old.clone());
        let imported = child.load("review").await.unwrap().unwrap();
        child.save("review", &imported).await.unwrap();
        db.close().await;
        let db = Arc::new(SqliteStorage::new(path.to_str().unwrap()).await.unwrap());
        assert!(db.load("worker/review").await.unwrap().is_none());
        let child = NamespacedStorage::new(db.clone(), "worker");
        assert_eq!(
            child.load("review").await.unwrap().unwrap().memory.messages[0].content,
            "verified question"
        );
        db.close().await;
        let file = Arc::new(FileStorage::new(dir.path().join("file")));
        file.save("worker/review", &old).await.unwrap();
        let child = NamespacedStorage::new(file.clone(), "worker")
            .with_verified_legacy("review", old.clone());
        let error = child.save("review", &old).await.unwrap_err();
        assert!(error.to_string().contains("current child saved"));
        assert!(file.load("worker/review").await.unwrap().is_some());
        assert!(
            NamespacedStorage::new(file, "worker")
                .load("review")
                .await
                .unwrap()
                .is_some()
        );
    }

    #[tokio::test]
    async fn confirmed_legacy_row_migrates_but_an_intervening_replacement_survives() {
        use ai_agents_core::AgentSnapshot;
        use ai_agents_runtime::spawner::NamespacedStorage;
        let db = Arc::new(SqliteStorage::in_memory().await.unwrap());
        let old = AgentSnapshot::new("old-name".into());
        db.save("worker/review", &old).await.unwrap();
        let child = NamespacedStorage::new(db.clone(), "worker")
            .with_verified_legacy("review", old.clone());
        let next = AgentSnapshot::new("different-name".into());
        child.save("review", &next).await.unwrap();
        assert!(db.load("worker/review").await.unwrap().is_none());
        assert_eq!(
            child.load("review").await.unwrap().unwrap().agent_id,
            "different-name"
        );
        let mut replacement = old.clone();
        replacement
            .memory
            .messages
            .push(ChatMessage::user("replacement"));
        db.save("worker/review", &replacement).await.unwrap();
        assert!(db.remove_legacy_child("worker/review", &old).await.is_err());
        assert!(child.delete("review").await.is_err());
        assert_eq!(
            db.load("worker/review")
                .await
                .unwrap()
                .unwrap()
                .memory
                .messages[0]
                .content,
            "replacement"
        );
        assert_eq!(
            child.load("review").await.unwrap().unwrap().agent_id,
            "different-name"
        );
        db.close().await;
    }

    #[tokio::test]
    async fn delayed_extraction_cannot_consume_the_next_actors_pending_input() {
        use ai_agents_facts::{CategoryDefinition, FactExtractor, FactStore, FactsConfig};
        use tokio::sync::Notify;
        #[derive(Default)]
        struct Delayed {
            started: Notify,
            release: Notify,
            other: parking_lot::Mutex<Vec<Vec<String>>>,
        }
        #[async_trait::async_trait]
        impl FactExtractor for Delayed {
            async fn extract(
                &self,
                messages: &[ChatMessage],
                _: &[KeyFact],
                actor: Option<&str>,
                _: &[CategoryDefinition],
            ) -> ai_agents_core::Result<Vec<KeyFact>> {
                if actor == Some("one") {
                    self.started.notify_one();
                    self.release.notified().await;
                    return Ok(vec![KeyFact {
                        id: "private".into(),
                        actor_id: Some("one".into()),
                        category: FactCategory::Decision,
                        content: "private decision".into(),
                        confidence: 1.0,
                        salience: 1.0,
                        extracted_at: chrono::Utc::now(),
                        last_accessed: None,
                        source_message_id: None,
                        source_language: None,
                    }]);
                }
                self.other
                    .lock()
                    .push(messages.iter().map(|m| m.content.clone()).collect());
                Ok(vec![])
            }
        }
        let db = Arc::new(SqliteStorage::in_memory().await.unwrap());
        let delayed = Arc::new(Delayed::default());
        let config = FactsConfig {
            enabled: true,
            auto_extract: true,
            ..Default::default()
        };
        let agent=AgentBuilder::from_yaml("name: Room\nsystem_prompt: shared\nruntime:\n  optimization:\n    enabled: true\n    post_turn:\n      facts: {mode: background, await_before_next_turn: same_actor}\n").unwrap().llm(provider()).storage(db.clone()).build().unwrap().with_facts(Arc::new(FactStore::new(db.clone(),"Room".into(),config.clone())),Some(delayed.clone()),None,Some(config));
        tokio::time::timeout(std::time::Duration::from_secs(10), async {
            agent.chat_as_actor("one", "FIRST").await.unwrap();
            delayed.started.notified().await;
            assert!(
                agent.delete_actor_data("one").await.is_err(),
                "must not acknowledge deletion ahead of a pending write"
            );
            agent.delete_actor_data("unrelated").await.unwrap();
            agent.chat_as_actor("two", "SECOND").await.unwrap();
            agent.flush_background_tasks_for_actor("two").await.unwrap();
            delayed.release.notify_one();
            agent.flush_background_tasks().await.unwrap();
            agent.chat_as_actor("two", "THIRD").await.unwrap();
            agent.flush_background_tasks().await.unwrap();
        })
        .await
        .unwrap();
        assert_eq!(db.load_facts("Room", "one").await.unwrap().len(), 1);
        assert!(db.load_facts("Room", "two").await.unwrap().is_empty());
        let captured = delayed.other.lock().clone();
        assert_eq!(captured.len(), 2);
        assert!(captured[0].iter().any(|s| s == "SECOND"));
        assert!(!captured[1].iter().any(|s| s == "SECOND"));
        assert!(captured[1].iter().any(|s| s == "THIRD"));
        assert!(!captured.iter().flatten().any(|s| s == "FIRST"));
        agent.delete_actor_data("one").await.unwrap();
        agent.set_actor_id("one").unwrap();
        assert!(agent.actor_facts().is_empty());
        assert!(db.load_facts("Room", "one").await.unwrap().is_empty());
        db.close().await;
    }

    #[tokio::test]
    async fn incremental_facts_distinguish_empty_from_failed_input() {
        for (reply, retry) in [("[]", false), ("not json", true), ("[{}]", true)] {
            let db = Arc::new(SqliteStorage::in_memory().await.unwrap());
            let mut model = MockLLMProvider::new("facts");
            model.set_response(reply);
            let model = Arc::new(model);
            let agent = AgentBuilder::from_yaml("name: Room\nsystem_prompt: shared\nmemory:\n  facts: {enabled: true, extractor_llm: facts}\n").unwrap()
                .llm(provider()).llm_alias("facts", model.clone()).storage(db.clone())
                .auto_configure_features().unwrap().build().unwrap();
            agent.init_storage().await.unwrap();
            agent.set_actor_id("one").unwrap();
            agent.chat("FIRST-29").await.unwrap();
            agent.chat("NEXT-63").await.unwrap();
            assert_eq!(model.call_count(), 2);
            let call = model.last_call().unwrap();
            assert!(call.messages.iter().any(|m| m.content.contains("NEXT-63")));
            assert_eq!(
                call.messages.iter().any(|m| m.content.contains("FIRST-29")),
                retry,
                "{reply}"
            );
            db.close().await;
        }
    }

    #[tokio::test]
    async fn extraction_stays_in_the_current_actor_span() {
        let db = Arc::new(SqliteStorage::in_memory().await.unwrap());
        let mut registry = ai_agents_llm::LLMRegistry::new();
        let mut router = MockLLMProvider::new("facts");
        router.set_response("[]");
        let router = Arc::new(router);
        registry.register("router", router.clone());
        let main = provider();
        registry.register("default", main.clone());
        let agent=AgentBuilder::from_yaml("name: Room\nsystem_prompt: shared\nmemory:\n  facts: {enabled: true, auto_extract: true, extractor_llm: router}\n").unwrap().llm_registry(registry).storage(db.clone()).build().unwrap();
        agent.init_storage().await.unwrap();
        agent.set_actor_id("one").unwrap();
        agent.chat("ROOM-10").await.unwrap();
        agent.chat_as_actor("two", "SECOND-20").await.unwrap();
        assert_eq!(agent.actor_id().as_deref(), Some("one"));
        assert!(
            main.last_call()
                .unwrap()
                .messages
                .iter()
                .any(|m| m.content == "ROOM-10")
        );
        assert_eq!(router.call_count(), 2);
        let second = router.last_call().unwrap();
        assert!(
            second
                .messages
                .iter()
                .any(|m| m.content.contains("SECOND-20"))
        );
        assert!(
            !second
                .messages
                .iter()
                .any(|m| m.content.contains("ROOM-10"))
        );
        agent.chat("RETURN-30").await.unwrap();
        agent.extract_facts(10).await.unwrap();
        let last = router.last_call().unwrap();
        assert!(
            last.messages
                .iter()
                .any(|m| m.content.contains("RETURN-30"))
        );
        assert!(
            !last
                .messages
                .iter()
                .any(|m| m.content.contains("SECOND-20"))
        );
        db.close().await;
    }

    #[tokio::test]
    async fn migration_rechecks_ownership_and_current_keys_are_not_parent_aliases() {
        use ai_agents_core::{AgentSnapshot, SessionMetadata};
        use ai_agents_runtime::spawner::NamespacedStorage;
        let db = Arc::new(SqliteStorage::in_memory().await.unwrap());
        let old = AgentSnapshot::new("old-name".into());
        db.save("worker/review", &old).await.unwrap();
        let child = NamespacedStorage::new(db.clone(), "worker")
            .with_verified_legacy("review", old.clone());
        assert_eq!(
            child.load("review").await.unwrap().unwrap().agent_id,
            "old-name"
        );
        let metadata = SessionMetadata {
            tags: vec!["parent".into()],
            ttl_seconds: Some(600),
            ..Default::default()
        };
        db.save_snapshot_with_metadata("worker/review", &old, &metadata)
            .await
            .unwrap();
        assert!(child.load("review").await.is_err());
        let next = AgentSnapshot::new("Reviewer".into());
        assert!(
            child
                .save_snapshot_with_metadata("review", &next, &SessionMetadata::default())
                .await
                .is_err()
        );
        assert_eq!(
            db.load_metadata("worker/review")
                .await
                .unwrap()
                .unwrap()
                .tags,
            metadata.tags
        );
        assert_eq!(
            child.load("review").await.unwrap().unwrap().agent_id,
            "Reviewer"
        );
        let key = "a7ns1_session_776f726b6572_726576696577";
        let parent = AgentBuilder::from_yaml("name: Parent\nsystem_prompt: base")
            .unwrap()
            .storage(db.clone())
            .llm(provider())
            .build()
            .unwrap();
        parent.init_storage().await.unwrap();
        assert!(parent.load_session(key).await.is_err());
        assert!(parent.save_session(key).await.is_err());
        assert!(parent.delete_session(key).await.is_err());
        assert!(
            !parent
                .list_sessions()
                .await
                .unwrap()
                .iter()
                .any(|s| s == key)
        );
        assert_eq!(
            child.load("review").await.unwrap().unwrap().agent_id,
            "Reviewer"
        );
        db.close().await;
    }

    #[tokio::test]
    async fn local_image_group_cannot_retire_an_unverified_same_agent_text_row() {
        use ai_agents_runtime::spawner::{AgentRegistry, AgentSpawner};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("review.db");
        let db = Arc::new(SqliteStorage::new(path.to_str().unwrap()).await.unwrap());
        let parent = AgentBuilder::from_yaml("name: Parent\nsystem_prompt: base\nattachments: {images: {retention: persistent, store: {kind: session}}}").unwrap()
            .llm(provider()).storage(db.clone()).build().unwrap().with_spawner_handles(
                Arc::new(AgentSpawner::new().with_shared_storage(db.clone())), Arc::new(AgentRegistry::new()));
        parent.enable_image_storage("local", None).unwrap();
        parent.allow_local_child_sessions().unwrap();
        let mut root = parent.save_state().await.unwrap();
        root.spawned_agents = Some(vec![ai_agents_core::SpawnedAgentEntry {
            id: "worker".into(),
            name: "Reviewer".into(),
            spec_yaml: "name: Reviewer\nsystem_prompt: base".into(),
        }]);
        db.save("review", &root).await.unwrap();
        let foreign = ai_agents_core::AgentSnapshot::new("Reviewer".into());
        db.save_snapshot_with_metadata(
            "worker/review",
            &foreign,
            &ai_agents_core::SessionMetadata {
                tags: vec!["keep".into()],
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert!(parent.delete_session_full("review").await.is_err());
        assert!(db.load("review").await.unwrap().is_some());
        assert_eq!(
            db.load_metadata("worker/review")
                .await
                .unwrap()
                .unwrap()
                .tags,
            ["keep"]
        );
        db.close().await;
    }

    #[tokio::test]
    async fn ordinary_row_at_an_encoded_key_is_not_a_child() {
        use ai_agents_core::{AgentSnapshot, SessionFilter, SessionMetadata};
        use ai_agents_runtime::spawner::NamespacedStorage;
        let db = Arc::new(SqliteStorage::in_memory().await.unwrap());
        let key = "a7ns1_session_776f726b6572_726576696577";
        let parent = AgentSnapshot::new("parent".into());
        let metadata = SessionMetadata {
            actor_id: Some("owner".into()),
            tags: vec!["not-child".into()],
            ttl_seconds: Some(60),
            ..Default::default()
        };
        db.save_snapshot_with_metadata(key, &parent, &metadata)
            .await
            .unwrap();
        let child = NamespacedStorage::new(db.clone(), "worker");
        assert!(child.list_sessions().await.unwrap().is_empty());
        assert!(
            child
                .list_sessions_filtered(&SessionFilter::default())
                .await
                .unwrap()
                .is_empty()
        );
        assert!(child.load_session_record("review").await.is_err());
        assert!(child.load_metadata("review").await.is_err());
        let next = AgentSnapshot::new("worker".into());
        assert!(child.save("review", &next).await.is_err());
        assert!(
            child
                .save_snapshot_with_metadata("review", &next, &metadata)
                .await
                .is_err()
        );
        assert!(child.delete("review").await.is_err());
        let record = db.load_session_record(key).await.unwrap().unwrap();
        assert_eq!(
            serde_json::to_value(record).unwrap(),
            serde_json::to_value((parent, metadata)).unwrap()
        );
        db.close().await;
    }

    #[tokio::test]
    async fn ordinary_parent_is_not_a_legacy_child() {
        use ai_agents_runtime::spawner::NamespacedStorage;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sessions.db");
        let db = Arc::new(SqliteStorage::new(path.to_str().unwrap()).await.unwrap());
        let parent = AgentBuilder::from_yaml("name: Parent\nsystem_prompt: test")
            .unwrap()
            .storage(db.clone())
            .llm(provider())
            .build()
            .unwrap();
        parent.init_storage().await.unwrap();
        parent.set_actor_id("owner").unwrap();
        parent.chat("parent-only").await.unwrap();
        parent.save_session("worker/review").await.unwrap();
        let child = NamespacedStorage::new(db.clone(), "worker");
        let original = db
            .load_session_record("worker/review")
            .await
            .unwrap()
            .unwrap();
        let read = child.load("review").await;
        let listed = child.list_sessions().await.unwrap();
        assert!(child.delete("review").await.is_err());
        let unchanged = |row| {
            assert_eq!(
                serde_json::to_value(&original).unwrap(),
                serde_json::to_value(row).unwrap()
            )
        };
        unchanged(
            db.load_session_record("worker/review")
                .await
                .unwrap()
                .unwrap(),
        );
        child
            .save(
                "review",
                &ai_agents_core::AgentSnapshot::new("Reviewer".into()),
            )
            .await
            .unwrap();
        unchanged(
            db.load_session_record("worker/review")
                .await
                .unwrap()
                .unwrap(),
        );
        child.delete("review").await.unwrap();
        db.close().await;
        let db = SqliteStorage::new(path.to_str().unwrap()).await.unwrap();
        unchanged(
            db.load_session_record("worker/review")
                .await
                .unwrap()
                .unwrap(),
        );
        assert!(!matches!(read, Ok(Some(_))));
        assert!(listed.is_empty());
        db.close().await;
    }
}
