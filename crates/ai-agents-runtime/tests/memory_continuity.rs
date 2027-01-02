//! Request-level probes use separate providers so auxiliary calls cannot satisfy main-request assertions.

use ai_agents_core::{ChatMessage, FinishReason, LLMResponse, Memory};
use ai_agents_llm::mock::MockLLMProvider;
use ai_agents_memory::{
    CompactingMemory, CompactingMemoryConfig, LLMSummarizer, Memory as ExtendedMemory,
};
use ai_agents_runtime::{
    Agent, AgentBuilder,
    spec::{CompactionPolicy, PreparedAgentSpec},
};
use futures::StreamExt;
use std::sync::Arc;

// Keep every role separately observable; one canned final answer cannot prove compaction.
fn model(name: &str, response: &str) -> Arc<MockLLMProvider> {
    let mut model = MockLLMProvider::new(name);
    model.set_response(response);
    Arc::new(model)
}

// A source-only policy must neither break old literals nor disappear into an unqualified typed host.
#[test]
fn compaction_configuration_requires_an_explicit_valid_policy() {
    use ai_agents_runtime::autonomy::TaskHostScope;
    let base = "name: Memory\nsystem_prompt: base\nmemory:\n  type: compacting\n";
    let old = PreparedAgentSpec::from_yaml_strict(base).unwrap();
    let configured = PreparedAgentSpec::from_yaml_strict(&format!(
        "{base}  max_summary_length: 25000\n  compress_at_context_percent: 80\n"
    ))
    .unwrap();
    assert_eq!(
        configured.compaction_policy(),
        CompactionPolicy {
            max_summary_length: Some(25000),
            compress_at_context_percent: Some(80)
        }
    );
    assert!(configured.clone().try_into_spec().is_err());
    let identity = |p| {
        TaskHostScope::from_prepared_spec(p, std::path::Path::new("."), None)
            .unwrap()
            .identity()
            .to_string()
    };
    assert_ne!(identity(&old), identity(&configured));
    assert_eq!(
        identity(&configured),
        identity(
            &old.clone()
                .with_compaction_policy(configured.compaction_policy())
                .unwrap()
        )
    );
    assert_eq!(
        old.spec().memory.to_compacting_config().max_summary_length,
        2000
    );
    for field in [
        "compress_at_context_percent: 0",
        "compress_at_context_percent: 100",
        "compress_at_context_percent: '80'",
        "max_summary_length: null",
        "max_summary_length: -1",
        "max_summary_length: 0",
        "max_summary_length: 2.5",
        "max_summary_length: 18446744073709551616",
        "compress_at_context_percent: 80\n  unrelated: true",
    ] {
        assert!(
            AgentBuilder::from_yaml(&format!("{base}  {field}\n")).is_err(),
            "{field}"
        );
    }
    assert!(
        AgentBuilder::from_yaml(
            "name: Test\nsystem_prompt: base\nmemory: {type: in-memory, max_summary_length: 100}"
        )
        .is_err()
    );
}

// Test actual YAML construction, including the distinction between Unicode scalars and UTF-8 bytes.
#[tokio::test]
async fn summary_length_applies_to_the_stored_text() {
    for limit in [2000usize, 8000, 25000] {
        for length in [limit - 1, limit, limit + 1] {
            for glyph in ["a", "한"] {
                let yaml = format!(
                    "name: Retention\nsystem_prompt: test\nmemory: {{type: compacting, max_summary_length: {limit}, compress_threshold: 2, max_recent_messages: 1, summarize_batch_size: 1, summarizer_llm: summary}}\n"
                );
                let agent = AgentBuilder::from_yaml(&yaml)
                    .unwrap()
                    .llm_alias("default", model("main", "answer"))
                    .llm_alias("summary", model("summary", &glyph.repeat(length)))
                    .build()
                    .unwrap();
                agent.chat("original").await.unwrap();
                let ctx = agent.memory_context().await.unwrap();
                assert_eq!(ctx.summary.unwrap(), glyph.repeat(length.min(limit)));
                assert_eq!(ctx.summarized_count, 1);
            }
        }
    }
}

// Calibrate against the exact first prompt so formatting changes cannot move the intended boundary.
#[tokio::test]
async fn request_pressure_uses_the_next_input_and_keeps_storage_intact() {
    for streaming in [false, true] {
        for used in [799u32, 800, 801] {
            let main = model("main", "first answer");
            let summary = model("summary", "retained constraint");
            let agent = AgentBuilder::from_yaml("name: Pressure\nsystem_prompt: test\nmax_context_tokens: 1000\nmemory: {type: compacting, compress_at_context_percent: 80, summarizer_llm: summary}\n").unwrap()
                .llm_alias("default", main.clone()).llm_alias("summary", summary.clone()).build().unwrap();
            agent.chat(&"earlier constraint ".repeat(48)).await.unwrap();
            let first = main.last_call().unwrap();
            let fixed = first
                .messages
                .iter()
                .map(ai_agents_memory::estimate_message_tokens)
                .sum::<u32>()
                + ai_agents_memory::estimate_message_tokens(&ChatMessage::assistant(
                    "first answer",
                ))
                + 4;
            let question = "q".repeat(((used - fixed) * 4) as usize);
            if streaming {
                let events = agent
                    .chat_stream_events(&question)
                    .await
                    .unwrap()
                    .collect::<Vec<_>>()
                    .await;
                assert!(!events.is_empty());
            } else {
                agent.chat(&question).await.unwrap();
            }
            assert_eq!(main.call_count(), 2);
            let last = main.last_call().unwrap();
            assert_eq!(
                summary.call_count(),
                usize::from(used >= 800),
                "{used} stream={streaming}"
            );
            assert_eq!(
                last.messages
                    .iter()
                    .filter(|m| m.content == question)
                    .count(),
                1
            );
            if used >= 800 {
                let aux = summary.last_call().unwrap();
                assert!(aux.messages[0].content.contains("earlier constraint"));
                assert!(!aux.messages[0].content.contains(&question));
                assert!(
                    last.messages
                        .iter()
                        .any(|m| m.content.contains("retained constraint"))
                );
            }
            let context = agent.memory_context().await.unwrap();
            assert_eq!(context.messages.len(), 4);
            assert_eq!(context.summarized_count, 0);
        }
    }
}

// The active destination, not the primary or summary model, supplies the smaller usable window.
#[tokio::test]
async fn fallback_rechecks_limit_before_dispatch() {
    for streaming in [false, true] {
        let mut main = MockLLMProvider::new("primary");
        main.set_response("answer");
        let mut backup = MockLLMProvider::new("backup");
        backup.set_response("backup answer");
        backup.set_input_token_limit(Some(512));
        let summary = model("summary", "prior constraint");
        let agent = AgentBuilder::from_yaml("name: Switch\nsystem_prompt: test\nmax_context_tokens: 1000000\nmemory: {type: compacting, summarizer_llm: summary, compress_at_context_percent: 80}\nerror_recovery:\n  default: {max_retries: 0}\n  llm:\n    on_failure: {action: fallback_llm, fallback_llm: backup}\n").unwrap()
            .llm_alias("default", Arc::new(main.clone())).llm_alias("backup", Arc::new(backup.clone())).llm_alias("summary",summary.clone()).auto_configure_features().unwrap().build().unwrap();
        agent.chat(&"previous".repeat(320)).await.unwrap();
        main.set_error("outage");
        if streaming {
            let _ = agent
                .chat_stream_events("latest")
                .await
                .unwrap()
                .collect::<Vec<_>>()
                .await;
        } else {
            agent.chat("latest").await.unwrap();
        }
        assert_eq!(backup.call_count(), 1);
        assert_eq!(summary.call_count(), 1);
        let request = backup.last_call().unwrap();
        assert!(
            request
                .messages
                .iter()
                .any(|m| m.content.contains("prior constraint"))
        );
        assert_eq!(request.messages.last().unwrap().content, "latest");
    }
}

// Current-only and protected-only pressure must not authorize a destructive or futile model call.
#[tokio::test]
async fn current_input_never_becomes_summary_material() {
    let main = model("main", "ok");
    let summary = model("summary", "unused");
    let agent = AgentBuilder::from_yaml("name: Protect\nsystem_prompt: test\nmax_context_tokens: 500\nmemory: {type: compacting, max_recent_messages: 2, summarizer_llm: summary, compress_at_context_percent: 70}").unwrap()
        .llm_alias("default", main.clone()).llm_alias("summary", summary.clone()).build().unwrap();
    agent.chat(&"q".repeat(1500)).await.unwrap();
    assert!(agent.chat(&"q".repeat(2500)).await.is_err());
    assert_eq!(main.call_count(), 1);
    assert_eq!(summary.call_count(), 0);
}

// A scoped session may disclose an acknowledged exchange. Task-only must not use it or another run's summary.
#[tokio::test]
async fn admitted_task_history_is_selected_before_summarization() {
    use ai_agents_runtime::autonomy::TaskRunStatus;
    for policy in ["session", "task_only"] {
        let main = model("main", "done");
        let summary = model("summary", "allowed historical note");
        let yaml = format!(
            "name: Scope\nsystem_prompt: base\nmax_context_tokens: 8192\nmemory: {{type: compacting, summarizer_llm: summary, compress_at_context_percent: 25}}\nautonomy: {{enabled: true, conversation_context: {policy}, completion: {{response_contains: done}}}}\n"
        );
        let agent = AgentBuilder::from_yaml(&yaml)
            .unwrap()
            .llm_alias("default", main.clone())
            .llm_alias("summary", summary.clone())
            .build()
            .unwrap();
        let first = format!("prior-objective {}", "a".repeat(8500));
        let first_run = agent.run_task(&first, None).await.unwrap().run;
        assert_eq!(
            first_run.status,
            TaskRunStatus::Completed,
            "{:?}",
            first_run.stop_reason
        );
        assert_eq!(summary.call_count(), 0);
        assert_eq!(
            agent
                .run_task("current-objective", None)
                .await
                .unwrap()
                .run
                .status,
            TaskRunStatus::Completed
        );
        assert_eq!(summary.call_count(), usize::from(policy == "session"));
        if let Some(aux) = summary.last_call() {
            let input = &aux.messages[0].content;
            assert!(input.contains("prior-objective"));
            assert!(!input.contains("current-objective") && !input.contains("Autonomy controller"));
        }
        let request = main.last_call().unwrap();
        assert!(
            request
                .messages
                .iter()
                .any(|m| m.content.contains("current-objective"))
        );
        assert_eq!(
            request
                .messages
                .iter()
                .any(|m| m.content.contains("allowed historical note")),
            policy == "session"
        );
        assert!(
            !request
                .messages
                .iter()
                .any(|m| m.content.contains("prior-objective"))
        );
        assert!(
            agent
                .memory_context()
                .await
                .unwrap()
                .messages
                .iter()
                .any(|m| m.content == first)
        );
    }
}

// The count-only path is covered by rolling compression. Explicit pressure must not inherit its count trigger.
#[tokio::test]
async fn count_and_pressure_share_a_single_projection() {
    for (threshold, percent, expected) in [
        ("", 80, 0),
        (", compress_threshold: 2", 80, 1),
        (", compress_threshold: 2", 10, 1),
    ] {
        let main = model("main", "answer");
        let summary = model("summary", "short");
        let yaml = format!(
            "name: Combined\nsystem_prompt: base\nmax_context_tokens: 1000\nmemory: {{type: compacting, summarizer_llm: summary, compress_at_context_percent: {percent}{threshold}}}\n"
        );
        let agent = AgentBuilder::from_yaml(&yaml)
            .unwrap()
            .llm_alias("default", main.clone())
            .llm_alias("summary", summary.clone())
            .build()
            .unwrap();
        agent.chat(&"earlier".repeat(80)).await.unwrap();
        assert_eq!(summary.call_count(), 0);
        agent.chat("latest").await.unwrap();
        assert_eq!(summary.call_count(), expected);
        if expected == 0 {
            for _ in 0..16 {
                agent.chat("q").await.unwrap();
            }
            assert_eq!(summary.call_count(), 0);
        }
    }
}

// A generated replacement that costs more must not erase originals or start an infinite loop.
#[tokio::test]
async fn no_progress_and_auxiliary_limit_retain_originals() {
    for cap in [None, Some(8)] {
        let main = model("main", "answer");
        let mut helper = MockLLMProvider::new("summary");
        helper.set_input_token_limit(cap);
        helper.set_response("big".repeat(600));
        let summary = Arc::new(helper);
        let agent = AgentBuilder::from_yaml("name: Progress\nsystem_prompt: base\nmax_context_tokens: 1000\nmemory: {type: compacting, summarizer_llm: summary, compress_at_context_percent: 10}\n").unwrap()
            .llm_alias("default", main.clone()).llm_alias("summary", summary.clone()).build().unwrap();
        let old = "original".repeat(75);
        agent.chat(&old).await.unwrap();
        agent.chat("question").await.unwrap();
        assert_eq!(summary.call_count(), usize::from(cap.is_none()));
        assert!(
            main.last_call()
                .unwrap()
                .messages
                .iter()
                .any(|m| m.content == old)
        );
    }
}

// A reused chat projection must be invalidated by the existing session lifetime boundaries.
#[tokio::test]
async fn chat_projection_does_not_survive_a_new_session_or_reset() {
    let main = model("main", "answer");
    let summary = model("summary", "short");
    let agent = AgentBuilder::from_yaml("name: Retain\nsystem_prompt: base\nmax_context_tokens: 1000\nmemory: {type: compacting, summarizer_llm: summary, compress_at_context_percent: 50}\n").unwrap()
        .llm_alias("default", main.clone()).llm_alias("summary", summary.clone()).build().unwrap();
    for expected in 1..=3 {
        agent.chat(&"original".repeat(270)).await.unwrap();
        agent.chat("second").await.unwrap();
        agent.chat("third").await.unwrap();
        assert_eq!(summary.call_count(), expected);
        assert!(
            main.last_call()
                .unwrap()
                .messages
                .iter()
                .any(|m| m.content.contains("short"))
        );
        if expected == 1 {
            agent.start_new_session().await.unwrap();
        } else {
            agent.reset().await.unwrap();
        }
        assert!(agent.memory_context().await.unwrap().is_empty());
    }
}

// Failure while preparing a model request must not send a partial replacement or commit a success.
#[tokio::test]
async fn incomplete_temporary_response_never_replaces_the_prefix() {
    for mode in ["compress_at_context_percent: 40", "compress_threshold: 100"] {
        let main = model("main", "ok");
        let mut aux = MockLLMProvider::new("summary");
        aux.add_response(LLMResponse::new("partial", FinishReason::Length));
        let summary = Arc::new(aux);
        let yaml = format!(
            "name: Partial\nsystem_prompt: base\nmax_context_tokens: 1000\nmemory: {{type: compacting, summarizer_llm: summary, {mode}}}\nerror_recovery:\n  llm:\n    on_context_overflow: {{action: summarize, summarizer_llm: summary, keep_recent: 0}}\n"
        );
        let agent = AgentBuilder::from_yaml(&yaml)
            .unwrap()
            .llm_alias("default", main.clone())
            .llm_alias("summary", summary.clone())
            .auto_configure_features()
            .unwrap()
            .build()
            .unwrap();
        agent.chat(&"old".repeat(900)).await.unwrap();
        assert!(agent.chat(&"new".repeat(600)).await.is_err());
        assert_eq!(main.call_count(), 1);
        assert_eq!(summary.call_count(), 1);
        assert!(
            !summary.last_call().unwrap().messages[0]
                .content
                .contains("newnew")
        );
        assert_eq!(agent.memory_context().await.unwrap().summarized_count, 0);
    }
}

// A storage budget includes the fixed summary, and an impossible trim cannot drain every message first.
#[tokio::test]
async fn budget_trimming_is_minimal_and_non_destructive_when_impossible() {
    let compact = CompactingMemory::with_default_config(Arc::new(ai_agents_memory::NoopSummarizer));
    let mut snapshot = compact.snapshot().await.unwrap();
    snapshot.summary = Some("s".repeat(80));
    snapshot.summarized_count = 5;
    snapshot.messages = vec![
        ChatMessage::user("x".repeat(384)),
        ChatMessage::assistant("tail"),
    ];
    compact.restore(snapshot).await.unwrap();
    assert!(compact.trim_to_budget(19).await.is_err());
    assert_eq!(compact.len(), 2);
    assert_eq!(compact.trim_to_budget(25).await.unwrap(), 1);
    assert_eq!(compact.stored_tokens().await.unwrap(), 25);
    assert_eq!(compact.summarized_count(), 5);
    assert!(compact.compression_history().is_empty());
}

// A task may see two short messages while the backing store still exceeds both the count and token thresholds.
// Neither the first count batch nor a subsequent budget batch may disclose a different run's input.
#[tokio::test]
async fn scoped_storage_pressure_never_summarizes_hidden_history() {
    use ai_agents_runtime::autonomy::TaskRunStatus;
    for scope in [
        "conversation_context: task_only\n",
        "conversation_context: session\n",
        "",
    ] {
        for percent in ["", "  compress_at_context_percent: 80\n"] {
            // Only count-based unscoped turns run rolling compression on this store.
            if scope.is_empty() && !percent.is_empty() {
                continue;
            }
            for total in [180, 4096] {
                let main = model("main", "done");
                let helper = model("helper", "small");
                let yaml = format!(
                    "name: Scoped\nsystem_prompt: base\nmemory:\n  type: compacting\n{percent}  summarizer_llm: helper\n  max_recent_messages: 8\n  compress_threshold: 8\n  summarize_batch_size: 4\n  token_budget: {{total: {total}, overflow_strategy: summarize_more}}\nautonomy:\n  enabled: true\n  completion: {{response_contains: done}}\n  {scope}"
                );
                let agent = AgentBuilder::from_yaml(&yaml)
                    .unwrap()
                    .llm_alias("default", main.clone())
                    .llm_alias("helper", helper.clone())
                    .build()
                    .unwrap();
                let mut snapshot = agent.save_state().await.unwrap();
                for i in 0..12 {
                    let mut message =
                        ChatMessage::user(format!("private-{}-{}", i / 4, "x".repeat(104)));
                    message.provenance = Some(
                        serde_json::from_value(serde_json::json!({"run_id":"other-run"})).unwrap(),
                    );
                    snapshot.memory.messages.push(message);
                }
                agent.restore_state(snapshot).await.unwrap();
                let run = agent.run_task("new objective", None).await.unwrap().run;
                let calls = helper.call_history();
                let ctx = agent.memory_context().await.unwrap();
                assert_eq!(main.call_count(), 1);
                assert_eq!(run.counters.llm_attempts, 1 + calls.len() as u64);
                if scope.is_empty() {
                    assert_eq!(run.status, TaskRunStatus::Completed);
                    assert_eq!(calls.len(), if total == 180 { 3 } else { 1 });
                    assert!(calls[0].messages[0].content.contains("private-0"));
                    if total == 180 {
                        assert!(calls[1].messages[0].content.contains("private-1"));
                        assert!(calls[2].messages[0].content.contains("small"));
                    }
                    assert_eq!(ctx.summarized_count, if total == 180 { 8 } else { 4 });
                    assert!(ctx.estimated_tokens() <= total);
                    continue;
                }
                assert!(
                    !main
                        .last_call()
                        .unwrap()
                        .messages
                        .iter()
                        .any(|m| m.content.contains("private-"))
                );
                assert!(
                    calls.is_empty(),
                    "scope={scope}, policy={percent}, budget={total}, calls={}, first={}, second={}",
                    calls.len(),
                    calls
                        .iter()
                        .any(|c| c.messages[0].content.contains("private-0")),
                    calls
                        .iter()
                        .any(|c| c.messages[0].content.contains("private-1"))
                );
                assert_eq!(ctx.summarized_count, 0);
                assert_eq!(
                    ctx.messages
                        .iter()
                        .filter(|m| m.content.contains("private-"))
                        .count(),
                    12
                );
                if total == 180 {
                    assert!(ctx.estimated_tokens() > total);
                    assert_eq!(run.status, TaskRunStatus::Failed);
                    assert_eq!(run.stop_reason.as_deref(), Some("execution_error"));
                } else {
                    assert_eq!(run.status, TaskRunStatus::Completed);
                }
            }
        }
    }
}

#[derive(Default)]
struct ModelStarts(std::sync::atomic::AtomicUsize);

#[async_trait::async_trait]
impl ai_agents_hooks::AgentHooks for ModelStarts {
    // This counter does not introduce new providers or detached work.
    fn task_providers(&self) -> Option<Vec<Arc<dyn ai_agents_core::LLMProvider>>> {
        Some(vec![])
    }

    // Count logical starts independently from the model's own request log.
    async fn on_llm_start(&self, _: &[ChatMessage]) {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

// A provider-capacity pause after summarization must resume the pending main request rather than buy the same summary again.
#[tokio::test]
async fn capacity_resume_keeps_the_prepared_prefix() {
    for batches in [1, 2] {
        resume_after_summary(batches, false).await;
    }
}

// These pauses occur after a completed auxiliary call whose result must not replace the original.
#[tokio::test]
async fn capacity_resume_after_unchanged_summary() {
    resume_after_summary(1, true).await;
}

// A completed non-reducing merge must retire the pending batch while keeping the earlier useful summary.
#[tokio::test]
async fn capacity_resume_after_unchanged_merge() {
    resume_after_summary(2, true).await;
}

// On the positive path two batches pause before merge; on the no-progress path only main dispatch remains.
async fn resume_after_summary(batches: u32, no_progress: bool) {
    use ai_agents_runtime::autonomy::{
        AutonomyConfig, AutonomyRunner, ScopedTaskRunStore, TaskCheckpointPayload, TaskResumeInput,
        TaskRunStatus, TaskRunStore,
    };
    let main = model("main", "done");
    let starts = Arc::new(ModelStarts::default());
    let mut summary = MockLLMProvider::new("summary");
    let allowance = if no_progress {
        batches * 2 - 1
    } else {
        batches
    };
    let mut replies = vec!["remembered".to_string(); allowance as usize];
    if no_progress {
        *replies.last_mut().unwrap() = "oversized".repeat(200);
    }
    summary.set_responses(replies, false);
    let summary = Arc::new(summary);
    let trigger = if no_progress {
        "  compress_threshold: 2\n"
    } else {
        ""
    };
    let yaml = format!(
        "name: Budgeted\nsystem_prompt: base\nmax_context_tokens: 4096\nmemory:\n  type: compacting\n  summarizer_llm: summary\n  compress_at_context_percent: 30\n  summarize_batch_size: 2\n{trigger}"
    );
    let agent = Arc::new(
        AgentBuilder::from_yaml(&yaml)
            .unwrap()
            .llm_alias("default", main.clone())
            .llm_alias("summary", summary.clone())
            .hooks(starts.clone())
            .build()
            .unwrap(),
    );
    let mut snapshot = agent.save_state().await.unwrap();
    for index in 0..batches {
        snapshot.memory.messages.push(ChatMessage::user(format!(
            "history-{index} {}",
            "earlier ".repeat(if no_progress { 40 } else { 700 })
        )));
        snapshot
            .memory
            .messages
            .push(ChatMessage::assistant("reply"));
    }
    agent.restore_state(snapshot).await.unwrap();
    let config: AutonomyConfig = serde_yaml::from_str(&format!("enabled: true\nmax_llm_calls: {allowance}\non_limit: {{action: pause_run}}\ncompletion: {{response_contains: done}}\n")).unwrap();
    let store =
        Arc::new(ScopedTaskRunStore::in_memory(agent.info().id, None, "memory.v1".into()).unwrap());
    let runner = AutonomyRunner::try_new(
        agent,
        config,
        Default::default(),
        store.clone(),
        "memory.v1".into(),
    )
    .unwrap();
    let paused = runner.run("current objective", None).await.unwrap().run;
    assert_eq!(
        paused.status,
        TaskRunStatus::Paused,
        "{:?}",
        paused.stop_reason
    );
    assert_eq!(
        (main.call_count(), summary.call_count()),
        (0, allowance as usize)
    );
    let id = &paused.key.run_id;
    let checkpoint: TaskCheckpointPayload =
        serde_json::from_value(store.load(id).await.unwrap().unwrap().payload).unwrap();
    assert_eq!(checkpoint.counters.llm_attempts, u64::from(allowance));
    assert_eq!(starts.0.load(std::sync::atomic::Ordering::SeqCst), 1);
    let mut limits = checkpoint.limits;
    limits.max_llm_calls = Some(batches * 2);
    let revised = runner
        .revise_limits_paused(id, paused.revision, limits, "allow the main call")
        .await
        .unwrap();
    let done = runner
        .resume(id, revised.run.revision, TaskResumeInput::Continue)
        .await
        .unwrap()
        .run;
    assert_eq!(
        done.status,
        TaskRunStatus::Completed,
        "{:?}",
        done.stop_reason
    );
    assert_eq!(done.counters.llm_attempts, u64::from(batches * 2));
    assert_eq!(
        (main.call_count(), summary.call_count()),
        (1, (batches * 2 - 1) as usize)
    );
    let request = main.last_call().unwrap();
    let contains = |text: &str| request.messages.iter().any(|m| m.content.contains(text));
    assert_eq!(contains("remembered"), !no_progress || batches == 2);
    assert_eq!(contains("history-0"), no_progress && batches == 1);
    assert_eq!(contains("history-1"), no_progress && batches == 2);
    assert!(contains("current objective") && !contains("oversized"));
    assert_eq!(starts.0.load(std::sync::atomic::Ordering::SeqCst), 1);
}

// The same admitted history must still be visible after three batches, including the correction and protected originals.
#[tokio::test]
async fn pressure_merges_old_batches_without_losing_the_tail() {
    let main = model("main", "answer");
    let mut summary = MockLLMProvider::new("summary");
    summary.set_responses(
        [
            "first",
            "changed",
            "first plus change",
            "third",
            "merged latest",
        ]
        .map(String::from)
        .to_vec(),
        false,
    );
    let agent = AgentBuilder::from_yaml("name: Merge\nsystem_prompt: base\nmax_context_tokens: 10000\nmemory: {type: compacting, summarizer_llm: summary, compress_at_context_percent: 80, summarize_batch_size: 2, max_recent_messages: 2}\n").unwrap()
        .llm_alias("default", main.clone()).llm_alias("summary", Arc::new(summary.clone())).build().unwrap();
    for marker in ["four", "instead at 20:00", "near window", "keep original"] {
        agent
            .chat(&format!("{marker} {}", "한".repeat(200)))
            .await
            .unwrap();
    }
    assert_eq!(summary.call_count(), 0);
    let mut change = (*main).clone();
    change.set_input_token_limit(Some(900));
    agent.chat("now?").await.unwrap();
    let pressure = agent.last_request_pressure().unwrap();
    assert_eq!(pressure.provider_limit, Some(900));
    assert_eq!(pressure.effective_limit, 900);
    assert!(pressure.pressure && pressure.before > pressure.after && pressure.after <= 900);
    assert!(pressure.summarized_messages >= 6);
    let history = summary.call_history();
    assert_eq!(history.len(), 5);
    for (call, marker) in history.iter().zip([
        "four",
        "instead at 20:00",
        "changed",
        "near window",
        "first plus change",
    ]) {
        assert!(call.messages[0].content.contains(marker));
        assert!(!call.messages[0].content.contains("keep original"));
    }
    let request = main.last_call().unwrap();
    for marker in ["merged latest", "keep original", "now?"] {
        assert!(request.messages.iter().any(|m| m.content.contains(marker)));
    }
    agent.start_new_session().await.unwrap();
    assert!(agent.last_request_pressure().is_none());
}

// Exercise the real text consumer before the provider's termination signal is lost.
#[tokio::test]
async fn summary_commit_requires_completed_text() {
    for merge in [false, true] {
        for (reason, text) in [
            (FinishReason::Stop, "retained"),
            (FinishReason::Length, "retained"),
            (FinishReason::Length, ""),
            (FinishReason::Stop, "  "),
            (FinishReason::ContentFilter, "retained"),
            (FinishReason::ToolCall, "retained"),
        ] {
            let mut provider = MockLLMProvider::new("summary");
            if merge {
                provider.add_response(LLMResponse::new("batch", FinishReason::Stop));
            }
            let accepted = reason == FinishReason::Stop && !text.trim().is_empty();
            provider.add_response(LLMResponse::new(text, reason.clone()));
            let memory = CompactingMemory::new(
                Arc::new(LLMSummarizer::new(Arc::new(provider.clone()))),
                CompactingMemoryConfig {
                    max_recent_messages: 1,
                    compress_threshold: 2,
                    summarize_batch_size: 1,
                    ..Default::default()
                },
            );
            let mut snapshot = memory.snapshot().await.unwrap();
            snapshot.messages = vec![ChatMessage::user("source"), ChatMessage::assistant("tail")];
            if merge {
                snapshot.summary = Some("previous".into());
                snapshot.summarized_count = 4;
            }
            memory.restore(snapshot).await.unwrap();
            let before = serde_json::to_value(memory.snapshot().await.unwrap()).unwrap();
            let result = memory.compress_observed().await;
            assert_eq!(provider.call_count(), if merge { 2 } else { 1 });
            if accepted {
                assert!(result.unwrap().1.is_some());
                assert_eq!(memory.summary().as_deref(), Some("retained"));
                assert_eq!(memory.len(), 1);
            } else {
                assert!(result.is_err(), "{reason:?}, merge={merge}");
                assert_eq!(
                    serde_json::to_value(memory.snapshot().await.unwrap()).unwrap(),
                    before
                );
                assert!(memory.compression_history().is_empty());
            }
        }
    }
}
