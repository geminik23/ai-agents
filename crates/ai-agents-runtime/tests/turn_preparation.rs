//! Observe actual transition requests and terminal stream events on repeated turns.
#![cfg(feature = "sqlite")]

use ai_agents_llm::mock::MockLLMProvider;
use ai_agents_runtime::{Agent, AgentBuilder, AgentStreamEvent, RuntimeAgent, StreamChunk};
use ai_agents_storage::SqliteStorage;
use futures::StreamExt;
use serde_json::json;
use std::sync::Arc;

const BOOKING: &str = r#"
name: Booking
system_prompt: "MAIN {{ context.interaction.actor_id }}"
tools: []
context:
  slot: { type: runtime, required: true }
memory:
  actor_memory:
    enabled: true
    identification: { method: from_context, context_path: client.id }
states:
  initial: waiting
  regenerate_on_transition: false
  states:
    waiting:
      prompt: Collect the requested time.
      max_turns: 1
      timeout_to: review
      on_exit:
        - { prompt: 'EXIT {{ context.interaction.actor_id }}' }
    review:
      prompt: Review the request.
      on_enter:
        - { prompt: 'ENTER {{ context.interaction.actor_id }} / {{ context.client.id }}', store_as: checked }
"#;

async fn start(spec: &str) -> (RuntimeAgent, Arc<MockLLMProvider>) {
    let mut model = MockLLMProvider::new("booking");
    model.set_responses(vec!["ack".into()], true);
    let model = Arc::new(model);
    let agent = AgentBuilder::from_yaml(spec)
        .unwrap()
        .llm(model.clone())
        .storage(Arc::new(SqliteStorage::in_memory().await.unwrap()))
        .auto_configure_features()
        .unwrap()
        .build()
        .unwrap();
    agent.init_storage().await.unwrap();
    agent.set_context("slot", json!("morning")).unwrap();
    agent.set_context("client", json!({"id":"Alpha"})).unwrap();
    agent.chat("first").await.unwrap();
    assert_eq!(model.call_count(), 1);
    assert_eq!(agent.current_state().as_deref(), Some("waiting"));
    assert_eq!(agent.actor_id().as_deref(), Some("Alpha"));
    agent.set_context("client", json!({"id":"Beta"})).unwrap();
    (agent, model)
}

#[derive(Clone, Copy, Debug)]
enum Path {
    Blocking,
    Legacy,
    Events,
}

const PATHS: [Path; 3] = [Path::Blocking, Path::Legacy, Path::Events];

async fn expect_turn(agent: &RuntimeAgent, path: Path, error: Option<&str>) {
    let mut errors = Vec::new();
    let mut finals = 0;
    match path {
        Path::Blocking => match agent.chat("next").await {
            Ok(_) => finals += 1,
            Err(e) => errors.push(e.to_string()),
        },
        Path::Legacy => {
            let mut stream = agent.chat_stream("next").await.unwrap();
            while let Some(item) = stream.next().await {
                match item {
                    StreamChunk::Done {} => finals += 1,
                    StreamChunk::Error { message } => errors.push(message),
                    _ => {}
                }
            }
        }
        Path::Events => {
            let mut stream = agent.chat_stream_events("next").await.unwrap();
            while let Some(item) = stream.next().await {
                match item {
                    AgentStreamEvent::Final(_) => finals += 1,
                    AgentStreamEvent::Chunk(StreamChunk::Error { message }) => errors.push(message),
                    _ => {}
                }
            }
        }
    }
    assert_eq!(
        errors.len(),
        usize::from(error.is_some()),
        "{path:?} {errors:?}"
    );
    assert_eq!(finals, usize::from(error.is_none()), "{path:?}");
    if let Some(message) = error {
        assert!(errors[0].contains(message), "{errors:?}");
    }
}

#[tokio::test]
async fn missing_key_blocks_timeout_and_retry_transitions_once() {
    for path in PATHS {
        let (agent, model) = start(BOOKING).await;
        agent.remove_context("slot").unwrap();
        expect_turn(&agent, path, Some("Required context 'slot' not provided")).await;
        assert_eq!(model.call_count(), 1, "{path:?}");
        assert!(agent.state_history().is_empty());
        assert_eq!(agent.current_state().as_deref(), Some("waiting"));
        assert!(!agent.get_context().contains_key("checked"));
        assert_eq!(agent.actor_id().as_deref(), Some("Alpha"));
        agent.set_context("slot", json!("evening")).unwrap();
        expect_turn(&agent, path, None).await;
        assert_eq!(agent.state_history().len(), 1);
        assert_eq!(agent.current_state().as_deref(), Some("review"));
        assert_eq!(model.call_count(), 4);
        assert_eq!(agent.get_context()["checked"], "ack");
    }
}

#[tokio::test]
async fn valid_second_turn_uses_current_actor_in_exit_entry_and_main() {
    for path in PATHS {
        let (agent, model) = start(BOOKING).await;
        expect_turn(&agent, path, None).await;
        let calls = model.call_history();
        assert_eq!(calls.len(), 4);
        for (call, marker) in calls[1..]
            .iter()
            .zip(["EXIT Beta", "ENTER Beta / Beta", "MAIN Beta"])
        {
            assert!(
                call.messages.iter().any(|m| m.content.contains(marker)),
                "{path:?} {marker} {:?}",
                call.messages
            );
        }
        assert_eq!(agent.actor_id().as_deref(), Some("Beta"));
    }
}

#[tokio::test]
async fn write_only_actions_stay_idle_until_document_is_ready() {
    let document = r#"
name: DocumentReview
system_prompt: Review a document.
tools: []
context:
  slot: { type: runtime, required: true }
memory:
  actor_memory:
    enabled: true
    identification: { method: from_context, context_path: client.id }
states:
  initial: waiting
  states:
    waiting:
      max_turns: 1
      timeout_to: review
      on_exit:
        - set_context: { exited: true }
    review:
      on_enter:
        - set_context: { entered: true }
"#;
    for path in PATHS {
        let (agent, model) = start(document).await;
        let before = agent.session_info();
        agent.remove_context("slot").unwrap();
        expect_turn(&agent, path, Some("Required context 'slot' not provided")).await;
        assert_eq!(agent.session_info(), before);
        assert!(!agent.get_context().contains_key("exited"));
        assert!(!agent.get_context().contains_key("entered"));
        assert_eq!(model.call_count(), 1);
        // Presence is a top-level contract. Shape and non-null requirements belong to the host.
        agent.set_context("slot", json!(null)).unwrap();
        expect_turn(&agent, path, None).await;
        assert_eq!(agent.get_context()["exited"], true);
        assert_eq!(agent.get_context()["entered"], true);
        assert_eq!(model.call_count(), 2);
    }
}

#[tokio::test]
async fn actor_override_is_turn_local_and_keeps_the_sender() {
    use ai_agents_runtime::TurnActorContext;
    let spec = BOOKING.replace(
        " / {{ context.client.id }}",
        " / {{ context.interaction.sender_agent_id }}",
    );
    for streaming in [false, true] {
        let (agent, model) = start(&spec).await;
        let actor = TurnActorContext::new()
            .with_origin_actor("Gamma")
            .with_sender_agent("relay");
        if streaming {
            let mut stream = agent
                .chat_stream_events_with_actor_context("next", actor)
                .await
                .unwrap();
            let mut finals = 0;
            while let Some(item) = stream.next().await {
                if matches!(item, AgentStreamEvent::Final(_)) {
                    finals += 1;
                }
            }
            assert_eq!(finals, 1);
        } else {
            agent.chat_with_actor_context("next", actor).await.unwrap();
        }
        let calls = model.call_history();
        assert_eq!(calls.len(), 4);
        for (call, marker) in
            calls[1..]
                .iter()
                .zip(["EXIT Gamma", "ENTER Gamma / relay", "MAIN Gamma"])
        {
            assert!(
                call.messages.iter().any(|m| m.content.contains(marker)),
                "{marker}"
            );
        }
        assert_eq!(agent.actor_id().as_deref(), Some("Alpha"));
        assert_eq!(agent.session_metadata().actor_id.as_deref(), Some("Alpha"));
    }
}

#[tokio::test]
async fn first_poll_owns_actor_selection_and_invalid_ids_clear_the_binding() {
    let spec = BOOKING
        .replace(
            "{{ context.interaction.actor_id }}",
            "{% if context.interaction is defined and context.interaction.actor_id is defined %}{{ context.interaction.actor_id }}{% else %}guest{% endif %}",
        )
        .replace("{{ context.client.id }}", r#"{{ context.client.id | default("anonymous") }}"#);
    for client in [
        json!({}),
        json!({"id":null}),
        json!({"id":27}),
        json!({"id":" "}),
    ] {
        let (agent, model) = start(&spec).await;
        drop(agent.chat_stream_events("ignored").await.unwrap());
        assert_eq!(agent.actor_id().as_deref(), Some("Alpha"));
        assert_eq!(model.call_count(), 1);
        agent.set_context("client", client).unwrap();
        agent
            .set_context(
                "interaction",
                json!({"actor_id":"Alpha","sender_agent_id":"spoof"}),
            )
            .unwrap();
        expect_turn(&agent, Path::Events, None).await;
        assert_eq!(agent.actor_id(), None);
        let calls = model.call_history();
        assert_eq!(calls.len(), 4);
        for call in &calls[1..] {
            assert!(call.messages.iter().any(|m| m.content.contains("guest")));
            assert!(!call.messages.iter().any(|m| m.content.contains("Alpha")));
        }
    }
}

#[tokio::test]
async fn actor_path_change_in_exit_applies_on_the_next_root_only() {
    let spec = BOOKING.replace(
        "      on_exit:",
        "      on_exit:\n        - set_context: {client: {id: Gamma}}",
    );
    let (agent, model) = start(&spec).await;
    agent.chat("second").await.unwrap();
    let calls = model.call_history();
    assert_eq!(calls.len(), 4);
    assert!(
        calls[2]
            .messages
            .iter()
            .any(|m| m.content.contains("ENTER Beta / Gamma"))
    );
    assert_eq!(agent.actor_id().as_deref(), Some("Beta"));
    agent.chat("third").await.unwrap();
    assert_eq!(agent.actor_id().as_deref(), Some("Gamma"));
}

struct FailingRefresh;

#[async_trait::async_trait]
impl ai_agents_context::ContextProvider for FailingRefresh {
    async fn get(
        &self,
        _: &str,
        _: &serde_json::Value,
    ) -> ai_agents_core::Result<serde_json::Value> {
        Err(ai_agents_core::AgentError::Other(
            "fixture refresh failed".into(),
        ))
    }
}

#[tokio::test]
async fn failed_refresh_preempts_timeout_even_with_required_keys_present() {
    let spec = BOOKING.replace(
        "  slot:",
        "  dynamic: { type: callback, name: probe, refresh: per_turn }\n  slot:",
    );
    for path in PATHS {
        let (agent, model) = start(&spec).await;
        agent
            .context_manager()
            .register_provider("probe", Arc::new(FailingRefresh));
        let before = agent.session_info();
        expect_turn(&agent, path, Some("fixture refresh failed")).await;
        assert_eq!(agent.session_info(), before);
        assert_eq!(agent.actor_id().as_deref(), Some("Alpha"));
        assert_eq!(model.call_count(), 1);
        assert!(agent.state_history().is_empty());
        assert!(!agent.get_context().contains_key("checked"));
    }
}

#[derive(Default)]
struct ExitProbe {
    calls: std::sync::Mutex<Vec<(serde_json::Value, Option<String>)>>,
    invalidation: std::sync::Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

#[async_trait::async_trait]
impl ai_agents_core::Tool for ExitProbe {
    fn id(&self) -> &str {
        "inspect_input"
    }
    fn name(&self) -> &str {
        self.id()
    }
    fn description(&self) -> &str {
        "Check state action ownership"
    }
    fn input_schema(&self) -> serde_json::Value {
        json!({"type": "object"})
    }
    async fn execute(
        &self,
        args: serde_json::Value,
        ctx: ai_agents_core::ToolExecutionContext,
    ) -> ai_agents_core::ToolResult {
        self.calls.lock().unwrap().push((args, ctx.actor.actor_id));
        if let Some(change) = self.invalidation.lock().unwrap().take() {
            change();
        }
        ai_agents_core::ToolResult::ok("inspected")
    }
}

#[derive(Default)]
struct StartHook(std::sync::Mutex<Option<Arc<ai_agents_context::ContextManager>>>);

#[async_trait::async_trait]
impl ai_agents_hooks::AgentHooks for StartHook {
    async fn on_tool_start(&self, _: &str, _: &serde_json::Value) {
        if let Some(context) = self.0.lock().unwrap().take() {
            context.remove("slot");
        }
    }
}

#[tokio::test]
async fn timeout_checks_the_live_binding_after_exit_before_the_next_action() {
    for changed in ["none", "start", "generation", "required"] {
        let hook = Arc::new(StartHook::default());
        let tool = Arc::new(ExitProbe::default());
        let mut model = MockLLMProvider::new("booking");
        model.set_response("ack");
        let model = Arc::new(model);
        let spec = BOOKING
            .replace("tools: []", "tools: [inspect_input]")
            .replace("      on_exit:", "      on_exit:\n        - tool: inspect_input\n          args: {who: '{{ context.interaction.actor_id }}'}\n        - set_context: {finished_exit: true}");
        let agent = AgentBuilder::from_yaml(&spec)
            .unwrap()
            .llm(model.clone())
            .storage(Arc::new(SqliteStorage::in_memory().await.unwrap()))
            .tool(tool.clone())
            .hooks(hook.clone())
            .auto_configure_features()
            .unwrap()
            .build()
            .unwrap();
        agent.init_storage().await.unwrap();
        agent.set_context("slot", json!("first")).unwrap();
        agent.set_context("client", json!({"id":"Alpha"})).unwrap();
        agent.chat("first").await.unwrap();
        agent.set_context("client", json!({"id":"Beta"})).unwrap();
        let state = agent.state_machine().unwrap().clone();
        let context = agent.context_manager().clone();
        if changed == "start" {
            *hook.0.lock().unwrap() = Some(context.clone());
        }
        *tool.invalidation.lock().unwrap() = Some(Box::new(move || match changed {
            "generation" => state.reset(),
            "required" => {
                context.remove("slot");
            }
            _ => {}
        }));
        agent.remove_context("slot").unwrap();
        expect_turn(&agent, Path::Blocking, Some("Required context 'slot'")).await;
        assert!(tool.calls.lock().unwrap().is_empty());
        agent.set_context("slot", json!("second")).unwrap();
        let result = agent.chat("retry").await;
        if changed == "start" {
            assert!(result.is_err());
            assert!(tool.calls.lock().unwrap().is_empty());
            assert!(!agent.get_context().contains_key("last_tool_record"));
            continue;
        }
        assert_eq!(
            *tool.calls.lock().unwrap(),
            [(json!({"who":"Beta"}), Some("Beta".to_owned()))]
        );
        if changed == "none" {
            result.unwrap();
            assert_eq!(agent.current_state().as_deref(), Some("review"));
            assert_eq!(agent.get_context()["finished_exit"], true);
        } else {
            let error = result.unwrap_err().to_string();
            assert!(
                error.contains(if changed == "generation" {
                    "binding changed"
                } else {
                    "Required context"
                }),
                "{error}"
            );
            assert_eq!(model.call_count(), 1);
            assert!(!agent.get_context().contains_key("finished_exit"));
            assert!(agent.state_history().is_empty());
            if changed == "required" {
                agent.set_context("slot", json!("restored")).unwrap();
                let next = agent.chat("new question").await;
                assert_eq!(
                    tool.calls.lock().unwrap().len(),
                    1,
                    "the completed exit must not replay"
                );
                assert!(next.is_err());
            }
        }
    }
}

#[tokio::test]
async fn reentry_and_sender_only_turns_use_the_effective_actor() {
    let spec = format!(
        "{BOOKING}      on_reenter:\n        - {{prompt: 'REENTER {{{{ context.interaction.actor_id }}}}'}}\n"
    );
    let (agent, model) = start(&spec).await;
    agent.chat("second").await.unwrap();
    agent.transition_to("waiting").await.unwrap();
    agent.set_context("client", json!({"id":"Gamma"})).unwrap();
    agent.state_machine().unwrap().increment_turn();
    agent.chat("third").await.unwrap();
    assert_eq!(agent.actor_id().as_deref(), Some("Gamma"));
    agent.transition_to("waiting").await.unwrap();
    agent.state_machine().unwrap().increment_turn();
    agent
        .chat_with_actor_context(
            "fourth",
            ai_agents_runtime::TurnActorContext::new().with_sender_agent("relay"),
        )
        .await
        .unwrap();
    let calls = model.call_history();
    let actions = calls
        .iter()
        .filter_map(|c| c.messages.last())
        .filter(|m| m.content.starts_with("REENTER"))
        .map(|m| m.content.as_str())
        .collect::<Vec<_>>();
    assert_eq!(actions, ["REENTER Gamma", "REENTER relay"]);
    assert!(
        calls
            .last()
            .unwrap()
            .messages
            .iter()
            .any(|m| m.content.contains("MAIN relay"))
    );
    assert_eq!(agent.actor_id().as_deref(), Some("Gamma"));
}

#[tokio::test]
async fn nested_actor_precedes_literal_fallback_and_matches_observed_requests() {
    use ai_agents_observability::EventType;
    let spec =
        format!("{BOOKING}observability:\n  enabled: true\n  export: {{write_raw_events: true}}\n");
    for nested in [true, false] {
        let (agent, model) = start(&spec).await;
        agent
            .context_manager()
            .set("client.id", json!("Literal"))
            .unwrap();
        if !nested {
            agent.set_context("client", json!({})).unwrap();
        }
        let actor = if nested { "Beta" } else { "Literal" };
        let observations = agent.observability().unwrap();
        let before = observations.raw_events().len();
        agent.chat("second").await.unwrap();
        assert_eq!(agent.actor_id().as_deref(), Some(actor));
        assert!(
            model.call_history()[1]
                .messages
                .last()
                .unwrap()
                .content
                .contains(actor)
        );
        let events = observations.raw_events();
        let sent: Vec<_> = events[before..]
            .iter()
            .filter(|e| matches!(e.event_type, EventType::LlmCall { .. }))
            .map(|e| e.dimensions.get("actor").map(String::as_str))
            .collect();
        assert_eq!(sent, vec![Some(actor); 3]);
    }
}

#[tokio::test]
async fn selected_actor_loads_only_its_own_facts_after_timeout() {
    use ai_agents_core::{AgentStorage, FactCategory, KeyFact};
    let db = Arc::new(SqliteStorage::in_memory().await.unwrap());
    for actor in ["Alpha", "Beta"] {
        db.save_facts(
            "Booking",
            actor,
            &[KeyFact {
                id: actor.into(),
                actor_id: Some(actor.into()),
                category: FactCategory::UserPreference,
                content: format!("{actor}-private"),
                confidence: 1.0,
                salience: 1.0,
                extracted_at: chrono::Utc::now(),
                last_accessed: None,
                source_message_id: None,
                source_language: None,
            }],
        )
        .await
        .unwrap();
    }
    let mut model = MockLLMProvider::new("booking");
    model.set_response("ack");
    let model = Arc::new(model);
    let spec = BOOKING.replace("MAIN ", "MAIN {{ actor_facts }} ");
    let agent = AgentBuilder::from_yaml(&spec)
        .unwrap()
        .llm(model.clone())
        .storage(db)
        .auto_configure_features()
        .unwrap()
        .build()
        .unwrap();
    agent.init_storage().await.unwrap();
    agent.set_context("slot", json!("morning")).unwrap();
    agent.set_context("client", json!({"id":"Alpha"})).unwrap();
    agent.chat("first").await.unwrap();
    assert!(
        model.last_call().unwrap().messages[0]
            .content
            .contains("Alpha-private")
    );
    agent.set_context("client", json!({"id":"Beta"})).unwrap();
    agent.chat("second").await.unwrap();
    let calls = model.call_history();
    assert_eq!(calls.len(), 4);
    assert!(calls[3].messages[0].content.contains("Beta-private"));
    assert!(
        !calls[1..]
            .iter()
            .flat_map(|c| &c.messages)
            .any(|m| m.content.contains("Alpha-private"))
    );
}

#[tokio::test]
async fn sender_only_delegation_never_inherits_the_previous_session_actor() {
    use ai_agents_runtime::{
        TurnActorContext,
        spawner::{AgentRegistry, AgentSpawner, SpawnedAgent},
        spec::AgentSpec,
    };
    let registry = Arc::new(AgentRegistry::new());
    let child = AgentSpec::from_yaml_strict(
        "name: Child\nsystem_prompt: 'owner {{ context.interaction.actor_id }} via {{ context.interaction.sender_agent_id }}'\n"
    ).unwrap();
    let model = Arc::new(MockLLMProvider::new("worker"));
    let worker = AgentBuilder::from_spec(child.clone())
        .llm(model.clone())
        .build()
        .unwrap();
    registry
        .register(SpawnedAgent::from_runtime("worker".into(), worker, child))
        .await
        .unwrap();
    let parent = AgentBuilder::from_yaml("name: Parent\nsystem_prompt: route\nstates: {initial: help, states: {help: {delegate: worker}}}\n")
        .unwrap().llm(Arc::new(MockLLMProvider::new("host"))).build().unwrap()
        .with_spawner_handles(Arc::new(AgentSpawner::new()),registry);
    parent.set_actor_id("prior").unwrap();
    parent
        .chat_with_actor_context(
            "delegate",
            TurnActorContext::new().with_sender_agent("relay"),
        )
        .await
        .unwrap();
    let received = model.last_call().unwrap();
    assert!(
        received.messages[0]
            .content
            .contains("owner relay via Parent"),
        "{:?}",
        received.messages
    );
    assert_eq!(parent.actor_id().as_deref(), Some("prior"));
}

#[tokio::test]
async fn drop_during_exit_cannot_replay_the_interrupted_call() {
    let (agent, model) = start(BOOKING).await;
    let mut control = (*model).clone();
    control.set_latency(30_000);
    let mut stream = agent.chat_stream_events("interrupted").await.unwrap();
    tokio::select! {
        result = stream.next() => panic!("unexpected stream result: {result:?}"),
        _ = async {
            while model.call_count() < 2 {
                tokio::task::yield_now().await;
            }
        } => {},
        _ = tokio::time::sleep(std::time::Duration::from_secs(5)) => panic!("exit action did not start"),
    }
    drop(stream);
    control.set_latency(0);
    let error = agent.chat("next").await.unwrap_err();
    assert!(error.to_string().contains("timeout exit interrupted"));
    assert_eq!(model.call_count(), 2);
    assert!(agent.state_history().is_empty());
    agent.reset().await.unwrap();
    agent.chat("after reset").await.unwrap();
    assert_eq!(model.call_count(), 3);
}
