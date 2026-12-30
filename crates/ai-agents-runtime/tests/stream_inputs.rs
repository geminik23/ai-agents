//! Ordinary event streams serialize root turns while their host can still update context.
use ai_agents_llm::mock::MockLLMProvider;
use ai_agents_runtime::{Agent, AgentBuilder, AgentStreamEvent, RuntimeAgent, StreamChunk};
use futures::StreamExt;
use serde_json::json;
use std::{sync::Arc, time::Duration};

fn quote() -> (RuntimeAgent, Arc<MockLLMProvider>) {
    let mut provider = MockLLMProvider::new("record");
    provider.set_response("quote ready");
    let provider = Arc::new(provider);
    let agent = AgentBuilder::from_yaml(
        r#"
name: Quote
system_prompt: "Quote item {{ context.item }}"
tools: []
context:
  item: {type: runtime, required: true}
"#,
    )
    .unwrap()
    .llm(provider.clone())
    .build()
    .unwrap();
    (agent, provider)
}

async fn assert_turn_waits(agent: &RuntimeAgent) {
    let mut blocked = Box::pin(agent.chat("queued"));
    assert!(futures::poll!(blocked.as_mut()).is_pending());
}

async fn next_turn(agent: &RuntimeAgent) {
    let result = tokio::time::timeout(Duration::from_secs(3), agent.chat("next"))
        .await
        .expect("ordinary root turn was not released")
        .unwrap();
    assert_eq!(result.content, "quote ready");
}

#[tokio::test]
async fn writes_before_first_poll_change_the_request_without_starting_a_second_turn() {
    for update in [false, true] {
        let (agent, provider) = quote();
        agent.set_context("item", json!("first-321")).unwrap();
        let mut stream = agent.chat_stream_events("quote").await.unwrap();
        assert_turn_waits(&agent).await;
        if update {
            agent.set_context("item", json!("second-654")).unwrap();
        }
        assert_eq!(provider.call_count(), 0);

        let mut chunks = String::new();
        loop {
            match stream.next().await.expect("missing terminal event") {
                AgentStreamEvent::Chunk(StreamChunk::Content { text }) => {
                    chunks.push_str(&text);
                    assert_turn_waits(&agent).await;
                }
                AgentStreamEvent::Final(reply) => {
                    assert_eq!(reply.content, "quote ready");
                    assert_eq!(chunks, reply.content);
                    break;
                }
                event => panic!("unexpected event {event:?}"),
            }
        }
        assert_eq!(provider.call_count(), 1);
        let request = provider.last_call().unwrap();
        let contains = |marker: &str| request.messages.iter().any(|m| m.content.contains(marker));
        assert_eq!(contains("first-321"), !update);
        assert_eq!(contains("second-654"), update);

        // Retaining the wrapper after Final must not keep the gate or require another poll to release it.
        next_turn(&agent).await;
        assert_eq!(provider.call_count(), 2);
        assert!(stream.next().await.is_none());
    }
}

#[tokio::test]
async fn missing_input_is_a_terminal_error_and_the_retained_stream_has_no_final() {
    let (agent, provider) = quote();
    agent.set_context("item", json!("before")).unwrap();
    let mut stream = agent.chat_stream_events("quote").await.unwrap();
    assert_eq!(agent.remove_context("item").unwrap(), Some(json!("before")));
    let Some(AgentStreamEvent::Chunk(StreamChunk::Error { message })) = stream.next().await else {
        panic!("missing required context must end the stream with an error");
    };
    assert!(message.contains("item"), "{message}");
    assert_eq!(provider.call_count(), 0);
    agent.set_context("item", json!("replaced")).unwrap();
    next_turn(&agent).await;
    assert!(stream.next().await.is_none());
    assert_eq!(provider.call_count(), 1);
}

#[tokio::test]
async fn dropping_an_unfinished_stream_releases_the_gate_without_erasing_host_context() {
    for started in [false, true] {
        let (agent, provider) = quote();
        agent.set_context("item", json!("previous")).unwrap();
        let mut stream = agent.chat_stream_events("quote").await.unwrap();
        if started {
            assert!(matches!(
                stream.next().await,
                Some(AgentStreamEvent::Chunk(StreamChunk::Content { .. }))
            ));
        }
        assert_turn_waits(&agent).await;
        assert_eq!(provider.call_count(), usize::from(started));
        drop(stream);
        assert_eq!(agent.get_context()["item"], "previous");
        agent.set_context("item", json!("current")).unwrap();
        next_turn(&agent).await;
        let request = provider.last_call().unwrap();
        assert!(
            request
                .messages
                .iter()
                .any(|m| m.content.contains("current"))
        );
        assert_eq!(provider.call_count(), usize::from(started) + 1);
    }
}

#[tokio::test]
async fn turn_actor_is_scoped_but_other_host_fields_are_still_read_during_polling() {
    let mut provider = MockLLMProvider::new("actor");
    provider.set_response("ready");
    let provider = Arc::new(provider);
    let agent = AgentBuilder::new()
        .system_prompt("{{ context.interaction.actor_id }} selected {{ context.item }}")
        .llm(provider.clone())
        .build()
        .unwrap();
    agent.set_actor_id("default").unwrap();
    agent.set_context("item", json!("first-321")).unwrap();
    let events = agent
        .chat_stream_events_with_actor_context(
            "review",
            ai_agents_runtime::TurnActorContext {
                origin_actor_id: Some("reviewer".into()),
                sender_agent_id: None,
            },
        )
        .await
        .unwrap();
    agent.update_context("item", json!("second-654")).unwrap();
    assert_eq!(provider.call_count(), 0);
    let events = events.collect::<Vec<_>>().await;
    assert!(matches!(events.last(), Some(AgentStreamEvent::Final(_))));
    assert_eq!(provider.call_count(), 1);
    let request = provider.last_call().unwrap();
    assert!(
        request
            .messages
            .iter()
            .any(|m| m.content.contains("reviewer selected second-654"))
    );
    assert_eq!(agent.actor_id().as_deref(), Some("default"));
}
