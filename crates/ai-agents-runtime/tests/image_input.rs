//! Inspect the decoded bytes received by a loopback peer, not the assistant's description of an image.
use ai_agents_core::{
    LLMConfig, LLMError, LLMProvider, Tool, ToolChoice, ToolExecutionContext, ToolResult,
};
use ai_agents_llm::providers::{ProviderType, UnifiedLLMProvider};
use ai_agents_observability::{ObservabilityConfig, ObservabilityManager};
use ai_agents_runtime::{
    Agent, AgentBuilder, AgentStreamEvent, ImagePolicy, StreamChunk, TurnInput,
};
use async_trait::async_trait;
use base64::{Engine, engine::general_purpose::STANDARD};
use futures::StreamExt;
use image::{DynamicImage, ImageFormat};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    io::Cursor,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};
use tokio::{
    io::AsyncWriteExt,
    net::{TcpListener, TcpStream},
};

#[path = "support/chat_http.rs"]
mod chat_http;

// A missing POST must fail the fixture, not leave a peer waiting indefinitely.
async fn receive(listener: &TcpListener, path: &str) -> (TcpStream, Value, String) {
    tokio::time::timeout(
        std::time::Duration::from_secs(10),
        chat_http::receive_path(listener, path),
    )
    .await
    .expect("expected loopback request")
}

const FALLBACK: &str = r#"name: chat
system_prompt: test
llm: {default: default}
error_recovery:
  default: {max_retries: 0}
  llm:
    on_failure: {action: fallback_llm, fallback_llm: backup}
"#;

// Each format uses a distinct size so swapping the originals cannot pass the wire comparison.
fn picture(format: ImageFormat) -> Vec<u8> {
    let mut buf = Cursor::new(Vec::new());
    DynamicImage::new_rgb8(if format == ImageFormat::Png { 5 } else { 3 }, 2)
        .write_to(&mut buf, format)
        .unwrap();
    buf.into_inner()
}

// No URLs or paths are part of this host input.
fn input() -> TurnInput {
    TurnInput::new()
        .text("전")
        .image(picture(ImageFormat::Png))
        .unwrap()
        .text("후")
        .image(picture(ImageFormat::Jpeg))
        .unwrap()
}

// Both first-party codecs use an explicit fixture credential, never an inherited key.
fn provider(listener: &TcpListener, responses: bool, tools: bool) -> Arc<dyn LLMProvider> {
    let mut cfg = LLMConfig {
        temperature: None,
        top_p: None,
        ..Default::default()
    };
    if responses {
        cfg.extra.insert("protocol".into(), json!("responses"));
    }
    let mut llm = UnifiedLLMProvider::from_spec_config(
        ProviderType::OpenAI,
        "fixture",
        Some("fixture".into()),
        Some(format!("http://{}/v1", listener.local_addr().unwrap())),
        cfg,
    )
    .unwrap();
    if tools {
        llm = llm.with_tool_choice(ToolChoice::Auto);
    }
    Arc::new(llm)
}

struct Counter(Arc<AtomicUsize>);
#[async_trait]
impl Tool for Counter {
    fn id(&self) -> &str {
        "probe"
    }
    fn name(&self) -> &str {
        "probe"
    }
    fn description(&self) -> &str {
        "Count accepted probes"
    }
    fn input_schema(&self) -> Value {
        json!({"type":"object","properties":{}})
    }
    async fn execute(&self, _: Value, _: ToolExecutionContext) -> ToolResult {
        self.0.fetch_add(1, Ordering::SeqCst);
        ToolResult::ok(r#"{"image_url":"https://public.test/sample.png"}"#)
    }
}

// Respond with a complete native exchange or a final answer, with explicit usage receipts.
async fn answer(mut socket: TcpStream, responses: bool, tool: bool, stream: bool) {
    let item = if tool {
        json!({"type":"function_call","id":"item","call_id":"chosen","name":"probe","arguments":"{}"})
    } else {
        json!({"type":"message","id":"item","role":"assistant","content":[{"type":"output_text","text":"done"}]})
    };
    let response = json!({"id":"result","status":"completed","output":[item],"usage":{"input_tokens":17,"output_tokens":3,"total_tokens":20}});
    let usage = json!({"prompt_tokens":17,"completion_tokens":3,"total_tokens":20});
    let payload = if stream {
        let frames = if responses {
            vec![
                json!({"type":"response.output_item.added","output_index":0,"item":item}),
                json!({"type":"response.output_text.delta","output_index":0,"content_index":0,"item_id":"item","delta":"done"}),
                json!({"type":"response.output_item.done","output_index":0,"item":item}),
                json!({"type":"response.completed","response":response}),
            ]
        } else {
            vec![
                json!({"choices":[{"index":0,"delta":{"content":"done"},"finish_reason":null}]}),
                json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
                json!({"choices":[],"usage":usage}),
            ]
        };
        frames
            .iter()
            .map(|v| format!("data: {v}\n\n"))
            .collect::<String>()
            + "data: [DONE]\n\n"
    } else if responses {
        response.to_string()
    } else {
        let message = if tool {
            json!({"role":"assistant","tool_calls":[{"id":"chosen","type":"function","function":{"name":"probe","arguments":"{}"}}]})
        } else {
            json!({"role":"assistant","content":"done"})
        };
        json!({"choices":[{"message":message,"finish_reason": if tool {"tool_calls"} else {"stop"}}],"usage":usage}).to_string()
    };
    let content = if stream {
        "text/event-stream"
    } else {
        "application/json"
    };
    socket.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: {content}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",payload.len()).as_bytes()).await.unwrap();
}

// Compare the unique multipart message, including its order relative to a previous identical user turn.
fn inspect(body: &Value, responses: bool, follow_up: bool) {
    let messages = body[if responses { "input" } else { "messages" }]
        .as_array()
        .unwrap();
    let users = messages
        .iter()
        .filter(|v| v["role"] == "user")
        .collect::<Vec<_>>();
    assert_eq!(users[0]["content"], "전후");
    assert_eq!(users.len(), 2);
    let parts = users[1]["content"].as_array().unwrap();
    assert_eq!(parts.len(), 4);
    for (i, (text, format, mime)) in [
        ("전", ImageFormat::Png, "image/png"),
        ("후", ImageFormat::Jpeg, "image/jpeg"),
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(parts[i * 2]["text"], text);
        assert_eq!(
            parts[i * 2]["type"],
            if responses { "input_text" } else { "text" }
        );
        let part = &parts[2 * i + 1];
        assert_eq!(
            part["type"],
            if responses {
                "input_image"
            } else {
                "image_url"
            }
        );
        let url = if responses {
            &part["image_url"]
        } else {
            &part["image_url"]["url"]
        };
        let data = url
            .as_str()
            .unwrap()
            .strip_prefix(&format!("data:{mime};base64,"))
            .unwrap();
        assert_eq!(
            Sha256::digest(STANDARD.decode(data).unwrap()),
            Sha256::digest(picture(format))
        );
    }
    if follow_up {
        let calls = messages
            .iter()
            .filter(|m| {
                m["type"] == "function_call" && m["call_id"] == "chosen"
                    || m["tool_calls"][0]["id"] == "chosen"
            })
            .count();
        let results = messages
            .iter()
            .filter(|m| {
                m["type"] == "function_call_output" && m["call_id"] == "chosen"
                    || m["tool_call_id"] == "chosen"
            })
            .count();
        assert_eq!((calls, results), (1, 1));
    }
}

// Exercise the same registered provider in ordinary chat and both event-stream paths.
#[tokio::test]
async fn ordered_images_in_chat_and_responses_survive_tool_follow_up_only() {
    for responses in [false, true] {
        for (events, tools) in [(false, false), (true, false), (false, true), (true, true)] {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let counter = Arc::new(AtomicUsize::new(0));
            let mut config = ObservabilityConfig {
                enabled: true,
                ..Default::default()
            };
            // Synthetic rates make double counting and character-only fallback visible.
            config.cost.enabled = true;
            config.cost.pricing.insert(
                "fixture".into(),
                ai_agents_observability::ModelPricing {
                    input_per_1k: 1.0,
                    output_per_1k: 2.0,
                },
            );
            let manager = ObservabilityManager::new(config);
            let yaml = if tools {
                "name: example\nsystem_prompt: test\ntools: [probe]"
            } else {
                "name: example\nsystem_prompt: test"
            };
            let agent = AgentBuilder::from_yaml(yaml)
                .unwrap()
                .llm(provider(&listener, responses, tools))
                .tool(Arc::new(Counter(counter.clone())))
                .observability(manager.clone())
                .allow_image_input("default", ImagePolicy::default())
                .build_task_host()
                .await
                .unwrap();
            let server = tokio::spawn(async move {
                let path = if responses {
                    "/v1/responses"
                } else {
                    "/v1/chat/completions"
                };
                let last = if tools { 3 } else { 2 };
                for index in 0..=last {
                    let (socket, body, _) = receive(&listener, path).await;
                    let image = index != 0 && index != last;
                    if image {
                        inspect(&body, responses, index == 2);
                    } else {
                        assert!(!body.to_string().contains("data:image/"));
                    }
                    let raw = image && events && !tools;
                    assert_eq!(body["stream"], raw);
                    answer(socket, responses, tools && index == 1, raw).await;
                }
            });
            agent.chat("전후").await.unwrap();
            let turn = input();
            if events {
                let mut stream = agent.chat_input_stream_events(&turn).await.unwrap();
                let mut finals = vec![];
                while let Some(event) = stream.next().await {
                    match event {
                        AgentStreamEvent::Final(response) => finals.push(response.content),
                        AgentStreamEvent::Chunk(StreamChunk::Error { message }) => {
                            panic!("{message}")
                        }
                        _ => {}
                    }
                }
                assert_eq!(finals, ["done"]);
            } else {
                assert_eq!(agent.chat_input(&turn).await.unwrap().content, "done");
            }
            assert_eq!(counter.load(Ordering::SeqCst), usize::from(tools));
            let candidates = agent.image_url_candidates();
            assert_eq!(candidates.len(), usize::from(tools));
            if tools {
                assert_eq!(
                    candidates[0],
                    (
                        "probe".into(),
                        "chosen".into(),
                        "https://public.test/sample.png".into()
                    )
                );
            }
            agent.chat("next").await.unwrap();
            server.await.unwrap();
            let snapshot = agent.save_state().await.unwrap();
            let observed = serde_json::to_string(&manager.raw_events()).unwrap();
            for format in [ImageFormat::Png, ImageFormat::Jpeg] {
                let raw = STANDARD.encode(picture(format));
                assert!(!serde_json::to_string(&snapshot).unwrap().contains(&raw));
                assert!(!observed.contains(&raw));
            }
            let usage = manager.provider_usage();
            let expected = if tools { 4 } else { 3 };
            assert_eq!(usage.calls.len(), expected);
            assert_eq!(usage.total.known_http_attempts, expected as u64);
            assert_eq!(usage.total.reported_tokens, expected as u64 * 20);
            assert_eq!(usage.total.priced, expected as u64);
            assert!((usage.total.estimated_usd.unwrap() - 0.023 * expected as f64).abs() < 1e-10);
            assert_eq!(usage.total.estimated, 0);
        }
    }
}

#[tokio::test]
async fn session_images_are_explicit_scoped_and_not_snapshots() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mut policy = ImagePolicy::default();
    policy.retention = ai_agents_runtime::ImageRetention::Session;
    let yaml = "name: demo\nsystem_prompt: test\nattachments: {images: {retention: session, session: {max_images: 2}}}";
    let make = || {
        AgentBuilder::from_yaml(yaml)
            .unwrap()
            .llm(provider(&listener, false, false))
    };
    assert!(
        make()
            .allow_image_input("default", ImagePolicy::default())
            .build()
            .is_err()
    );
    let agent = make().allow_image_input("default", policy).build().unwrap();
    let other = make().allow_image_input("default", policy).build().unwrap();
    let server = tokio::spawn(async move {
        for expected in [2, 0, 1] {
            let (socket, body, _) = receive(&listener, "/v1/chat/completions").await;
            let body = body.to_string();
            assert_eq!(body.matches("data:image/").count(), expected);
            if expected == 1 {
                assert!(body.contains(&STANDARD.encode(picture(ImageFormat::Jpeg))));
            }
            if expected == 0 {
                assert!(body.contains("request_image_reference"));
            }
            answer(socket, false, false, false).await;
        }
    });
    agent.chat_input(&input()).await.unwrap();
    let refs = agent.session_images();
    assert_eq!(refs.len(), 2);
    assert!(other.select_image(refs[1]).is_err());
    let reused = TurnInput::new()
        .validated_image(agent.select_image(refs[1]).unwrap())
        .unwrap();
    assert!(other.chat_input(&reused).await.is_err());
    assert!(agent.chat_input(&input()).await.is_err());
    agent.chat("previous?").await.unwrap();
    agent.chat_input(&reused).await.unwrap();
    assert_eq!(agent.session_images(), refs);
    server.await.unwrap();
    let snapshot = agent.save_state().await.unwrap();
    let raw = serde_json::to_string(&snapshot).unwrap();
    assert!(!raw.contains(&STANDARD.encode(picture(ImageFormat::Jpeg))));
    other.restore_state(snapshot).await.unwrap();
    assert!(other.session_images().is_empty());
    agent.set_actor_id("next").unwrap();
    assert!(agent.session_images().is_empty());
    assert!(agent.chat_input(&reused).await.is_err());
    let epoch = agent.image_epoch();
    agent.reset().await.unwrap();
    assert_ne!(agent.image_epoch(), epoch);
}

#[tokio::test]
async fn repeated_draft_original_counts_once_in_catalog_and_twice_on_wire() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mut policy = ImagePolicy::default();
    policy.retention = ai_agents_runtime::ImageRetention::Session;
    let agent = AgentBuilder::from_yaml("name: repeat\nsystem_prompt: test\nattachments: {images: {retention: session, session: {max_images: 1}}}").unwrap()
        .llm(provider(&listener, false, false)).allow_image_input("default", policy).build().unwrap();
    let x = ai_agents_runtime::ValidatedImage::new(picture(ImageFormat::Png), policy).unwrap();
    let input = TurnInput::new()
        .text("전")
        .validated_image(x.clone())
        .unwrap()
        .text("후")
        .validated_image(x)
        .unwrap();
    agent.check_image_submission(&input).unwrap();
    let server = tokio::spawn(async move {
        let (socket, body, _) = receive(&listener, "/v1/chat/completions").await;
        assert_eq!(body.to_string().matches("data:image/").count(), 2);
        answer(socket, false, false, false).await;
    });
    agent.chat_input(&input).await.unwrap();
    server.await.unwrap();
    assert_eq!(agent.session_images().len(), 1);
    let previous = agent.session_images()[0];
    let old_draft = TurnInput::new()
        .validated_image(agent.select_image(previous).unwrap())
        .unwrap();
    agent.start_new_session().await.unwrap();
    assert!(agent.session_images().is_empty());
    assert!(agent.select_image(previous).is_err());
    assert!(agent.check_image_submission(&old_draft).is_err());
}

#[cfg(feature = "sqlite")]
#[derive(Default)]
struct ImageAudit(AtomicUsize);

#[cfg(feature = "sqlite")]
#[async_trait]
impl ai_agents_hooks::AgentHooks for ImageAudit {
    // Inspect actual hook payloads separately from provider envelopes.
    async fn on_llm_start(&self, messages: &[ai_agents_core::ChatMessage]) {
        let text = serde_json::to_string(messages).unwrap();
        for format in [ImageFormat::Png, ImageFormat::Jpeg] {
            assert!(!text.contains(&STANDARD.encode(picture(format))));
        }
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

#[cfg(feature = "sqlite")]
#[derive(Default)]
struct Batch {
    events: parking_lot::Mutex<Vec<String>>,
    release: tokio::sync::Notify,
}

#[cfg(feature = "sqlite")]
#[async_trait]
impl Tool for Batch {
    fn id(&self) -> &str {
        "lookup"
    }
    fn name(&self) -> &str {
        self.id()
    }
    fn description(&self) -> &str {
        "Independent lookup"
    }
    fn input_schema(&self) -> Value {
        json!({"type":"object","properties":{}})
    }
    fn safety_metadata(&self) -> ai_agents_core::ToolSafetyMetadata {
        ai_agents_core::ToolSafetyMetadata::compute()
    }
    async fn execute(&self, _: Value, ctx: ToolExecutionContext) -> ToolResult {
        let id = ctx.call_id;
        self.events.lock().push(id.clone());
        if id == "A" {
            self.release.notified().await;
        }
        self.events.lock().push(format!("{id}:end"));
        if id == "C" {
            self.release.notify_one();
        }
        ToolResult::ok(format!("result-{id}"))
    }
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn persistent_images_follow_parallel_results_then_require_reselection() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("batch.db");
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let model = provider(&listener, true, true);
    let batch = Arc::new(Batch::default());
    let mut config = ObservabilityConfig {
        enabled: true,
        ..Default::default()
    };
    config.cost.enabled = true;
    config.cost.pricing.insert(
        "fixture".into(),
        ai_agents_observability::ModelPricing {
            input_per_1k: 1.0,
            output_per_1k: 2.0,
        },
    );
    let manager = ObservabilityManager::new(config);
    let source = "name: demo\nsystem_prompt: test\ntools: [lookup]\nparallel_tools: {max_parallel: 2}\nattachments: {images: {retention: persistent, store: {kind: session}}}";
    let spec = ai_agents_runtime::spec::PreparedAgentSpec::from_yaml_strict(source).unwrap();
    let make = |db| {
        let agent = AgentBuilder::from_prepared_spec(spec.clone())
            .llm(model.clone())
            .auto_configure_features()
            .unwrap()
            .tool(batch.clone())
            .observability(manager.clone())
            .allow_image_input("default", spec.image_policy().unwrap())
            .storage(Arc::new(db))
            .build()
            .unwrap();
        agent.enable_image_storage("alice", None).unwrap();
        agent
    };
    let server = tokio::spawn(async move {
        for turn in 0..5 {
            let (mut socket, body, _) = receive(&listener, "/v1/responses").await;
            assert_eq!(body["model"], "fixture");
            match turn {
                1 => {
                    inspect(&body, true, false);
                    let calls = ["A", "B", "C"].map(|id| json!({"type":"function_call","id":format!("item-{id}"),"call_id":id,"name":"lookup","arguments":"{}"}));
                    let response = json!({"id":"batch","status":"completed","output":calls,"usage":{"input_tokens":17,"output_tokens":3,"total_tokens":20}}).to_string();
                    socket.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response}", response.len()).as_bytes()).await.unwrap();
                    continue;
                }
                2 => {
                    inspect(&body, true, false);
                    let outputs: Vec<_> = body["input"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .filter(|v| v["type"] == "function_call_output")
                        .collect();
                    assert_eq!(outputs.len(), 3);
                    for (output, id) in outputs.iter().zip(["A", "B", "C"]) {
                        assert_eq!(output["call_id"], id);
                        assert_eq!(
                            serde_json::from_str::<String>(output["output"].as_str().unwrap())
                                .unwrap(),
                            format!("result-{id}")
                        );
                    }
                }
                4 => {
                    let raw = body.to_string();
                    assert_eq!(raw.matches("data:image/").count(), 1);
                    assert!(raw.contains(&STANDARD.encode(picture(ImageFormat::Jpeg))));
                }
                _ => assert!(!body.to_string().contains("data:image/")),
            }
            answer(socket, true, false, false).await;
        }
    });
    let agent = make(
        ai_agents_storage::SqliteStorage::new(path.to_str().unwrap())
            .await
            .unwrap(),
    );
    agent.chat("전후").await.unwrap();
    let result = tokio::time::timeout(
        std::time::Duration::from_secs(10),
        agent.chat_input(&input()),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(result.content, "done");
    assert_eq!(
        *batch.events.lock(),
        ["A", "B", "B:end", "C", "C:end", "A:end"]
    );
    agent.save_session("review").await.unwrap();
    drop(agent);
    let restored = make(
        ai_agents_storage::SqliteStorage::new(path.to_str().unwrap())
            .await
            .unwrap(),
    );
    assert!(restored.load_session("review").await.unwrap());
    restored.chat("next").await.unwrap();
    let selected = restored
        .select_image_async(restored.session_images()[1])
        .await
        .unwrap();
    restored
        .chat_input(&TurnInput::new().validated_image(selected).unwrap())
        .await
        .unwrap();
    server.await.unwrap();
    assert_eq!(batch.events.lock().len(), 6);
    let totals = manager.provider_usage().total;
    assert_eq!(
        (
            totals.known_http_attempts,
            totals.reported_tokens,
            totals.priced
        ),
        (5, 100, 5)
    );
    assert!((totals.estimated_usd.unwrap() - 0.115).abs() < 1e-10);
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn explicit_zero_session_ttl_preserves_persistent_images_after_reopen() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("zero.db");
    let source = "name: demo\nsystem_prompt: test\nattachments: {images: {retention: persistent, store: {kind: session}}}";
    let prepared = ai_agents_runtime::spec::PreparedAgentSpec::from_yaml_strict(source).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let model = provider(&listener, false, false);
    let make = |db| {
        let agent = AgentBuilder::from_prepared_spec(prepared.clone())
            .llm(model.clone())
            .allow_image_input("default", prepared.image_policy().unwrap())
            .storage(Arc::new(db))
            .build()
            .unwrap();
        agent.enable_image_storage("alice", None).unwrap();
        agent
    };
    let server = tokio::spawn(async move {
        let (socket, _, _) = receive(&listener, "/v1/chat/completions").await;
        answer(socket, false, false, false).await;
    });
    let agent = make(
        ai_agents_storage::SqliteStorage::new(path.to_str().unwrap())
            .await
            .unwrap(),
    );
    agent
        .set_session_metadata(ai_agents_core::SessionMetadata {
            ttl_seconds: Some(0),
            ..Default::default()
        })
        .unwrap();
    agent.chat_input(&input()).await.unwrap();
    agent.save_session("keep").await.unwrap();
    server.await.unwrap();
    drop(agent);
    let restored = make(
        ai_agents_storage::SqliteStorage::new(path.to_str().unwrap())
            .await
            .unwrap(),
    );
    assert_eq!(restored.cleanup_expired_sessions().await.unwrap(), 0);
    assert!(restored.load_session("keep").await.unwrap());
    assert_eq!(restored.session_metadata().ttl_seconds, Some(0));
    assert_eq!(restored.session_images().len(), 2);
    restored
        .select_image_async(restored.session_images()[1])
        .await
        .unwrap();
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn persistent_originals_and_reversed_placements_survive_actorless_restore() {
    use ai_agents_core::{AgentStorage, attachments::Partition};
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("chats.db");
    let db = Arc::new(
        ai_agents_storage::SqliteStorage::new(path.to_str().unwrap())
            .await
            .unwrap(),
    );
    let source = "name: demo\nsystem_prompt: test\nattachments: {images: {retention: persistent, store: {kind: session}}}";
    let prepared = ai_agents_runtime::spec::PreparedAgentSpec::from_yaml_strict(source).unwrap();
    let policy = prepared.image_policy().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let model = provider(&listener, false, false);
    let audit = Arc::new(ImageAudit::default());
    let mut config = ObservabilityConfig {
        enabled: true,
        ..Default::default()
    };
    config.cost.enabled = true;
    config.cost.pricing.insert(
        "fixture".into(),
        ai_agents_observability::ModelPricing {
            input_per_1k: 1.0,
            output_per_1k: 2.0,
        },
    );
    let manager = ObservabilityManager::new(config);
    let make = |grant: bool, owner: &str| {
        let builder = AgentBuilder::from_prepared_spec(prepared.clone())
            .llm(model.clone())
            .hooks(audit.clone())
            .observability(manager.clone())
            .storage(db.clone());
        let a = if grant {
            builder.allow_image_input("default", policy)
        } else {
            builder
        }
        .build()
        .unwrap();
        a.enable_image_storage(owner, None).unwrap();
        a
    };
    let agent = make(true, "alice");
    let server = tokio::spawn(async move {
        for count in [2, 0, 2, 2, 1] {
            let (socket, body, _) = receive(&listener, "/v1/chat/completions").await;
            assert_eq!(body.to_string().matches("data:image/").count(), count);
            if count == 1 {
                assert!(
                    body.to_string()
                        .contains(&STANDARD.encode(picture(ImageFormat::Jpeg)))
                )
            }
            answer(socket, false, false, false).await;
        }
    });
    agent.chat_input(&input()).await.unwrap();
    let refs = agent.session_images();
    agent.chat("전후").await.unwrap();
    for pair in [[1, 0], [0, 0]] {
        let t = TurnInput::new()
            .text("전")
            .validated_image(agent.select_image(refs[pair[0]]).unwrap())
            .unwrap()
            .text("후")
            .validated_image(agent.select_image(refs[pair[1]]).unwrap())
            .unwrap();
        agent.chat_input(&t).await.unwrap();
    }
    assert!(agent.list_sessions().await.unwrap().is_empty());
    agent.save_session("review").await.unwrap();
    let p = Partition {
        owner: "alice".into(),
        agent: "demo".into(),
        namespace: vec![],
    };
    let sessions = db.image_sessions().unwrap();
    let record = sessions.load(&p, "review").await.unwrap().unwrap();
    let m = record.manifest;
    assert_eq!(m.originals.len(), 2);
    let x = m.originals[0].id;
    let y = m.originals[1].id;
    assert_eq!(
        m.placements.iter().map(|v| v.original).collect::<Vec<_>>(),
        [x, y, y, x, x, x]
    );
    assert_eq!(
        m.placements.iter().map(|v| v.offset).collect::<Vec<_>>(),
        [3, 6, 3, 6, 3, 6]
    );
    assert!(!make(true, "bob").load_session("review").await.unwrap());
    let no_model = make(false, "alice");
    assert!(no_model.load_session("review").await.unwrap());
    assert_eq!(no_model.session_images().len(), 2);
    assert!(no_model.image_destination().is_none());
    let restored = make(true, "alice");
    assert!(restored.load_session("review").await.unwrap());
    assert!(restored.select_image_async(refs[1]).await.is_err());
    let image = restored
        .select_image_async(restored.session_images()[1])
        .await
        .unwrap();
    assert!(agent.delete_session("review").await.is_err());
    restored
        .chat_input(&TurnInput::new().validated_image(image).unwrap())
        .await
        .unwrap();
    server.await.unwrap();
    assert_eq!(audit.0.load(Ordering::SeqCst), 5);
    let usage = manager.provider_usage();
    assert_eq!(usage.calls.len(), 5);
    assert_eq!(usage.total.known_http_attempts, 5);
    assert_eq!(usage.total.reported_tokens, 100);
    assert_eq!(usage.total.priced, 5);
    assert!((usage.total.estimated_usd.unwrap() - 0.115).abs() < 1e-10);
    let observed = serde_json::to_string(&manager.raw_events()).unwrap();
    let checkpoint = ai_agents_runtime::autonomy::TaskRuntimeCheckpoint::between_turns(
        restored.save_state_full().await.unwrap(),
    )
    .unwrap();
    let snapshot = serde_json::to_string(&checkpoint).unwrap();
    assert!(!snapshot.contains("data:image/"));
    for format in [ImageFormat::Png, ImageFormat::Jpeg] {
        let raw = STANDARD.encode(picture(format));
        assert!(!observed.contains(&raw) && !snapshot.contains(&raw));
    }
    restored.save_session("copy").await.unwrap();
    agent.delete_session("review").await.unwrap();
    assert!(
        restored
            .select_image_async(restored.session_images()[0])
            .await
            .is_ok()
    );
    let copy = sessions.load(&p, "copy").await.unwrap().unwrap();
    assert_eq!(copy.manifest.originals[0].expires, m.originals[0].expires);
    let review = restored.review_image_save("copy").await.unwrap();
    restored
        .save_reviewed_images(&review, ai_agents_runtime::ImageSaveChoice::TextOnly)
        .await
        .unwrap();
    assert!(restored.session_images().is_empty());
    assert!(
        restored
            .save_reviewed_images(&review, ai_agents_runtime::ImageSaveChoice::Originals)
            .await
            .is_err()
    );
}

// Independent connections share durable objects, never a runtime catalog or a path.
#[cfg(feature = "sqlite")]
#[tokio::test]
async fn pathless_reopen_preserves_both_versions_and_rejects_missing_objects() {
    use ai_agents_core::{
        AgentError, AgentStorage,
        attachments::{AttachmentStore, OriginalBytes, Partition},
    };
    use uuid::Uuid;
    #[derive(Clone)]
    struct Media {
        id: Uuid,
        owner: Partition,
        data: Arc<parking_lot::Mutex<std::collections::BTreeMap<Uuid, OriginalBytes>>>,
        reads: Arc<AtomicUsize>,
    }
    #[async_trait]
    impl AttachmentStore for Media {
        // The installed identity, not the logical name, must survive reopening.
        fn binding(&self) -> Uuid {
            self.id
        }
        // Only immutable versions from this partition belong in this fixture.
        async fn put(
            &self,
            p: &Partition,
            v: Uuid,
            b: OriginalBytes,
        ) -> ai_agents_core::Result<()> {
            assert!(p == &self.owner);
            assert!(self.data.lock().insert(v, b).is_none());
            Ok(())
        }
        // Count reads separately from catalog operations.
        async fn get(
            &self,
            p: &Partition,
            v: Uuid,
            limit: usize,
        ) -> ai_agents_core::Result<OriginalBytes> {
            assert!(p == &self.owner);
            self.reads.fetch_add(1, Ordering::SeqCst);
            self.data
                .lock()
                .get(&v)
                .filter(|b| b.0.len() <= limit)
                .cloned()
                .ok_or_else(|| AgentError::Persistence("missing version".into()))
        }
        // Reclamation must not cross the owner boundary.
        async fn remove(&self, p: &Partition, v: Uuid) -> ai_agents_core::Result<()> {
            assert!(p == &self.owner);
            self.data.lock().remove(&v);
            Ok(())
        }
    }
    let media = Media {
        id: Uuid::new_v4(),
        owner: Partition {
            owner: "alice".into(),
            agent: "demo".into(),
            namespace: vec![],
        },
        data: Default::default(),
        reads: Default::default(),
    };
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("store.db");
    let open = || ai_agents_storage::SqliteStorage::new(path.to_str().unwrap());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let model = provider(&listener, false, false);
    let yaml = "name: demo\nsystem_prompt: test\nattachments: {images: {retention: persistent, store: {kind: external, name: media}}}";
    let spec = ai_agents_runtime::spec::PreparedAgentSpec::from_yaml_strict(yaml).unwrap();
    let make = |db: Arc<ai_agents_storage::SqliteStorage>, handle: Media| {
        let a = AgentBuilder::from_prepared_spec(spec.clone())
            .llm(model.clone())
            .allow_image_input("default", spec.image_policy().unwrap())
            .storage(db)
            .build()
            .unwrap();
        a.enable_image_storage("alice", Some(("media", Arc::new(handle))))
            .unwrap();
        a
    };
    let first = make(Arc::new(open().await.unwrap()), media.clone());
    let server = tokio::spawn(async move {
        let (socket, text, _) = receive(&listener, "/v1/chat/completions").await;
        assert!(!text.to_string().contains("data:image/"));
        answer(socket, false, false, false).await;
        let (socket, body, _) = receive(&listener, "/v1/chat/completions").await;
        inspect(&body, false, false);
        answer(socket, false, false, false).await;
        listener
    });
    first.chat("전후").await.unwrap();
    let stale = first.review_image_save("pair").await.unwrap();
    first.chat_input(&input()).await.unwrap();
    let listener = server.await.unwrap();
    assert!(
        first
            .save_reviewed_images(&stale, ai_agents_runtime::ImageSaveChoice::Originals)
            .await
            .is_err()
    );
    assert!(media.data.lock().is_empty());
    assert!(first.list_sessions().await.unwrap().is_empty());
    let pending = TurnInput::new()
        .validated_image(first.select_image(first.session_images()[0]).unwrap())
        .unwrap();
    first.save_session("pair").await.unwrap();
    // A volatile selection cannot silently become a pinned read after a save.
    assert!(first.check_image_submission(&pending).is_err());
    drop(pending);
    drop(first);
    let db = Arc::new(open().await.unwrap());
    let wrong = make(
        db.clone(),
        Media {
            id: Uuid::new_v4(),
            ..media.clone()
        },
    );
    assert!(wrong.load_session("pair").await.is_err());
    let next = make(db.clone(), media.clone());
    assert!(next.load_session("pair").await.unwrap());
    let refs = next.available_images();
    assert_eq!(refs.len(), 2);
    let record = db
        .image_sessions()
        .unwrap()
        .load(&media.owner, "pair")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(media.reads.load(Ordering::SeqCst), 0);
    for (index, format) in [ImageFormat::Png, ImageFormat::Jpeg]
        .into_iter()
        .enumerate()
    {
        let o = &record.manifest.originals[index];
        assert_eq!(record.manifest.placements[index].version, o.version);
        assert_eq!(o.digest[..], Sha256::digest(picture(format))[..]);
        assert_eq!(
            next.select_image_async(refs[index])
                .await
                .unwrap()
                .mime_type(),
            o.mime
        );
    }
    assert_eq!(media.reads.load(Ordering::SeqCst), 2);
    media
        .data
        .lock()
        .remove(&record.manifest.originals[1].version)
        .unwrap();
    assert!(next.select_image_async(refs[1]).await.is_err());
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(50), listener.accept())
            .await
            .is_err()
    );
}

// Exercise authorized Rust children independently of the CLI's local text-child grant.
#[cfg(feature = "sqlite")]
#[tokio::test]
async fn child_originals_are_scoped_by_parent_for_both_stores() {
    use ai_agents_core::{
        AgentStorage,
        attachments::{AttachmentStore, Partition},
    };
    use ai_agents_runtime::spawner::NamespacedStorage;
    for external in [false, true] {
        let tmp = tempfile::tempdir().unwrap();
        let db = Arc::new(
            ai_agents_storage::SqliteStorage::new(tmp.path().join("children.db").to_str().unwrap())
                .await
                .unwrap(),
        );
        let media = tmp.path().join("media");
        std::fs::create_dir(&media).unwrap();
        let files = Arc::new(ai_agents_storage::FileAttachmentStore::open(media).unwrap())
            as Arc<dyn AttachmentStore>;
        let kind = if external {
            "kind: external, name: media"
        } else {
            "kind: session"
        };
        let yaml = format!(
            "name: helper\nsystem_prompt: test\nattachments: {{images: {{retention: persistent, store: {{{kind}}}}}}}"
        );
        let spec = ai_agents_runtime::spec::PreparedAgentSpec::from_yaml_strict(&yaml).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let a = Partition {
            owner: "alice".into(),
            agent: "A".into(),
            namespace: vec![],
        };
        let b = Partition {
            agent: "B".into(),
            ..a.clone()
        };
        let make = |parent: &Partition| {
            let adapter = Arc::new(NamespacedStorage::new(db.clone(), "worker"));
            adapter
                .bind_image_child(parent, "worker", "helper")
                .unwrap();
            let agent = AgentBuilder::from_prepared_spec(spec.clone())
                .llm(provider(&listener, false, false))
                .allow_image_input("default", spec.image_policy().unwrap())
                .storage(adapter.clone())
                .build()
                .unwrap();
            agent
                .enable_image_storage("alice", external.then(|| ("media", files.clone())))
                .unwrap();
            (agent, adapter)
        };
        let (first, adapter) = make(&a);
        let (other, _) = make(&b);
        assert!(adapter.bind_image_child(&b, "worker", "helper").is_err());
        let scoped = adapter.image_sessions().unwrap();
        let child = a.child("worker", "helper");
        for foreign in [
            b.child("worker", "helper"),
            a.child("other", "helper"),
            Partition {
                owner: "bob".into(),
                ..child.clone()
            },
        ] {
            assert!(scoped.list(&foreign).await.is_err());
        }
        let nested = NamespacedStorage::new(adapter, "nested");
        nested.bind_image_child(&child, "nested", "helper").unwrap();
        assert_eq!(
            nested.image_namespace(),
            ["A", "worker", "helper", "nested"]
        );
        let server = tokio::spawn(async move {
            for _ in 0..2 {
                let (socket, _, _) = receive(&listener, "/v1/chat/completions").await;
                answer(socket, false, false, false).await;
            }
        });
        first.chat_input(&input()).await.unwrap();
        first.save_session("shared").await.unwrap();
        assert!(!other.load_session("shared").await.unwrap());
        assert!(other.list_sessions().await.unwrap().is_empty());
        other.chat_input(&input()).await.unwrap();
        other.save_session("shared").await.unwrap();
        other.delete_session("shared").await.unwrap();
        db.image_sessions()
            .unwrap()
            .cleanup(&b.child("worker", "helper"), external.then_some(files))
            .await
            .unwrap();
        assert!(first.load_session("shared").await.unwrap());
        assert!(
            first
                .select_image_async(first.session_images()[1])
                .await
                .is_ok()
        );
        server.await.unwrap();
    }
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn exported_expiry_releases_capacity_without_rebinding() {
    expiry_releases_capacity(true).await;
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn saved_expiry_releases_capacity_and_prunes_only_expired_placements() {
    expiry_releases_capacity(false).await;
}

// A volatile export and a bound save must agree on absolute expiry and reviewed exclusions.
#[cfg(feature = "sqlite")]
async fn expiry_releases_capacity(export: bool) {
    use ai_agents_core::{AgentStorage, attachments::Partition};
    let tmp = tempfile::tempdir().unwrap();
    let db = Arc::new(
        ai_agents_storage::SqliteStorage::new(tmp.path().join("export.db").to_str().unwrap())
            .await
            .unwrap(),
    );
    let source = "name: demo\nsystem_prompt: test\nattachments: {images: {retention: persistent, store: {kind: session}, persistent: {max_images: 1, ttl_seconds: 1}}}";
    let prepared = ai_agents_runtime::spec::PreparedAgentSpec::from_yaml_strict(source).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let agent = AgentBuilder::from_yaml(source)
        .unwrap()
        .llm(provider(&listener, false, false))
        .allow_image_input("default", prepared.image_policy().unwrap())
        .storage(db.clone())
        .build()
        .unwrap();
    agent.enable_image_storage("alice", None).unwrap();
    let server = tokio::spawn(async move {
        for mime in ["png", "jpeg"] {
            let (socket, body, _) = receive(&listener, "/v1/chat/completions").await;
            assert!(body.to_string().contains(&format!("data:image/{mime}")));
            answer(socket, false, false, false).await;
        }
    });
    let one = |format| {
        TurnInput::new()
            .text("describe")
            .image(picture(format))
            .unwrap()
    };
    agent.chat_input(&one(ImageFormat::Png)).await.unwrap();
    let old = agent.session_images()[0];
    let draft = TurnInput::new()
        .validated_image(agent.select_image(old).unwrap())
        .unwrap();
    if export {
        agent.save_to(db.as_ref(), "export").await.unwrap();
    } else {
        agent.save_session("review").await.unwrap();
    }
    let stale = agent.review_image_save("review").await.unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(1100)).await;
    assert!(agent.image_expired(old));
    assert!(agent.available_images().is_empty());
    assert!(agent.select_image_async(old).await.is_err());
    assert!(agent.check_image_submission(&draft).is_err());
    assert!(
        agent
            .save_reviewed_images(&stale, ai_agents_runtime::ImageSaveChoice::Originals)
            .await
            .is_err()
    );
    agent.cleanup_expired_sessions().await.unwrap();
    agent.chat_input(&one(ImageFormat::Jpeg)).await.unwrap();
    let epoch = agent.image_epoch();
    let new = *agent.session_images().last().unwrap();
    let review = agent.review_image_save("review").await.unwrap();
    assert_eq!(review.count(), 1);
    assert_eq!(review.expired_count(), 1);
    agent
        .save_reviewed_images(&review, ai_agents_runtime::ImageSaveChoice::Originals)
        .await
        .unwrap();
    assert_eq!(agent.image_epoch(), epoch);
    assert_eq!(agent.session_images(), [new]);
    assert_ne!(old.id, new.id);
    let p = Partition {
        owner: "alice".into(),
        agent: "demo".into(),
        namespace: vec![],
    };
    let m = db
        .image_sessions()
        .unwrap()
        .load(&p, "review")
        .await
        .unwrap()
        .unwrap()
        .manifest;
    assert_eq!(m.originals.len(), 1);
    assert_eq!(m.originals[0].mime, "image/jpeg");
    assert_eq!(m.placements.len(), 1);
    assert_eq!(m.placements[0].version, m.originals[0].version);
    assert!(agent.select_image_async(old).await.is_err());
    assert!(agent.load_session("review").await.unwrap());
    assert_eq!(agent.session_images().len(), 1);
    assert!(
        agent
            .select_image_async(agent.session_images()[0])
            .await
            .is_ok()
    );
    server.await.unwrap();
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn persistent_expiry_rejects_a_selected_draft_without_a_second_request() {
    let tmp = tempfile::tempdir().unwrap();
    let db = Arc::new(
        ai_agents_storage::SqliteStorage::new(tmp.path().join("expiry.db").to_str().unwrap())
            .await
            .unwrap(),
    );
    let source = "name: demo\nsystem_prompt: test\nattachments: {images: {retention: persistent, store: {kind: session}, persistent: {ttl_seconds: 1}}}";
    let prepared = ai_agents_runtime::spec::PreparedAgentSpec::from_yaml_strict(source).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let agent = AgentBuilder::from_yaml(source)
        .unwrap()
        .llm(provider(&listener, false, false))
        .allow_image_input("default", prepared.image_policy().unwrap())
        .storage(db.clone())
        .build()
        .unwrap();
    agent.enable_image_storage("alice", None).unwrap();
    agent.set_actor_id("person").unwrap();
    let server = tokio::spawn(async move {
        let (socket, _, _) = receive(&listener, "/v1/chat/completions").await;
        answer(socket, false, false, false).await;
        listener
    });
    let review = agent.review_image_save("review").await.unwrap();
    agent.chat_input(&input()).await.unwrap();
    assert!(
        agent
            .save_reviewed_images(&review, ai_agents_runtime::ImageSaveChoice::Originals)
            .await
            .is_err()
    );
    agent.save_to(db.as_ref(), "export").await.unwrap();
    agent.save_session("review").await.unwrap();
    agent.clear_actor_id().unwrap();
    assert!(agent.load_session("review").await.unwrap());
    assert_eq!(agent.actor_id().as_deref(), Some("person"));
    let reference = agent.session_images()[0];
    let image = agent.select_image_async(reference).await.unwrap();
    let draft = TurnInput::new().validated_image(image).unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(1050)).await;
    assert!(agent.image_expired(reference));
    assert!(agent.select_image_async(reference).await.is_err());
    assert!(agent.chat_input(&draft).await.is_err());
    drop(draft);
    agent.cleanup_expired_sessions().await.unwrap();
    assert!(agent.load_session("review").await.unwrap());
    assert!(agent.save_session("review").await.is_err());
    let listener = server.await.unwrap();
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(50), listener.accept())
            .await
            .is_err()
    );
}

#[tokio::test]
async fn expired_images_cannot_be_submitted_from_an_old_draft() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mut policy = ImagePolicy::default();
    policy.retention = ai_agents_runtime::ImageRetention::Session;
    let agent=AgentBuilder::from_yaml("name: demo\nsystem_prompt: test\nattachments: {images: {retention: session, session: {ttl_seconds: 1}}}").unwrap().llm(provider(&listener,false,false)).allow_image_input("default",policy).build().unwrap();
    let server = tokio::spawn(async move {
        let (socket, _, _) = receive(&listener, "/v1/chat/completions").await;
        answer(socket, false, false, false).await;
    });
    agent.chat_input(&input()).await.unwrap();
    server.await.unwrap();
    let previous = agent.session_images()[0];
    let draft = TurnInput::new()
        .validated_image(agent.select_image(previous).unwrap())
        .unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(1050)).await;
    assert!(agent.session_images().is_empty());
    assert!(agent.select_image(previous).is_err());
    assert!(agent.check_image_submission(&draft).is_err());
}

#[test]
fn validation_rejects_corruption_wrong_formats_and_unimplemented_policies() {
    for bytes in [
        vec![],
        vec![1, 2, 3],
        b"GIF89a".to_vec(),
        picture(ImageFormat::Jpeg)[..60].to_vec(),
    ] {
        assert!(TurnInput::new().image(bytes).is_err());
    }
    let mut broken = picture(ImageFormat::Png);
    let middle = broken.len() / 2;
    broken[middle] ^= 123;
    assert!(TurnInput::new().image(broken).is_err());
    for policy in [
        "max_images: 0",
        "max_bytes: 99999999",
        "retention: persistent",
        "retention: session, session: {ttl_seconds: 1801}",
        "retention: session, session: {max_images: 0}",
        "retention: turn, session: {}",
        "retention: session, session: {unknown: 1}",
        "max_iamges: 1",
        "store: media",
    ] {
        assert!(
            AgentBuilder::from_yaml(&format!(
                "name: a\nsystem_prompt: b\nattachments:\n  images: {{{policy}}}\n"
            ))
            .is_err()
        );
    }
}

// Replacement under an identical alias/model must not inherit an earlier host decision.
#[tokio::test]
async fn image_grants_do_not_survive_rebinding() {
    let first = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let other = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let result = AgentBuilder::from_yaml("name: demo\nsystem_prompt: test")
        .unwrap()
        .llm_alias("default", provider(&first, false, false))
        .allow_image_input("default", ImagePolicy::default())
        .llm_alias("default", provider(&other, false, false))
        .build();
    assert!(
        result
            .err()
            .unwrap()
            .to_string()
            .contains("image destination")
    );
}

// A partial stream is never a receipt or a reason to resend to another destination.
#[tokio::test]
async fn interrupted_image_stream_never_falls_back_or_leaks_into_next_turn() {
    for cancel in [true, false] {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let backup = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let agent = AgentBuilder::from_yaml(FALLBACK)
            .unwrap()
            .llm_alias("default", provider(&listener, false, false))
            .llm_alias("backup", provider(&backup, false, false))
            .allow_image_input("default", ImagePolicy::default())
            .build()
            .unwrap();
        let peer = tokio::spawn(async move {
            let (mut s, body, _) = receive(&listener, "/v1/chat/completions").await;
            assert!(body.to_string().contains("data:image/png"));
            let delta =
                json!({"choices":[{"index":0,"delta":{"content":"partial"},"finish_reason":null}]});
            s.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {delta}\n\n").as_bytes()).await.unwrap();
            drop(s);
            let (s, body, _) = receive(&listener, "/v1/chat/completions").await;
            assert!(!body.to_string().contains("data:image/"));
            answer(s, false, false, false).await;
        });
        let turn = input();
        let mut stream = agent.chat_input_stream_events(&turn).await.unwrap();
        assert!(
            matches!(stream.next().await,Some(AgentStreamEvent::Chunk(StreamChunk::Content{text})) if text=="partial")
        );
        if !cancel {
            let tail = stream.by_ref().collect::<Vec<_>>().await;
            assert!(
                tail.iter()
                    .any(|v| matches!(v, AgentStreamEvent::Chunk(StreamChunk::Error { .. })))
            );
            assert!(!tail.iter().any(|v| matches!(v, AgentStreamEvent::Final(_))));
        }
        drop(stream);
        assert_eq!(agent.chat("next").await.unwrap().content, "done");
        peer.await.unwrap();
        assert!(futures::poll!(Box::pin(backup.accept())).is_pending());
    }
}

// Use a real recoverable failure rather than checking only an unsupported provider flag.
#[tokio::test]
async fn failed_image_request_cannot_transfer_to_another_endpoint() {
    for stream in [false, true] {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let backup = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let agent = AgentBuilder::from_yaml(FALLBACK)
            .unwrap()
            .llm_alias("default", provider(&listener, false, false))
            .llm_alias("backup", provider(&backup, false, false))
            .allow_image_input("default", ImagePolicy::default())
            .build()
            .unwrap();
        let peer = tokio::spawn(async move {
            let (mut socket, body, _) = receive(&listener, "/v1/chat/completions").await;
            assert!(body.to_string().contains("data:image/png"));
            socket
                .write_all(
                    b"HTTP/1.1 503 Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                )
                .await
                .unwrap();
        });
        let turn = TurnInput::new().image(picture(ImageFormat::Png)).unwrap();
        let operation = async {
            if stream {
                let events = agent
                    .chat_input_stream_events(&turn)
                    .await
                    .unwrap()
                    .collect::<Vec<_>>()
                    .await;
                assert!(
                    events
                        .iter()
                        .any(|v| matches!(v, AgentStreamEvent::Chunk(StreamChunk::Error { .. })))
                );
                assert!(
                    !events
                        .iter()
                        .any(|v| matches!(v, AgentStreamEvent::Final(_)))
                );
            } else {
                assert!(agent.chat_input(&turn).await.is_err());
            }
        };
        tokio::select! { _=operation => {}, _=backup.accept() => panic!("image disclosed to backup") }
        peer.await.unwrap();
    }
}

// The same handle serves routing and generation. Only main requests have the separate parts capability.
#[derive(Default)]
struct Routed {
    plain: AtomicUsize,
    images: AtomicUsize,
}

#[async_trait]
impl LLMProvider for Routed {
    fn provider_name(&self) -> &str {
        "routed"
    }
    fn supports(&self, _: ai_agents_core::LLMFeature) -> bool {
        false
    }
    fn configured_tool_choice(&self) -> Option<ToolChoice> {
        Some(ToolChoice::Required)
    }
    fn validate_image_generation(
        &self,
        request: &ai_agents_core::GenerationRequest<'_>,
    ) -> Result<(), LLMError> {
        assert_eq!(request.required_images, 2);
        assert!(
            request
                .messages
                .iter()
                .all(|m| !m.content.contains("base64"))
        );
        Ok(())
    }
    async fn complete_images(
        &self,
        request: ai_agents_core::ImageRequest<'_>,
    ) -> Result<ai_agents_core::LLMResponse, LLMError> {
        let messages = request.generation().messages;
        assert_eq!(messages[request.position()].content, "전후");
        let body = match self.images.fetch_add(1, Ordering::SeqCst) {
            0 => "no tool",
            1 => {
                assert!(request.position() + 1 < messages.len());
                assert!(
                    messages
                        .last()
                        .unwrap()
                        .content
                        .contains("previous response")
                );
                r#"{"tool":"probe","arguments":{}}"#
            }
            2 => "done",
            _ => panic!("repeated image dispatch"),
        };
        Ok(ai_agents_core::LLMResponse::new(
            body,
            ai_agents_core::FinishReason::Stop,
        ))
    }
    async fn complete(
        &self,
        messages: &[ai_agents_core::ChatMessage],
        _: Option<&LLMConfig>,
    ) -> Result<ai_agents_core::LLMResponse, LLMError> {
        assert!(messages.iter().all(|m| !m.content.contains("base64")));
        self.plain.fetch_add(1, Ordering::SeqCst);
        Ok(ai_agents_core::LLMResponse::new(
            "text",
            ai_agents_core::FinishReason::Stop,
        ))
    }
    async fn complete_stream(
        &self,
        _: &[ai_agents_core::ChatMessage],
        _: Option<&LLMConfig>,
    ) -> Result<ai_agents_core::ImageStream, LLMError> {
        panic!("expected buffered generation")
    }
}

// Run a real auxiliary role inside the live turn, deliberately sharing the main implementation.
struct SummarizeOnStart(Arc<Routed>);
#[async_trait]
impl ai_agents_hooks::AgentHooks for SummarizeOnStart {
    async fn on_llm_start(&self, messages: &[ai_agents_core::ChatMessage]) {
        use ai_agents_memory::Summarizer;
        let summary = ai_agents_memory::LLMSummarizer::new(self.0.clone())
            .summarize(messages)
            .await
            .unwrap();
        assert_eq!(summary, "text");
    }
}

// A corrected decision and tool follow-up still own exactly the original images, never the auxiliary provider.
#[tokio::test]
async fn request_compaction_preserves_images_through_correction_and_tool_follow_up() {
    use ai_agents_core::ChatMessage;
    use ai_agents_llm::mock::MockLLMProvider;
    let llm = Arc::new(Routed::default());
    let counter = Arc::new(AtomicUsize::new(0));
    let mut aux = MockLLMProvider::new("history");
    aux.set_response("older context");
    let agent = AgentBuilder::from_yaml("name: Image\nsystem_prompt: Use tools\ntools: [probe]\nmax_context_tokens: 8192\nmemory: {type: compacting, compress_at_context_percent: 20, summarizer_llm: history}\n").unwrap()
        .llm(llm.clone()).llm_alias("history", Arc::new(aux.clone()))
        .tool(Arc::new(Counter(counter.clone())))
        .allow_image_input("default", ImagePolicy::default()).build().unwrap();
    let mut saved = agent.save_state().await.unwrap();
    saved.memory.messages = vec![
        ChatMessage::user("prior ".repeat(1300)),
        ChatMessage::assistant("previous answer"),
    ];
    agent.restore_state(saved).await.unwrap();
    assert_eq!(agent.chat_input(&input()).await.unwrap().content, "done");
    assert_eq!(counter.load(Ordering::SeqCst), 1);
    assert_eq!(llm.images.load(Ordering::SeqCst), 3);
    assert_eq!(llm.plain.load(Ordering::SeqCst), 0);
    for call in aux.call_history() {
        let text = &call.messages[0].content;
        assert!(text.contains("previous answer"));
        assert!(!text.contains("전후") && !text.contains("base64") && !text.contains("probe"));
    }
    assert!(aux.call_count() > 0);
}

#[tokio::test]
async fn corrective_prompt_never_rebinds_images_or_estimates_missing_usage() {
    let llm = Arc::new(Routed::default());
    let counter = Arc::new(AtomicUsize::new(0));
    let manager = ObservabilityManager::new(ObservabilityConfig {
        enabled: true,
        ..Default::default()
    });
    let agent = AgentBuilder::new()
        .system_prompt("Use tools")
        .hooks(Arc::new(SummarizeOnStart(llm.clone())))
        .llm(llm.clone())
        .tool(Arc::new(Counter(counter.clone())))
        .observability(manager.clone())
        .allow_image_input("default", ImagePolicy::default())
        .build()
        .unwrap();
    let answer = agent.chat_input(&input()).await.unwrap();
    assert_eq!(answer.content, "done");
    assert_eq!(counter.load(Ordering::SeqCst), 1);
    assert_eq!(llm.images.load(Ordering::SeqCst), 3);
    assert_eq!(llm.plain.load(Ordering::SeqCst), 2);
    let usage = manager.provider_usage();
    assert_eq!(usage.total.missing, 3);
    assert_eq!(usage.total.estimated, 0);
}

// Force real compaction after a tool exchange; the resulting summary must never acquire live parts.
#[tokio::test]
async fn compacted_turn_does_not_disclose_originals_to_the_summarizer() {
    use ai_agents_memory::{CompactingMemory, CompactingMemoryConfig, LLMSummarizer, Memory};
    let llm = Arc::new(Routed::default());
    let memory = Arc::new(CompactingMemory::new(
        Arc::new(LLMSummarizer::new(llm.clone())),
        CompactingMemoryConfig {
            compress_threshold: 2,
            max_recent_messages: 1,
            summarize_batch_size: 1,
            ..Default::default()
        },
    ));
    let agent = AgentBuilder::new()
        .system_prompt("Use tools")
        .llm(llm.clone())
        .memory(memory.clone())
        .tool(Arc::new(Counter(Arc::new(AtomicUsize::new(0)))))
        .allow_image_input("default", ImagePolicy::default())
        .build()
        .unwrap();
    agent.chat_input(&input()).await.unwrap();
    memory.compress(None).await.unwrap();
    assert!(memory.summarized_count() > 0);
    assert!(llm.plain.load(Ordering::SeqCst) > 0);
    assert_eq!(llm.images.load(Ordering::SeqCst), 3);
    assert!(
        !serde_json::to_string(&agent.save_state().await.unwrap())
            .unwrap()
            .contains("base64")
    );
}

// A missing original message or a state transition to another handle closes the grant.
#[tokio::test]
async fn image_anchor_loss_and_changed_state_do_not_send_to_either_provider() {
    let yaml = r#"name: guarded
system_prompt: test
tools: [probe]
llm: {default: default}
runtime:
  optimization:
    enabled: true
    pre_response_deterministic_transitions: true
states:
  initial: front
  states:
    front:
      transitions:
        - to: other
          guard: {context: {topic: {eq: next}}}
          timing: pre_response
    other: {prompt: different, llm: other}
"#;
    for switch in [false, true] {
        let first = Arc::new(Routed::default());
        let other = Arc::new(Routed::default());
        let mut builder = AgentBuilder::from_yaml(yaml)
            .unwrap()
            .llm_alias("default", first.clone())
            .llm_alias("other", other.clone())
            .tool(Arc::new(Counter(Arc::new(AtomicUsize::new(0)))));
        if !switch {
            builder = builder.memory(Arc::new(ai_agents_memory::InMemoryStore::new(0)));
        }
        let agent = builder
            .allow_image_input("default", ImagePolicy::default())
            .build()
            .unwrap();
        if switch {
            agent.set_context("topic", json!("next")).unwrap();
        }
        let error = agent.chat_input(&input()).await.err().unwrap().to_string();
        if switch {
            assert_eq!(agent.current_state().as_deref(), Some("other"));
            assert!(error.contains("destination"), "{error}");
        } else {
            assert!(error.contains("removed from context"), "{error}");
        }
        for llm in [first, other] {
            assert_eq!(llm.images.load(Ordering::SeqCst), 0);
            assert_eq!(llm.plain.load(Ordering::SeqCst), 0);
        }
    }
}

struct HardPrice;
#[async_trait]
impl ai_agents_core::autonomy::InvocationAdmission for HardPrice {
    fn requires_priced_llm(&self) -> bool {
        true
    }
    async fn admit_llm(&self) -> Result<String, LLMError> {
        panic!("unbounded admission")
    }
    async fn settle_llm(&self, _: &str, _: Value) -> Result<(), LLMError> {
        panic!("without admission")
    }
    fn abandon_llm(&self, _: &str) {
        panic!("without admission")
    }
    fn execution_stopped(&self) -> bool {
        false
    }
}

#[tokio::test]
async fn grant_and_pricing_denials_never_send_or_fall_back() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let secondary = TcpListener::bind("127.0.0.1:0").await.unwrap();
    for mode in ["missing", "other", "strict", "limit", "unsupported"] {
        let llm = if mode == "unsupported" {
            Arc::new(ai_agents_llm::mock::MockLLMProvider::new("text")) as Arc<dyn LLMProvider>
        } else {
            provider(&listener, false, false)
        };
        let mut builder = AgentBuilder::from_yaml(FALLBACK)
            .unwrap()
            .llm_alias("default", llm)
            .llm_alias("backup", provider(&secondary, false, false));
        if mode != "missing" {
            let mut policy = ImagePolicy::default();
            if mode == "limit" {
                policy.max_pixels = 1;
            }
            builder = builder
                .allow_image_input(if mode == "other" { "backup" } else { "default" }, policy);
        }
        let agent = builder.build().unwrap();
        let turn = input();
        let operation = async {
            if mode == "strict" {
                ai_agents_llm::scope_invocation_admission(
                    Arc::new(HardPrice),
                    agent.chat_input(&turn),
                )
                .await
            } else {
                agent.chat_input(&turn).await
            }
        };
        let result = tokio::select! { r=operation => r, _=listener.accept()=>panic!("unexpected primary dispatch"), _=secondary.accept()=>panic!("unexpected fallback dispatch") };
        assert!(result.is_err(), "{mode}");
        assert!(futures::poll!(Box::pin(listener.accept())).is_pending());
        assert!(futures::poll!(Box::pin(secondary.accept())).is_pending());
    }
}
