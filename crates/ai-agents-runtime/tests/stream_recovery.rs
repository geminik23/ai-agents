//! Stream opening, fallback selection and provider dispatch are distinct observations.
use ai_agents_llm::{
    ChatMessage, LLMChunk, LLMConfig, LLMError, LLMFeature, LLMProvider, LLMResponse,
    mock::MockLLMProvider,
    providers::{ProviderType, UnifiedLLMProvider},
};
use ai_agents_runtime::{Agent, AgentBuilder, AgentStreamEvent, StreamChunk};
use async_trait::async_trait;
use futures::{Stream, StreamExt};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

// This guard never matches, so the speculative draft must be selected without another provider call.
const OPTIMIZED: &str = r#"
runtime:
  optimization:
    enabled: true
    max_speculative_llm_calls_per_turn: 2
    speculative_state_transitions: true
    streaming_policy: buffer_until_routing_done
    max_parallel_runtime_tasks: 2
states:
  initial: triage
  states:
    triage:
      transitions:
        - to: billing
          guard: {context: {route: {eq: billing}}}
          timing: parallel
    billing: {prompt: Billing}
"#;

struct Calls {
    inner: Arc<dyn LLMProvider>,
    stream: AtomicUsize,
    blocking: AtomicUsize,
    denied: std::sync::atomic::AtomicBool,
}

impl Calls {
    // Count method entries separately from any transport attempts inside the adapter.
    fn new(provider: impl LLMProvider + 'static) -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(provider),
            stream: AtomicUsize::new(0),
            blocking: AtomicUsize::new(0),
            denied: std::sync::atomic::AtomicBool::new(false),
        })
    }

    // Read counters only after the event stream has drained.
    fn counts(&self) -> (usize, usize) {
        (
            self.stream.load(Ordering::SeqCst),
            self.blocking.load(Ordering::SeqCst),
        )
    }
}

#[async_trait]
impl LLMProvider for Calls {
    // Keep the provider identity visible through instrumentation.
    fn provider_name(&self) -> &str {
        self.inner.provider_name()
    }
    // Preserve the configured support decision, including explicit opt-outs.
    fn supports(&self, feature: LLMFeature) -> bool {
        self.inner.supports(feature)
    }
    // Simulate a host that rejects this payload independently of its advertised transport features.
    fn validate_generation(
        &self,
        request: &ai_agents_llm::GenerationRequest<'_>,
    ) -> Result<ai_agents_llm::GenerationSupport, LLMError> {
        if self.denied.load(Ordering::SeqCst) {
            assert!(
                request
                    .messages
                    .iter()
                    .any(|message| message.content.contains("hello"))
            );
            return Err(LLMError::Config("fixture denied disclosure".into()));
        }
        request.check(self.inner.as_ref())
    }
    // A transparent wrapper cannot grant a transport that the underlying adapter rejected.
    fn validate_blocking_stream_fallback(&self) -> Result<(), LLMError> {
        self.inner.validate_blocking_stream_fallback()
    }
    // Pricing must follow the real provider even when the test observes method selection.
    fn request_cost_bound(
        &self,
        request: &ai_agents_core::autonomy::ProviderRequest<'_>,
    ) -> Result<Option<ai_agents_core::autonomy::ProviderCostBound>, LLMError> {
        self.inner.request_cost_bound(request)
    }
    // The observer must not turn a local denial into a recoverable failure.
    fn is_terminal_error(&self, error: &LLMError) -> bool {
        self.inner.is_terminal_error(error)
    }
    // Preserve prompt tool compatibility checks before selecting a fallback.
    fn allows_prompt_tools(&self) -> bool {
        self.inner.allows_prompt_tools()
    }
    // Keep the same buffered decision as the inner implementation.
    fn configured_tool_choice(&self) -> Option<ai_agents_llm::ToolChoice> {
        self.inner.configured_tool_choice()
    }
    // Count even failed attempts to enter blocking generation.
    async fn complete(
        &self,
        messages: &[ChatMessage],
        config: Option<&LLMConfig>,
    ) -> Result<LLMResponse, LLMError> {
        self.blocking.fetch_add(1, Ordering::SeqCst);
        self.inner.complete(messages, config).await
    }
    // Opening a stream is a single call even if its first item is an error.
    async fn complete_stream(
        &self,
        messages: &[ChatMessage],
        config: Option<&LLMConfig>,
    ) -> Result<Box<dyn Stream<Item = Result<LLMChunk, LLMError>> + Unpin + Send>, LLMError> {
        self.stream.fetch_add(1, Ordering::SeqCst);
        self.inner.complete_stream(messages, config).await
    }
}

// Exercise both public loops with no retry noise or implicit selection of an unrelated alias.
async fn run(
    primary: Arc<dyn LLMProvider>,
    backup: Arc<dyn LLMProvider>,
    optimized: bool,
) -> Vec<AgentStreamEvent> {
    let settings = if optimized { OPTIMIZED } else { "" };
    let yaml = format!(
        "name: Recovery\nsystem_prompt: test\ntools: [calculator]\nllm: {{default: default}}\nerror_recovery:\n  default: {{max_retries: 0}}\n  llm:\n    on_failure: {{action: fallback_llm, fallback_llm: backup}}\n{settings}"
    );
    let agent = AgentBuilder::from_yaml(&yaml)
        .unwrap()
        .llm_alias("default", primary)
        .llm_alias("backup", backup)
        .auto_configure_features()
        .unwrap()
        .build()
        .unwrap();
    let events = agent.chat_stream_events("hello").await.unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(10), events.collect())
        .await
        .unwrap()
}

// Provide a reproducible opening failure without contacting a model.
fn outage() -> Arc<Calls> {
    let mut mock = MockLLMProvider::new("primary");
    mock.set_error("fixture outage");
    Calls::new(mock)
}

#[path = "support/chat_http.rs"]
mod chat_http;

// Success requires a single authoritative Final, not just a displayed delta or an HTTP success.
fn assert_success(events: &[AgentStreamEvent]) {
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, AgentStreamEvent::Chunk(StreamChunk::Error { .. }))),
        "{events:?}"
    );
    let finals: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            AgentStreamEvent::Final(response) => Some(response.content.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(finals, ["done"], "{events:?}");
}

// A terminal error may leave provisional content, but never a successful final response.
fn assert_failure(events: &[AgentStreamEvent]) {
    assert!(
        events
            .iter()
            .any(|e| matches!(e, AgentStreamEvent::Chunk(StreamChunk::Error { .. }))),
        "{events:?}"
    );
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, AgentStreamEvent::Final(_)))
    );
}

// A local SDK endpoint proves the actual selected method, POST, credentials and response contract.
#[tokio::test]
async fn sdk_fallback_sends_one_matching_request() {
    use tokio::io::AsyncWriteExt;
    for optimized in [false, true] {
        for streaming in [false, true] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let base = format!("http://{}/v1", listener.local_addr().unwrap());
            let provider = UnifiedLLMProvider::new(
                ProviderType::OpenAICompatible,
                "fixture".into(),
                Some("fixture-key".into()),
                Some(base),
            )
            .unwrap()
            .with_feature_override(LLMFeature::Streaming, streaming);
            let primary = outage();
            let backup = Calls::new(provider);
            let server = async {
                let (mut socket, body, head) =
                    chat_http::receive_path(&listener, "/v1/chat/completions").await;
                assert!(head.contains("authorization: bearer fixture-key"));
                assert_eq!(body["stream"], streaming);
                assert_eq!(
                    body["messages"].as_array().unwrap().last().unwrap()["content"],
                    "hello"
                );
                let (mime, data) = if streaming {
                    (
                        "text/event-stream",
                        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"done\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
                    )
                } else {
                    (
                        "application/json",
                        r#"{"choices":[{"message":{"role":"assistant","content":"done"},"finish_reason":"stop"}]}"#,
                    )
                };
                socket.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: {mime}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{data}",data.len()).as_bytes()).await.unwrap();
            };
            let (events, ()) = tokio::time::timeout(std::time::Duration::from_secs(12), async {
                tokio::join!(run(primary.clone(), backup.clone(), optimized), server)
            })
            .await
            .unwrap();
            assert_success(&events);
            assert_eq!(primary.counts(), (1, 0));
            assert_eq!(backup.counts(), if streaming { (1, 0) } else { (0, 1) });
            assert!(futures::poll!(Box::pin(listener.accept())).is_pending());
        }
    }
}

// Transport errors after a successful open cannot be replayed, even on the first poll.
#[tokio::test]
async fn opened_stream_errors_never_dispatch_backup() {
    use tokio::io::AsyncWriteExt;
    for optimized in [false, true] {
        for prefix in [
            "",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"partial\"}}]}\n\n",
        ] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let base = format!("http://{}/v1", listener.local_addr().unwrap());
            let primary = Calls::new(
                UnifiedLLMProvider::new(
                    ProviderType::OpenAICompatible,
                    "fixture".into(),
                    None,
                    Some(base),
                )
                .unwrap(),
            );
            let backup = Calls::new(MockLLMProvider::new("unused"));
            let server = async {
                let (mut socket, body, _) =
                    chat_http::receive_path(&listener, "/v1/chat/completions").await;
                assert_eq!(body["stream"], true);
                socket.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{prefix}data: invalid\n\n").as_bytes()).await.unwrap();
            };
            let (events, ()) = tokio::time::timeout(std::time::Duration::from_secs(12), async {
                tokio::join!(run(primary.clone(), backup.clone(), optimized), server)
            })
            .await
            .unwrap();
            assert_failure(&events);
            assert_eq!(events.iter().any(|e| matches!(e,AgentStreamEvent::Chunk(StreamChunk::Content{text}) if text == "partial")), !optimized && !prefix.is_empty());
            assert_eq!(primary.counts(), (1, 0));
            assert_eq!(backup.counts(), (0, 0));
        }
    }
}

// Exercise a caller-owned blocking provider and ensure fallback cannot change tool dialects.
#[tokio::test]
async fn custom_blocking_fallback_preserves_tool_protocol() {
    for optimized in [false, true] {
        for compatible in [false, true] {
            let mut mock = MockLLMProvider::new("deepseek");
            mock.set_response("done");
            mock.set_feature_support(LLMFeature::Streaming, false);
            mock.set_prompt_tool_support(compatible);
            let backup = Calls::new(mock);
            let events = run(outage(), backup.clone(), optimized).await;
            if compatible {
                assert_success(&events);
            } else {
                assert_failure(&events);
            }
            assert_eq!(backup.counts(), (0, usize::from(compatible)));
        }
    }
}

// The first attempt may fail after admission. A blocking backup still needs its own reservation.
struct Ledger {
    limit: usize,
    attempts: AtomicUsize,
    settled: AtomicUsize,
}

#[async_trait]
impl ai_agents_core::autonomy::InvocationAdmission for Ledger {
    // A declared cost limit cannot be bypassed by changing transport modes.
    fn requires_priced_llm(&self) -> bool {
        true
    }
    // Accept only the zero-cost mock's bound, never an unpriced network request.
    async fn admit_priced_llm(
        &self,
        bound: Option<ai_agents_core::autonomy::ProviderCostBound>,
    ) -> Result<String, LLMError> {
        if !bound.is_some_and(|bound| bound.max_micro_usd == 0) {
            return Err(LLMError::Config("fixture missing zero-cost bound".into()));
        }
        self.admit_llm().await
    }
    // Count declined admissions separately from provider calls.
    async fn admit_llm(&self) -> Result<String, LLMError> {
        let index = self.attempts.fetch_add(1, Ordering::SeqCst);
        if index >= self.limit {
            return Err(LLMError::Config("fixture budget exhausted".into()));
        }
        Ok(index.to_string())
    }
    // An opening failure must settle before any fallback is admitted.
    async fn settle_llm(&self, id: &str, _: serde_json::Value) -> Result<(), LLMError> {
        assert_eq!(self.settled.fetch_add(1, Ordering::SeqCst).to_string(), id);
        Ok(())
    }
    // A handled rejection cannot leave an unacknowledged attempt.
    fn abandon_llm(&self, _: &str) {
        panic!("unsettled provider attempt")
    }
    // Exercise actual admission denial rather than an already stopped execution.
    fn execution_stopped(&self) -> bool {
        false
    }
}

// A second method must not bypass the same accounting boundary as the failed primary.
#[tokio::test]
async fn blocking_fallback_requires_fresh_admission() {
    for optimized in [false, true] {
        for limit in [1, 2] {
            let ledger = Arc::new(Ledger {
                limit,
                attempts: AtomicUsize::new(0),
                settled: AtomicUsize::new(0),
            });
            let mut mock = MockLLMProvider::new("blocking");
            mock.set_feature_support(LLMFeature::Streaming, false);
            mock.set_response("done");
            let backup = Calls::new(mock);
            let events = ai_agents_llm::scope_invocation_admission(
                ledger.clone(),
                run(outage(), backup.clone(), optimized),
            )
            .await;
            if limit == 1 {
                assert_failure(&events);
            } else {
                assert_success(&events);
            }
            assert_eq!(backup.counts(), (0, limit - 1));
            assert_eq!(ledger.attempts.load(Ordering::SeqCst), 2);
            assert_eq!(ledger.settled.load(Ordering::SeqCst), limit);
        }
    }
}

// A compatible endpoint without a price bound receives no request, even with attempt slots left.
#[tokio::test]
async fn unpriced_backup_never_reaches_the_wire() {
    for optimized in [false, true] {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let provider = UnifiedLLMProvider::new(
            ProviderType::OpenAICompatible,
            "fixture".into(),
            None,
            Some(format!("http://{}/v1", listener.local_addr().unwrap())),
        )
        .unwrap()
        .with_feature_override(LLMFeature::Streaming, false);
        let backup = Calls::new(provider);
        let ledger = Arc::new(Ledger {
            limit: 2,
            attempts: AtomicUsize::new(0),
            settled: AtomicUsize::new(0),
        });
        let events = ai_agents_llm::scope_invocation_admission(
            ledger.clone(),
            run(outage(), backup.clone(), optimized),
        )
        .await;
        assert_failure(&events);
        assert!(events.iter().any(|e| matches!(e, AgentStreamEvent::Chunk(StreamChunk::Error{message}) if message.contains("missing zero-cost bound"))));
        assert_eq!(backup.counts(), (0, 0));
        assert_eq!(ledger.settled.load(Ordering::SeqCst), 1);
        assert!(futures::poll!(Box::pin(listener.accept())).is_pending());
    }
}

// Overrides can narrow implemented streaming but cannot supply the upstream method.
#[test]
fn stream_support_is_bounded_by_the_backend() {
    for kind in [
        ProviderType::DeepSeek,
        ProviderType::Phind,
        ProviderType::XAI,
        ProviderType::OpenAI,
    ] {
        let provider = || {
            UnifiedLLMProvider::new(kind, "fixture".into(), Some("fixture-key".into()), None)
                .unwrap()
        };
        let implemented = matches!(kind, ProviderType::OpenAI | ProviderType::XAI);
        if !implemented {
            assert!(provider().validate_blocking_stream_fallback().is_err());
        }
        assert_eq!(
            provider().supports(LLMFeature::Streaming),
            implemented,
            "{kind:?}"
        );
        for enabled in [false, true] {
            let configured = provider().with_feature_override(LLMFeature::Streaming, enabled);
            assert_eq!(
                configured.supports(LLMFeature::Streaming),
                implemented && enabled
            );
        }
    }
}

// A local rejection never starts the primary method, retries it or passes the payload to a backup.
#[tokio::test]
async fn generation_denial_precedes_recovery_and_fallback_dispatch() {
    for optimized in [false, true] {
        let primary = outage();
        let backup = Calls::new(MockLLMProvider::new("backup"));
        primary.denied.store(true, Ordering::SeqCst);
        assert_failure(&run(primary.clone(), backup.clone(), optimized).await);
        assert_eq!(primary.counts(), (0, 0));
        assert_eq!(backup.counts(), (0, 0));
        primary.denied.store(false, Ordering::SeqCst);
        backup.denied.store(true, Ordering::SeqCst);
        assert_failure(&run(primary.clone(), backup.clone(), optimized).await);
        assert_eq!(primary.counts(), (1, 0));
        assert_eq!(backup.counts(), (0, 0));
    }
    for buffered in [false, true] {
        let mut mock = MockLLMProvider::new("primary");
        mock.set_error("outage");
        if buffered {
            mock.set_tool_choice(Some(ai_agents_llm::ToolChoice::None));
        }
        let primary = Calls::new(mock);
        let backup = Calls::new(MockLLMProvider::new("backup"));
        backup.denied.store(true, Ordering::SeqCst);
        let agent = AgentBuilder::from_yaml("name: test\nsystem_prompt: test\nllm: {default: default}\nerror_recovery:\n  default: {max_retries: 0}\n  llm:\n    on_failure: {action: fallback_llm, fallback_llm: backup}\n").unwrap()
            .llm_alias("default", primary.clone()).llm_alias("backup", backup.clone()).auto_configure_features().unwrap().build().unwrap();
        if buffered {
            assert_failure(
                &agent
                    .chat_stream_events("hello")
                    .await
                    .unwrap()
                    .collect::<Vec<_>>()
                    .await,
            );
        } else {
            assert!(agent.chat("hello").await.is_err());
        }
        assert_eq!(primary.counts(), (0, 1));
        assert_eq!(backup.counts(), (0, 0));
    }
}

// The same service URL does not imply equal wire limits or stream accounting.
#[tokio::test]
async fn cohere_and_explicit_compatible_chat_are_not_interchangeable() {
    use tokio::io::AsyncWriteExt;
    for preset in [ProviderType::Cohere, ProviderType::OpenAICompatible] {
        let legacy = preset == ProviderType::Cohere;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!(
            "http://{}/compatibility/v1/",
            listener.local_addr().unwrap()
        );
        let cfg = LLMConfig {
            max_tokens: Some(37),
            ..Default::default()
        };
        let provider = UnifiedLLMProvider::from_spec_config(
            preset,
            "command-fixture",
            Some("cohere-fixture".into()),
            Some(base),
            cfg.clone(),
        )
        .unwrap();
        assert_eq!(preset.request_attempt_limit(&cfg), Some(1));
        assert_eq!(preset.request_output_limit(&cfg).unwrap().get(), 37);
        assert!(!provider.supports_tool_choice(&ai_agents_llm::ToolChoice::Auto));
        let server = async {
            for streaming in [false, true] {
                let (mut socket, body, head) =
                    chat_http::receive_path(&listener, "/compatibility/v1/chat/completions").await;
                assert!(head.contains("authorization: bearer cohere-fixture"));
                assert_eq!(body["model"], "command-fixture");
                assert_eq!(body["stream"] == true, streaming);
                assert_eq!(
                    body[if legacy {
                        "max_tokens"
                    } else {
                        "max_completion_tokens"
                    }],
                    37
                );
                assert!(body.get("parallel_tool_calls").is_none());
                assert_eq!(
                    body["stream_options"]["include_usage"] == true,
                    !legacy && streaming
                );
                let (mime, data) = if streaming {
                    (
                        "text/event-stream",
                        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"done\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
                    )
                } else {
                    (
                        "application/json",
                        r#"{"choices":[{"message":{"role":"assistant","content":"done"},"finish_reason":"stop"}],"usage":{"prompt_tokens":4,"completion_tokens":1,"total_tokens":5}}"#,
                    )
                };
                socket.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: {mime}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{data}", data.len()).as_bytes()).await.unwrap();
            }
        };
        let client = async {
            let messages = [ChatMessage::user("synthetic")];
            let response = provider.complete(&messages, None).await.unwrap();
            assert_eq!(response.content, "done");
            assert_eq!(response.usage.unwrap().total_tokens, 5);
            let mut stream = provider.complete_stream(&messages, None).await.unwrap();
            let mut text = String::new();
            while let Some(part) = stream.next().await {
                text.push_str(&part.unwrap().delta);
            }
            assert_eq!(text, "done");
        };
        tokio::time::timeout(std::time::Duration::from_secs(12), async {
            tokio::join!(server, client)
        })
        .await
        .unwrap();
    }
}

// Fixed upstream URLs cannot be redirected by the configured API base. Require external network isolation.
#[cfg(target_os = "linux")]
#[tokio::test]
#[ignore = "run in a fresh network namespace with loopback only and no inherited credentials"]
async fn isolated_legacy_stream_backends() {
    let devices = std::fs::read_to_string("/proc/net/dev").unwrap();
    assert_eq!(
        devices
            .lines()
            .skip(2)
            .map(|line| line.split_once(':').unwrap().0.trim())
            .collect::<Vec<_>>(),
        ["lo"]
    );
    for kind in [
        ProviderType::DeepSeek,
        ProviderType::Phind,
        ProviderType::XAI,
    ] {
        let provider = UnifiedLLMProvider::new(
            kind,
            "fixture".into(),
            Some("fixture-key".into()),
            Some("http://127.0.0.1:1/v1".into()),
        )
        .unwrap();
        let supported = provider.supports(LLMFeature::Streaming);
        let raw = provider.build_llm(None).unwrap();
        let error = raw
            .chat_stream(&[])
            .await
            .err()
            .expect("no hosted service in fixture");
        // The dependency's raw error is an external observation, not a runtime dispatch predicate.
        let missing = error.to_string().contains("Streaming not supported");
        if kind == ProviderType::XAI {
            assert!(supported && !missing);
            continue;
        }
        assert!(!supported && missing);
        assert!(provider.validate_blocking_stream_fallback().is_err());
        let direct = provider
            .complete_stream(&[ChatMessage::user("test")], None)
            .await
            .err()
            .unwrap();
        assert!(matches!(direct, LLMError::Config(_)) && provider.is_terminal_error(&direct));
        for optimized in [false, true] {
            let invalid = Calls::new(
                UnifiedLLMProvider::new(
                    kind,
                    "fixture".into(),
                    Some("fixture-key".into()),
                    optimized.then(|| "http://127.0.0.1:1/v1".into()),
                )
                .unwrap()
                .with_feature_override(LLMFeature::Streaming, true),
            );
            let unused = Calls::new(MockLLMProvider::new("backup"));
            let events = run(invalid.clone(), unused.clone(), optimized).await;
            assert_failure(&events);
            assert_eq!(invalid.counts(), (0, 0));
            assert_eq!(unused.counts(), (0, 0));
            let backup = Calls::new(ai_agents_llm::multi::MultiLLMRouter::new(invalid.clone()));
            let events = run(outage(), backup.clone(), optimized).await;
            assert_failure(&events);
            assert!(events.iter().any(|e| matches!(e, AgentStreamEvent::Chunk(StreamChunk::Error{message}) if message.contains("blocking stream fallback"))));
            assert_eq!(backup.counts(), (0, 0));
            assert_eq!(invalid.counts(), (0, 0));
        }
    }
}

// Method counts distinguish buffering from a stream that happened to finish in one chunk.
#[tokio::test]
async fn explicit_choice_buffers_each_decision_while_omission_streams() {
    use ai_agents_llm::ToolChoice;
    for choice in [None, Some(ToolChoice::None), Some(ToolChoice::Auto)] {
        let mut primary = MockLLMProvider::new("primary");
        primary.set_tool_choice(choice.clone());
        primary.set_response("done");
        let primary = Calls::new(primary);
        let backup = outage();
        let events = run(primary.clone(), backup.clone(), false).await;
        assert_success(&events);
        assert_eq!(
            primary.counts(),
            if choice.is_some() { (0, 1) } else { (1, 0) }
        );
        assert_eq!(backup.counts(), (0, 0));
    }
}

// A fallback cannot reinterpret a data-only decision even if its own default supports prompt tools.
#[tokio::test]
async fn explicit_none_preserves_tool_shaped_text_across_stream_fallback() {
    use ai_agents_llm::ToolChoice;
    const BODY: &str = r#"{"tool":"calculator","arguments":{"expression":"1+2"}}"#;
    for optimized in [false, true] {
        let mut primary = MockLLMProvider::new("primary");
        primary.set_tool_choice(Some(ToolChoice::None));
        primary.set_error("fixture unavailable");
        let primary = Calls::new(primary);
        let mut backup = MockLLMProvider::new("backup");
        backup.set_response(BODY);
        let backup = Calls::new(backup);
        let events = run(primary.clone(), backup.clone(), optimized).await;
        let finals = events
            .iter()
            .filter_map(|event| {
                if let AgentStreamEvent::Final(reply) = event {
                    assert!(reply.tool_calls.is_none());
                    Some(reply.content.as_str())
                } else {
                    assert!(!matches!(
                        event,
                        AgentStreamEvent::Chunk(
                            StreamChunk::Error { .. }
                                | StreamChunk::ToolCallStart { .. }
                                | StreamChunk::ToolResult { .. }
                        )
                    ));
                    None
                }
            })
            .collect::<Vec<_>>();
        assert_eq!(finals, [BODY]);
        assert_eq!(primary.counts(), (0, 1));
        assert_eq!(backup.counts(), (0, 1));
    }
}

// A backup's own default does not replace the primary's already selected prompt protocol.
#[tokio::test]
async fn setting_none_only_on_the_backup_does_not_disable_the_primary_protocol() {
    let primary = outage();
    let mut backup = MockLLMProvider::new("backup");
    backup.set_tool_choice(Some(ai_agents_llm::ToolChoice::None));
    backup.set_responses(
        vec![
            r#"{"tool":"calculator","arguments":{"expression":"1+2"}}"#.into(),
            "done".into(),
        ],
        false,
    );
    let backup = Calls::new(backup);
    let events = run(primary.clone(), backup.clone(), false).await;
    assert_success(&events);
    assert_eq!(primary.counts(), (2, 0));
    assert_eq!(backup.counts(), (2, 0));
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(
                e,
                AgentStreamEvent::Chunk(StreamChunk::ToolResult {
                    name, success: true, ..
                }) if name == "calculator"
            ))
            .count(),
        1
    );
}
