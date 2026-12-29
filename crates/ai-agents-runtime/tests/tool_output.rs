//! Actual executor, capture and destination checks with no live services or shell access.
use ai_agents_core::{
    ChatMessage, FinishReason, LLMConfig, LLMError, LLMFeature, LLMProvider, LLMResponse,
    LLMToolRequest, Tool, ToolCall, ToolChoice, ToolExecutionContext, ToolResult,
    ToolSafetyMetadata,
};
use ai_agents_runtime::{Agent, AgentBuilder, OutputHost, spec::PreparedAgentSpec};
use ai_agents_tools::output::capture_text;
use async_trait::async_trait;
use futures::StreamExt;
use serde_json::{Value, json};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

struct Documents(AtomicUsize);
#[async_trait]
impl Tool for Documents {
    fn id(&self) -> &str {
        "documents"
    }
    fn name(&self) -> &str {
        self.id()
    }
    fn description(&self) -> &str {
        "Return a synthetic catalog."
    }
    fn input_schema(&self) -> Value {
        json!({"type":"object"})
    }
    fn safety_metadata(&self) -> ToolSafetyMetadata {
        ToolSafetyMetadata::compute()
    }
    async fn execute(&self, _: Value, ctx: ToolExecutionContext) -> ToolResult {
        self.0.fetch_add(1, Ordering::SeqCst);
        let catalog = format!(
            "{}needle: middle-only\r\nprivate-answer\n{}",
            "item\n".repeat(5000),
            "item\n".repeat(4998)
        );
        capture_text(&ctx, &catalog);
        ToolResult::ok("item ... item")
    }
}
struct Model {
    step: AtomicUsize,
    native: bool,
    reference: parking_lot::Mutex<String>,
    revoke: Option<OutputHost>,
}
impl Model {
    fn reply(&self, messages: &[ChatMessage]) -> LLMResponse {
        let step = self.step.fetch_add(1, Ordering::SeqCst);
        let data = messages
            .iter()
            .map(|m| m.content.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        let mut reference = self.reference.lock();
        let (name, args) = match step {
            0 => ("documents", json!({})),
            1 => {
                assert!(!data.contains("middle-only"));
                let value: Value = serde_json::from_str(&messages.last().unwrap().content).unwrap();
                let receipt = if self.native {
                    &value["output"]
                } else {
                    &value
                };
                *reference = receipt["output_ref"]
                    .as_str()
                    .expect("actual capture reference")
                    .to_owned();
                if let Some(h) = &self.revoke {
                    h.revoke();
                }
                (
                    "search_output",
                    json!({"ref":*reference,"stream":"text","query":"needle"}),
                )
            }
            2 if self.revoke.is_some() => {
                assert!(!data.contains("middle-only"));
                assert!(data.contains("Output unavailable"));
                return LLMResponse::new("denied", FinishReason::Stop);
            }
            2 => {
                assert!(data.contains("middle-only"));
                assert!(!data.contains("private-answer"));
                let page: Value =
                    serde_json::from_str(messages.last().unwrap().content.lines().last().unwrap())
                        .unwrap();
                assert_eq!(page["lines"][0]["line"], 5001);
                (
                    "read_output",
                    json!({"ref":*reference,"stream":"text","start_line":page["lines"][0]["line"],"limit":2}),
                )
            }
            3 => {
                assert!(data.contains("private-answer"));
                return LLMResponse::new("complete", FinishReason::Stop);
            }
            _ => panic!("unexpected replay"),
        };
        let call = ToolCall {
            id: format!("step-{step}"),
            name: name.into(),
            arguments: args,
        };
        if self.native {
            LLMResponse::new("", FinishReason::ToolCall)
                .with_tool_calls(vec![call])
                .unwrap()
        } else {
            LLMResponse::new(
                json!({"tool":call.name,"id":call.id,"arguments":call.arguments}).to_string(),
                FinishReason::Stop,
            )
        }
    }
}
#[async_trait]
impl LLMProvider for Model {
    async fn complete(
        &self,
        m: &[ChatMessage],
        _: Option<&LLMConfig>,
    ) -> Result<LLMResponse, LLMError> {
        Ok(self.reply(m))
    }
    async fn complete_with_tools(
        &self,
        m: &[ChatMessage],
        _: Option<&LLMConfig>,
        _: &LLMToolRequest,
    ) -> Result<LLMResponse, LLMError> {
        Ok(self.reply(m))
    }
    async fn complete_stream(
        &self,
        _: &[ChatMessage],
        _: Option<&LLMConfig>,
    ) -> Result<
        Box<dyn futures::Stream<Item = Result<ai_agents_core::LLMChunk, LLMError>> + Unpin + Send>,
        LLMError,
    > {
        unreachable!()
    }
    fn provider_name(&self) -> &str {
        "fixture"
    }
    fn configured_tool_choice(&self) -> Option<ToolChoice> {
        self.native.then_some(ToolChoice::Auto)
    }
    fn supports_tool_choice(&self, _: &ToolChoice) -> bool {
        self.native
    }
    fn supports(&self, f: LLMFeature) -> bool {
        self.native && matches!(f, LLMFeature::FunctionCalling)
    }
}
const YAML: &str = "name: Test\nsystem_prompt: Inspect\ntools: [documents, search_output, read_output]\ntool_output: {enabled: true}\n";
#[test]
fn strict_declaration_is_not_a_grant() {
    for bad in [
        "{enabled: true, unknown: 1}",
        "{retrieval: {max_lines: 0}}",
        "{storage: {ttl_seconds: 0}}",
        "{preview: {max_chars: 8001}}",
        "null",
    ] {
        assert!(
            PreparedAgentSpec::from_yaml_strict(&YAML.replace("{enabled: true}", bad)).is_err()
        );
    }
    assert!(
        PreparedAgentSpec::from_yaml_strict(YAML)
            .unwrap()
            .try_into_spec()
            .is_err()
    );
    let model = ai_agents_llm::mock::MockLLMProvider::new("main");
    let result = AgentBuilder::from_yaml(YAML)
        .unwrap()
        .llm(Arc::new(model))
        .tool(Arc::new(Documents(0.into())))
        .build();
    assert!(matches!(result,Err(e) if e.to_string().contains("host grant")));
}
async fn exercise(host: OutputHost, yaml: &str, native: bool, stream: bool, revoke: bool) {
    let model = Arc::new(Model {
        step: 0.into(),
        native,
        reference: Default::default(),
        revoke: revoke.then(|| host.clone()),
    });
    let tool = Arc::new(Documents(0.into()));
    let agent = AgentBuilder::from_yaml(yaml)
        .unwrap()
        .llm(model.clone())
        .tool(tool.clone())
        .tool_output_host(host.clone())
        .build()
        .unwrap();
    if stream {
        let mut events = agent.chat_stream_events("inspect").await.unwrap();
        let mut done = false;
        while let Some(event) = events.next().await {
            match event {
                ai_agents_runtime::AgentStreamEvent::Final(r) => {
                    assert_eq!(r.content, "complete");
                    done = true;
                }
                ai_agents_runtime::AgentStreamEvent::Chunk(
                    ai_agents_runtime::StreamChunk::Error { message },
                ) => panic!("{message}"),
                _ => (),
            }
        }
        assert!(done);
    } else {
        assert_eq!(
            agent.chat("inspect").await.unwrap().content,
            if revoke { "denied" } else { "complete" }
        );
    }
    assert_eq!(tool.0.load(Ordering::SeqCst), 1);
    assert_eq!(
        model.step.load(Ordering::SeqCst),
        if revoke { 3 } else { 4 }
    );
    let saved = serde_json::to_string(&agent.save_state().await.unwrap()).unwrap();
    assert!(!saved.contains("private-answer") && !saved.contains("middle-only"));
    assert!(host.used_bytes() > 0);
    agent.reset().await.unwrap();
    assert_eq!(host.used_bytes(), 0);
}
#[tokio::test]
async fn actual_prompt_and_native_pages() {
    for native in [false, true] {
        for stream in [false, true] {
            exercise(
                OutputHost::memory("default", ["documents"]),
                YAML,
                native,
                stream,
                false,
            )
            .await;
        }
    }
}
#[tokio::test]
async fn revocation_is_not_an_empty_search() {
    exercise(
        OutputHost::memory("default", ["documents"]),
        YAML,
        true,
        false,
        true,
    )
    .await;
}
#[cfg(target_os = "linux")]
#[tokio::test]
async fn disk_has_no_reopenable_paths() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
    let host = OutputHost::memory("default", ["documents"])
        .with_private_directory(dir.path())
        .unwrap();
    exercise(
        host,
        &YAML.replace("enabled: true", "enabled: true, storage: {mode: disk}"),
        true,
        false,
        false,
    )
    .await;
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
}
