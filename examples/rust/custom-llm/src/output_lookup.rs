//! Run from the root: cargo run --offline --locked --manifest-path examples/Cargo.toml --bin output-lookup
//! A scripted provider reads a real catalog once, searches the retained text and reads the next line.
//! No credentials, network, subprocess tools or persistent store. Expect one production and the value on line 5002.
//! Change the per-output limit to 256 to see a capture limit instead of a lookup. No automatic retry occurs.
use ai_agents::llm::{
    ChatMessage, FinishReason, LLMChunk, LLMConfig, LLMError, LLMFeature, LLMProvider, LLMResponse,
};
use ai_agents::tools::{ToolExecutionContext, ToolSafetyMetadata, output::capture_text};
use ai_agents::{Agent, AgentBuilder, OutputHost, Tool, ToolResult};
use async_trait::async_trait;
use serde_json::{Value, json};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

struct Catalog(AtomicUsize);
#[async_trait]
impl Tool for Catalog {
    fn id(&self) -> &str {
        "catalog"
    }
    fn name(&self) -> &str {
        self.id()
    }
    fn description(&self) -> &str {
        "List the synthetic catalog."
    }
    fn input_schema(&self) -> Value {
        json!({"type":"object"})
    }
    fn safety_metadata(&self) -> ToolSafetyMetadata {
        ToolSafetyMetadata::compute()
    }
    async fn execute(&self, _: Value, ctx: ToolExecutionContext) -> ToolResult {
        self.0.fetch_add(1, Ordering::SeqCst);
        let text = format!(
            "{}edition\nblue\n{}",
            "book\n".repeat(5000),
            "book\n".repeat(4998)
        );
        capture_text(&ctx, &text);
        ToolResult::ok("10,000 rows; first and last: book")
    }
}
struct Script;
#[async_trait]
impl LLMProvider for Script {
    async fn complete(
        &self,
        messages: &[ChatMessage],
        _: Option<&LLMConfig>,
    ) -> Result<LLMResponse, LLMError> {
        let receipt = messages
            .iter()
            .filter_map(|m| serde_json::from_str::<Value>(&m.content).ok())
            .find(|v| v.get("capture").is_some());
        let page = messages
            .last()
            .and_then(|m| m.content.lines().last())
            .and_then(|line| serde_json::from_str::<Value>(line).ok())
            .filter(|v| v.get("lines").is_some());
        let reply=match (receipt,page) {
            (None,_)=>json!({"tool":"catalog","arguments":{}}).to_string(),
            (Some(r),_) if r["capture"]!="complete"=>format!("Capture: {}",r["capture"]),
            (Some(r),None)=>json!({"tool":"search_output","arguments":{"ref":r["output_ref"],"stream":"text","query":"edition"}}).to_string(),
            (Some(r),Some(p)) if p["matches"].is_array()=>{
                let line=p["matches"][0].as_u64().ok_or_else(||LLMError::Other("missing match".into()))?;
                json!({"tool":"read_output","arguments":{"ref":r["output_ref"],"stream":"text","start_line":line+1,"limit":1}}).to_string()
            }
            (_,Some(p))=>format!("Line {}: {}",p["lines"][0]["line"],p["lines"][0]["text"]),
        };
        Ok(LLMResponse::new(reply, FinishReason::Stop))
    }
    async fn complete_stream(
        &self,
        _: &[ChatMessage],
        _: Option<&LLMConfig>,
    ) -> Result<Box<dyn futures::Stream<Item = Result<LLMChunk, LLMError>> + Unpin + Send>, LLMError>
    {
        Err(LLMError::Other("blocking fixture".into()))
    }
    fn provider_name(&self) -> &str {
        "offline"
    }
    fn supports(&self, _: LLMFeature) -> bool {
        false
    }
}
#[tokio::main]
async fn main() -> ai_agents::Result<()> {
    let catalog = Arc::new(Catalog(0.into()));
    let host = OutputHost::memory("default", ["catalog"]);
    let agent=AgentBuilder::from_yaml("name: Catalog\nsystem_prompt: Inspect the catalog.\ntools: [catalog, search_output, read_output]\ntool_output: {enabled: true, storage: {max_bytes_per_output: 65536}}\n")?
        .llm(Arc::new(Script)).tool(catalog.clone()).tool_output_host(host.clone()).build()?;
    let reply = agent.chat("What follows edition?").await?;
    println!(
        "{}; productions: {}",
        reply.content,
        catalog.0.load(Ordering::SeqCst)
    );
    agent.reset().await?;
    assert_eq!(host.used_bytes(), 0);
    Ok(())
}
