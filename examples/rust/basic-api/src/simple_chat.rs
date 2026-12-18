use ai_agents::{AgentBuilder, ProviderType, Result, UnifiedLLMProvider};
use ai_agents_cli::{CliRepl as Repl, init_tracing};
use std::sync::Arc;

#[tokio::main]
async fn main() -> Result<()> {
    init_tracing();

    let llm = UnifiedLLMProvider::from_spec_config(
        ProviderType::OpenAI,
        "gpt-6.1-terra",
        None,
        None,
        ai_agents::llm::LLMConfig {
            temperature: None,
            top_p: None,
            ..Default::default()
        }
        .with_extra("protocol", "responses".into())
        .with_reasoning_effort("low"),
    )?;

    let agent = AgentBuilder::new()
        .system_prompt(
            "You are a friendly, curious, and helpful AI assistant with a casual and conversational style.",
        )
        .llm(Arc::new(llm))
        .build()?;

    Repl::new(agent)
        .welcome("=== Simple Chat Agent ===")
        .run()
        .await
}
