//! Run `cargo run --bin ordinary-turns` from examples/rust/custom-llm. No credentials or network are needed.
//! Flow: bind a revision -> consume one stream -> release the writer -> handle the next request
//! Then compare five scripted JSON replies. Only the granted, interpreted echo runs a local tool.
//! Change the first case to explicit none. Its first body should survive with one provider entry and no tool record.

use ai_agents::llm::{
    ChatMessage, FinishReason, LLMChunk, LLMConfig, LLMError, LLMFeature, LLMProvider, LLMResponse,
};
use ai_agents::tools::ToolExecutionRecord;
use ai_agents::{
    Agent, AgentBuilder, AgentHooks, AgentStreamEvent, RuntimeAgent, StreamChunk, ToolChoice,
};
use async_trait::async_trait;
use futures::{Stream, StreamExt};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

// Keep the runtime and its writable handles private. All requests use this same owner.
struct Session(tokio::sync::Mutex<RuntimeAgent>);

impl Session {
    async fn answer(&self, revision: &str) -> Result<String> {
        let agent = self.0.lock().await;
        // Replace the whole request field so omitted subfields cannot come from the last request.
        agent.set_context("request", serde_json::json!({"revision":revision}))?;
        let mut events = agent.chat_stream_events(revision).await?;
        // Even if the second caller runs before the first poll, it cannot replace this revision.
        tokio::task::yield_now().await;
        let mut answer = None;
        while let Some(event) = events.next().await {
            match event {
                AgentStreamEvent::Chunk(StreamChunk::Error { message }) => {
                    return Err(message.into());
                }
                AgentStreamEvent::Final(reply) => {
                    if answer.replace(reply.content).is_some() {
                        return Err("duplicate terminal result".into());
                    }
                }
                AgentStreamEvent::Chunk(_) => {} // Display previews separately if appropriate.
                _ => return Err("this example handles ordinary turns only".into()),
            }
        }
        // Dropping the stream also releases its local turn gate. It cannot undo a request sent elsewhere.
        answer.ok_or_else(|| "stream ended without a final response".into())
    }
}

async fn single_writer() -> Result<()> {
    let model = Arc::new(Script::new("reviewed", None));
    let agent = AgentBuilder::from_yaml(
        r#"
name: RevisionReview
system_prompt: "Review revision {{ context.request.revision }}"
tools: []
context:
  request: {type: runtime, required: true}
"#,
    )?
    .llm(model.clone())
    .build()?;
    let session = Session(tokio::sync::Mutex::new(agent));
    let (a, b) = tokio::join!(session.answer("rev-A"), session.answer("rev-B"));
    assert_eq!((a?, b?), ("reviewed".to_owned(), "reviewed".to_owned()));
    // Check the actual outgoing system messages, independently of which caller ran first.
    let mut observed = model.revisions.lock().unwrap().clone();
    observed.sort();
    assert_eq!(observed, [(false, true), (true, false)]);
    println!("Two completed turns, each with its own revision.");
    Ok(())
}

const TOOL: &str = r#"{"tool":"echo","arguments":{"message":"probe"}}"#;
const DATA: &str = r#"{"action":"suggest","choice":"blue"}"#;

// This schema belongs only to the sample application. Parsing never calls the named tool.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Proposal {
    tool: String,
    arguments: Arguments,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Arguments {
    message: String,
}

fn validate_proposal(body: &str) -> Result<()> {
    if body.len() > 1024 {
        return Err("proposal is too large".into());
    }
    let proposal: Proposal = serde_json::from_str(body)?;
    if proposal.tool != "echo" || proposal.arguments.message != "probe" {
        return Err("proposal does not match this request".into());
    }
    Ok(())
}

#[derive(Default)]
struct Audit(Mutex<Vec<(String, bool, bool)>>);

#[async_trait]
impl AgentHooks for Audit {
    async fn on_tool_execution_record(&self, record: &ToolExecutionRecord) {
        self.0
            .lock()
            .unwrap()
            .push((record.canonical_id.clone(), record.executed, record.success));
    }
}

async fn compare_json() -> Result<()> {
    println!("body   grant  choice   calls  first body kept  records (tool, executed, success)");
    for (body, grant, choice) in [
        (TOOL, false, None),
        (TOOL, true, None),
        (TOOL, false, Some(ToolChoice::None)),
        (TOOL, true, Some(ToolChoice::None)),
        (DATA, false, None),
    ] {
        let selection = if choice.is_some() { "none" } else { "unset" };
        let provider = Arc::new(Script::new(body, choice));
        let audit = Arc::new(Audit::default());
        let tools = if grant { "[echo]" } else { "[]" };
        let yaml = format!("name: Proposals\nsystem_prompt: Suggest an option.\ntools: {tools}\n");
        let agent = AgentBuilder::from_yaml(&yaml)?
            .llm(provider.clone())
            .hooks(audit.clone())
            .auto_configure_features()?
            .build()?;
        let reply = agent.chat("Make a suggestion.").await?;
        println!(
            "{:<7}{:<7}{:<9}{:<7}{:<17}{:?}",
            if body == TOOL { "tool" } else { "action" },
            grant,
            selection,
            provider.calls.load(Ordering::SeqCst),
            reply.content == body,
            *audit.0.lock().unwrap()
        );
        // Accept only the complete final body for this request. No execution follows this check.
        if matches!(provider.choice, Some(ToolChoice::None)) {
            validate_proposal(&reply.content)?;
        }
    }
    Ok(())
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    single_writer().await?;
    compare_json().await
}

// Offline provider for both examples. A real adapter owns its tool selection policy and streaming support.
struct Script {
    first: &'static str,
    choice: Option<ToolChoice>,
    calls: AtomicUsize,
    revisions: Mutex<Vec<(bool, bool)>>,
}

impl Script {
    fn new(first: &'static str, choice: Option<ToolChoice>) -> Self {
        Self {
            first,
            choice,
            calls: AtomicUsize::new(0),
            revisions: Mutex::default(),
        }
    }
}

#[async_trait]
impl LLMProvider for Script {
    fn provider_name(&self) -> &str {
        "offline"
    }
    fn supports(&self, feature: LLMFeature) -> bool {
        matches!(feature, LLMFeature::Streaming | LLMFeature::SystemMessages)
    }
    fn configured_tool_choice(&self) -> Option<ToolChoice> {
        self.choice.clone()
    }

    async fn complete(
        &self,
        _: &[ChatMessage],
        _: Option<&LLMConfig>,
    ) -> std::result::Result<LLMResponse, LLMError> {
        let reply = if self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
            self.first
        } else {
            "follow-up"
        };
        Ok(LLMResponse::new(reply, FinishReason::Stop))
    }

    async fn complete_stream(
        &self,
        messages: &[ChatMessage],
        _: Option<&LLMConfig>,
    ) -> std::result::Result<
        Box<dyn Stream<Item = std::result::Result<LLMChunk, LLMError>> + Unpin + Send>,
        LLMError,
    > {
        // Record only the presence of the two synthetic revisions. Never log real prompts.
        let sent = |revision: &str| {
            messages
                .iter()
                .any(|m| m.role == ai_agents::Role::System && m.content.contains(revision))
        };
        let current = messages
            .iter()
            .rev()
            .find(|m| m.role == ai_agents::Role::User);
        if !current.is_some_and(|m| sent(&m.content)) {
            return Err(LLMError::Other("revision and request differ".into()));
        }
        self.revisions
            .lock()
            .unwrap()
            .push((sent("rev-A"), sent("rev-B")));
        self.calls.fetch_add(1, Ordering::SeqCst);
        let reply = self.first;
        Ok(Box::new(Box::pin(futures::stream::once(async move {
            tokio::task::yield_now().await;
            Ok(LLMChunk::final_chunk(reply, FinishReason::Stop, None))
        }))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_complete_matching_proposal_passes_the_sample_schema() {
        validate_proposal(TOOL).unwrap();
        for invalid in [
            DATA.to_owned(),
            format!("{TOOL}{TOOL}"),
            TOOL.trim_end_matches('}').to_owned(),
            TOOL.replace("probe", "another request"),
            TOOL.replace("echo", "other"),
            TOOL.replace("\"tool\":", "\"extra\":1,\"tool\":"),
            TOOL.replace("\"tool\":", "\"tool\":\"echo\",\"tool\":"),
            TOOL.replace("probe", &"x".repeat(1025)),
        ] {
            assert!(validate_proposal(&invalid).is_err());
        }
    }
}
