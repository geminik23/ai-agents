// Embed a YAML support task using the same domain installation as task-domain-evals.
// Flow: YAML -> installed domain bindings -> actual question -> exact response -> separate approval -> verified ticket -> safe display.
// Run offline from the repository root: cargo run --manifest-path examples/Cargo.toml -p example-custom-llm --bin task-domain-host
// Replace the provider and Records implementation for your host; keep typed decisions and actual domain validation.

mod task_domain;
use ai_agents::autonomy::TaskResumeInput;
use ai_agents::llm::{
    ChatMessage, FinishReason, LLMChunk, LLMConfig, LLMError, LLMFeature, LLMProvider, LLMResponse,
};
use ai_agents::{Agent, AgentBuilder, TaskHostPrompt, TaskRunStatus};
use async_trait::async_trait;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

// A finite offline queue tests the protocol; it is not a semantic decision rule or an application provider.
struct Provider(Mutex<VecDeque<&'static str>>);
#[async_trait]
impl LLMProvider for Provider {
    async fn complete(
        &self,
        _: &[ChatMessage],
        _: Option<&LLMConfig>,
    ) -> Result<LLMResponse, LLMError> {
        let response = self
            .0
            .lock()
            .unwrap()
            .pop_front()
            .ok_or_else(|| LLMError::Config("offline queue exhausted".into()))?;
        Ok(LLMResponse::new(response, FinishReason::Stop))
    }
    async fn complete_stream(
        &self,
        _: &[ChatMessage],
        _: Option<&LLMConfig>,
    ) -> Result<Box<dyn futures::Stream<Item = Result<LLMChunk, LLMError>> + Unpin + Send>, LLMError>
    {
        Err(LLMError::Config("unexpected token stream".into()))
    }
    fn provider_name(&self) -> &str {
        "offline-support"
    }
    fn supports(&self, _: LLMFeature) -> bool {
        false
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let provider = Provider(Mutex::new(VecDeque::from([
        r#"{"tool":"ticket_source","arguments":{"value":"ticket://request-context"}}"#,
        r#"{"tool":"ticket_choice","arguments":{}}"#,
        r#"{"tool":"ticket_resolve","arguments":{}}"#,
        "The actual ticket record is resolved.",
    ])));
    // The integration is runtime-only; this application does not load an eval suite or use an eval-specific task controller.
    let builder = AgentBuilder::from_yaml(include_str!(
        "../../../yaml/autonomy/support_resolution.yaml"
    ))?
    .llm(Arc::new(provider))
    .auto_configure_features()?;
    let agent = task_domain::install_domain(builder)?
        .task_interaction_delivery(true)
        .build_task_host()
        .await?;
    let _response = agent.chat("Resolve the ticket.").await?;
    let paused = agent
        .automatic_task_result()
        .ok_or("missing actual task result")?;
    assert_eq!(paused.run.status, TaskRunStatus::Paused);
    assert_eq!(paused.run.counters.llm_attempts, 2);
    let interaction = agent
        .task_interaction(&paused.run.key.run_id, paused.run.revision)
        .await?
        .ok_or("missing retained question")?;
    assert!(matches!(interaction.prompt, TaskHostPrompt::Question(_)));
    // A real application obtains this answer through its authenticated UI, not by parsing model text or display lines.
    let runner = agent
        .automatic_task_runner()
        .ok_or("missing same live runner")?;
    let selected = runner
        .resume(
            &paused.run.key.run_id,
            paused.run.revision,
            TaskResumeInput::UserAnswer {
                request_id: interaction.request_id,
                answer: serde_json::json!({"answered":true,"selected":["yes"]}),
            },
        )
        .await?;
    assert_eq!(selected.run.status, TaskRunStatus::Paused);
    assert_eq!(paused.run.key, selected.run.key);
    assert!(selected.run.revision > paused.run.revision);
    let review = agent
        .task_interaction(&selected.run.key.run_id, selected.run.revision)
        .await?
        .ok_or("missing ticket approval")?;
    // Approve only this fixture's fixed proposal, never an arbitrary model request.
    assert!(
        matches!(&review.prompt,TaskHostPrompt::Approval{trigger,..} if trigger["name"]=="ticket_resolve")
    );
    let done = runner
        .resume(
            &selected.run.key.run_id,
            selected.run.revision,
            TaskResumeInput::Approval {
                request_id: review.request_id,
                result: ai_agents::hitl::ApprovalResult::Approved,
            },
        )
        .await?;
    assert!(done.run.revision > selected.run.revision);
    assert_eq!(done.run.status, TaskRunStatus::Completed);
    assert_eq!(done.run.key, paused.run.key);
    assert_eq!(done.run.counters.llm_attempts, 4);
    assert_eq!(
        serde_json::to_value(&done.run.limits)?,
        serde_json::to_value(&paused.run.limits)?
    );
    // Actual record outputs, not a reused run ID, prove the pre-question context survived the retained pause.
    let records: Vec<_> = done
        .run
        .evidence
        .tool_calls
        .iter()
        .filter(|entry| {
            matches!(
                entry.record.canonical_id.as_str(),
                "ticket_source" | "ticket_resolve"
            ) && entry.record.executed
        })
        .collect();
    assert_eq!(records.len(), 2);
    assert_eq!(records[0].record.canonical_id, "ticket_source");
    assert_eq!(records[1].record.canonical_id, "ticket_resolve");
    let resolved: serde_json::Value = serde_json::from_str(&records[1].record.output)?;
    assert_eq!(resolved["ticket"], "resolved");
    assert_eq!(
        resolved["sources"],
        serde_json::json!(["ticket://request-context"])
    );
    println!(
        "{}",
        serde_json::to_string(&runner.task_display(&done.run.key.run_id).await?)?
    );
    Ok(())
}
