//! From examples/rust/custom-llm run cargo run --offline --bin independent-work.
//! No keys, network, external reservations or file writes. The provider answers only the two chat turns.
//! Flow: submit a lookup -> observe actual entry -> finish two turns -> release -> inspect -> drain.
//! Change the hour to 20: the lookup returns zero seats without changing the foreground answers.
use ai_agents::AgentBuilder;
use ai_agents::autonomy::{
    HostRevisionSource, IndependentWorkHost, TaskRunStatus, WorkOperation, WorkOutcome, WorkPhase,
};
use ai_agents::llm::{
    ChatMessage, FinishReason, LLMChunk, LLMConfig, LLMError, LLMFeature, LLMProvider, LLMResponse,
    SharedBudget, SharedBudgetLimits,
};
use ai_agents::tools::{
    Tool, ToolExecutionContext, ToolOperationKind, ToolResult, ToolSafetyMetadata,
};
use async_trait::async_trait;
use serde_json::{Value, json};
use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};
use tokio::sync::Notify;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Default)]
struct Seats {
    entered: Notify,
    release: Notify,
}
impl HostRevisionSource for Seats {
    // This table is immutable. A mutable service must reject revoked access and never reuse revisions.
    fn revision(&self) -> ai_agents::Result<String> {
        Ok("static-seats-v1".into())
    }
}
#[async_trait]
impl Tool for Seats {
    fn id(&self) -> &str {
        "availability"
    }
    fn name(&self) -> &str {
        self.id()
    }
    fn description(&self) -> &str {
        "Read seat availability without reserving seats"
    }
    fn input_schema(&self) -> Value {
        json!({"type":"object","properties":{"hour":{"type":"integer"}},"required":["hour"]})
    }
    fn safety_metadata(&self) -> ToolSafetyMetadata {
        ToolSafetyMetadata::read_only(ToolOperationKind::Read)
    }
    async fn execute(&self, args: Value, _: ToolExecutionContext) -> ToolResult {
        self.entered.notify_one();
        self.release.notified().await;
        ToolResult::ok(json!({"available":if args["hour"]==19 {4}else{0}}).to_string())
    }
}

#[derive(Default)]
struct Replies(AtomicUsize);
#[async_trait]
impl LLMProvider for Replies {
    async fn complete(
        &self,
        _: &[ChatMessage],
        _: Option<&LLMConfig>,
    ) -> std::result::Result<LLMResponse, LLMError> {
        let text = if self.0.fetch_add(1, Ordering::SeqCst) == 0 {
            "Four guests."
        } else {
            "No reservation was made."
        };
        Ok(LLMResponse::new(text, FinishReason::Stop))
    }
    async fn complete_stream(
        &self,
        _: &[ChatMessage],
        _: Option<&LLMConfig>,
    ) -> std::result::Result<
        Box<dyn futures::Stream<Item = std::result::Result<LLMChunk, LLMError>> + Unpin + Send>,
        LLMError,
    > {
        Ok(Box::new(futures::stream::empty()))
    }
    fn provider_name(&self) -> &str {
        "offline"
    }
    fn supports(&self, _: LLMFeature) -> bool {
        false
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let model = Arc::new(Replies::default());
    let chat = AgentBuilder::new()
        .system_prompt("Answer questions about a party of four.")
        .llm(model.clone())
        .build()?;
    let budget = SharedBudget::new(SharedBudgetLimits {
        max_llm_calls: Some(2),
        max_tool_calls: Some(1),
        max_command_calls: Some(0),
        ..Default::default()
    })?;
    let host = IndependentWorkHost::new(Arc::new(chat), budget, 1, 2)?;
    let seats = Arc::new(Seats::default());
    let worker = host
        .worker_builder(AgentBuilder::new())
        .system_prompt("Read only")
        .llm(model.clone())
        .tool(seats.clone())
        .build()?;
    let operation = WorkOperation::Read {
        agent: Arc::new(worker),
        tool: "availability".into(),
        arguments: json!({"hour":19}),
    };
    let id = host.submit("party", operation.clone(), seats.clone())?;
    let result = tokio::time::timeout(Duration::from_secs(10), async {
        seats.entered.notified().await;
        // A lost receipt is recovered by retrying the same submission, not by running the tool again.
        assert_eq!(host.submit("party", operation, seats.clone())?, id);
        for question in ["How many guests?", "Did you reserve seats?"] {
            println!("{}", host.chat(question).await?.content);
        }
        assert_eq!(host.status(id)?.phase, WorkPhase::Running);
        seats.release.notify_one();
        let status = host.wait(id).await?;
        assert_eq!(status.phase, WorkPhase::Finished(TaskRunStatus::Completed));
        let WorkOutcome::Read(record) = host.outcome(id)? else {
            return Err("expected a tool receipt".into());
        };
        assert!(record.executed && record.success);
        println!("{}: {}", host.target_revision(status)?, record.output);
        assert_eq!(host.budget().snapshot().tool_calls, 1);
        assert_eq!(model.0.load(Ordering::SeqCst), 2);
        Result::Ok(())
    })
    .await;
    seats.release.notify_one();
    if !host.shutdown().await.is_empty() {
        return Err("cleanup is unconfirmed".into());
    }
    result?
}
