//! From examples/rust/custom-llm run cargo run --offline --bin independent-work.
//! No keys, network, external reservations or file writes. The provider answers only the two chat turns.
//! Flow: hold the 19:00 read -> finish two turns -> select 20:00 -> deliver -> lose receipt -> reconnect.
//! Change the second hour to 21 to see the same zero count attributed to a different request.
use ai_agents::AgentBuilder;
use ai_agents::autonomy::{
    DeliveryRecipient, HostRevisionSource, IndependentWorkHost, TaskRunStatus, WorkOperation,
    WorkOutcome, WorkPhase, WorkStatus,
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
        json!({"type":"object", "properties":{
            "hour":{"type":"integer", "minimum":0, "maximum":23},
            "guests":{"type":"integer", "minimum":1}
        }, "required":["hour", "guests"]})
    }
    fn safety_metadata(&self) -> ToolSafetyMetadata {
        ToolSafetyMetadata::read_only(ToolOperationKind::Read)
    }
    async fn execute(&self, args: Value, _: ToolExecutionContext) -> ToolResult {
        self.entered.notify_one();
        self.release.notified().await;
        let seats = if args["hour"] == 19 { 4 } else { 0 };
        let available = if args["guests"].as_u64().is_some_and(|n| n <= seats) {
            seats
        } else {
            0
        };
        ToolResult::ok(json!({"available":available}).to_string())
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

struct LocalViewer(ai_agents::ConversationInfo);
impl DeliveryRecipient for LocalViewer {
    // One trusted local endpoint. A service must authenticate each connection and enforce live grants.
    fn authorize(
        &self,
        conversation: ai_agents::ConversationInfo,
        actor: Option<&str>,
        _: Option<WorkStatus>,
    ) -> bool {
        conversation.id == self.0.id
            && conversation.generation == self.0.generation
            && actor.is_none()
    }
    fn disclosure_revision(&self, _: WorkStatus) -> u64 {
        0
    }
    fn report(&self, _: WorkStatus, outcome: &WorkOutcome) -> Option<String> {
        let WorkOutcome::Read(record) = outcome else {
            return None;
        };
        if !record.executed
            || !record.success
            || record.output_truncated
            || record.canonical_id != "availability"
        {
            return None;
        }
        let hour = record.executed_arguments["hour"].as_u64()?;
        let available =
            serde_json::from_str::<Value>(&record.output).ok()?["available"].as_u64()?;
        Some(format!("{hour}:00, {available} available"))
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
        max_tool_calls: Some(2),
        max_command_calls: Some(0),
        ..Default::default()
    })?;
    let viewer = Arc::new(LocalViewer(chat.session_info()));
    let host = Arc::new(IndependentWorkHost::new(Arc::new(chat), budget, 2, 2)?);
    let session = host.connect_delivery(viewer.clone(), 2)?;
    let expiry = std::time::Instant::now() + Duration::from_secs(60);
    let first = host.delivery_goal(None, expiry)?;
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
        arguments: json!({"hour":19,"guests":4}),
    };
    let id = host.submit("party", operation.clone(), seats.clone())?;
    host.bind_delivery(first, id)?;
    let later = Arc::new(Seats::default());
    let result = tokio::time::timeout(Duration::from_secs(10), async {
        seats.entered.notified().await;
        // A lost receipt is recovered by retrying the same submission, not by running the tool again.
        assert_eq!(host.submit("party", operation, seats.clone())?, id);
        for question in ["How many guests?", "Did you reserve seats?"] {
            println!("{}", host.chat(question).await?.content);
        }
        assert_eq!(host.status(id)?.phase, WorkPhase::Running);
        let current = host.delivery_goal(Some((first, host.delivery_status(first)?)), expiry)?;
        let worker = host
            .worker_builder(AgentBuilder::new())
            .system_prompt("Read only")
            .llm(model.clone())
            .tool(later.clone())
            .build()?;
        let hour = 20;
        let second = host.submit(
            "later",
            WorkOperation::Read {
                agent: Arc::new(worker),
                tool: "availability".into(),
                arguments: json!({"hour":hour,"guests":4}),
            },
            later.clone(),
        )?;
        host.bind_delivery(current, second)?;
        later.entered.notified().await;
        later.release.notify_one();
        let notice = session.wait().await?;
        assert_eq!(notice.work().id, second);
        let WorkOutcome::Read(current_read) = host.outcome(second)? else {
            return Err("expected a replacement receipt".into());
        };
        assert_eq!(
            current_read.executed_arguments,
            json!({"hour":hour,"guests":4})
        );
        let (attempt, text) = session.present(notice)?;
        assert!(text.contains(&format!("{hour}:00, 0 available")));
        println!("{text}");
        session.displayed(attempt)?;
        seats.release.notify_one();
        let status = host.wait(id).await?;
        assert_eq!(status.phase, WorkPhase::Finished(TaskRunStatus::Completed));
        let WorkOutcome::Read(record) = host.outcome(id)? else {
            return Err("expected a tool receipt".into());
        };
        assert!(record.executed && record.success);
        assert_eq!(record.executed_arguments, json!({"hour":19,"guests":4}));
        assert_eq!(
            serde_json::from_str::<Value>(&record.output)?["available"],
            4
        );
        assert!(session.pending()?.is_none());
        // Simulate a missing receipt and a newly authenticated endpoint, not another lookup.
        session.disconnect();
        let reconnected = host.connect_delivery(viewer, 2)?;
        let (retry, replay) = reconnected.present(reconnected.wait().await?)?;
        assert_eq!(text, replay);
        assert_ne!(retry, attempt);
        println!("Reconnected: {replay}");
        reconnected.displayed(retry)?;
        // The synthetic receiver explicitly confirms the exact report, independently of stdout.
        reconnected.acknowledge(retry)?;
        assert!(reconnected.pending()?.is_none());
        assert_eq!(host.budget().snapshot().tool_calls, 2);
        assert_eq!(model.0.load(Ordering::SeqCst), 2);
        Result::Ok(())
    })
    .await;
    seats.release.notify_one();
    later.release.notify_one();
    if !host.shutdown().await.is_empty() {
        return Err("cleanup is unconfirmed".into());
    }
    result?
}
