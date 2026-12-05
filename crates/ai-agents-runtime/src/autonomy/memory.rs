//! Adds persisted input provenance without rewriting provider-native message content or tool names.

use ai_agents_core::{ChatMessage, MemorySnapshot, Result, Role};
use ai_agents_memory::{CompressResult, ConversationContext, Memory, Summarizer};
use async_trait::async_trait;
use std::sync::Arc;

/// One volatile link between a terminal ACK and the exact assistant message retained by this session.
pub(crate) struct CompletedExchange {
    pub(crate) actor_id: Option<String>,
    objective: String,
    reply: ChatMessage,
}

impl CompletedExchange {
    /// Capture only a returned answer backed by the terminal decision for this run and objective revision.
    pub(super) fn from_ack(
        snapshot: &super::TaskRunSnapshot,
        payload: &super::TaskCheckpointPayload,
        scope: &super::EvaluationScope,
        response: Option<&ai_agents_core::AgentResponse>,
    ) -> Option<Self> {
        let response = response?;
        let answer = &response.content;
        if snapshot.status != super::TaskRunStatus::Completed
            || scope.key != snapshot.key
            || scope.objective_revision != payload.objective_revision
            || answer.trim().is_empty()
            || response
                .tool_calls
                .as_ref()
                .is_some_and(|calls| !calls.is_empty())
            || payload.last_response.as_ref() != Some(answer)
        {
            return None;
        }
        let reply = payload.runtime.snapshot.memory.messages.last()?;
        if reply.role != Role::Assistant
            || reply.timestamp.is_none()
            || reply.provenance.as_ref()?.run_id != snapshot.key.run_id
            || &reply.content != answer
            || ai_agents_core::native_history::decode_native_tool_call_markers(answer)
                .ok()?
                .is_some()
        {
            return None;
        }
        Some(Self {
            actor_id: snapshot.actor_id.clone(),
            objective: payload.objective.clone(),
            reply: reply.clone(),
        })
    }

    /// Only the immediately preceding exchange can supply context; a missing or compacted anchor grants no fallback.
    pub(super) fn project<'a>(
        &'a self,
        messages: &'a [ChatMessage],
        current: &str,
    ) -> Option<(&'a str, &'a str)> {
        // Skip this task's turns and its initial conversational user input.
        let mut prior = messages
            .iter()
            .rev()
            .skip_while(|m| m.provenance.as_ref().is_some_and(|p| p.run_id == current));
        let mut last = prior.next()?;
        if last.role == Role::User && last.provenance.is_none() {
            last = prior.next()?;
        }
        (last.role == Role::Assistant
            && last.provenance == self.reply.provenance
            && last.name == self.reply.name
            && last.timestamp == self.reply.timestamp
            && last.content == self.reply.content)
            .then_some((self.objective.as_str(), last.content.as_str()))
    }
}

pub(crate) struct TaskMemory {
    inner: Arc<dyn Memory>,
    gate: crate::runtime::RootTurnGate,
}

impl TaskMemory {
    /// The decorator is installed before any turn, and keeps the original storage and compression authority.
    pub(crate) fn new(inner: Arc<dyn Memory>, gate: crate::runtime::RootTurnGate) -> Self {
        Self { inner, gate }
    }
}

#[async_trait]
impl ai_agents_core::Memory for TaskMemory {
    /// Only the initial objective is conversational; task-produced history stays out of later actor extraction.
    async fn add_message(&self, mut message: ChatMessage) -> Result<()> {
        if let Some(input) = super::current_turn_input(&self.gate)
            && (message.role != Role::User || input.controller_only())
        {
            message.provenance = Some(ai_agents_core::message::MessageProvenance {
                run_id: input.owner.run_id.clone(),
            });
        }
        self.inner.add_message(message).await
    }
    /// Exact message content and provenance are returned unchanged for native provider replay.
    async fn get_messages(&self, limit: Option<usize>) -> Result<Vec<ChatMessage>> {
        self.inner.get_messages(limit).await
    }
    /// Reset ownership is checked by the runtime before the backing store is cleared.
    async fn clear(&self) -> Result<()> {
        self.inner.clear().await
    }
    /// Length continues to describe the single backing conversation store.
    fn len(&self) -> usize {
        self.inner.len()
    }
    /// Snapshot serialization retains provenance while preserving old omitted-field readability.
    async fn snapshot(&self) -> Result<MemorySnapshot> {
        self.inner.snapshot().await
    }
    /// Restore keeps native messages and their projection classification in one snapshot.
    async fn restore(&self, snapshot: MemorySnapshot) -> Result<()> {
        self.inner.restore(snapshot).await
    }
    /// Eviction retains classification so extraction cannot turn controller output into user facts.
    async fn evict_oldest(&self, count: usize) -> Result<Vec<ChatMessage>> {
        self.inner.evict_oldest(count).await
    }
}

#[async_trait]
impl Memory for TaskMemory {
    /// The wrapper cannot make hidden or unwrapped provider work in a custom memory conforming.
    fn supports_task_admission(&self) -> bool {
        self.inner.supports_task_admission()
    }

    /// Provider context uses the backing store's exact native-history grouping and summary policy.
    async fn get_context(&self) -> Result<ConversationContext> {
        self.inner.get_context().await
    }
    /// Compression remains owned by the existing implementation, not a second task memory store.
    async fn compress(&self, summarizer: Option<&dyn Summarizer>) -> Result<CompressResult> {
        self.inner.compress(summarizer).await
    }
    /// The decorator does not redefine compression thresholds.
    fn needs_compression(&self) -> bool {
        self.inner.needs_compression()
    }
}

#[cfg(test)]
mod completion_tests {
    use super::*;
    use crate::autonomy::{
        TaskCheckpointPayload, TaskRunStatus, TaskRunStore,
        evaluation_tests::scope,
        runner_tests::{RecordingProvider, fixture},
    };

    // Neither edited history nor an unanswered/failed/revised attempt may prove the last committed exchange.
    #[tokio::test]
    async fn dialogue_requires_the_terminal_revision_and_retained_answer() {
        let (agent, runner, store) = fixture(RecordingProvider::new(&["done"]), 2);
        let result = runner.run("Explain ranges.", None).await.unwrap();
        let mut snapshot = store.load(&result.run.key.run_id).await.unwrap().unwrap();
        let payload: TaskCheckpointPayload =
            serde_json::from_value(snapshot.payload.clone()).unwrap();
        let mut scope = scope();
        scope.key = snapshot.key.clone();
        scope.objective_revision = payload.objective_revision;
        let answer = result.final_response.as_ref();
        assert!(CompletedExchange::from_ack(&snapshot, &payload, &scope, None).is_none());
        scope.objective_revision += 1;
        assert!(CompletedExchange::from_ack(&snapshot, &payload, &scope, answer).is_none());
        scope.objective_revision -= 1;
        snapshot.status = TaskRunStatus::Incomplete;
        assert!(CompletedExchange::from_ack(&snapshot, &payload, &scope, answer).is_none());

        let owner = agent
            .reserve_autonomy_run("follow-up".into())
            .await
            .unwrap();
        let previous = owner.previous_exchange.as_ref().unwrap();
        let mut messages = payload.runtime.snapshot.memory.messages;
        assert_eq!(
            previous.project(&messages, &owner.run_id),
            Some(("Explain ranges.", "done"))
        );
        let mut reply = messages.pop().unwrap();
        assert!(previous.project(&messages, &owner.run_id).is_none());
        reply.provenance = None;
        messages.push(reply);
        assert!(previous.project(&messages, &owner.run_id).is_none());
        agent.release_autonomy_run(&owner).await.unwrap();
    }

    // Restoring even the same transcript cannot manufacture a live completion binding from persisted message IDs.
    #[tokio::test]
    async fn restoring_conversation_does_not_revive_a_completion_binding() {
        let (agent, runner, _) = fixture(RecordingProvider::new(&["done"]), 2);
        assert_eq!(
            runner
                .run("Explain ranges.", None)
                .await
                .unwrap()
                .run
                .status,
            TaskRunStatus::Completed
        );
        let saved = agent.save_state_full().await.unwrap();
        assert!(saved.memory.messages.iter().any(|m| m.provenance.is_some()));
        agent.restore_state(saved).await.unwrap();
        let owner = agent
            .reserve_autonomy_run("restored-follow-up".into())
            .await
            .unwrap();
        assert!(owner.previous_exchange.is_none());
        agent.release_autonomy_run(&owner).await.unwrap();
    }
}
