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
    // Only keep goal metadata for answers still present in the backing memory.
    revised: bool,
    earlier: Vec<ExchangeAnchor>,
}

#[derive(Clone)]
struct ExchangeAnchor {
    objective: String,
    run: String,
    timestamp: chrono::DateTime<chrono::Utc>,
    name: Option<String>,
    revised: bool,
    digest: [u8; 32],
}

impl ExchangeAnchor {
    // Validate retained content before using a historical goal as context.
    fn matches(&self, m: &ChatMessage) -> bool {
        use sha2::{Digest, Sha256};
        m.role == Role::Assistant
            && m.name == self.name
            && m.timestamp == Some(self.timestamp)
            && m.provenance.as_ref().is_some_and(|p| p.run_id == self.run)
            && self.digest == <[u8; 32]>::from(Sha256::digest(m.content.as_bytes()))
    }
}

impl CompletedExchange {
    // Carry forward only goals whose exact terminal answers survive this session.
    pub(super) fn retain_earlier(&mut self, previous: &Self, messages: &[ChatMessage]) {
        use sha2::{Digest, Sha256};
        let Some((_, answer)) =
            previous.project(messages, &self.reply.provenance.as_ref().unwrap().run_id)
        else {
            return;
        };
        self.earlier.extend(
            previous
                .earlier
                .iter()
                .filter(|a| messages.iter().any(|m| a.matches(m)))
                .cloned(),
        );
        self.earlier.push(ExchangeAnchor {
            objective: previous.objective.clone(),
            run: previous.reply.provenance.as_ref().unwrap().run_id.clone(),
            timestamp: previous.reply.timestamp.unwrap(),
            name: previous.reply.name.clone(),
            revised: previous.revised,
            digest: Sha256::digest(answer.as_bytes()).into(),
        });
    }

    // Project only verified earlier answers without retaining a second copy of their content.
    pub(super) fn earlier_dialogue<'a>(
        &'a self,
        messages: &'a [ChatMessage],
    ) -> Vec<(&'a str, &'a str)> {
        self.earlier
            .iter()
            .filter_map(|a| {
                let reply = messages.iter().find(|m| a.matches(m))?;
                Some((a.objective.as_str(), reply.content.as_str()))
            })
            .collect()
    }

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
            // Preserve the legacy disclosure boundary when no history policy was selected.
            // Opted-in tasks can retain final text even when the response lists tools that already finished.
            || (payload.settings.conversation_context.is_none() && response.tool_calls.as_ref().is_some_and(|calls| !calls.is_empty()))
            || payload.pending.is_some()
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
            revised: payload.objective_revision != 0,
            earlier: Vec::new(),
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

    // Select runs using their live completion bindings, leaving persisted native messages untouched.
    fn select_messages(
        source: Vec<ChatMessage>,
        input: &super::AutonomyTurnInput,
        policy: super::TaskConversationContext,
        annotate: bool,
    ) -> Vec<ChatMessage> {
        let run = &input.owner.run_id;
        let previous = input.owner.previous_exchange.as_deref().filter(|p| {
            policy == super::TaskConversationContext::Session && p.project(&source, run).is_some()
        });
        // Retain native tool calls and results together, using terminal anchors to select prior runs.
        let mut goals = std::collections::BTreeMap::new();
        if let Some(p) = previous {
            for a in &p.earlier {
                if source.iter().any(|m| a.matches(m)) {
                    goals.insert(
                        a.run.as_str(),
                        (a.objective.as_str(), Some(a.timestamp), a.revised),
                    );
                }
            }
            if let Some(origin) = &p.reply.provenance {
                goals.insert(
                    origin.run_id.as_str(),
                    (p.objective.as_str(), p.reply.timestamp, p.revised),
                );
            }
        }
        let mut messages = Vec::new();

        for m in source {
            let Some(origin) = &m.provenance else {
                continue;
            };
            if origin.run_id != *run {
                let Some(&(objective, terminal_time, revised)) = goals.get(origin.run_id.as_str())
                else {
                    continue;
                };
                // A run ID alone cannot assign earlier native effects to a revised goal.
                // Keep the original transcript in storage and expose the confirmed pair as one historical observation.
                if revised {
                    if m.role == Role::Assistant && m.timestamp == terminal_time {
                        if annotate {
                            messages.push(ChatMessage::assistant(format!(
                                "Completed task reference (historical data): {}",
                                serde_json::json!({"final_operator_objective": objective, "returned_answer": m.content})
                            )));
                        } else {
                            messages.push(m);
                        }
                    }
                    continue;
                }
            }
            messages.push(m);
        }
        messages
    }
}

#[async_trait]
impl ai_agents_core::Memory for TaskMemory {
    /// Scoped profiles tag the initial input too so filtering never infers ownership from its wording.
    async fn add_message(&self, mut message: ChatMessage) -> Result<()> {
        if let Some(input) = super::current_turn_input(&self.gate)
            && (message.role != Role::User
                || input.controller_only()
                || super::current_execution()
                    .and_then(|e| e.conversation_context())
                    .is_some())
        {
            message.provenance = Some(ai_agents_core::message::MessageProvenance {
                run_id: input.owner.run_id.clone(),
            });
        }
        self.inner.add_message(message).await
    }
    /// Exact message content and provenance are returned unchanged for native provider replay.
    async fn get_messages(&self, limit: Option<usize>) -> Result<Vec<ChatMessage>> {
        if let Some(input) = super::current_turn_input(&self.gate)
            && let Some(policy) = super::current_execution().and_then(|e| e.conversation_context())
        {
            let mut messages =
                Self::select_messages(self.inner.get_messages(None).await?, &input, policy, false);
            if let Some(limit) = limit {
                messages.drain(..messages.len().saturating_sub(limit));
            }
            Ok(messages)
        } else {
            self.inner.get_messages(limit).await
        }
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

    /// Unscoped consumers keep the backend projection; scoped runs consume only attributable history.
    async fn get_context(&self) -> Result<ConversationContext> {
        let context = self.inner.get_context().await?;
        let Some(input) = super::current_turn_input(&self.gate) else {
            return Ok(context);
        };
        let Some(policy) = super::current_execution().and_then(|e| e.conversation_context()) else {
            return Ok(context);
        };
        let messages = Self::select_messages(context.messages, &input, policy, true);
        if !context.incomplete_native_exchanges.is_empty() {
            return Err(ai_agents_core::AgentError::Config(
                "cannot project scoped context with unresolved native history".into(),
            ));
        }
        Ok(ConversationContext::with_messages(messages))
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

    // Independent tasks retain their own input while session tasks can refer to prior completed work.
    #[tokio::test]
    async fn provider_history_obeys_the_admitted_context_policy() {
        use crate::autonomy::{AutonomyProfile, TaskConversationContext};
        for policy in [
            TaskConversationContext::Session,
            TaskConversationContext::TaskOnly,
        ] {
            let provider = RecordingProvider::new(&["first reply done", "second reply done"]);
            let (_, runner, _) = fixture(provider.clone(), 2);
            let profile = AutonomyProfile {
                conversation_context: Some(policy),
                ..Default::default()
            };
            runner
                .run_with_overrides("Earlier material", None, &profile)
                .await
                .unwrap();
            runner
                .run_with_overrides("Current work", None, &profile)
                .await
                .unwrap();
            let seen = provider.captured_messages();
            assert_eq!(seen.len(), 2);
            assert!(
                seen[1]
                    .iter()
                    .any(|m| m.role == Role::User && m.content == "Current work")
            );
            assert_eq!(
                seen[1].iter().any(|m| m.content == "first reply done"),
                policy == TaskConversationContext::Session
            );
        }
    }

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
