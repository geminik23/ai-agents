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
    legacy_input: bool,
    earlier: Vec<ExchangeAnchor>,
}

#[derive(Clone)]
struct ExchangeAnchor {
    objective: String,
    run: String,
    timestamp: chrono::DateTime<chrono::Utc>,
    name: Option<String>,
    revised: bool,
    legacy_input: bool,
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
            legacy_input: previous.legacy_input,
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
            legacy_input: payload.settings.conversation_context.is_none(),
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
    capture: Arc<crate::runtime::incremental_memory::Capture>,
    inner: Arc<dyn Memory>,
    gate: crate::runtime::RootTurnGate,
}

tokio::task_local! {
    static OPERATOR_WRITE: crate::runtime::RootTurnGate;
}

impl TaskMemory {
    /// Only the canonical root input write can attest operator authorship in this runtime.
    pub(crate) async fn add_root_input(
        memory: &dyn Memory,
        gate: crate::runtime::RootTurnGate,
        message: ChatMessage,
    ) -> Result<()> {
        OPERATOR_WRITE
            .scope(gate, memory.add_message(message))
            .await
    }

    /// The decorator is installed before any turn, and keeps the original storage and compression authority.
    pub(crate) fn new(
        capture: Arc<crate::runtime::incremental_memory::Capture>,
        inner: Arc<dyn Memory>,
        gate: crate::runtime::RootTurnGate,
    ) -> Self {
        Self {
            capture,
            inner,
            gate,
        }
    }

    // A task projection grants access to selected history, not to the store-wide rolling summary or its next batch.
    // Use the same live owner and policy for model reads and both automatic compression triggers.
    fn projection(&self) -> Option<(super::AutonomyTurnInput, super::TaskConversationContext)> {
        let input = super::current_turn_input(&self.gate)?;
        Some((input, super::current_execution()?.conversation_context()?))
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
                        (
                            a.objective.as_str(),
                            Some(a.timestamp),
                            a.revised,
                            a.legacy_input,
                        ),
                    );
                }
            }
            if let Some(origin) = &p.reply.provenance {
                goals.insert(
                    origin.run_id.as_str(),
                    (
                        p.objective.as_str(),
                        p.reply.timestamp,
                        p.revised,
                        p.legacy_input,
                    ),
                );
            }
        }
        let mut messages = Vec::new();

        let mut projected_inputs = std::collections::BTreeSet::new();
        for m in source {
            let Some(origin) = &m.provenance else {
                continue;
            };
            if origin.run_id != *run {
                let Some(&(objective, terminal_time, revised, legacy_input)) =
                    goals.get(origin.run_id.as_str())
                else {
                    continue;
                };
                // A run ID alone cannot assign earlier native effects to a revised goal.
                // Keep the original transcript in storage and expose the confirmed pair as one historical observation.
                // Legacy tasks did not tag the operator input. Only the terminal ACK authenticates its objective.
                if legacy_input && !revised && projected_inputs.insert(origin.run_id.clone()) {
                    messages.push(ChatMessage::user(objective));
                }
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

    // Apply the same native ownership boundary after compaction and snapshot restoration.
    fn scoped_context(
        context: ConversationContext,
        input: &super::AutonomyTurnInput,
        policy: super::TaskConversationContext,
    ) -> Result<ConversationContext> {
        let messages = Self::select_messages(context.messages, input, policy, true);
        // Keep markers in storage even when their owning run is outside this model view.
        // A missing owner is never a certificate that the exchange belongs to somebody else.
        if context
            .incomplete_native_exchanges
            .iter()
            .any(|observation| {
                observation.unverified_legacy
                    || observation.run_id.as_ref().is_none_or(|owner| {
                        owner.trim().is_empty()
                            || owner == &input.owner.run_id
                            || messages.iter().any(|message| {
                                message
                                    .provenance
                                    .as_ref()
                                    .is_some_and(|source| &source.run_id == owner)
                            })
                    })
            })
        {
            return Err(ai_agents_core::AgentError::Config(
                "cannot project scoped context with unresolved native history".into(),
            ));
        }
        Ok(ConversationContext::with_messages(messages))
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
                operator_input: message.role == Role::User
                    && !input.controller_only()
                    && OPERATOR_WRITE
                        .try_with(|gate| Arc::ptr_eq(gate, &self.gate))
                        .unwrap_or(false),
                run_id: input.owner.run_id.clone(),
            });
        }
        // Observe the acknowledged write before bounded history or post-turn compression can hide it.
        let operator = OPERATOR_WRITE
            .try_with(|gate| Arc::ptr_eq(gate, &self.gate))
            .unwrap_or(false);
        let readable = self.capture.project(&message, operator);
        self.inner.add_message(message).await?;
        if let Some(message) = readable {
            self.capture.committed(message);
        }
        Ok(())
    }
    /// Exact message content and provenance are returned unchanged for native provider replay.
    async fn get_messages(&self, limit: Option<usize>) -> Result<Vec<ChatMessage>> {
        if let Some((input, policy)) = self.projection() {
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
    // Retain the actual backing store's operation lock through the coordinated session commit.
    fn prepare_session_restore(
        &self,
        snapshot: &MemorySnapshot,
    ) -> Result<Option<ai_agents_memory::SessionRestoreCommit<'_>>> {
        self.inner.prepare_session_restore(snapshot)
    }

    // Only the backing store can guarantee a failed replacement leaves the transcript intact.
    fn try_clear_for_new_session(&self) -> Result<()> {
        self.inner.try_clear_for_new_session()
    }

    // Stored budgets belong to the complete backing history, not the selected task projection.
    async fn stored_tokens(&self) -> Result<u32> {
        self.inner.stored_tokens().await
    }

    // Forward the budget, never a prefix length inferred from scoped messages.
    async fn trim_to_budget(&self, budget: u32) -> Result<usize> {
        self.inner.trim_to_budget(budget).await
    }

    /// The wrapper cannot make hidden or unwrapped provider work in a custom memory conforming.
    fn supports_task_admission(&self) -> bool {
        self.inner.supports_task_admission()
    }

    /// The wrapper preserves a backend's ability to restore signed observations with their source.
    fn supports_incomplete_native_restore(&self) -> bool {
        self.inner.supports_incomplete_native_restore()
    }

    /// Unscoped consumers keep the backend projection; scoped runs consume only attributable history.
    async fn get_context(&self) -> Result<ConversationContext> {
        let context = self.inner.get_context().await?;
        let Some((input, policy)) = self.projection() else {
            return Ok(context);
        };
        Self::scoped_context(context, &input, policy)
    }
    /// Only an unscoped caller may submit the backing store to a summarizer.
    async fn compress(&self, summarizer: Option<&dyn Summarizer>) -> Result<CompressResult> {
        if self.projection().is_some() {
            return Ok(CompressResult::NotNeeded);
        }
        self.inner.compress(summarizer).await
    }
    /// Overflow can request compression without checking the count trigger. Leave the real storage budget enforceable.
    async fn compress_observed(
        &self,
    ) -> Result<(
        CompressResult,
        Option<ai_agents_memory::MemoryCompressEvent>,
    )> {
        if self.projection().is_some() {
            return Ok((CompressResult::NotNeeded, None));
        }
        self.inner.compress_observed().await
    }
    /// Scoped tasks use request-local history, never an automatic write to the global summary.
    fn needs_compression(&self) -> bool {
        self.projection().is_none() && self.inner.needs_compression()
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

    // Both the acting provider and a managed judge receive the same ACK-backed legacy exchange.
    #[tokio::test]
    async fn legacy_completion_projects_its_confirmed_question_only_to_session() {
        use crate::autonomy::*;
        use serde_json::{Value, json};
        struct HistoryProbe(AdapterDescriptor);
        impl AutonomyValidator for HistoryProbe {
            fn descriptor(&self) -> &AdapterDescriptor {
                &self.0
            }
            fn validate_config(&self, _: &Value) -> Result<()> {
                Ok(())
            }
            fn evaluate(&self, _: &ValidationInput<'_>) -> Result<ValidationDecision> {
                panic!("probe requires the task's owned validation context")
            }
            fn evaluate_task(
                &self,
                input: &ValidationInput<'_>,
                task: &TaskValidationContext<'_>,
            ) -> Result<ValidationDecision> {
                if input.observations.is_empty() {
                    return Ok(ValidationDecision::NeedObservations {
                        requests: vec![ValidationObservationRequest::Judge {
                            id: "history".into(),
                            config: serde_json::from_value(
                                json!({"criteria":["Check the previous exchange"]}),
                            )?,
                            objective: task.objective.into(),
                            response: json!(task.previous_exchange()).to_string(),
                        }],
                        checkpoint: Value::Null,
                    });
                }
                Ok(ValidationDecision::Complete {
                    outcome: GateOutcome::Pass,
                    reason: "captured request".into(),
                    metrics: json!({}),
                    evidence_refs: vec![],
                })
            }
        }
        for policy in ["session", "task_only"] {
            let provider =
                RecordingProvider::new(&["Yes. done", "second done", r#"{"overall_score":1}"#]);
            let mut extensions = AutonomyExtensions::builtins();
            extensions
                .register_validator(Arc::new(HistoryProbe(AdapterDescriptor {
                    id: "test.history".into(),
                    contract_version: 1,
                    needs_judge: true,
                    ..Default::default()
                })))
                .unwrap();
            let agent=crate::AgentBuilder::from_yaml("name: Mixed\nsystem_prompt: Help\nautonomy: {enabled: true, completion: {response_contains: done}}\n").unwrap().llm(provider.clone()).autonomy_extensions(extensions).build().unwrap();
            agent.run_task("Choose Indigo?", None).await.unwrap();
            let profile=serde_json::from_value(json!({"conversation_context":policy,"validation":{"checks":[{"id":"probe","adapter":"test.history","schedule":"completion"}]},"completion":{"validator_passed":"probe"}})).unwrap();
            let result = agent
                .run_task_with_overrides("What name?", None, &profile)
                .await
                .unwrap();
            assert_eq!(result.run.status, TaskRunStatus::Completed);
            let seen = provider.captured_messages();
            assert_eq!(seen.len(), 3);
            for request in &seen[1..] {
                let text = request
                    .iter()
                    .map(|m| m.content.as_str())
                    .collect::<Vec<_>>()
                    .join(" ");
                assert_eq!(text.contains("Choose Indigo?"), policy == "session");
                assert_eq!(text.contains("Yes. done"), policy == "session");
            }
            assert_eq!(
                seen[1]
                    .iter()
                    .filter(|m| m.role == Role::User && m.content == "What name?")
                    .count(),
                1
            );
        }
    }

    // A current, ownerless or legacy observation cannot be cleared by selecting an independent task.
    #[test]
    fn current_and_unattributed_native_observations_remain_protected() {
        use crate::autonomy::{
            AutonomyTurnInput, AutonomyTurnSource, RunOwner, TaskConversationContext,
        };
        let input = AutonomyTurnInput {
            owner: RunOwner::new("current".into(), Default::default(), None).unwrap(),
            objective: "standalone".into(),
            controller_message: String::new(),
            source: AutonomyTurnSource::InitialObjective,
        };
        for (owner, legacy) in [
            (Some("current"), false),
            (Some(""), false),
            (None, false),
            (None, true),
            (Some("previous"), true),
        ] {
            let record = ai_agents_core::IncompleteNativeExchange {
                run_id: owner.map(str::to_owned),
                exchange_id: Some("signed".into()),
                missing_result_ids: vec!["missing".into()],
                unverified_legacy: legacy,
            };
            let context = ConversationContext::new().with_incomplete_native_exchanges(vec![record]);
            for policy in [
                TaskConversationContext::Session,
                TaskConversationContext::TaskOnly,
            ] {
                assert!(TaskMemory::scoped_context(context.clone(), &input, policy).is_err());
            }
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
