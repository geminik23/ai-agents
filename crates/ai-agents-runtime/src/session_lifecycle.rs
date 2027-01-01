//! Explicit conversation replacement, separate from legacy reset and snapshot restoration.
use super::*;
use uuid::Uuid;

/// Local conversation identity and history size, not authorization or a storage lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ConversationInfo {
    /// Opaque live conversation identity. Saving under a different name does not change it.
    pub id: Uuid,
    /// Changes on reset, restore or replacement, even for the same actor and storage name.
    pub generation: u64,
    /// A named save or load was acknowledged. This does not guarantee a current or durable copy.
    pub storage_bound: bool,
    /// Number of retained messages, not the number of turns or model inputs.
    pub message_count: usize,
}

#[derive(Clone, Copy)]
pub(super) struct Conversation {
    id: Uuid,
    pub(super) generation: u64,
    pub(super) storage_bound: bool,
}

impl Conversation {
    // A new identity never inherits the previous storage or observation binding.
    pub(super) fn new(generation: u64) -> Self {
        Self {
            id: Uuid::new_v4(),
            generation,
            storage_bound: false,
        }
    }
}

impl RuntimeAgent {
    /// Read local session status without creating a trace, opening storage or running a provider.
    /// During restore or unverified recovery this describes the last committed session, never partial memory.
    pub fn session_info(&self) -> ConversationInfo {
        let restoring = self.restoring.read();
        if let Some(committed) = *restoring {
            return committed;
        }
        let conversation = self.conversation.read();
        ConversationInfo {
            id: conversation.id,
            generation: conversation.generation,
            storage_bound: conversation.storage_bound,
            message_count: self.memory.len(),
        }
    }

    /// Sample the usable conversation for local observation even while a prompt owns input.
    /// Unlike session_info this fails closed during restore or unresolved recovery. It never permits result delivery.
    pub fn inspection_session(&self) -> Result<ConversationInfo> {
        let _access = self.session_read()?;
        Ok(self.session_info())
    }

    // Serialize the short output decision with turns, actor changes and restore, never with device I/O.
    // The last committed identity remains visible during uncertain recovery and cannot authorize disclosure.
    pub(crate) fn admit_idle_delivery<T>(&self, decide: impl FnOnce() -> Result<T>) -> Result<T> {
        self.try_idle_delivery(decide)
            .ok_or_else(|| AgentError::Other("conversation not idle".into()))?
    }

    // Distinguish transient contention from a session that must reject disclosure, including failed recovery.
    pub(crate) fn try_idle_delivery<T>(
        &self,
        decide: impl FnOnce() -> Result<T>,
    ) -> Option<Result<T>> {
        let _root = self.root_turn_gate.try_lock().ok()?;
        let _mutation = self.autonomy_mutations.try_write().ok()?;
        Some(self.check_delivery_input().and_then(|_| decide()))
    }

    // Wait for contention to clear without holding one lock while awaiting the other. Recheck both at admission.
    pub(crate) async fn delivery_boundary(&self) {
        drop(self.root_turn_gate.lock().await);
        drop(self.autonomy_mutations.write().await);
    }

    // Pending questions are input owners even when they do not hold a root turn.
    fn check_delivery_input(&self) -> Result<()> {
        self.check_autonomy_access()?;
        if self.pending_automatic_input.read().is_some()
            || self.pending_skill_id.read().is_some()
            || self
                .disambiguation_manager
                .as_ref()
                .map(|m| m.has_pending_now())
                .transpose()?
                .unwrap_or(false)
        {
            return Err(AgentError::Other("conversation awaiting input".into()));
        }
        Ok(())
    }

    /// Start an empty conversation without inheriting runtime-injected context or deleting a stored session.
    /// Use `start_new_session_with_context` to supply required host values again.
    pub async fn start_new_session(&self) -> Result<()> {
        self.start_new_session_with_context(HashMap::new()).await
    }

    /// Start an empty conversation with explicitly supplied, declared runtime context keys.
    /// Keep the explicit actor and host limits, not the previous transcript, image selections or task references.
    /// The host must exclusively own the backing memory, context and state, including raw handles.
    /// Session providers may perform external I/O; their external effects cannot be rolled back.
    pub async fn start_new_session_with_context(
        &self,
        values: HashMap<String, Value>,
    ) -> Result<()> {
        let _root = self
            .root_turn_gate
            .try_lock()
            .map_err(|_| AgentError::Other("session busy".into()))?;
        // A provider can call host mutation APIs. Do not wait on it while holding their mutation lock.
        let capture = || {
            (
                self.disambiguation_epoch.load(Ordering::SeqCst),
                self.context_manager.revision(),
                self.actor_id(),
            )
        };
        let before = {
            let _mutations = self
                .autonomy_mutations
                .try_write()
                .map_err(|_| AgentError::Other("runtime has an active host operation".into()))?;
            self.check_session_replacement()?;
            capture()
        };
        // A completed callback can still have a failed receipt. Never wait for live work under the root gate.
        self.background_maintenance.flush_all().await?;
        let mut ancestry = current_runtime_gate_identity_stack().to_vec();
        ancestry.push(self.root_turn_gate.clone());
        let context = scope_runtime_gate_identity_stack(
            &ancestry.into(),
            self.context_manager
                .prepare_new_session(self.context_initialized.load(Ordering::SeqCst), values),
        )
        .await?;
        let _mutations = self
            .autonomy_mutations
            .try_write()
            .map_err(|_| AgentError::Other("runtime has an active host operation".into()))?;
        if before != capture() {
            return Err(AgentError::Other(
                "session changed during preparation".into(),
            ));
        }
        let _admission = self
            .disambiguation_admission
            .try_write()
            .map_err(|_| AgentError::Other("session decision in progress".into()))?;
        self.check_session_replacement()?;
        self.commit_new_session(context)
    }

    // No implicit cancellation, child adoption, or reuse of another turn's pending answer.
    fn check_session_replacement(&self) -> Result<()> {
        self.check_autonomy_access()?;
        if crate::autonomy::current_execution().is_some()
            || self.state_transition_reserved.load(Ordering::SeqCst)
            || self.background_maintenance.unfinished_count() != 0
            || self.todo_store().is_run_bound()
            || self.pending_skill_id.read().is_some()
            || self.pending_automatic_input.read().is_some()
            || self
                .disambiguation_manager
                .as_ref()
                .map(|m| m.has_pending_now())
                .transpose()?
                .unwrap_or(false)
        {
            return Err(AgentError::Other(
                "finish pending work or answer the current question before starting a new session"
                    .into(),
            ));
        }
        if self
            .spawner_registry
            .as_ref()
            .is_some_and(|registry| registry.count() != 0)
        {
            return Err(AgentError::Other(
                "registered children require a separate runtime for a new conversation".into(),
            ));
        }
        Ok(())
    }

    // The memory commit is the last fallible step. There is no suspension point from there to publication.
    fn commit_new_session(&self, publish_context: impl FnOnce()) -> Result<()> {
        let mut metadata = ai_agents_core::SessionMetadata::default();
        let (tags, ttl) = self.metadata_override.read().clone().unwrap_or_else(|| {
            (
                self.session_defaults.tags.clone(),
                self.session_defaults.ttl_seconds,
            )
        });
        metadata.tags = tags;
        metadata.ttl_seconds = ttl;
        let mut current = self.conversation.write();
        let next = Conversation::new(current.generation.wrapping_add(1));
        self.memory.try_clear_for_new_session()?;
        if let Some(store) = &self.output_store {
            store.clear();
        }
        self.clear_chat_prefix();
        publish_context();
        self.context_initialized.store(true, Ordering::SeqCst);
        self.disambiguation_epoch.fetch_add(1, Ordering::SeqCst);
        self.completed_exchange.write().take();
        self.current_plan.write().take();
        self.current_session_id.write().take();
        self.clear_session_images();
        self.end_root_turn();
        self.detach_pending();
        *self.actor_window.write() = ActorWindow::default();
        *self.iteration_count.write() = 0;
        self.tool_call_history.write().clear();
        self.todo_store().clear();
        self.tools.file_version_store().clear();
        if let Some(machine) = &self.state_machine {
            machine.reset();
        }
        if let (Some(manager), Some(initial)) = (&self.persona_manager, &self.initial_persona) {
            manager.restore(initial.as_ref().clone());
        }
        // Never expose a previous context-derived actor between replacement and the next turn.
        if self.actor_memory_config.as_ref().is_some_and(|config| {
            config.identification.method == ai_agents_facts::IdentificationMethod::FromContext
        }) {
            self.actor_id.write().take();
        }
        metadata.actor_id = self.actor_id();
        metadata.actors.extend(metadata.actor_id.iter().cloned());
        *self.session_metadata.write() = metadata;
        *current = next;
        Ok(())
    }
}
