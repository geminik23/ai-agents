//! Ordinary session replacement shares admission and one publication step across direct, named and full restore.
use super::*;
use crate::spawner::{AgentRegistry, SpawnedAgent};
use ai_agents_core::MemorySnapshot;

type Commit<'a> = Box<dyn FnOnce() + Send + 'a>;

// Async preparation may call a host that still holds raw context or state handles.
#[derive(PartialEq)]
struct Stamp {
    context: u64,
    state: Option<u64>,
    epoch: u64,
    conversation: u64,
    actor: Option<String>,
    images: Option<uuid::Uuid>,
}

// Hold the root and the snapshot barrier without retaining host mutation locks across callbacks.
pub(super) struct Reservation<'a> {
    agent: &'a RuntimeAgent,
    _root: tokio::sync::MutexGuard<'a, ()>,
    _exclusive: tokio::sync::RwLockWriteGuard<'a, ()>,
    stamp: Stamp,
    uncertain: bool,
}

// Only stores without a local commit need compensation. Live runtime fields stay intact until publication.
pub(super) struct Prepared<'a> {
    commit: Option<Commit<'a>>,
    candidate: Option<MemorySnapshot>,
    original: Option<MemorySnapshot>,
    attempted: bool,
    // Release any prepared store lock before reopening session status and snapshot reads.
    reservation: Reservation<'a>,
}

impl RuntimeAgent {
    // Snapshot reads are allowed during an owned task, but must not overlap session replacement.
    pub(super) fn session_read(&self) -> Result<tokio::sync::RwLockReadGuard<'_, ()>> {
        let access = self
            .session_access
            .try_read()
            .map_err(|_| AgentError::Persistence("session restore in progress".into()))?;
        if self.restoring.read().is_some() {
            return Err(AgentError::Persistence(
                "session restore unconfirmed; rebuild the runtime and isolate the affected memory"
                    .into(),
            ));
        }
        Ok(access)
    }

    // Capture mutable input identities separately from the conversation generation.
    fn restore_stamp(&self) -> Stamp {
        Stamp {
            context: self.context_manager.revision(),
            state: self.state_machine.as_ref().map(|m| m.generation()),
            epoch: self.disambiguation_epoch.load(Ordering::SeqCst),
            conversation: self.conversation.read().generation,
            actor: self.actor_id(),
            images: self.image_epoch(),
        }
    }

    // Fail fast on a concurrent turn, callback, transition, or task instead of recursively waiting on its gate.
    pub(super) fn reserve_session_restore(&self) -> Result<Reservation<'_>> {
        let root = self
            .root_turn_gate
            .try_lock()
            .map_err(|_| AgentError::Persistence("session busy".into()))?;
        let _mutations = self
            .autonomy_mutations
            .try_write()
            .map_err(|_| AgentError::Persistence("runtime mutation in progress".into()))?;
        self.check_autonomy_access()?;
        self.check_restore_idle()?;
        let exclusive = self
            .session_access
            .try_write()
            .map_err(|_| AgentError::Persistence("session snapshot in progress".into()))?;
        // A prepared store may hold its own write lock until commit. Capture its size before calling it.
        let stamp = self.restore_stamp();
        let committed = self.session_info();
        *self.restoring.write() = Some(committed);
        Ok(Reservation {
            agent: self,
            _root: root,
            _exclusive: exclusive,
            stamp,
            uncertain: false,
        })
    }

    // No serialized field can release another operation's reservation or confirm background completion.
    fn check_restore_idle(&self) -> Result<()> {
        if self.state_transition_reserved.load(Ordering::SeqCst) {
            return Err(AgentError::Other(
                "Cannot restore state while a state transition is in progress".into(),
            ));
        }
        if self.autonomy_owner.read().is_some()
            || self.background_maintenance.unfinished_count() != 0
        {
            return Err(AgentError::Persistence(
                "finish active session work before restoring".into(),
            ));
        }
        Ok(())
    }

    // A direct snapshot cannot establish a named storage binding. The host's retention override survives named loads.
    fn publish_restore(&self, name: Option<String>, stored: StoredSessionRestore) {
        self.disambiguation_epoch.fetch_add(1, Ordering::SeqCst);
        self.pending_skill_id.write().take();
        self.pending_automatic_input.write().take();
        self.completed_exchange.write().take();
        self.clear_session_images();
        self.clear_chat_prefix();
        self.active_native_exchanges.write().clear();
        self.detach_pending();
        *self.actor_window.write() = ActorWindow {
            bounded: true,
            ..Default::default()
        };
        self.context_manager.restore(stored.snapshot.context);
        if let Some(store) = &self.output_store {
            store.clear();
        }
        let mut conversation = self.conversation.write();
        *conversation = Conversation::new(conversation.generation.wrapping_add(1));
        if let Some(name) = name {
            *self.pending.write() = stored.pending;
            let mut metadata = stored.metadata.unwrap_or_default();
            if let Some((tags, ttl)) = self.metadata_override.read().as_ref() {
                metadata.tags.clone_from(tags);
                metadata.ttl_seconds = *ttl;
            }
            *self.actor_id.write() = metadata.actor_id.clone();
            *self.session_metadata.write() = metadata;
            *self.current_session_id.write() = Some(name.clone());
            conversation.storage_bound = true;
            self.apply_image_record(&name, stored.images);
        } else {
            self.current_session_id.write().take();
        }
    }
}

impl<'a> Reservation<'a> {
    // Decode all enabled components now. A missing or empty machine state retains its historical no-op semantics.
    pub(super) fn prepare(
        self,
        name: Option<&str>,
        mut stored: StoredSessionRestore,
    ) -> Result<Prepared<'a>> {
        let agent = self.agent;
        let snapshot = &mut stored.snapshot;
        agent.validate_incomplete_memory_restore(&snapshot.memory)?;
        let state = match (&agent.state_machine, snapshot.state_machine.take()) {
            (Some(machine), Some(value)) if !value.current_state.is_empty() => {
                Some(machine.prepare_restore(value)?)
            }
            _ => None,
        };
        let persona = match (&agent.persona_manager, snapshot.persona.take()) {
            (Some(manager), Some(value)) => Some((
                manager,
                ai_agents_persona::PersonaSnapshot::from_value(value)
                    .map_err(|_| AgentError::Persistence("invalid persona snapshot".into()))?,
            )),
            _ => None,
        };
        let relationships = match (&agent.relationship_manager, snapshot.relationships.take()) {
            (Some(manager), Some(value)) => Some((
                manager,
                ai_agents_relationships::RelationshipSnapshot::from_value(value)
                    .map_err(|_| AgentError::Persistence("invalid relationship snapshot".into()))?,
            )),
            _ => None,
        };
        let memory = agent
            .memory
            .prepare_session_restore(&snapshot.memory)
            .map_err(|error| {
                AgentError::MemoryError(format!(
                    "memory restore preparation failed ({})",
                    Prepared::fault(&error)
                ))
            })?;
        let candidate = memory
            .is_none()
            .then(|| std::mem::take(&mut snapshot.memory));
        snapshot.memory = MemorySnapshot::default();
        let name = name.map(str::to_owned);
        let commit = Box::new(move || {
            if let Some(commit) = memory {
                commit();
            }
            if let Some(commit) = state {
                commit();
            }
            if let Some((manager, value)) = persona {
                manager.restore(value);
            }
            if let Some((manager, value)) = relationships {
                manager.restore(value);
            }
            agent.publish_restore(name, stored);
        });
        Ok(Prepared {
            reservation: self,
            commit: Some(commit),
            candidate,
            original: None,
            attempted: false,
        })
    }
}

impl Drop for Reservation<'_> {
    // Cancellation skips ordinary error recovery. Never retain image consent on an unconfirmed replacement.
    fn drop(&mut self) {
        if self.uncertain {
            self.agent.clear_session_images();
        } else {
            self.agent.restoring.write().take();
        }
    }
}

// Retain actual registrations, not just names, through final topology comparison.
pub(super) struct Topology<'a> {
    pub registry: &'a AgentRegistry,
    pub expected: &'a [Arc<SpawnedAgent>],
    pub target: &'a HashSet<String>,
    pub additions: Vec<SpawnedAgent>,
}

impl Prepared<'_> {
    // Revalidate all participants before the first custom write and again at publication.
    fn check(&self) -> Result<()> {
        let agent = self.reservation.agent;
        agent.check_restore_idle()?;
        if agent.restore_stamp() != self.reservation.stamp {
            return Err(AgentError::Persistence(
                "session changed during restore preparation".into(),
            ));
        }
        Ok(())
    }

    // Admission failures must leave every local component untouched, including pending confirmations.
    fn publish(group: &mut [Self]) -> Result<usize> {
        let mut locks = Vec::with_capacity(group.len());
        let mut clears = Vec::new();
        for member in group.iter() {
            let agent = member.reservation.agent;
            let mutations = agent
                .autonomy_mutations
                .try_write()
                .map_err(|_| AgentError::Persistence("runtime mutation in progress".into()))?;
            let admission = agent
                .disambiguation_admission
                .try_write()
                .map_err(|_| AgentError::Persistence("session decision in progress".into()))?;
            member.check()?;
            if let Some(manager) = &agent.disambiguation_manager {
                clears.push(manager.prepare_session_clear()?);
            }
            locks.push((mutations, admission));
        }
        let invalidations = clears.into_iter().map(|clear| usize::from(clear())).sum();
        for member in group {
            member
                .commit
                .take()
                .expect("prepared session commits exactly once")();
        }
        Ok(invalidations)
    }

    // Backend payloads may contain the transcript. Preserve the failure category without formatting the payload.
    fn fault(error: &AgentError) -> &'static str {
        match error {
            AgentError::MemoryError(_) => "memory",
            AgentError::MemoryBudgetExceeded { .. } => "memory budget",
            AgentError::IoError(_) => "I/O",
            AgentError::Persistence(_) => "persistence",
            AgentError::Config(_) | AgentError::InvalidSpec(_) => "configuration",
            _ => "backend",
        }
    }

    // Acknowledgement alone cannot prove that a partially replaced transcript has been repaired.
    // Compare the complete serialized history, including provenance and incomplete native observations.
    async fn rollback(&mut self) -> std::result::Result<(), &'static str> {
        let memory = &self.reservation.agent.memory;
        let before = self
            .original
            .take()
            .expect("custom restore has a rollback snapshot");
        let expected = serde_json::to_vec(&before);
        memory.restore(before).await.map_err(|e| Self::fault(&e))?;
        let readback = memory.snapshot().await.map_err(|_| "readback failed")?;
        let expected = expected.map_err(|_| "unverifiable original")?;
        let actual = serde_json::to_vec(&readback).map_err(|_| "unverifiable readback")?;
        if actual != expected {
            return Err("readback mismatch");
        }
        Ok(())
    }

    // Try every attempted participant even after a failure. Keep the group unavailable unless all recover.
    async fn compensate(group: &mut [Self], original: AgentError) -> Result<()> {
        let mut failures = Vec::new();
        for member in group.iter_mut().rev().filter(|m| m.attempted) {
            if let Err(reason) = member.rollback().await {
                failures.push(reason);
            }
        }
        if !failures.is_empty() {
            return Err(AgentError::Persistence(format!(
                "session restore failed ({original}), memory rollback failed ({}), rebuild the runtime",
                failures.join(", ")
            )));
        }
        for member in group {
            member.reservation.uncertain = false;
        }
        Err(original)
    }

    // Prepare all fallible component inputs before writes and run the optional registry swap at the same commit point.
    // Registry notifications run after the session locks are released, even for retained children.
    pub(super) async fn apply(mut group: Vec<Self>, topology: Option<Topology<'_>>) -> Result<()> {
        for member in &mut group {
            if member.candidate.is_some() {
                member.original = Some(member.reservation.agent.memory.snapshot().await.map_err(
                    |_| {
                        AgentError::Persistence(
                            "cannot capture memory before session restore".into(),
                        )
                    },
                )?);
            }
        }
        for member in &group {
            member.check()?;
        }
        if let Some(topology) = &topology {
            topology
                .registry
                .check_restore_bindings(topology.expected)?;
        }
        // Cancellation cannot run async compensation. Keep the entire group protected until a known outcome.
        for member in &mut group {
            member.reservation.uncertain = true;
        }
        for member in &mut group {
            if let Some(snapshot) = member.candidate.take() {
                // A previous participant may have suspended in host code since the group check.
                if let Err(error) = member.check() {
                    return Self::compensate(&mut group, error).await;
                }
                member.attempted = true;
                if let Err(error) = member.reservation.agent.memory.restore(snapshot).await {
                    let reason = Self::fault(&error);
                    return Self::compensate(
                        &mut group,
                        AgentError::Persistence(format!("memory restore failed ({reason})")),
                    )
                    .await;
                }
            }
        }

        let topology_change = topology.is_some();
        let mut invalidations = 0;
        let mut publish = || {
            invalidations = Self::publish(&mut group)?;
            Ok(())
        };
        let result = match topology {
            Some(topology) => topology
                .registry
                .commit_restore(
                    topology.expected,
                    topology.target,
                    topology.additions,
                    publish,
                )
                .map(Some),
            None => publish().map(|()| None),
        };
        let notifications = match result {
            Ok(change) => change,
            Err(error) => {
                // A rejected final topology change keeps the catalog but invalidates earlier disclosure choices.
                if topology_change {
                    for member in &group {
                        member.reservation.agent.invalidate_restore_selections();
                    }
                }
                return Self::compensate(&mut group, error).await;
            }
        };
        for member in &mut group {
            member.reservation.uncertain = false;
        }
        drop(group);
        for _ in 0..invalidations {
            info!(
                confirmation_event = "invalidated",
                invalidation_reason = "state_restore",
                "Runtime invalidated pending confirmation"
            );
        }
        if let Some(notifications) = notifications {
            notifications.notify().await;
        }
        Ok(())
    }
}

// Exercise real compensation while the previous actor's counter continues to advance independently.
#[cfg(test)]
pub(super) struct FaultMemory {
    messages: RwLock<Vec<ChatMessage>>,
    failures: std::sync::atomic::AtomicUsize,
    pub(super) counter: Arc<RwLock<usize>>,
}

#[cfg(test)]
impl FaultMemory {
    // One failure permits a verified rollback and two failures leave the runtime unavailable.
    pub(super) fn new(failures: usize) -> Self {
        Self {
            messages: Default::default(),
            failures: failures.into(),
            counter: Arc::new(RwLock::new(4)),
        }
    }
}

#[cfg(test)]
#[async_trait]
impl ai_agents_core::Memory for FaultMemory {
    // Preserve the exact messages used for rollback verification.
    async fn add_message(&self, message: ChatMessage) -> Result<()> {
        self.messages.write().push(message);
        Ok(())
    }
    // Snapshot capture uses the same live history that the faulty restore mutates.
    async fn get_messages(&self, _: Option<usize>) -> Result<Vec<ChatMessage>> {
        Ok(self.messages.read().clone())
    }
    // Clearing the history never changes the fault schedule.
    async fn clear(&self) -> Result<()> {
        self.messages.write().clear();
        Ok(())
    }
    // The runtime must hide any partial replacement from its conversation status.
    fn len(&self) -> usize {
        self.messages.read().len()
    }
    // Report a failure only after the partial write and a concurrent counter update.
    async fn restore(&self, snapshot: MemorySnapshot) -> Result<()> {
        *self.messages.write() = snapshot.messages;
        if self
            .failures
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
            .is_ok()
        {
            *self.counter.write() = 2;
            return Err(AgentError::MemoryError("injected write failure".into()));
        }
        Ok(())
    }
}

#[cfg(test)]
impl ai_agents_memory::Memory for FaultMemory {}
