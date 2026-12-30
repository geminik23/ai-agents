//! Agent registry for tracking and messaging spawned agents.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use tracing::{debug, info, warn};

use crate::runtime::{current_runtime_gate_identity_stack, scope_runtime_gate_identity_stack};
use crate::spec::AgentSpec;
use crate::{Agent, RuntimeAgent, TurnActorContext};
use ai_agents_core::{AgentError, AgentResponse, Result};
use ai_agents_observability::{current_observation_context, with_observation_context};

use super::spawner::SpawnedAgent;

#[path = "task_broadcast.rs"]
mod task_broadcast;

/// Summary information for a registered agent, returned by `list()`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpawnedAgentInfo {
    pub id: String,
    pub name: String,
    pub spawned_at: DateTime<Utc>,
}

/// Tracks spawned agents and provides inter-agent messaging.
pub struct AgentRegistry {
    agents: Arc<RwLock<HashMap<String, Arc<SpawnedAgent>>>>,
    hooks: Option<Arc<dyn RegistryHooks>>,
    /// When true, `send()` prefixes messages with `[From {sender}]: `.
    send_with_context: bool,
    task_pins: Arc<Mutex<HashMap<String, usize>>>,
}

// The topology and capacity have already committed when the first asynchronous hook is polled.
pub(crate) struct RegistryChange {
    removed: Vec<Arc<SpawnedAgent>>,
    added_hooks: Vec<(String, AgentSpec)>,
    hooks: Option<Arc<dyn RegistryHooks>>,
}

impl RegistryChange {
    // A cancelled notification cannot roll back a published topology or resurrect a retired participant.
    pub(crate) async fn notify(self) {
        for agent in self.removed {
            info!(agent_id = %agent.id, "Agent removed during topology restore");
            if let Some(ref hooks) = self.hooks {
                hooks.on_agent_removed(&agent.id).await;
            }
        }
        for (id, spec) in self.added_hooks {
            info!(agent_id = %id, "Agent registered during topology restore");
            if let Some(ref hooks) = self.hooks {
                hooks.on_agent_spawned(&id, &spec).await;
            }
        }
    }
}

/// A live catalogue reservation pins one actual registered instance, including before its first turn is admitted.
pub(crate) struct PinnedTaskAgent {
    pub(crate) agent: Arc<RuntimeAgent>,
    agents: Arc<RwLock<HashMap<String, Arc<SpawnedAgent>>>>,
    pins: Arc<Mutex<HashMap<String, usize>>>,
    id: String,
}

impl PinnedTaskAgent {
    /// Source-only coordinates describe the actual captured registry; they cannot mint a new pin after reconstruction.
    pub(crate) fn reconstruction_target(&self) -> (usize, String, Arc<RuntimeAgent>) {
        (
            Arc::as_ptr(&self.agents) as usize,
            self.id.clone(),
            self.agent.clone(),
        )
    }

    /// The registry read guard spans final participant enrollment, preventing removal between validation and owner installation.
    pub(crate) fn with_binding<T>(
        &self,
        action: impl FnOnce(&Arc<RuntimeAgent>) -> Result<T>,
    ) -> Result<T> {
        let agents = self.agents.read();
        let actual = agents
            .get(&self.id)
            .ok_or_else(|| AgentError::Config("task registry target disappeared".into()))?;
        if !Arc::ptr_eq(&actual.agent, &self.agent) {
            return Err(AgentError::Config(
                "task registry implementation changed".into(),
            ));
        }
        action(&actual.agent)
    }
}

impl Drop for PinnedTaskAgent {
    /// Each guard retires only its own reservation; another run's pin cannot be released by stale cleanup.
    fn drop(&mut self) {
        let mut pins = self.pins.lock();
        if let Some(count) = pins.get_mut(&self.id) {
            *count -= 1;
            if *count == 0 {
                pins.remove(&self.id);
            }
        }
    }
}

impl AgentRegistry {
    pub fn new() -> Self {
        Self {
            agents: Arc::new(RwLock::new(HashMap::new())),
            hooks: None,
            send_with_context: true,
            task_pins: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Computes only coordination/hook writes; child invocations still require their own shared-ledger admission.
    /// The registry holds an immutable actual hook handle, so this binding cannot be replaced between quote and callback.
    pub(crate) fn declared_write_footprint(
        &self,
        operation: &str,
        args: &serde_json::Value,
        ctx: &ai_agents_core::ToolExecutionContext,
        max_targets: usize,
    ) -> Result<Option<ai_agents_core::autonomy::ToolWriteFootprint>> {
        if let Some(hooks) = &self.hooks {
            hooks.declared_write_footprint(operation, args, ctx, max_targets)
        } else {
            Ok(Some(ai_agents_core::autonomy::ToolWriteFootprint::empty(
                format!("framework.registry.{operation}.v1"),
            )))
        }
    }

    /// Attach lifecycle hooks to the registry.
    pub fn with_hooks(mut self, hooks: Arc<dyn RegistryHooks>) -> Self {
        self.hooks = Some(hooks);
        self
    }

    /// Configure whether `send()` injects sender identity into messages.
    pub fn with_send_context(mut self, enabled: bool) -> Self {
        self.send_with_context = enabled;
        self
    }

    /// Register a spawned agent. Returns error if the ID already exists.
    pub async fn register(&self, agent: SpawnedAgent) -> Result<()> {
        self.register_batch(vec![agent]).await
    }

    /// Register all spawned agents atomically after checking every ID under one lock.
    pub async fn register_batch(&self, batch: Vec<SpawnedAgent>) -> Result<()> {
        let hook_entries = {
            let mut agents = self.agents.write();
            let mut batch_ids = HashSet::with_capacity(batch.len());

            for agent in &batch {
                if !batch_ids.insert(agent.id.clone()) {
                    return Err(AgentError::Config(format!(
                        "Duplicate agent ID in registration batch: {}",
                        agent.id
                    )));
                }
                if agents.contains_key(&agent.id) {
                    return Err(AgentError::Config(format!(
                        "Agent already registered: {}",
                        agent.id
                    )));
                }
            }

            let hook_entries: Vec<(String, AgentSpec)> = batch
                .iter()
                .map(|agent| (agent.id.clone(), agent.spec.clone()))
                .collect();
            for agent in batch {
                agents.insert(agent.id.clone(), Arc::new(agent));
            }
            hook_entries
        };

        for (id, spec) in hook_entries {
            info!(agent_id = %id, "Agent registered in registry");
            if let Some(ref hooks) = self.hooks {
                hooks.on_agent_spawned(&id, &spec).await;
            }
        }
        Ok(())
    }

    // The registry-only fixtures exercise the same commit and notification boundaries as a full restore.
    #[cfg(test)]
    pub(crate) async fn reconcile(
        &self,
        target_ids: &HashSet<String>,
        additions: Vec<SpawnedAgent>,
    ) -> Result<()> {
        self.commit_restore(
            &self.reconstruction_entries(),
            target_ids,
            additions,
            || Ok(()),
        )?
        .notify()
        .await;
        Ok(())
    }

    // A saved identifier cannot authorize writing a different instance with the same name.
    fn check_restore_entries(
        agents: &HashMap<String, Arc<SpawnedAgent>>,
        expected: &[Arc<SpawnedAgent>],
    ) -> Result<()> {
        if expected.len() != agents.len()
            || expected.iter().any(|entry| {
                agents
                    .get(&entry.id)
                    .is_none_or(|actual| !Arc::ptr_eq(actual, entry))
            })
        {
            return Err(AgentError::Config(
                "session registry changed during restore".into(),
            ));
        }
        Ok(())
    }

    // Reject any known binding change before entering a custom store, then check again at the final swap.
    pub(crate) fn check_restore_bindings(&self, expected: &[Arc<SpawnedAgent>]) -> Result<()> {
        Self::check_restore_entries(&self.agents.read(), expected)
    }

    // Verify the actual entries under the final write lock, including replacement under an unchanged ID.
    // Publish only after validation, then notify observers outside the registry and session locks.
    pub(crate) fn commit_restore(
        &self,
        expected: &[Arc<SpawnedAgent>],
        target_ids: &HashSet<String>,
        additions: Vec<SpawnedAgent>,
        publish: impl FnOnce() -> Result<()>,
    ) -> Result<RegistryChange> {
        let (removed, added_hooks) = {
            let mut agents = self.agents.write();
            Self::check_restore_entries(&agents, expected)?;
            let mut addition_ids = HashSet::with_capacity(additions.len());
            for addition in &additions {
                if !target_ids.contains(&addition.id) {
                    return Err(AgentError::Config(format!(
                        "Restored agent is absent from target topology: {}",
                        addition.id
                    )));
                }
                if !addition_ids.insert(addition.id.clone()) || agents.contains_key(&addition.id) {
                    return Err(AgentError::Config(format!(
                        "Agent already registered during topology restore: {}",
                        addition.id
                    )));
                }
            }
            for id in target_ids {
                if !agents.contains_key(id) && !addition_ids.contains(id) {
                    return Err(AgentError::Config(format!(
                        "Target topology has no retained or staged agent: {}",
                        id
                    )));
                }
            }

            let retirement_candidates = agents
                .iter()
                .filter(|(id, _)| !target_ids.contains(*id))
                .map(|(_, agent)| agent.clone())
                .collect::<Vec<_>>();
            let _retirements = retirement_candidates
                .iter()
                .map(|agent| agent.agent.try_registry_retirement())
                .collect::<Result<Vec<_>>>()?;
            let pins = self.task_pins.lock();
            if agents.iter().any(|(id, agent)| {
                !target_ids.contains(id)
                    && (pins.get(id).is_some_and(|count| *count != 0)
                        || agent.agent.has_task_owner())
            }) {
                return Err(AgentError::Config(
                    "task-reserved topology cannot be removed".into(),
                ));
            }
            drop(pins);
            // Build the complete replacement map before swapping it so validation failures preserve the prior topology.
            let mut next = agents.clone();
            let removed_ids = next
                .keys()
                .filter(|id| !target_ids.contains(*id))
                .cloned()
                .collect::<Vec<_>>();
            let removed = removed_ids
                .into_iter()
                .filter_map(|id| next.remove(&id))
                .collect::<Vec<_>>();
            let added_hooks = additions
                .iter()
                .map(|agent| (agent.id.clone(), agent.spec.clone()))
                .collect::<Vec<_>>();
            for addition in additions {
                next.insert(addition.id.clone(), Arc::new(addition));
            }
            publish()?;
            *agents = next;
            (removed, added_hooks)
        };

        for agent in &removed {
            agent.release_capacity();
        }
        Ok(RegistryChange {
            removed,
            added_hooks,
            hooks: self.hooks.clone(),
        })
    }

    /// Capture the actual implementation under the registry lock; labels alone cannot establish a task catalogue binding.
    pub(crate) fn pin_task_target(
        &self,
        id: &str,
        runtime_id: &str,
    ) -> Result<Arc<PinnedTaskAgent>> {
        let agents = self.agents.read();
        let actual = agents
            .get(id)
            .ok_or_else(|| AgentError::Config(format!("task target not registered: {id}")))?;
        if actual.agent.info().id != runtime_id {
            return Err(AgentError::Config("task target identity changed".into()));
        }
        let mut pins = self.task_pins.lock();
        let count = pins.entry(id.into()).or_default();
        *count = count
            .checked_add(1)
            .ok_or_else(|| AgentError::Config("task catalogue reservation overflow".into()))?;
        Ok(Arc::new(PinnedTaskAgent {
            agent: actual.agent.clone(),
            agents: self.agents.clone(),
            pins: self.task_pins.clone(),
            id: id.into(),
        }))
    }

    /// Blocking SDK consumers retain the exact registered object across preparation and root-gate waits under an inherited task.
    /// This registration guard grants no invocation authority; the child still passes its own final admission.
    pub(crate) fn capture_task_target(
        &self,
        id: &str,
        target: &Arc<RuntimeAgent>,
    ) -> Result<Option<Arc<PinnedTaskAgent>>> {
        if crate::autonomy::current_execution().is_none() {
            return Ok(None);
        }
        let pinned = self.pin_task_target(id, &target.info().id)?;
        if !Arc::ptr_eq(&pinned.agent, target) {
            return Err(AgentError::Config(
                "task target changed before capture".into(),
            ));
        }
        Ok(Some(pinned))
    }

    /// Pins available catalogue entries for a blocking SDK composition before hooks or auxiliary calls can yield.
    /// The original algorithm still validates missing targets when used; this guard adds no new selection or execution authority.
    pub(crate) fn capture_task_catalogue<'a>(
        &self,
        ids: impl IntoIterator<Item = &'a str>,
    ) -> Result<Vec<Arc<PinnedTaskAgent>>> {
        if crate::autonomy::current_execution().is_none() {
            return Ok(Vec::new());
        }
        ids.into_iter()
            .filter_map(|id| {
                self.get(id)
                    .map(|agent| self.capture_task_target(id, &agent))
            })
            .collect::<Result<Vec<_>>>()
            .map(|pins| pins.into_iter().flatten().collect())
    }

    /// Sender formatting is part of future message semantics and must survive reconstruction unchanged.
    pub(crate) fn reconstruction_send_context(&self) -> bool {
        self.send_with_context
    }

    /// Source identity is used only to match actual registry handles within one capture.
    pub(crate) fn reconstruction_identity(&self) -> usize {
        Arc::as_ptr(&self.agents) as usize
    }

    /// Complete source membership includes unstarted and generated entries, not only already invoked child operations.
    pub(crate) fn reconstruction_entries(&self) -> Vec<Arc<SpawnedAgent>> {
        let mut entries: Vec<_> = self.agents.read().values().cloned().collect();
        entries.sort_by(|left, right| left.id.cmp(&right.id));
        entries
    }

    /// Publishes a completely validated empty staging registry without replaying registration hooks.
    /// This internal method does not replace entries, remove foreign owners or grant child invocation authority.
    pub(crate) fn reconstruct_entries(&self, entries: Vec<SpawnedAgent>) -> Result<()> {
        let mut agents = self.agents.write();
        if !agents.is_empty() || !self.task_pins.lock().is_empty() {
            return Err(AgentError::Config(
                "reconstruction registry is not empty".into(),
            ));
        }
        let mut names = HashSet::new();
        if entries.iter().any(|entry| !names.insert(entry.id.clone())) {
            return Err(AgentError::Config(
                "duplicate restored registry entry".into(),
            ));
        }
        for entry in entries {
            agents.insert(entry.id.clone(), Arc::new(entry));
        }
        Ok(())
    }

    /// Clone an Arc handle to a registered agent's RuntimeAgent.
    pub fn get(&self, id: &str) -> Option<Arc<RuntimeAgent>> {
        let agents = self.agents.read();
        agents.get(id).map(|sa| Arc::clone(&sa.agent))
    }

    /// Get the full SpawnedAgent metadata (agent + spec + timestamp).
    pub fn get_spawned(&self, id: &str) -> Option<Arc<SpawnedAgent>> {
        let agents = self.agents.read();
        agents.get(id).cloned()
    }

    /// List metadata for all registered agents.
    pub fn list(&self) -> Vec<SpawnedAgentInfo> {
        let agents = self.agents.read();
        agents
            .values()
            .map(|sa| SpawnedAgentInfo {
                id: sa.id.clone(),
                name: sa.spec.name.clone(),
                spawned_at: sa.spawned_at,
            })
            .collect()
    }

    /// Serializes hierarchy children from prepared runtime definitions without modifying their retained specs.
    pub(crate) fn persistence_entries(
        &self,
    ) -> ai_agents_core::Result<Vec<ai_agents_core::SpawnedAgentEntry>> {
        let agents = self.agents.read();
        let mut entries = Vec::with_capacity(agents.len());
        for child in agents.values() {
            if child.spec.llm.router_roles().is_none()
                && child.agent.llm_registry().router_roles().is_none()
            {
                match crate::spec::PreparedAgentSpec::new(
                    child.spec.clone(),
                    child.agent.task_iteration_policy().clone(),
                )
                .with_image_policy(child.agent.image_policy())
                .with_output_policy(child.agent.tool_output_policy())?
                .with_fact_interval(child.agent.fact_interval())?
                .with_compaction_policy(child.agent.compaction_policy())?
                .to_persistence_yaml()
                {
                    Ok(spec_yaml) => entries.push(ai_agents_core::SpawnedAgentEntry {
                        id: child.id.clone(),
                        name: child.spec.name.clone(),
                        spec_yaml,
                    }),
                    Err(error) => {
                        warn!(agent_id = %child.id, error = %error, "Failed to serialize agent spec")
                    }
                }
            } else {
                let spec = child.agent.prepared_persistence_spec(&child.spec)?;
                let spec_yaml = crate::spec::PreparedAgentSpec::new(
                    spec,
                    child.agent.task_iteration_policy().clone(),
                )
                .with_image_policy(child.agent.image_policy())
                .with_output_policy(child.agent.tool_output_policy())?
                .with_fact_interval(child.agent.fact_interval())?
                .with_compaction_policy(child.agent.compaction_policy())?
                .to_persistence_yaml()?;
                entries.push(ai_agents_core::SpawnedAgentEntry {
                    id: child.id.clone(),
                    name: child.spec.name.clone(),
                    spec_yaml,
                });
            }
        }
        Ok(entries)
    }

    /// List original registered specs for introspection; authoritative session save uses prepared declarations.
    pub fn list_with_specs(&self) -> Vec<ai_agents_core::SpawnedAgentEntry> {
        let agents = self.agents.read();
        agents
            .values()
            .filter_map(|sa| {
                let spec_yaml = match serde_yaml::to_string(&sa.spec) {
                    Ok(y) => y,
                    Err(e) => {
                        warn!(agent_id = %sa.id, error = %e, "Failed to serialize agent spec");
                        return None;
                    }
                };
                Some(ai_agents_core::SpawnedAgentEntry {
                    id: sa.id.clone(),
                    name: sa.spec.name.clone(),
                    spec_yaml,
                })
            })
            .collect()
    }

    /// Removes an unreserved agent; task catalogue pins and live runtime owners preserve entries until acknowledged cleanup.
    pub async fn remove(&self, id: &str) -> Option<Arc<SpawnedAgent>> {
        let removed = {
            let mut agents = self.agents.write();
            let target = agents.get(id)?.clone();
            let _retirement = target.agent.try_registry_retirement().ok()?;
            if self
                .task_pins
                .lock()
                .get(id)
                .is_some_and(|count| *count != 0)
            {
                return None;
            }
            agents.remove(id)
        };
        if let Some(agent) = removed.as_ref() {
            // Registry removal is the ownership boundary for an active slot. The reservation also releases on drop, so external Arc handles cannot double-decrement it.
            agent.release_capacity();
            info!(agent_id = %id, "Agent removed from registry");
            if let Some(ref hooks) = self.hooks {
                hooks.on_agent_removed(id).await;
            }
        } else {
            debug!(agent_id = %id, "Attempted to remove non-existent agent");
        }
        removed
    }

    /// Sends one message and retains its ordinary call frame while a hosted automatic recipient is paused.
    pub async fn send(&self, from: &str, to: &str, message: &str) -> Result<AgentResponse> {
        crate::autonomy::automatic::scope_composing(self.send_inner(from, to, message, None)).await
    }

    /// Sends with actor context while preserving the same retained automatic-child delivery contract.
    pub async fn send_with_actor_context(
        &self,
        from: &str,
        to: &str,
        message: &str,
        actor_context: TurnActorContext,
    ) -> Result<AgentResponse> {
        crate::autonomy::automatic::scope_composing(self.send_inner(
            from,
            to,
            message,
            Some(actor_context),
        ))
        .await
    }

    /// Captures framework-owned parent and child bindings and the selected failure policy before the sender callback; resume never reissues delivery.
    /// Erasure separates optional dependency-wait construction from nested model/tool polling stacks.
    pub(crate) fn send_task_message<'a>(
        self: &'a Arc<Self>,
        from: &'a str,
        to: &'a str,
        message: &'a str,
        actor: TurnActorContext,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<AgentResponse>> + Send + 'a>>
    {
        Box::pin(async move {
            let Some(invocation) = crate::autonomy::message::take_message() else {
                return self.send_with_actor_context(from, to, message, actor).await;
            };
            let execution = crate::autonomy::current_execution()
                .ok_or(crate::autonomy::TaskRunStorageError::InvalidCheckpoint)?;
            let message_admission = execution.message_admission.lock().await;
            execution.check_message_slot(&invocation.frame)?;
            let target = self
                .get(to)
                .ok_or_else(|| AgentError::Other(format!("Target agent not found: {to}")))?;

            target.preflight_standalone_autonomy()?;
            target.reject_task_ancestor()?;
            let mut frame = *invocation.frame;
            frame.required = crate::autonomy::child_required();
            let input = if self.send_with_context {
                format!("[From {from}]: {message}")
            } else {
                message.into()
            };
            frame.delegate_id = to.into();
            frame.delegate_runtime_id = target.info().id;
            frame.delegate_input = input.clone();
            frame.actor = actor.clone();
            let mut state: crate::autonomy::message::MessageState =
                serde_json::from_value(frame.cursor.clone())?;
            state.child_actor = Some(actor.clone());
            state.waiting_for = execution.message_dependency(&frame)?;
            let deferred = state.waiting_for.is_some();
            frame.cursor = serde_json::to_value(state)?;
            frame.children = vec![crate::autonomy::composition::CompositionChild {
                registry_id: to.into(),
                runtime_id: frame.delegate_runtime_id.clone(),
                operation: frame.child_operation.clone(),
            }];
            Box::pin(execution.retain_delegate_frame(frame.clone(), self.clone())).await?;
            execution.targets.bind_tool(&frame.id, invocation.tool)?;
            let captured = execution.targets.resolve(&frame.child_operation)?;
            if !Arc::ptr_eq(&target, &captured) {
                return Err(AgentError::Config(
                    "message target implementation changed before dispatch".into(),
                ));
            }
            drop(message_admission);
            if let Some(hooks) = &self.hooks {
                hooks.on_message_sent(from, to, message).await;
            }
            // The parent implementation ran once; another incoming operation waits without touching the parked target history.
            if deferred && execution.wait_message_dependency(&frame).await? {
                return Err(AgentError::TaskSuspended(frame.id));
            }
            crate::autonomy::composition::scope_message_composition(
                frame.runtime_id.clone(),
                frame.id.clone(),
                Box::pin(crate::autonomy::scope_child_invocation(
                    frame.child_operation,
                    target.info().id,
                    Box::pin(target.chat_with_actor_context(&input, actor)),
                )),
            )
            .await
        })
    }

    /// Saves an already selected route and failure policy before child dispatch; resuming does not repeat selection or messaging hooks.
    /// Erasure keeps optional dependency waits out of nested selected-route polling frames.
    pub(crate) fn route_task_message<'a>(
        self: &'a Arc<Self>,
        to: &'a str,
        input: &'a str,
        actor: Option<TurnActorContext>,
        reason: &'a str,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<AgentResponse>> + Send + 'a>>
    {
        Box::pin(async move {
            let Some(invocation) = crate::autonomy::message::take_message() else {
                let child = self
                    .get(to)
                    .ok_or_else(|| AgentError::Other(format!("Routed agent not found: {to}")))?;
                let _target_pin = self.capture_task_target(to, &child)?;
                return if let Some(actor) = actor {
                    child.chat_with_actor_context(input, actor).await
                } else {
                    child.chat(input).await
                };
            };
            let execution = crate::autonomy::current_execution()
                .ok_or(crate::autonomy::TaskRunStorageError::InvalidCheckpoint)?;
            let message_admission = execution.message_admission.lock().await;
            execution.check_message_slot(&invocation.frame)?;
            let child = self
                .get(to)
                .ok_or_else(|| AgentError::Other(format!("Routed agent not found: {to}")))?;
            child.preflight_standalone_autonomy()?;
            child.reject_task_ancestor()?;
            let mut frame = invocation.frame;
            frame.required = crate::autonomy::child_required();
            frame.delegate_id = to.into();
            frame.delegate_runtime_id = child.info().id;
            frame.delegate_input = input.into();
            frame.children = vec![crate::autonomy::composition::CompositionChild {
                registry_id: to.into(),
                runtime_id: frame.delegate_runtime_id.clone(),
                operation: frame.child_operation.clone(),
            }];
            let mut state: crate::autonomy::message::MessageState =
                serde_json::from_value(frame.cursor.clone())?;
            state.response = crate::autonomy::message::MessageResponse::Route {
                reason: reason.into(),
            };
            state.child_actor = actor.clone();
            state.waiting_for = execution.message_dependency(&frame)?;
            let deferred = state.waiting_for.is_some();
            frame.cursor = serde_json::to_value(state)?;
            Box::pin(execution.retain_delegate_frame((*frame).clone(), self.clone())).await?;
            execution.targets.bind_tool(&frame.id, invocation.tool)?;
            let captured = execution.targets.resolve(&frame.child_operation)?;
            if !Arc::ptr_eq(&captured, &child) {
                return Err(AgentError::Config("route target binding changed".into()));
            }
            drop(message_admission);
            // Completed route selection remains bound while a prior incoming operation owns the target history.
            if deferred && execution.wait_message_dependency(&frame).await? {
                return Err(AgentError::TaskSuspended(frame.id));
            }
            crate::autonomy::composition::scope_message_composition(
                frame.runtime_id,
                frame.id,
                Box::pin(crate::autonomy::scope_child_invocation(
                    frame.child_operation,
                    child.info().id,
                    Box::pin(async {
                        if let Some(actor) = actor {
                            child.chat_with_actor_context(input, actor).await
                        } else {
                            child.chat(input).await
                        }
                    }),
                )),
            )
            .await
        })
    }

    /// Task-scoped blocking messages pin membership before sender hooks, while ordinary messaging keeps its snapshot semantics.
    async fn send_inner(
        &self,
        from: &str,
        to: &str,
        message: &str,
        actor_context: Option<TurnActorContext>,
    ) -> Result<AgentResponse> {
        let target = {
            // The read lock is held only long enough to clone the target Arc, then released before the async `chat()` call.
            let agents = self.agents.read();
            agents.get(to).map(|sa| Arc::clone(&sa.agent))
        };
        let target =
            target.ok_or_else(|| AgentError::Other(format!("Target agent not found: {}", to)))?;

        let _target_pin = self.capture_task_target(to, &target)?;
        if let Some(ref hooks) = self.hooks {
            hooks.on_message_sent(from, to, message).await;
        }

        let formatted = if self.send_with_context {
            format!("[From {}]: {}", from, message)
        } else {
            message.to_string()
        };

        debug!(from = %from, to = %to, has_actor_context = actor_context.is_some(), "Sending inter-agent message");
        if let Some(context) = actor_context {
            target.chat_with_actor_context(&formatted, context).await
        } else {
            target.chat(&formatted).await
        }
    }

    /// Broadcast a message to all agents except the sender.
    ///
    /// Clones all target Arcs under a single brief read lock, then drives all `chat()` calls concurrently after releasing the lock.
    pub async fn broadcast(
        &self,
        from: &str,
        message: &str,
    ) -> Vec<(String, Result<AgentResponse>)> {
        self.broadcast_inner(from, message, None).await
    }

    /// Broadcast a message with structured actor context for actor-scoped memory.
    pub async fn broadcast_with_actor_context(
        &self,
        from: &str,
        message: &str,
        actor_context: TurnActorContext,
    ) -> Vec<(String, Result<AgentResponse>)> {
        self.broadcast_inner(from, message, Some(actor_context))
            .await
    }

    /// Captures ancestry, shared admission, original invocation restrictions and mutation tracking before spawning recipients.
    /// Losing task-locals at a broadcast boundary must not turn an optional nested dependency into a global required-child stop.
    /// Each task-scoped recipient retains its actual registration until its invocation returns, including while its root gate is busy.
    async fn broadcast_inner(
        &self,
        from: &str,
        message: &str,
        actor_context: Option<TurnActorContext>,
    ) -> Vec<(String, Result<AgentResponse>)> {
        let mut targets: Vec<(String, Arc<RuntimeAgent>)> = {
            let agents = self.agents.read();
            agents
                .iter()
                .filter(|(id, _)| id.as_str() != from)
                .map(|(id, sa)| (id.clone(), Arc::clone(&sa.agent)))
                .collect()
        };

        if targets.is_empty() {
            return Vec::new();
        }
        targets.sort_by(|left, right| left.0.cmp(&right.0));

        let formatted = if self.send_with_context {
            format!("[From {}]: {}", from, message)
        } else {
            message.to_string()
        };

        debug!(
            from = %from,
            target_count = targets.len(),
            has_actor_context = actor_context.is_some(),
            "Broadcasting message"
        );

        let mut handles = Vec::with_capacity(targets.len());
        let observation_context = current_observation_context();
        let gate_identity_stack = current_runtime_gate_identity_stack();
        let required = crate::autonomy::child_required();
        for (id, agent) in targets {
            let msg = formatted.clone();
            let context = actor_context.clone();
            let observation_context = observation_context.clone();
            let gate_identity_stack = Arc::clone(&gate_identity_stack);
            let execution = crate::autonomy::current_execution();
            let invocation = crate::autonomy::invocation::InvocationScope::capture();
            let target_pin = self.capture_task_target(&id, &agent);
            handles.push(tokio::spawn(Box::pin(async move {
                crate::autonomy::scope_child_requirement(
                    required,
                    crate::autonomy::scope_inherited_execution(
                        execution,
                        invocation,
                        Box::pin(scope_runtime_gate_identity_stack(
                            &gate_identity_stack,
                            async move {
                                let _target_pin = match target_pin {
                                    Ok(pin) => pin,
                                    Err(error) => return (id, Err(error)),
                                };
                                // The worker explicitly retains the ordinary composing role across spawn; this grants no task authority.
                                let run = crate::autonomy::automatic::scope_composing(async move {
                                    if let Some(context) = context {
                                        agent.chat_with_actor_context(&msg, context).await
                                    } else {
                                        agent.chat(&msg).await
                                    }
                                });
                                let result = if let Some(context) = observation_context {
                                    with_observation_context(context, run).await
                                } else {
                                    run.await
                                };
                                (id, result)
                            },
                        )),
                    ),
                )
                .await
            })));
        }

        let mut results = Vec::new();
        for handle in handles {
            match handle.await {
                Ok((id, res)) => results.push((id, res)),
                Err(e) => {
                    warn!(error = %e, "Broadcast task panicked");
                }
            }
        }
        results
    }

    /// Number of currently registered agents.
    pub fn count(&self) -> usize {
        self.agents.read().len()
    }

    /// Returns true if the registry contains an agent with this ID.
    pub fn contains(&self, id: &str) -> bool {
        self.agents.read().contains_key(id)
    }
}

impl Default for AgentRegistry {
    fn default() -> Self {
        Self::new()
    }
}

// Debug impl avoids printing agent internals.
impl std::fmt::Debug for AgentRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let count = self.agents.read().len();
        f.debug_struct("AgentRegistry")
            .field("agent_count", &count)
            .field("send_with_context", &self.send_with_context)
            .field("has_hooks", &self.hooks.is_some())
            .finish()
    }
}

/// Optional lifecycle hooks for registry events.
#[async_trait]
pub trait RegistryHooks: Send + Sync {
    /// Declares the complete logical write set for this operation's callback tail; unsupported is conservative by default.
    /// This capability does not authorize child work, provider calls or hidden detached execution.
    fn declared_write_footprint(
        &self,
        _operation: &str,
        _args: &serde_json::Value,
        _ctx: &ai_agents_core::ToolExecutionContext,
        _max_targets: usize,
    ) -> Result<Option<ai_agents_core::autonomy::ToolWriteFootprint>> {
        Ok(None)
    }
    /// Called after an agent is successfully registered.
    async fn on_agent_spawned(&self, _id: &str, _spec: &AgentSpec) {}

    /// Called after an agent is removed from the registry.
    async fn on_agent_removed(&self, _id: &str) {}

    /// Called before a message is delivered via `send()`.
    async fn on_message_sent(&self, _from: &str, _to: &str, _message: &str) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AgentBuilder;
    use ai_agents_core::{
        ChatMessage, FinishReason, LLMChunk, LLMConfig, LLMError, LLMFeature, LLMProvider,
        LLMResponse,
    };
    use ai_agents_hooks::AgentHooks;
    use ai_agents_llm::LLMRegistry;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::sync::{Mutex, Weak};

    struct EchoProvider;

    /// Stores normalized broadcast outcomes without retaining response internals in the test hook.
    type RecordedBroadcastResults = Vec<(String, std::result::Result<String, String>)>;

    /// Broadcasts from a response hook and records each spawned recipient result.
    struct BroadcastResponseHooks {
        registry: Weak<AgentRegistry>,
        invoked: AtomicBool,
        results: Mutex<Option<RecordedBroadcastResults>>,
    }

    /// Calls a configured runtime from a response hook and records its root admission result.
    struct ReentrantResponseHooks {
        target: Mutex<Option<Weak<RuntimeAgent>>>,
        invoked: AtomicBool,
        result: Mutex<Option<std::result::Result<String, String>>>,
    }

    #[async_trait]
    impl LLMProvider for EchoProvider {
        async fn complete(
            &self,
            messages: &[ChatMessage],
            _config: Option<&LLMConfig>,
        ) -> std::result::Result<LLMResponse, LLMError> {
            let last = messages
                .last()
                .map(|m| m.content.clone())
                .unwrap_or_default();
            Ok(LLMResponse::new(
                format!("Echo: {}", last),
                FinishReason::Stop,
            ))
        }

        async fn complete_stream(
            &self,
            _messages: &[ChatMessage],
            _config: Option<&LLMConfig>,
        ) -> std::result::Result<
            Box<dyn futures::Stream<Item = std::result::Result<LLMChunk, LLMError>> + Unpin + Send>,
            LLMError,
        > {
            Err(LLMError::Other("not implemented".into()))
        }

        fn provider_name(&self) -> &str {
            "echo"
        }

        fn supports(&self, _feature: LLMFeature) -> bool {
            false
        }
    }

    #[async_trait]
    impl AgentHooks for BroadcastResponseHooks {
        /// Enters the real broadcast spawn path once without retaining registry state across the await.
        async fn on_response(&self, _response: &AgentResponse) {
            if self.invoked.swap(true, Ordering::SeqCst) {
                return;
            }
            let Some(registry) = self.registry.upgrade() else {
                *self.results.lock().unwrap() = Some(vec![(
                    "registry".to_string(),
                    Err("broadcast registry is unavailable".to_string()),
                )]);
                return;
            };
            let results = registry
                .broadcast("runtime-a", "nested broadcast response hook call")
                .await
                .into_iter()
                .map(|(id, result)| {
                    (
                        id,
                        result
                            .map(|response| response.content)
                            .map_err(|error| error.to_string()),
                    )
                })
                .collect();
            *self.results.lock().unwrap() = Some(results);
        }
    }

    #[async_trait]
    impl AgentHooks for ReentrantResponseHooks {
        /// Attempts one nested root call without retaining the target mutex across the await.
        async fn on_response(&self, _response: &AgentResponse) {
            if self.invoked.swap(true, Ordering::SeqCst) {
                return;
            }
            let target = self.target.lock().unwrap().as_ref().and_then(Weak::upgrade);
            let result = if let Some(target) = target {
                target
                    .chat("nested broadcast cycle call")
                    .await
                    .map(|response| response.content)
                    .map_err(|error| error.to_string())
            } else {
                Err("broadcast cycle target is unavailable".to_string())
            };
            *self.result.lock().unwrap() = Some(result);
        }
    }

    fn make_test_agent(name: &str) -> RuntimeAgent {
        let mut registry = LLMRegistry::new();
        registry.register("default", Arc::new(EchoProvider));

        AgentBuilder::new()
            .system_prompt(format!("You are {}.", name))
            .llm_registry(registry)
            .build()
            .unwrap()
    }

    fn make_spawned(id: &str) -> SpawnedAgent {
        let agent = make_test_agent(id);
        SpawnedAgent::untracked(
            id.to_string(),
            agent,
            AgentSpec {
                name: id.to_string(),
                ..AgentSpec::default()
            },
        )
    }

    #[tokio::test]
    async fn test_register_and_get() {
        let registry = AgentRegistry::new();
        registry.register(make_spawned("agent_a")).await.unwrap();

        assert!(registry.get("agent_a").is_some());
        assert!(registry.get("agent_b").is_none());
        assert_eq!(registry.count(), 1);
    }

    #[tokio::test]
    async fn test_duplicate_register() {
        let registry = AgentRegistry::new();
        registry.register(make_spawned("dup")).await.unwrap();
        let result = registry.register(make_spawned("dup")).await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_register_batch_inserts_all_agents() {
        let registry = AgentRegistry::new();
        registry
            .register_batch(vec![make_spawned("a"), make_spawned("b")])
            .await
            .unwrap();

        assert!(registry.contains("a"));
        assert!(registry.contains("b"));
        assert_eq!(registry.count(), 2);
    }

    #[tokio::test]
    async fn test_register_batch_rejects_duplicate_ids_without_inserting() {
        let registry = AgentRegistry::new();
        let result = registry
            .register_batch(vec![make_spawned("dup"), make_spawned("dup")])
            .await;

        assert!(result.is_err());
        assert!(!registry.contains("dup"));
        assert_eq!(registry.count(), 0);
    }

    #[tokio::test]
    async fn test_register_batch_rejects_existing_collision_without_inserting() {
        let registry = AgentRegistry::new();
        registry.register(make_spawned("existing")).await.unwrap();

        let result = registry
            .register_batch(vec![make_spawned("new"), make_spawned("existing")])
            .await;

        assert!(result.is_err());
        assert!(!registry.contains("new"));
        assert_eq!(registry.count(), 1);
    }

    // Matching labels cannot authorize publication against a replacement registered after preparation.
    #[tokio::test]
    async fn restore_rejects_a_reused_id_and_protects_live_turns() {
        let registry = AgentRegistry::new();
        registry.register(make_spawned("a")).await.unwrap();
        let original = registry.reconstruction_entries();
        let live = registry.get("a").unwrap();
        let stream = live.chat_stream_events("hold").await.unwrap();
        assert!(registry.reconcile(&HashSet::new(), vec![]).await.is_err());
        assert!(registry.remove("a").await.is_none());
        drop(stream);
        assert!(registry.remove("a").await.is_some());
        registry.register(make_spawned("a")).await.unwrap();
        let replacement = registry.get("a").unwrap();
        assert!(!Arc::ptr_eq(&live, &replacement));
        assert!(registry.check_restore_bindings(&original).is_err());
        let result =
            registry.commit_restore(&original, &HashSet::from(["a".into()]), vec![], || {
                panic!("changed binding reached publication")
            });
        assert!(result.is_err());
        assert!(Arc::ptr_eq(&replacement, &registry.get("a").unwrap()));
    }

    #[tokio::test]
    async fn reconcile_commits_additions_retained_agents_and_removals_together() {
        let registry = AgentRegistry::new();
        registry
            .register_batch(vec![make_spawned("a"), make_spawned("b")])
            .await
            .unwrap();
        let retained = registry.get("b").unwrap();

        registry
            .reconcile(
                &HashSet::from(["b".to_string(), "c".to_string()]),
                vec![make_spawned("c")],
            )
            .await
            .unwrap();

        assert!(!registry.contains("a"));
        assert!(Arc::ptr_eq(&registry.get("b").unwrap(), &retained));
        assert!(registry.contains("c"));
        assert_eq!(registry.count(), 2);

        registry
            .reconcile(&HashSet::new(), Vec::new())
            .await
            .unwrap();
        assert_eq!(registry.count(), 0);
    }

    #[tokio::test]
    async fn reconcile_validation_failure_preserves_prior_topology() {
        let registry = AgentRegistry::new();
        registry
            .register_batch(vec![make_spawned("a"), make_spawned("b")])
            .await
            .unwrap();
        let before_a = registry.get("a").unwrap();
        let before_b = registry.get("b").unwrap();

        let result = registry
            .reconcile(
                &HashSet::from(["a".to_string(), "missing".to_string()]),
                Vec::new(),
            )
            .await;

        assert!(result.is_err());
        assert!(Arc::ptr_eq(&registry.get("a").unwrap(), &before_a));
        assert!(Arc::ptr_eq(&registry.get("b").unwrap(), &before_b));
        assert_eq!(registry.count(), 2);
    }

    #[tokio::test]
    async fn test_list_and_remove() {
        let registry = AgentRegistry::new();
        registry.register(make_spawned("a")).await.unwrap();
        registry.register(make_spawned("b")).await.unwrap();

        assert_eq!(registry.list().len(), 2);

        let removed = registry.remove("a").await;
        assert!(removed.is_some());
        assert_eq!(registry.count(), 1);
        assert!(registry.get("a").is_none());
    }

    #[tokio::test]
    async fn test_send_agent_message() {
        let registry = AgentRegistry::new();
        registry.register(make_spawned("sender")).await.unwrap();
        registry.register(make_spawned("receiver")).await.unwrap();

        let response = registry.send("sender", "receiver", "hello").await.unwrap();
        assert!(response.content.contains("hello"));
    }

    #[tokio::test]
    async fn test_send_to_missing() {
        let registry = AgentRegistry::new();
        registry.register(make_spawned("sender")).await.unwrap();

        let result = registry.send("sender", "nobody", "hello").await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_broadcast() {
        let registry = AgentRegistry::new();
        registry
            .register(make_spawned("broadcaster"))
            .await
            .unwrap();
        registry.register(make_spawned("listener_1")).await.unwrap();
        registry.register(make_spawned("listener_2")).await.unwrap();

        let results = registry.broadcast("broadcaster", "hey everyone").await;
        // Should have 2 results (excluding broadcaster)
        assert_eq!(results.len(), 2);
        for (_, res) in &results {
            assert!(res.is_ok());
        }
    }

    /// Confirms broadcast propagates root ancestry so an A to B to A cycle fails before waiting on A.
    #[tokio::test]
    async fn broadcast_propagates_root_gate_ancestry() {
        let registry = Arc::new(AgentRegistry::new());
        let hooks_a = Arc::new(BroadcastResponseHooks {
            registry: Arc::downgrade(&registry),
            invoked: AtomicBool::new(false),
            results: Mutex::new(None),
        });
        let hooks_b = Arc::new(ReentrantResponseHooks {
            target: Mutex::new(None),
            invoked: AtomicBool::new(false),
            result: Mutex::new(None),
        });
        let runtime_a = AgentBuilder::new()
            .system_prompt("Runtime A broadcasts to runtime B.")
            .llm(Arc::new(EchoProvider))
            .hooks(hooks_a.clone())
            .build()
            .unwrap();
        let runtime_b = AgentBuilder::new()
            .system_prompt("Runtime B attempts to re-enter runtime A.")
            .llm(Arc::new(EchoProvider))
            .hooks(hooks_b.clone())
            .build()
            .unwrap();
        registry
            .register(SpawnedAgent::untracked(
                "runtime-a".to_string(),
                runtime_a,
                AgentSpec {
                    name: "runtime-a".to_string(),
                    ..AgentSpec::default()
                },
            ))
            .await
            .unwrap();
        registry
            .register(SpawnedAgent::untracked(
                "runtime-b".to_string(),
                runtime_b,
                AgentSpec {
                    name: "runtime-b".to_string(),
                    ..AgentSpec::default()
                },
            ))
            .await
            .unwrap();
        let runtime_a = registry.get("runtime-a").unwrap();
        *hooks_b.target.lock().unwrap() = Some(Arc::downgrade(&runtime_a));

        let response = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            runtime_a.chat("outer broadcast request"),
        )
        .await
        .expect("broadcast cycle must fail without deadlocking")
        .unwrap();

        assert!(response.content.contains("outer broadcast request"));
        let broadcast_results = hooks_a
            .results
            .lock()
            .unwrap()
            .clone()
            .expect("runtime A hook must record broadcast completion");
        assert_eq!(broadcast_results.len(), 1);
        assert_eq!(broadcast_results[0].0, "runtime-b");
        assert!(
            broadcast_results[0]
                .1
                .as_ref()
                .is_ok_and(|content| content.contains("nested broadcast response hook call"))
        );
        let cycle_result = hooks_b
            .result
            .lock()
            .unwrap()
            .clone()
            .expect("runtime B hook must record runtime A reentry");
        assert!(
            cycle_result
                .expect_err("runtime A accepted a repeated broadcast gate identity")
                .contains("reentrant root turn ownership")
        );
    }

    #[tokio::test]
    async fn test_batch_hooks_run_only_after_successful_commit() {
        struct CommitObservingHooks {
            registry: Mutex<Option<Weak<AgentRegistry>>>,
            spawned: AtomicU32,
            observed_full_batch: AtomicBool,
        }

        #[async_trait]
        impl RegistryHooks for CommitObservingHooks {
            async fn on_agent_spawned(&self, _id: &str, _spec: &AgentSpec) {
                self.spawned.fetch_add(1, Ordering::Relaxed);
                let registry = self
                    .registry
                    .lock()
                    .unwrap()
                    .as_ref()
                    .unwrap()
                    .upgrade()
                    .unwrap();
                if registry.contains("a") && registry.contains("b") {
                    self.observed_full_batch.store(true, Ordering::Relaxed);
                }
            }
        }

        let hooks = Arc::new(CommitObservingHooks {
            registry: Mutex::new(None),
            spawned: AtomicU32::new(0),
            observed_full_batch: AtomicBool::new(false),
        });
        let registry = Arc::new(AgentRegistry::new().with_hooks(hooks.clone()));
        *hooks.registry.lock().unwrap() = Some(Arc::downgrade(&registry));

        assert!(
            registry
                .register_batch(vec![make_spawned("dup"), make_spawned("dup")])
                .await
                .is_err()
        );
        assert_eq!(hooks.spawned.load(Ordering::Relaxed), 0);

        registry
            .register_batch(vec![make_spawned("a"), make_spawned("b")])
            .await
            .unwrap();
        assert_eq!(registry.count(), 2);
        assert_eq!(hooks.spawned.load(Ordering::Relaxed), 2);
        assert!(hooks.observed_full_batch.load(Ordering::Relaxed));
    }

    #[tokio::test]
    async fn test_hooks() {
        struct CountingHooks {
            spawned: AtomicU32,
            removed: AtomicU32,
            sent: AtomicU32,
        }

        #[async_trait]
        impl RegistryHooks for CountingHooks {
            async fn on_agent_spawned(&self, _id: &str, _spec: &AgentSpec) {
                self.spawned.fetch_add(1, Ordering::Relaxed);
            }
            async fn on_agent_removed(&self, _id: &str) {
                self.removed.fetch_add(1, Ordering::Relaxed);
            }
            async fn on_message_sent(&self, _from: &str, _to: &str, _msg: &str) {
                self.sent.fetch_add(1, Ordering::Relaxed);
            }
        }

        let hooks = Arc::new(CountingHooks {
            spawned: AtomicU32::new(0),
            removed: AtomicU32::new(0),
            sent: AtomicU32::new(0),
        });

        let registry = AgentRegistry::new().with_hooks(hooks.clone());
        registry.register(make_spawned("h1")).await.unwrap();
        registry.register(make_spawned("h2")).await.unwrap();
        assert_eq!(hooks.spawned.load(Ordering::Relaxed), 2);

        registry.send("h1", "h2", "ping").await.unwrap();
        assert_eq!(hooks.sent.load(Ordering::Relaxed), 1);

        registry.remove("h1").await;
        assert_eq!(hooks.removed.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn test_contains() {
        let registry = AgentRegistry::new();
        assert!(!registry.contains("x"));
        registry.register(make_spawned("x")).await.unwrap();
        assert!(registry.contains("x"));
    }

    #[tokio::test]
    async fn test_send_without_context() {
        let registry = AgentRegistry::new().with_send_context(false);
        registry.register(make_spawned("a")).await.unwrap();
        registry.register(make_spawned("b")).await.unwrap();

        let response = registry.send("a", "b", "raw msg").await.unwrap();
        // Without context prefix, the message should be passed as-is
        assert!(response.content.contains("raw msg"));
        assert!(!response.content.contains("[From"));
    }
}
