//! Private reconstruction seams require an installed actual owner; ordinary session restore remains excluded during tasks.

use super::*;
use crate::autonomy::{TaskRestoreGenerations, TaskRuntimeCheckpoint};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

struct RestoreRuntimeGuard {
    // Owners retain response guards themselves; weak backreferences prevent cycles after an unpublished reconstruction fails.
    owner: std::sync::Weak<crate::autonomy::RunOwner>,
    slot: std::sync::Weak<parking_lot::RwLock<Option<Arc<crate::autonomy::RunOwner>>>>,
    control: Arc<RuntimeControlState>,
    state: Option<Arc<StateMachine>>,
    expected_state: Option<u64>,
    expected_control: u64,
    tools: Arc<ToolRegistry>,
    expected_tools: u64,
    reviewed: Option<Arc<AtomicBool>>,
}
impl std::fmt::Debug for RestoreRuntimeGuard {
    // Diagnostics expose the boundary kind, never runtime memory or host configuration.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RestoreRuntimeGuard")
    }
}
impl ai_agents_core::autonomy::TaskFinalAdmission for RestoreRuntimeGuard {
    // Fresh object/generation binding is validated at backend publication and every restored response admission.
    fn validate(&self) -> Result<()> {
        let owner = self
            .owner
            .upgrade()
            .ok_or(crate::autonomy::TaskRunStorageError::Owned)?;
        let slot = self
            .slot
            .upgrade()
            .ok_or(crate::autonomy::TaskRunStorageError::Owned)?;
        owner.check()?;
        if slot
            .read()
            .as_ref()
            .is_none_or(|current| !Arc::ptr_eq(current, &owner))
            || self.state.as_ref().map(|state| state.generation()) != self.expected_state
            || self.control.version.load(Ordering::SeqCst) != self.expected_control
            || self.tools.version() != self.expected_tools
            || self.control.emergency_deny.load(Ordering::SeqCst)
            || self
                .reviewed
                .as_ref()
                .is_some_and(|reviewed| !reviewed.load(Ordering::Acquire))
        {
            return Err(AgentError::Config(
                "restoration binding or fresh review is invalid".into(),
            ));
        }
        Ok(())
    }
}

impl RuntimeAgent {
    // Seals actual first-party construction handles before any task can capture the runtime for restoration.
    pub(crate) fn with_configured_task_source(
        mut self,
        mut source: Box<crate::autonomy::ConfiguredTaskSource>,
        route: Option<Arc<crate::orchestration::tools::RouteToAgentTool>>,
    ) -> Result<Self> {
        if source.process_commands {
            self.tools
                .set_command_runner(Arc::new(ai_agents_tools::ProcessCommandRunner));
        }
        if let Some(state) = source.state.take() {
            let reads = self.tools.file_version_store();
            let mut paths = std::collections::BTreeSet::new();
            for read in state.file_reads {
                if !paths.insert(read.path.clone()) {
                    return Err(AgentError::Config(
                        "duplicate restored file observation".into(),
                    ));
                }
                reads.record(read);
            }
        }
        let command_slot = self.tools.command_runner_slot();
        let command = command_slot.read().clone();
        let diagnostic_slot = self.tools.diagnostics_provider_slot();
        let diagnostic = diagnostic_slot.read().clone();
        let search_slot = self.tools.web_search_provider_slot();
        let search = search_slot.read().clone();
        let component_binding = source
            .component_state
            .as_ref()
            .map(|state| state.binding())
            .transpose()?;
        if let (Some(factory), Some(binding)) = (&source.components, &component_binding) {
            if factory.identity() != (binding.id.clone(), binding.contract_version) {
                return Err(AgentError::Config(
                    "installed component identity differs from factory".into(),
                ));
            }
            factory.validate(&source.prepared, binding)?;
        }
        self.configured_task_recipe = Some(Box::new(crate::autonomy::ConfiguredTaskRecipe {
            source,
            configuration: self.task_restore_configuration()?,
            providers: self.llm_registry.clone(),
            tools_version: self.tools.version(),
            route,
            services_match: Box::new(move || {
                Arc::ptr_eq(&command, &command_slot.read())
                    && Arc::ptr_eq(&diagnostic, &diagnostic_slot.read())
                    && Arc::ptr_eq(&search, &search_slot.read())
            }),
            component_binding: component_binding.map(|mut binding| {
                binding.state = Value::Null;
                binding
            }),
        }));
        Ok(self)
    }

    // Source recipes remain usable only while their actual configured implementations have not been replaced.
    pub(crate) fn configured_task_recipe(&self) -> Result<&crate::autonomy::ConfiguredTaskRecipe> {
        let recipe = self.configured_task_recipe.as_ref().ok_or_else(|| {
            AgentError::Config("runtime has no first-party construction recipe".into())
        })?;
        if self.task_restore_configuration()? != recipe.configuration
            || self.tools.version() != recipe.tools_version
            || !self.llm_registry.same_bindings(&recipe.providers)
            || !(recipe.services_match)()
        {
            return Err(AgentError::Config(
                "configured runtime implementations changed".into(),
            ));
        }
        let current = recipe
            .source
            .component_state
            .as_ref()
            .map(|state| state.binding())
            .transpose()?;
        if current.as_ref().map(|binding| {
            (
                &binding.id,
                binding.contract_version,
                &binding.configuration,
            )
        }) != recipe.component_binding.as_ref().map(|binding| {
            (
                &binding.id,
                binding.contract_version,
                &binding.configuration,
            )
        }) {
            return Err(AgentError::Config(
                "component implementation configuration changed".into(),
            ));
        }
        Ok(recipe)
    }

    // Captured file observations still pass ordinary read-before-write checks against the actual filesystem after restoration.
    pub(crate) fn configured_task_state(&self) -> Result<crate::autonomy::ConfiguredTaskState> {
        let recipe = self.configured_task_recipe()?;
        Ok(crate::autonomy::ConfiguredTaskState {
            route_position: recipe
                .route
                .as_ref()
                .map(|route| route.round_robin_position()),
            file_reads: self.tools.file_version_store().snapshot(),
            components: recipe
                .source
                .component_state
                .as_ref()
                .map(|state| state.binding())
                .transpose()?,
        })
    }

    /// Reports configured first-party restoration plumbing, not checkpoint readiness or permission to resume a task.
    pub fn has_configured_task_restoration(&self) -> bool {
        self.configured_task_recipe.is_some()
    }

    /// Process-local generations are captured only to validate and translate cursor bindings, never copied into new counters.
    pub(crate) fn task_restore_generations(&self) -> TaskRestoreGenerations {
        let safety = self.runtime_safety_snapshot();
        TaskRestoreGenerations {
            state: self
                .state_machine
                .as_ref()
                .map(|machine| machine.generation()),
            control: safety.version,
            policy: safety.tool_security.policy_version(),
            tools: self.tools.version(),
            epoch: self.disambiguation_epoch.load(Ordering::SeqCst),
        }
    }

    /// Hashes framework-owned prepared behavior; opaque providers/tools/services additionally require the installed host binding contract.
    /// Only the digest is persisted, not raw policy configuration or credentials.
    /// A reviewed operation must not lose its prerequisite on restart, even when both tools still exist.
    pub(crate) fn task_restore_configuration(&self) -> Result<String> {
        let safety = self.runtime_safety_snapshot();
        let providers: BTreeMap<_, _> = self
            .llm_registry
            .aliases()
            .into_iter()
            .map(|alias| {
                let provider = self.llm_registry.get(&alias)?;
                Ok((alias, provider.provider_name().to_string()))
            })
            .collect::<Result<_>>()?;
        let mut value = serde_json::json!({
            "prompt": self.base_system_prompt, "iterations":self.max_iterations,
            "context_tokens":self.max_context_tokens, "skills":self.skills,
            "states":self.state_machine.as_ref().map(|machine| machine.config()),
            "reasoning":self.reasoning_config, "reflection":self.reflection_config,
            "recovery":self.recovery_manager.config(), "runtime":self.runtime_config,
            "parallel_tools":self.parallel_tools,"streaming":self.streaming,
            "grant":self.declared_tool_ids,"tools":self.validation_capabilities().tools,
            "policy":safety.tool_security.config(),"scope":safety.tool_scope_override,
            "providers":providers,"process":self.process_processor.as_ref().map(|processor| processor.config()),
            "hitl":self.hitl_engine.as_ref().map(|engine| engine.config()),
            "disambiguation":self.disambiguation_manager.as_ref().map(|manager| manager.config()),
            "actor_memory":self.actor_memory_config,"facts":self.facts_config,
        });
        let choices = &self.autonomy_extensions().reviewed_choices;
        if !choices.is_empty() {
            let bindings: BTreeMap<_, _> = choices
                .iter()
                .map(|(id, rule)| (id, &rule.question))
                .collect();
            value["reviewed_choices"] = serde_json::to_value(bindings)?;
        }
        // Instruction declarations participate only when opted in; the restore host still binds the actual live source.
        let instruction_sources = self.context_manager.instruction_source_bindings();
        if !instruction_sources.is_empty() {
            self.context_manager.validate_task_instruction_bindings()?;
            value["instruction_sources"] = serde_json::to_value(instruction_sources)?;
        }
        if let Some(manager) = &self.relationship_manager {
            value["relationships"] = serde_json::to_value(manager.config())?;
        }
        // The legacy configured policy keeps its old digest; source-aware semantics must not alias a different prepared runtime.
        if self.tool_output_policy().enabled {
            value["tool_output"] = serde_json::to_value(self.tool_output_policy())?;
        }
        if self.fact_interval != 1 {
            value["fact_interval"] = self.fact_interval.into();
        }
        if self.task_iteration_policy != crate::spec::TaskIterationPolicy::configured() {
            value["task_iteration_policy"] = serde_json::to_value(&self.task_iteration_policy)?;
        }
        Ok(format!("{:x}", Sha256::digest(serde_json::to_vec(&value)?)))
    }

    /// A safe source capture excludes root admission and public host mutation while recording one authoritative current image.
    pub(crate) async fn capture_task_reconstruction(
        &self,
        continuation: crate::autonomy::TaskContinuation,
        expected: Option<&Arc<crate::autonomy::RunOwner>>,
    ) -> Result<(TaskRuntimeCheckpoint, Value, TaskRestoreGenerations)> {
        let _gate = self.root_turn_gate.lock().await;
        let _mutations = self.autonomy_mutations.try_write().map_err(|_| {
            AgentError::Config("source reconstruction capture has an active host operation".into())
        })?;
        let current = self.autonomy_owner.read().clone();
        if current.as_ref().map(Arc::as_ptr) != expected.map(Arc::as_ptr) {
            return Err(AgentError::Config(
                "source runtime belongs to another owner".into(),
            ));
        }
        if let Some(owner) = expected {
            owner.check()?;
        }
        let generations = self.task_restore_generations();
        let snapshot = self.save_state_full().await?;
        let native_exchanges = inspect_native_history(&snapshot.memory.messages)?
            .exchanges()
            .iter()
            .map(|exchange| crate::autonomy::TaskNativeExchange {
                exchange_id: exchange.state().exchange_id().to_owned(),
                call_ids: exchange.call_ids().to_vec(),
            })
            .collect();
        let runtime = TaskRuntimeCheckpoint {
            snapshot,
            native_exchanges,
            continuation,
        };
        runtime.validate()?;
        let session = self.task_restore_session().await?;
        if self.task_restore_generations() != generations {
            return Err(AgentError::Config(
                "runtime changed during restore capture".into(),
            ));
        }
        Ok((runtime, session, generations))
    }

    /// Session and local bookkeeping are exact restoration state, not conversation replay or semantic callbacks.
    /// Actor caches and extraction progress survive a prepared safe pause without repeating completed maintenance.
    pub(crate) async fn task_restore_session(&self) -> Result<Value> {
        let manager = match &self.disambiguation_manager {
            Some(manager) => manager.pending_checkpoint().await?,
            None => None,
        };
        let mut value = serde_json::json!({
            "id":*self.current_session_id.read(), "metadata":*self.session_metadata.read(),
            "actor":*self.actor_id.read(), "initialized":self.context_initialized.load(Ordering::SeqCst),
            "pending_skill":*self.pending_skill_id.read(),"plan":*self.current_plan.read(),
            "manager":manager,
            "mutations":self.observation_mutations.load(Ordering::SeqCst),
        });
        if self.facts_config.is_some()
            || self.actor_memory_config.is_some()
            || self.relationship_manager.is_some()
        {
            self.checkpoint_personal_input(&mut value)?;
            value["actor_facts"] = serde_json::to_value(&*self.actor_facts_cache.read())?;
            let window = self.actor_window.read();
            value["extraction_count"] = serde_json::to_value(*window.count.read())?;
            if window.bounded {
                value["extraction_window"] = serde_json::to_value((&window.owner, window.first))?;
            }
        }
        Ok(value)
    }

    /// Captures the prepared provider registry as an actual host binding, not a deserialized alias map.
    pub(crate) fn task_restore_providers(&self) -> Arc<LLMRegistry> {
        self.llm_registry.clone()
    }

    /// Resolves the current actual tool and provider registry without exposing private permits to serialized data.
    pub(crate) fn task_restore_tool(&self, name: &str) -> Result<Arc<dyn ai_agents_core::Tool>> {
        self.tools
            .get(name)
            .ok_or_else(|| AgentError::Config("restored tool is not installed".into()))
    }

    /// A successful reconstruction claim may reserve only a fresh unowned staged runtime, never adopt an abandoned or foreign slot.
    pub(crate) async fn reserve_reconstructed_owner(
        &self,
        run_id: String,
        actor: Option<String>,
    ) -> Result<Arc<crate::autonomy::RunOwner>> {
        let admission = self.acquire_root_turn().await?;
        let _mutations = self
            .autonomy_mutations
            .try_write()
            .map_err(|_| AgentError::Config("restoration target has active mutation".into()))?;
        if self.autonomy_owner.read().is_some() {
            return Err(AgentError::Config(
                "restoration target is already owned".into(),
            ));
        }
        let owner = crate::autonomy::RunOwner::new(run_id, self.root_turn_gate.clone(), actor)?;
        self.completed_exchange.write().take();
        owner.telemetry.register(self.observability());
        *self.autonomy_owner.write() = Some(owner.clone());
        drop(admission);
        Ok(owner)
    }

    /// Unstarted staged nodes have no admitted effects; after publication they retain registration pins rather than fabricated task membership.
    /// Slot release and membership retirement share the node gate, so a new owner cannot interleave between them.
    pub(crate) fn release_reconstruction_temporary(
        &self,
        owner: &Arc<crate::autonomy::RunOwner>,
        participants: &crate::autonomy::Participants,
    ) -> Result<()> {
        let _gate = self
            .root_turn_gate
            .try_lock()
            .map_err(|_| AgentError::Config("unstarted restoration target is busy".into()))?;
        let mut current = self.autonomy_owner.write();
        if current
            .as_ref()
            .is_none_or(|active| !Arc::ptr_eq(active, owner))
        {
            return Err(crate::autonomy::TaskRunStorageError::Owned.into());
        }
        *current = None;
        drop(current);
        participants.retire_reconstructed_member(owner)
    }

    /// A reconstructed runtime is reserved before component mutation; this does not bypass ordinary public restore guards.
    /// Native suspended history is installed exactly and later validated by the existing continuation drivers.
    pub(crate) async fn apply_task_reconstruction(
        &self,
        owner: &Arc<crate::autonomy::RunOwner>,
        runtime: &TaskRuntimeCheckpoint,
        session: &Value,
    ) -> Result<()> {
        runtime.validate()?;
        if runtime.snapshot.agent_id != self.info.id {
            return Err(AgentError::Config(
                "restored runtime identity differs".into(),
            ));
        }
        let _gate = self.root_turn_gate.lock().await;
        let _mutations = self.autonomy_mutations.try_write().map_err(|_| {
            AgentError::Config("staged reconstruction target has an active host operation".into())
        })?;
        owner.check()?;
        if self
            .autonomy_owner
            .read()
            .as_ref()
            .is_none_or(|active| !Arc::ptr_eq(active, owner))
        {
            return Err(AgentError::Config(
                "task reconstruction lacks actual owner".into(),
            ));
        }
        self.validate_incomplete_memory_restore(&runtime.snapshot.memory)?;
        self.memory.restore(runtime.snapshot.memory.clone()).await?;
        if let (Some(machine), Some(state)) = (&self.state_machine, &runtime.snapshot.state_machine)
            && !state.current_state.is_empty()
        {
            machine.restore(state.clone())?;
        }
        self.context_manager
            .restore(runtime.snapshot.context.clone());
        if let (Some(value), Some(manager)) = (&runtime.snapshot.persona, &self.persona_manager) {
            manager.restore_from_value(value.clone())?;
        }
        if let (Some(value), Some(manager)) =
            (&runtime.snapshot.relationships, &self.relationship_manager)
        {
            manager.restore_from_value(value.clone())?;
        }
        *self.current_session_id.write() = serde_json::from_value(session["id"].clone())?;
        *self.session_metadata.write() = serde_json::from_value(session["metadata"].clone())?;
        *self.actor_id.write() = serde_json::from_value(session["actor"].clone())?;
        if let Some(facts) = session.get("actor_facts") {
            *self.actor_facts_cache.write() = serde_json::from_value(facts.clone())?;
        }
        self.restore_personal_input(session, &owner.run_id, owner.actor_id.as_deref())?;
        // Only an acknowledged checkpoint can restore the bounded input span; old counters carry no actor proof.
        if let Some(count) = session.get("extraction_count") {
            let (owner, first) = if let Some(span) = session.get("extraction_window") {
                serde_json::from_value(span.clone())?
            } else {
                (self.actor_id(), None)
            };
            *self.actor_window.write() = ActorWindow {
                span: uuid::Uuid::new_v4(),
                owner,
                first,
                bounded: true,
                count: Arc::new(RwLock::new(serde_json::from_value(count.clone())?)),
            };
        }
        *self.pending_skill_id.write() = serde_json::from_value(session["pending_skill"].clone())?;
        *self.current_plan.write() = serde_json::from_value(session["plan"].clone())?;
        self.context_initialized.store(
            session["initialized"].as_bool().unwrap_or(false),
            Ordering::SeqCst,
        );
        self.observation_mutations.store(
            session["mutations"]
                .as_u64()
                .ok_or_else(|| AgentError::Config("missing mutation lineage".into()))?,
            Ordering::SeqCst,
        );
        *self.active_native_exchanges.write() = runtime
            .native_exchanges
            .iter()
            .map(|exchange| ActiveNativeExchange {
                exchange_id: exchange.exchange_id.clone(),
                call_ids: exchange.call_ids.clone(),
            })
            .collect();
        if !session["manager"].is_null() {
            let manager = self.disambiguation_manager.as_ref().ok_or_else(|| {
                AgentError::Config("restored clarification manager is absent".into())
            })?;
            let mut pending = session["manager"].clone();
            pending["origin_state_generation"] = serde_json::to_value(
                self.state_machine
                    .as_ref()
                    .map(|machine| machine.generation()),
            )?;
            manager.restore_pending_checkpoint(pending).await?;
        }
        Ok(())
    }

    /// Reconstructs a fresh generation guard over the actual installed runtime; optional review gates still require explicit host approval.
    /// The guard cannot keep its containing owner or owner slot alive; dropped authority denies admission instead of leaking a self-cycle.
    pub(crate) fn task_reconstruction_guard(
        &self,
        owner: Arc<crate::autonomy::RunOwner>,
        reviewed: Option<Arc<AtomicBool>>,
    ) -> Arc<dyn ai_agents_core::autonomy::TaskFinalAdmission> {
        Arc::new(RestoreRuntimeGuard {
            owner: Arc::downgrade(&owner),
            slot: Arc::downgrade(&self.autonomy_owner),
            control: self.runtime_control.clone(),
            state: self.state_machine.clone(),
            expected_state: self.state_machine.as_ref().map(|state| state.generation()),
            expected_control: self.runtime_control.version.load(Ordering::SeqCst),
            tools: self.tools.clone(),
            expected_tools: self.tools.version(),
            reviewed,
        })
    }

    /// Recreates only the live context for an already suspended message; ordinary reauthorization still checks policy, locks and final admission.
    /// Raw policy/custom settings come from current host configuration rather than persisted credentials.
    pub(crate) fn reconstruct_message_context(
        &self,
        value: &Value,
    ) -> Result<ToolExecutionContext> {
        macro_rules! field {
            ($name:ident) => {
                serde_json::from_value(value[stringify!($name)].clone())?
            };
        }
        let canonical_id: String = field!(canonical_id);
        let safety = self.runtime_safety_snapshot();
        let policy_snapshot = safety.tool_security.policy_snapshot(&canonical_id);
        let custom_config = safety.tool_security.custom_config(&canonical_id);
        Ok(ToolExecutionContext {
            requested_name: field!(requested_name),
            canonical_id,
            display_name: field!(display_name),
            provider_id: field!(provider_id),
            registry_version: self.tools.version(),
            policy_version: safety.tool_security.policy_version(),
            runtime_control_version: safety.version,
            call_id: field!(call_id),
            source: field!(source),
            actor: field!(actor),
            cancellation: ToolCancellationToken::new(
                self.runtime_control.emergency_deny.clone(),
                Some("runtime control cancellation".into()),
            ),
            started_at: field!(started_at),
            deadline: field!(deadline),
            permission: field!(permission),
            approval: field!(approval),
            classification: field!(classification),
            safety: field!(safety),
            limits: field!(limits),
            policy_snapshot,
            custom_config,
            // Persisted footprint data is audit-only; current shared admission must derive a fresh live binding.
            admitted_write_footprint: None,
        })
    }

    /// Restores quiescent membership without claiming a live invocation or producing a new accounting reservation.
    pub(crate) fn install_reconstructed_owner(
        &self,
        owner: Arc<crate::autonomy::RunOwner>,
        participants: &crate::autonomy::Participants,
    ) -> Result<()> {
        if self
            .autonomy_owner
            .read()
            .as_ref()
            .is_none_or(|active| !Arc::ptr_eq(active, &owner))
        {
            return Err(AgentError::Config("reconstructed owner changed".into()));
        }
        participants.restore_member(owner, self.autonomy_owner.clone())
    }

    /// Exact lookup of retained owner state allows capture to distinguish actual members from unstarted pinned targets.
    pub(crate) fn captured_task_owner(&self) -> Option<Arc<crate::autonomy::RunOwner>> {
        self.autonomy_owner.read().clone()
    }
}

#[cfg(test)]
mod instruction_reconstruction_tests {
    use super::*;
    use ai_agents_context::{ContextManager, ContextProvider, ContextSource};
    use ai_agents_llm::mock::MockLLMProvider;

    struct SafeProvider;
    #[async_trait::async_trait]
    impl ContextProvider for SafeProvider {
        async fn get(&self, _: &str, _: &Value) -> Result<Value> {
            Ok(Value::String("rules".into()))
        }
        fn task_instruction_safe(&self) -> bool {
            true
        }
    }

    #[test]
    fn reconstruction_digest_binds_instruction_declarations_and_requires_live_task_provider() {
        let provider = Arc::new(MockLLMProvider::new("same-provider"));
        let baseline = crate::AgentBuilder::new()
            .system_prompt("same")
            .llm(provider.clone())
            .build()
            .unwrap();
        let manager = Arc::new(ContextManager::new(
            std::collections::HashMap::from([(
                "rules".into(),
                ContextSource::Instructions {
                    name: "host".into(),
                },
            )]),
            "test".into(),
            "1".into(),
        ));
        let staged = crate::AgentBuilder::new()
            .system_prompt("same")
            .llm(provider)
            .context_manager(manager.clone())
            .build()
            .unwrap();
        assert!(staged.task_restore_configuration().is_err());
        manager.register_provider("host", Arc::new(SafeProvider));
        assert_ne!(
            baseline.task_restore_configuration().unwrap(),
            staged.task_restore_configuration().unwrap()
        );
    }
}
