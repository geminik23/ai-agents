use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Arc;

use ai_agents_context::ContextManager;
use ai_agents_core::{AgentError, AgentStorage, LLMFeature, LLMProvider, Result, Tool};
use ai_agents_hitl::{ApprovalHandler, HITLEngine, RejectAllHandler};
use ai_agents_hooks::{AgentHooks, CompositeHooks};
use ai_agents_llm::providers::{ProviderType, UnifiedLLMProvider};
use ai_agents_llm::{LLMRegistry, LLMRole};
use ai_agents_memory::{
    CompactingMemory, InMemoryStore, LLMSummarizer, Memory, NoopSummarizer, Summarizer,
};
use ai_agents_observability::{
    ObservabilityConfig, ObservabilityHooks, ObservabilityManager, ObservedLLMProvider,
    ObservedTool,
};
use ai_agents_process::ProcessProcessor;
use ai_agents_reasoning::{ReasoningConfig, ReflectionConfig};
use ai_agents_recovery::{MessageFilter, RecoveryManager};
use ai_agents_relationships::{
    RelationshipEvaluator, RelationshipEvaluatorTrait, RelationshipManager,
};
use ai_agents_skills::{SkillDefinition, SkillLoader};
use ai_agents_state::{LLMTransitionEvaluator, StateMachine, TransitionEvaluator};
use ai_agents_template::{TemplateInheritance, TemplateLoader, TemplateRenderer};
use ai_agents_tools::mcp::view::MCPViewTool;
use ai_agents_tools::mcp::wrapper::MCPWrapperTool;
use ai_agents_tools::{ToolRegistry, ToolSecurityEngine, create_builtin_registry};

use super::AgentInfo;
use super::StreamingConfig;
use super::runtime::{RuntimeAgent, ToolResourceLocks};
use crate::spec::{AgentSpec, PreparedAgentSpec, PreparedPolicies, StorageConfig};

fn feature_overrides_from_config(config: &crate::spec::LLMConfig) -> HashMap<LLMFeature, bool> {
    let mut overrides = HashMap::new();
    if let Some(enabled) = config.function_calling {
        overrides.insert(LLMFeature::FunctionCalling, enabled);
    }
    if let Some(enabled) = config.vision {
        overrides.insert(LLMFeature::Vision, enabled);
    }
    if let Some(enabled) = config.json_mode {
        overrides.insert(LLMFeature::JsonMode, enabled);
    }
    overrides
}

// The registered handle may have replaced a YAML declaration or belong to a shared parent.
// An alias identifies the route, but cannot supply a missing model or authorize a price.
fn observe_provider(
    alias: &str,
    provider: Arc<dyn LLMProvider>,
    manager: Arc<ObservabilityManager>,
) -> Arc<dyn LLMProvider> {
    let name = provider.provider_name().to_owned();
    let model = provider.configured_model().unwrap_or_default().to_owned();
    Arc::new(ObservedLLMProvider::new(
        provider,
        manager,
        Some(alias.into()),
        name,
        model,
    ))
}

// Storage compaction can run outside a main request. Label its existing managed calls without wrapping providers twice.
struct ObservedStorageSummary(Arc<dyn Summarizer>);

#[async_trait::async_trait]
impl Summarizer for ObservedStorageSummary {
    // The underlying summarizer still owns admission for both models.
    fn supports_task_admission(&self) -> bool {
        self.0.supports_task_admission()
    }

    // Preserve the batch constraint of the installed memory backend.
    fn max_batch_size(&self) -> usize {
        self.0.max_batch_size()
    }

    // Attribute only the work the summarizer actually dispatches.
    async fn summarize(&self, messages: &[ai_agents_core::ChatMessage]) -> Result<String> {
        ai_agents_observability::with_observation_purpose(
            ai_agents_observability::ObservationPurpose::Summarization,
            self.0.summarize(messages),
        )
        .await
    }

    // A merge can use another model and another price. An empty merge generates no synthetic span.
    async fn merge_summaries(&self, summaries: &[String]) -> Result<String> {
        ai_agents_observability::with_observation_purpose(
            ai_agents_observability::ObservationPurpose::Other("summary_merge".into()),
            self.0.merge_summaries(summaries),
        )
        .await
    }
}

// Normalize raw host registries before any auxiliary consumer freezes a handle.
// The managed layer leaves providers that already own admission, including observed wrappers, intact.
pub(crate) fn managed_registry(registry: &LLMRegistry) -> LLMRegistry {
    registry.map_providers(|_, provider| ai_agents_llm::managed_provider(provider))
}

// Preserve routing and the original bindings when installing the one observation layer.
fn wrap_registry_with_observability(
    registry: LLMRegistry,
    manager: Arc<ObservabilityManager>,
) -> LLMRegistry {
    registry.map_providers(|alias, provider| observe_provider(alias, provider, manager.clone()))
}

// This unpublished configuration accompanies the finalized runtime so storage preparation cannot duplicate component construction.
struct PreparedTaskHosting {
    config: ai_agents_core::autonomy::AutonomyConfig,
    options: crate::autonomy::AutomaticTaskOptions,
    interaction_delivery: bool,
}

// The grant follows the installed provider, not a later registration under the same alias.
struct ImageGrant {
    alias: String,
    expected: Option<Arc<dyn LLMProvider>>,
    limits: crate::ImagePolicy,
}

pub struct AgentBuilder {
    // Fluent setup moves the builder through several async calls; keep its owned YAML spec in one allocation.
    spec: Option<Box<AgentSpec>>,
    llm: Option<Arc<dyn LLMProvider>>,
    llm_registry: Option<LLMRegistry>,
    memory: Option<Arc<dyn Memory>>,
    tools: Option<ToolRegistry>,
    tool_registration_error: Option<String>,
    skills: Vec<SkillDefinition>,
    skill_loader: Option<SkillLoader>,
    yaml_dir: Option<PathBuf>,
    system_prompt: Option<String>,
    tools_prompt: Option<String>,
    auto_tools_prompt: bool,
    max_iterations: Option<u32>,
    policies: PreparedPolicies,
    output_host: Option<Box<crate::OutputHost>>,
    image_binding: Option<Box<ImageGrant>>,
    max_context_tokens: Option<u32>,
    recovery_manager: Option<RecoveryManager>,
    tool_security: Option<ToolSecurityEngine>,
    process_processor: Option<ProcessProcessor>,
    message_filters: HashMap<String, Arc<dyn MessageFilter>>,
    context_manager: Option<Arc<ContextManager>>,
    state_machine: Option<Arc<StateMachine>>,
    transition_evaluator: Option<Arc<dyn TransitionEvaluator>>,
    hooks: Option<Arc<dyn AgentHooks>>,
    hitl_engine: Option<HITLEngine>,
    approval_handler: Option<Arc<dyn ApprovalHandler>>,
    storage_config: Option<StorageConfig>,
    storage: Option<Arc<dyn AgentStorage>>,
    reasoning: Option<ReasoningConfig>,
    reflection: Option<ReflectionConfig>,
    streaming: Option<StreamingConfig>,
    spawner: Option<Arc<crate::spawner::AgentSpawner>>,
    spawner_registry: Option<Arc<crate::spawner::AgentRegistry>>,
    persona_manager: Option<Arc<ai_agents_persona::PersonaManager>>,
    persona_templates: Option<Arc<ai_agents_persona::PersonaTemplateRegistry>>,
    observability_manager: Option<Arc<ObservabilityManager>>,
    resource_locks: Option<ToolResourceLocks>,
    llm_registry_observed: bool,
    skills_prepared: bool,
    routing_frozen: Option<LLMRegistry>,
    routing_dirty: bool,
    autonomy_extensions: Option<Arc<crate::autonomy::FrozenAutonomyExtensions>>,
    automatic_config: Option<ai_agents_core::autonomy::AutonomyConfig>,
    automatic_options: crate::autonomy::AutomaticTaskOptions,
    task_hosting_requested: bool,
    task_interaction_delivery: bool,
    bound_task_scope: Option<crate::autonomy::TaskHostScope>,
    configured_task_source: Option<Box<crate::autonomy::ConfiguredTaskSource>>,
    configured_route: Option<Arc<crate::orchestration::tools::RouteToAgentTool>>,
}

impl AgentBuilder {
    // Component installers must preserve every prepared policy as well as the host namespace, ceilings and storage authority.
    pub(crate) fn verify_configured_host(
        &self,
        options: &crate::autonomy::AutomaticTaskOptions,
        scope: &crate::autonomy::TaskHostScope,
        prepared: &crate::spec::PreparedAgentSpec,
    ) -> Result<()> {
        let same_host = match (&self.automatic_options.restore_host, &options.restore_host) {
            (Some(left), Some(right)) => Arc::ptr_eq(left, right),
            (None, None) => true,
            _ => false,
        };
        let expected_storage = serde_json::to_value(&prepared.spec().storage)?;
        let current_storage = self
            .storage_config
            .as_ref()
            .map(serde_json::to_value)
            .transpose()?;
        if !same_host
            || &self.policies != prepared.policies()
            || self.automatic_options.store.is_some()
            || self.storage.is_some()
            || self.automatic_options.config_identity != options.config_identity
            || self.automatic_options.ceilings != options.ceilings
            || self.bound_task_scope.as_ref().is_none_or(|bound| {
                bound.identity() != scope.identity() || bound.actor_id() != scope.actor_id()
            })
            || self
                .automatic_config
                .as_ref()
                .is_some_and(|config| config != &prepared.spec().autonomy)
            || current_storage.is_some_and(|storage| storage != expected_storage)
        {
            return Err(AgentError::Config(
                "component installer replaced configured task hosting or storage".into(),
            ));
        }
        Ok(())
    }
    /// A fresh builder retains unbounded task loops until the host supplies an explicit limit.
    pub fn new() -> Self {
        Self {
            autonomy_extensions: None,
            automatic_config: None,
            automatic_options: Default::default(),
            task_hosting_requested: false,
            task_interaction_delivery: true,
            bound_task_scope: None,
            configured_task_source: None,
            configured_route: None,
            reasoning: None,
            reflection: None,
            spec: None,
            llm: None,
            llm_registry: None,
            memory: None,
            tools: None,
            tool_registration_error: None,
            skills: Vec::new(),
            skill_loader: None,
            yaml_dir: None,
            system_prompt: None,
            tools_prompt: None,
            auto_tools_prompt: true,
            max_iterations: None,
            policies: PreparedPolicies::new(crate::spec::TaskIterationPolicy::unbounded()),
            output_host: None,
            image_binding: None,
            max_context_tokens: None,
            recovery_manager: None,
            tool_security: None,
            process_processor: None,
            message_filters: HashMap::new(),
            context_manager: None,
            state_machine: None,
            transition_evaluator: None,
            hooks: None,
            hitl_engine: None,
            approval_handler: None,
            storage_config: None,
            storage: None,
            streaming: None,
            spawner: None,
            spawner_registry: None,
            persona_manager: None,
            persona_templates: None,
            observability_manager: None,
            resource_locks: None,
            llm_registry_observed: false,
            skills_prepared: false,
            routing_frozen: None,
            routing_dirty: false,
        }
    }

    // Only first-party construction paths mint this receipt; serialized names cannot mark a custom builder as reconstructible.
    pub(crate) fn configured_task_source(
        mut self,
        source: crate::autonomy::ConfiguredTaskSource,
    ) -> Self {
        self.configured_task_source = Some(Box::new(source));
        self
    }

    /// Freezes host adapters before runtime construction without granting or exposing their observation tools.
    pub fn autonomy_extensions(self, registry: crate::autonomy::AutonomyExtensions) -> Self {
        self.frozen_autonomy_extensions(registry.freeze())
    }

    /// Install the same immutable host bindings preflighted by the caller, without reconstructing their owners.
    pub fn frozen_autonomy_extensions(
        mut self,
        registry: Arc<crate::autonomy::FrozenAutonomyExtensions>,
    ) -> Self {
        self.autonomy_extensions = Some(registry);
        self
    }

    /// Maps declared validator file operands against the configured adapters before task construction.
    /// This does not change an adapter binding, execute an observation, or grant any tool.
    pub fn map_validator_config_paths(&mut self, map: &dyn Fn(&str) -> Option<String>) {
        let extensions = self
            .autonomy_extensions
            .get_or_insert_with(|| crate::autonomy::AutonomyExtensions::builtins().freeze());
        let visit = |profile: &mut ai_agents_core::autonomy::AutonomyProfile| {
            extensions.map_validation_paths(profile, map)
        };
        if let Some(spec) = &mut self.spec {
            spec.visit_profiles_mut(visit);
        }
        if let Some(config) = &mut self.automatic_config {
            visit(&mut config.defaults);
            config.profiles.values_mut().for_each(visit);
        }
        for skill in &mut self.skills {
            if let Some(settings) = &mut skill.autonomy {
                visit(&mut settings.settings);
            }
        }
    }

    /// Supplies programmatic defaults for the same state/skill declarations used by strict YAML loading.
    pub fn autonomy(mut self, config: ai_agents_core::autonomy::AutonomyConfig) -> Self {
        self.automatic_config = Some(config);
        self
    }

    /// Requests shared explicit and automatic task hosting with trusted ceilings, scoped storage and reconstruction bindings.
    /// Disabled profiles stay disabled; installing infrastructure never grants tools or starts execution.
    pub fn automatic_task_options(
        mut self,
        options: crate::autonomy::AutomaticTaskOptions,
    ) -> Self {
        self.automatic_options = options;
        self.task_hosting_requested = true;
        self
    }

    /// Declares whether the host exposes a usable task-response endpoint, including explicit manual resume.
    /// False selects unavailable policies and acknowledged cleanup of unserviceable volatile pauses; silence is not delivery loss.
    /// Ordinary HITL is unchanged, and persistent reconstruction still requires explicitly installed host capabilities.
    pub fn task_interaction_delivery(mut self, available: bool) -> Self {
        self.task_interaction_delivery = available;
        self.task_hosting_requested = true;
        self
    }

    /// Typed declarations have no source-presence information. Their numeric limits remain configured.
    pub fn from_spec(spec: AgentSpec) -> Self {
        Self::from_prepared_spec(PreparedAgentSpec::new(
            spec,
            crate::spec::TaskIterationPolicy::configured(),
        ))
    }

    /// Consume the complete policy set alongside the stable schema, without a legacy round trip.
    pub fn from_prepared_spec(prepared: PreparedAgentSpec) -> Self {
        let (spec, policies) = prepared.into_builder_parts();
        let system_prompt = spec.system_prompt.clone();
        let max_iterations = Some(spec.max_iterations);
        let max_context_tokens = Some(spec.max_context_tokens);
        let reasoning = Some(spec.reasoning.clone());
        let reflection = Some(spec.reflection.clone());

        Self {
            spec: Some(Box::new(spec)),
            autonomy_extensions: None,
            automatic_config: None,
            automatic_options: Default::default(),
            task_hosting_requested: false,
            task_interaction_delivery: true,
            bound_task_scope: None,
            configured_task_source: None,
            configured_route: None,
            llm: None,
            llm_registry: None,
            memory: None,
            tools: None,
            tool_registration_error: None,
            skills: Vec::new(),
            skill_loader: None,
            yaml_dir: None,
            system_prompt: Some(system_prompt),
            tools_prompt: None,
            auto_tools_prompt: true,
            max_iterations,
            policies,
            output_host: None,
            image_binding: None,
            max_context_tokens,
            recovery_manager: None,
            tool_security: None,
            process_processor: None,
            message_filters: HashMap::new(),
            context_manager: None,
            state_machine: None,
            transition_evaluator: None,
            hooks: None,
            hitl_engine: None,
            approval_handler: None,
            storage_config: None,
            storage: None,
            reasoning,
            reflection,
            streaming: None,
            spawner: None,
            spawner_registry: None,
            persona_manager: None,
            persona_templates: None,
            observability_manager: None,
            resource_locks: None,
            llm_registry_observed: false,
            skills_prepared: false,
            routing_frozen: None,
            routing_dirty: false,
        }
    }

    /// Builds from an existing spec while resolving relative resources from the supplied directory.
    pub fn from_spec_with_base_dir(spec: AgentSpec, base_dir: impl Into<PathBuf>) -> Self {
        let mut builder = Self::from_spec(spec);
        builder.yaml_dir = Some(base_dir.into());
        builder
    }

    /// Grant storage and disclosure to one destination. YAML must also select the feature and grant the reader tools.
    pub fn tool_output_host(mut self, host: crate::OutputHost) -> Self {
        self.output_host = Some(Box::new(host));
        self
    }

    /// Resolves relative resources while retaining the source-aware task loop policy.
    pub fn from_prepared_spec_with_base_dir(
        prepared: crate::spec::PreparedAgentSpec,
        base_dir: impl Into<PathBuf>,
    ) -> Self {
        let mut builder = Self::from_prepared_spec(prepared);
        builder.yaml_dir = Some(base_dir.into());
        builder
    }

    // Mirror the builder's precedence for a raw registry entry and a late default.
    fn image_target(&self, alias: &str) -> Option<Arc<dyn LLMProvider>> {
        self.llm_registry
            .as_ref()
            .and_then(|r| r.get(alias).ok())
            .or_else(|| {
                if alias == "default" {
                    self.llm.clone()
                } else {
                    None
                }
            })
    }

    /// Grant ordinary main responses access to submitted images after installing the chosen provider.
    /// Neither YAML nor auxiliary calls inherit this authority. Host ceilings intersect with the declaration.
    pub fn allow_image_input(
        mut self,
        alias: impl Into<String>,
        limits: crate::ImagePolicy,
    ) -> Self {
        let alias = alias.into();
        self.image_binding = Some(Box::new(ImageGrant {
            expected: self.image_target(&alias),
            alias,
            limits,
        }));
        self
    }

    /// Explicitly sets task-loop semantics for typed callers; numeric chat settings and host resource ceilings are unchanged.
    pub fn task_iteration_policy(mut self, policy: crate::spec::TaskIterationPolicy) -> Self {
        self.policies.iterations = policy;
        self
    }

    /// Parse a complete declaration, retaining source-dependent policies apart from the legacy text schema.
    pub fn from_yaml(yaml_content: &str) -> Result<Self> {
        let prepared = crate::spec::PreparedAgentSpec::from_yaml_strict(yaml_content)?;
        prepared.spec().validate()?;
        Ok(Self::from_prepared_spec(prepared))
    }

    pub(crate) fn shared_resource_locks(&mut self) -> ToolResourceLocks {
        self.resource_locks
            .get_or_insert_with(|| Arc::new(parking_lot::RwLock::new(HashMap::new())))
            .clone()
    }

    pub(crate) fn with_shared_resource_locks(mut self, locks: ToolResourceLocks) -> Self {
        self.resource_locks = Some(locks);
        self
    }

    pub fn from_yaml_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let content = std::fs::read_to_string(path).map_err(AgentError::IoError)?;
        let prepared = crate::spec::PreparedAgentSpec::from_yaml_strict(&content)?;
        prepared.spec().validate()?;
        Ok(match path.parent() {
            Some(parent) => Self::from_prepared_spec_with_base_dir(prepared, parent),
            None => Self::from_prepared_spec(prepared),
        })
    }

    pub fn from_template(template_name: &str) -> Result<Self> {
        let loader = TemplateLoader::new();
        Self::from_template_with_loader(template_name, &loader)
    }

    pub fn from_template_with_loader(template_name: &str, loader: &TemplateLoader) -> Result<Self> {
        let renderer = TemplateRenderer::new();
        let variables = loader.variables();

        let load_and_render = |name: &str| -> Result<String> {
            let content = loader.load_template(name)?;
            renderer.render(&content, variables)
        };

        let rendered_root = load_and_render(template_name)?;
        let processed = TemplateInheritance::process(&rendered_root, load_and_render)?;
        let prepared = crate::spec::PreparedAgentSpec::from_yaml_strict(&processed)?;
        prepared.spec().validate()?;
        Ok(Self::from_prepared_spec(prepared))
    }

    // Programmatic specs can skip YAML validation and prepare external bindings before either build path.
    fn validate_parallel_tools(&self) -> Result<()> {
        if let Some(spec) = &self.spec {
            spec.parallel_tools.validate()?;
        }
        Ok(())
    }

    /// Checks batch limits before constructing declared providers without consuming auxiliary routing.
    /// An explicitly selected Chat credential is resolved before binding the provider to its configured endpoint.
    /// Uses the same preset defaults as eval while preserving omission where the model requires it.
    pub fn auto_configure_llms(mut self) -> Result<Self> {
        self.validate_parallel_tools()?;
        if self.routing_frozen.is_some() {
            self.routing_dirty = true;
        }
        let spec = self
            .spec
            .as_ref()
            .ok_or_else(|| AgentError::Config("Cannot auto-configure LLMs without spec".into()))?;

        if !spec.llms.is_empty() {
            let mut registry = LLMRegistry::new();

            for (alias, config) in &spec.llms {
                let provider_type = ProviderType::from_str(&config.provider)
                    .map_err(|e| AgentError::Config(e.to_string()))?;

                let core_config = config.to_provider_config(provider_type);
                // base_url: first-class field, fallback to extra for backward compat
                let base_url = config.base_url.clone().or_else(|| {
                    config
                        .extra
                        .get("base_url")
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_string())
                });

                // api_key: resolve from api_key_env if specified
                let api_key = provider_type
                    .configured_api_key_at(
                        config.api_key_env.as_deref(),
                        config
                            .extra
                            .get("protocol")
                            .and_then(serde_json::Value::as_str),
                        base_url.as_deref(),
                    )
                    .map_err(|error| AgentError::LLM(error.to_string()))?;

                let mut provider = UnifiedLLMProvider::from_spec_config(
                    provider_type,
                    &config.model,
                    api_key,
                    base_url,
                    core_config,
                )
                .map_err(|e| AgentError::LLM(e.to_string()))?
                .with_feature_overrides(feature_overrides_from_config(config));
                if let Some(choice) = config.tool_choice.clone() {
                    provider = provider
                        .with_validated_tool_choice(choice)
                        .map_err(|error| AgentError::LLM(error.to_string()))?;
                }

                registry.register(alias, ai_agents_llm::managed_provider(Arc::new(provider)));
            }

            let default_alias = spec.llm.get_default_alias();
            let router_alias = spec.llm.get_router_alias();

            registry.set_default(&default_alias);
            if let Some(router) = router_alias {
                registry.set_router(&router);
            }

            self.llm_registry = Some(registry);
            self.llm_registry_observed = false;
        } else if let Some(config) = spec.llm.as_config() {
            let provider_type = ProviderType::from_str(&config.provider)
                .map_err(|e| AgentError::Config(e.to_string()))?;

            let core_config = config.to_provider_config(provider_type);
            // base_url: first-class field, fallback to extra for backward compat
            let base_url = config.base_url.clone().or_else(|| {
                config
                    .extra
                    .get("base_url")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
            });

            // api_key: resolve from api_key_env if specified
            let api_key = provider_type
                .configured_api_key_at(
                    config.api_key_env.as_deref(),
                    config
                        .extra
                        .get("protocol")
                        .and_then(serde_json::Value::as_str),
                    base_url.as_deref(),
                )
                .map_err(|error| AgentError::LLM(error.to_string()))?;

            let mut provider = UnifiedLLMProvider::from_spec_config(
                provider_type,
                &config.model,
                api_key,
                base_url,
                core_config,
            )
            .map_err(|e| AgentError::LLM(e.to_string()))?
            .with_feature_overrides(feature_overrides_from_config(config));
            if let Some(choice) = config.tool_choice.clone() {
                provider = provider
                    .with_validated_tool_choice(choice)
                    .map_err(|error| AgentError::LLM(error.to_string()))?;
            }

            self.llm = Some(ai_agents_llm::managed_provider(Arc::new(provider)));
            self.llm_registry_observed = false;
        }

        Ok(self)
    }

    /// Check batch limits before configuring recovery, tool security, process pipeline, and built-in tools.
    ///
    /// **Call order matters for tools**: this method only registers built-in tools when `self.tools` is `None`.
    /// If `.tool()` or `.tools()` was called before this, `self.tools` is already `Some` and built-ins will NOT be added.
    ///
    /// Correct:
    /// ```ignore
    /// .auto_configure_features()?   // registers built-ins (self.tools was None)
    /// .tool(Arc::new(MyTool))       // adds MyTool into the builtin registry
    /// ```
    ///
    /// Wrong — built-ins are lost:
    /// ```ignore
    /// .tool(Arc::new(MyTool))       // self.tools = Some(empty + MyTool)
    /// .auto_configure_features()?   // self.tools is Some -> skips builtin registration
    /// ```
    pub fn auto_configure_features(mut self) -> Result<Self> {
        self.validate_parallel_tools()?;
        if let Some(ref spec) = self.spec {
            self.recovery_manager = Some(RecoveryManager::try_new(spec.error_recovery.clone())?);
            self.tool_security = Some(ToolSecurityEngine::try_new(spec.tool_security.clone())?);

            if spec.has_process() {
                let mut processor = ProcessProcessor::new(spec.process.clone());
                if let Some(ref registry) = self.llm_registry {
                    processor = processor.with_llm_registry(Arc::new(registry.clone()));
                }
                self.process_processor = Some(processor);
            }

            // Auto-register builtin tools if the user hasn't provided a custom registry.
            if self.tools.is_none() {
                self.tools = Some(create_builtin_registry());
            }
        }
        Ok(self)
    }

    /// Initialize MCP wrapper tools from `tools:` entries with `type: mcp`.
    ///
    /// Each MCP entry becomes an `MCPWrapperTool` registered as a normal builtin
    /// tool in the `ToolRegistry`. Views defined in the entry's `views:` field are registered as separate `MCPViewTool` instances sharing the parent's MCP connection.
    ///
    /// Call this after `auto_configure_features()` so the tool registry exists.
    /// Invalid batch limits fail before a server connection or child process can start.
    pub async fn auto_configure_mcp(mut self) -> Result<Self> {
        self.validate_parallel_tools()?;
        if let Some(ref spec) = self.spec {
            // Collect MCP configs from tools: entries with type: mcp
            let mcp_configs: Vec<_> = spec
                .tools
                .as_ref()
                .map(|tools| {
                    tools
                        .iter()
                        .filter_map(|entry| entry.to_mcp_config())
                        .collect()
                })
                .unwrap_or_default();

            if !mcp_configs.is_empty() {
                let registry = self.tools.get_or_insert_with(create_builtin_registry);

                for config in mcp_configs {
                    let tool_name = config.name.clone();
                    let timeout_ms = config.startup_timeout_ms;
                    let views_config = config.views.clone();

                    let wrapper = MCPWrapperTool::new(config);

                    // Initialize with timeout
                    match tokio::time::timeout(
                        std::time::Duration::from_millis(timeout_ms),
                        wrapper.initialized(),
                    )
                    .await
                    {
                        Ok(Ok(initialized_tool)) => {
                            tracing::info!(
                                tool = %tool_name,
                                functions = initialized_tool.function_count(),
                                "MCP wrapper tool registered"
                            );

                            let parent = Arc::new(initialized_tool);

                            // Register the parent tool
                            registry.register(parent.clone()).map_err(|e| {
                                AgentError::Config(format!(
                                    "Failed to register MCP tool '{}': {}",
                                    tool_name, e
                                ))
                            })?;

                            // Register views as separate tools sharing the parent connection
                            for (view_name, view_config) in &views_config {
                                let view_tool = MCPViewTool::new(
                                    view_name.clone(),
                                    parent.clone(),
                                    view_config.functions.clone(),
                                    view_config.description.clone(),
                                )
                                .map_err(|e| {
                                    AgentError::Config(format!(
                                        "Failed to create MCP view '{}': {}",
                                        view_name, e
                                    ))
                                })?;

                                tracing::info!(
                                    view = %view_name,
                                    parent = %tool_name,
                                    functions = view_config.functions.len(),
                                    "MCP view tool registered"
                                );

                                registry.register(Arc::new(view_tool)).map_err(|e| {
                                    AgentError::Config(format!(
                                        "Failed to register MCP view '{}': {}",
                                        view_name, e
                                    ))
                                })?;
                            }
                        }
                        Ok(Err(e)) => {
                            return Err(AgentError::Config(format!(
                                "MCP tool '{}' initialization failed: {}",
                                tool_name, e
                            )));
                        }
                        Err(_) => {
                            return Err(AgentError::Config(format!(
                                "MCP tool '{}' timed out after {}ms",
                                tool_name, timeout_ms
                            )));
                        }
                    }
                }
            }
        }
        Ok(self)
    }

    /// Registers a main provider; changes after hierarchy consumers are frozen fail at the next gate.
    pub fn llm(mut self, llm: Arc<dyn LLMProvider>) -> Self {
        if self.routing_frozen.is_some() {
            self.routing_dirty = true;
        }
        self.llm = Some(ai_agents_llm::managed_provider(llm));
        self
    }

    /// Registers an exact alias without validating an incomplete builder configuration.
    pub fn llm_alias(mut self, alias: impl Into<String>, provider: Arc<dyn LLMProvider>) -> Self {
        if self.routing_frozen.is_some() {
            self.routing_dirty = true;
        }
        if self.llm_registry.is_none() {
            self.llm_registry = Some(LLMRegistry::new());
        }
        if let Some(ref mut registry) = self.llm_registry {
            registry.register(alias, ai_agents_llm::managed_provider(provider));
        }
        self
    }

    /// Install admission for raw providers before any optional observation layer.
    pub fn llm_registry(mut self, registry: LLMRegistry) -> Self {
        if self.routing_frozen.is_some() {
            self.routing_dirty = true;
        }
        self.llm_registry = Some(managed_registry(&registry));
        self.llm_registry_observed = false;
        self
    }

    /// Accepts inherited handles while retaining child-local settings at the consuming gate.
    pub(crate) fn authoritative_llm_registry(
        mut self,
        registry: LLMRegistry,
        observed: bool,
    ) -> Self {
        self.llm_registry = Some(registry);
        self.llm_registry_observed = observed;
        self
    }

    pub fn memory(mut self, memory: Arc<dyn Memory>) -> Self {
        self.memory = Some(memory);
        self
    }

    /// Replace the entire tool registry.
    ///
    /// If `auto_configure_features()` was called before this, the auto-registered builtins will be overwritten.
    pub fn tools(mut self, tools: ToolRegistry) -> Self {
        self.tools = Some(tools);
        self
    }

    /// Register a single tool into the existing registry.
    ///
    /// If no registry exists yet, creates an empty one first.
    /// A conflicting registration is reported at build time rather than silently running a different implementation.
    pub fn tool(mut self, tool: Arc<dyn Tool>) -> Self {
        let registry = self.tools.get_or_insert_with(ToolRegistry::new);
        if let Err(error) = registry.register(tool) {
            self.tool_registration_error
                .get_or_insert_with(|| error.to_string());
        }
        self
    }

    /// Merge tools from another registry into the existing one.
    ///
    /// Skips tools whose ID already exists (no overwrite).
    /// If no registry exists yet, creates an empty one first.
    pub fn extend_tools(mut self, additional: ToolRegistry) -> Self {
        let registry = self.tools.get_or_insert_with(ToolRegistry::new);
        for id in additional.list_ids() {
            if registry.get(&id).is_none()
                && let Some(tool) = additional.get(&id)
            {
                let _ = registry.register(tool);
            }
        }
        self
    }

    /// Updates configured local routing inputs before the hierarchy consuming gate freezes them.
    pub fn skill(mut self, skill: SkillDefinition) -> Self {
        if self.routing_frozen.is_some() {
            self.routing_dirty = true;
        }
        self.skills.push(skill);
        self
    }

    /// Updates configured local routing inputs before the hierarchy consuming gate freezes them.
    pub fn skills(mut self, skills: Vec<SkillDefinition>) -> Self {
        if self.routing_frozen.is_some() {
            self.routing_dirty = true;
        }
        self.skills.extend(skills);
        self
    }

    /// Updates configured local routing inputs before the hierarchy consuming gate freezes them.
    pub fn skill_loader(mut self, loader: SkillLoader) -> Self {
        if self.routing_frozen.is_some() {
            self.routing_dirty = true;
        }
        self.skill_loader = Some(loader);
        self
    }

    pub fn system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = Some(prompt.into());
        self
    }

    pub fn tools_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.tools_prompt = Some(prompt.into());
        self.auto_tools_prompt = false;
        self
    }

    pub fn auto_tools_prompt(mut self, auto: bool) -> Self {
        self.auto_tools_prompt = auto;
        self
    }

    /// A numeric host override explicitly limits both ordinary chat and the task root loop.
    pub fn max_iterations(mut self, max: u32) -> Self {
        self.policies.iterations = self.policies.iterations.with_root_limit(true);
        self.max_iterations = Some(max);
        self
    }

    pub fn max_context_tokens(mut self, tokens: u32) -> Self {
        self.max_context_tokens = Some(tokens);
        self
    }

    /// Configures recovery locals before auxiliary consumers freeze their construction snapshot.
    pub fn recovery_manager(mut self, manager: RecoveryManager) -> Self {
        if self.routing_frozen.is_some() {
            self.routing_dirty = true;
        }
        self.recovery_manager = Some(manager);
        self
    }

    pub fn tool_security(mut self, engine: ToolSecurityEngine) -> Self {
        self.tool_security = Some(engine);
        self
    }

    /// Updates configured local routing inputs before the hierarchy consuming gate freezes them.
    pub fn process_processor(mut self, processor: ProcessProcessor) -> Self {
        if self.routing_frozen.is_some() {
            self.routing_dirty = true;
        }
        self.process_processor = Some(processor);
        self
    }

    pub fn message_filter(
        mut self,
        name: impl Into<String>,
        filter: Arc<dyn MessageFilter>,
    ) -> Self {
        self.message_filters.insert(name.into(), filter);
        self
    }

    pub fn context_manager(mut self, manager: Arc<ContextManager>) -> Self {
        self.context_manager = Some(manager);
        self
    }

    /// Replacing the machine invalidates source limits keyed by the previous state paths.
    pub fn state_machine(mut self, machine: Arc<StateMachine>) -> Self {
        if self.routing_frozen.is_some() {
            self.routing_dirty = true;
        }
        self.policies.iterations.forget_state_sources();
        self.state_machine = Some(machine);
        self
    }

    /// Updates configured local routing inputs before the hierarchy consuming gate freezes them.
    pub fn transition_evaluator(mut self, evaluator: Arc<dyn TransitionEvaluator>) -> Self {
        if self.routing_frozen.is_some() {
            self.routing_dirty = true;
        }
        self.transition_evaluator = Some(evaluator);
        self
    }

    pub fn hooks(mut self, hooks: Arc<dyn AgentHooks>) -> Self {
        self.hooks = Some(hooks);
        self
    }

    pub fn approval_handler(mut self, handler: Arc<dyn ApprovalHandler>) -> Self {
        self.approval_handler = Some(handler);
        self
    }

    /// Updates configured local routing inputs before the hierarchy consuming gate freezes them.
    pub fn hitl_engine(mut self, engine: HITLEngine) -> Self {
        if self.routing_frozen.is_some() {
            self.routing_dirty = true;
        }
        self.hitl_engine = Some(engine);
        self
    }

    pub fn storage_config(mut self, config: StorageConfig) -> Self {
        self.storage_config = Some(config);
        self
    }

    pub fn storage(mut self, storage: Arc<dyn AgentStorage>) -> Self {
        self.storage = Some(storage);
        self
    }

    /// A typed replacement explicitly configures the reasoning limit, including its numeric default.
    pub fn reasoning(mut self, config: ReasoningConfig) -> Self {
        if self.routing_frozen.is_some() {
            self.routing_dirty = true;
        }
        self.policies.iterations = self.policies.iterations.with_reasoning_limit(true);
        self.reasoning = Some(config);
        self
    }

    /// Updates configured local routing inputs before the hierarchy consuming gate freezes them.
    pub fn reflection(mut self, config: ReflectionConfig) -> Self {
        if self.routing_frozen.is_some() {
            self.routing_dirty = true;
        }
        self.reflection = Some(config);
        self
    }

    /// Set persona config directly (overrides spec).
    pub fn persona(mut self, manager: Arc<ai_agents_persona::PersonaManager>) -> Self {
        self.persona_manager = Some(manager);
        self
    }

    /// Provide a shared persona template registry.
    pub fn persona_templates(
        mut self,
        registry: Arc<ai_agents_persona::PersonaTemplateRegistry>,
    ) -> Self {
        self.persona_templates = Some(registry);
        self
    }

    /// Provide a shared observability manager instead of creating one from YAML.
    pub fn observability(mut self, manager: Arc<ObservabilityManager>) -> Self {
        if self.routing_frozen.is_some() {
            self.routing_dirty = true;
        }
        self.observability_manager = Some(manager);
        self
    }

    /// Creates or reuses the manager before components retain provider handles.
    fn ensure_observability_manager(&mut self) -> Result<Option<Arc<ObservabilityManager>>> {
        if let Some(manager) = self.observability_manager.as_ref() {
            return Ok(Some(Arc::clone(manager)));
        }
        let Some(ref spec) = self.spec else {
            return Ok(None);
        };
        if !spec.observability.enabled {
            return Ok(None);
        }
        let config = self.observability_config_with_pricing(&spec.observability)?;
        config
            .validate()
            .map_err(|e| AgentError::Config(e.to_string()))?;
        let manager = ObservabilityManager::new(config);
        self.observability_manager = Some(Arc::clone(&manager));
        Ok(Some(manager))
    }

    /// Loads pricing_file relative to the YAML directory before manager creation.
    fn observability_config_with_pricing(
        &self,
        config: &ObservabilityConfig,
    ) -> Result<ObservabilityConfig> {
        config
            .clone()
            .with_pricing_file_loaded(self.yaml_dir.as_deref())
            .map_err(|e| AgentError::Config(e.to_string()))
    }

    /// Prepares external definitions once and validates hierarchy before consumers capture providers.
    pub(crate) fn prepare_routing(&mut self, freeze: bool) -> Result<()> {
        if self.routing_frozen.as_ref().is_some_and(|frozen| {
            self.routing_dirty
                || !self
                    .llm_registry
                    .as_ref()
                    .is_some_and(|registry| registry.same_bindings(frozen))
        }) {
            return Err(AgentError::Config(
                "Hierarchical LLM bindings changed after consumer construction".into(),
            ));
        }
        let hierarchy_requested = self.spec.as_ref().map_or_else(
            || {
                self.llm_registry
                    .as_ref()
                    .is_some_and(|registry| registry.router_roles().is_some())
            },
            |spec| spec.llm.router_roles().is_some(),
        );
        if !hierarchy_requested {
            if let (Some(spec), Some(registry)) = (&self.spec, &mut self.llm_registry)
                && registry.router_roles().is_some()
            {
                spec.install_routing(registry);
            }
            return Ok(());
        }
        if let Some(spec) = &self.spec {
            spec.validate()?;
        }
        if let Some(llm) = &self.llm {
            let registry = self.llm_registry.get_or_insert_with(LLMRegistry::new);
            if !registry.has("default") {
                registry.register("default", llm.clone());
            }
        }
        if let Some(spec) = &self.spec {
            let registry = self.llm_registry.get_or_insert_with(LLMRegistry::new);
            spec.install_routing(registry);
        }
        let hierarchy = self
            .llm_registry
            .as_ref()
            .is_some_and(|registry| registry.router_roles().is_some());
        if !hierarchy {
            return Ok(());
        }
        if !self.skills_prepared {
            if let Some(spec) = &self.spec {
                let mut loader = self.skill_loader.take().unwrap_or_default();
                if let Some(dir) = &self.yaml_dir {
                    loader.set_base_dir(dir);
                }
                self.skills.extend(loader.load_refs(&spec.skills)?);
            }
            self.skills_prepared = true;
        }
        let registry = self
            .llm_registry
            .as_ref()
            .expect("hierarchy registry exists");
        registry
            .validate_router_roles()
            .map_err(|e| AgentError::Config(e.to_string()))?;
        let mut prepared = self.spec.clone().unwrap_or_default();
        if let Some(recovery) = &self.recovery_manager {
            prepared.error_recovery = recovery.config().clone();
        }
        prepared.llm = crate::spec::LLMConfigOrSelector::Selector(
            crate::spec::LLMSelector::new(registry.default_alias())
                .with_router_roles(registry.router_roles().expect("hierarchy exists").clone()),
        );
        if let Some(processor) = &self.process_processor {
            prepared.process = processor.config().clone();
        }
        if let Some(engine) = &self.hitl_engine {
            prepared.hitl = Some(engine.config().clone());
        }
        prepared.skills = self
            .skills
            .iter()
            .cloned()
            .map(ai_agents_skills::SkillRef::Inline)
            .collect();
        if let Some(state) = &self.state_machine {
            prepared.states = Some(state.config().clone());
        }
        if let Some(reasoning) = &self.reasoning {
            prepared.reasoning = reasoning.clone();
        }
        if let Some(reflection) = &self.reflection {
            prepared.reflection = reflection.clone();
        }
        for alias in prepared.referenced_llm_aliases() {
            registry.get(&alias).map_err(|_| {
                AgentError::Config(format!(
                    "Configured local LLM alias '{alias}' is not registered"
                ))
            })?;
        }
        if self.transition_evaluator.is_some() {
            if registry
                .router_roles()
                .and_then(|roles| roles.state.as_ref())
                .and_then(|state| state.transition.as_ref())
                .is_some()
            {
                return Err(AgentError::Config(
                    "Custom evaluator conflicts with llm.router.state.transition".into(),
                ));
            }
            if prepared.has_semantic_parallel_transition() {
                return Err(AgentError::Config(
                    "Custom evaluator cannot implement hierarchical semantic parallel transitions"
                        .into(),
                ));
            }
        }
        if freeze {
            self.routing_frozen = Some(registry.clone());
        }
        Ok(())
    }

    /// Supplies the same prepared registry to additive construction adapters.
    /// Reports framework wrapping status to avoid observing inherited handles twice.
    pub(crate) fn prepared_registry_observed(&self) -> bool {
        self.llm_registry_observed
    }

    pub(crate) fn prepared_registry(&self) -> Option<&LLMRegistry> {
        self.llm_registry.as_ref()
    }

    /// Wraps the builder registry once and refreshes any stored process processor registry.
    pub(crate) fn wrap_llm_registry_for_observability(&mut self) -> Result<()> {
        if self.llm_registry_observed {
            return Ok(());
        }
        let Some(manager) = self.ensure_observability_manager()? else {
            return Ok(());
        };
        let Some(registry) = self.llm_registry.take() else {
            return Ok(());
        };
        let wrapped = wrap_registry_with_observability(registry, manager);
        let wrapped_arc = Arc::new(wrapped.clone());
        if let Some(processor) = self.process_processor.take() {
            self.process_processor = Some(processor.with_llm_registry(wrapped_arc));
        }
        if self.routing_frozen.is_some() {
            self.routing_frozen = Some(wrapped.clone());
        }
        self.llm_registry = Some(wrapped);
        self.llm_registry_observed = true;
        Ok(())
    }

    pub fn streaming(mut self, enabled: bool) -> Self {
        let mut config = self.streaming.unwrap_or_default();
        config.enabled = enabled;
        self.streaming = Some(config);
        self
    }

    /// Wire spawner tools when the spec has a `spawner:` section.
    /// Call after `auto_configure_llms()` and `auto_configure_features()`.
    pub async fn auto_configure_spawner(self) -> Result<Self> {
        self.configure_spawner(true).await
    }

    /// Prepares the same configured spawner and tools without creating or registering its initial children.
    /// The restoration driver alone installs validated saved membership after claiming the prepared checkpoint.
    pub(crate) async fn prepare_restore_spawner(self) -> Result<Self> {
        self.configure_spawner(false).await
    }

    // Both paths check the parent before routing; only a fresh start can auto-spawn children.
    async fn configure_spawner(mut self, start_children: bool) -> Result<Self> {
        self.validate_parallel_tools()?;
        self.prepare_routing(false)?;
        let configured_restoration = self.configured_task_source.is_some();
        let spawner_config = match self.spec.as_ref().and_then(|s| s.spawner.as_ref()) {
            Some(c) => c.clone(),
            None => return Ok(self),
        };

        if spawner_config.shared_llms && self.llm_registry.is_none() {
            let provider = self.llm.as_ref().cloned().ok_or_else(|| {
                AgentError::Config(
                    "spawner.shared_llms requires the parent LLM provider to be configured"
                        .to_string(),
                )
            })?;
            let mut registry = LLMRegistry::new();
            registry.register("default", provider);
            registry.set_default("default");
            self.llm_registry = Some(registry);
            self.llm_registry_observed = false;
        }

        self.wrap_llm_registry_for_observability()?;
        self.prepare_routing(true)?;
        let observability_manager = self.observability_manager.clone();

        use crate::spawner::{
            AgentRegistry, AgentSpawner,
            config::{configure_spawner_tools, resolve_templates},
        };

        let mut spawner = AgentSpawner::new();
        if self.configured_task_source.is_some() {
            spawner = spawner.with_configured_restoration();
        }

        if let Some(components) = self
            .configured_task_source
            .as_ref()
            .and_then(|source| source.components.as_ref())
        {
            spawner = spawner.with_restore_components(components.clone());
        }

        if let Some(ref manager) = observability_manager {
            spawner = spawner.with_observability(Arc::clone(manager));
        }
        spawner = spawner.with_resource_locks(self.shared_resource_locks());

        if spawner_config.shared_llms {
            let reg = self.llm_registry.as_ref().ok_or_else(|| {
                AgentError::Config(
                    "spawner.shared_llms requires the parent LLM registry to be configured"
                        .to_string(),
                )
            })?;
            spawner = if self.llm_registry_observed {
                spawner.with_shared_observed_llms(reg.clone())
            } else {
                spawner.with_shared_llms(reg.clone())
            };
        }

        if !spawner_config.shared_context.is_empty() {
            spawner = spawner.with_shared_context_map(spawner_config.shared_context.clone());
        }

        if let Some(max) = spawner_config.max_agents {
            spawner = spawner.with_max_agents(max);
        }

        if let Some(ref prefix) = spawner_config.name_prefix {
            spawner = spawner.with_name_prefix(prefix.clone())?;
        }

        // Resolve file-path templates against the parent YAML directory.
        if !spawner_config.templates.is_empty() {
            let resolved = resolve_templates(&spawner_config.templates, self.yaml_dir.as_deref())?;
            spawner = spawner.with_templates(resolved);
        }

        if let Some(ref allowed) = spawner_config.allowed_tools {
            spawner = spawner.with_allowed_tools(allowed.clone());
        }

        // Resolve shared storage from YAML config into a live backend.
        if let Some(ref sc) = spawner_config.shared_storage {
            let converted = crate::spec::storage::to_storage_config(sc);
            if let Some(st) = ai_agents_storage::create_storage(&converted).await? {
                spawner = spawner.with_shared_storage(Arc::clone(&st));

                // Auto-inject into parent when no explicit storage: is configured.
                let parent_has_storage = self.storage.is_some()
                    || self.storage_config.is_some()
                    || self.spec.as_ref().is_some_and(|s| s.has_storage());
                if !parent_has_storage {
                    self.storage = Some(st);
                }
            }
        }

        let spawner = Arc::new(spawner);
        let registry = Arc::new(AgentRegistry::new());

        self.spawner = Some(Arc::clone(&spawner));
        self.spawner_registry = Some(Arc::clone(&registry));
        let llm_for_tools = Arc::new(self.llm_registry.clone().unwrap_or_default());
        let agent_name = self
            .spec
            .as_ref()
            .map(|s| s.name.clone())
            .unwrap_or_default();

        let tools = configure_spawner_tools(
            Arc::clone(&spawner),
            Arc::clone(&registry),
            Arc::clone(&llm_for_tools),
            &agent_name,
        );

        let tool_registry = self.tools.get_or_insert_with(create_builtin_registry);
        for tool in tools {
            let registered = tool_registry.register(tool);
            if configured_restoration {
                registered.map_err(|error| {
                    AgentError::Config(format!("configured spawner tool conflict: {error}"))
                })?;
            }
        }

        tracing::info!("Spawner tools registered");

        // Register orchestration tools if configured.
        if spawner_config.orchestration_tools.is_enabled() {
            let position = self
                .configured_task_source
                .as_ref()
                .and_then(|source| source.state.as_ref())
                .and_then(|state| state.route_position);
            let route = Arc::new(
                crate::orchestration::tools::RouteToAgentTool::new(
                    registry.clone(),
                    llm_for_tools.clone(),
                )
                .with_round_robin_position(position.unwrap_or_default()),
            );
            if spawner_config
                .orchestration_tools
                .includes("route_to_agent")
            {
                self.configured_route = Some(route.clone());
            }
            let orch_tools = crate::orchestration::tools::configure_tools_with_route(
                &spawner_config.orchestration_tools,
                Arc::clone(&registry),
                Arc::clone(&llm_for_tools),
                route,
            );
            let tool_registry = self.tools.get_or_insert_with(create_builtin_registry);
            for tool in orch_tools {
                let registered = tool_registry.register(tool);
                if configured_restoration {
                    registered.map_err(|error| {
                        AgentError::Config(format!("configured spawner tool conflict: {error}"))
                    })?;
                }
            }
            tracing::info!("Orchestration tools registered");
        }

        for entry in spawner_config.auto_spawn.iter().filter(|_| start_children) {
            let yaml_path = if let Some(ref dir) = self.yaml_dir {
                dir.join(&entry.agent)
            } else {
                std::path::PathBuf::from(&entry.agent)
            };

            tracing::info!(id = %entry.id, path = %yaml_path.display(), "Auto-spawning agent");
            let spawned = spawner
                .spawn_from_yaml_file_with_id(entry.id.clone(), &yaml_path)
                .await
                .map_err(|error| {
                    AgentError::Config(format!(
                        "Failed to auto-spawn agent '{}' from '{}': {}",
                        entry.id,
                        yaml_path.display(),
                        error
                    ))
                })?;
            registry.register(spawned).await.map_err(|error| {
                AgentError::Config(format!(
                    "Failed to register auto-spawned agent '{}': {}",
                    entry.id, error
                ))
            })?;
            tracing::info!(id = %entry.id, "Auto-spawned agent registered");
        }

        // Validate that all orchestration state references have matching agents.
        if start_children
            && let Some(ref spec) = self.spec
            && let Some(ref state_config) = spec.states
        {
            let refs = collect_orchestration_refs(&state_config.states, "states.states");
            let mut missing: Vec<String> = Vec::new();

            for (agent_id, state_name, pattern) in &refs {
                if !registry.contains(agent_id) {
                    missing.push(format!(
                        "  - '{}' (referenced by state '{}' via {})",
                        agent_id, state_name, pattern
                    ));
                }
            }

            if !missing.is_empty() {
                missing.sort();
                missing.dedup();
                return Err(AgentError::Config(format!(
                    "Auto-spawn validation failed. These agents are referenced by \
                     orchestration states but were not successfully spawned:\n\n{}\n\n\
                     Check that agent YAML files exist and contain valid specs.",
                    missing.join("\n")
                )));
            }
        }

        Ok(self)
    }

    /// Finalizes one consistent hierarchy and installs shared automatic hosting only after enabled declarations pass actual capability preflight.
    /// Default-off agents retain ordinary construction and invocation behavior.
    pub fn build(self) -> Result<RuntimeAgent> {
        let (agent, hosting) = self.build_prepared()?;
        match hosting {
            Some(hosting) => agent.install_automatic_tasks(
                hosting.config,
                hosting.options,
                None,
                hosting.interaction_delivery,
            ),
            None => Ok(agent),
        }
    }

    /// Binds an authorized declarative namespace to the definitions actually prepared by this builder, without constructing providers or starting work.
    /// Check the complete policy set and load definitions once from the selected base directory.
    /// A matching scope does not authenticate a caller or authorize a restart.
    pub fn task_host_scope(mut self, scope: crate::autonomy::TaskHostScope) -> Result<Self> {
        if !self.skills_prepared {
            if let Some(spec) = &self.spec {
                let mut loader = self.skill_loader.take().unwrap_or_default();
                if let Some(dir) = &self.yaml_dir {
                    loader.set_base_dir(dir);
                }
                self.skills.extend(loader.load_refs(&spec.skills)?);
            }
            self.skills_prepared = true;
        }
        let spec = self.spec.as_ref().ok_or_else(|| {
            AgentError::Config("declarative task scope requires an agent spec".into())
        })?;
        self.automatic_options.config_identity =
            Some(scope.validate_prepared(spec, &self.skills, &self.policies)?);
        self.bound_task_scope = Some(scope);
        self.task_hosting_requested = true;
        Ok(self)
    }

    /// Builds the same runtime after validating final components, then explicitly prepares configured task-capable storage.
    /// This may open the configured SQLite backend but never constructs a restore host, invokes semantic work or promises process restart.
    /// Explicit task stores take precedence; session-only backends retain volatile task hosting without being opened here.
    pub async fn build_task_host(mut self) -> Result<RuntimeAgent> {
        self.task_hosting_requested = true;
        let (agent, hosting) = self.build_prepared()?;
        let hosting = hosting.expect("task hosting was explicitly requested");
        agent.preflight_task_hosting(&hosting.config, &hosting.options, None)?;
        let storage = if hosting.options.store.is_some() {
            None
        } else {
            agent.prepare_task_storage().await?
        };
        agent.install_automatic_tasks(
            hosting.config,
            hosting.options,
            storage,
            hosting.interaction_delivery,
        )
    }

    // Install YAML session defaults once, before host overrides and restored metadata replace them.
    // Both public construction paths consume this exact finalized runtime; asynchronous preparation never replays builder effects.
    // A misspelled or alias-only guard key must not silently leave a registered action unprotected.
    // A late default binding needs its own observation wrapper only when the inherited registry is already wrapped.
    // Recheck the policies bound to the task scope before installing them alongside the captured provider handles.
    // Storage compaction labels the same managed provider calls without creating a second observation span.
    fn build_prepared(mut self) -> Result<(RuntimeAgent, Option<PreparedTaskHosting>)> {
        if let Some(error) = self.tool_registration_error.take() {
            return Err(AgentError::Config(error));
        }
        if let Some(grant) = &self.image_binding {
            grant.limits.validate()?;
            if !self
                .image_target(&grant.alias)
                .zip(grant.expected.as_ref())
                .is_some_and(|(live, expected)| Arc::ptr_eq(&live, expected))
            {
                return Err(AgentError::Config(
                    "install the image destination before authorizing it and do not replace it"
                        .into(),
                ));
            }
        }
        // Routing validation is conditional and cannot protect plain Rust specs.
        self.validate_parallel_tools()?;
        self.prepare_routing(false)?;
        // Late fluent overrides must not reuse a namespace bound to different task-loop semantics or skills.
        if let Some(scope) = &self.bound_task_scope {
            let spec = self.spec.as_ref().ok_or_else(|| {
                AgentError::Config("declarative task scope requires an agent spec".into())
            })?;
            scope.validate_prepared(spec, &self.skills, &self.policies)?;
            let reasoning_matches = self
                .reasoning
                .as_ref()
                .map(serde_json::to_value)
                .transpose()?
                .is_none_or(|reasoning| {
                    serde_json::to_value(&spec.reasoning)
                        .is_ok_and(|expected| reasoning == expected)
                });
            let state_matches = self
                .state_machine
                .as_ref()
                .map(|machine| serde_json::to_value(machine.config()))
                .transpose()?
                .is_none_or(|state| {
                    spec.states
                        .as_ref()
                        .and_then(|expected| serde_json::to_value(expected).ok())
                        == Some(state)
                });
            if self.max_iterations.unwrap_or(10) != spec.max_iterations
                || !reasoning_matches
                || !state_matches
            {
                return Err(AgentError::Config(
                    "bound task declaration differs from effective loop configuration".into(),
                ));
            }
        }
        let resource_locks = self.shared_resource_locks();
        // Capture actor memory and facts configs before partial moves of spec consume fields.
        if let Some(spec) = &self.spec {
            spec.validate_retention()?;
        }
        let session_config = self.spec.as_ref().and_then(|s| s.memory.session.clone());
        let actor_memory_config = self
            .spec
            .as_ref()
            .and_then(|s| s.memory.actor_memory.clone());
        let facts_config = self.spec.as_ref().and_then(|s| s.memory.facts.clone());
        let relationships_config = self
            .spec
            .as_ref()
            .and_then(|s| s.memory.relationships.clone());

        let observability_manager = self.ensure_observability_manager()?;

        let base_prompt = self
            .system_prompt
            .ok_or_else(|| AgentError::Config("System prompt is required".into()))?;

        let mut tools = self.tools.unwrap_or_default();
        if self.policies.output.enabled {
            for id in crate::runtime::tool_output::READERS {
                tools
                    .register(Arc::new(crate::runtime::tool_output::Reader(id)))
                    .map_err(|e| AgentError::Config(e.to_string()))?;
            }
        }

        if self
            .llm_registry
            .as_ref()
            .is_some_and(|registry| registry.router_roles().is_some())
        {
            tools = tools.map_tools_agent_local_web(|tool| tool);
        }
        // ERROR NOTE: Don't include tools prompt here
        // - it will be added AFTER template rendering in get_effective_system_prompt() to avoid Jinja2 parsing JSON braces
        let system_prompt = base_prompt;

        let max_iterations = self.max_iterations.unwrap_or(10);

        let info = if let Some(ref spec) = self.spec {
            AgentInfo::new(&spec.name, &spec.name, &spec.version)
                .with_description(spec.description.clone().unwrap_or_default())
        } else {
            AgentInfo::new("agent", "Agent", "1.0.0")
        };

        if !self.skills_prepared
            && let Some(ref spec) = self.spec
            && !spec.skills.is_empty()
        {
            let mut loader = self.skill_loader.take().unwrap_or_default();
            if let Some(ref dir) = self.yaml_dir {
                loader.set_base_dir(dir);
            }
            let loaded_skills = loader.load_refs(&spec.skills)?;
            self.skills.extend(loaded_skills);
        }
        // Validate the machine actually installed by the builder; it can replace spec.states.
        let automatic_config = self
            .automatic_config
            .clone()
            .or_else(|| self.spec.as_ref().map(|spec| spec.autonomy.clone()))
            .unwrap_or_default();
        let config = &automatic_config;
        let states = self
            .state_machine
            .as_ref()
            .map(|machine| machine.config())
            .or_else(|| self.spec.as_ref().and_then(|spec| spec.states.as_ref()));
        crate::autonomy::validate_agent_config(config, states, &[])?;
        crate::autonomy::validate_loaded_skills(config, &self.skills)?;
        let install_automatic = self.task_hosting_requested
            || crate::autonomy::has_enabled_declaration(config, states, &self.skills);

        let mut llm_registry = self.llm_registry.unwrap_or_default();

        if let Some(llm) = self.llm
            && !llm_registry.has("default")
        {
            let provider = if self.llm_registry_observed {
                if let Some(ref manager) = observability_manager {
                    observe_provider("default", llm.clone(), manager.clone())
                } else {
                    llm.clone()
                }
            } else {
                llm.clone()
            };
            llm_registry.register("default", provider);
        }

        if let Some(ref spec) = self.spec {
            spec.install_routing(&mut llm_registry);
        }

        if llm_registry.is_empty() {
            return Err(AgentError::Config(
                "At least one LLM provider is required".into(),
            ));
        }

        if let Some(ref manager) = observability_manager
            && !self.llm_registry_observed
        {
            llm_registry = wrap_registry_with_observability(llm_registry, manager.clone());
            self.llm_registry_observed = true;
        }

        let memory_local = self
            .spec
            .as_ref()
            .and_then(|spec| spec.memory.summarizer_llm.as_deref());
        let (role_summary, role_merge) = if self.memory.is_none()
            && self
                .spec
                .as_ref()
                .is_some_and(|spec| spec.memory.is_compacting())
        {
            (
                llm_registry
                    .resolve_role_override(LLMRole::MemorySummarize, memory_local)
                    .map_err(|e| AgentError::Config(e.to_string()))?
                    .map(|resolved| resolved.provider),
                llm_registry
                    .resolve_role_override(LLMRole::MemoryMerge, memory_local)
                    .map_err(|e| AgentError::Config(e.to_string()))?
                    .map(|resolved| resolved.provider),
            )
        } else {
            (None, None)
        };
        // Bind the same managed summary and merge roles for storage and request-local compaction.
        // A custom backend must not silently ignore the declaration or acquire new model calls.
        let mut request_compaction = None;
        if self.policies.compaction != Default::default() && self.memory.is_some() {
            return Err(AgentError::Config(
                "memory compaction settings require built-in compacting memory".into(),
            ));
        }
        let memory: Arc<dyn Memory> = if let Some(memory) = self.memory {
            memory
        } else if let Some(ref spec) = self.spec {
            if spec.memory.is_compacting() {
                let summarizer_llm = role_summary.or_else(|| {
                    spec.memory
                        .summarizer_llm
                        .as_ref()
                        .and_then(|alias| llm_registry.get(alias).ok())
                        .or_else(|| llm_registry.router().ok())
                        .or_else(|| llm_registry.default().ok())
                });

                let config = self.policies.compaction.storage_config(&spec.memory)?;
                let summarizer: Arc<dyn Summarizer> = match summarizer_llm {
                    Some(llm) => {
                        let mut summarizer = LLMSummarizer::new(llm);
                        if let Some(merge) = role_merge {
                            summarizer = summarizer.with_merge_llm(merge);
                        }
                        if let Some(percent) = self.policies.compaction.compress_at_context_percent
                        {
                            let limit = self.max_context_tokens.unwrap_or(spec.max_context_tokens);
                            if limit == 0
                                || memory_local.is_some_and(|alias| !llm_registry.has(alias))
                            {
                                return Err(AgentError::Config("request compaction needs a positive limit and a bound summarizer".into()));
                            }
                            let bound = Arc::new(summarizer.with_input_limit(limit));
                            request_compaction =
                                Some(Box::new(crate::runtime::RequestCompaction::new(
                                    percent,
                                    &spec.memory,
                                    bound.clone(),
                                )));
                            bound
                        } else {
                            Arc::new(summarizer)
                        }
                    }
                    None if self
                        .policies
                        .compaction
                        .compress_at_context_percent
                        .is_some() =>
                    {
                        return Err(AgentError::Config(
                            "request compaction requires a summary model".into(),
                        ));
                    }
                    None => Arc::new(NoopSummarizer),
                };
                let summarizer: Arc<dyn Summarizer> = if observability_manager.is_some() {
                    Arc::new(ObservedStorageSummary(summarizer))
                } else {
                    summarizer
                };
                Arc::new(CompactingMemory::new(summarizer, config))
            } else {
                Arc::new(InMemoryStore::new(spec.memory.max_messages))
            }
        } else {
            Arc::new(InMemoryStore::new(100))
        };

        // Configure persona before freezing tools (evolve tool may need registration).
        let persona_manager: Option<Arc<ai_agents_persona::PersonaManager>> =
            if let Some(pm) = self.persona_manager.take() {
                Some(pm)
            } else if let Some(ref spec) = self.spec {
                if spec.has_persona() {
                    let persona_config = spec.persona.clone().unwrap();
                    let renderer = ai_agents_context::TemplateRenderer::new();
                    let registry = self.persona_templates.clone();
                    let manager = ai_agents_persona::PersonaManager::from_config(
                        persona_config,
                        registry,
                        renderer,
                    )
                    .map_err(|e| {
                        AgentError::Config(format!("Failed to create PersonaManager: {}", e))
                    })?;
                    Some(Arc::new(manager))
                } else {
                    None
                }
            } else {
                None
            };

        // Register persona_evolve tool if allow_llm_evolve is true.
        if let Some(ref pm) = persona_manager
            && pm.should_register_evolve_tool()
        {
            let evolve_tool = ai_agents_persona::PersonaEvolveTool::new(pm.clone());
            let _ = tools.register(Arc::new(evolve_tool));
        }

        if let Some(ref manager) = observability_manager {
            tools = tools.map_tools(|tool| {
                Arc::new(ObservedTool::new(tool, Arc::clone(manager))) as Arc<dyn Tool>
            });
        }

        let relationship_manager: Option<Arc<RelationshipManager>> =
            if let Some(ref config) = relationships_config {
                if config.enabled {
                    let evaluator: Option<Arc<dyn RelationshipEvaluatorTrait>> =
                        if config.auto_update.enabled {
                            let llm = match llm_registry
                                .resolve_role_override(
                                    LLMRole::MemoryRelationships,
                                    config.auto_update.llm.as_deref(),
                                )
                                .map_err(|e| AgentError::Config(e.to_string()))?
                            {
                                Some(resolved) => Some(resolved.provider),
                                None => config
                                    .auto_update
                                    .llm
                                    .as_ref()
                                    .and_then(|alias| llm_registry.get(alias).ok())
                                    .or_else(|| llm_registry.router().ok())
                                    .or_else(|| llm_registry.default().ok()),
                            };
                            llm.map(|llm| {
                                Arc::new(RelationshipEvaluator::new(llm))
                                    as Arc<dyn RelationshipEvaluatorTrait>
                            })
                        } else {
                            None
                        };
                    Some(Arc::new(RelationshipManager::from_config_with_evaluator(
                        config.clone(),
                        evaluator,
                    )?))
                } else {
                    None
                }
            } else {
                None
            };

        let tools_arc = Arc::new(tools);
        let llm_registry_arc = Arc::new(llm_registry);
        let web_provider = match llm_registry_arc
            .resolve_role_override(LLMRole::WebExtract, None)
            .map_err(|e| AgentError::Config(e.to_string()))?
        {
            Some(resolved) => Some(resolved.provider),
            None => llm_registry_arc
                .router()
                .ok()
                .or_else(|| llm_registry_arc.default().ok()),
        };
        tools_arc.set_web_fetch_extractor(web_provider);

        // Build the effective tool grant.
        // YAML top-level tools are explicit ordinary grants, while feature flags such as spawner management, persona evolution, and orchestration tools are explicit feature grants.
        let declared_tool_ids: Option<Vec<String>> = Some(if self.spec.is_none() {
            tools_arc.list_ids()
        } else {
            let mut ids: Vec<String> = self
                .spec
                .as_ref()
                .and_then(|s| s.tools.as_ref())
                .map(|tools| {
                    let mut ids: Vec<String> = tools
                        .iter()
                        .filter_map(|t| {
                            tools_arc
                                .canonical_id(t.name())
                                .or_else(|| Some(t.name().to_string()))
                        })
                        .collect();

                    for entry in tools {
                        if let Some(mcp_config) = entry.to_mcp_config() {
                            for view_name in mcp_config.views.keys() {
                                ids.push(
                                    tools_arc
                                        .canonical_id(view_name)
                                        .unwrap_or_else(|| view_name.clone()),
                                );
                            }
                        }
                    }

                    ids
                })
                .unwrap_or_default();

            if let Some(ref spec) = self.spec
                && let Some(ref spawner) = spec.spawner
            {
                // management_tools and orchestration_tools are explicit registration and grant signals.
                ids.extend(spawner.management_tools.granted_management_tool_ids());
                ids.extend(spawner.orchestration_tools.granted_orchestration_tool_ids());
            }

            if persona_manager
                .as_ref()
                .is_some_and(|pm| pm.should_register_evolve_tool())
            {
                // allow_llm_evolve is an explicit registration and grant signal.
                ids.push("persona_evolve".to_string());
            }

            ids.sort();
            ids.dedup();
            ids
        });

        // Validate: every effective non-MCP tool grant must exist in the registry.
        // MCP tools are excluded because they are registered via auto_configure_mcp() which
        // may or may not have been called (and MCP view names are synthetic).
        // Feature grants such as spawner management tools, orchestration tools, and persona_evolve must be registered before build.
        if let Some(ref ids) = declared_tool_ids {
            let mcp_names: Vec<String> = self
                .spec
                .as_ref()
                .and_then(|s| s.tools.as_ref())
                .map(|tools| {
                    let mut names = Vec::new();
                    for entry in tools {
                        if entry.is_mcp() {
                            names.push(entry.name().to_string());
                            if let Some(cfg) = entry.to_mcp_config() {
                                names.extend(cfg.views.keys().cloned());
                            }
                        }
                    }
                    names
                })
                .unwrap_or_default();

            let missing: Vec<&str> = ids
                .iter()
                .filter(|id| !mcp_names.contains(id))
                .filter(|id| tools_arc.get(id).is_none())
                .map(|s| s.as_str())
                .collect();

            if !missing.is_empty() {
                return Err(AgentError::Config(format!(
                    "Tools granted by YAML but not registered: [{}]. \
                     Register them via .tool(Arc::new(...)) or the matching auto_configure_* method before .build(), \
                     or remove the grant from YAML.",
                    missing.join(", ")
                )));
            }
        }

        let extensions = self
            .autonomy_extensions
            .take()
            .unwrap_or_else(|| crate::autonomy::AutonomyExtensions::builtins().freeze());
        for (action, rule) in &extensions.reviewed_choices {
            for id in [action, &rule.question] {
                if tools_arc.get(id).is_none_or(|tool| tool.id() != id) {
                    return Err(AgentError::Config(format!(
                        "reviewed choice requires a canonical installed tool: {id}"
                    )));
                }
            }
        }
        // The builder has already frozen the handles used by routing, tools and memory.
        let mut agent = RuntimeAgent::from_prepared_registry(
            info,
            llm_registry_arc.clone(),
            memory,
            tools_arc,
            self.skills,
            system_prompt,
            max_iterations,
        )?
        .with_autonomy_extensions(extensions)
        .with_shared_resource_locks(resource_locks)
        .with_declared_tool_ids(declared_tool_ids);

        crate::runtime::tool_output::Store::install(
            &mut agent,
            self.policies.output,
            self.output_host.map(|v| *v),
        )?;
        agent.set_fact_interval(self.policies.fact_interval);
        agent.set_compaction(self.policies.compaction, request_compaction);
        if let Some(tokens) = self.max_context_tokens {
            agent = agent.with_max_context_tokens(tokens);
        }

        if let Some(manager) = self.recovery_manager {
            agent = agent.with_recovery_manager(manager);
        } else if let Some(ref spec) = self.spec {
            agent =
                agent.with_recovery_manager(RecoveryManager::try_new(spec.error_recovery.clone())?);
        }

        if let Some(engine) = self.tool_security {
            agent = agent.with_tool_security(engine);
        } else if let Some(ref spec) = self.spec {
            agent =
                agent.with_tool_security(ToolSecurityEngine::try_new(spec.tool_security.clone())?);
        }

        if let Some(processor) = self.process_processor {
            agent =
                agent.with_process_processor(processor.with_llm_registry(llm_registry_arc.clone()));
        } else if let Some(ref spec) = self.spec
            && spec.has_process()
        {
            let processor = ProcessProcessor::new(spec.process.clone())
                .with_llm_registry(llm_registry_arc.clone());
            agent = agent.with_process_processor(processor);
        }

        for (name, filter) in self.message_filters {
            agent.register_message_filter(name, filter);
        }

        let role_transition = if self.transition_evaluator.is_none()
            && (self.state_machine.is_some()
                || self.spec.as_ref().is_some_and(|spec| spec.states.is_some()))
        {
            llm_registry_arc
                .resolve_role_override(LLMRole::StateTransition, None)
                .map_err(|e| AgentError::Config(e.to_string()))?
                .map(|resolved| resolved.provider)
        } else {
            None
        };
        // Configure state machine from spec or builder
        if let Some(state_machine) = self.state_machine {
            let evaluator = self.transition_evaluator.unwrap_or_else(|| {
                let eval_llm = role_transition.clone().unwrap_or_else(|| {
                    llm_registry_arc
                        .get("evaluator")
                        .or_else(|_| llm_registry_arc.router())
                        .or_else(|_| llm_registry_arc.default())
                        .expect("At least one LLM required for transition evaluator")
                });
                Arc::new(LLMTransitionEvaluator::new(eval_llm))
            });
            agent = agent.with_state_machine(state_machine, evaluator);
        } else if let Some(ref spec) = self.spec
            && let Some(ref state_config) = spec.states
        {
            let state_machine = StateMachine::new(state_config.clone())?;
            let evaluator = self.transition_evaluator.unwrap_or_else(|| {
                let eval_llm = role_transition.clone().unwrap_or_else(|| {
                    llm_registry_arc
                        .get("evaluator")
                        .or_else(|_| llm_registry_arc.router())
                        .or_else(|_| llm_registry_arc.default())
                        .expect("At least one LLM required for transition evaluator")
                });
                Arc::new(LLMTransitionEvaluator::new(eval_llm))
            });
            agent = agent.with_state_machine(Arc::new(state_machine), evaluator);
        }

        // Configure context manager from spec or builder
        if let Some(context_manager) = self.context_manager {
            agent = agent.with_context_manager(context_manager);
        } else if let Some(ref spec) = self.spec
            && !spec.context.is_empty()
        {
            let context_manager = ContextManager::new(
                spec.context.clone(),
                spec.name.clone(),
                spec.version.clone(),
            );
            agent = agent.with_context_manager(Arc::new(context_manager));
        }

        // Configure parallel tools and streaming from spec
        if let Some(ref spec) = self.spec {
            agent = agent.with_parallel_tools(spec.parallel_tools.clone());
            let streaming_config = self
                .streaming
                .clone()
                .unwrap_or_else(|| spec.streaming.clone());
            agent = agent.with_streaming(streaming_config);

            agent = agent.with_runtime_config(spec.runtime.clone());

            // Configure memory token budget if specified
            if let Some(ref budget) = spec.memory.token_budget {
                agent = agent.with_memory_token_budget(budget.clone());
            }

            // Configure storage from spec if not explicitly set
            if self.storage_config.is_none() && spec.has_storage() {
                agent = agent.with_storage_config(spec.storage.clone());
            }
        }

        // Configure storage from builder
        if let Some(storage_config) = self.storage_config {
            agent = agent.with_storage_config(storage_config);
        }
        if let Some(storage) = self.storage {
            agent = agent.with_storage(storage);
        }

        // Wire spawner handles into the agent so CLI can access registry.
        if let (Some(spawner), Some(registry)) = (self.spawner, self.spawner_registry) {
            agent = agent.with_spawner_handles(spawner, registry);
        }

        // Configure hooks
        if let Some(manager) = observability_manager {
            agent = agent.with_observability(Arc::clone(&manager));
            let observability_hooks: Arc<dyn AgentHooks> =
                Arc::new(ObservabilityHooks::new(manager));
            let hooks: Arc<dyn AgentHooks> = if let Some(user_hooks) = self.hooks {
                Arc::new(
                    CompositeHooks::new()
                        .add(user_hooks)
                        .add(observability_hooks),
                )
            } else {
                observability_hooks
            };
            agent = agent.with_hooks(hooks);
        } else if let Some(hooks) = self.hooks {
            agent = agent.with_hooks(hooks);
        }

        // Configure HITL from spec or builder
        if let Some(hitl_engine) = self.hitl_engine {
            let handler = self
                .approval_handler
                .unwrap_or_else(|| Arc::new(RejectAllHandler::new()));
            agent = agent.with_hitl(hitl_engine, handler);
        } else if let Some(ref spec) = self.spec
            && let Some(ref hitl_config) = spec.hitl
        {
            let hitl_engine = HITLEngine::new(hitl_config.clone());
            let handler = self
                .approval_handler
                .unwrap_or_else(|| Arc::new(RejectAllHandler::new()));
            agent = agent.with_hitl(hitl_engine, handler);
        }

        if let Some(reasoning) = self.reasoning {
            agent = agent.with_reasoning(reasoning);
        } else if let Some(ref spec) = self.spec {
            agent = agent.with_reasoning(spec.reasoning.clone());
        }

        if let Some(reflection) = self.reflection {
            agent = agent.with_reflection(reflection);
        } else if let Some(ref spec) = self.spec {
            agent = agent.with_reflection(spec.reflection.clone());
        }

        // Configure disambiguation from spec
        if let Some(ref spec) = self.spec
            && spec.disambiguation.is_enabled()
        {
            agent = agent.with_disambiguation(spec.disambiguation.clone());
        }

        // Wire persona manager into the agent (created earlier before tools_arc).
        if let Some(pm) = persona_manager {
            agent = agent.with_persona(pm);
        }

        if let Some(relationship_manager) = relationship_manager {
            agent = agent.with_relationships(relationship_manager);
        }

        // Store actor memory and facts configs on the agent now.
        // The actual FactStore and extractor are created lazily in init_storage()
        // once the storage backend is available. This avoids the sync/async
        // mismatch that caused the builder to silently skip facts setup when
        // storage was not yet initialized at build() time.
        if let Some(session) = session_config {
            agent.initialize_session_metadata(session);
        }
        if actor_memory_config.is_some() || facts_config.is_some() {
            agent = agent.with_facts_config(actor_memory_config, facts_config);
        }

        // Install the source policy after typed component setters, which conservatively mark their numeric inputs explicit.
        agent = agent.with_task_iteration_policy(self.policies.iterations);
        agent = agent.with_image_binding(
            self.policies.images,
            self.image_binding.map(|grant| (grant.alias, grant.limits)),
        )?;
        if let Some(source) = self.configured_task_source {
            agent = agent.with_configured_task_source(source, self.configured_route)?;
        }
        let hosting = install_automatic.then_some(PreparedTaskHosting {
            config: automatic_config,
            options: self.automatic_options,
            interaction_delivery: self.task_interaction_delivery,
        });
        Ok((agent, hosting))
    }
}

impl AgentSpec {
    /// Checks standalone startup declarations, not a host-supplied registry or a restored graph.
    /// The caller resolves each child source relative to its parent or supplies fixture content.
    /// None defers a source known only at execution; live admission remains mandatory.
    pub fn validate_standalone_spawner(
        &self,
        mut read_child: impl FnMut(&str) -> std::io::Result<Option<String>>,
    ) -> Result<()> {
        use crate::spawner::spawner::{validate_child_id, validate_child_spec};
        let mut ids = std::collections::HashSet::new();
        if let Some(spawner) = &self.spawner {
            for (index, entry) in spawner.auto_spawn.iter().enumerate() {
                let field = format!("spawner.auto_spawn[{index}]");
                validate_child_id(&entry.id).map_err(|_| {
                    AgentError::InvalidSpec(format!("{field}.id: invalid child ID"))
                })?;
                if !ids.insert(entry.id.as_str()) {
                    return Err(AgentError::InvalidSpec(format!(
                        "{field}.id: duplicate child ID '{}'",
                        entry.id
                    )));
                }
                let context = format!("{field}.agent ({}, {})", entry.id, entry.agent);
                let Some(source) = read_child(&entry.agent).map_err(|error| {
                    AgentError::InvalidSpec(format!("{context}: {}", error.kind()))
                })?
                else {
                    continue;
                };
                // A parser error may quote unrelated file contents. Never echo the raw input.
                let child =
                    crate::spec::PreparedAgentSpec::from_yaml_strict(&source).map_err(|_| {
                        AgentError::InvalidSpec(format!(
                            "{context}: invalid child YAML or unknown field"
                        ))
                    })?;
                validate_child_spec(&entry.id, child.spec())
                    .map_err(|error| AgentError::InvalidSpec(format!("{context}: {error}")))?;
            }
        }
        if let Some(states) = &self.states {
            let mut refs = collect_orchestration_refs(&states.states, "states.states");
            refs.sort();
            for (id, state, pattern) in refs {
                if !ids.contains(id.as_str()) {
                    return Err(AgentError::InvalidSpec(format!(
                        "{state}.{pattern}: '{id}' is not declared in spawner.auto_spawn"
                    )));
                }
            }
        }
        Ok(())
    }
}

// Preserve ancestry so identically named nested states have distinct diagnostics.
fn collect_orchestration_refs(
    states: &std::collections::HashMap<String, ai_agents_state::StateDefinition>,
    parent: &str,
) -> Vec<(String, String, &'static str)> {
    let mut refs = Vec::new();

    for (name, def) in states {
        let state_name = format!("{parent}.{name}");
        if let Some(ref delegate_id) = def.delegate {
            refs.push((delegate_id.clone(), state_name.clone(), "delegate"));
        }
        if let Some(ref concurrent) = def.concurrent {
            for agent_ref in &concurrent.agents {
                refs.push((agent_ref.id().to_string(), state_name.clone(), "concurrent"));
            }
        }
        if let Some(ref gc) = def.group_chat {
            for participant in &gc.participants {
                refs.push((participant.id.clone(), state_name.clone(), "group_chat"));
            }
        }
        if let Some(ref pipeline) = def.pipeline {
            for stage in &pipeline.stages {
                refs.push((stage.id().to_string(), state_name.clone(), "pipeline"));
            }
        }
        if let Some(ref handoff) = def.handoff {
            refs.push((handoff.initial_agent.clone(), state_name.clone(), "handoff"));
            for agent_id in &handoff.available_agents {
                refs.push((agent_id.clone(), state_name.clone(), "handoff"));
            }
        }

        // Recurse into sub-states.
        if let Some(ref sub_states) = def.states {
            refs.extend(collect_orchestration_refs(
                sub_states,
                &format!("{state_name}.states"),
            ));
        }
    }

    refs
}

impl Default for AgentBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_builder_new() {
        let builder = AgentBuilder::new();
        assert!(builder.spec.is_none());
        assert!(builder.system_prompt.is_none());
    }

    #[test]
    fn test_builder_from_yaml() {
        let yaml = r#"
name: TestAgent
system_prompt: "You are helpful."
llm:
  provider: openai
  model: gpt-4
"#;
        let builder = AgentBuilder::from_yaml(yaml).unwrap();
        assert!(builder.spec.is_some());
        assert_eq!(builder.spec.as_ref().unwrap().name, "TestAgent");
    }

    #[test]
    fn test_builder_from_yaml_rejects_nested_unknown_path() {
        let yaml = r#"
name: TestAgent
system_prompt: test
runtime:
  optimization:
    max_parallel_runtime_task: 4
"#;
        let error = match AgentBuilder::from_yaml(yaml) {
            Ok(_) => panic!("expected strict parse failure"),
            Err(error) => error.to_string(),
        };
        assert!(
            error.contains("runtime.optimization.max_parallel_runtime_task"),
            "{error}"
        );
    }

    #[test]
    fn test_feature_override_single_llm_builder_path() {
        let yaml = r#"
name: LocalAgent
system_prompt: "You are helpful."
llm:
  provider: ollama
  model: llama3.1
  function_calling: true
"#;
        let builder = AgentBuilder::from_yaml(yaml)
            .unwrap()
            .auto_configure_llms()
            .unwrap();

        let llm = builder.llm.as_ref().unwrap();
        assert!(llm.supports(LLMFeature::FunctionCalling));
    }

    #[test]
    fn test_feature_override_named_llms_builder_path() {
        let yaml = r#"
name: LocalAgent
system_prompt: "You are helpful."
llms:
  default:
    provider: openai-compatible
    model: qwen3:8b
    base_url: http://localhost:11434/v1
    json_mode: true
llm:
  default: default
"#;
        let builder = AgentBuilder::from_yaml(yaml)
            .unwrap()
            .auto_configure_llms()
            .unwrap();

        let registry = builder.llm_registry.as_ref().unwrap();
        let llm = registry.get("default").unwrap();
        assert!(llm.supports(LLMFeature::JsonMode));
    }

    #[test]
    fn test_builder_from_yaml_with_tool_security() {
        let yaml = r#"
name: SecureAgent
system_prompt: "You are helpful."
llm:
  provider: openai
  model: gpt-4
max_context_tokens: 8192
error_recovery:
  default:
    max_retries: 5
tool_security:
  enabled: true
  tools:
    http:
      rate_limit: 10
"#;
        let builder = AgentBuilder::from_yaml(yaml).unwrap();
        assert!(builder.spec.is_some());
        let spec = builder.spec.as_ref().unwrap();
        assert_eq!(spec.max_context_tokens, 8192);
        assert_eq!(spec.error_recovery.default.max_retries, 5);
        assert!(spec.tool_security.enabled);
    }

    #[test]
    fn test_builder_from_yaml_rejects_zero_max_results() {
        let yaml = r#"
name: SecureAgent
system_prompt: "You are helpful."
tool_security:
  enabled: true
  tools:
    web_search:
      max_results: 0
"#;
        let error = AgentBuilder::from_yaml(yaml).err().unwrap();
        assert!(
            error
                .to_string()
                .contains("tool_security.tools.web_search.max_results must be greater than 0")
        );
    }

    #[test]
    fn test_builder_from_yaml_with_skills() {
        let yaml = r#"
name: SkillAgent
system_prompt: "You are helpful."
llm:
  provider: openai
  model: gpt-4
skills:
  - id: greeting
    description: "Greet users"
    trigger: "When user says hello"
    steps:
      - prompt: "Hello!"
"#;
        let builder = AgentBuilder::from_yaml(yaml).unwrap();
        assert!(builder.spec.is_some());
        assert!(!builder.spec.as_ref().unwrap().skills.is_empty());
    }

    #[test]
    fn test_builder_from_spec() {
        let spec = AgentSpec {
            name: "test".to_string(),
            version: "1.0".to_string(),
            description: Some("Test agent".to_string()),
            system_prompt: "You are helpful".to_string(),
            ..Default::default()
        };

        let builder = AgentBuilder::from_spec(spec);
        assert!(builder.spec.is_some());
        assert_eq!(builder.system_prompt, Some("You are helpful".to_string()));
    }

    // Omitted enabled defaults to true, but an explicit opt-out must retain its original value.
    #[test]
    fn parallel_tools_yaml_validates_the_effective_limit() {
        let yaml = "name: Test\nsystem_prompt: test\nparallel_tools:\n  max_parallel: 0\n";
        for suffix in ["", "  enabled: true\n"] {
            assert!(
                matches!(AgentBuilder::from_yaml(&format!("{yaml}{suffix}")),
                Err(AgentError::InvalidSpec(message)) if message.contains("parallel_tools.max_parallel"))
            );
        }
        let builder = AgentBuilder::from_yaml(&format!("{yaml}  enabled: false\n")).unwrap();
        let mut spec = *builder.spec.unwrap();
        assert_eq!(spec.parallel_tools.max_parallel, 0);
        spec.parallel_tools.enabled = true;
        assert!(spec.validate().is_err());
    }

    // Direct Rust specs need the same rejection even without hierarchical routing or YAML parsing.
    #[tokio::test]
    async fn parallel_tools_reject_invalid_spec_before_host_preparation() {
        let model = Arc::new(ai_agents_llm::mock::MockLLMProvider::new("test"));
        let builder = || {
            let mut spec = AgentSpec::default();
            spec.parallel_tools.max_parallel = 0;
            AgentBuilder::from_spec(spec).llm(model.clone())
        };
        for error in [
            builder().build().err(),
            builder().build_task_host().await.err(),
            builder().auto_configure_llms().err(),
            builder().auto_configure_features().err(),
            builder().auto_configure_mcp().await.err(),
            builder().auto_configure_spawner().await.err(),
        ] {
            assert!(
                matches!(error, Some(AgentError::InvalidSpec(message)) if message.contains("parallel_tools.max_parallel"))
            );
        }
        assert_eq!(model.call_count(), 0);
    }

    #[test]
    fn test_builder_rejects_invalid_programmatic_tool_security() {
        use ai_agents_llm::mock::MockLLMProvider;

        let mut spec = AgentSpec::default();
        spec.tool_security.tools.insert(
            "web_search".to_string(),
            ai_agents_tools::ToolPolicyConfig {
                max_results: Some(0),
                ..Default::default()
            },
        );

        let error = AgentBuilder::from_spec(spec)
            .llm(Arc::new(MockLLMProvider::new("test")))
            .build()
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("max_results must be greater than 0")
        );
    }

    #[test]
    fn test_builder_from_spec_with_base_dir_preserves_mutations() {
        let yaml = r#"
name: OriginalAgent
system_prompt: "Original prompt"
max_iterations: 10
llm:
  provider: openai
  model: gpt-4
"#;
        let mut spec = *AgentBuilder::from_yaml(yaml).unwrap().spec.unwrap();
        spec.name = "RewrittenAgent".to_string();
        spec.system_prompt = "Rewritten prompt".to_string();
        spec.max_iterations = 37;
        let base_dir = PathBuf::from("rewritten-agent-dir");

        let builder = AgentBuilder::from_spec_with_base_dir(spec, &base_dir);

        let stored_spec = builder.spec.as_ref().unwrap();
        assert_eq!(stored_spec.name, "RewrittenAgent");
        assert_eq!(stored_spec.system_prompt, "Rewritten prompt");
        assert_eq!(stored_spec.max_iterations, 37);
        assert_eq!(builder.system_prompt.as_deref(), Some("Rewritten prompt"));
        assert_eq!(builder.max_iterations, Some(37));
        assert_eq!(builder.yaml_dir.as_deref(), Some(base_dir.as_path()));
    }

    // A standalone diagnostic must not turn a host-supplied registry into a mandatory YAML declaration.
    #[tokio::test]
    async fn host_registry_is_independent_of_standalone_file_validation() {
        use crate::spawner::{AgentRegistry, AgentSpawner, SpawnedAgent};
        use ai_agents_llm::mock::MockLLMProvider;
        let parent = AgentSpec::from_yaml_strict("name: Parent\nsystem_prompt: test\nstates: {initial: help, states: {help: {delegate: worker}}}\n").unwrap();
        parent.validate().unwrap();
        assert!(
            parent
                .validate_standalone_spawner(|_| panic!("no declared files"))
                .is_err()
        );
        let child = AgentSpec::from_yaml_strict("name: Child\nsystem_prompt: test\n").unwrap();
        let registry = Arc::new(AgentRegistry::new());
        let model = Arc::new(MockLLMProvider::new("host"));
        let worker = AgentBuilder::from_spec(child.clone())
            .llm(model.clone())
            .build()
            .unwrap();
        registry
            .register(SpawnedAgent::from_runtime("worker".into(), worker, child))
            .await
            .unwrap();
        let agent = AgentBuilder::from_spec(parent)
            .llm(model.clone())
            .build()
            .unwrap()
            .with_spawner_handles(Arc::new(AgentSpawner::new()), registry);
        assert!(agent.spawner_registry().unwrap().contains("worker"));
        assert_eq!(model.call_count(), 0);
    }

    #[tokio::test]
    async fn test_builder_from_spec_with_base_dir_resolves_spawner_paths() {
        use ai_agents_llm::mock::MockLLMProvider;

        let base_dir = std::env::temp_dir().join(format!(
            "ai-agents-builder-base-dir-{}",
            uuid::Uuid::new_v4()
        ));
        let templates_dir = base_dir.join("templates");
        let agents_dir = base_dir.join("agents");
        std::fs::create_dir_all(&templates_dir).unwrap();
        std::fs::create_dir_all(&agents_dir).unwrap();

        let template_content = "name: {{ name }}\nsystem_prompt: Template prompt\n";
        std::fs::write(templates_dir.join("worker.yaml"), template_content).unwrap();
        std::fs::write(
            agents_dir.join("child.yaml"),
            r#"
name: ChildAgent
system_prompt: "Child prompt"
llm:
  provider: definitely-not-a-provider
  model: unavailable
"#,
        )
        .unwrap();

        let yaml = r#"
name: ParentAgent
system_prompt: "Parent prompt"
llm:
  provider: openai
  model: gpt-4
spawner:
  shared_llms: true
  templates:
    worker:
      path: templates/worker.yaml
  auto_spawn:
    - id: child
      agent: agents/child.yaml
"#;
        let spec = *AgentBuilder::from_yaml(yaml).unwrap().spec.unwrap();

        let builder = AgentBuilder::from_spec_with_base_dir(spec, &base_dir)
            .llm(Arc::new(MockLLMProvider::new("test")))
            .auto_configure_spawner()
            .await
            .unwrap();

        let template = builder
            .spawner
            .as_ref()
            .unwrap()
            .templates()
            .get("worker")
            .unwrap();
        assert_eq!(template.content, template_content);
        assert!(builder.spawner_registry.as_ref().unwrap().contains("child"));

        std::fs::remove_dir_all(base_dir).unwrap();
    }

    #[tokio::test]
    async fn test_builder_auto_spawn_fails_on_any_declared_child_error() {
        use ai_agents_llm::mock::MockLLMProvider;

        let base_dir = std::env::temp_dir().join(format!(
            "ai-agents-builder-child-failure-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&base_dir).unwrap();
        std::fs::write(
            base_dir.join("valid.yaml"),
            "name: ValidChild\nsystem_prompt: valid\n",
        )
        .unwrap();

        let yaml = r#"
name: ParentAgent
system_prompt: parent
llm:
  default: default
spawner:
  shared_llms: true
  auto_spawn:
    - id: valid
      agent: valid.yaml
    - id: missing
      agent: missing.yaml
"#;
        let spec = *AgentBuilder::from_yaml(yaml).unwrap().spec.unwrap();
        let mut registry = LLMRegistry::new();
        registry.register("default", Arc::new(MockLLMProvider::new("test")));
        registry.set_default("default");

        let error = AgentBuilder::from_spec_with_base_dir(spec, &base_dir)
            .llm_registry(registry)
            .auto_configure_spawner()
            .await
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("missing"), "{error}");
        assert!(error.contains("missing.yaml"), "{error}");

        std::fs::remove_dir_all(base_dir).unwrap();
    }

    #[test]
    fn test_builder_chain() {
        let builder = AgentBuilder::new()
            .system_prompt("Test prompt")
            .max_iterations(5)
            .max_context_tokens(4096);

        assert_eq!(builder.system_prompt, Some("Test prompt".to_string()));
        assert_eq!(builder.max_iterations, Some(5));
        assert_eq!(builder.max_context_tokens, Some(4096));
    }

    #[test]
    fn test_builder_skills() {
        use ai_agents_skills::{SkillDefinition, SkillStep};

        let skill = SkillDefinition {
            autonomy: None,
            id: "test".to_string(),
            description: "Test skill".to_string(),
            trigger: "When testing".to_string(),
            steps: vec![SkillStep::Prompt {
                prompt: "Hello".to_string(),
                llm: None,
            }],
            reasoning: None,
            reflection: None,
            disambiguation: None,
        };

        let builder = AgentBuilder::new().skill(skill.clone()).skills(vec![skill]);

        assert_eq!(builder.skills.len(), 2);
    }

    #[test]
    fn test_builder_from_yaml_with_states() {
        let yaml = r#"
name: StatefulAgent
system_prompt: "You are helpful."
llm:
  provider: openai
  model: gpt-4
states:
  initial: greeting
  states:
    greeting:
      prompt: "Welcome!"
      transitions:
        - to: support
          when: "user needs help"
    support:
      prompt: "How can I help?"
"#;
        let builder = AgentBuilder::from_yaml(yaml).unwrap();
        assert!(builder.spec.is_some());
        let spec = builder.spec.as_ref().unwrap();
        assert!(spec.has_states());
        assert!(spec.states.is_some());
        let states = spec.states.as_ref().unwrap();
        assert_eq!(states.initial, "greeting");
        assert_eq!(states.states.len(), 2);
    }

    #[test]
    fn test_builder_from_yaml_with_context() {
        let yaml = r#"
name: ContextAgent
system_prompt: "Hello, {{ context.user.name }}!"
llm:
  provider: openai
  model: gpt-4
context:
  user:
    type: runtime
    required: true
  time:
    type: builtin
    source: datetime
    refresh: per_turn
"#;
        let builder = AgentBuilder::from_yaml(yaml).unwrap();
        assert!(builder.spec.is_some());
        let spec = builder.spec.as_ref().unwrap();
        assert!(spec.has_context());
        assert_eq!(spec.context.len(), 2);
        assert!(spec.context.contains_key("user"));
        assert!(spec.context.contains_key("time"));
    }

    #[test]
    fn test_builder_from_yaml_with_full_v04_features() {
        let yaml = r#"
name: FullFeaturedAgent
version: "0.4.0"
system_prompt: |
  You are a helpful assistant.
  User: {{ context.user.name }}
  Language: {{ context.user.language }}
llm:
  provider: openai
  model: gpt-4
context:
  user:
    type: runtime
    required: true
    default:
      name: "Guest"
      language: "en"
  time:
    type: builtin
    source: datetime
    refresh: per_turn
states:
  initial: greeting
  states:
    greeting:
      prompt: "Welcome to our service!"
      prompt_mode: append
      transitions:
        - to: support
          when: "user needs help"
          auto: true
          priority: 10
    support:
      prompt: "I'm here to help you."
      max_turns: 5
      timeout_to: escalation
      transitions:
        - to: closing
          when: "issue resolved"
          auto: true
    escalation:
      prompt: "Let me connect you with a human agent."
    closing:
      prompt: "Thank you for using our service!"
"#;
        let builder = AgentBuilder::from_yaml(yaml).unwrap();
        assert!(builder.spec.is_some());
        let spec = builder.spec.as_ref().unwrap();

        // Check context
        assert!(spec.has_context());
        assert_eq!(spec.context.len(), 2);

        // Check states
        assert!(spec.has_states());
        let states = spec.states.as_ref().unwrap();
        assert_eq!(states.initial, "greeting");
        assert_eq!(states.states.len(), 4);

        // Check greeting state details
        let greeting = states.states.get("greeting").unwrap();
        assert!(greeting.prompt.is_some());
        assert_eq!(greeting.transitions.len(), 1);
        assert_eq!(greeting.transitions[0].to, "support");
        assert!(greeting.transitions[0].auto);

        // Check support state has timeout
        let support = states.states.get("support").unwrap();
        assert_eq!(support.max_turns, Some(5));
        assert_eq!(support.timeout_to, Some("escalation".to_string()));
    }

    #[test]
    fn test_builder_from_yaml_with_hitl() {
        let yaml = r#"
name: HITLAgent
system_prompt: "You are a secure assistant."
llm:
  provider: openai
  model: gpt-4
hitl:
  default_timeout_seconds: 600
  on_timeout: reject
  tools:
    send_payment:
      require_approval: true
      approval_context:
        - amount
        - recipient
      approval_message: "Approve payment?"
    delete_record:
      require_approval: true
  conditions:
    - name: high_value
      when: "amount > 1000"
      require_approval: true
      approval_message: "High value transaction"
  states:
    escalation:
      on_enter: require_approval
      approval_message: "Escalate to human?"
"#;
        let builder = AgentBuilder::from_yaml(yaml).unwrap();
        assert!(builder.spec.is_some());
        let spec = builder.spec.as_ref().unwrap();

        assert!(spec.has_hitl());
        let hitl = spec.hitl.as_ref().unwrap();
        assert_eq!(hitl.default_timeout_seconds, 600);
        assert_eq!(hitl.tools.len(), 2);
        assert!(hitl.tools.get("send_payment").unwrap().require_approval);
        assert_eq!(hitl.conditions.len(), 1);
        assert_eq!(hitl.conditions[0].name, "high_value");
        assert_eq!(hitl.states.len(), 1);
    }

    #[test]
    fn test_builder_from_yaml_with_compacting_memory() {
        let yaml = r#"
name: CompactingAgent
system_prompt: "You are a helpful assistant."
memory:
  type: compacting
  max_messages: 100
  max_recent_messages: 20
  compress_threshold: 15
  summarize_batch_size: 5
  summarizer_llm: router
llm:
  provider: openai
  model: gpt-4
"#;
        let builder = AgentBuilder::from_yaml(yaml).unwrap();
        assert!(builder.spec.is_some());
        let spec = builder.spec.as_ref().unwrap();

        assert!(spec.memory.is_compacting());
        assert_eq!(spec.memory.max_recent_messages, Some(20));
        assert_eq!(spec.memory.compress_threshold, Some(15));
        assert_eq!(spec.memory.summarize_batch_size, Some(5));
        assert_eq!(spec.memory.summarizer_llm, Some("router".to_string()));

        let compacting_config = spec.memory.to_compacting_config();
        assert_eq!(compacting_config.max_recent_messages, 20);
        assert_eq!(compacting_config.compress_threshold, 15);
        assert_eq!(compacting_config.summarize_batch_size, 5);
    }

    #[test]
    fn test_builder_from_yaml_with_token_budget() {
        let yaml = r#"
name: BudgetAgent
system_prompt: "You are a helpful assistant."
memory:
  type: compacting
  max_messages: 100
  token_budget:
    total: 8192
    allocation:
      summary: 2048
      recent_messages: 4096
      facts: 1024
    overflow_strategy: summarize_more
    warn_at_percent: 75
llm:
  provider: openai
  model: gpt-4
"#;
        let builder = AgentBuilder::from_yaml(yaml).unwrap();
        assert!(builder.spec.is_some());
        let spec = builder.spec.as_ref().unwrap();

        assert!(spec.memory.token_budget.is_some());
        let budget = spec.memory.token_budget.as_ref().unwrap();
        assert_eq!(budget.total, 8192);
        assert_eq!(budget.allocation.summary, 2048);
        assert_eq!(budget.allocation.recent_messages, 4096);
        assert_eq!(budget.allocation.facts, 1024);
        assert_eq!(budget.warn_at_percent, 75);
    }

    #[test]
    fn test_builder_from_yaml_with_overflow_strategies() {
        use ai_agents_memory::OverflowStrategy;

        let yaml = r#"
name: TruncateAgent
system_prompt: "You are helpful."
memory:
  type: compacting
  token_budget:
    total: 4096
    overflow_strategy: truncate_oldest
llm:
  provider: openai
  model: gpt-4
"#;
        let builder = AgentBuilder::from_yaml(yaml).unwrap();
        let budget = builder
            .spec
            .as_ref()
            .unwrap()
            .memory
            .token_budget
            .as_ref()
            .unwrap();
        assert_eq!(budget.overflow_strategy, OverflowStrategy::TruncateOldest);

        let yaml = r#"
name: ErrorAgent
system_prompt: "You are helpful."
memory:
  type: compacting
  token_budget:
    total: 4096
    overflow_strategy: error
llm:
  provider: openai
  model: gpt-4
"#;
        let builder = AgentBuilder::from_yaml(yaml).unwrap();
        let budget = builder
            .spec
            .as_ref()
            .unwrap()
            .memory
            .token_budget
            .as_ref()
            .unwrap();
        assert_eq!(budget.overflow_strategy, OverflowStrategy::Error);
    }

    #[test]
    fn test_builder_from_yaml_with_storage_file() {
        let yaml = r#"
name: PersistentAgent
system_prompt: "You are helpful."
llm:
  provider: openai
  model: gpt-4
storage:
  type: file
  path: "./data/sessions"
"#;
        let builder = AgentBuilder::from_yaml(yaml).unwrap();
        let spec = builder.spec.as_ref().unwrap();
        assert!(spec.has_storage());
        assert!(spec.storage.is_file());
        assert_eq!(spec.storage.get_path(), Some("./data/sessions"));
    }

    #[test]
    fn test_builder_from_yaml_with_storage_sqlite() {
        let yaml = r#"
name: PersistentAgent
system_prompt: "You are helpful."
llm:
  provider: openai
  model: gpt-4
storage:
  type: sqlite
  path: "./data/sessions.db"
"#;
        let builder = AgentBuilder::from_yaml(yaml).unwrap();
        let spec = builder.spec.as_ref().unwrap();
        assert!(spec.has_storage());
        assert!(spec.storage.is_sqlite());
    }

    #[test]
    fn test_builder_from_yaml_with_storage_redis() {
        let yaml = r#"
name: PersistentAgent
system_prompt: "You are helpful."
llm:
  provider: openai
  model: gpt-4
storage:
  type: redis
  url: "redis://localhost:6379"
  prefix: "myagent:"
  ttl_seconds: 86400
"#;
        let builder = AgentBuilder::from_yaml(yaml).unwrap();
        let spec = builder.spec.as_ref().unwrap();
        assert!(spec.has_storage());
        assert!(spec.storage.is_redis());
        assert_eq!(spec.storage.get_prefix(), "myagent:");
        assert_eq!(spec.storage.get_ttl(), Some(86400));
    }

    #[test]
    fn test_builder_no_storage_by_default() {
        let yaml = r#"
name: SimpleAgent
system_prompt: "You are helpful."
llm:
  provider: openai
  model: gpt-4
"#;
        let builder = AgentBuilder::from_yaml(yaml).unwrap();
        let spec = builder.spec.as_ref().unwrap();
        assert!(!spec.has_storage());
    }

    #[test]
    fn test_build_fails_on_missing_declared_tool() {
        use ai_agents_llm::mock::MockLLMProvider;

        let yaml = r#"
name: ToolAgent
system_prompt: "You are helpful."
llm:
  provider: openai
  model: gpt-4
tools:
  - name: lookup_order
  - name: calculator
"#;
        let llm = Arc::new(MockLLMProvider::new("test"));
        let result = AgentBuilder::from_yaml(yaml)
            .unwrap()
            .llm(llm)
            .auto_configure_features()
            .unwrap()
            // NOT registering lookup_order — should fail
            .build();

        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("lookup_order"),
            "error should name the missing tool: {}",
            err
        );
        // calculator is built-in, so it should NOT appear in the error
        assert!(
            !err.contains("calculator"),
            "calculator is registered, should not be missing: {}",
            err
        );
    }

    #[test]
    fn test_build_succeeds_when_declared_tool_is_registered() {
        use ai_agents_core::Tool;
        use ai_agents_llm::mock::MockLLMProvider;

        struct FakeTool;
        #[async_trait::async_trait]
        impl Tool for FakeTool {
            fn id(&self) -> &str {
                "lookup_order"
            }
            fn name(&self) -> &str {
                "Order Lookup"
            }
            fn description(&self) -> &str {
                "Look up an order"
            }
            fn input_schema(&self) -> serde_json::Value {
                serde_json::json!({})
            }
            async fn execute(
                &self,
                _args: serde_json::Value,
                _ctx: ai_agents_core::ToolExecutionContext,
            ) -> ai_agents_core::ToolResult {
                ai_agents_core::ToolResult::ok("ok")
            }
        }

        let yaml = r#"
name: ToolAgent
system_prompt: "You are helpful."
llm:
  provider: openai
  model: gpt-4
tools:
  - name: lookup_order
  - name: calculator
"#;
        let llm = Arc::new(MockLLMProvider::new("test"));
        let result = AgentBuilder::from_yaml(yaml)
            .unwrap()
            .llm(llm)
            .auto_configure_features()
            .unwrap()
            .tool(Arc::new(FakeTool))
            .build();

        assert!(
            result.is_ok(),
            "build should succeed when all declared tools are registered: {:?}",
            result.err()
        );
    }

    #[test]
    fn test_spawner_config_deserializes_shared_storage() {
        let yaml = r#"
name: TestAgent
system_prompt: "Test"
llm:
  provider: openai
  model: gpt-4
spawner:
  shared_llms: true
  shared_storage:
    type: sqlite
    path: ./data/test.db
  max_agents: 5
"#;
        let builder = AgentBuilder::from_yaml(yaml).unwrap();
        let spec = builder.spec.as_ref().unwrap();
        let sc = spec.spawner.as_ref().unwrap();
        assert!(sc.shared_storage.is_some());
        assert!(sc.shared_storage.as_ref().unwrap().is_sqlite());
    }

    #[test]
    fn test_build_succeeds_with_no_tools_declared() {
        use ai_agents_llm::mock::MockLLMProvider;

        let yaml = r#"
name: SimpleAgent
system_prompt: "You are helpful."
llm:
  provider: openai
  model: gpt-4
"#;
        let llm = Arc::new(MockLLMProvider::new("test"));
        let result = AgentBuilder::from_yaml(yaml)
            .unwrap()
            .llm(llm)
            .auto_configure_features()
            .unwrap()
            .build();

        assert!(
            result.is_ok(),
            "no tools: section means no validation needed: {:?}",
            result.err()
        );
    }
}
