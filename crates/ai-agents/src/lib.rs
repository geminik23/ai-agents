//! # AI Agents Framework
//!
//! **One YAML = Any Agent.** A Rust framework for building AI agents from a single YAML
//! specification. No code required for common use cases.
//!
//! # Quick Start
//!
//! ### From YAML
//!
//! ```rust,ignore
//! use ai_agents::{Agent, AgentBuilder};
//!
//! #[tokio::main]
//! async fn main() -> ai_agents::Result<()> {
//!     let agent = AgentBuilder::from_yaml_file("agent.yaml")?
//!         .auto_configure_llms()?
//!         .auto_configure_features()?
//!         .auto_configure_mcp().await?
//!         .auto_configure_spawner().await?
//!         .build()?;
//!
//!     let response = agent.chat("Hello!").await?;
//!     println!("{}", response.content);
//!     Ok(())
//! }
//! ```
//!
//! ### From Rust API
//!
//! ```rust,ignore
//! use ai_agents::{Agent, AgentBuilder, UnifiedLLMProvider, ProviderType};
//! use std::sync::Arc;
//!
//! #[tokio::main]
//! async fn main() -> ai_agents::Result<()> {
//!     let llm = UnifiedLLMProvider::from_spec_config(
//!         ProviderType::OpenAI,
//!         "gpt-6.1-terra",
//!         None, // Read OPENAI_API_KEY from the environment.
//!         None,
//!         ai_agents::llm::LLMConfig {
//!             temperature: None,
//!             top_p: None,
//!             ..Default::default()
//!         }
//!         .with_extra("protocol", "responses".into())
//!         .with_reasoning_effort("low"),
//!     )?;
//!
//!     let agent = AgentBuilder::new()
//!         .system_prompt("You are a helpful assistant.")
//!         .llm(Arc::new(llm))
//!         .build()?;
//!
//!     let response = agent.chat("Hello!").await?;
//!     println!("{}", response.content);
//!     Ok(())
//! }
//! ```
//!
//! # Modules
//!
//! | Module | Description |
//! |--------|-------------|
//! | [`agent`] | Agent builder, runtime, streaming, and response types |
//! | [`llm`] | LLM providers and registry |
//! | [`memory`] | Conversation memory with compression and token budgeting |
//! | [`tools`] | Built-in tools and extensible tool registry |
//! | [`state`] | Hierarchical state machine with LLM-evaluated transitions |
//! | [`context`] | Dynamic context injection from multiple sources |
//! | [`skill`] | Reusable workflows with LLM-based intent routing |
//! | [`hitl`] | Human-in-the-loop approval system |
//! | [`reasoning`] | Chain-of-thought, ReAct, plan-and-execute modes |
//! | [`disambiguation`] | Intent ambiguity detection and clarification |
//! | [`persistence`] | SQLite, Redis, and file storage backends |
//! | [`process`] | Input/output processing pipeline |
//! | [`recovery`] | Error recovery with retry and fallback strategies |
//! | [`hooks`] | Lifecycle event hooks for logging, metrics, monitoring |
//! | [`spec`] | YAML agent specification types |
//! | [`template`] | Template loading with Jinja2 rendering and inheritance |
//! | [`spawner`] | Dynamic agent spawning, registry, and inter-agent messaging |
//! | [`observability`] | Latency, token, cost, trace, and export metrics |
//!
//! # Feature Flags
//!
//! | Flag | Description |
//! |------|-------------|
//! | `sqlite` | SQLite storage backend |
//! | `redis-storage` | Redis storage backend |
//! | `http-context` | HTTP context source for dynamic context injection |
//! | `full-storage` | All storage backends (`sqlite` + `redis-storage`) |
//! | `full` | All optional features enabled |

/// Development task execution, scoped YAML entry, foreground hosting and explicit prepared recovery.
/// These APIs are unreleased; configured hosts support prepared process restart while arbitrary in-flight restoration remains unavailable.
/// Explicit safe-pause reconstruction uses installed host bindings and never consumes the pending response or takes over abandoned Running work.
/// The host must authenticate restoration review separately before using the newly advertised pending request and revision.
/// Opted-in persistence uses with_restore_host and restore_on_start; startup never consumes a pending decision or adopts an abandoned owner.
/// Explicit reviewed recovery preserves interrupted usage and uncertain commitments; restore_cancelled reconstructs only for typed cleanup.
///
/// ```no_run
/// use ai_agents::autonomy::{AutonomyRunner, TaskRestoreHost, TaskRestoreRequest, TaskRunResult, TaskRunStore};
/// use std::sync::Arc;
///
/// async fn reconstruct(
///     request: TaskRestoreRequest,
///     store: Arc<dyn TaskRunStore>,
///     host: Arc<dyn TaskRestoreHost>,
/// ) -> ai_agents::Result<(AutonomyRunner, TaskRunResult)> {
///     // The request must identify an explicitly prepared safe pause, not a guessed latest run.
///     let (runner, paused) = AutonomyRunner::restore_paused(request, store, host).await?;
///     let _review = runner.restoration_review(&paused.run.key.run_id).await?;
///     // Deliver this review to the authenticated host; do not treat reconstruction as an approval.
///     Ok((runner, paused))
/// }
/// ```
///
/// Managed actor maintenance and speculative alternatives reuse the same live owner and invocation ledger.
/// Custom callbacks and storage consumers opt in with their actual captured provider handles; an empty list certifies no hidden model work, not an execution grant.
/// Root/child entry settles earlier ordinary maintenance before ownership; spawned callbacks preserve child attribution and optional failure policy.
/// Managed providers, tools, resumed messages and maintenance recheck continuing result eligibility across settlement acknowledgement.
/// Actual effects and consumed attempts remain recorded; late results cannot supply completion credit and unknown cleanup remains protected.
/// Reserved runtimes reject actor deletion and ordinary session rebinding; set_session_metadata now returns an ownership-aware Result.
/// Reviewed branch observations follow actual adoption and state commit; they neither grant effects nor supply completion credit from discarded content.
///
/// ```
/// use ai_agents::{AgentHooks, LLMProvider};
/// use std::sync::Arc;
///
/// struct CallerOwnedAudit;
/// impl AgentHooks for CallerOwnedAudit {
///     fn task_providers(&self) -> Option<Vec<Arc<dyn LLMProvider>>> {
///         // This implementation uses only the trait's no-op callbacks and has no model or detached work.
///         Some(Vec::new())
///     }
/// }
/// let hooks: Arc<dyn AgentHooks> = Arc::new(CallerOwnedAudit);
/// assert!(hooks.task_providers().unwrap().is_empty());
/// ```
pub mod autonomy {
    pub use ai_agents_runtime::autonomy::*;
}

pub mod agent {
    pub use ai_agents_runtime::{
        Agent, AgentBuilder, AgentInfo, AgentResponse, AgentStreamEvent, AwaitBeforeNextTurn,
        BackgroundOverflowPolicy, ConversationInfo, MainResponseDraft, MaintenanceMode,
        MaintenanceTaskPolicy, ParallelToolsConfig, PostTurnOptimizationConfig, RuntimeAgent,
        RuntimeBranch, RuntimeBranchOutcome, RuntimeBranchResult, RuntimeBranchStatus,
        RuntimeCommitBehavior, RuntimeConfig, RuntimeControlHandle, RuntimeOptimizationConfig,
        RuntimeOptimizationKind, RuntimeTaskPriority, RuntimeTaskPurpose, ScheduledBranchSet,
        SkillCandidate, StreamBranchBuffer, StreamChunk, StreamingConfig, StreamingDraftResult,
        StreamingOptimizationPolicy, ToolCall, TurnActorContext, TurnBranchScheduler,
        TurnOptimizationContext,
    };
}

pub mod context {
    pub use ai_agents_context::{
        BuiltinSource, ContextManager, ContextProvider, ContextSource, RefreshPolicy,
        ScopedInstructionFiles, TemplateRenderer,
    };
}

pub mod error {
    pub use ai_agents_core::{AgentError, Result};
}

pub mod dot_path {
    pub use ai_agents_core::{get_dot_path, get_dot_path_from_map, set_dot_path};
}

pub mod hitl {
    pub use ai_agents_hitl::{
        ApprovalCondition, ApprovalHandler, ApprovalMessage, ApprovalRequest,
        ApprovalResolvedOutcome, ApprovalResult, ApprovalTrigger, AutoApproveHandler,
        CallbackHandler, HITLCheckResult, HITLConfig, HITLEngine, LlmGenerateConfig,
        LocalizedHandler, MessageLanguageConfig, MessageLanguageStrategy, MessageResolver,
        RejectAllHandler, StateApprovalConfig, StateApprovalTrigger, TimeoutAction,
        ToolApprovalConfig, create_handler, create_localized_handler, resolve_best_language,
        resolve_tool_message,
    };
}

pub mod hooks {
    pub use ai_agents_hooks::{AgentHooks, CompositeHooks, HookTimer, LoggingHooks, NoopHooks};
}

pub mod llm {
    pub use ai_agents_core::{
        ChatMessage, FinishReason, GenerationRequest, GenerationSupport, ImageRequest, ImageStream,
        InputPart, LLMCapability, LLMChunk, LLMConfig, LLMError, LLMFeature, LLMProvider,
        LLMResponse, LLMToolDefinition, LLMToolRequest, MessageProvenance, NativeCallBinding,
        NativeProviderState, NativeProviderTarget, Role, TaskContext, TokenUsage, ToolChoice,
        ToolSelection,
    };
    pub use ai_agents_llm::multi::MultiLLMRouter;
    pub use ai_agents_llm::routing::*;
    pub use ai_agents_llm::{BudgetSnapshot, LLMRegistry, SharedBudget, SharedBudgetLimits};

    pub mod providers {
        pub use ai_agents_llm::providers::{
            DeclaredPricing, ProviderBuilder, ProviderType, UnifiedLLMProvider,
        };
    }
}

pub mod memory {
    use std::sync::Arc;

    use ai_agents_core::LLMProvider;

    pub use ai_agents_core::{IncompleteNativeExchange, MemorySnapshot};
    pub use ai_agents_memory::{
        CompactingMemory, CompactingMemoryConfig, CompressResult, CompressionEvent,
        ConversationContext, EvictionReason, FactExtractedEvent, InMemoryStore, LLMSummarizer,
        Memory, MemoryBudgetEvent, MemoryBudgetState, MemoryCompressEvent, MemoryEvictEvent,
        MemoryTokenBudget, NoopSummarizer, OverflowStrategy, Summarizer, TokenAllocation,
        estimate_message_tokens, estimate_tokens,
    };
    pub use ai_agents_runtime::spec::{CompactionPolicy, MemoryConfig};

    pub fn create_memory(memory_type: &str, max_messages: usize) -> Arc<dyn Memory> {
        match memory_type {
            "in-memory" => Arc::new(InMemoryStore::new(max_messages)),
            "compacting" => {
                let summarizer: Arc<dyn Summarizer> = Arc::new(NoopSummarizer);
                Arc::new(CompactingMemory::with_default_config(summarizer))
            }
            _ => Arc::new(InMemoryStore::new(max_messages)),
        }
    }

    pub fn create_memory_from_config(config: &MemoryConfig) -> Arc<dyn Memory> {
        if config.is_compacting() {
            let summarizer: Arc<dyn Summarizer> = Arc::new(NoopSummarizer);
            let compacting_config = config.to_compacting_config();
            Arc::new(CompactingMemory::new(summarizer, compacting_config))
        } else {
            Arc::new(InMemoryStore::new(config.max_messages))
        }
    }

    pub fn create_memory_from_config_with_llm(
        config: &MemoryConfig,
        llm: Option<Arc<dyn LLMProvider>>,
    ) -> Arc<dyn Memory> {
        if config.is_compacting() {
            let summarizer: Arc<dyn Summarizer> = match llm {
                Some(provider) => Arc::new(LLMSummarizer::new(provider)),
                None => Arc::new(NoopSummarizer),
            };
            let compacting_config = config.to_compacting_config();
            Arc::new(CompactingMemory::new(summarizer, compacting_config))
        } else {
            Arc::new(InMemoryStore::new(config.max_messages))
        }
    }

    pub fn create_compacting_memory(
        summarizer: Arc<dyn Summarizer>,
        config: CompactingMemoryConfig,
    ) -> Arc<dyn Memory> {
        Arc::new(CompactingMemory::new(summarizer, config))
    }

    pub fn create_compacting_memory_from_config(
        summarizer: Arc<dyn Summarizer>,
        config: &MemoryConfig,
    ) -> Arc<dyn Memory> {
        let compacting_config = config.to_compacting_config();
        Arc::new(CompactingMemory::new(summarizer, compacting_config))
    }
}

pub mod persistence {
    use std::sync::Arc;

    pub use ai_agents_core::attachments;
    pub use ai_agents_core::{
        AgentSnapshot, AgentStorage, MemorySnapshot, NoopStorage, Result, SpawnedAgentEntry,
        StorageCapability,
    };
    pub use ai_agents_storage::FileAttachmentStore;
    #[cfg(feature = "sqlite")]
    pub use ai_agents_storage::SqliteStorage;
    pub use ai_agents_storage::{
        FileStorage, InMemoryTaskStorage, SessionInfo, SessionMetadata, SessionOrderBy,
        SessionQuery,
    };
    #[cfg(feature = "redis-storage")]
    pub use ai_agents_storage::{RedisSessionMeta, RedisStorage};

    pub async fn create_storage(
        config: &crate::spec::StorageConfig,
    ) -> Result<Option<Arc<dyn AgentStorage>>> {
        let storage_config = match config {
            crate::spec::StorageConfig::None => ai_agents_storage::StorageConfig::None,
            crate::spec::StorageConfig::File(fc) => ai_agents_storage::StorageConfig::File {
                path: fc.path.clone(),
            },
            crate::spec::StorageConfig::Sqlite(sc) => ai_agents_storage::StorageConfig::Sqlite {
                path: sc.path.clone(),
            },
            crate::spec::StorageConfig::Redis(rc) => ai_agents_storage::StorageConfig::Redis {
                url: rc.url.clone(),
                prefix: rc.prefix.clone(),
                ttl_seconds: rc.ttl_seconds,
            },
        };

        ai_agents_storage::create_storage(&storage_config).await
    }
}

pub mod process {
    pub use ai_agents_process::{ProcessConfig, ProcessData, ProcessProcessor};
}

pub mod recovery {
    pub use ai_agents_recovery::{
        ByRoleFilter, ErrorRecoveryConfig, FilterConfig, KeepRecentFilter, MessageFilter,
        RecoveryManager, SkipPatternFilter,
    };
}

pub mod skill {
    pub use ai_agents_skills::{
        SkillContext, SkillDefinition, SkillExecutor, SkillLoader, SkillRef, SkillRouter,
        SkillStep, StepResult,
    };
}

pub mod spec {
    pub use ai_agents_llm::routing::*;
    pub use ai_agents_observability::ObservabilityConfig;
    pub use ai_agents_runtime::spec::{
        AgentSpec, AutoSpawnEntry, CliHitlMetadata, CliHitlStyle, CliMetadata, CliPromptStyle,
        CompactionPolicy, FileStorageConfig, LLMConfig, LLMConfigOrSelector, LLMSelector,
        ManagementToolsConfig, MemoryConfig, OrchestrationToolsConfig, PreparedAgentSpec,
        RedisStorageConfig, RuntimeConfig, SpawnerConfig, SpawnerToolGrantConfig,
        SqliteStorageConfig, StorageConfig, StructuredToolEntry, TaskIterationPolicy,
        TemplateSource, ToolAliasesConfig, ToolConfig, ToolEntry,
    };
}

pub mod state {
    pub use ai_agents_state::{
        CompareOp, ContextExtractor, ContextMatcher, DelegateContextMode, GuardConditions,
        GuardOnlyEvaluator, HandoffStateConfig, LLMTransitionEvaluator, PipelineStageEntry,
        PipelineStateConfig, PromptMode, StateAction, StateConfig, StateDefinition, StateMachine,
        StateMachineSnapshot, StateMatcher, StateTransitionEvent, TimeMatcher, ToolCondition,
        ToolRef, Transition, TransitionContext, TransitionEvaluator, TransitionGuard,
        TransitionTiming,
    };
}

pub mod template {
    use std::collections::HashMap;
    use std::path::PathBuf;

    use ai_agents_template::TemplateLoader as InnerTemplateLoader;
    pub use ai_agents_template::{TemplateInheritance, TemplateRenderer};

    use crate::error::Result;
    use crate::spec::{AgentSpec, PreparedAgentSpec};

    pub struct TemplateLoader {
        inner: InnerTemplateLoader,
    }

    impl TemplateLoader {
        pub fn new() -> Self {
            Self {
                inner: InnerTemplateLoader::new(),
            }
        }

        pub fn add_search_path(&mut self, path: impl Into<PathBuf>) -> &mut Self {
            self.inner.add_search_path(path);
            self
        }

        pub fn set_variable(
            &mut self,
            key: impl Into<String>,
            value: impl Into<String>,
        ) -> &mut Self {
            self.inner.set_variable(key, value);
            self
        }

        pub fn set_variables(&mut self, vars: HashMap<String, String>) -> &mut Self {
            self.inner.set_variables(vars);
            self
        }

        pub fn get_variable(&self, key: &str) -> Option<&str> {
            self.inner.get_variable(key)
        }

        pub fn load_template(&self, name: &str) -> Result<String> {
            self.inner.load_template(name)
        }

        pub fn template_exists(&self, name: &str) -> bool {
            self.inner.template_exists(name)
        }

        pub fn search_paths(&self) -> &[PathBuf] {
            self.inner.search_paths()
        }

        pub fn variables(&self) -> &HashMap<String, String> {
            self.inner.variables()
        }

        /// Legacy projection after rendering. Omitted iteration limits become configured on typed rebuild.
        /// Prefer `load_and_prepare` to retain source presence and policies outside the typed schema.
        pub fn load_and_parse(&self, template_name: &str) -> Result<AgentSpec> {
            self.load_and_prepare(template_name)?.try_into_spec()
        }

        /// Render inheritance while retaining source-aware limits and optional policies through validated edits.
        pub fn load_and_prepare(&self, template_name: &str) -> Result<PreparedAgentSpec> {
            let renderer = TemplateRenderer::new();
            let variables = self.variables();

            let load_and_render = |name: &str| -> Result<String> {
                let content = self.load_template(name)?;
                renderer.render(&content, variables)
            };

            let rendered_root = load_and_render(template_name)?;
            let processed = TemplateInheritance::process(&rendered_root, load_and_render)?;
            let prepared = PreparedAgentSpec::from_yaml_strict(&processed)?;
            prepared.spec().validate()?;

            Ok(prepared)
        }
    }

    impl Default for TemplateLoader {
        fn default() -> Self {
            Self::new()
        }
    }

    impl AsRef<InnerTemplateLoader> for TemplateLoader {
        fn as_ref(&self) -> &InnerTemplateLoader {
            &self.inner
        }
    }

    impl From<InnerTemplateLoader> for TemplateLoader {
        fn from(inner: InnerTemplateLoader) -> Self {
            Self { inner }
        }
    }
}

pub mod persona {
    pub use ai_agents_persona::{
        EvolutionConfig, PERSONA_CHANGE_METADATA_KEY, PersonaChange, PersonaConfig,
        PersonaEvolveTool, PersonaGoals, PersonaIdentity, PersonaManager, PersonaRenderResult,
        PersonaSecret, PersonaSnapshot, PersonaTemplateRef, PersonaTemplateRegistry, PersonaTraits,
        SecretRevealCondition, VALID_EVOLVE_PATHS,
    };
}

pub mod relationships {
    pub use ai_agents_relationships::{
        AutoUpdateConfig, DimensionChange, EventEvictionStrategy, InjectionConfig, InjectionFormat,
        NotableEventsConfig, PersistenceConfig, ProposedDimensionChange, ProposedRelationshipEvent,
        Relationship, RelationshipConfig, RelationshipDimensionDefinition,
        RelationshipDimensionsConfig, RelationshipEvaluation, RelationshipEvaluator,
        RelationshipEvaluatorTrait, RelationshipEvent, RelationshipManager, RelationshipModel,
        RelationshipPerspective, RelationshipSnapshot, RelationshipUpdate, format_relationship,
        relationship_from_value, relationship_to_context_value, relationship_to_value,
    };
}

pub mod observability {
    pub use ai_agents_observability::manager::ObservabilityCursor;
    pub use ai_agents_observability::{
        AggregatedMetrics, AggregationConfig, AggregationDimension, BufferConfig, CostBreakdown,
        CostConfig, CostEstimate, CostEstimator, CostSource, CostStats, CountSource, EventStatus,
        EventType, ExportConfig, ExportFormat, ExportResult, KnownSubset, LanguageConfig,
        LatencyConfig, LatencyStats, ModelPricing, ObservabilityConfig, ObservabilityHooks,
        ObservabilityManager, ObservabilityReport, ObservationError, ObservationEvent,
        ObservationPurpose, ObservationTokenUsage, ObservedLLMProvider, ObservedTool,
        PrivacyConfig, ProviderCall, ProviderUsage, RawEventsFormat, Redactor, ReportSummary,
        SpanContext, SpanGuard, TokenBreakdown, TokenConfig, TokenStats, TokenUsageSource,
        UnknownPricePolicy, UsageCount, UsageDetails, UsageField, UsageFields, UsageOrigin,
        UsagePricing, UsageTotals, UsageWarnings, current_observation_context,
        resolve_language_from_context, stable_hash, truncate_chars, with_observation_context,
        with_observation_purpose, with_updated_observation_context,
    };
}

pub mod reasoning {
    pub use ai_agents_reasoning::{
        CriterionResult, EvaluationResult, Plan, PlanAction, PlanAvailableActions,
        PlanReflectionConfig, PlanStatus, PlanStep, PlanningConfig, ReasoningConfig,
        ReasoningMetadata, ReasoningMode, ReasoningOutput, ReflectionAttempt, ReflectionConfig,
        ReflectionMetadata, ReflectionMode, StepFailureAction, StepStatus, StringOrList,
    };
}

pub mod disambiguation {
    pub use ai_agents_disambiguation::{
        AmbiguityAspect, AmbiguityDetectionResult, AmbiguityDetector, AmbiguityType, CacheConfig,
        ClarificationConfig, ClarificationGenerator, ClarificationOption, ClarificationParseResult,
        ClarificationQuestion, ClarificationStyle, ContextConfig, DetectionConfig,
        DisambiguationConfig, DisambiguationContext, DisambiguationManager, DisambiguationResult,
        MaxAttemptsAction, SkillDisambiguationOverride, SkipCondition, StateDisambiguationOverride,
    };
}

pub mod tool_security {
    pub use ai_agents_tools::{
        CommandPolicyConfig, CommandRuleConfig, CommandTemplateConfig, DomainPolicyConfig,
        MAX_TOOL_TIMEOUT_MS, NoWritePolicyBehavior, OperationPolicyConfig, PathPolicyConfig,
        SecurityCheckResult, ToolPolicyConfig, ToolSecurityConfig, ToolSecurityEngine,
    };
}

pub mod tools {
    pub use ai_agents_core::{
        CommandBindingKind, CommandPolicyBinding, DomainPolicyBinding, PathAccessMode,
        PathBindingKind, PathPolicyBinding, PermissionOutcome, ResultLimitBinding, ResultLimitKind,
        Tool, ToolActorContext, ToolApprovalRecord, ToolApprovalStatus, ToolCallClassification,
        ToolCallSource, ToolCancellationToken, ToolExecutionContext, ToolExecutionLimits,
        ToolExecutionRecord, ToolExecutionRequest, ToolInfo, ToolInvoker, ToolOperationKind,
        ToolPolicyBindings, ToolPolicyDecisionRecord, ToolResult, ToolSafetyMetadata,
        ToolSideEffectLevel,
    };
    pub use ai_agents_tools::{
        AskUserTool, CalculatorTool, CommandExecutionState, CommandRequest, CommandResponse,
        CommandRunner, CommandRunnerSlot, CommandTool, ConditionEvaluator, CopyPathTool,
        DateTimeTool, DeletePathTool, DiagnosticItem, DiagnosticSeverity, DiagnosticsProvider,
        DiagnosticsProviderSlot, DiagnosticsRequest, DiagnosticsResponse, DiagnosticsTool,
        EchoTool, EvaluationContext, FileEditTool, FileInfoTool, FileListTool, FileReadTool,
        FileTool, FileVersionEvidence, FileVersionStore, FileWriteTool, GitDiffTool, GitFile,
        GitFileVersions, GitStatusTool, GlobTool, GrepTool, JsonTool, LLMGetter, MathTool,
        MovePathTool, PatchTool, ProcessCommandRunner, ProviderHealth, QuestionHandler,
        QuestionHandlerSlot, QuestionRequest, QuestionResponse, RandomTool, ResolvedTool,
        SimpleLLMGetter, SleepTool, StaticCommandRunner, StaticDiagnosticsProvider, TemplateTool,
        TextTool, TodoItem, TodoStatus, TodoStore, TodoTool, ToolAliases, ToolCallRecord,
        ToolContext, ToolDescriptor, ToolError, ToolIdentity, ToolMetadata, ToolProvider,
        ToolProviderError, ToolProviderType, ToolRegistry, ToolSchemaPromptMode, TrustLevel,
        UnavailableCommandRunner, UnavailableDiagnosticsProvider, WebFetchTool, WebSearchProvider,
        WebSearchProviderSlot, WebSearchRequest, WebSearchResponse, WebSearchResultItem,
        WebSearchSafeSearch, WebSearchTool, WorkspaceGuard, WorkspaceScope,
        create_builtin_registry, file_version_evidence,
    };
    pub use ai_agents_tools::{HttpTool, generate_schema};
    pub use ai_agents_tools::{lsp, output};
}

/// MCP (Model Context Protocol) integration types.
pub mod mcp {
    pub use ai_agents_tools::mcp::{
        MCPViewConfig, MCPViewTool, MCPWrapperConfig, MCPWrapperSecurity, MCPWrapperTool,
        MCPWrapperTransport,
    };
}

/// Dynamic agent spawning, registry, and inter-agent messaging.
pub mod spawner {
    pub use ai_agents_runtime::spawner::{
        AgentRegistry, AgentSpawner, GenerateAgentTool, ListAgentsTool, NamespacedStorage,
        RegistryHooks, RemoveAgentTool, ResolvedTemplate, SendMessageTool, SpawnedAgent,
        SpawnedAgentInfo, auto_configure_spawner, configure_spawner_tools, resolve_templates,
        spawner_from_config,
    };
}

// Multi-agent orchestration patterns and tool wrappers.
/// Key facts extraction and actor memory.
pub mod facts {
    pub use ai_agents_core::{SessionFilter, SessionMetadata, SessionSummary};
    pub use ai_agents_facts::deduplicate_exact;
    pub use ai_agents_facts::{
        ActorMemoryConfig, CategoryDefinition, DedupConfig, DedupMethod, FactExtractor, FactStore,
        FactsConfig, IdentificationConfig, IdentificationMethod, InjectionConfig, InjectionMode,
        LLMFactExtractor, PrivacyConfig, SessionConfig,
    };
    pub use ai_agents_facts::{FactCategory, FactFilter, KeyFact};
}

pub mod eval {
    pub use ai_agents_eval::*;
}

pub mod orchestration {
    pub use ai_agents_runtime::orchestration::context::prepare_delegate_input;
    pub use ai_agents_runtime::orchestration::tools::{
        ConcurrentAskTool, GroupDiscussionTool, HandoffConversationTool, PipelineProcessTool,
        RouteToAgentTool, configure_orchestration_tools,
    };
    pub use ai_agents_runtime::orchestration::types::{
        AgentResult, ChatTurn, ConcurrentResult, GroupChatResult, HandoffEvent, HandoffResult,
        PipelineResult, PipelineStage, RouteResult, RoutingMethod, StageOutput,
    };
    pub use ai_agents_runtime::orchestration::{concurrent, group_chat, handoff, pipeline, route};
}

// Top-level re-exports (legacy interface)
pub use agent::{
    Agent, AgentBuilder, AgentInfo, AgentResponse, AgentStreamEvent, AwaitBeforeNextTurn,
    BackgroundOverflowPolicy, ConversationInfo, MainResponseDraft, MaintenanceMode,
    MaintenanceTaskPolicy, ParallelToolsConfig, PostTurnOptimizationConfig, RuntimeAgent,
    RuntimeBranch, RuntimeBranchOutcome, RuntimeBranchResult, RuntimeBranchStatus,
    RuntimeCommitBehavior, RuntimeConfig, RuntimeOptimizationConfig, RuntimeOptimizationKind,
    RuntimeTaskPriority, RuntimeTaskPurpose, ScheduledBranchSet, SkillCandidate,
    StreamBranchBuffer, StreamChunk, StreamingConfig, StreamingDraftResult,
    StreamingOptimizationPolicy, TurnActorContext, TurnBranchScheduler, TurnOptimizationContext,
};
pub use autonomy::{
    AutomaticTaskOptions, AutonomyConfig, AutonomyExtensions, AutonomyHostCeilings, AutonomyMode,
    AutonomyOverride, AutonomyProfile, AutonomyScope, AutonomyValidator, CancellationDisposition,
    CancellationOutcome, CompletionGate, CompletionGateEvaluator, EffectiveAutonomyProfile,
    EvaluationScope, GateOutcome, HostControlAction, MAX_TASK_DISPLAY_BYTES, ProgressAdapter,
    RunTodoAdapter, ScopedTaskRunStore, TaskCheckpointPayload, TaskEventCursor, TaskHostDetails,
    TaskHostInteraction, TaskHostPrompt, TaskHostRun, TaskHostScope, TaskHostSession, TaskRun,
    TaskRunDisplay, TaskRunEvent, TaskRunEventKind, TaskRunInspection, TaskRunKey, TaskRunMutation,
    TaskRunResult, TaskRunSnapshot, TaskRunStatus, TaskRunStorageError, TaskRunStore,
    TaskRunStream, TaskRuntimeCheckpoint, TaskStreamConfig, TaskStreamOperation,
    TaskValidationJournal, ValidationDriverState,
};
pub use error::{AgentError, Result};
pub use memory::{
    CompactingMemory, CompactingMemoryConfig, CompressResult, CompressionEvent,
    ConversationContext, EvictionReason, FactExtractedEvent, InMemoryStore,
    IncompleteNativeExchange, LLMSummarizer, Memory, MemoryBudgetEvent, MemoryBudgetState,
    MemoryCompressEvent, MemoryEvictEvent, MemoryTokenBudget, NoopSummarizer, OverflowStrategy,
    Summarizer, TokenAllocation, create_memory, create_memory_from_config,
    create_memory_from_config_with_llm, estimate_message_tokens, estimate_tokens,
};
pub use skill::{SkillDefinition, SkillExecutor, SkillLoader, SkillRef, SkillRouter, SkillStep};
pub use spec::{
    AgentSpec, CompactionPolicy, FileStorageConfig, LLMConfig, LLMSelector, MemoryConfig,
    PreparedAgentSpec, RedisStorageConfig, RuntimeConfig as SpecRuntimeConfig, SqliteStorageConfig,
    StorageConfig, TaskIterationPolicy, ToolAliasesConfig, ToolConfig,
};
pub use template::TemplateLoader;
pub use tools::HttpTool;
pub use tools::{
    CalculatorTool, DateTimeTool, EchoTool, FileTool, JsonTool, MathTool, RandomTool, TemplateTool,
    TextTool, Tool, ToolRegistry, ToolResult, create_builtin_registry,
};

pub use ai_agents_runtime::{
    ImagePolicy, ImageReference, ImageRetention, ImageSaveChoice, ImageSaveReview,
    ImageSessionLimits, ImageStore, OutputHost, OutputMode, OutputPreview, OutputRetrieval,
    OutputStorage, PersistentLimits, RequestPressure, StoreName, ToolOutputPolicy, TurnInput,
    ValidatedImage,
};
pub use llm::providers::{
    DeclaredPricing, ProviderType, ProviderType as LLMProviderType, UnifiedLLMProvider,
};
pub use llm::{
    ChatMessage, LLMProvider, LLMRegistry, LLMResponse, LLMToolDefinition, LLMToolRequest,
    MessageProvenance, MultiLLMRouter, NativeCallBinding, NativeProviderState,
    NativeProviderTarget, Role, ToolChoice,
};
pub use llm::{LLMRole, LLMSelectionSource, ResolvedRoleLLM, RouterRolesConfig, RouterSelector};

pub use process::{ProcessConfig, ProcessData, ProcessProcessor};
pub use recovery::{
    ByRoleFilter, ErrorRecoveryConfig, FilterConfig, KeepRecentFilter, MessageFilter,
    RecoveryManager, SkipPatternFilter,
};
pub use tool_security::{
    MAX_TOOL_TIMEOUT_MS, SecurityCheckResult, ToolPolicyConfig, ToolSecurityConfig,
    ToolSecurityEngine,
};

pub use eval::{
    EvalResult, EvalRunner, EvalRunnerOptions, EvalSettings, EvalSuite, ScenarioBudget,
};
pub use observability::{ObservabilityConfig, ObservabilityManager, ObservabilityReport};

pub use context::{
    BuiltinSource, ContextManager, ContextProvider, ContextSource, RefreshPolicy, TemplateRenderer,
};
#[cfg(feature = "sqlite")]
pub use persistence::SqliteStorage;
pub use persistence::{
    AgentSnapshot, AgentStorage, FileStorage, MemorySnapshot, SessionInfo, SessionMetadata,
    SessionOrderBy, SessionQuery, SpawnedAgentEntry, create_storage,
};
#[cfg(feature = "redis-storage")]
pub use persistence::{RedisSessionMeta, RedisStorage};

pub use state::{
    CompareOp, ContextExtractor, ContextMatcher, GuardConditions, GuardOnlyEvaluator,
    LLMTransitionEvaluator, PromptMode, StateAction, StateConfig, StateDefinition, StateMachine,
    StateMachineSnapshot, StateMatcher, StateTransitionEvent, TimeMatcher, ToolCondition, ToolRef,
    Transition, TransitionContext, TransitionEvaluator, TransitionGuard, TransitionTiming,
};
pub use tools::{
    ConditionEvaluator, EvaluationContext, LLMGetter, SimpleLLMGetter, ToolCallRecord,
};

pub use hooks::{AgentHooks, CompositeHooks, HookTimer, LoggingHooks, NoopHooks};

pub use hitl::{
    ApprovalCondition, ApprovalHandler, ApprovalMessage, ApprovalRequest, ApprovalResolvedOutcome,
    ApprovalResult, ApprovalTrigger, AutoApproveHandler, HITLCheckResult, HITLConfig, HITLEngine,
    LlmGenerateConfig, LocalizedHandler, MessageLanguageConfig, MessageLanguageStrategy,
    MessageResolver, RejectAllHandler, StateApprovalConfig, StateApprovalTrigger, TimeoutAction,
    ToolApprovalConfig, create_handler, create_localized_handler, resolve_best_language,
    resolve_tool_message,
};

// Tool Provider System (v0.5.1 - Simplified)
pub use tools::{
    ProviderHealth, ToolAliases, ToolContext, ToolDescriptor, ToolMetadata, ToolProvider,
    ToolProviderError, ToolProviderType, TrustLevel,
};

// Reasoning & Reflection (v0.5.3)
pub use reasoning::{
    CriterionResult, EvaluationResult, Plan, PlanAction, PlanAvailableActions,
    PlanReflectionConfig, PlanStatus, PlanStep, PlanningConfig, ReasoningConfig, ReasoningMetadata,
    ReasoningMode, ReasoningOutput, ReflectionAttempt, ReflectionConfig, ReflectionMetadata,
    ReflectionMode, StepFailureAction, StepStatus, StringOrList,
};

// Intent Disambiguation (v0.5.4)
pub use disambiguation::{
    AmbiguityAspect, AmbiguityDetectionResult, AmbiguityDetector, AmbiguityType, CacheConfig,
    ClarificationConfig, ClarificationGenerator, ClarificationOption, ClarificationParseResult,
    ClarificationQuestion, ClarificationStyle, ContextConfig, DetectionConfig,
    DisambiguationConfig, DisambiguationContext, DisambiguationManager, DisambiguationResult,
    MaxAttemptsAction, SkillDisambiguationOverride, SkipCondition, StateDisambiguationOverride,
};

#[cfg(test)]
mod tests {
    #[test]
    fn test_facade_reexports_multi_llm_router() {
        fn assert_type<T>() {}
        assert_type::<crate::llm::MultiLLMRouter>();
        assert_type::<crate::MultiLLMRouter>();
    }

    #[test]
    fn prepared_edit_facade_template_retains_source_policies() {
        let directory = std::env::temp_dir().join(format!(
            "ai-agents-template-edit-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&directory).unwrap();
        std::fs::write(directory.join("desk.yaml"), "name: '{{ title }}'\nsystem_prompt: Help\nmemory:\n  facts: {enabled: true, extraction: {interval_turns: 3}}\n").unwrap();
        let mut loader = crate::TemplateLoader::new();
        loader
            .add_search_path(&directory)
            .set_variable("title", "Desk");
        let prepared = loader.load_and_prepare("desk.yaml").unwrap();
        assert_eq!(prepared.spec().name, "Desk");
        let mut spec = prepared.spec().clone();
        spec.name = "Intake".into();
        let edited = prepared.with_edited_spec(spec).unwrap();
        assert_eq!(edited.spec().name, "Intake");
        assert_eq!(edited.fact_interval(), 3);
        assert_eq!(
            edited.task_iteration_policy(),
            prepared.task_iteration_policy()
        );
        assert!(loader.load_and_parse("desk.yaml").is_err());
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn test_facade_template_loader_rejects_nested_unknown_path() {
        let directory = std::env::temp_dir().join(format!(
            "ai-agents-facade-strict-template-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(
            directory.join("strict.yaml"),
            r#"
name: TestAgent
system_prompt: test
process:
  inpt: []
"#,
        )
        .unwrap();

        let mut loader = crate::TemplateLoader::new();
        loader.add_search_path(&directory);
        let error = loader
            .load_and_parse("strict.yaml")
            .unwrap_err()
            .to_string();
        let _ = std::fs::remove_dir_all(&directory);
        assert!(error.contains("process.inpt"), "{error}");
    }

    #[test]
    fn test_facade_reexports_approval_resolved_outcome() {
        fn assert_type<T>() {}
        assert_type::<crate::hitl::ApprovalResolvedOutcome>();
        assert_type::<crate::ApprovalResolvedOutcome>();
    }
}
