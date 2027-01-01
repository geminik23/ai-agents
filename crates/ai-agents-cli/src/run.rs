use std::fs;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use ai_agents::{
    AgentBuilder, LoggingHooks, RuntimeAgent,
    spec::{AgentSpec, CliPromptStyle},
    tools::ProcessCommandRunner,
};
use anyhow::{Context, Result};

use crate::approval::CliApprovalHandler;
use crate::cli::{Cli, Command as CliCommand, RunArgs};
use crate::metadata::{CliOverrides, ResolvedCliMetadata};

use crate::repl::{CliRepl, CliReplConfig, PromptStyle, ReplMode};

#[derive(Debug, Clone)]
pub struct RunOptions {
    pub agent_path: PathBuf,
    pub welcome: Option<String>,
    pub extra_hints: Vec<String>,
    pub stream: Option<bool>,
    pub show_tools: Option<bool>,
    pub show_state: Option<bool>,
    pub show_timing: Option<bool>,
    pub no_builtins: bool,
    pub contexts: Vec<String>,
    pub context_file: Option<PathBuf>,
    pub actor: Option<String>,
    pub plain: bool,
    pub theme: Option<String>,
}

impl RunOptions {
    pub fn from_run_args(args: &RunArgs) -> Self {
        Self {
            agent_path: args.agent.clone(),
            welcome: args.welcome.clone(),
            extra_hints: args.hints.clone(),
            stream: args.stream.then_some(true),
            show_tools: args.show_tools.then_some(true),
            show_state: args.show_state.then_some(true),
            show_timing: args.show_timing.then_some(true),
            no_builtins: args.no_builtins,
            contexts: args.contexts.clone(),
            context_file: args.context_file.clone(),
            actor: args.actor.clone(),
            plain: args.plain,
            theme: args.theme.clone(),
        }
    }

    fn to_overrides(&self) -> CliOverrides {
        CliOverrides {
            welcome: self.welcome.clone(),
            hints: if self.extra_hints.is_empty() {
                None
            } else {
                Some(self.extra_hints.clone())
            },
            show_tools: self.show_tools,
            show_state: self.show_state,
            show_timing: self.show_timing,
            streaming: self.stream,
            prompt_style: None,
            disable_builtin_commands: self.no_builtins.then_some(true),
            hitl: None,
            theme: self.theme.clone(),
        }
    }
}

pub async fn run(cli: Cli) -> Result<()> {
    match cli.command {
        CliCommand::Run(args) => run_with_binding(args, None, false).await,
        CliCommand::Task(args) => crate::task::run(args).await,
        CliCommand::Eval(args) => crate::eval::run_eval(args).await,
        CliCommand::Validate(args) => {
            crate::init_tracing();
            validate_with_host(&args.agent, args.trusted_workspace).await
        }
    }
}

pub async fn run_agent(options: RunOptions) -> Result<()> {
    run_with_host_options(options, false, None, None, None, false, Vec::new()).await
}

/// The operator explicitly trusts this local configuration and startup actor, not subsequent REPL input.
pub async fn run_with_session_cleanup(args: RunArgs) -> Result<()> {
    run_with_binding(args, None, true).await
}

/// Bind NAME=DIR for interactive use only when the agent declares the same external image store.
pub async fn run_with_attachment_store(args: RunArgs, binding: String) -> Result<()> {
    run_with_binding(args, Some(binding), false).await
}

/// Select repository files independently of command execution and preserve the public argument structs.
pub async fn run_with_workspace_targets(
    cli: Cli,
    targets: Vec<PathBuf>,
    explain: bool,
) -> Result<()> {
    match cli.command {
        CliCommand::Run(args) => {
            run_with_host_options(
                RunOptions::from_run_args(&args),
                args.share_workspace,
                args.trusted_workspace,
                args.results,
                None,
                false,
                targets,
            )
            .await
        }
        CliCommand::Validate(args) => {
            crate::init_tracing();
            validate_spec(&args.agent, args.trusted_workspace, explain, targets).await
        }
        _ => anyhow::bail!("workspace targets require run or validate"),
    }
}

fn run_with_binding(
    args: RunArgs,
    binding: Option<String>,
    cleanup: bool,
) -> impl Future<Output = Result<()>> {
    run_with_host_options(
        RunOptions::from_run_args(&args),
        args.share_workspace,
        args.trusted_workspace,
        args.results,
        binding,
        cleanup,
        Vec::new(),
    )
}

async fn run_with_host_options(
    options: RunOptions,
    share_workspace: bool,
    trusted_workspace: Option<PathBuf>,
    results: Option<PathBuf>,
    attachment_store: Option<String>,
    allow_session_cleanup: bool,
    targets: Vec<PathBuf>,
) -> Result<()> {
    let loaded = read_prepared(&options.agent_path)?;
    let prepared = loaded.prepared;
    let spec = prepared.spec().clone();
    let usage_warning = crate::dashboard::Warnings::read(&spec)?;
    let metadata = ResolvedCliMetadata::from_metadata_value(spec.metadata.as_ref())
        .merge_overrides(options.to_overrides());

    let is_tui = !options.plain && std::io::stdout().is_terminal();
    let store = prepared.image_policy().and_then(|p| p.store);
    let cleanup_actor = if allow_session_cleanup {
        anyhow::ensure!(
            matches!(spec.storage, ai_agents::spec::StorageConfig::Sqlite(_))
                && store.is_none()
                && !repository_host(&spec)?
                && spec.autonomy.restoration_timeout_ms.is_none()
                && !metadata.disable_builtin_commands.unwrap_or(false),
            "--allow-session-cleanup requires an ordinary local SQLite agent with builtins and no task restoration"
        );
        Some(
            options
                .actor
                .as_deref()
                .filter(|id| !id.trim().is_empty())
                .context("--allow-session-cleanup requires a nonempty --actor")?,
        )
    } else {
        None
    };
    if store.is_some() {
        anyhow::ensure!(
            !repository_host(&spec)?
                && prepared.spec().autonomy.restoration_timeout_ms.is_none()
                && std::io::stdin().is_terminal()
                && std::io::stdout().is_terminal()
                && !metadata.disable_builtin_commands.unwrap_or(false),
            "persistent images require an interactive ordinary host with builtins"
        );
    }
    let external = match (store, attachment_store.as_deref()) {
        (Some(ai_agents::ImageStore::External { name }), Some(binding)) => {
            let (key, path) = binding
                .split_once('=')
                .context("expected --attachment-store NAME=DIR")?;
            anyhow::ensure!(
                String::from(name) == key && !path.is_empty(),
                "unregistered attachment store"
            );
            Some((
                key,
                Arc::new(ai_agents::persistence::FileAttachmentStore::open(path)?)
                    as Arc<dyn ai_agents::persistence::attachments::AttachmentStore>,
            ))
        }
        (Some(ai_agents::ImageStore::External { .. }), _) | (_, Some(_)) => {
            anyhow::bail!("external image policy and --attachment-store NAME=DIR must match")
        }
        _ => None,
    };
    if repository_host(&spec)? {
        #[cfg(target_os = "linux")]
        {
            anyhow::ensure!(
                (trusted_workspace.is_some()
                    || options.contexts.is_empty() && options.context_file.is_none())
                    && options.actor.is_none(),
                "repository host owns its workspace context and actor"
            );
            return crate::repository::run_selected(
                &loaded.source,
                &std::env::current_dir()?,
                crate::repository::RepositoryOptions {
                    context: context_values(&options)?,
                    results,
                    check_only: false,
                    plain: !is_tui,
                    share: share_workspace,
                    trusted_workspace,
                    config: resolve_cli_config(&spec, &metadata),
                    theme: metadata.theme,
                },
                targets,
            )
            .await
            .map_err(|e| {
                match e.downcast::<crate::repository::InvestigationRecovery>() {
                    Ok(owner) => anyhow::Error::new(*owner),
                    Err(other) => anyhow::anyhow!("{other}"),
                }
            });
        }
        #[cfg(not(target_os = "linux"))]
        anyhow::bail!("repository host requires Linux");
    }
    anyhow::ensure!(
        results.is_none() && !share_workspace && trusted_workspace.is_none() && targets.is_empty(),
        "repository options require a repository host"
    );
    if !is_tui {
        // Plain mode: standard fmt subscriber to stdout.
        crate::init_tracing();
    }
    // TUI mode: no subscriber installed yet.
    // Tracing calls during build_agent() are silently dropped.
    // The TUI installs a channel-based subscriber inside run_tui().

    if !is_tui {
        let mut io = crate::session::FrontendSession::terminal(false, true);
        io.usage_warning = usage_warning;
        let namespace = ai_agents::TaskHostScope::from_prepared_spec(
            &prepared,
            options.agent_path.parent().unwrap_or(Path::new(".")),
            options.actor.clone(),
        )?;
        if let Some(restored) =
            restore_startup(&options, &prepared, io.bridge(), namespace.clone()).await?
        {
            let config = resolve_cli_config(&spec, &metadata);
            return CliRepl::from_restored(restored)
                .with_config(config)
                .run_with_io(io)
                .await;
        }
        let agent = build_frontend_agent(
            &options.agent_path,
            prepared.clone(),
            io.bridge(),
            Some(namespace),
        )
        .await?;
        prepare_frontend(&agent, &options).await?;
        if let Some(actor) = cleanup_actor {
            agent.authorize_session_cleanup(actor)?;
        }
        if store.is_some() {
            agent.enable_image_storage("local", external)?;
            if agent.spawner().and_then(|s| s.shared_storage()).is_some() {
                agent.allow_local_child_sessions()?;
            }
        }
        let config = resolve_cli_config(&spec, &metadata);
        return CliRepl::new(agent)
            .with_config(config)
            .run_with_io(io)
            .await;
    }

    let (mut io, input, output) = crate::session::FrontendSession::embedded();
    io.usage_warning = usage_warning;
    let namespace = ai_agents::TaskHostScope::from_prepared_spec(
        &prepared,
        options.agent_path.parent().unwrap_or(Path::new(".")),
        options.actor.clone(),
    )?;
    if let Some(restored) =
        restore_startup(&options, &prepared, io.bridge(), namespace.clone()).await?
    {
        let agent = restored.0.runtime().clone();
        let config = resolve_cli_config(&spec, &metadata);
        return crate::tui::run_prepared_shared(
            agent,
            config,
            metadata.theme.clone(),
            io,
            input,
            output,
            Some(restored),
        )
        .await;
    }
    let agent =
        build_frontend_agent(&options.agent_path, prepared, io.bridge(), Some(namespace)).await?;
    prepare_frontend(&agent, &options).await?;
    if let Some(actor) = cleanup_actor {
        agent.authorize_session_cleanup(actor)?;
    }
    if store.is_some() {
        agent.enable_image_storage("local", external)?;
        if agent.spawner().and_then(|s| s.shared_storage()).is_some() {
            agent.allow_local_child_sessions()?;
        }
    }
    let config = resolve_cli_config(&spec, &metadata);
    crate::tui::run_prepared(agent, config, metadata.theme.clone(), io, input, output)
        .await
        .map_err(|error| anyhow::anyhow!("failed to run TUI session: {error:#}"))
}

/// Selects persisted startup work before constructing an ordinary runtime or replaying auto-spawn preparation.
async fn restore_startup(
    options: &RunOptions,
    prepared: &ai_agents::spec::PreparedAgentSpec,
    bridge: Arc<crate::session::InputBridge>,
    namespace: ai_agents::TaskHostScope,
) -> Result<Option<crate::session::RestoredTask>> {
    let startup_requested = root_startup_requested(prepared.spec())?;
    let Some(timeout) = prepared.spec().autonomy.restoration_timeout_ms else {
        if startup_requested {
            anyhow::bail!("resume_on_start requires autonomy.restoration_timeout_ms");
        }
        return Ok(None);
    };
    if !matches!(
        prepared.spec().storage,
        ai_agents::spec::StorageConfig::Sqlite(_)
    ) {
        if startup_requested {
            anyhow::bail!("resume_on_start requires SQLite task storage");
        }
        return Ok(None);
    }
    let host = configured_restore_host(
        &options.agent_path,
        prepared.clone(),
        bridge,
        Some(namespace),
        timeout,
    )?;
    let Some(candidate) = host.startup_candidate().await? else {
        return Ok(None);
    };
    if !options.contexts.is_empty() || options.context_file.is_some() {
        anyhow::bail!(
            "startup restoration preserves saved context; use an explicit new task for replacement context"
        );
    }
    host.restore(candidate.key.run_id, candidate.revision)
        .await
        .map(Some)
        .map_err(Into::into)
}

// Ordinary/default-off input does not resolve task-only requirements merely because the CLI can host tasks.
fn root_startup_requested(spec: &AgentSpec) -> Result<bool> {
    ai_agents::autonomy::declares_startup_resume(&spec.autonomy).map_err(Into::into)
}

/// Parse "key=value" where key supports dotted paths and value is auto-typed.
fn parse_context_pair(pair: &str) -> Result<(String, serde_json::Value)> {
    let (key, raw_value) = pair
        .split_once('=')
        .ok_or_else(|| anyhow::anyhow!("expected key=value, got: {}", pair))?;
    let value = serde_json::from_str(raw_value)
        .unwrap_or_else(|_| serde_json::Value::String(raw_value.to_string()));
    Ok((key.to_string(), value))
}

fn context_values(options: &RunOptions) -> Result<Vec<(String, serde_json::Value)>> {
    let mut values = Vec::new();
    // Load context file first (--context overrides file values).
    if let Some(ref path) = options.context_file {
        let content = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read context file: {}", path.display()))?;
        let obj: serde_json::Value = serde_json::from_str(&content)
            .with_context(|| format!("failed to parse context file as JSON: {}", path.display()))?;
        if let serde_json::Value::Object(map) = obj {
            for (key, value) in map {
                values.push((key, value));
            }
        } else {
            anyhow::bail!("context file must contain a JSON object at the top level");
        }
    }

    // Then apply --context pairs (overrides file values on conflict).
    for pair in &options.contexts {
        let (key, value) = parse_context_pair(pair)?;
        values.push((key, value));
    }

    Ok(values)
}

/// Inject context values from --context flags and --context-file into the agent.
pub(crate) fn inject_context(agent: &RuntimeAgent, options: &RunOptions) -> Result<()> {
    for (key, value) in context_values(options)? {
        agent
            .set_context(&key, value)
            .with_context(|| format!("failed to set context: {key}"))?;
    }
    // Set actor_id from --actor flag.
    if let Some(ref actor_id) = options.actor {
        agent
            .set_actor_id(actor_id)
            .with_context(|| format!("failed to set actor_id: {}", actor_id))?;
    }

    Ok(())
}

fn repository_host(spec: &AgentSpec) -> Result<bool> {
    match spec.metadata.as_ref().and_then(|m| m.get("cli_host")) {
        None => Ok(false),
        Some(value) if value.as_str() == Some("repository") => Ok(true),
        Some(_) => anyhow::bail!("unsupported CLI host"),
    }
}

pub async fn validate_agent(path: &Path) -> Result<()> {
    validate_with_host(path, None).await
}

async fn validate_with_host(path: &Path, trusted_workspace: Option<PathBuf>) -> Result<()> {
    validate_spec(path, trusted_workspace, false, Vec::new()).await
}

/// Explain the file's declared selections without constructing providers or probing accounts.
pub async fn validate_and_explain_llms(
    path: &Path,
    trusted_workspace: Option<PathBuf>,
) -> Result<()> {
    validate_spec(path, trusted_workspace, true, Vec::new()).await
}

async fn validate_spec(
    path: &Path,
    trusted_workspace: Option<PathBuf>,
    explain: bool,
    targets: Vec<PathBuf>,
) -> Result<()> {
    let loaded = read_prepared(path)?;
    let spec = loaded.prepared.spec();
    crate::dashboard::Warnings::read(spec)?;
    let repository = repository_host(spec)?;
    anyhow::ensure!(
        repository || (trusted_workspace.is_none() && targets.is_empty()),
        "workspace policy requires repository host"
    );
    if repository {
        #[cfg(target_os = "linux")]
        crate::repository::run_selected(
            &loaded.source,
            &std::env::current_dir()?,
            crate::repository::RepositoryOptions {
                check_only: true,
                trusted_workspace,
                ..Default::default()
            },
            targets,
        )
        .await
        .map_err(|e| anyhow::anyhow!("{e}"))?;
        #[cfg(not(target_os = "linux"))]
        anyhow::bail!("repository host requires Linux");
    }
    if !repository {
        let base = path.parent().unwrap_or_else(|| Path::new("."));
        // Resolve the same inline overrides and relative price file as the runtime, without constructing a provider.
        if spec.observability.enabled {
            spec.observability
                .clone()
                .with_pricing_file_loaded(Some(base))
                .context("cannot load or validate the observability price table")?
                .validate()?;
        }
        spec.validate_standalone_spawner(|child| {
            ai_agents::spec::PreparedAgentSpec::read_child_yaml(base, child).map(Some)
        })?;
    }
    if explain {
        print!("{}", spec.explain_llms()?);
    }
    println!(
        "Valid agent spec: {} v{} ({})",
        spec.name,
        spec.version,
        path.display()
    );
    Ok(())
}

/// Legacy typed projection. A typed rebuild loses omitted iteration limits.
/// Keep the prepared file input and its parent directory when constructing a runtime.
pub fn load_spec(path: &Path) -> Result<AgentSpec> {
    Ok(load_prepared_spec(path)?.try_into_spec()?)
}

// Keep source presence beside the typed spec across CLI namespace construction and runtime preparation.
pub(crate) fn load_prepared_spec(path: &Path) -> Result<ai_agents::spec::PreparedAgentSpec> {
    Ok(read_prepared(path)?.prepared)
}

// Linux repository admission must check the original keys from the same read as the prepared declaration.
struct LoadedDeclaration {
    prepared: ai_agents::spec::PreparedAgentSpec,
    #[cfg(target_os = "linux")]
    source: String,
}

fn read_prepared(path: &Path) -> Result<LoadedDeclaration> {
    let content = fs::read_to_string(path)
        .with_context(|| format!("failed to read agent file: {}", path.display()))?;

    let prepared =
        ai_agents::spec::PreparedAgentSpec::from_yaml_strict(&content).map_err(|error| {
            anyhow::anyhow!(
                "failed to parse YAML agent file: {}: {error}",
                path.display()
            )
        })?;

    // The CLI prints only the outer error. Include the invalid field without dumping unrelated error chains.
    prepared.spec().validate().map_err(|error| {
        let mut context = format!("agent spec validation failed: {}", path.display());
        if let ai_agents::AgentError::InvalidSpec(reason) = &error {
            context.push_str(": ");
            context.push_str(reason);
        }
        anyhow::Error::new(error).context(context)
    })?;

    Ok(LoadedDeclaration {
        prepared,
        #[cfg(target_os = "linux")]
        source: content,
    })
}

pub async fn build_agent(path: &Path) -> Result<RuntimeAgent> {
    let prepared = load_prepared_spec(path)?;
    build_agent_from_spec(path, prepared).await
}

async fn build_agent_from_spec(
    path: &Path,
    prepared: ai_agents::spec::PreparedAgentSpec,
) -> Result<RuntimeAgent> {
    configured_builder(path, prepared, None, None)
        .await?
        .build()
        .context("failed to build runtime agent")
}

// Both ordinary and task hosting finalize this same configured builder; neither path reinterprets YAML or repeats preparation.
async fn configured_builder(
    path: &Path,
    prepared: ai_agents::spec::PreparedAgentSpec,
    bridge: Option<Arc<crate::session::InputBridge>>,
    scope: Option<ai_agents::TaskHostScope>,
) -> Result<AgentBuilder> {
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let spec = prepared.spec().clone();
    let builder = AgentBuilder::from_prepared_spec_with_base_dir(prepared, base_dir);
    let builder = if let Some(scope) = scope {
        builder.task_host_scope(scope)?
    } else {
        builder
    };
    let mut builder = builder
        .auto_configure_llms()
        .context("failed to auto-configure LLMs from environment")?
        .auto_configure_features()
        .context("failed to auto-configure agent features")?
        .auto_configure_mcp()
        .await
        .context("failed to auto-configure MCP tools")?
        .auto_configure_spawner()
        .await
        .context("failed to auto-configure spawner")?;

    // Attach LoggingHooks when the agent uses memory features that produce
    // hook events (compacting memory, token budgeting). Without this, budget
    // warnings and compression events are silently discarded by NoopHooks.
    if spec.memory.is_compacting() || spec.memory.token_budget.is_some() {
        builder = builder.hooks(Arc::new(LoggingHooks::with_prefix("[Memory]")));
    }

    // Attach CLI approval handler when the spec declares HITL config.
    if spec.hitl.is_some() {
        let hitl_meta = spec
            .metadata
            .as_ref()
            .and_then(|m| m.get("cli"))
            .and_then(|c| serde_json::from_value::<ai_agents::spec::CliMetadata>(c.clone()).ok())
            .and_then(|m| m.hitl);
        if let Some(bridge) = &bridge {
            bridge.set_show_context(
                hitl_meta
                    .as_ref()
                    .and_then(|meta| meta.show_context)
                    .unwrap_or(true),
            );
        }
        builder = if let Some(bridge) = bridge {
            bridge.set_auto_approval(
                match hitl_meta.as_ref().and_then(|meta| meta.style.as_ref()) {
                    Some(ai_agents::spec::CliHitlStyle::AutoApprove) => Some(true),
                    Some(ai_agents::spec::CliHitlStyle::AutoReject) => Some(false),
                    _ => None,
                },
            );
            builder.approval_handler(bridge)
        } else {
            builder.approval_handler(CliApprovalHandler::from_metadata(hitl_meta.as_ref()))
        };
    }

    Ok(builder)
}

/// Prepares the same ordinary storage/context/actor contract before foreground task admission.
pub(crate) async fn prepare_frontend(agent: &RuntimeAgent, options: &RunOptions) -> Result<()> {
    if !agent.has_configured_task_restoration() {
        agent.set_command_runner(Arc::new(ProcessCommandRunner));
    }
    agent
        .init_storage()
        .await
        .context("failed to initialize agent storage")?;
    inject_context(agent, options)
}

/// Reuses the production builder chain; the bridge changes ordinary input delivery, never task approval authority.
pub(crate) async fn build_frontend_agent(
    path: &Path,
    prepared: ai_agents::spec::PreparedAgentSpec,
    bridge: Arc<crate::session::InputBridge>,
    scope: Option<ai_agents::TaskHostScope>,
) -> Result<RuntimeAgent> {
    if let Some(timeout) = prepared.spec().autonomy.restoration_timeout_ms {
        let host = configured_restore_host(path, prepared, bridge, scope, timeout)?;
        return host.build().await.map_err(Into::into);
    }
    let alias = prepared.spec().llm.get_default_alias();
    let images = prepared.image_policy();
    let mut builder = configured_builder(path, prepared, Some(bridge.clone()), scope).await?;
    // The interactive editor still needs an explicit disclosure decision for this exact live binding.
    if let Some(policy) = images
        && bridge.terminal_input
        && std::io::stdin().is_terminal()
        && std::io::stdout().is_terminal()
    {
        builder = builder.allow_image_input(alias, policy);
    }
    let agent = builder.build_task_host().await?;
    agent.set_question_handler(Some(bridge));
    Ok(agent)
}

/// Prepares declarative restoration authority and current UI endpoints without constructing providers or consuming a task.
pub(crate) fn configured_restore_host(
    path: &Path,
    prepared: ai_agents::spec::PreparedAgentSpec,
    bridge: Arc<crate::session::InputBridge>,
    scope: Option<ai_agents::TaskHostScope>,
    timeout: std::num::NonZeroU64,
) -> Result<Arc<ai_agents::autonomy::ConfiguredTaskRestoreHost>> {
    if prepared.spec().hitl.is_some() {
        let metadata = prepared
            .spec()
            .metadata
            .as_ref()
            .and_then(|metadata| metadata.get("cli"))
            .and_then(|cli| {
                serde_json::from_value::<ai_agents::spec::CliMetadata>(cli.clone()).ok()
            })
            .and_then(|cli| cli.hitl);
        bridge.set_show_context(
            metadata
                .as_ref()
                .and_then(|metadata| metadata.show_context)
                .unwrap_or(true),
        );
        bridge.set_auto_approval(
            match metadata
                .as_ref()
                .and_then(|metadata| metadata.style.as_ref())
            {
                Some(ai_agents::spec::CliHitlStyle::AutoApprove) => Some(true),
                Some(ai_agents::spec::CliHitlStyle::AutoReject) => Some(false),
                _ => None,
            },
        );
    }
    let actor = scope
        .as_ref()
        .and_then(|scope| scope.actor_id())
        .map(str::to_owned);
    let host = ai_agents::autonomy::ConfiguredTaskRestoreHost::new(
        prepared,
        path.parent().unwrap_or(Path::new(".")).into(),
        actor,
        std::time::Duration::from_millis(timeout.get()),
    )?
    .approval_handler(bridge.clone())
    .question_handler(bridge);
    Ok(Arc::new(host))
}

pub fn resolve_cli_config(spec: &AgentSpec, metadata: &ResolvedCliMetadata) -> CliReplConfig {
    let show_state = metadata.show_state.unwrap_or(spec.states.is_some());
    let prompt = match metadata.prompt_style.clone() {
        Some(CliPromptStyle::Simple) => PromptStyle::Simple,
        Some(CliPromptStyle::WithState) => PromptStyle::WithState,
        None if show_state => PromptStyle::WithState,
        None => PromptStyle::Simple,
    };

    CliReplConfig {
        welcome: metadata.welcome.clone(),
        prompt,
        mode: if metadata.streaming.unwrap_or(false) {
            ReplMode::Streaming
        } else {
            ReplMode::Chat
        },
        show_tool_calls: metadata.show_tools.unwrap_or(false),
        show_state_transitions: show_state,
        show_timing: metadata.show_timing.unwrap_or(false),
        builtin_commands: !metadata.disable_builtin_commands.unwrap_or(false),
        hints: metadata.hints.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn dashboard_warning_validation_is_provider_free() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("agent.yaml");
        for (opt, enabled, ok) in [
            ("tokens: 10", true, true),
            ("micro_usd: 0", true, true),
            ("tokens: 10", false, false),
            ("tokens: -1", true, false),
            ("usd: 10", true, false),
        ] {
            fs::write(&path,format!("name: Test\nsystem_prompt: test\nmetadata: {{cli: {{usage_warning: {{{opt}}}}}}}\nobservability: {{enabled: {enabled}}}\n")).unwrap();
            assert_eq!(validate_agent(&path).await.is_ok(), ok, "{opt}");
        }
    }

    #[tokio::test]
    async fn validate_resolves_price_companions_without_a_provider() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("agent.yaml");
        let prefix = "name: Test\nsystem_prompt: test\nobservability:\n  enabled: true\n  cost:\n";
        let companion = "    pricing:\n      '@cache-creation-input/test/model': {input_per_1k: 2, output_per_1k: 0}\n";
        fs::write(&path, format!("{prefix}{companion}")).unwrap();
        assert!(
            validate_agent(&path)
                .await
                .unwrap_err()
                .to_string()
                .contains("cache creation")
        );
        fs::write(
            &path,
            format!("{prefix}    pricing_file: rates.yaml\n{companion}"),
        )
        .unwrap();
        assert!(validate_agent(&path).await.is_err());
        fs::write(
            directory.path().join("rates.yaml"),
            "test/model: {input_per_1k: 1, output_per_1k: 3}\n",
        )
        .unwrap();
        validate_agent(&path).await.unwrap();
        fs::write(
            &path,
            format!(
                "{prefix}    pricing_file: rates.yaml\n{}",
                companion.replace("output_per_1k: 0", "output_per_1k: 1")
            ),
        )
        .unwrap();
        assert!(validate_agent(&path).await.is_err());
    }

    #[tokio::test]
    async fn validate_rejects_zero_parallel_tools_limit_without_a_provider() {
        let path = std::env::temp_dir().join(format!(
            "ai-agents-cli-parallel-tools-{}.yaml",
            std::process::id()
        ));
        fs::write(
            &path,
            "name: Test\nsystem_prompt: test\nparallel_tools: {max_parallel: 0}\n",
        )
        .unwrap();
        let result = validate_agent(&path).await;
        fs::remove_file(&path).unwrap();
        let error = result.unwrap_err();
        assert!(error.to_string().contains("parallel_tools.max_parallel"));
    }

    #[tokio::test]
    async fn image_policy_validation_preserves_limits_without_a_provider() {
        let path = std::env::temp_dir().join(format!(
            "ai-agents-image-policy-{}.yaml",
            std::process::id()
        ));
        fs::write(
            &path,
            "name: test\nsystem_prompt: brief\nattachments: {images: {max_images: 2}}\n",
        )
        .unwrap();
        validate_agent(&path).await.unwrap();
        assert_eq!(
            load_prepared_spec(&path)
                .unwrap()
                .image_policy()
                .unwrap()
                .max_images,
            2
        );
        assert!(load_spec(&path).is_err());
        fs::write(
            &path,
            "name: test\nsystem_prompt: brief\nattachments: {images: {max_iamges: 2}}\n",
        )
        .unwrap();
        let error = validate_agent(&path).await.unwrap_err().to_string();
        fs::remove_file(path).unwrap();
        assert!(
            error.contains("attachments.images") && error.contains("max_iamges"),
            "{error}"
        );
    }

    #[test]
    fn prepared_edit_cli_source_retains_the_full_policy_set() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("source.yaml");
        fs::write(&path, "name: Source\nsystem_prompt: Test\nmax_iterations: 10\nattachments: {images: {max_images: 2}}\nmemory: {type: compacting, max_summary_length: 3000, facts: {enabled: true, extraction: {interval_turns: 3}}}\ntool_output: {enabled: true}\n").unwrap();
        let prepared = load_prepared_spec(&path).unwrap();
        assert_eq!(prepared.fact_interval(), 3);
        assert_eq!(prepared.image_policy().unwrap().max_images, 2);
        assert_eq!(prepared.compaction_policy().max_summary_length, Some(3000));
        assert!(prepared.output_policy().enabled);
        assert_eq!(
            serde_json::to_value(prepared.task_iteration_policy()).unwrap()["root_configured"],
            true
        );
        assert!(load_spec(&path).is_err());
    }

    #[test]
    fn load_spec_rejects_nested_unknown_path() {
        let path = std::env::temp_dir().join(format!(
            "ai-agents-cli-strict-spec-{}.yaml",
            std::process::id()
        ));
        fs::write(
            &path,
            r#"
name: TestAgent
system_prompt: test
tool_security:
  enabeld: true
"#,
        )
        .unwrap();

        let error = load_spec(&path).unwrap_err();
        let _ = fs::remove_file(&path);
        let message = error.to_string();
        assert!(message.contains("'tool_security.enabeld'"), "{message}");
    }
}
