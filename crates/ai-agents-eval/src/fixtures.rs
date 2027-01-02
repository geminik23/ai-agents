use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::net::{IpAddr, Ipv4Addr};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock, Weak};
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::task::JoinHandle;

use ai_agents_core::{
    ChatMessage, LLMChunk, LLMConfig, LLMError, LLMFeature, LLMProvider, LLMResponse,
    LLMToolRequest, Tool, ToolChoice, ToolExecutionContext, ToolPolicyBindings, ToolResult,
};
use ai_agents_hitl::{ApprovalHandler, ApprovalRequest, ApprovalResult, ApprovalTrigger};
use ai_agents_llm::providers::{ProviderType, UnifiedLLMProvider};
use ai_agents_llm::{FinishReason, LLMRegistry};
use ai_agents_runtime::spec::AgentSpec;
use ai_agents_tools::{
    CommandResponse, DiagnosticItem, DiagnosticsProvider, StaticCommandRunner,
    StaticDiagnosticsProvider, StaticWebSearchProvider, ToolRegistry,
    UnavailableDiagnosticsProvider, UnavailableWebSearchProvider, WebFetchResolver, WebFetchTool,
    WebFetchTransport, WebFetchTransportRequest, WebFetchTransportResponse, WebSearchProvider,
    WebSearchResponse, create_builtin_registry,
};
use async_trait::async_trait;
use futures::Stream;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::evidence::{ToolExecutionRecord, ToolExecutionSource};
use crate::{EvalError, Result};

/// Fixture configuration used to replace external dependencies during eval.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct FixturesConfig {
    /// UTF-8 files created only inside a fresh attempt workspace; reset preserves them unless persistence is explicitly deleted.
    #[serde(default)]
    pub files: std::collections::BTreeMap<String, String>,
    /// Runtime or fixture context value.
    #[serde(default)]
    pub context: Option<Value>,
    /// JSON context file resolved relative to the suite file.
    #[serde(default)]
    pub context_file: Option<PathBuf>,
    /// Mock tool definitions keyed by tool ID.
    #[serde(default)]
    pub tools: HashMap<String, ToolMockConfig>,
    /// Optional LLM alias or provider used for judge calls.
    #[serde(default)]
    pub llm: LlmFixtureConfig,
    /// Optional local HTTP mock server configuration.
    #[serde(default)]
    pub mock_server: Option<MockServerConfig>,
    /// Optional mocked diagnostics returned by the diagnostics tool.
    #[serde(default)]
    pub diagnostics: Option<DiagnosticsFixtureConfig>,
    /// Optional mocked command-runner responses for the command tool.
    #[serde(default)]
    pub commands: Option<CommandsFixtureConfig>,
    /// Optional mocked web-search responses for the web_search tool.
    #[serde(default)]
    pub web_search: Option<WebSearchFixtureConfig>,
    /// Optional exact-URL in-memory transport for the real web_fetch tool.
    #[serde(default)]
    pub web_fetch_transport: Option<WebFetchTransportFixtureConfig>,
    /// Deterministic approval responses for human-in-the-loop requests.
    #[serde(default)]
    pub approvals: Option<ApprovalFixtureConfig>,
    /// Narrow per-attempt workspace additions for existing tool policies.
    #[serde(default)]
    pub workspace_policy: Option<WorkspacePolicyFixtureConfig>,
}

/// Existing tool policies that receive the isolated attempt workspace.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct WorkspacePolicyFixtureConfig {
    /// Tool policies that receive the workspace in read_paths.
    #[serde(default)]
    pub read_tools: Vec<String>,
    /// Tool policies that receive the workspace in write_paths.
    #[serde(default)]
    pub write_tools: Vec<String>,
}

/// Deterministic approval behavior for one eval handler instance.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct ApprovalFixtureConfig {
    /// Rules evaluated in declaration order.
    #[serde(default)]
    pub rules: Vec<ApprovalFixtureRule>,
    /// Result returned when no rule matches.
    #[serde(default)]
    pub default: ApprovalFixtureOutcome,
    /// Preferred language advertised to the HITL message resolver.
    #[serde(default)]
    pub preferred_language: Option<String>,
    /// Supported languages advertised to the HITL message resolver.
    #[serde(default)]
    pub supported_languages: Option<Vec<String>>,
}

/// One ordered approval rule with an optional 1-based occurrence.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApprovalFixtureRule {
    /// Trigger fields matched against the approval request.
    pub trigger: ApprovalFixtureTrigger,
    /// Match only this occurrence of the trigger predicate.
    #[serde(default)]
    pub occurrence: Option<NonZeroUsize>,
    /// Result returned when the rule matches.
    #[serde(flatten)]
    pub outcome: ApprovalFixtureOutcome,
}

/// Approval trigger predicate used by an eval fixture rule.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum ApprovalFixtureTrigger {
    Tool {
        name: String,
        #[serde(default)]
        args: Option<Value>,
    },
    Condition {
        name: String,
        #[serde(default)]
        matched: Option<String>,
    },
    StateTransition {
        #[serde(default)]
        from: Option<String>,
        to: String,
    },
    DisambiguationEscalation {
        #[serde(default)]
        reason: Option<String>,
    },
}

/// Approval result produced by a fixture rule or fallback.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
#[serde(tag = "outcome", rename_all = "snake_case", deny_unknown_fields)]
pub enum ApprovalFixtureOutcome {
    Approve,
    Reject {
        #[serde(default)]
        reason: Option<String>,
    },
    Modify {
        #[serde(default)]
        changes: HashMap<String, Value>,
    },
    Timeout,
    #[default]
    Unavailable,
}

/// Eval approval handler with isolated, concurrency-safe occurrence counters.
pub struct FixtureApprovalHandler {
    config: ApprovalFixtureConfig,
    occurrences: Mutex<Vec<usize>>,
}

impl FixtureApprovalHandler {
    pub fn new(config: ApprovalFixtureConfig) -> Self {
        let rule_count = config.rules.len();
        Self {
            config,
            occurrences: Mutex::new(vec![0; rule_count]),
        }
    }

    fn select_outcome(&self, request: &ApprovalRequest) -> ApprovalFixtureOutcome {
        let mut occurrences = self.occurrences.lock();
        for (index, rule) in self.config.rules.iter().enumerate() {
            if !rule.trigger.matches(&request.trigger) {
                continue;
            }
            occurrences[index] += 1;
            if rule
                .occurrence
                .is_none_or(|occurrence| occurrence.get() == occurrences[index])
            {
                return rule.outcome.clone();
            }
        }
        self.config.default.clone()
    }
}

impl ApprovalFixtureTrigger {
    fn matches(&self, trigger: &ApprovalTrigger) -> bool {
        match (self, trigger) {
            (
                Self::Tool { name, args },
                ApprovalTrigger::Tool {
                    name: actual_name,
                    args: actual_args,
                },
            ) => name == actual_name && args.as_ref().is_none_or(|args| args == actual_args),
            (
                Self::Condition { name, matched },
                ApprovalTrigger::Condition {
                    name: actual_name,
                    matched: actual_matched,
                },
            ) => {
                name != "disambiguation_escalation"
                    && name == actual_name
                    && matched
                        .as_ref()
                        .is_none_or(|matched| matched == actual_matched)
            }
            (
                Self::StateTransition { from, to },
                ApprovalTrigger::State {
                    from: actual_from,
                    to: actual_to,
                },
            ) => from == actual_from && to == actual_to,
            (
                Self::DisambiguationEscalation { reason },
                ApprovalTrigger::Condition {
                    name,
                    matched: actual_reason,
                },
            ) => {
                name == "disambiguation_escalation"
                    && reason.as_ref().is_none_or(|reason| reason == actual_reason)
            }
            _ => false,
        }
    }
}

impl From<ApprovalFixtureOutcome> for ApprovalResult {
    fn from(outcome: ApprovalFixtureOutcome) -> Self {
        match outcome {
            ApprovalFixtureOutcome::Approve => Self::approved(),
            ApprovalFixtureOutcome::Reject { reason } => Self::rejected(reason),
            ApprovalFixtureOutcome::Modify { changes } => Self::modified(changes),
            ApprovalFixtureOutcome::Timeout => Self::timeout(),
            ApprovalFixtureOutcome::Unavailable => {
                Self::rejected_with_reason("Approval fixture unavailable")
            }
        }
    }
}

#[async_trait]
impl ApprovalHandler for FixtureApprovalHandler {
    async fn request_approval(&self, request: ApprovalRequest) -> ApprovalResult {
        self.select_outcome(&request).into()
    }

    fn preferred_language(&self) -> Option<String> {
        self.config.preferred_language.clone()
    }

    fn supported_languages(&self) -> Option<Vec<String>> {
        self.config.supported_languages.clone()
    }
}

/// Build a fresh approval handler with state isolated to this invocation.
pub fn build_approval_handler(config: &ApprovalFixtureConfig) -> Arc<dyn ApprovalHandler> {
    Arc::new(FixtureApprovalHandler::new(config.clone()))
}

/// Diagnostics fixture configuration for host-backed diagnostics.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DiagnosticsFixtureConfig {
    /// Whether the provider is available.
    #[serde(default = "default_true")]
    pub available: bool,
    /// Deterministic diagnostics returned by the provider.
    #[serde(default)]
    pub items: Vec<DiagnosticItem>,
}

/// Command-runner fixture configuration for process-backed validation tools.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CommandsFixtureConfig {
    /// Whether the command runner is available.
    #[serde(default = "default_true")]
    pub available: bool,
    /// Deterministic exact-argv command responses.
    #[serde(default)]
    pub entries: Vec<CommandFixtureEntry>,
}

/// One exact-argv mocked command response.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CommandFixtureEntry {
    /// Full argv vector used for exact matching.
    #[serde(default)]
    pub argv: Vec<String>,
    /// Mocked command response returned to the tool.
    #[serde(default)]
    pub response: CommandResponse,
}

/// One exact-query mocked web-search response.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WebSearchFixtureEntry {
    /// Query string matched exactly by the static provider.
    pub query: String,
    /// Mocked search response returned to the tool.
    #[serde(default)]
    pub response: WebSearchResponse,
}

/// Web-search fixture configuration for provider-neutral search.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WebSearchFixtureConfig {
    /// Whether the provider is available.
    #[serde(default = "default_true")]
    pub available: bool,
    /// Deterministic exact-query search responses.
    #[serde(default)]
    pub entries: Vec<WebSearchFixtureEntry>,
}

/// Exact-URL responses served in memory to the real web_fetch tool.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct WebFetchTransportFixtureConfig {
    /// Routes matched against the normalized URL requested by web_fetch.
    #[serde(default)]
    pub routes: Vec<WebFetchTransportFixtureRoute>,
}

/// One no-socket web_fetch transport response.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WebFetchTransportFixtureRoute {
    /// Absolute URL matched exactly after URL normalization.
    pub url: String,
    /// HTTP status returned by the transport.
    #[serde(default = "default_status")]
    pub status: u16,
    /// Response headers. Content-Type and Location retain their web semantics.
    #[serde(default)]
    pub headers: HashMap<String, String>,
    /// String bodies are returned verbatim; other values are encoded as JSON.
    #[serde(default)]
    pub body: Value,
}

/// Static output configuration for an eval mock tool.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolMockConfig {
    /// Whether the operation succeeded.
    #[serde(default = "default_true")]
    pub success: bool,
    /// Directory where output artifacts are written.
    #[serde(default)]
    pub output: Value,
}

impl Default for ToolMockConfig {
    fn default() -> Self {
        Self {
            success: true,
            output: Value::Null,
        }
    }
}

/// LLM fixture mode and data used by the eval runner.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct LlmFixtureConfig {
    /// LLM fixture mode used for configured aliases.
    #[serde(default)]
    pub mode: LlmFixtureMode,
    /// Optional cassette JSONL file for replay or record mode.
    #[serde(default)]
    pub cassette: Option<PathBuf>,
    /// Ordered text responses used by mock mode.
    #[serde(default)]
    pub responses: Vec<String>,
    /// Per-LLM alias ordered responses for deterministic multi-branch evals.
    #[serde(default)]
    pub responses_by_alias: HashMap<String, Vec<String>>,
    /// Per-LLM alias errors for deterministic failure-path evals.
    #[serde(default)]
    pub errors_by_alias: HashMap<String, String>,
    /// Per-LLM alias ordered response and error outcomes.
    #[serde(default)]
    pub outcomes_by_alias: HashMap<String, Vec<LlmFixtureOutcome>>,
    /// Per-LLM alias delay in milliseconds for deterministic branch ordering.
    #[serde(default)]
    pub delays_by_alias: HashMap<String, u64>,
}

/// One response or error in an ordered mock LLM sequence.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum LlmFixtureOutcome {
    Response {
        content: String,
    },
    Error {
        message: String,
        #[serde(default)]
        status: Option<u16>,
    },
}

/// LLM fixture strategy used while building eval providers.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, Default, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LlmFixtureMode {
    #[default]
    Real,
    Mock,
    Replay,
    Record,
}

/// Local HTTP mock server configuration for eval scenarios.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct MockServerConfig {
    /// Whether this feature is enabled.
    #[serde(default)]
    pub enabled: bool,
    /// Optional fixed port. Zero or none requests a dynamic port.
    #[serde(default)]
    pub port: Option<u16>,
    /// Route definitions served by the mock server.
    #[serde(default)]
    pub routes: Vec<Value>,
}

/// One route served by the lightweight eval mock server.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct MockRoute {
    /// HTTP method matched by this route.
    method: String,
    /// Path used for file lookup, HTTP routing, or dot-path checks.
    path: String,
    /// Final or normalized status value.
    #[serde(default = "default_status")]
    status: u16,
    /// Extra response headers returned by this route.
    #[serde(default)]
    headers: HashMap<String, String>,
    /// JSON or string body returned by this route.
    #[serde(default)]
    body: Value,
}

impl FixturesConfig {
    pub(crate) fn validate(&self) -> Result<()> {
        if self.files.len() > 256
            || self.files.values().map(String::len).sum::<usize>() > 8 * 1024 * 1024
        {
            return Err(EvalError::Config(
                "fixtures.files exceeds its bounded workspace size".into(),
            ));
        }
        for path in self.files.keys() {
            if path.is_empty()
                || path.contains(['\\', ':'])
                || path
                    .split('/')
                    .any(|part| part.is_empty() || matches!(part, "." | ".."))
            {
                return Err(EvalError::Config(
                    "fixtures.files paths must be relative normal components".into(),
                ));
            }
        }
        if let Some(mock_server) = &self.mock_server {
            for (index, route) in mock_server.routes.iter().cloned().enumerate() {
                serde_json::from_value::<MockRoute>(route).map_err(|error| {
                    EvalError::Config(format!(
                        "fixtures.mock_server.routes[{}] is invalid: {}",
                        index, error
                    ))
                })?;
            }
        }
        Ok(())
    }
}

/// Running mock server handle that stops the server on drop.
pub struct MockServerHandle {
    /// Base URL injected into eval context.
    base_url: String,
    /// Background accept loop for the mock server.
    task: JoinHandle<()>,
}

impl MockServerHandle {
    pub fn context(&self) -> HashMap<String, Value> {
        let mut context = HashMap::new();
        context.insert(
            "mock_server".to_string(),
            serde_json::json!({"base_url": self.base_url}),
        );
        context
    }
}

impl Drop for MockServerHandle {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// Generated values shared by every agent build and reset in one attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttemptFixtureContext {
    /// Opaque identifier used to isolate non-file persistence.
    pub isolation_id: String,
    /// Absolute per-attempt workspace exposed as eval.workspace.
    pub workspace: PathBuf,
    /// Optional server URL exposed as mock_server.base_url.
    pub mock_server_base_url: Option<String>,
}

/// Runner-owned attempt context that removes its temporary workspace on drop.
pub(crate) struct AttemptWorkspace {
    context: AttemptFixtureContext,
    retained: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl AttemptWorkspace {
    pub(crate) fn create(mock_server: Option<&MockServerHandle>) -> Result<Self> {
        Ok(Self {
            context: AttemptFixtureContext::create(mock_server)?,
            retained: Default::default(),
        })
    }
}

impl AttemptWorkspace {
    // The attempt holds files until foreground task cleanup is acknowledged, including early-return/drop paths.
    pub(crate) fn hold_for_tasks(&self) -> std::sync::Arc<std::sync::atomic::AtomicBool> {
        self.retained
            .store(true, std::sync::atomic::Ordering::Release);
        self.retained.clone()
    }
}

impl std::ops::Deref for AttemptWorkspace {
    type Target = AttemptFixtureContext;

    fn deref(&self) -> &Self::Target {
        &self.context
    }
}

impl Drop for AttemptWorkspace {
    fn drop(&mut self) {
        if self.retained.load(std::sync::atomic::Ordering::Acquire) {
            tracing::warn!(
                "eval attempt workspace retained because task cleanup was not acknowledged"
            );
            return;
        }
        if let Err(error) = std::fs::remove_dir_all(&self.context.workspace)
            && error.kind() != std::io::ErrorKind::NotFound
        {
            tracing::warn!(
                workspace = %self.context.workspace.display(),
                error = %error,
                "failed to clean eval attempt workspace"
            );
        }
    }
}

impl AttemptFixtureContext {
    // Fixture installation happens before runtime construction and never overwrites an existing effect or follows a fixture-created symlink.
    pub(crate) fn materialize_files(&self, fixtures: &FixturesConfig) -> Result<()> {
        fixtures.validate()?;
        for (relative, content) in &fixtures.files {
            let path = self.workspace.join(relative);
            let parent = path.parent().expect("relative fixture path");
            std::fs::create_dir_all(parent)?;
            if !parent.canonicalize()?.starts_with(&self.workspace) {
                return Err(EvalError::Config(
                    "fixture parent escapes its attempt workspace".into(),
                ));
            }
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(path)?;
            std::io::Write::write_all(&mut file, content.as_bytes())?;
        }
        Ok(())
    }

    pub(crate) fn interpolate_agent_spec(&self, spec: &AgentSpec) -> Result<AgentSpec> {
        let mut spec: AgentSpec = self.interpolate_config(serde_json::to_value(spec)?)?;
        spec.map_filesystem_paths(&|path| self.join_expanded_path(path));
        Ok(spec)
    }

    // Generic substitution preserves the literal suffix. Only a field's owner may ask for a native join.
    pub(crate) fn join_expanded_path(&self, value: &str) -> Option<String> {
        let root = self.workspace.to_str()?;
        let suffix = value.strip_prefix(root)?.strip_prefix('/')?;
        join_workspace_descendant(suffix, &self.workspace)
    }

    pub(crate) fn interpolate_tool_fixtures(
        &self,
        fixtures: &FixturesConfig,
    ) -> Result<FixturesConfig> {
        let mut fixtures: FixturesConfig =
            self.interpolate_config(serde_json::to_value(fixtures)?)?;
        if let Some(path) = &mut fixtures.context_file
            && let Some(mapped) = path.to_str().and_then(|p| self.join_expanded_path(p))
        {
            *path = mapped.into();
        }
        if let Some(diagnostics) = &mut fixtures.diagnostics {
            for item in &mut diagnostics.items {
                if let Some(mapped) = self.join_expanded_path(&item.path) {
                    item.path = mapped;
                }
            }
        }
        if let Some(commands) = &mut fixtures.commands {
            for entry in &mut commands.entries {
                if let Some(path) = &mut entry.response.cwd
                    && let Some(mapped) = self.join_expanded_path(path)
                {
                    *path = mapped;
                }
            }
        }
        Ok(fixtures)
    }

    // Keys and opaque data retain their configuration identity; only literal fixture tokens are substituted.
    fn interpolate_config<T: serde::de::DeserializeOwned>(&self, mut value: Value) -> Result<T> {
        fn visit(context: &AttemptFixtureContext, value: &mut Value) -> Result<()> {
            match value {
                Value::String(text) => {
                    if text.contains("{{ mock_server.base_url }}")
                        && context.mock_server_base_url.is_none()
                    {
                        return Err(EvalError::Config(
                            "mock_server token requires an enabled fixture server".into(),
                        ));
                    }
                    *text = interpolate_fixture_string(
                        text,
                        &context.workspace.display().to_string(),
                        context.mock_server_base_url.as_deref(),
                    );
                }
                Value::Array(values) => {
                    for value in values {
                        visit(context, value)?;
                    }
                }
                Value::Object(values) => {
                    for value in values.values_mut() {
                        visit(context, value)?;
                    }
                }
                _ => {}
            }
            Ok(())
        }
        visit(self, &mut value)?;
        Ok(serde_json::from_value(value)?)
    }

    pub fn create(mock_server: Option<&MockServerHandle>) -> Result<Self> {
        let isolation_id = uuid::Uuid::new_v4().to_string();
        let workspace = std::env::temp_dir().join(format!("ai_agents_eval_{}", isolation_id));
        std::fs::create_dir_all(&workspace)?;
        let workspace = workspace.canonicalize()?;
        Ok(Self {
            isolation_id,
            workspace,
            mock_server_base_url: mock_server.map(|server| server.base_url.clone()),
        })
    }

    pub fn runtime_context(&self) -> HashMap<String, Value> {
        let mut context = HashMap::from([(
            "eval".to_string(),
            json!({"workspace": self.workspace.display().to_string()}),
        )]);
        if let Some(base_url) = &self.mock_server_base_url {
            context.insert("mock_server".to_string(), json!({"base_url": base_url}));
        }
        context
    }

    pub fn interpolate_llm_fixture(&self, config: &LlmFixtureConfig) -> Result<LlmFixtureConfig> {
        self.interpolate_llm_with_tools(config, &|name| {
            ai_agents_tools::builtin::get_builtin_tool(name).map(|tool| tool.policy_bindings())
        })
    }

    pub(crate) fn interpolate_llm_with_tools(
        &self,
        config: &LlmFixtureConfig,
        lookup: &dyn Fn(&str) -> Option<ToolPolicyBindings>,
    ) -> Result<LlmFixtureConfig> {
        let mut rewritten = config.clone();
        for response in &mut rewritten.responses {
            *response = self.interpolate_response(response, lookup)?;
        }
        for responses in rewritten.responses_by_alias.values_mut() {
            for response in responses {
                *response = self.interpolate_response(response, lookup)?;
            }
        }
        for outcomes in rewritten.outcomes_by_alias.values_mut() {
            for outcome in outcomes {
                if let LlmFixtureOutcome::Response { content } = outcome {
                    *content = self.interpolate_response(content, lookup)?;
                }
            }
        }
        Ok(rewritten)
    }

    fn interpolate_response(
        &self,
        response: &str,
        lookup: &dyn Fn(&str) -> Option<ToolPolicyBindings>,
    ) -> Result<String> {
        const WORKSPACE_TOKEN: &str = "{{ eval.workspace }}";
        const MOCK_SERVER_TOKEN: &str = "{{ mock_server.base_url }}";
        if !response.contains(WORKSPACE_TOKEN) && !response.contains(MOCK_SERVER_TOKEN) {
            return Ok(response.to_string());
        }
        if response.contains(MOCK_SERVER_TOKEN) && self.mock_server_base_url.is_none() {
            return Err(EvalError::Config(format!(
                "mock LLM response uses {} without an enabled fixtures.mock_server",
                MOCK_SERVER_TOKEN
            )));
        }
        let workspace = self.workspace.display().to_string();
        let mock_server = self.mock_server_base_url.as_deref();
        if let Ok(mut value) = serde_json::from_str::<Value>(response) {
            if response.contains(WORKSPACE_TOKEN) {
                match &mut value {
                    Value::Array(calls) => {
                        for call in calls {
                            join_mock_call_paths(call, &self.workspace, lookup);
                        }
                    }
                    call => join_mock_call_paths(call, &self.workspace, lookup),
                }
            }
            interpolate_json_strings(&mut value, &workspace, mock_server);
            return serde_json::to_string(&value).map_err(EvalError::from);
        }
        Ok(interpolate_fixture_string(
            response,
            &workspace,
            mock_server,
        ))
    }
}

// Only the declared filesystem arguments of a mock tool call are path operands.
// In particular, arbitrary JSON payloads can themselves contain a property called "path".
fn join_mock_call_paths(
    call: &mut Value,
    workspace: &Path,
    lookup: &dyn Fn(&str) -> Option<ToolPolicyBindings>,
) {
    let Some(bindings) = call.get("tool").and_then(Value::as_str).and_then(lookup) else {
        return;
    };
    let Some(args) = call.get_mut("arguments") else {
        return;
    };
    for binding in bindings.path_fields {
        let Some(field) = binding
            .field
            .split('.')
            .try_fold(&mut *args, |value, segment| value.get_mut(segment))
        else {
            continue;
        };
        // Path policy bindings accept a string or a list of strings.
        let paths = match field {
            Value::Array(items) => items.as_mut_slice(),
            single => std::slice::from_mut(single),
        };
        for path in paths {
            if let Value::String(text) = path
                && let Some(joined) = joined_workspace_path(text, workspace)
            {
                *text = joined;
            }
        }
    }
}

fn interpolate_json_strings(value: &mut Value, workspace: &str, mock_server: Option<&str>) {
    match value {
        Value::String(text) => *text = interpolate_fixture_string(text, workspace, mock_server),
        Value::Array(values) => {
            for value in values {
                interpolate_json_strings(value, workspace, mock_server);
            }
        }
        Value::Object(values) => {
            let previous = std::mem::take(values);
            for (key, mut value) in previous {
                interpolate_json_strings(&mut value, workspace, mock_server);
                values.insert(
                    interpolate_fixture_string(&key, workspace, mock_server),
                    value,
                );
            }
        }
        _ => {}
    }
}

// Structured fixtures express workspace descendants with portable slash-separated paths.
// Join only ordinary relative components so a token cannot replace the root with a drive or normalize traversal.
fn joined_workspace_path(value: &str, workspace: &Path) -> Option<String> {
    join_workspace_descendant(value.strip_prefix("{{ eval.workspace }}/")?, workspace)
}

fn join_workspace_descendant(suffix: &str, workspace: &Path) -> Option<String> {
    if !suffix.contains("{{")
        && suffix
            .split('/')
            .all(|part| Path::new(part).file_name() == Some(part.as_ref()))
    {
        let mut path = workspace.to_owned();
        path.extend(suffix.split('/'));
        return Some(path.display().to_string());
    }
    None
}

fn interpolate_fixture_string(value: &str, workspace: &str, mock_server: Option<&str>) -> String {
    let value = value.replace("{{ eval.workspace }}", workspace);
    match mock_server {
        Some(base_url) => value.replace("{{ mock_server.base_url }}", base_url),
        None => value,
    }
}

/// Shared in-memory log of tool executions for one attempt.
#[derive(Clone, Default)]
pub struct RecordingToolLog {
    /// Wrapped implementation or shared storage.
    inner: Arc<Mutex<Vec<ToolExecutionRecord>>>,
}

impl From<&ai_agents_core::ToolCallSource> for ToolExecutionSource {
    fn from(source: &ai_agents_core::ToolCallSource) -> Self {
        match source {
            ai_agents_core::ToolCallSource::Model => Self::Llm,
            ai_agents_core::ToolCallSource::Skill { .. } => Self::Skill,
            ai_agents_core::ToolCallSource::Plan { .. } => Self::Plan,
            ai_agents_core::ToolCallSource::StateAction { .. } => Self::StateAction,
            ai_agents_core::ToolCallSource::Orchestration => Self::Orchestration,
            ai_agents_core::ToolCallSource::Spawner => Self::Spawner,
            ai_agents_core::ToolCallSource::EvalFixture => Self::Mock,
            ai_agents_core::ToolCallSource::Task => Self::Task,
            ai_agents_core::ToolCallSource::Fallback { .. }
            | ai_agents_core::ToolCallSource::Manual => Self::Llm,
        }
    }
}

fn state_from_source(source: &ai_agents_core::ToolCallSource) -> Option<String> {
    match source {
        ai_agents_core::ToolCallSource::StateAction { state, .. } => state.clone(),
        _ => None,
    }
}

impl RecordingToolLog {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.inner.lock().len()
    }

    pub fn is_empty(&self) -> bool {
        self.inner.lock().is_empty()
    }

    pub fn push(&self, record: ToolExecutionRecord) {
        self.inner.lock().push(record);
    }

    /// Record evidence produced by the shared runtime executor.
    pub fn push_executor_record(&self, record: &ai_agents_core::ToolExecutionRecord) {
        let output = record.success.then(|| {
            serde_json::from_str(&record.output).unwrap_or(Value::String(record.output.clone()))
        });
        let mut metadata = record.metadata.clone();
        metadata.insert("executed".to_string(), Value::Bool(record.executed));
        metadata.insert(
            "policy".to_string(),
            serde_json::to_value(&record.policy).unwrap_or(Value::Null),
        );
        metadata.insert(
            "approval".to_string(),
            serde_json::to_value(&record.approval).unwrap_or(Value::Null),
        );
        metadata.insert("timed_out".to_string(), Value::Bool(record.timed_out));
        metadata.insert("cancelled".to_string(), Value::Bool(record.cancelled));
        self.push(ToolExecutionRecord {
            call_id: record.call_id.clone(),
            tool_id: record.canonical_id.clone(),
            requested_name: record.requested_name.clone(),
            source: ToolExecutionSource::from(&record.source),
            state: state_from_source(&record.source),
            actor_id: None,
            arguments_original: record.arguments.clone(),
            arguments_executed: record.executed_arguments.clone(),
            executed: record.executed,
            success: record.success,
            output,
            error: (!record.success).then_some(record.output.clone()),
            metadata: Some(serde_json::to_value(metadata).unwrap_or(Value::Null)),
            started_at: record.started_at,
            duration_ms: record.duration_ms,
            observability_span_id: None,
        });
    }

    pub fn records_since(&self, index: usize) -> Vec<ToolExecutionRecord> {
        self.inner.lock().iter().skip(index).cloned().collect()
    }
}

pub fn resolve_fixture_context(
    config: &FixturesConfig,
    base_dir: &Path,
) -> Result<HashMap<String, Value>> {
    let mut result = HashMap::new();
    if let Some(path) = &config.context_file {
        let resolved = resolve_path(base_dir, path);
        let content = std::fs::read_to_string(&resolved).map_err(|error| {
            EvalError::Config(format!(
                "failed to read context_file '{}': {}",
                resolved.display(),
                error
            ))
        })?;
        let value: Value = serde_json::from_str(&content).map_err(|error| {
            EvalError::Config(format!(
                "failed to parse context_file '{}': {}",
                resolved.display(),
                error
            ))
        })?;
        merge_object_into_map(&mut result, value)?;
    }
    if let Some(value) = &config.context {
        merge_object_into_map(&mut result, value.clone())?;
    }
    Ok(result)
}

fn merge_object_into_map(target: &mut HashMap<String, Value>, value: Value) -> Result<()> {
    let Value::Object(map) = value else {
        return Err(EvalError::Config(
            "fixture context must be a JSON object".into(),
        ));
    };
    for (key, value) in map {
        target.insert(key, value);
    }
    Ok(())
}

fn resolve_path(base_dir: &Path, path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        base_dir.join(path)
    }
}

pub async fn start_mock_server(
    config: Option<&MockServerConfig>,
) -> Result<Option<MockServerHandle>> {
    let Some(config) = config else {
        return Ok(None);
    };
    if !config.enabled {
        return Ok(None);
    }
    let routes = config
        .routes
        .iter()
        .cloned()
        .map(serde_json::from_value::<MockRoute>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let port = config.port.unwrap_or(0);
    let listener = TcpListener::bind(("127.0.0.1", port))
        .await
        .map_err(|error| EvalError::Runtime(format!("failed to start mock server: {}", error)))?;
    let addr = listener.local_addr().map_err(|error| {
        EvalError::Runtime(format!("failed to read mock server addr: {}", error))
    })?;
    let base_url = format!("http://{}", addr);
    let task = tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let routes = routes.clone();
            tokio::spawn(async move {
                let _ = handle_mock_connection(stream, routes).await;
            });
        }
    });
    Ok(Some(MockServerHandle { base_url, task }))
}

async fn handle_mock_connection(
    mut stream: tokio::net::TcpStream,
    routes: Vec<MockRoute>,
) -> std::io::Result<()> {
    let mut buffer = vec![0_u8; 8192];
    let read = stream.read(&mut buffer).await?;
    let request = String::from_utf8_lossy(&buffer[..read]);
    let first_line = request.lines().next().unwrap_or_default();
    let mut parts = first_line.split_whitespace();
    let method = parts.next().unwrap_or_default();
    let path = parts.next().unwrap_or_default();
    let route = routes
        .iter()
        .find(|route| route.method.eq_ignore_ascii_case(method) && route.path == path);
    let (status, headers, body) = if let Some(route) = route {
        (
            route.status,
            route.headers.clone(),
            mock_body_to_string(&route.body),
        )
    } else {
        (
            404,
            HashMap::new(),
            serde_json::json!({"error":"not found"}).to_string(),
        )
    };
    let reason = match status {
        200 => "OK",
        201 => "Created",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        500 => "Internal Server Error",
        _ => "OK",
    };
    let mut response = format!(
        "HTTP/1.1 {} {}\r\nContent-Length: {}\r\nContent-Type: application/json\r\nConnection: close\r\n",
        status,
        reason,
        body.len()
    );
    for (key, value) in headers {
        response.push_str(&format!("{}: {}\r\n", key, value));
    }
    response.push_str("\r\n");
    response.push_str(&body);
    stream.write_all(response.as_bytes()).await?;
    Ok(())
}

fn mock_body_to_string(body: &Value) -> String {
    if let Some(text) = body.as_str() {
        text.to_string()
    } else {
        serde_json::to_string(body).unwrap_or_else(|_| "null".to_string())
    }
}

pub fn build_tool_registry(
    fixtures: &FixturesConfig,
    log: RecordingToolLog,
) -> Result<ToolRegistry> {
    build_tool_registry_for_routing(fixtures, log, false)
}

// Connect harness-owned extraction only for the explicit hierarchy opt-in.
pub(crate) fn build_tool_registry_for_routing(
    fixtures: &FixturesConfig,
    log: RecordingToolLog,
    hierarchy: bool,
) -> Result<ToolRegistry> {
    let builtin = create_builtin_registry();
    let mut registry = ToolRegistry::new();
    let provider: Arc<dyn DiagnosticsProvider> = if let Some(diagnostics) = &fixtures.diagnostics {
        Arc::new(StaticDiagnosticsProvider::with_availability(
            diagnostics.items.clone(),
            diagnostics.available,
        ))
    } else {
        Arc::new(UnavailableDiagnosticsProvider)
    };
    builtin.set_diagnostics_provider(provider.clone());
    registry.set_diagnostics_provider(provider);

    if let Some(commands) = &fixtures.commands {
        let responses = commands
            .entries
            .iter()
            .map(|entry| (entry.argv.clone(), entry.response.clone()))
            .collect();
        let runner = Arc::new(StaticCommandRunner::with_availability(
            responses,
            commands.available,
        ));
        builtin.set_command_runner(runner.clone());
        registry.set_command_runner(runner);
    }

    let search_provider: Arc<dyn WebSearchProvider> = if let Some(web_search) = &fixtures.web_search
    {
        let responses = web_search
            .entries
            .iter()
            .map(|entry| (entry.query.clone(), entry.response.clone()))
            .collect();
        Arc::new(StaticWebSearchProvider::with_availability(
            responses,
            web_search.available,
        ))
    } else {
        Arc::new(UnavailableWebSearchProvider)
    };
    builtin.set_web_search_provider(search_provider.clone());
    registry.set_web_search_provider(search_provider);

    for (id, mock) in &fixtures.tools {
        let contract = builtin.get(id);
        registry
            .register(Arc::new(RecordingTool::new(
                Arc::new(MockTool::new(id.clone(), mock.clone(), contract)),
                log.clone(),
                ToolExecutionSource::Mock,
            )))
            .map_err(|error| EvalError::Config(error.to_string()))?;
    }

    let web_fetch = fixtures
        .web_fetch_transport
        .as_ref()
        .map(|config| {
            build_web_fetch_fixture_tool(
                config,
                hierarchy.then(|| registry.web_fetch_extractor_slot()),
            )
        })
        .transpose()?;
    for id in builtin.list_ids() {
        if fixtures.tools.contains_key(&id) {
            continue;
        }
        let tool = if id == "web_fetch" {
            web_fetch.clone().or_else(|| {
                if hierarchy {
                    Some(Arc::new(WebFetchTool::with_extractor_slot(
                        registry.web_fetch_extractor_slot(),
                    )) as Arc<dyn Tool>)
                } else {
                    builtin.get(&id)
                }
            })
        } else {
            builtin.get(&id)
        };
        if let Some(tool) = tool {
            registry
                .register(Arc::new(RecordingTool::new(
                    tool,
                    log.clone(),
                    ToolExecutionSource::Llm,
                )))
                .map_err(|error| EvalError::Config(error.to_string()))?;
        }
    }

    Ok(registry)
}

type FixtureExtractorSlot = Arc<parking_lot::RwLock<Option<Arc<dyn LLMProvider>>>>;

fn build_web_fetch_fixture_tool(
    config: &WebFetchTransportFixtureConfig,
    extractor: Option<FixtureExtractorSlot>,
) -> Result<Arc<dyn Tool>> {
    let mut routes = HashMap::new();
    for route in &config.routes {
        let normalized_url = reqwest::Url::parse(&route.url)
            .map_err(|error| {
                EvalError::Config(format!(
                    "invalid fixtures.web_fetch_transport route URL '{}': {}",
                    route.url, error
                ))
            })?
            .to_string();
        let content_type = header_value(&route.headers, "content-type").map(str::to_string);
        let location = header_value(&route.headers, "location").map(str::to_string);
        let response = WebFetchTransportResponse {
            status: route.status,
            content_type,
            location,
            body: mock_body_to_string(&route.body).into_bytes(),
        };
        if routes.insert(normalized_url.clone(), response).is_some() {
            return Err(EvalError::Config(format!(
                "duplicate fixtures.web_fetch_transport route URL '{}'",
                normalized_url
            )));
        }
    }
    let transport = Arc::new(FixtureWebFetchTransport { routes });
    let resolver = Arc::new(FixtureWebFetchResolver);
    Ok(Arc::new(match extractor {
        Some(slot) => WebFetchTool::with_extractor_slot_and_transport(slot, transport, resolver),
        None => WebFetchTool::with_transport_and_resolver(transport, resolver),
    }))
}

fn header_value<'a>(headers: &'a HashMap<String, String>, name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(key, _)| key.eq_ignore_ascii_case(name))
        .map(|(_, value)| value.as_str())
}

struct FixtureWebFetchTransport {
    routes: HashMap<String, WebFetchTransportResponse>,
}

#[async_trait]
impl WebFetchTransport for FixtureWebFetchTransport {
    async fn send(
        &self,
        request: WebFetchTransportRequest,
    ) -> std::result::Result<WebFetchTransportResponse, String> {
        self.routes
            .get(&request.url)
            .cloned()
            .ok_or_else(|| format!("No fixtures.web_fetch_transport route for {}", request.url))
    }
}

struct FixtureWebFetchResolver;

#[async_trait]
impl WebFetchResolver for FixtureWebFetchResolver {
    async fn resolve(&self, _host: &str, _port: u16) -> std::result::Result<Vec<IpAddr>, String> {
        Ok(vec![IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34))])
    }
}

/// Tool implementation returning a configured eval fixture result.
#[derive(Clone)]
struct MockTool {
    /// Stable identifier for this item.
    id: String,
    /// Configuration used by this component.
    config: ToolMockConfig,
    /// Built-in contract preserved while fixture execution replaces the implementation.
    contract: Option<Arc<dyn Tool>>,
}

impl MockTool {
    fn new(id: String, config: ToolMockConfig, contract: Option<Arc<dyn Tool>>) -> Self {
        Self {
            id,
            config,
            contract,
        }
    }
}

#[async_trait]
impl Tool for MockTool {
    // Preserve preparation requirements but never dispatch the real backend or certify a canned result as its observation.
    fn bind_host_operation(&self) -> Option<ai_agents_core::HostToolBinding> {
        let mut bound = self.contract.as_ref()?.bind_host_operation()?;
        bound.operation = "eval.fixture";
        bound.tool = Arc::new(self.clone());
        Some(bound)
    }

    fn id(&self) -> &str {
        &self.id
    }

    fn name(&self) -> &str {
        self.contract
            .as_ref()
            .map_or(self.id.as_str(), |tool| tool.name())
    }

    fn description(&self) -> &str {
        self.contract
            .as_ref()
            .map_or("Evaluation mock tool", |tool| tool.description())
    }

    fn input_schema(&self) -> Value {
        self.contract.as_ref().map_or_else(
            || serde_json::json!({"type": "object"}),
            |tool| tool.input_schema(),
        )
    }

    fn safety_metadata(&self) -> ai_agents_core::ToolSafetyMetadata {
        self.contract.as_ref().map_or_else(
            ai_agents_core::ToolSafetyMetadata::conservative_unknown,
            |tool| tool.safety_metadata(),
        )
    }

    fn classify_call(&self, args: &Value) -> ai_agents_core::ToolCallClassification {
        self.contract.as_ref().map_or_else(
            || ai_agents_core::ToolCallClassification::from_metadata(&self.safety_metadata()),
            |tool| tool.classify_call(args),
        )
    }

    fn policy_bindings(&self) -> ToolPolicyBindings {
        self.contract
            .as_ref()
            .map_or_else(ToolPolicyBindings::default, |tool| tool.policy_bindings())
    }

    async fn execute(
        &self,
        _args: Value,
        _ctx: ai_agents_core::ToolExecutionContext,
    ) -> ToolResult {
        let output = if self.config.output.is_string() {
            self.config.output.as_str().unwrap_or_default().to_string()
        } else {
            serde_json::to_string(&self.config.output).unwrap_or_else(|_| "null".to_string())
        };
        ToolResult {
            success: self.config.success,
            output,
            metadata: None,
        }
    }
}

/// Tool wrapper that records calls before returning the inner result.
struct RecordingTool {
    /// Wrapped implementation or shared storage.
    inner: Arc<dyn Tool>,
}

impl RecordingTool {
    fn new(inner: Arc<dyn Tool>, _log: RecordingToolLog, _source: ToolExecutionSource) -> Self {
        Self { inner }
    }
}

#[async_trait]
impl Tool for RecordingTool {
    fn bind_host_operation(&self) -> Option<ai_agents_core::HostToolBinding> {
        let mut binding = self.inner.bind_host_operation()?;
        binding.tool = Arc::new(Self {
            inner: binding.tool,
        });
        Some(binding)
    }

    fn id(&self) -> &str {
        self.inner.id()
    }

    fn name(&self) -> &str {
        self.inner.name()
    }

    fn description(&self) -> &str {
        self.inner.description()
    }

    fn input_schema(&self) -> Value {
        self.inner.input_schema()
    }

    fn safety_metadata(&self) -> ai_agents_core::ToolSafetyMetadata {
        self.inner.safety_metadata()
    }

    fn classify_call(&self, args: &Value) -> ai_agents_core::ToolCallClassification {
        self.inner.classify_call(args)
    }

    fn policy_bindings(&self) -> ToolPolicyBindings {
        self.inner.policy_bindings()
    }

    async fn execute(&self, args: Value, ctx: ToolExecutionContext) -> ToolResult {
        self.inner.execute(args, ctx).await
    }

    // Recording remains in shared executor hooks; forwarding must not erase the wrapped implementation's task protocol.
    async fn execute_task(
        &self,
        args: Value,
        ctx: ToolExecutionContext,
    ) -> ai_agents_core::Result<ToolResult> {
        self.inner.execute_task(args, ctx).await
    }
    fn supports_task_messages(&self) -> bool {
        self.inner.supports_task_messages()
    }
    fn manages_task_todos(&self) -> bool {
        self.inner.manages_task_todos()
    }
    fn task_question(&self, args: &Value) -> ai_agents_core::Result<Option<Value>> {
        self.inner.task_question(args)
    }
    fn task_question_result(
        &self,
        args: &Value,
        answer: &Value,
    ) -> ai_agents_core::Result<ToolResult> {
        self.inner.task_question_result(args, answer)
    }
    async fn execute_task_question(
        &self,
        args: Value,
        answer: Value,
        ctx: ToolExecutionContext,
    ) -> ToolResult {
        self.inner.execute_task_question(args, answer, ctx).await
    }
    fn declared_write_footprint(
        &self,
        args: &Value,
        ctx: &ToolExecutionContext,
        max_targets: usize,
    ) -> ai_agents_core::Result<Option<ai_agents_core::autonomy::ToolWriteFootprint>> {
        self.inner.declared_write_footprint(args, ctx, max_targets)
    }
}

pub fn build_llm_registry(
    spec: &AgentSpec,
    fixtures: &LlmFixtureConfig,
    base_dir: &Path,
) -> Result<(LLMRegistry, Option<Arc<dyn LLMProvider>>)> {
    build_llm_registry_with(
        spec,
        fixtures,
        base_dir,
        SequenceOutcome::text,
        |_, provider| provider,
    )
}

// Install scenario recording and budget layers only around providers that can actually dispatch.
pub(crate) fn build_llm_registry_with(
    spec: &AgentSpec,
    fixtures: &LlmFixtureConfig,
    base_dir: &Path,
    mut mock_text: impl FnMut(&str) -> SequenceOutcome,
    prepare_generation: impl Fn(
        &ai_agents_runtime::spec::LLMConfig,
        Arc<dyn LLMProvider>,
    ) -> Arc<dyn LLMProvider>,
) -> Result<(LLMRegistry, Option<Arc<dyn LLMProvider>>)> {
    let mut registry = LLMRegistry::new();
    let aliases = if spec.llms.is_empty() {
        vec![(
            "default".to_string(),
            spec.llm.as_config().cloned().unwrap_or_default(),
        )]
    } else {
        spec.llms
            .iter()
            .map(|(alias, config)| (alias.clone(), config.clone()))
            .collect()
    };

    let cassette_records = if fixtures.mode == LlmFixtureMode::Replay {
        load_cassette_records(fixtures, base_dir)?
    } else {
        Vec::new()
    };
    let cassette_writer = if fixtures.mode == LlmFixtureMode::Record {
        let path = fixtures
            .cassette
            .as_ref()
            .map(|path| resolve_path(base_dir, path))
            .unwrap_or_else(|| base_dir.join("llm_cassette.jsonl"));
        Some(CassetteWriter::shared(path)?)
    } else {
        None
    };
    let mut judge_provider = None;

    for (alias, config) in aliases {
        if ai_agents_llm::providers::unified::is_choice_protocol(
            config.extra.get("protocol").and_then(Value::as_str),
        ) {
            // Keep role resolution exact without opening a paid client or consuming a text fixture.
            registry.register(alias, Arc::new(UnavailableChoiceFixture));
            continue;
        }
        let fixture_delay_ms = fixtures.delays_by_alias.get(&alias).copied().unwrap_or(0);
        let provider = match fixtures.mode {
            LlmFixtureMode::Mock => {
                let fixture_outcomes =
                    load_mock_outcomes(fixtures, base_dir, &alias, &mut mock_text)?;
                Arc::new(
                    SequenceLLMProvider::new(fixture_outcomes, fixture_delay_ms)
                        .with_tools(FixtureTools::from_spec(&config)?),
                ) as Arc<dyn LLMProvider>
            }
            LlmFixtureMode::Replay => Arc::new(
                ReplayLLMProvider::new(
                    alias.clone(),
                    config.model.clone(),
                    cassette_records.clone(),
                    fixture_delay_ms,
                )
                .with_tools(FixtureTools::from_spec(&config)?),
            ) as Arc<dyn LLMProvider>,
            LlmFixtureMode::Real => build_real_provider(&config)?,
            LlmFixtureMode::Record => {
                let inner = build_real_provider(&config)?;
                Arc::new(RecordingLLMProvider::new(
                    inner,
                    alias.clone(),
                    config.model.clone(),
                    Arc::clone(
                        cassette_writer
                            .as_ref()
                            .expect("record mode preflights a cassette writer"),
                    ),
                )) as Arc<dyn LLMProvider>
            }
        };
        if judge_provider.is_none() {
            judge_provider = Some(provider.clone());
        }
        registry.register(alias, prepare_generation(&config, provider));
    }

    let default_alias = spec.llm.get_default_alias();
    registry.set_default(default_alias);
    if let Some(config) = spec.llm.router_roles() {
        registry.set_router_roles(config.clone());
    } else if let Some(router) = spec.llm.get_router_alias() {
        registry.set_router(router);
    }

    Ok((registry, judge_provider))
}

/// Reserves a choice-only alias in every fixture mode until evaluation supports typed decisions.
struct UnavailableChoiceFixture;

impl UnavailableChoiceFixture {
    fn error() -> LLMError {
        LLMError::Config("scenario evaluation does not support structured choice calls".into())
    }
}

#[async_trait]
impl LLMProvider for UnavailableChoiceFixture {
    fn validate_generation(
        &self,
        _: &ai_agents_core::GenerationRequest<'_>,
    ) -> std::result::Result<ai_agents_core::GenerationSupport, LLMError> {
        Err(Self::error())
    }

    fn uses_choice_for_routing(&self) -> bool {
        true
    }

    fn validate_choice(
        &self,
        _: &ai_agents_core::ChoiceRequest<'_>,
    ) -> std::result::Result<(), LLMError> {
        Err(Self::error())
    }

    async fn complete(
        &self,
        _: &[ChatMessage],
        _: Option<&LLMConfig>,
    ) -> std::result::Result<LLMResponse, LLMError> {
        Err(Self::error())
    }

    async fn complete_stream(
        &self,
        _: &[ChatMessage],
        _: Option<&LLMConfig>,
    ) -> std::result::Result<
        Box<dyn Stream<Item = std::result::Result<LLMChunk, LLMError>> + Unpin + Send>,
        LLMError,
    > {
        Err(Self::error())
    }

    fn is_terminal_error(&self, _: &LLMError) -> bool {
        true
    }

    fn provider_name(&self) -> &str {
        "eval-unavailable-choice"
    }

    fn supports(&self, _: LLMFeature) -> bool {
        false
    }
}

fn build_real_provider(
    config: &ai_agents_runtime::spec::LLMConfig,
) -> Result<Arc<dyn LLMProvider>> {
    use std::str::FromStr;
    let provider_type = ProviderType::from_str(&config.provider)
        .map_err(|error| EvalError::Config(error.to_string()))?;
    let core_config = config.to_provider_config(provider_type);
    let base_url = config.base_url.clone().or_else(|| {
        config
            .extra
            .get("base_url")
            .and_then(Value::as_str)
            .map(str::to_string)
    });
    let api_key = provider_type
        .configured_api_key_at(
            config.api_key_env.as_deref(),
            config
                .extra
                .get("protocol")
                .and_then(serde_json::Value::as_str),
            base_url.as_deref(),
        )
        .map_err(|error| EvalError::Config(error.to_string()))?;
    let mut provider = UnifiedLLMProvider::from_spec_config(
        provider_type,
        &config.model,
        api_key,
        base_url,
        core_config,
    )
    .map_err(|error| EvalError::Runtime(error.to_string()))?;
    if let Some(value) = config.function_calling {
        provider = provider.with_feature_override(LLMFeature::FunctionCalling, value);
    }
    if let Some(choice) = config.tool_choice.clone() {
        provider = provider
            .with_validated_tool_choice(choice)
            .map_err(|error| EvalError::Config(error.to_string()))?;
    }
    if let Some(value) = config.vision {
        provider = provider.with_feature_override(LLMFeature::Vision, value);
    }
    if let Some(value) = config.json_mode {
        provider = provider.with_feature_override(LLMFeature::JsonMode, value);
    }
    Ok(Arc::new(provider))
}

fn load_mock_outcomes(
    config: &LlmFixtureConfig,
    base_dir: &Path,
    alias: &str,
    mock_text: &mut impl FnMut(&str) -> SequenceOutcome,
) -> Result<Vec<SequenceOutcome>> {
    let records = load_cassette_records(config, base_dir)?;
    if let Some(outcomes) = config
        .outcomes_by_alias
        .get(alias)
        .filter(|v| !v.is_empty())
    {
        return Ok(outcomes
            .iter()
            .map(|outcome| match outcome {
                LlmFixtureOutcome::Response { content } => mock_text(content),
                LlmFixtureOutcome::Error { message, status } => SequenceOutcome::Error {
                    message: message.clone(),
                    status: *status,
                },
            })
            .collect());
    }
    if let Some(message) = config.errors_by_alias.get(alias) {
        return Ok(vec![SequenceOutcome::Error {
            message: message.clone(),
            status: None,
        }]);
    }
    let mut outcomes: Vec<_> = config
        .responses_by_alias
        .get(alias)
        .unwrap_or(&config.responses)
        .iter()
        .map(|content| mock_text(content))
        .collect();
    outcomes.extend(
        records
            .into_iter()
            .filter(|record| record.alias == alias)
            .map(|record| SequenceOutcome::Response(record.response)),
    );
    if outcomes.is_empty() {
        outcomes.push(SequenceOutcome::text("Mock response"));
    }
    Ok(outcomes)
}

fn load_cassette_records(
    config: &LlmFixtureConfig,
    base_dir: &Path,
) -> Result<Vec<CassetteRecord>> {
    let mut records = Vec::new();
    if let Some(path) = &config.cassette {
        let resolved = resolve_path(base_dir, path);
        if resolved.exists() {
            let content = std::fs::read_to_string(&resolved)?;
            for line in content.lines().filter(|line| !line.trim().is_empty()) {
                records.push(serde_json::from_str(line)?);
            }
        }
    }
    Ok(records)
}

/// One recorded LLM response used by replay and record modes.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct CassetteRecord {
    /// LLM alias used for this provider or cassette record.
    alias: String,
    /// Model or relationship model name.
    model: String,
    /// Stable hash of messages and request config.
    request_hash: String,
    /// Hash format version.
    #[serde(default)]
    request_hash_version: Option<String>,
    /// Assistant response text or redacted output value.
    response: LLMResponse,
}

#[derive(Clone)]
pub(crate) enum SequenceOutcome {
    Template {
        context: Arc<AttemptFixtureContext>,
        text: String,
    },
    Response(LLMResponse),
    Error {
        message: String,
        status: Option<u16>,
    },
}

impl SequenceOutcome {
    fn text(text: &str) -> Self {
        Self::Response(LLMResponse::new(text, FinishReason::Stop))
    }
}

// Shared sequences own only the attempt values. Tool path roles belong to the runtime consuming each response.
pub(crate) struct FixtureTemplates(Arc<AttemptFixtureContext>);

impl FixtureTemplates {
    pub(crate) fn new(
        context: &AttemptFixtureContext,
        fixtures: &LlmFixtureConfig,
    ) -> Result<Self> {
        let texts = fixtures
            .responses
            .iter()
            .chain(fixtures.responses_by_alias.values().flatten())
            .chain(fixtures.outcomes_by_alias.values().flatten().filter_map(
                |outcome| match outcome {
                    LlmFixtureOutcome::Response { content } => Some(content),
                    _ => None,
                },
            ));
        for text in texts {
            if text.contains("{{ mock_server.base_url }}") && context.mock_server_base_url.is_none()
            {
                return Err(EvalError::Config("mock LLM response uses {{ mock_server.base_url }} without an enabled fixtures.mock_server".into()));
            }
        }
        Ok(Self(Arc::new(context.clone())))
    }

    pub(crate) fn prepare(&self, text: &str) -> SequenceOutcome {
        if text.contains("{{ eval.workspace }}") || text.contains("{{ mock_server.base_url }}") {
            SequenceOutcome::Template {
                context: self.0.clone(),
                text: text.to_owned(),
            }
        } else {
            SequenceOutcome::text(text)
        }
    }
}

// Keep fixture transport offline while using the preset's real request capabilities.
struct FixtureTools {
    preset: Option<ProviderType>,
    model: String,
    config: LLMConfig,
    enabled: Option<bool>,
    choice: Option<ToolChoice>,
}

impl Default for FixtureTools {
    fn default() -> Self {
        Self {
            preset: None,
            model: String::new(),
            config: LLMConfig {
                temperature: None,
                top_p: None,
                ..Default::default()
            },
            enabled: None,
            choice: None,
        }
    }
}

impl FixtureTools {
    fn from_spec(config: &ai_agents_runtime::spec::LLMConfig) -> Result<Self> {
        let preset = config.provider.parse::<ProviderType>().ok();
        let tools = Self {
            preset,
            model: config.model.clone(),
            config: preset
                .map(|p| config.to_provider_config(p))
                .unwrap_or_else(|| LLMConfig {
                    temperature: config.temperature,
                    top_p: config.top_p,
                    max_tokens: config.max_tokens,
                    timeout_seconds: config.timeout_seconds,
                    reasoning: config.reasoning,
                    reasoning_effort: config.reasoning_effort.clone(),
                    reasoning_budget_tokens: config.reasoning_budget_tokens,
                    extra: config.extra.clone(),
                    ..Default::default()
                }),
            enabled: config.function_calling,
            choice: config.tool_choice.clone(),
        };
        if let (Some(preset), Some(choice)) = (tools.preset, &tools.choice) {
            preset
                .validate_declared_tool_choice(&tools.model, &tools.config, tools.enabled, choice)
                .map_err(|error| EvalError::Config(error.to_string()))?;
        }
        Ok(tools)
    }

    fn auxiliary_config(&self, max_tokens: u32) -> LLMConfig {
        self.preset.map_or_else(
            || {
                let mut config = self.config.clone();
                config.max_tokens = Some(config.max_tokens.unwrap_or(max_tokens).min(max_tokens));
                config
            },
            |preset| preset.auxiliary_config(&self.config, max_tokens),
        )
    }

    fn allows_prompt(&self) -> bool {
        self.preset.is_none_or(ProviderType::allows_prompt_tools)
    }

    fn supports_native(&self, choice: &ToolChoice, synthetic_default: bool) -> bool {
        self.preset.map_or(synthetic_default, |preset| {
            preset.supports_native_tool_choice(&self.model, &self.config, self.enabled, choice)
        })
    }
}

/// Deterministic LLM provider returning fixture outcomes in order.
struct SequenceLLMProvider {
    /// Ordered response and error outcomes used by mock mode.
    outcomes: Arc<Vec<SequenceOutcome>>,
    /// Zero-based turn index within the scenario.
    index: Mutex<usize>,
    /// Fixed delay before returning a response.
    delay_ms: u64,
    tools: FixtureTools,
}

/// LLM provider replaying cassette records by request hash.
struct ReplayLLMProvider {
    /// LLM alias used for this provider or cassette record.
    alias: String,
    /// Model or relationship model name.
    model: String,
    /// Cassette records available for hash matching.
    records: Arc<Vec<CassetteRecord>>,
    /// Fixed delay before returning a replayed response.
    delay_ms: u64,
    tools: FixtureTools,
}

impl SequenceLLMProvider {
    fn new(outcomes: Vec<SequenceOutcome>, delay_ms: u64) -> Self {
        Self {
            outcomes: Arc::new(outcomes),
            index: Mutex::new(0),
            delay_ms,
            tools: FixtureTools::default(),
        }
    }

    fn with_tools(mut self, tools: FixtureTools) -> Self {
        self.tools = tools;
        self
    }

    async fn wait_if_configured(&self) {
        if self.delay_ms > 0 {
            tokio::time::sleep(Duration::from_millis(self.delay_ms)).await;
        }
    }

    fn next_outcome(&self) -> std::result::Result<LLMResponse, LLMError> {
        let mut index = self.index.lock();
        let outcome = self.outcomes.get(*index).or_else(|| self.outcomes.last());
        if *index + 1 < self.outcomes.len() {
            *index += 1;
        }
        drop(index);
        match outcome {
            Some(SequenceOutcome::Template { context, text }) => context
                .interpolate_response(
                    text,
                    &ai_agents_runtime::RuntimeAgent::current_model_tool_policy_bindings,
                )
                .map(|content| LLMResponse::new(content, FinishReason::Stop))
                .map_err(|error| LLMError::Config(error.to_string())),
            Some(SequenceOutcome::Response(response)) => Ok(response.clone()),
            Some(SequenceOutcome::Error { message, status }) => Err(LLMError::API {
                message: message.clone(),
                status: *status,
            }),
            None => Ok(LLMResponse::new("Mock response", FinishReason::Stop)),
        }
    }
}

impl ReplayLLMProvider {
    fn new(alias: String, model: String, records: Vec<CassetteRecord>, delay_ms: u64) -> Self {
        Self {
            alias,
            model,
            records: Arc::new(records),
            delay_ms,
            tools: FixtureTools::default(),
        }
    }

    fn with_tools(mut self, tools: FixtureTools) -> Self {
        self.tools = tools;
        self
    }

    async fn wait_if_configured(&self) {
        if self.delay_ms > 0 {
            tokio::time::sleep(Duration::from_millis(self.delay_ms)).await;
        }
    }

    fn response_for(
        &self,
        messages: &[ChatMessage],
        config: Option<&LLMConfig>,
    ) -> std::result::Result<LLMResponse, LLMError> {
        let request_hash = hash_request(messages, config);
        self.response_for_hash(request_hash)
    }

    fn response_for_tools(
        &self,
        messages: &[ChatMessage],
        config: Option<&LLMConfig>,
        request: &LLMToolRequest,
    ) -> std::result::Result<LLMResponse, LLMError> {
        let request_hash = hash_tool_request(messages, config, request);
        self.response_for_hash(request_hash)
    }

    fn response_for_hash(
        &self,
        request_hash: String,
    ) -> std::result::Result<LLMResponse, LLMError> {
        self.records
            .iter()
            .find(|record| {
                record.alias == self.alias
                    && record.request_hash == request_hash
                    && (record.model == self.model || record.model.is_empty())
            })
            .map(|record| record.response.clone())
            .ok_or_else(|| LLMError::API {
                message: format!(
                    "replay cassette miss for alias '{}' model '{}' request {}",
                    self.alias, self.model, request_hash
                ),
                status: None,
            })
    }
}

#[async_trait]
impl LLMProvider for ReplayLLMProvider {
    fn configured_model(&self) -> Option<&str> {
        Some(&self.model)
    }

    fn usage_origin(&self) -> ai_agents_core::usage::UsageOrigin {
        ai_agents_core::usage::UsageOrigin::Replay
    }

    fn auxiliary_config(&self, max_tokens: u32) -> LLMConfig {
        self.tools.auxiliary_config(max_tokens)
    }

    async fn complete(
        &self,
        messages: &[ChatMessage],
        config: Option<&LLMConfig>,
    ) -> std::result::Result<LLMResponse, LLMError> {
        self.wait_if_configured().await;
        self.response_for(messages, config)
    }

    async fn complete_with_tools(
        &self,
        messages: &[ChatMessage],
        config: Option<&LLMConfig>,
        request: &LLMToolRequest,
    ) -> std::result::Result<LLMResponse, LLMError> {
        self.wait_if_configured().await;
        self.response_for_tools(messages, config, request)
    }

    fn allows_prompt_tools(&self) -> bool {
        self.tools.allows_prompt()
    }

    fn configured_tool_choice(&self) -> Option<ToolChoice> {
        self.tools.choice.clone()
    }

    fn supports_tool_choice(&self, choice: &ToolChoice) -> bool {
        self.tools.supports_native(choice, true)
    }

    async fn complete_stream(
        &self,
        messages: &[ChatMessage],
        config: Option<&LLMConfig>,
    ) -> std::result::Result<
        Box<dyn Stream<Item = std::result::Result<LLMChunk, LLMError>> + Unpin + Send>,
        LLMError,
    > {
        self.wait_if_configured().await;
        let response = self.response_for(messages, config)?;
        Ok(Box::new(futures::stream::iter(chunks_from_response(
            response,
        ))))
    }

    fn provider_name(&self) -> &str {
        "eval-replay"
    }

    fn supports(&self, feature: LLMFeature) -> bool {
        matches!(feature, LLMFeature::Streaming | LLMFeature::SystemMessages)
    }
}

#[async_trait]
impl LLMProvider for SequenceLLMProvider {
    fn configured_model(&self) -> Option<&str> {
        Some(&self.tools.model)
    }

    fn usage_origin(&self) -> ai_agents_core::usage::UsageOrigin {
        ai_agents_core::usage::UsageOrigin::Mock
    }

    fn auxiliary_config(&self, max_tokens: u32) -> LLMConfig {
        self.tools.auxiliary_config(max_tokens)
    }

    async fn complete(
        &self,
        _messages: &[ChatMessage],
        _config: Option<&LLMConfig>,
    ) -> std::result::Result<LLMResponse, LLMError> {
        self.wait_if_configured().await;
        self.next_outcome()
    }

    fn supports_tool_choice(&self, choice: &ToolChoice) -> bool {
        self.tools.supports_native(choice, false)
    }

    async fn complete_with_tools(
        &self,
        messages: &[ChatMessage],
        config: Option<&LLMConfig>,
        request: &LLMToolRequest,
    ) -> std::result::Result<LLMResponse, LLMError> {
        if !self.supports_tool_choice(&request.choice) {
            return Err(LLMError::Config(
                "fixture cannot perform requested native tool choice".into(),
            ));
        }
        self.complete(messages, config).await
    }

    fn allows_prompt_tools(&self) -> bool {
        self.tools.allows_prompt()
    }

    fn configured_tool_choice(&self) -> Option<ToolChoice> {
        self.tools.choice.clone()
    }

    async fn complete_stream(
        &self,
        _messages: &[ChatMessage],
        _config: Option<&LLMConfig>,
    ) -> std::result::Result<
        Box<dyn Stream<Item = std::result::Result<LLMChunk, LLMError>> + Unpin + Send>,
        LLMError,
    > {
        self.wait_if_configured().await;
        let response = self.next_outcome()?;
        Ok(Box::new(futures::stream::iter(chunks_from_response(
            response,
        ))))
    }

    fn provider_name(&self) -> &str {
        "eval-sequence"
    }

    fn supports(&self, feature: LLMFeature) -> bool {
        matches!(feature, LLMFeature::Streaming | LLMFeature::SystemMessages)
    }
}

fn chunks_from_response(response: LLMResponse) -> Vec<std::result::Result<LLMChunk, LLMError>> {
    let deltas = split_stream_content(&response.content);
    if deltas.is_empty() {
        return vec![Ok(LLMChunk::final_chunk(
            "",
            response.finish_reason,
            response.usage,
        ))];
    }
    let last_index = deltas.len() - 1;
    deltas
        .into_iter()
        .enumerate()
        .map(|(index, delta)| {
            if index == last_index {
                Ok(LLMChunk::final_chunk(
                    delta,
                    response.finish_reason.clone(),
                    response.usage,
                ))
            } else {
                Ok(LLMChunk::new(delta, false))
            }
        })
        .collect()
}

fn split_stream_content(content: &str) -> Vec<String> {
    if content.is_empty() {
        return Vec::new();
    }
    let words: Vec<&str> = content.split_whitespace().collect();
    if words.len() > 1 {
        return words
            .into_iter()
            .enumerate()
            .map(|(index, word)| {
                if index == 0 {
                    word.to_string()
                } else {
                    format!(" {}", word)
                }
            })
            .collect();
    }
    let chars: Vec<char> = content.chars().collect();
    if chars.len() <= 1 {
        return vec![content.to_string()];
    }
    let chunk_size = 4.min(chars.len().div_ceil(2));
    chars
        .chunks(chunk_size)
        .map(|chunk| chunk.iter().collect::<String>())
        .collect()
}

/// Synchronized writer shared by every provider targeting one cassette path.
const RECORD_ERROR_PREFIX: &str = "eval record contract error";

struct CassetteWriter {
    path: PathBuf,
    file: Mutex<File>,
}

impl CassetteWriter {
    fn shared(path: PathBuf) -> Result<Arc<Self>> {
        static WRITERS: OnceLock<Mutex<HashMap<PathBuf, Weak<CassetteWriter>>>> = OnceLock::new();
        let writers = WRITERS.get_or_init(|| Mutex::new(HashMap::new()));
        let mut writers = writers.lock();
        if let Some(writer) = writers.get(&path).and_then(Weak::upgrade) {
            return Ok(writer);
        }
        let writer = Arc::new(Self::open(path.clone())?);
        writers.insert(path, Arc::downgrade(&writer));
        Ok(writer)
    }

    fn open(path: PathBuf) -> Result<Self> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|error| {
                EvalError::Runtime(format!(
                    "failed to prepare LLM cassette '{}': {error}",
                    path.display()
                ))
            })?;
        }
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|error| {
                EvalError::Runtime(format!(
                    "failed to open LLM cassette '{}': {error}",
                    path.display()
                ))
            })?;
        Ok(Self {
            path,
            file: Mutex::new(file),
        })
    }

    fn append(&self, record: &CassetteRecord) -> std::result::Result<(), LLMError> {
        let encoded = serde_json::to_string(record).map_err(|error| self.write_error(error))?;
        let mut file = self.file.lock();
        writeln!(file, "{encoded}").map_err(|error| self.write_error(error))?;
        file.flush().map_err(|error| self.write_error(error))
    }

    fn write_error(&self, error: impl std::fmt::Display) -> LLMError {
        LLMError::API {
            message: format!(
                "{RECORD_ERROR_PREFIX}: failed to write LLM cassette '{}': {error}",
                self.path.display()
            ),
            status: None,
        }
    }
}

/// LLM provider wrapper appending responses to a cassette file.
struct RecordingLLMProvider {
    /// Wrapped implementation or shared storage.
    inner: Arc<dyn LLMProvider>,
    /// LLM alias used for this provider or cassette record.
    alias: String,
    /// Model or relationship model name.
    model: String,
    /// Synchronized cassette destination shared across aliases.
    writer: Arc<CassetteWriter>,
}

impl RecordingLLMProvider {
    fn new(
        inner: Arc<dyn LLMProvider>,
        alias: String,
        model: String,
        writer: Arc<CassetteWriter>,
    ) -> Self {
        Self {
            inner,
            alias,
            model,
            writer,
        }
    }
}

#[async_trait]
impl LLMProvider for RecordingLLMProvider {
    fn input_token_limit(&self) -> Option<u32> {
        self.inner.input_token_limit()
    }

    fn configured_model(&self) -> Option<&str> {
        self.inner.configured_model()
    }

    fn usage_origin(&self) -> ai_agents_core::usage::UsageOrigin {
        ai_agents_core::usage::UsageOrigin::Record
    }

    fn auxiliary_config(&self, max_tokens: u32) -> LLMConfig {
        self.inner.auxiliary_config(max_tokens)
    }

    async fn complete(
        &self,
        messages: &[ChatMessage],
        config: Option<&LLMConfig>,
    ) -> std::result::Result<LLMResponse, LLMError> {
        let response = self.inner.complete(messages, config).await?;
        let record = CassetteRecord {
            alias: self.alias.clone(),
            model: self.model.clone(),
            request_hash: hash_request(messages, config),
            request_hash_version: Some("sha256-v1".to_string()),
            response: response.clone(),
        };
        self.writer.append(&record)?;
        Ok(response)
    }

    async fn complete_with_tools(
        &self,
        messages: &[ChatMessage],
        config: Option<&LLMConfig>,
        request: &LLMToolRequest,
    ) -> std::result::Result<LLMResponse, LLMError> {
        let response = self
            .inner
            .complete_with_tools(messages, config, request)
            .await?;
        let record = CassetteRecord {
            alias: self.alias.clone(),
            model: self.model.clone(),
            request_hash: hash_tool_request(messages, config, request),
            request_hash_version: Some("sha256-v2-tools".to_string()),
            response: response.clone(),
        };
        self.writer.append(&record)?;
        Ok(response)
    }

    fn allows_prompt_tools(&self) -> bool {
        self.inner.allows_prompt_tools()
    }

    fn configured_tool_choice(&self) -> Option<ToolChoice> {
        self.inner.configured_tool_choice()
    }

    fn supports_tool_choice(&self, choice: &ToolChoice) -> bool {
        self.inner.supports_tool_choice(choice)
    }

    fn is_terminal_error(&self, error: &LLMError) -> bool {
        matches!(error, LLMError::API { message, .. } if message.starts_with(RECORD_ERROR_PREFIX))
            || self.inner.is_terminal_error(error)
    }

    async fn complete_stream(
        &self,
        messages: &[ChatMessage],
        config: Option<&LLMConfig>,
    ) -> std::result::Result<
        Box<dyn Stream<Item = std::result::Result<LLMChunk, LLMError>> + Unpin + Send>,
        LLMError,
    > {
        let _ = (messages, config);
        Err(LLMError::API {
            message: format!(
                "{RECORD_ERROR_PREFIX}: record mode does not support streaming because the stream cannot be recorded atomically"
            ),
            status: None,
        })
    }

    fn provider_name(&self) -> &str {
        self.inner.provider_name()
    }

    fn supports(&self, feature: LLMFeature) -> bool {
        feature != LLMFeature::Streaming && self.inner.supports(feature)
    }

    fn validate_generation(
        &self,
        request: &ai_agents_core::GenerationRequest<'_>,
    ) -> std::result::Result<ai_agents_core::GenerationSupport, LLMError> {
        if request.streaming {
            return Err(LLMError::Config(
                "recording does not support streaming".into(),
            ));
        }
        request.check(self.inner.as_ref())
    }

    fn validate_blocking_stream_fallback(&self) -> std::result::Result<(), LLMError> {
        self.inner.validate_blocking_stream_fallback()
    }
}

fn hash_request(messages: &[ChatMessage], config: Option<&LLMConfig>) -> String {
    let canonical_messages: Vec<Value> = messages
        .iter()
        .map(|message| {
            json!({
                "role": format!("{:?}", message.role),
                "content": message.content,
                "name": message.name,
            })
        })
        .collect();
    let canonical = json!({
        "version": "sha256-v1",
        "messages": canonical_messages,
        "config": config,
    });
    let encoded = serde_json::to_vec(&canonical).unwrap_or_default();
    let digest = Sha256::digest(encoded);
    format!("sha256-v1:{:x}", digest)
}

fn hash_tool_request(
    messages: &[ChatMessage],
    config: Option<&LLMConfig>,
    request: &LLMToolRequest,
) -> String {
    let canonical = json!({
        "version": "sha256-v2-tools",
        "base_request": hash_request(messages, config),
        "tool_request": request,
    });
    let encoded = serde_json::to_vec(&canonical).unwrap_or_default();
    let digest = Sha256::digest(encoded);
    format!("sha256-v2-tools:{:x}", digest)
}

fn default_status() -> u16 {
    200
}

fn default_true() -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingProvider {
        calls: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl LLMProvider for CountingProvider {
        async fn complete(
            &self,
            _messages: &[ChatMessage],
            _config: Option<&LLMConfig>,
        ) -> std::result::Result<LLMResponse, LLMError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(LLMResponse::new("counted response", FinishReason::Stop))
        }

        async fn complete_stream(
            &self,
            _messages: &[ChatMessage],
            _config: Option<&LLMConfig>,
        ) -> std::result::Result<
            Box<dyn Stream<Item = std::result::Result<LLMChunk, LLMError>> + Unpin + Send>,
            LLMError,
        > {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Err(LLMError::API {
                message: "unexpected stream call".to_string(),
                status: None,
            })
        }

        fn provider_name(&self) -> &str {
            "counting"
        }

        fn supports(&self, _feature: LLMFeature) -> bool {
            true
        }
    }

    #[test]
    fn runtime_tool_sources_preserve_existing_labels_and_distinguish_plan() {
        use ai_agents_core::ToolCallSource;

        let mappings = [
            (ToolCallSource::Model, ToolExecutionSource::Llm),
            (
                ToolCallSource::Skill {
                    skill_id: "skill".to_string(),
                    step_index: 0,
                },
                ToolExecutionSource::Skill,
            ),
            (
                ToolCallSource::Plan { step_index: 0 },
                ToolExecutionSource::Plan,
            ),
            (
                ToolCallSource::StateAction {
                    state: Some("ready".to_string()),
                    action_index: 0,
                },
                ToolExecutionSource::StateAction,
            ),
            (
                ToolCallSource::Orchestration,
                ToolExecutionSource::Orchestration,
            ),
            (ToolCallSource::Spawner, ToolExecutionSource::Spawner),
            (
                ToolCallSource::Fallback {
                    original_tool: "missing".to_string(),
                },
                ToolExecutionSource::Llm,
            ),
            (ToolCallSource::Task, ToolExecutionSource::Task),
            (ToolCallSource::Manual, ToolExecutionSource::Llm),
            (ToolCallSource::EvalFixture, ToolExecutionSource::Mock),
        ];

        for (source, expected) in mappings {
            assert_eq!(ToolExecutionSource::from(&source), expected);
        }
        assert_eq!(
            serde_json::to_value(ToolExecutionSource::Plan).unwrap(),
            json!("plan")
        );
    }

    #[test]
    fn llm_fixture_parses_tagged_outcomes_by_alias() {
        let config: FixturesConfig = serde_yaml::from_str(
            r#"
llm:
  mode: mock
  outcomes_by_alias:
    worker:
      - type: error
        message: transient overload
      - type: response
        content: recovered
"#,
        )
        .unwrap();

        assert_eq!(
            config.llm.outcomes_by_alias["worker"],
            vec![
                LlmFixtureOutcome::Error {
                    message: "transient overload".to_string(),
                    status: None,
                },
                LlmFixtureOutcome::Response {
                    content: "recovered".to_string(),
                },
            ]
        );
    }

    #[tokio::test]
    async fn sequence_provider_mixes_outcomes_with_independent_alias_cursors() {
        let config: LlmFixtureConfig = serde_yaml::from_str(
            r#"
mode: mock
outcomes_by_alias:
  alpha:
    - type: error
      message: retry alpha
    - type: response
      content: alpha recovered
  beta:
    - type: response
      content: beta first
    - type: response
      content: beta second
"#,
        )
        .unwrap();
        let alpha = SequenceLLMProvider::new(
            load_mock_outcomes(&config, Path::new("."), "alpha", &mut SequenceOutcome::text)
                .unwrap(),
            0,
        );
        let beta = SequenceLLMProvider::new(
            load_mock_outcomes(&config, Path::new("."), "beta", &mut SequenceOutcome::text)
                .unwrap(),
            0,
        );

        assert!(matches!(
            alpha.complete(&[], None).await,
            Err(LLMError::API { message, status: None }) if message == "retry alpha"
        ));
        assert_eq!(
            beta.complete(&[], None).await.unwrap().content,
            "beta first"
        );
        assert_eq!(
            alpha.complete(&[], None).await.unwrap().content,
            "alpha recovered"
        );
        assert_eq!(
            beta.complete(&[], None).await.unwrap().content,
            "beta second"
        );
        assert_eq!(
            alpha.complete(&[], None).await.unwrap().content,
            "alpha recovered"
        );
        assert_eq!(
            beta.complete(&[], None).await.unwrap().content,
            "beta second"
        );
    }

    #[tokio::test]
    async fn sequence_provider_stream_errors_advance_to_recovery() {
        let provider = SequenceLLMProvider::new(
            vec![
                SequenceOutcome::Error {
                    message: "stream retry".to_string(),
                    status: None,
                },
                SequenceOutcome::Response(LLMResponse::new("stream recovered", FinishReason::Stop)),
            ],
            0,
        );

        assert!(matches!(
            provider.complete_stream(&[], None).await,
            Err(LLMError::API { message, status: None }) if message == "stream retry"
        ));
        assert_eq!(
            provider.complete(&[], None).await.unwrap().content,
            "stream recovered"
        );
    }

    #[tokio::test]
    async fn sequence_provider_preserves_legacy_responses_and_errors() {
        let config = LlmFixtureConfig {
            mode: LlmFixtureMode::Mock,
            responses: vec!["global".to_string()],
            responses_by_alias: HashMap::from([(
                "worker".to_string(),
                vec!["first".to_string(), "second".to_string()],
            )]),
            errors_by_alias: HashMap::from([(
                "failing".to_string(),
                "permanent failure".to_string(),
            )]),
            ..Default::default()
        };
        let worker = SequenceLLMProvider::new(
            load_mock_outcomes(
                &config,
                Path::new("."),
                "worker",
                &mut SequenceOutcome::text,
            )
            .unwrap(),
            0,
        );
        let failing = SequenceLLMProvider::new(
            load_mock_outcomes(
                &config,
                Path::new("."),
                "failing",
                &mut SequenceOutcome::text,
            )
            .unwrap(),
            0,
        );

        assert_eq!(worker.complete(&[], None).await.unwrap().content, "first");
        assert_eq!(worker.complete(&[], None).await.unwrap().content, "second");
        assert_eq!(worker.complete(&[], None).await.unwrap().content, "second");
        for _ in 0..2 {
            assert!(matches!(
                failing.complete(&[], None).await,
                Err(LLMError::API { message, status: None }) if message == "permanent failure"
            ));
        }
    }

    #[test]
    fn approval_fixture_parses_all_triggers_and_outcomes() {
        let config: FixturesConfig = serde_yaml::from_str(
            r#"
approvals:
  preferred_language: en
  supported_languages: [en, fr]
  rules:
    - trigger: { type: tool, name: transfer, args: { amount: 10 } }
      occurrence: 2
      outcome: approve
    - trigger: { type: condition, name: high_value, matched: "amount > 100" }
      outcome: reject
      reason: too expensive
    - trigger: { type: state_transition, from: review, to: complete }
      outcome: modify
      changes: { amount: 5 }
    - trigger: { type: disambiguation_escalation, reason: unclear intent }
      outcome: timeout
  default:
    outcome: unavailable
"#,
        )
        .unwrap();
        let approvals = config.approvals.unwrap();

        assert_eq!(approvals.rules.len(), 4);
        assert_eq!(approvals.rules[0].occurrence.unwrap().get(), 2);
        assert_eq!(approvals.preferred_language.as_deref(), Some("en"));
        assert_eq!(
            approvals.supported_languages,
            Some(vec!["en".to_string(), "fr".to_string()])
        );
        assert_eq!(approvals.default, ApprovalFixtureOutcome::Unavailable);
    }

    #[test]
    fn approval_fixture_rejects_zero_occurrence() {
        let error = serde_yaml::from_str::<ApprovalFixtureConfig>(
            r#"
rules:
  - trigger: { type: tool, name: transfer }
    occurrence: 0
    outcome: approve
"#,
        )
        .unwrap_err();

        assert!(error.to_string().contains("nonzero"));
    }

    #[tokio::test]
    async fn approval_handler_matches_order_occurrence_and_default() {
        let config = ApprovalFixtureConfig {
            rules: vec![
                ApprovalFixtureRule {
                    trigger: ApprovalFixtureTrigger::Tool {
                        name: "transfer".to_string(),
                        args: Some(json!({"amount": 10})),
                    },
                    occurrence: NonZeroUsize::new(2),
                    outcome: ApprovalFixtureOutcome::Modify {
                        changes: HashMap::from([("amount".to_string(), json!(5))]),
                    },
                },
                ApprovalFixtureRule {
                    trigger: ApprovalFixtureTrigger::Tool {
                        name: "transfer".to_string(),
                        args: None,
                    },
                    occurrence: None,
                    outcome: ApprovalFixtureOutcome::Reject {
                        reason: Some("fallback rule".to_string()),
                    },
                },
            ],
            default: ApprovalFixtureOutcome::Timeout,
            preferred_language: Some("ja".to_string()),
            supported_languages: Some(vec!["ja".to_string(), "en".to_string()]),
        };
        let handler = FixtureApprovalHandler::new(config);
        let request = || {
            ApprovalRequest::new(
                ApprovalTrigger::tool("transfer", json!({"amount": 10})),
                "Approve transfer?",
            )
        };

        assert!(matches!(
            handler.request_approval(request()).await,
            ApprovalResult::Rejected { reason: Some(reason) } if reason == "fallback rule"
        ));
        assert!(matches!(
            handler.request_approval(request()).await,
            ApprovalResult::Modified { changes } if changes.get("amount") == Some(&json!(5))
        ));
        assert!(matches!(
            handler
                .request_approval(ApprovalRequest::new(
                    ApprovalTrigger::tool("email", json!({})),
                    "Approve email?",
                ))
                .await,
            ApprovalResult::Timeout
        ));
        assert_eq!(handler.preferred_language(), Some("ja".to_string()));
        assert_eq!(
            handler.supported_languages(),
            Some(vec!["ja".to_string(), "en".to_string()])
        );
    }

    #[tokio::test]
    async fn approval_handler_matches_condition_state_and_escalation() {
        let config: ApprovalFixtureConfig = serde_yaml::from_str(
            r#"
rules:
  - trigger: { type: condition, name: high_value, matched: threshold }
    outcome: approve
  - trigger: { type: state_transition, from: review, to: complete }
    outcome: reject
  - trigger: { type: disambiguation_escalation, reason: unclear }
    outcome: timeout
default:
  outcome: unavailable
"#,
        )
        .unwrap();
        let handler = FixtureApprovalHandler::new(config);

        let condition = handler
            .request_approval(ApprovalRequest::new(
                ApprovalTrigger::condition("high_value", "threshold"),
                "condition",
            ))
            .await;
        let state = handler
            .request_approval(ApprovalRequest::new(
                ApprovalTrigger::state(Some("review".to_string()), "complete"),
                "state",
            ))
            .await;
        let escalation = handler
            .request_approval(ApprovalRequest::new(
                ApprovalTrigger::condition("disambiguation_escalation", "unclear"),
                "escalation",
            ))
            .await;
        let unavailable = handler
            .request_approval(ApprovalRequest::new(
                ApprovalTrigger::condition("disambiguation_escalation", "other"),
                "other escalation",
            ))
            .await;

        assert!(matches!(condition, ApprovalResult::Approved));
        assert!(matches!(state, ApprovalResult::Rejected { reason: None }));
        assert!(matches!(escalation, ApprovalResult::Timeout));
        assert!(matches!(
            unavailable,
            ApprovalResult::Rejected { reason: Some(reason) }
                if reason == "Approval fixture unavailable"
        ));
    }

    #[tokio::test]
    async fn approval_handler_instances_have_fresh_concurrent_state() {
        let config: ApprovalFixtureConfig = serde_yaml::from_str(
            r#"
rules:
  - trigger: { type: tool, name: transfer }
    occurrence: 2
    outcome: approve
default:
  outcome: reject
"#,
        )
        .unwrap();
        let first = build_approval_handler(&config);
        let second = build_approval_handler(&config);
        let request =
            || ApprovalRequest::new(ApprovalTrigger::tool("transfer", json!({})), "transfer");

        let (first_result, second_result) = tokio::join!(
            first.request_approval(request()),
            first.request_approval(request())
        );
        let approved =
            usize::from(first_result.is_approved()) + usize::from(second_result.is_approved());
        assert_eq!(approved, 1);
        assert!(second.request_approval(request()).await.is_rejected());
        assert!(second.request_approval(request()).await.is_approved());
    }

    #[test]
    fn workspace_policy_is_optional_and_deserializes_narrow_tool_lists() {
        let absent: FixturesConfig = serde_yaml::from_str("llm: { mode: mock }").unwrap();
        assert_eq!(absent.workspace_policy, None);

        let configured: FixturesConfig = serde_yaml::from_str(
            r#"
workspace_policy:
  read_tools: [file_read]
  write_tools: [file_write]
"#,
        )
        .unwrap();
        assert_eq!(
            configured.workspace_policy,
            Some(WorkspacePolicyFixtureConfig {
                read_tools: vec!["file_read".to_string()],
                write_tools: vec!["file_write".to_string()],
            })
        );
    }

    #[test]
    fn attempt_context_uses_opaque_absolute_unique_workspaces() {
        let scenario_id = "customer-refund-scenario";
        let first = AttemptFixtureContext::create(None).unwrap();
        let second = AttemptFixtureContext::create(None).unwrap();

        assert!(first.workspace.is_absolute());
        assert!(second.workspace.is_absolute());
        assert_ne!(first.workspace, second.workspace);
        assert!(!first.workspace.display().to_string().contains(scenario_id));
        let suffix = first
            .workspace
            .file_name()
            .unwrap()
            .to_string_lossy()
            .trim_start_matches("ai_agents_eval_")
            .to_string();
        assert_eq!(uuid::Uuid::parse_str(&suffix).unwrap().to_string(), suffix);
        assert_eq!(
            first.runtime_context()["eval"]["workspace"],
            json!(first.workspace.display().to_string())
        );

        std::fs::remove_dir_all(&first.workspace).unwrap();
        std::fs::remove_dir_all(&second.workspace).unwrap();
    }

    #[test]
    fn owned_attempt_workspace_cleans_up_after_drop_and_early_error() {
        let workspace = AttemptWorkspace::create(None).unwrap();
        let success_path = workspace.workspace.clone();
        std::fs::write(success_path.join("artifact.txt"), "temporary").unwrap();
        drop(workspace);
        assert!(!success_path.exists());

        let captured = Arc::new(Mutex::new(None));
        let result: Result<()> = (|| {
            let workspace = AttemptWorkspace::create(None)?;
            *captured.lock() = Some(workspace.workspace.clone());
            Err(EvalError::Config("intentional early error".to_string()))
        })();
        assert!(result.is_err());
        assert!(!captured.lock().as_ref().unwrap().exists());
    }

    #[tokio::test]
    async fn owned_attempt_workspace_cleans_up_when_future_is_cancelled() {
        let captured = Arc::new(Mutex::new(None));
        let future_captured = captured.clone();
        let pending = async move {
            let workspace = AttemptWorkspace::create(None).unwrap();
            *future_captured.lock() = Some(workspace.workspace.clone());
            std::future::pending::<()>().await;
            drop(workspace);
        };

        assert!(
            tokio::time::timeout(Duration::from_millis(10), pending)
                .await
                .is_err()
        );
        assert!(!captured.lock().as_ref().unwrap().exists());
    }

    #[test]
    fn attempt_context_interpolates_only_exact_tokens_json_safely() {
        let context = AttemptFixtureContext {
            isolation_id: "attempt-one".to_string(),
            workspace: PathBuf::from(r"C:\eval\attempt"),
            mock_server_base_url: Some("http://127.0.0.1:43123".to_string()),
        };
        let config = LlmFixtureConfig {
            mode: LlmFixtureMode::Mock,
            responses: vec![
                r#"{"{{ eval.workspace }}":{"workspace":"{{ eval.workspace }}"},"nested":{"workspace":"{{ eval.workspace }}"},"items":["{{ mock_server.base_url }}/ok",7]}"#.to_string(),
                "keep {{ unrelated.template }} and {{eval.workspace}}".to_string(),
            ],
            responses_by_alias: HashMap::from([(
                "worker".to_string(),
                vec!["write to {{ eval.workspace }}".to_string()],
            )]),
            outcomes_by_alias: HashMap::from([(
                "reviewer".to_string(),
                vec![
                    LlmFixtureOutcome::Error {
                        message: "keep {{ eval.workspace }} literal".to_string(),
                        status: None,
                    },
                    LlmFixtureOutcome::Response {
                        content: "review {{ eval.workspace }}".to_string(),
                    },
                ],
            )]),
            ..Default::default()
        };

        let rewritten = context.interpolate_llm_fixture(&config).unwrap();
        let json: Value = serde_json::from_str(&rewritten.responses[0]).unwrap();
        assert_eq!(json["nested"]["workspace"], json!(r"C:\eval\attempt"));
        assert!(json.get(r"C:\eval\attempt").is_some());
        assert_eq!(json["items"][0], json!("http://127.0.0.1:43123/ok"));
        assert_eq!(
            rewritten.responses[1],
            "keep {{ unrelated.template }} and {{eval.workspace}}"
        );
        assert_eq!(
            rewritten.responses_by_alias["worker"][0],
            r"write to C:\eval\attempt"
        );
        assert_eq!(
            rewritten.outcomes_by_alias["reviewer"][0],
            LlmFixtureOutcome::Error {
                message: "keep {{ eval.workspace }} literal".to_string(),
                status: None,
            }
        );
        assert_eq!(
            rewritten.outcomes_by_alias["reviewer"][1],
            LlmFixtureOutcome::Response {
                content: r"review C:\eval\attempt".to_string(),
            }
        );
    }

    #[test]
    fn structured_fixture_paths_join_native_components_and_preserve_embedded_text() {
        let context = AttemptWorkspace::create(None).unwrap();
        let expected = context.workspace.join("nested dir").join("example.rs");
        let fixture = json!({
            "name": "interpolation",
            "context": {"source": {"type":"file","path":"{{ eval.workspace }}/nested dir/example.rs"}},
            "storage": {"type":"file", "path":"{{ eval.workspace }}/nested dir/example.rs"},
            "system_prompt": "see {{ eval.workspace }}/example.rs",
            "metadata": {"path":"{{ eval.workspace }}/literal/key"}
        });
        let parsed = serde_json::to_value(
            context
                .interpolate_agent_spec(&serde_json::from_value(fixture).unwrap())
                .unwrap(),
        )
        .unwrap();
        assert_eq!(parsed["context"]["source"]["path"], json!(expected));
        assert_eq!(parsed["storage"]["path"], json!(expected));
        assert_eq!(
            parsed["system_prompt"],
            format!("see {}/example.rs", context.workspace.display())
        );
        assert_eq!(
            parsed["metadata"]["path"],
            format!("{}/literal/key", context.workspace.display())
        );
    }

    #[tokio::test]
    async fn workspace_policy_preserves_both_allowed_and_blocked_roots() {
        use ai_agents_tools::{SecurityCheckResult, ToolSecurityEngine};
        let context = AttemptWorkspace::create(None).unwrap();
        let source = json!({
            "name":"policy",
            "system_prompt":"{{ eval.workspace }}/literal/text",
            "tool_security":{"enabled":true,"fail_closed":true,"tools":{"file_read":{
                "read_paths":["{{ eval.workspace }}/docs"],
                "blocked_paths":["{{ eval.workspace }}/docs/private"],
                "allow_without_confirmation":true
            }}}
        });
        let spec = context
            .interpolate_agent_spec(&serde_json::from_value(source).unwrap())
            .unwrap();
        let docs = context.workspace.join("docs");
        let private = docs.join("private");
        std::fs::create_dir_all(&private).unwrap();
        assert_eq!(
            spec.tool_security.tools["file_read"].blocked_paths,
            [private.display().to_string()]
        );
        assert_eq!(
            spec.system_prompt,
            format!("{}/literal/text", context.workspace.display())
        );
        let security = ToolSecurityEngine::try_new(spec.tool_security).unwrap();
        let check = |path| json!({"path":path});
        assert!(matches!(
            security
                .check_tool_execution("file_read", &check(docs.join("notes")))
                .await
                .unwrap(),
            SecurityCheckResult::Allow
        ));
        assert!(
            matches!(security.check_tool_execution("file_read", &check(private.join("notes"))).await.unwrap(), SecurityCheckResult::Block { reason } if reason.contains("blocked"))
        );
    }

    #[test]
    fn file_write_fixture_joins_only_the_path_and_preserves_content_slashes() {
        let context = AttemptWorkspace::create(None).unwrap();
        let write = json!({
            "tool": "file_write",
            "arguments": {
                "path": "{{ eval.workspace }}/nested dir/report.md",
                "content": "{{ eval.workspace }}/README.md (see docs/guide.md)"
            }
        });
        let fixture = LlmFixtureConfig {
            responses: vec![write.to_string()],
            ..Default::default()
        };
        let rewritten = context.interpolate_llm_fixture(&fixture).unwrap();
        let response: Value = serde_json::from_str(&rewritten.responses[0]).unwrap();
        assert_eq!(
            response["arguments"]["path"],
            json!(context.workspace.join("nested dir").join("report.md"))
        );
        let content = format!(
            "{}/README.md (see docs/guide.md)",
            context.workspace.display()
        );
        assert_eq!(response["arguments"]["content"], content);
        let fixtures = FixturesConfig {
            context: Some(json!({"opaque":{"type":"file","path":write["arguments"]["content"]}})),
            ..Default::default()
        };
        let fixtures = context.interpolate_tool_fixtures(&fixtures).unwrap();
        assert_eq!(fixtures.context.unwrap()["opaque"]["path"], content);
    }

    #[test]
    fn parallel_fixture_calls_use_each_tools_bindings_and_keep_json_data_literal() {
        let context = AttemptWorkspace::create(None).unwrap();
        let token = "{{ eval.workspace }}/a/b";
        let literal = format!("{}/a/b", context.workspace.display());
        let path = json!(context.workspace.join("a").join("b"));
        let calls = json!([
            {"tool":"copy_path", "arguments":{"source_path":token, "destination_path":token}},
            {"tool":"json", "arguments":{"data":{token: {"path":token}}}}
        ]);
        let fixture = LlmFixtureConfig {
            responses: vec![calls.to_string()],
            ..Default::default()
        };
        let rewritten = context.interpolate_llm_fixture(&fixture).unwrap();
        let rendered: Value = serde_json::from_str(&rewritten.responses[0]).unwrap();
        assert_eq!(rendered[0]["arguments"]["source_path"], path);
        assert_eq!(rendered[0]["arguments"]["destination_path"], path);
        assert_eq!(rendered[1]["arguments"]["data"][&literal]["path"], literal);
    }

    #[test]
    fn attempt_context_rejects_mock_server_token_without_server() {
        let context = AttemptFixtureContext {
            isolation_id: "attempt-one".to_string(),
            workspace: PathBuf::from("/tmp/attempt-one"),
            mock_server_base_url: None,
        };
        let config = LlmFixtureConfig {
            mode: LlmFixtureMode::Mock,
            responses: vec!["{{ mock_server.base_url }}/missing".to_string()],
            ..Default::default()
        };

        let error = context.interpolate_llm_fixture(&config).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("without an enabled fixtures.mock_server")
        );
    }

    #[test]
    fn context_file_and_inline_context_merge() {
        let dir = std::env::temp_dir().join(format!(
            "ai_agents_eval_fixture_test_{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let context_path = dir.join("context.json");
        std::fs::write(
            &context_path,
            r#"{"user":{"tier":"basic"},"channel":"file"}"#,
        )
        .unwrap();
        let config = FixturesConfig {
            context: Some(serde_json::json!({"channel":"inline","feature":true})),
            context_file: Some(PathBuf::from("context.json")),
            ..Default::default()
        };
        let context = resolve_fixture_context(&config, &dir).unwrap();
        assert_eq!(context.get("channel"), Some(&serde_json::json!("inline")));
        assert_eq!(context.get("feature"), Some(&serde_json::json!(true)));
        assert!(context.contains_key("user"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn web_fetch_transport_uses_real_tool_without_sockets() {
        let fixtures: FixturesConfig = serde_yaml::from_str(
            r#"
web_fetch_transport:
  routes:
    - url: https://fixture.example/data
      status: 200
      headers:
        Content-Type: application/json
      body: { ok: true }
"#,
        )
        .unwrap();
        let registry = build_tool_registry(&fixtures, RecordingToolLog::new()).unwrap();
        let tool = registry.get("web_fetch").unwrap();
        let result = tool
            .execute(
                json!({"url":"https://fixture.example/data","cache_ttl_seconds":0}),
                ToolExecutionContext::test("web_fetch"),
            )
            .await;

        assert!(result.success, "{}", result.output);
        let output: Value = serde_json::from_str(&result.output).unwrap();
        assert_eq!(output["status"], 200);
        assert_eq!(output["content"], "{\"ok\":true}");

        let missing = tool
            .execute(
                json!({"url":"https://fixture.example/missing","cache_ttl_seconds":0}),
                ToolExecutionContext::test("web_fetch"),
            )
            .await;
        assert!(!missing.success);
        assert!(
            missing
                .output
                .contains("No fixtures.web_fetch_transport route")
        );
    }

    #[tokio::test]
    async fn web_fetch_transport_preserves_redirect_policy_checks() {
        let fixtures: FixturesConfig = serde_yaml::from_str(
            r#"
web_fetch_transport:
  routes:
    - url: https://fixture.example/start
      status: 302
      headers:
        Location: https://blocked.example/secret
    - url: https://blocked.example/secret
      status: 200
      body: should-not-be-returned
"#,
        )
        .unwrap();
        let registry = build_tool_registry(&fixtures, RecordingToolLog::new()).unwrap();
        let tool = registry.get("web_fetch").unwrap();
        let mut execution_context = ToolExecutionContext::test("web_fetch");
        execution_context.policy_snapshot = json!({"blocked_domains":["blocked.example"]});
        let result = tool
            .execute(
                json!({"url":"https://fixture.example/start","cache_ttl_seconds":0}),
                execution_context,
            )
            .await;

        assert!(!result.success);
        assert!(result.output.contains("blocked by policy"));
    }

    #[test]
    fn mocked_builtin_preserves_tool_contract() {
        let fixtures = FixturesConfig {
            tools: HashMap::from([(
                "web_fetch".to_string(),
                ToolMockConfig {
                    success: true,
                    output: json!({"status": 200}),
                },
            )]),
            ..Default::default()
        };
        let registry = build_tool_registry(&fixtures, RecordingToolLog::new()).unwrap();
        let mocked = registry.get("web_fetch").unwrap();
        let builtin = ai_agents_tools::builtin::get_builtin_tool("web_fetch").unwrap();

        assert_eq!(mocked.name(), builtin.name());
        assert_eq!(mocked.input_schema(), builtin.input_schema());
        assert_eq!(
            serde_json::to_value(mocked.safety_metadata()).unwrap(),
            serde_json::to_value(builtin.safety_metadata()).unwrap()
        );
        assert_eq!(mocked.policy_bindings(), builtin.policy_bindings());
        assert!(!mocked.policy_bindings().domain_fields.is_empty());
    }

    #[test]
    fn mock_streaming_splits_response_into_multiple_chunks() {
        let response = LLMResponse::new(
            "Streaming hello from the mocked provider.".to_string(),
            FinishReason::Stop,
        );
        let chunks = chunks_from_response(response);
        assert!(chunks.len() > 1);
        let mut reconstructed = String::new();
        for (index, chunk) in chunks.into_iter().enumerate() {
            let chunk = chunk.unwrap();
            if index == 0 {
                assert!(!chunk.is_final);
            }
            reconstructed.push_str(&chunk.delta);
            if chunk.is_final {
                assert!(chunk.finish_reason.is_some());
            }
        }
        assert_eq!(reconstructed, "Streaming hello from the mocked provider.");
    }

    #[test]
    fn mock_streaming_splits_single_word_response() {
        let chunks = split_stream_content("Hello");
        assert!(chunks.len() > 1);
        assert_eq!(chunks.join(""), "Hello");
    }

    #[test]
    fn fixture_yaml_rejects_unknown_fields() {
        let error =
            serde_yaml::from_str::<FixturesConfig>("llm:\n  mode: mock\n  resposes: [fallback]\n")
                .unwrap_err()
                .to_string();
        assert!(error.contains("resposes"));
    }

    #[tokio::test]
    async fn tool_contract_mock_and_replay_keep_native_only_text_inert() {
        use ai_agents_llm::mock::MockLLMProvider;
        use ai_agents_runtime::{Agent, AgentBuilder};

        let text = r#"{"tool":"echo","arguments":{"message":"sample"}}"#;
        for choice in [None, Some(ToolChoice::Auto)] {
            let mut yaml = String::from(
                "name: Contract\nsystem_prompt: Answer.\ntools: [echo]\nllm:\n  provider: ollama-cloud\n  model: fixture\n",
            );
            if choice.is_some() {
                yaml.push_str("  tool_choice: auto\n");
            }
            let spec = serde_yaml::from_str(&yaml).unwrap();
            let dir = std::env::temp_dir()
                .join(format!("ai_agents_eval_contract_{}", uuid::Uuid::new_v4()));
            std::fs::create_dir_all(&dir).unwrap();
            let path = dir.join("cassette.jsonl");
            let mut wire = MockLLMProvider::new("recorded native-only provider");
            wire.set_prompt_tool_support(false);
            wire.set_tool_choice(choice.clone());
            wire.set_response(text);
            let recorded = Arc::new(RecordingLLMProvider::new(
                Arc::new(wire.clone()),
                "default".into(),
                "fixture".into(),
                CassetteWriter::shared(path.clone()).unwrap(),
            ));
            let agent = AgentBuilder::from_yaml(&yaml)
                .unwrap()
                .tools(create_builtin_registry())
                .llm(recorded)
                .build()
                .unwrap();
            assert_eq!(agent.chat("question").await.unwrap().content, text);
            let call = wire.last_call().unwrap();
            assert_eq!(call.request.is_some(), choice.is_some());
            assert!(!call.messages[0].content.contains("echo"));

            for mode in [LlmFixtureMode::Mock, LlmFixtureMode::Replay] {
                let fixtures = LlmFixtureConfig {
                    mode,
                    responses: vec![text.to_owned()],
                    cassette: (mode == LlmFixtureMode::Replay).then(|| path.clone()),
                    ..Default::default()
                };
                let (registry, _) = build_llm_registry(&spec, &fixtures, &dir).unwrap();
                let manager = ai_agents_observability::ObservabilityManager::new(
                    ai_agents_observability::ObservabilityConfig {
                        enabled: true,
                        export: ai_agents_observability::ExportConfig {
                            write_report: false,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                );
                let agent = AgentBuilder::from_yaml(&yaml)
                    .unwrap()
                    .tools(create_builtin_registry())
                    .llm_registry(registry)
                    .observability(manager.clone())
                    .build()
                    .unwrap();
                let response = agent.chat("question").await.unwrap();
                let usage = manager.provider_usage();
                assert_eq!(usage.total.simulated, 1);
                assert_eq!(usage.calls[0].details.http_attempts, Some(0));
                assert_eq!(usage.calls[0].requested_model.as_deref(), Some("fixture"));
                assert_eq!(
                    usage.calls[0].details.origin,
                    if mode == LlmFixtureMode::Replay {
                        ai_agents_core::usage::UsageOrigin::Replay
                    } else {
                        ai_agents_core::usage::UsageOrigin::Mock
                    }
                );
                assert_eq!(response.content, text);
                assert!(agent.tool_call_history().is_empty());
            }
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    #[tokio::test]
    async fn replay_miss_rejects_configured_fallback_responses() {
        let spec: AgentSpec = serde_yaml::from_str(
            r#"
name: ReplayAgent
system_prompt: test
llm:
  provider: openai
  model: replay-model
"#,
        )
        .unwrap();
        let fixtures = LlmFixtureConfig {
            mode: LlmFixtureMode::Replay,
            responses: vec!["must not be used".to_string()],
            ..Default::default()
        };
        let (registry, _) = build_llm_registry(&spec, &fixtures, Path::new(".")).unwrap();
        let provider = registry.default().unwrap();

        let error = provider
            .complete(&[ChatMessage::user("uncassetted request")], None)
            .await
            .unwrap_err();

        assert!(error.to_string().contains("replay cassette miss"));
        assert!(!error.to_string().contains("must not be used"));
    }

    #[test]
    fn cassette_records_accept_unknown_persisted_fields() {
        let record: CassetteRecord = serde_json::from_value(json!({
            "alias": "default",
            "model": "model",
            "request_hash": "hash",
            "request_hash_version": "sha256-v1",
            "response": LLMResponse::new("response", FinishReason::Stop),
            "future_metadata": {"version": 2}
        }))
        .unwrap();
        assert_eq!(record.alias, "default");
    }

    #[test]
    fn cassette_round_trip_preserves_native_provider_state() {
        let call = ai_agents_core::ToolCall {
            id: "cassette-call".to_string(),
            name: "lookup".to_string(),
            arguments: json!({"query": "history"}),
        };
        let state = ai_agents_core::NativeProviderState::new(
            "cassette-exchange",
            "google",
            "generateContent",
            ai_agents_core::NativeProviderTarget::new(
                "https://generativelanguage.googleapis.com/v1beta/",
                "gemini-3.7-flash",
            )
            .unwrap(),
            json!({
                "role": "model",
                "parts": [{
                    "functionCall": {"name": "lookup", "args": {"query": "history"}},
                    "thoughtSignature": "cassette-fixture-signature"
                }]
            }),
            vec![ai_agents_core::NativeCallBinding::new("cassette-call", 0).unwrap()],
        )
        .unwrap();
        let response = LLMResponse::new("", FinishReason::ToolCall)
            .with_provider_state(state)
            .unwrap()
            .with_tool_calls(vec![call])
            .unwrap();
        let record = CassetteRecord {
            alias: "default".to_string(),
            model: "gemini-3.7-flash".to_string(),
            request_hash: "fixture-hash".to_string(),
            request_hash_version: Some("sha256-v2-tools".to_string()),
            response,
        };

        let encoded = serde_json::to_string(&record).unwrap();
        let restored: CassetteRecord = serde_json::from_str(&encoded).unwrap();

        assert_eq!(
            restored
                .response
                .provider_state()
                .unwrap()
                .unwrap()
                .exchange_id(),
            "cassette-exchange"
        );
        assert!(encoded.contains("cassette-fixture-signature"));
    }

    #[tokio::test]
    async fn image_requests_never_enter_text_cassettes() {
        let path =
            std::env::temp_dir().join(format!("image-cassette-{}.jsonl", uuid::Uuid::new_v4()));
        let calls = Arc::new(AtomicUsize::new(0));
        let recording = RecordingLLMProvider::new(
            Arc::new(CountingProvider {
                calls: calls.clone(),
            }),
            "default".into(),
            "fixture".into(),
            CassetteWriter::shared(path.clone()).unwrap(),
        );
        let replay = ReplayLLMProvider::new("default".into(), "fixture".into(), vec![], 0);
        let messages = [ChatMessage::user("compare")];
        let parts = [
            ai_agents_core::InputPart::Text("compare".into()),
            ai_agents_core::InputPart::Image {
                mime_type: "image/png",
                bytes: Arc::from(*b"private-original"),
            },
        ];
        for provider in [&recording as &dyn LLMProvider, &replay] {
            for streaming in [false, true] {
                let mut req = ai_agents_core::GenerationRequest::new(&messages);
                req.streaming = streaming;
                let input = ai_agents_core::ImageRequest::new(req, 0, &parts).unwrap();
                assert!(input.check(provider).is_err());
                if streaming {
                    assert!(provider.stream_images(input).await.is_err());
                } else {
                    assert!(provider.complete_images(input).await.is_err());
                }
            }
        }
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        drop(recording);
        assert!(std::fs::read(&path).unwrap().is_empty());
        std::fs::remove_file(path).unwrap();
    }

    #[tokio::test]
    async fn recording_preflight_failure_skips_inner_provider() {
        let dir = std::env::temp_dir().join(format!(
            "ai_agents_eval_record_preflight_{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let blocked_parent = dir.join("not-a-directory");
        std::fs::write(&blocked_parent, "file").unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let inner = Arc::new(CountingProvider {
            calls: Arc::clone(&calls),
        });

        let provider =
            CassetteWriter::shared(blocked_parent.join("cassette.jsonl")).map(|writer| {
                RecordingLLMProvider::new(inner, "default".to_string(), "model".to_string(), writer)
            });

        assert!(provider.is_err());
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn recording_write_errors_are_returned() {
        let dir = std::env::temp_dir().join(format!(
            "ai_agents_eval_record_error_{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("read-only-cassette.jsonl");
        std::fs::write(&path, "").unwrap();
        let file = OpenOptions::new().read(true).open(&path).unwrap();
        let writer = Arc::new(CassetteWriter {
            path: path.clone(),
            file: Mutex::new(file),
        });
        let calls = Arc::new(AtomicUsize::new(0));
        let provider = RecordingLLMProvider::new(
            Arc::new(CountingProvider {
                calls: Arc::clone(&calls),
            }),
            "default".to_string(),
            "model".to_string(),
            writer,
        );

        let error = provider
            .complete(&[ChatMessage::user("record me")], None)
            .await
            .unwrap_err();

        assert!(error.to_string().contains("failed to write LLM cassette"));
        assert!(provider.is_terminal_error(&error));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        drop(provider);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn aliases_share_synchronized_cassette_writes() {
        let dir = std::env::temp_dir().join(format!(
            "ai_agents_eval_shared_writer_{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("cassette.jsonl");
        let first_writer = CassetteWriter::shared(path.clone()).unwrap();
        let second_writer = CassetteWriter::shared(path.clone()).unwrap();
        assert!(Arc::ptr_eq(&first_writer, &second_writer));
        let first = Arc::new(RecordingLLMProvider::new(
            Arc::new(SequenceLLMProvider::new(
                vec![SequenceOutcome::Response(LLMResponse::new(
                    "first",
                    FinishReason::Stop,
                ))],
                0,
            )),
            "first".to_string(),
            "model".to_string(),
            first_writer,
        ));
        let second = Arc::new(RecordingLLMProvider::new(
            Arc::new(SequenceLLMProvider::new(
                vec![SequenceOutcome::Response(LLMResponse::new(
                    "second",
                    FinishReason::Stop,
                ))],
                0,
            )),
            "second".to_string(),
            "model".to_string(),
            second_writer,
        ));

        let first_calls = tokio::spawn(async move {
            for index in 0..50 {
                first
                    .complete(&[ChatMessage::user(format!("first {index}"))], None)
                    .await
                    .unwrap();
            }
        });
        let second_calls = tokio::spawn(async move {
            for index in 0..50 {
                second
                    .complete(&[ChatMessage::user(format!("second {index}"))], None)
                    .await
                    .unwrap();
            }
        });
        let (first_result, second_result) = tokio::join!(first_calls, second_calls);
        first_result.unwrap();
        second_result.unwrap();

        let content = std::fs::read_to_string(&path).unwrap();
        let records: Vec<CassetteRecord> = content
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(records.len(), 100);
        assert_eq!(
            records
                .iter()
                .filter(|record| record.alias == "first")
                .count(),
            50
        );
        assert_eq!(
            records
                .iter()
                .filter(|record| record.alias == "second")
                .count(),
            50
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn recording_streaming_fails_closed() {
        let dir = std::env::temp_dir().join(format!(
            "ai_agents_eval_record_stream_{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let writer = CassetteWriter::shared(dir.join("cassette.jsonl")).unwrap();
        let inner = Arc::new(SequenceLLMProvider::new(
            vec![SequenceOutcome::Response(LLMResponse::new(
                "streamed response",
                FinishReason::Stop,
            ))],
            0,
        ));
        let provider =
            RecordingLLMProvider::new(inner, "default".to_string(), "model".to_string(), writer);

        let result = provider
            .complete_stream(&[ChatMessage::user("stream me")], None)
            .await;

        let error = match result {
            Ok(_) => panic!("record streaming must fail closed"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("does not support streaming"));
        assert!(provider.is_terminal_error(&error));
        assert!(!provider.supports(LLMFeature::Streaming));
        assert!(provider.validate_blocking_stream_fallback().is_ok());
        let fixed = UnifiedLLMProvider::new(
            ProviderType::Phind,
            "fixture".into(),
            Some("fixture-key".into()),
            None,
        )
        .unwrap();
        let denied = RecordingLLMProvider::new(
            Arc::new(fixed),
            "backup".into(),
            "fixture".into(),
            provider.writer.clone(),
        );
        assert!(denied.validate_blocking_stream_fallback().is_err());
        drop(denied);
        drop(provider);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn mock_server_serves_configured_route() {
        let config = MockServerConfig {
            enabled: true,
            port: None,
            routes: vec![serde_json::json!({
                "method":"GET",
                "path":"/ok",
                "status":200,
                "body":{"ok":true}
            })],
        };
        let server = start_mock_server(Some(&config)).await.unwrap().unwrap();
        let context = server.context();
        let base_url = context
            .get("mock_server")
            .and_then(|value| value.get("base_url"))
            .and_then(Value::as_str)
            .unwrap()
            .trim_start_matches("http://")
            .to_string();
        let mut stream = tokio::net::TcpStream::connect(base_url).await.unwrap();
        stream
            .write_all(b"GET /ok HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .await
            .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).await.unwrap();
        assert!(response.contains("200 OK"));
        assert!(response.contains("{\"ok\":true}"));
    }
}
