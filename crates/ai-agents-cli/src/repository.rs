// Run user-selected repository tasks on the shared F33 frontend and guarded workspace tools.
use crate::{CliRepl, CliTaskObserver};
use ai_agents::AgentBuilder;
use ai_agents::autonomy::{AutonomyExtensions, HostRevisionSource};
use ai_agents::context::ContextSource;
use ai_agents::spec::PreparedAgentSpec;
use ai_agents::tools::{
    CommandRequest, CommandResponse, CommandRunner, CommandTool, FileListTool,
    ProcessCommandRunner, ToolExecutionContext, ToolRegistry, WorkspaceGuard, WorkspaceScope,
};
use async_trait::async_trait;
use serde_json::json;
use std::{
    fs,
    path::{Component, Path, PathBuf},
    sync::Arc,
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

use ai_agents::autonomy::{
    AdapterDescriptor, AutonomyValidator, GateOutcome, ValidationDecision, ValidationInput,
};
use ai_agents::tools::{
    Tool, ToolCallClassification, ToolPolicyBindings, ToolResult, ToolSafetyMetadata,
};
use ai_agents::{TaskHostInteraction, TaskHostPrompt, TaskRunResult, TaskStreamOperation};

use serde_json::Value;
use std::collections::BTreeMap;
use std::io::Write;
use std::sync::Mutex;
#[path = "repository/command.rs"]
mod command;
#[path = "repository/evidence.rs"]
mod evidence;
#[path = "repository/tree.rs"]
mod tree;
use tree::Watch;
struct Review {
    id: String,
    tool: String,
    args: Value,
    token: Option<String>,
}

// The foreground owns a single review at a time. The transcript is evidence, never a grant.
struct State {
    root: PathBuf,
    watch: Mutex<Option<Watch>>,
    review: Mutex<Option<Review>>,
    results: Option<PathBuf>,
    // Approved test receipts at the last visible tree revision, keyed by actual tool call.
    tested: Mutex<BTreeMap<String, String>>,
    // After a failed test the controller must see that failure before any further effects.
    awaiting_validation: Mutex<bool>,
}
impl State {
    fn current(&self) -> Option<String> {
        self.watch
            .lock()
            .unwrap()
            .as_ref()?
            .current()
            .map(str::to_owned)
    }
    fn refresh(&self) -> std::io::Result<String> {
        let mut watch = self.watch.lock().unwrap();
        if let Some(version) = watch.as_ref().and_then(Watch::current) {
            return Ok(version.into());
        }
        *watch = Some(Watch::new(&self.root)?);
        watch
            .as_ref()
            .and_then(Watch::current)
            .map(str::to_owned)
            .ok_or_else(|| std::io::Error::other("repository changed during sampling"))
    }
    fn event(&self, entry: Value) -> std::io::Result<()> {
        if let Some(dir) = &self.results {
            let mut file = fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(dir.join("events.jsonl"))?;
            let mut bytes = serde_json::to_vec(&entry)?;
            bytes.push(b'\n');
            file.write_all(&bytes)?;
        }
        Ok(())
    }
    fn record(&self, event: Value) {
        if let Err(error) = self.event(event) {
            eprintln!("Result recording failed: {error}");
        }
    }
    // Report only visible guidance/review interactions selected for private local recording.
    fn record_interaction(&self, i: &TaskHostInteraction, details: impl FnOnce() -> Value) {
        if self.results.is_none() || i.restoration_review.as_ref().is_some_and(|r| !r.approved) {
            return;
        }
        let kind = match i.prompt {
            TaskHostPrompt::Question(_) => "question",
            TaskHostPrompt::ObjectiveReview { .. } => "objective_review",
            _ => return,
        };
        let mut entry = details();
        entry["run"] = json!(i.key.run_id);
        entry["request_id"] = json!(i.request_id);
        entry["prompt_revision"] = json!(i.revision);
        entry["kind"] = json!(kind);
        self.record(entry);
    }
    fn exact_review(&self, id: &str, args: &Value) -> bool {
        let mut review = self.review.lock().unwrap();
        let Some(r) = review.take() else { return false };
        r.tool == id && r.args == *args && r.token.is_some() && r.token == self.current()
    }
}
impl HostRevisionSource for State {
    fn revision(&self) -> ai_agents::Result<String> {
        let version = self.current().ok_or_else(|| {
            ai_agents::AgentError::Config(
                "repository changed; review the current inputs in a new task".into(),
            )
        })?;
        Ok(version)
    }
}

#[async_trait]
impl ai_agents::AgentHooks for State {
    fn task_providers(&self) -> Option<Vec<Arc<dyn ai_agents::LLMProvider>>> {
        Some(vec![])
    }

    // A finalized turn hands control back to F33. It decides whether a new turn is possible.
    async fn on_response(&self, _: &ai_agents::AgentResponse) {
        *self.awaiting_validation.lock().unwrap() = false;
    }

    async fn on_tool_execution_record(&self, tool: &ai_agents::tools::ToolExecutionRecord) {
        self.record(json!({"event":"tool","call":tool.call_id,"tool":tool.canonical_id,"path":tool.executed_arguments.get("path"),
            "approval":tool.approval,"executed":tool.executed,"success":tool.success}));
    }
}

#[async_trait]
impl CliTaskObserver for State {
    async fn before_task(&self) -> std::result::Result<(), String> {
        Err("Use an ordinary conversation turn for this repository session".into())
    }

    fn starting_input(&self, input: &str) -> std::result::Result<(), String> {
        self.refresh().map_err(|e| e.to_string())?;
        self.record(json!({"event":"request","input":input}));
        self.tested.lock().unwrap().clear();
        *self.awaiting_validation.lock().unwrap() = false;
        self.review.lock().unwrap().take();
        Ok(())
    }

    fn answered_input(&self, primary: &ai_agents::AgentResponse, resumed: Option<&TaskRunResult>) {
        let answer = match resumed {
            Some(task) => task.final_response.as_ref().map(|r| r.content.as_str()),
            None => Some(primary.content.as_str()),
        };
        let task = resumed.map(|r| json!({"run_id":r.run.key.run_id,"status":r.run.status,"revision":r.run.revision,"objective_revision":r.run.objective_revision,"objective":r.run.objective}))
            .or_else(|| primary.metadata.as_ref()?.get("task_run").cloned());
        self.record(json!({"event":"answer","text":answer,"task":task}));
    }

    async fn after_task(&self, _: Option<&TaskRunResult>) -> Option<String> {
        None
    }

    fn presenting(&self, i: &TaskHostInteraction) {
        self.record_interaction(i, || {
            let prompt = match &i.prompt {
                TaskHostPrompt::Question(question) => json!(question),
                TaskHostPrompt::ObjectiveReview{objective} => json!(objective),
                _ => unreachable!("filtered interaction"),
            };
            json!({"event":"interaction","prompt":prompt,"objective_revision":i.objective_revision,"expires_at":i.controller_expires_at})
        });

        if let TaskHostPrompt::Approval { trigger, .. } = &i.prompt {
            let mut review = self.review.lock().unwrap();
            if review.as_ref().is_some_and(|r| r.id == i.request_id) {
                return;
            }
            let token = self.current();
            *review = Some(Review {
                id: i.request_id.clone(),
                tool: trigger["name"].as_str().unwrap_or("").into(),
                args: trigger["args"].clone(),
                token,
            });
            let proposal = json!({"event":"review","run":i.key.run_id,"request":i.request_id,
                "revision":i.revision,"proposal":trigger});
            if let Err(error) = self.event(proposal) {
                eprintln!("Unable to record proposal: {error}");
                *review = None;
            }
        }
    }

    fn submitting_reply(&self, i: &TaskHostInteraction, operation: &TaskStreamOperation) {
        use ai_agents::autonomy::TaskResumeInput;
        self.record_interaction(i, || {
            let (decision, answer) = match operation {
                TaskStreamOperation::ConfirmObjective { .. } => ("confirm", Value::Null),
                TaskStreamOperation::Resume {
                    input: TaskResumeInput::UserAnswer { answer, .. },
                    ..
                } => {
                    if matches!(i.prompt, TaskHostPrompt::ObjectiveReview { .. }) {
                        ("reject", Value::Null)
                    } else {
                        ("answer", answer.clone())
                    }
                }
                TaskStreamOperation::Cancel { .. } => ("cancel", Value::Null),
                TaskStreamOperation::Stop { .. } => ("stop", Value::Null),
                _ => ("other", Value::Null),
            };
            json!({"event":"reply","decision":decision,"answer":answer})
        });
    }

    fn stale_reply(&self, run_id: &str, revision: u64, request_id: &str) {
        if self.results.is_some() {
            self.record(
                json!({"event":"reply_not_submitted","outcome":"stale_request","run":run_id,
                "prompt_revision":revision,"request_id":request_id}),
            );
        }
    }

    fn reply_result(
        &self,
        i: &TaskHostInteraction,
        result: std::result::Result<&TaskRunResult, &anyhow::Error>,
    ) {
        use ai_agents::{TaskRunStorageError, error::AgentError};
        self.record_interaction(i, || match result {
            Ok(result) => {
                let mut entry = json!({"event":"reply_result","outcome":"acknowledged","objective":result.run.objective,
                    "objective_revision":result.run.objective_revision,"revision":result.run.revision,"status":result.run.status});
                if let TaskHostPrompt::ObjectiveReview {objective} = &i.prompt {
                    entry["proposal_applied"] = json!(result.run.key == i.key
                        && i.objective_revision.checked_add(1) == Some(result.run.objective_revision)
                        && result.run.objective == *objective);
                }
                entry
            }
            Err(error) => {
                let outcome = match error.downcast_ref::<AgentError>() {
                    Some(AgentError::HITLTimeout | AgentError::TaskRunStorage(TaskRunStorageError::AdmissionExpired)) => "expired",
                    Some(AgentError::TaskRunStorage(TaskRunStorageError::Conflict)) => "conflict",
                    Some(AgentError::TaskRunStorage(TaskRunStorageError::NotResumable)) => "not_resumable",
                    _ => "unconfirmed",
                };
                json!({"event":"reply_result","outcome":outcome})
            }
        });
    }
}
struct RepositoryTool {
    inner: Arc<dyn Tool>,
    state: Arc<State>,
}
#[async_trait]
impl Tool for RepositoryTool {
    fn id(&self) -> &str {
        self.inner.id()
    }
    fn name(&self) -> &str {
        self.inner.name()
    }
    fn description(&self) -> &str {
        if self.id() == "file_list" {
            "List visible entries of one repository directory using its absolute path. List child directories individually."
        } else if self.id() == "file_write" {
            "Create a new UTF-8 file. To change an existing file, read its current contents and use file_edit."
        } else if self.id() == "command" {
            "Run approved Cargo tests using argv and the absolute repository cwd. Use cargo test --locked --offline, optionally --test TARGET and a case filter. Name a test that must pass in expected_test. Choose the target and case from the current repository."
        } else {
            self.inner.description()
        }
    }
    fn input_schema(&self) -> Value {
        let mut schema = self.inner.input_schema();
        if self.id() == "file_list" {
            // The host never traverses links or lists hidden trees on behalf of the model.
            if let Some(properties) = schema["properties"].as_object_mut() {
                properties.remove("recursive");
                properties.remove("include_hidden");
            }
            schema["additionalProperties"] = json!(false);
        }
        if self.id() == "file_write" {
            if let Some(properties) = schema["properties"].as_object_mut() {
                properties.remove("overwrite");
                if let Some(path) = properties.get_mut("path") {
                    path["description"] = json!("Absolute path of the new file.");
                }
            }
            schema["additionalProperties"] = json!(false);
        }
        if self.id() == "command" {
            schema["properties"]["expected_test"] = json!({"type":"string","minLength":1,"description":"Exact Rust harness test name that must pass for this request, including its module prefix if present."});
            let required = schema
                .as_object_mut()
                .unwrap()
                .entry("required")
                .or_insert_with(|| json!([]));
            required
                .as_array_mut()
                .unwrap()
                .push(json!("expected_test"));
        }
        schema
    }
    fn policy_bindings(&self) -> ToolPolicyBindings {
        self.inner.policy_bindings()
    }
    fn safety_metadata(&self) -> ToolSafetyMetadata {
        self.inner.safety_metadata()
    }
    fn classify_call(&self, args: &Value) -> ToolCallClassification {
        self.inner.classify_call(args)
    }
    fn declared_write_footprint(
        &self,
        args: &Value,
        ctx: &ToolExecutionContext,
        max: usize,
    ) -> ai_agents::Result<Option<ai_agents::autonomy::ToolWriteFootprint>> {
        self.inner.declared_write_footprint(args, ctx, max)
    }
    fn prepare_write_footprint(
        &self,
        args: &Value,
        ctx: &ToolExecutionContext,
        max: usize,
    ) -> ai_agents::Result<Option<ai_agents::autonomy::ToolWriteAdmission>> {
        self.inner.prepare_write_footprint(args, ctx, max)
    }
    async fn execute(&self, args: Value, ctx: ToolExecutionContext) -> ToolResult {
        let id = self.id();
        let path = args["path"].as_str().map(Path::new);
        if path.is_some_and(|p| !tree::accessible(&self.state.root, p)) {
            return ToolResult::error("Path is outside the visible repository");
        }
        if id == "file_list" && (args["include_hidden"] == true || args["recursive"] == true) {
            return ToolResult::error("List one visible directory at a time");
        }
        let mutation = matches!(id, "file_edit" | "file_write");
        if (mutation || id == "command") && *self.state.awaiting_validation.lock().unwrap() {
            return ToolResult::error(
                "Return the failed test to the task controller before further work",
            );
        }
        if (mutation || id == "command") && !self.state.exact_review(id, &args) {
            return ToolResult::error(
                "Reviewed operands or repository revision changed; request fresh approval",
            );
        }
        let before = if mutation && self.state.results.is_some() {
            path.and_then(|p| fs::read_to_string(p).ok())
        } else {
            None
        };
        let call = ctx.call_id.clone();
        let mut operands = args.clone();
        if id == "command" {
            operands.as_object_mut().unwrap().remove("expected_test");
        }
        let version = self.state.current();
        let result = self.inner.execute(operands, ctx).await;
        if mutation && performed(&result.output) && result.success {
            let path = path.expect("guarded mutation returned a receipt without a path");
            self.state.refresh().ok();
            if self.state.results.is_some() {
                let after = fs::read_to_string(path).ok();
                self.state.record(json!({"event":"mutation","call":call,"path":path.strip_prefix(&self.state.root).ok(),"before":before,"after":after}));
            }
        } else if id == "command" {
            let receipt = serde_json::from_str::<Value>(&result.output).unwrap_or_default();
            let named_test = args["expected_test"].as_str().unwrap_or_default();
            let passed = result.success && command::passed(&receipt, named_test);
            if !passed {
                *self.state.awaiting_validation.lock().unwrap() = true;
            } else if self.state.current() == version
                && let Some(revision) = version
            {
                self.state
                    .tested
                    .lock()
                    .unwrap()
                    .insert(call.clone(), revision);
            }
            self.state.record(json!({"event":"test","call":call,"args":args,"success":receipt["success"],"output":result.output}));
        }
        result
    }
}

fn performed(output: &str) -> bool {
    serde_json::from_str::<Value>(output).is_ok_and(|v| v["mutation_performed"] == true)
}

fn declaration(yaml: &str, root: &Path) -> Result<PreparedAgentSpec> {
    let raw: Value = serde_yaml::from_str(yaml)?;
    // Only this host's tools can participate in a conversation. Do not silently ignore external grants.
    let tools = raw["tools"]
        .as_array()
        .ok_or("expected repository tool grants")?;
    for tool in tools {
        if !matches!(
            tool.as_str(),
            Some("file_read" | "file_edit" | "file_write" | "file_list" | "command")
        ) {
            return Err("unsupported repository tool".into());
        }
    }
    let fields = raw.as_object().ok_or("expected repository declaration")?;
    if fields.keys().any(|k| {
        !matches!(
            k.as_str(),
            "name"
                | "version"
                | "description"
                | "metadata"
                | "llm"
                | "system_prompt"
                | "tools"
                | "context"
                | "tool_security"
                | "autonomy"
                | "states"
                | "max_iterations"
                | "max_context_tokens"
        )
    }) {
        return Err("unsupported repository host setting".into());
    }
    let security = &raw["tool_security"];
    if security["enabled"] != true
        || security["fail_closed"] != true
        || raw["context"] != json!({"workspace_root":{"type":"runtime","required":true}})
    {
        return Err("repository requires host-owned paths and fail-closed tool security".into());
    }
    if let Some(policies) = security["tools"].as_object() {
        for (tool, policy) in policies {
            if !tools.contains(&Value::String(tool.clone()))
                || policy
                    .as_object()
                    .is_none_or(|p| p.keys().any(|k| k != "blocked_paths"))
            {
                return Err(
                    "repository tool policies support additional blocked paths on granted tools"
                        .into(),
                );
            }
        }
    }
    let states = &raw["states"];
    let name = states["initial"].as_str().ok_or("missing initial state")?;
    if states["states"].as_object().is_none_or(|s| s.len() != 1)
        || states["states"][name].as_object().is_none_or(|s| {
            s.keys()
                .any(|k| !matches!(k.as_str(), "autonomy" | "tools"))
        })
    {
        return Err("repository requires one retained conversation state".into());
    }
    if !raw["llm"].is_object() {
        return Err("expected a direct provider configuration".into());
    }
    let (mut spec, policy) = PreparedAgentSpec::from_yaml_strict(yaml)?.into_parts();
    let root = root.to_str().ok_or("UTF-8 workspace required")?;
    let Some(ContextSource::Runtime { default, .. }) = spec.context.get_mut("workspace_root")
    else {
        return Err("missing root context".into());
    };
    *default = Some(json!(root));
    for (id, config) in [
        (
            "file_list",
            json!({"read_paths":[root],"allow_without_confirmation":true}),
        ),
        (
            "file_read",
            json!({"read_paths":[root],"allow_without_confirmation":true}),
        ),
        (
            "file_edit",
            json!({"read_paths":[root],"write_paths":[root],"require_read_before_write":true,"require_confirmation":true}),
        ),
        (
            "file_write",
            json!({"write_paths":[root],"overwrite_existing":false,"create_parent_dirs":true,"require_confirmation":true}),
        ),
        (
            "command",
            json!({"allowed_commands":command::commands().iter().map(|a|json!({"argv":a})).collect::<Vec<_>>(),"command_templates":command::templates(),"working_dirs":[root],"deny_shell":true,"deny_interactive":true,"env_passthrough":[],"require_confirmation":true}),
        ),
    ] {
        let mut effective: ai_agents::tool_security::ToolPolicyConfig =
            serde_json::from_value(config)?;
        if let Some(extra) = spec.tool_security.tools.remove(id) {
            effective.blocked_paths = extra
                .blocked_paths
                .into_iter()
                .map(|path| Path::new(root).join(path).to_string_lossy().into_owned())
                .collect();
        }
        spec.tool_security.tools.insert(id.into(), effective);
    }
    spec.hitl = Some(Default::default());
    spec.observability.export.write_report = false;
    spec.validate()?;
    Ok(PreparedAgentSpec::new(spec, policy))
}

fn requires_receipt(gate: &ai_agents::autonomy::CompletionGate, id: &str) -> bool {
    use ai_agents::autonomy::CompletionGate;
    match gate {
        CompletionGate::ValidatorPassed(check) => check == id,
        CompletionGate::All(children) => children.iter().any(|g| requires_receipt(g, id)),
        _ => false,
    }
}

fn installed_toolchain() -> Result<PathBuf> {
    let toolchain = std::process::Command::new("rustup")
        .args(["which", "rustc"])
        .output()?;
    if !toolchain.status.success() {
        return Err("rustup which rustc failed".into());
    }
    let rustc = fs::canonicalize(String::from_utf8(toolchain.stdout)?.trim())?;
    Ok(rustc
        .parent()
        .and_then(Path::parent)
        .ok_or("missing installed Rust toolchain")?
        .to_owned())
}

/// Frontend choices do not grant access beyond the workspace selected by the operator.
#[derive(Default)]
pub struct RepositoryOptions {
    pub results: Option<PathBuf>,
    pub check_only: bool,
    pub plain: bool,
    pub share: bool,
    pub config: crate::CliReplConfig,
    pub theme: Option<String>,
}

/// Bind the verified local workspace once for the selected CLI frontend.
pub async fn run(yaml: &str, workspace: &Path, options: RepositoryOptions) -> Result<()> {
    let RepositoryOptions {
        results,
        check_only,
        plain,
        share,
        config,
        theme,
    } = options;
    let root = fs::canonicalize(workspace)?;
    if !root.is_dir() || root.parent().is_none() {
        return Err("choose a repository below filesystem root".into());
    }
    let prepared = declaration(yaml, &root)?;
    if !check_only && !share {
        println!(
            "Share visible repository files and test output from {root:?} with the configured model? [yes/no]"
        );
        std::io::stdout().flush()?;
        let mut answer = String::new();
        std::io::stdin().read_line(&mut answer)?;
        if answer.trim() != "yes" {
            return Err("workspace sharing declined".into());
        }
    }
    if !check_only && let Some(dir) = &results {
        let parent = dir
            .parent()
            .ok_or("missing result parent")?
            .canonicalize()?;
        if parent.starts_with(&root) {
            return Err("results must be outside the workspace".into());
        }
        use std::os::unix::fs::DirBuilderExt;
        fs::DirBuilder::new().mode(0o700).create(dir)?;
    }
    let state = Arc::new(State {
        root: root.clone(),
        watch: Mutex::default(),
        review: Mutex::default(),
        results,
        tested: Mutex::default(),
        awaiting_validation: Mutex::default(),
    });
    let mut extensions = AutonomyExtensions::builtins();
    let spec = prepared.spec();
    let states = spec.states.as_ref().ok_or("missing conversation state")?;
    let settings = states.states[&states.initial].autonomy.as_ref();
    let resolved = ai_agents::autonomy::resolve_profile(
        &spec.autonomy,
        ai_agents::autonomy::AutonomyScope::State,
        None,
        settings,
        None,
        Some("configuration check"),
        &Default::default(),
    )?;
    let check = resolved
        .settings
        .validation
        .as_ref()
        .and_then(|v| v.checks.as_ref())
        .and_then(|checks| checks.first())
        .ok_or("missing receipt validation")?;
    use ai_agents::autonomy::{AutonomyMode, InteractionAction};
    if !resolved.enabled
        || resolved.mode != AutonomyMode::StateUntilExit
        || resolved.settings.hitl.as_ref().is_none_or(|h| {
            h.on_approval_required != Some(InteractionAction::PauseRun)
                || h.on_user_question != Some(InteractionAction::PauseRun)
        })
        || check.adapter != "repository.receipts"
        || check.required == Some(false)
        || resolved
            .settings
            .validation
            .as_ref()
            .and_then(|v| v.checks.as_ref())
            .is_none_or(|cs| cs.len() != 1)
        || !resolved
            .settings
            .completion
            .as_ref()
            .is_some_and(|g| requires_receipt(g, &check.id))
    {
        return Err(
            "repository requires retained approvals and a required receipt validation".into(),
        );
    }
    let command_enabled = spec.tools.iter().flatten().any(|t| t.name() == "command")
        && states.states[&states.initial]
            .tools
            .as_ref()
            .is_none_or(|ts| ts.iter().any(|t| t.id() == "command"));
    evidence::install(&mut extensions, state.clone(), &check.id)?;
    if check_only {
        extensions.freeze().bind(
            &resolved.settings,
            &ai_agents::autonomy::ValidationCapabilities {
                tools: spec
                    .tools
                    .iter()
                    .flatten()
                    .map(|t| t.name().to_owned())
                    .collect(),
                judge: true,
                host_revisions: true,
                ..Default::default()
            },
        )?;
        println!("Configuration ready for {root:?}");
        return Ok(());
    }
    state.refresh()?;
    let cargo = command_enabled.then(installed_toolchain).transpose()?;
    let registry = workspace_tools(&state)?;
    println!(
        "Sharing visible repository files at {root:?}. Hidden entries, target and links are excluded. Tests run offline in a disposable read-only source copy; the provider receives test output."
    );
    let (mut io, ui) = if plain {
        (crate::session::FrontendSession::terminal(false, true), None)
    } else {
        let (session, input, output) = crate::session::FrontendSession::embedded();
        (session, Some((input, output)))
    };
    io.task_observer = Some(state.clone());
    let agent = AgentBuilder::from_prepared_spec(prepared)
        .tools(registry)
        .hooks(state.clone())
        .auto_configure_llms()?
        .auto_configure_features()?
        .autonomy_extensions(extensions)
        .approval_handler(io.bridge())
        .task_interaction_delivery(true)
        .build_task_host()
        .await?;
    if let Some(cargo) = cargo {
        agent.set_command_runner(Arc::new(command::CargoRunner {
            root: root.clone(),
            toolchain: cargo,
            state: state.clone(),
        }));
    }

    agent.set_question_handler(Some(io.bridge()));
    match ui {
        Some((input, output)) => {
            crate::tui::run_prepared(agent, config, theme, io, input, output).await?
        }
        None => {
            CliRepl::new(agent)
                .with_config(config)
                .task_observer(state)
                .run_with_io(io)
                .await?
        }
    }
    Ok(())
}

fn workspace_tools(state: &Arc<State>) -> Result<ToolRegistry> {
    let guard = WorkspaceGuard::new(state.root.clone(), WorkspaceScope::Root, Vec::new())?;
    let mut base = ToolRegistry::new();
    guard.install(&mut base)?;
    base.register(Arc::new(FileListTool::new()))?;
    let mut registry = ToolRegistry::new();
    for id in [
        "file_read",
        "file_list",
        "file_edit",
        "file_write",
        "command",
    ] {
        let inner: Arc<dyn Tool> = if id == "command" {
            Arc::new(CommandTool::new(registry.command_runner_slot()))
        } else {
            base.get(id).ok_or("workspace tool missing")?
        };
        registry.register(Arc::new(RepositoryTool {
            inner,
            state: state.clone(),
        }))?;
    }
    Ok(registry)
}

#[cfg(test)]
#[path = "repository/mixed_tests.rs"]
mod mixed_tests;
