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
use std::io::{IsTerminal, Write};
use std::sync::Mutex;
mod changes;
mod explore;
pub(crate) mod investigations;
pub use explore::{Investigation, InvestigationEvidence};
#[path = "repository/command.rs"]
mod command;
#[path = "repository/evidence.rs"]
mod evidence;
#[path = "repository/local.rs"]
mod local;
mod outcomes;
pub(crate) mod permissions;
mod proof;
mod selection;
#[path = "repository/tree.rs"]
mod tree;
use tree::Watch;
struct Review {
    id: String,
    tool: String,
    args: Value,
    token: Option<String>,
    epoch: uuid::Uuid,
    remember: bool,
    challenge: Option<String>,
}

// The foreground owns a single review at a time. The transcript is evidence, never a grant.
struct CommandProof {
    revision: String,
    verdict: outcomes::Receipt,
    process: Option<ai_agents::tools::output::ProcessEvidence>,
    artifact: Option<(u64, u64, i64, i64)>,
    artifact_watch: Option<Watch>,
    operands: Value,
}

pub(crate) struct State {
    selection: Option<selection::Selection>,
    local: permissions::Binding,
    permissions: Mutex<permissions::Permissions>,
    root: PathBuf,
    watch: Mutex<Option<Watch>>,
    review: Mutex<Option<Review>>,
    results: Option<PathBuf>,
    // Only the installed workspace tool can attest to the source revision and proof at execution.
    tested: Mutex<proof::Ledger>,
    // After a failed test the controller must see that failure before any further effects.
    awaiting_validation: Mutex<bool>,
}
impl State {
    fn current(&self) -> Option<String> {
        if !self.local.owns(&self.root) {
            return None;
        }
        if self.local.as_ref().is_some_and(|p| !p.is_current()) {
            return None;
        }
        self.observed()
    }
    // Validation samples latched invalidations, never paths, file contents or diagnostic logs.
    fn observed(&self) -> Option<String> {
        if self.local.as_ref().is_some_and(|p| !p.observed())
            || !self.tested.lock().unwrap().current()
        {
            return None;
        }
        self.watch
            .lock()
            .unwrap()
            .as_ref()?
            .current()
            .map(str::to_owned)
    }
    fn refresh(&self) -> std::io::Result<String> {
        if !self.local.owns(&self.root) {
            return Err(std::io::Error::other(
                "workspace replaced; restart required",
            ));
        }
        if self.local.as_ref().is_some_and(|p| !p.is_current()) {
            return Err(std::io::Error::other(
                "operator policy changed; start a new session",
            ));
        }
        let capture = self.tested.lock().unwrap().check_content;
        let mut watch = self.watch.lock().unwrap();
        if let Some(version) = watch.as_ref().and_then(Watch::current) {
            return Ok(version.into());
        }
        *watch = Some(Watch::workspace(&self.root, self.local.is_some(), capture)?);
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
            let pending = std::mem::take(&mut self.tested.lock().unwrap().diagnostics);
            for event in pending {
                serde_json::to_writer(&mut file, &event)?;
                file.write_all(b"\n")?;
            }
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
}
impl HostRevisionSource for State {
    fn revision(&self) -> ai_agents::Result<String> {
        let version = self.observed().ok_or_else(|| {
            ai_agents::AgentError::Config(
                "repository changed; review the current inputs in a new task".into(),
            )
        })?;
        // Gate freshness includes external outputs without treating the build's own writes as source edits.
        if self.local.is_some() {
            use sha2::{Digest, Sha256};
            let mut digest = Sha256::new();
            digest.update(version);
            for proof in self.tested.lock().unwrap().commands.values() {
                if let Some(watch) = &proof.artifact_watch {
                    digest.update(watch.current().unwrap_or("invalid"));
                }
            }
            return Ok(format!("{:x}", digest.finalize()));
        }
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
            "approval":tool.approval,"policy_outcome":tool.policy.outcome,"host_confirmation":tool.metadata.get("host_confirmation"),
            "executed":tool.executed,"success":tool.success}));
    }
}

#[async_trait]
impl CliTaskObserver for State {
    async fn before_task(&self) -> std::result::Result<(), String> {
        Err("Use an ordinary conversation turn for this repository session".into())
    }

    fn starting_input(&self, input: &str) -> std::result::Result<(), String> {
        self.tested.lock().unwrap().begin();
        let version = self.refresh().map_err(|e| e.to_string())?;
        let origin = self
            .watch
            .lock()
            .unwrap()
            .as_ref()
            .and_then(|w| w.inputs.clone());
        self.tested.lock().unwrap().origin = origin;
        if let Some(selection) = &self.selection {
            selection.begin(&self.root);
            if self.current().as_ref() != Some(&version) {
                return Err("Workspace changed while preparing selected files".into());
            }
        }
        self.record(json!({"event":"request","input":input}));
        self.permissions.lock().unwrap().delegated.clear();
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
            let epoch = self.permissions.lock().unwrap().epoch;
            let mut review = self.review.lock().unwrap();
            if review.as_ref().is_some_and(|r| r.id == i.request_id) {
                return;
            }
            let token = self.current();
            *review = Some(Review {
                id: i.request_id.clone(),
                epoch,
                remember: false,
                challenge: None,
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
enum RepositoryImplementation {
    Tool(Arc<dyn Tool>),
    // Only an explicit foreground read may establish a new workspace generation.
    ForegroundRead(Arc<dyn Tool>, ai_agents::tools::FileVersionStore),
    Grep(ai_agents::tools::GrepTool),
    Glob(ai_agents::tools::GlobTool),
    List(FileListTool),
}

impl std::ops::Deref for RepositoryImplementation {
    type Target = dyn Tool;
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Tool(tool) | Self::ForegroundRead(tool, _) => tool.as_ref(),
            Self::Grep(tool) => tool,
            Self::Glob(tool) => tool,
            Self::List(tool) => tool,
        }
    }
}

const RETURN_TO_CONTROLLER: &str =
    "Return the failed test to the task controller before further work";

// A failed command closes only the current turn. This denial can never enable a fixed host operation.
#[derive(Debug)]
struct ClosedTurn;
impl ai_agents_core::autonomy::TaskFinalAdmission for ClosedTurn {
    fn validate(&self) -> ai_agents::Result<()> {
        Err(ai_agents::AgentError::Other(RETURN_TO_CONTROLLER.into()))
    }
}

struct RepositoryTool {
    inner: RepositoryImplementation,
    state: Arc<State>,
}
#[async_trait]
impl Tool for RepositoryTool {
    // Reject already unavailable effects before prompting. A racing failure is still checked in execute.
    fn bind_host_operation(&self) -> Option<ai_agents_core::HostToolBinding> {
        let RepositoryImplementation::Tool(inner) = &self.inner else {
            return None;
        };
        // Pin the runner, but keep the outer review and revision checks and never attest a generic fixed command.
        if self.id() == "command" && !*self.state.awaiting_validation.lock().unwrap() {
            let mut binding = inner.bind_host_operation()?;
            binding.operation = "repository.reviewed_command";
            binding.tool = Arc::new(Self {
                inner: RepositoryImplementation::Tool(binding.tool),
                state: self.state.clone(),
            });
            return Some(binding);
        }
        if !matches!(self.id(), "command" | "file_edit" | "file_write")
            || !*self.state.awaiting_validation.lock().unwrap()
        {
            return None;
        }
        Some(ai_agents_core::HostToolBinding {
            operation: "repository.closed_turn",
            tool: Arc::new(Self {
                inner: RepositoryImplementation::Tool(inner.clone()),
                state: self.state.clone(),
            }),
            guard: Arc::new(ClosedTurn),
            unavailable: RETURN_TO_CONTROLLER,
        })
    }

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
        } else if self.id() == "command"
            && let Some(local) = self.state.local.as_ref()
        {
            &local.description
        } else if self.id() == "command" {
            "Run approved Cargo tests using argv and the absolute repository cwd. Use cargo test --locked --offline, optionally --test TARGET and a case filter. Name a test that must pass in expected_test. Choose the target and case from the current repository."
        } else {
            self.inner.description()
        }
    }
    fn input_schema(&self) -> Value {
        let mut schema = self.inner.input_schema();
        if matches!(self.id(), "grep" | "glob") {
            schema["required"] = json!(["path", "pattern"]);
            schema["properties"]["path"]["description"] =
                json!("Absolute path inside the visible repository.");
            if self.id() == "grep" {
                schema["properties"]["max_file_size_bytes"]["description"] = json!(
                    "Per-file input limit. Defaults to 1 MiB unless the host specifies a different limit up to 8 MiB."
                );
            }
        }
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
        if self.id() == "command" && self.state.local.is_some() {
            let props = schema["properties"].as_object_mut().unwrap();
            props.remove("command");
            props.remove("env");
            schema["required"] = json!(["argv", "cwd"]);
            schema["additionalProperties"] = json!(false);
        } else if self.id() == "command" {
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
        if let Some(selection) = &self.state.selection
            && selection.selected_only
            && path
                .is_none_or(|p| !selection.targets.iter().any(|target| target == p) || p.is_dir())
        {
            return ToolResult::error("Select an authorized investigation file");
        }
        if path.is_some_and(|p| !tree::discoverable(&self.state.root, p)) {
            return ToolResult::error("Path is outside the visible repository");
        }
        if id == "file_list" && (args["include_hidden"] == true || args["recursive"] == true) {
            return ToolResult::error("List one visible directory at a time");
        }
        if matches!(
            &self.inner,
            RepositoryImplementation::Grep(_)
                | RepositoryImplementation::Glob(_)
                | RepositoryImplementation::List(_)
        ) {
            let Some(path) = path else {
                return ToolResult::error("absolute search path required");
            };
            // Per-entry checks keep the same visible tree and path restrictions for every descendant.
            let version = self.state.current();
            if version.is_none() {
                return ToolResult::error("workspace changed before discovery");
            }
            if path.is_dir()
                && ctx.policy_snapshot["blocked_paths"]
                    .as_array()
                    .is_some_and(|v| !v.is_empty())
            {
                return ToolResult::error("use explicit file paths when subpaths are blocked");
            }
            #[cfg(test)]
            {
                // Block inside the admitted repository body, before scanning or reporting any result.
                let gate = self
                    .state
                    .selection
                    .as_ref()
                    .and_then(|s| s.body_gate.lock().unwrap().take());
                if let Some((entered, release)) = gate {
                    entered.add_permits(1);
                    release.acquire().await.unwrap().forget();
                }
            }
            let visible = |p: &Path| tree::discoverable(&self.state.root, p);
            // Only a single-file search can identify its source from the existing tool event alone.
            let single_file = id == "grep" && self.state.results.is_some() && path.is_file();
            let mut result = match &self.inner {
                RepositoryImplementation::List(tool) => {
                    tool.execute_with_path_filter(args, ctx, &visible).await
                }
                RepositoryImplementation::Glob(tool) => {
                    tool.execute_with_path_filter(args, ctx, &visible).await
                }
                RepositoryImplementation::Grep(tool) => {
                    tool.execute_with_path_filter(args, ctx, &visible).await
                }
                _ => unreachable!("selected discovery tool"),
            };
            return if self.state.current() == version {
                if single_file && result.success {
                    result
                        .metadata
                        .get_or_insert_with(Default::default)
                        .insert("_workspace_search".into(), json!(version));
                }
                result
            } else {
                ToolResult::error("workspace changed during discovery")
            };
        }
        if id == "command"
            && self.state.local.is_some()
            && (args.get("command").is_some()
                || args.get("env").is_some()
                || args["argv"].as_array().is_none_or(Vec::is_empty)
                || args["cwd"].as_str().is_none())
        {
            return ToolResult::error(
                "local execution requires argv and absolute cwd; environment belongs to the operator",
            );
        }
        let mutation = matches!(id, "file_edit" | "file_write");
        if (mutation || id == "command") && *self.state.awaiting_validation.lock().unwrap() {
            return ToolResult::error(RETURN_TO_CONTROLLER);
        }
        let entry = if mutation || id == "command" {
            let Some(entry) = self.state.exact_review(id, &args, &ctx) else {
                return ToolResult::error(
                    "Reviewed operands or repository revision changed; request fresh approval",
                );
            };
            Some(entry)
        } else {
            None
        };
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
        if let RepositoryImplementation::ForegroundRead(_, versions) = &self.inner
            && self.state.current().is_none()
        {
            // Never renew an approval, a command proof or an independent worker by rereading a file.
            self.state.tested.lock().unwrap().interrupt();
            versions.clear();
            if self.state.refresh().is_err() {
                return ToolResult::error("Workspace unavailable for a fresh read");
            }
        }
        let version = self.state.current();
        let reading = if id == "file_read" && self.state.selection.is_some() {
            path.and_then(|p| Watch::for_file(&self.state.root, p).ok())
        } else {
            None
        };
        let check = self
            .state
            .local
            .as_ref()
            .and_then(|p| p.check(&args, &self.state.root));
        let fresh = check.is_some_and(local::Check::ready);
        let observe = id == "command" && ai_agents::tools::output::participating(&ctx);
        let invoke = async {
            if mutation {
                // The guarded file tools perform the write synchronously. Recheck on every poll, never lock across a yield.
                let mut work = self.inner.execute(operands, ctx.clone());
                return std::future::poll_fn(|cx| {
                    let mut p = self.state.permissions.lock().unwrap();
                    if !self.state.enter(&mut p, entry.as_ref().unwrap(), &ctx) {
                        return std::task::Poll::Ready(ToolResult::error(
                            "File permission expired before entry",
                        ));
                    }
                    work.as_mut().poll(cx)
                })
                .await;
            }
            let work = self.inner.execute(operands, ctx.clone());
            if let Some(entry) = entry {
                permissions::ENTRY.scope(entry, work).await
            } else {
                work.await
            }
        };
        let (mut result, process, cargo) = if id == "command" && self.state.local.is_none() {
            let name = args["expected_test"].as_str().unwrap_or_default();
            let (result, verdict) = command::observe_cargo(&self.state, &call, name, invoke).await;
            (result, None, Some(verdict))
        } else if observe {
            let line = check.and_then(local::Check::stdout_target);
            let (result, proof) =
                ai_agents::tools::output::observe_process(&ctx, line, invoke).await;
            (result, proof, None)
        } else {
            (invoke.await, None, None)
        };
        if let RepositoryImplementation::ForegroundRead(_, versions) = &self.inner
            && (version.is_none() || self.state.current() != version)
        {
            versions.clear();
            return ToolResult::error(
                "Workspace changed during file_read; read the current file again",
            );
        }
        if id == "file_edit" && !result.success && self.state.current() != version {
            // Preserve executor evidence for any uncertain effect; discard only stale advisory text.
            result.output = "Workspace changed during file_edit; inspect the current file before proposing a new edit".into();
        }
        if id == "file_read"
            && result.success
            && let (Some(selection), Some(path)) = (&self.state.selection, path)
        {
            let observed = reading.filter(|watch| {
                watch.current().is_some()
                    && serde_json::from_str::<Value>(&result.output)
                        .is_ok_and(|v| v["version"].is_object())
            });
            selection.read(&self.state.root, path, observed);
        }
        if id == "file_read"
            && result.success
            && let Some(revision) = &version
            && self.state.current() == version
        {
            // The same workspace watch must span the entire read. A later watch cannot endorse old bytes.
            if let (RepositoryImplementation::ForegroundRead(_, versions), Some(path)) =
                (&self.inner, path)
                && let Some(file) = versions.get(path)
                && serde_json::from_str::<Value>(&result.output)
                    .is_ok_and(|out| out["version"]["sha256"] == file.sha256)
            {
                self.state.tested.lock().unwrap().read(path, file.sha256);
            }
            result
                .metadata
                .get_or_insert_with(Default::default)
                .insert("_workspace_read".into(), json!(revision));
        }
        if mutation && performed(&result.output) && result.success {
            let path = path.expect("guarded mutation returned a receipt without a path");
            let receipt = serde_json::from_str::<Value>(&result.output).unwrap_or_default();
            // The old per-file watch is expected to expire for this operation alone.
            let content = self.state.tested.lock().unwrap().check_content;
            let digest = self.state.refresh().ok().and_then(|token| {
                proof::verified_digest(path, &receipt, content).filter(|_| {
                    self.state
                        .watch
                        .lock()
                        .unwrap()
                        .as_ref()
                        .and_then(Watch::current)
                        == Some(token.as_str())
                })
            });
            self.state.tested.lock().unwrap().applied(
                path,
                &call,
                receipt["created"] == true,
                digest,
            );
            if self.state.results.is_some() {
                let after = fs::read_to_string(path).ok();
                self.state.record(json!({"event":"mutation","call":call,"path":path.strip_prefix(&self.state.root).ok(),"before":before,"after":after}));
            }
        } else if id == "command" {
            let receipt = serde_json::from_str::<Value>(&result.output).unwrap_or_default();
            let artifact_watch = check.and_then(local::Check::artifact_watch);
            let artifact = check.and_then(local::Check::artifact_version);
            use outcomes::Receipt;
            let verdict = if !result.success {
                Receipt::Unavailable
            } else if let Some(verdict) = cargo {
                verdict
            } else if observe {
                command::assess_local(process, check, fresh)
            } else {
                command::assess_receipt(&receipt, check, fresh)
            };
            let passed = verdict == Receipt::Verified;
            if !passed
                && (self.state.local.is_none()
                    || check.is_some()
                    || if observe {
                        process.is_none_or(|p| p.exit != 0)
                    } else {
                        !command::finished(&receipt)
                    })
            {
                *self.state.awaiting_validation.lock().unwrap() = true;
            }
            if self.state.current() == version
                && let Some(ref revision) = version
            {
                // A reused provider ID is ambiguous, never substitute a newer verdict for an earlier observation.
                self.state
                    .tested
                    .lock()
                    .unwrap()
                    .commands
                    .entry(call.clone())
                    .and_modify(|proof| {
                        proof.verdict = Receipt::Unavailable;
                        proof.process = None;
                        proof.operands = Value::Null;
                    })
                    .or_insert_with(|| CommandProof {
                        revision: revision.clone(),
                        verdict,
                        process,
                        artifact,
                        artifact_watch,
                        operands: args.clone(),
                    });
            }
            self.state.record(json!({"event":if self.state.local.is_none() || check.is_some(){"test"}else{"command"},"check":check.map(|c|&c.id),"verified":passed && version.is_some() && self.state.current()==version,"call":call,"args":args,"success":receipt["success"],"output":result.output}));
        }
        result
    }
}

fn performed(output: &str) -> bool {
    serde_json::from_str::<Value>(output).is_ok_and(|v| v["mutation_performed"] == true)
}

fn declaration(
    yaml: &str,
    root: &Path,
    local: Option<&local::Policy>,
) -> Result<PreparedAgentSpec> {
    let raw: Value = serde_yaml::from_str(yaml)?;
    // Only this host's tools can participate in a conversation. Do not silently ignore external grants.
    let tools = raw["tools"]
        .as_array()
        .ok_or("expected repository tool grants")?;
    for tool in tools {
        if !matches!(
            tool.as_str(),
            Some(
                "file_read"
                    | "grep"
                    | "glob"
                    | "workspace_changes"
                    | "git_status"
                    | "git_diff"
                    | "file_edit"
                    | "file_write"
                    | "file_list"
                    | "command"
                    | "read_output"
                    | "search_output"
            )
        ) {
            return Err("unsupported repository tool".into());
        }
    }
    let fields = raw.as_object().ok_or("expected repository declaration")?;
    if fields.keys().any(|k| {
        !(local.is_some() && k == "llms")
            && !matches!(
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
                    | "tool_output"
                    | "observability"
                    | "memory"
                    | "autonomy"
                    | "states"
                    | "max_iterations"
                    | "max_context_tokens"
            )
    }) {
        return Err("unsupported repository host setting".into());
    }
    // Only in-memory metrics and inline pricing. File paths, raw capture and exports
    // would cross the workspace boundary without a separate operator decision.
    if let Some(value) = raw.get("observability") {
        let allowed = |v: &Value, keys: &[&str]| {
            v.as_object()
                .is_some_and(|m| m.keys().all(|k| keys.contains(&k.as_str())))
        };
        if !allowed(value, &["enabled", "tokens", "cost"])
            || value
                .get("cost")
                .is_some_and(|cost| !allowed(cost, &["enabled", "pricing", "unknown_price_policy"]))
        {
            return Err(
                "repository observability permits only token settings and inline pricing".into(),
            );
        }
    }
    let security = &raw["tool_security"];
    if security["enabled"] != true
        || security["fail_closed"] != true
        || raw["context"]["workspace_root"] != json!({"type":"runtime","required":true})
        || !raw["context"].as_object().is_some_and(|c| {
            c.iter().all(|(k, v)| {
                k == "workspace_root"
                    || (k == selection::SOURCE
                        && v == &json!({"type":"instructions","name":selection::SOURCE}))
                    || (local.is_some() && v["type"] == "runtime")
            })
        })
    {
        return Err("repository requires host-owned paths and fail-closed tool security".into());
    }
    if let Some(policies) = security["tools"].as_object() {
        for (tool, policy) in policies {
            if local.is_some()
                && tool == "command"
                && (policy.get("allowed_commands").is_some()
                    || policy.get("command_templates").is_some())
                && !["allowed_commands", "command_templates"]
                    .iter()
                    .any(|k| policy[*k].as_array().is_some_and(|a| !a.is_empty()))
            {
                return Err("an explicit workspace command list must not be empty; omit the command grant to disable execution".into());
            }

            if !tools.contains(&Value::String(tool.clone()))
                || policy.as_object().is_none_or(|p| {
                    p.keys().any(|k| {
                        k != "blocked_paths"
                            && !(matches!(tool.as_str(), "grep" | "glob")
                                && matches!(
                                    k.as_str(),
                                    "max_results" | "max_output_chars" | "timeout_ms"
                                ))
                            && !(tool == "grep" && k == "max_file_size_bytes")
                            && !(local.is_some()
                                && tool == "command"
                                && matches!(k.as_str(), "allowed_commands" | "command_templates"))
                    })
                })
            {
                return Err("unsupported repository tool policy or missing tool grant".into());
            }
        }
    }
    let states = &raw["states"];
    let name = states["initial"].as_str().ok_or("missing initial state")?;
    if states["states"]
        .as_object()
        .is_none_or(|s| s.is_empty() || (local.is_none() && s.len() != 1))
        || states["states"].get(name).is_none()
        || states["states"].as_object().is_none_or(|ss| {
            ss.values().any(|v| {
                v.as_object().is_none_or(|s| {
                    s.keys().any(|k| {
                        !matches!(k.as_str(), "autonomy" | "tools")
                            && !(local.is_some() && matches!(k.as_str(), "prompt" | "transitions"))
                    })
                })
            })
        })
    {
        return Err("repository requires one retained conversation state".into());
    }
    if !raw["llm"].is_object() {
        return Err("expected a direct provider configuration".into());
    }
    // Allow only request compaction on the same direct model. Adding aliases, actor memory or
    // storage here would silently add recipients or retention beyond the operator's consent.
    if let Some(memory) = raw.get("memory")
        && (memory["type"] != "compacting"
            || memory.get("compress_at_context_percent").is_none()
            || raw.get("llms").is_some()
            || memory.as_object().is_none_or(|fields| {
                fields.keys().any(|k| {
                    !matches!(
                        k.as_str(),
                        "type"
                            | "compress_at_context_percent"
                            | "max_summary_length"
                            | "summarize_batch_size"
                            | "max_recent_messages"
                            | "compress_threshold"
                    )
                })
            }))
    {
        return Err("unsupported repository host setting: use compacting memory with a context percentage and one direct model".into());
    }
    let prepared = PreparedAgentSpec::from_yaml_strict(yaml)?;
    if raw.get("memory").is_some() && prepared.spec().llm.as_config().is_none() {
        return Err("repository compaction requires a direct model".into());
    }
    let output = prepared.output_policy();
    if output.enabled && output.storage.mode != ai_agents::OutputMode::Memory {
        return Err("repository output requires memory storage".into());
    }
    if !output.enabled
        && tools
            .iter()
            .any(|t| matches!(t.as_str(), Some("read_output" | "search_output")))
    {
        return Err("output readers require tool_output.enabled".into());
    }
    // Bind only host-controlled fields after the repository allowlist has rejected unsupported declarations.
    let mut spec = prepared.spec().clone();
    let root = root.to_str().ok_or("UTF-8 workspace required")?;
    let Some(ContextSource::Runtime { default, .. }) = spec.context.get_mut("workspace_root")
    else {
        return Err("missing root context".into());
    };
    *default = Some(json!(root));
    // A narrower file-read grant cannot be bypassed by searching for its contents or listing a match.
    let read_blocks: Vec<_> = ["file_read", "file_list"]
        .into_iter()
        .filter_map(|id| spec.tool_security.tools.get(id))
        .flat_map(|policy| policy.blocked_paths.iter())
        .map(|path| Path::new(root).join(path).to_string_lossy().into_owned())
        .collect();
    // The tool policy is shared by all states. Only expose advisory text if every editing state can read.
    let edit_hints = tools.contains(&json!("file_read"))
        && spec.states.as_ref().is_some_and(|states| {
            states.states.values().all(|st| {
                st.tools.as_ref().is_none_or(|ts| {
                    !ts.iter().any(|t| t.id() == "file_edit")
                        || ts.iter().any(|t| t.id() == "file_read")
                })
            })
        });
    let edit_blocks: Vec<_> = spec
        .tool_security
        .tools
        .get("file_read")
        .into_iter()
        .flat_map(|p| &p.blocked_paths)
        .map(|path| Path::new(root).join(path).to_string_lossy().into_owned())
        .collect();
    for (id, config) in [
        (
            "grep",
            json!({"read_paths":[root],"allow_without_confirmation":true}),
        ),
        (
            "glob",
            json!({"read_paths":[root],"allow_without_confirmation":true}),
        ),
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
            if let Some(policy) = local {
                json!({"commands":{"deny":policy.deny_programs},"working_dirs":[root],"require_confirmation":true})
            } else {
                json!({"allowed_commands":command::commands().iter().map(|a|json!({"argv":a})).collect::<Vec<_>>(),"command_templates":command::templates(),"confirmation_message":command::confirmation(),"working_dirs":[root],"deny_shell":true,"deny_interactive":true,"env_passthrough":[],"require_confirmation":true})
            },
        ),
    ] {
        if matches!(id, "grep" | "glob") && !tools.contains(&json!(id)) {
            continue;
        }
        let mut effective: ai_agents::tool_security::ToolPolicyConfig =
            serde_json::from_value(config)?;
        if let Some(extra) = spec.tool_security.tools.remove(id) {
            if matches!(id, "grep" | "glob") {
                effective.max_results = extra.max_results;
                effective.max_output_chars = extra.max_output_chars;
                effective.timeout_ms = extra
                    .timeout_ms
                    .map(|ms| ms.min(spec.tool_security.default_timeout_ms));
                if let Some(cap) = extra.max_file_size_bytes {
                    effective.max_file_size_bytes = Some(cap.min(8 * 1024 * 1024));
                }
            }
            if local.is_some() && id == "command" {
                effective.allowed_commands = extra.allowed_commands;
                effective.command_templates = extra.command_templates;
            }
            effective.blocked_paths = extra
                .blocked_paths
                .into_iter()
                .map(|path| Path::new(root).join(path).to_string_lossy().into_owned())
                .collect();
        }
        if matches!(id, "grep" | "glob" | "file_list") {
            effective.blocked_paths.extend(read_blocks.iter().cloned());
        }
        if id == "file_edit" {
            effective.blocked_paths.extend(edit_blocks.iter().cloned());
            if !edit_hints {
                effective.read_paths.clear();
            }
        }
        spec.tool_security.tools.insert(id.into(), effective);
    }
    // Inspections operate on one file. The CLI selection and path policy are both required.
    for id in changes::TOOLS {
        if tools.contains(&json!(id)) {
            let policy = spec.tool_security.tools.entry(id.into()).or_default();
            policy.read_paths = vec![root.to_owned()];
            policy.allow_without_confirmation = true;
            policy.blocked_paths = policy
                .blocked_paths
                .iter()
                .map(|p| Path::new(root).join(p).to_string_lossy().into_owned())
                .chain(read_blocks.iter().cloned())
                .collect();
        }
    }
    // Reader registration alone must not bypass fail-closed admission or grant a command.
    if output.enabled {
        for id in ["read_output", "search_output"] {
            if tools.contains(&json!(id)) {
                if spec
                    .tool_security
                    .tools
                    .get(id)
                    .is_some_and(|policy| !policy.blocked_paths.is_empty())
                {
                    return Err("output references do not accept path policies".into());
                }
                spec.tool_security.tools.entry(id.into()).or_default();
            }
        }
    }
    spec.hitl = Some(Default::default());
    spec.observability.export.write_report = false;
    spec.observability.export.write_raw_events = false;
    spec.observability.privacy.hash_inputs = false;
    spec.observability.validate()?;
    Ok(prepared.with_edited_spec(spec)?)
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
    pub context: Vec<(String, Value)>,
    pub trusted_workspace: Option<PathBuf>,
    pub results: Option<PathBuf>,
    pub check_only: bool,
    pub plain: bool,
    pub share: bool,
    pub config: crate::CliReplConfig,
    pub theme: Option<String>,
}

/// Bind the verified local workspace once for the selected CLI frontend.
pub async fn run(yaml: &str, workspace: &Path, options: RepositoryOptions) -> Result<()> {
    run_selected(yaml, workspace, options, Vec::new()).await
}

/// Bind separately selected files without changing the options used by existing embedded hosts.
pub(crate) async fn run_selected(
    yaml: &str,
    workspace: &Path,
    options: RepositoryOptions,
    targets: Vec<PathBuf>,
) -> Result<()> {
    let RepositoryOptions {
        context,
        results,
        check_only,
        plain,
        share,
        config,
        trusted_workspace,
        theme,
    } = options;
    let root = fs::canonicalize(workspace)?;
    if !root.is_dir() || root.parent().is_none() {
        return Err("choose a repository below filesystem root".into());
    }
    let local = trusted_workspace
        .as_deref()
        .map(|p| local::Policy::load(p, &root))
        .transpose()?;
    if local.is_some() && !check_only {
        println!(
            "TRUSTED LOCAL workspace {root:?}: approved processes run with your OS privileges, not isolated. Commands and outputs can reach the provider. Review each argv and cwd before approving."
        );
    }
    let prepared = declaration(yaml, &root, local.as_ref())?;
    let usage_warning = crate::dashboard::Warnings::read(prepared.spec())?;
    let selection = selection::Selection::prepare(prepared.spec(), &root, targets).await?;
    let output = prepared.output_policy();
    if output.enabled && !check_only {
        println!(
            "Retain command output in memory and allow granted readers to share excerpts with the default model. Type retain to allow this session:"
        );
        std::io::stdout().flush()?;
        let mut choice = String::new();
        std::io::stdin().read_line(&mut choice)?;
        if choice.trim() != "retain" {
            return Err("output retention declined".into());
        }
    }
    for (key, _) in &context {
        if local.is_none()
            || matches!(
                key.split('.').next(),
                Some("workspace_root" | "actor" | "actor_id" | "task" | "agent" | "state")
            )
            || !matches!(
                prepared.spec().context.get(key),
                Some(ContextSource::Runtime { .. })
            )
        {
            return Err(
                format!("context {key} is not an available workspace runtime input").into(),
            );
        }
    }
    if !check_only && let Some(files) = &selection {
        if files.instructions {
            println!(
                "Sharing applicable AGENTS.md instructions for selected files at {root:?}. Instructions do not grant tools."
            );
        }
        if files.comparisons.is_some() {
            println!(
                "Selected files at {root:?} can share changed ranges and, when granted, committed and staged data. The task keeps a bounded baseline in memory."
            );
        }
    }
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
    if !check_only && prepared.spec().memory.is_compacting() {
        let model = prepared
            .spec()
            .llm
            .as_config()
            .ok_or("missing summary destination")?;
        let endpoint = model
            .base_url
            .as_deref()
            .or_else(|| model.extra.get("base_url").and_then(Value::as_str))
            .map(|s| url::Url::parse(s).map(|url| url.origin().ascii_serialization()))
            .transpose()?
            .unwrap_or_else(|| "provider default".into());
        println!(
            "Primary, summary and merge: {:?} / {:?} at {endpoint:?}. Eligible conversation and workspace history may be sent again for compaction at additional cost. Type compact to allow summary and merge requests:",
            model.provider, model.model
        );
        std::io::stdout().flush()?;
        let mut choice = String::new();
        std::io::stdin().read_line(&mut choice)?;
        if choice.trim() != "compact" {
            return Err("repository compaction declined".into());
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
        selection,
        local: permissions::Binding::new(&root, local)?,
        permissions: Default::default(),
        root: root.clone(),
        watch: Mutex::default(),
        review: Mutex::default(),
        results,
        tested: Mutex::default(),
        awaiting_validation: Mutex::default(),
    });
    let explore = investigations::Setup::prepare(yaml, &state, config.builtin_commands)?;
    let mut extensions = AutonomyExtensions::builtins();
    let spec = prepared.spec();
    let states = spec.states.as_ref().ok_or("missing conversation state")?;
    let mut profiles = Vec::new();
    let mut ids = std::collections::BTreeSet::new();
    let mut command_enabled = false;
    for (state_name, st) in &states.states {
        let resolved = ai_agents::autonomy::resolve_profile(
            &spec.autonomy,
            ai_agents::autonomy::AutonomyScope::State,
            None,
            st.autonomy.as_ref(),
            None,
            Some("configuration check"),
            &Default::default(),
        )?;
        use ai_agents::autonomy::{AutonomyMode, InteractionAction};
        let checks = resolved
            .settings
            .validation
            .as_ref()
            .and_then(|v| v.checks.as_deref())
            .unwrap_or_default();
        let receipts: Vec<_> = checks
            .iter()
            .filter(|c| c.adapter == "repository.receipts")
            .collect();
        if !resolved.enabled
            || resolved.mode != AutonomyMode::StateUntilExit
            || resolved.settings.hitl.as_ref().is_none_or(|h| {
                h.on_approval_required != Some(InteractionAction::PauseRun)
                    || h.on_user_question != Some(InteractionAction::PauseRun)
            })
            || receipts.len() != 1
            || (state.local.is_none() && checks.len() != 1)
            || receipts[0].required == Some(false)
            || !resolved
                .settings
                .completion
                .as_ref()
                .is_some_and(|g| requires_receipt(g, &receipts[0].id))
        {
            return Err(
                "repository requires retained approvals and a required receipt validation".into(),
            );
        }
        for check in checks {
            if state.local.is_some()
                && check.adapter == "builtin.command"
                && check.required.unwrap_or(true)
            {
                return Err(format!("state {state_name}, check {}: builtin.command supplies a command string; trusted workspace execution requires reviewed argv. Use an operator argv check instead", check.id).into());
            }
            if matches!(
                check.adapter.as_str(),
                "repository.receipts" | "builtin.judge"
            ) && let Some(alias) = check.config.as_ref().and_then(|v| v["llm"].as_str())
                && !(spec.llms.contains_key(alias)
                    || spec.llms.is_empty() && spec.llm.as_config().is_some() && alias == "default")
            {
                return Err(format!(
                    "state {state_name}, check {}: unknown judge alias {alias}",
                    check.id
                )
                .into());
            }
        }
        if receipts[0]
            .config
            .as_ref()
            .is_some_and(|v| v["final_changes"] == true)
        {
            state.tested.lock().unwrap().check_content = true;
        }
        ids.insert(receipts[0].id.clone());
        let tools: std::collections::BTreeSet<String> = spec
            .tools
            .iter()
            .flatten()
            .filter(|t| {
                st.tools
                    .as_ref()
                    .is_none_or(|ts| ts.iter().any(|s| s.id() == t.name()))
            })
            .map(|t| t.name().to_owned())
            .collect();
        if state.selection.is_some() && !tools.contains("file_read") {
            return Err(
                "selected workspace context requires file_read in every active profile".into(),
            );
        }
        if explore.is_some() && !(tools.contains("grep") && tools.contains("file_read")) {
            return Err(
                "repository_explore requires file_read and grep in every foreground state".into(),
            );
        }
        command_enabled |= tools.contains("command");
        profiles.push((resolved, tools));
    }
    evidence::install_checks(&mut extensions, state.clone(), ids)?;
    let frozen = extensions.freeze();
    for (resolved, tools) in profiles {
        frozen.bind(
            &resolved.settings,
            &ai_agents::autonomy::ValidationCapabilities {
                tools: tools.into_iter().collect(),
                judge: true,
                host_revisions: true,
                ..Default::default()
            },
        )?;
    }
    if check_only {
        println!("Configuration ready for {root:?}");
        return Ok(());
    }
    if explore.is_some() {
        println!(
            "Explore is limited to numbered selected files. Type explore to enable /explore find (local) and /explore ask (sends selected text to the primary model and may add costs):"
        );
        std::io::stdout().flush()?;
        let mut choice = String::new();
        std::io::stdin().read_line(&mut choice)?;
        if choice.trim() != "explore" {
            return Err("repository investigation declined".into());
        }
    }
    state.refresh()?;
    let cargo = (command_enabled && state.local.is_none())
        .then(installed_toolchain)
        .transpose()?;
    let grants = spec
        .tools
        .iter()
        .flatten()
        .map(|tool| tool.name())
        .collect();
    let registry = workspace_tools(&state, &grants)?;
    if state.local.is_none() {
        println!(
            "Sharing visible repository files at {root:?}. Hidden entries, target and links are excluded. Tests run offline in a disposable read-only source copy; the provider receives test output. The host adds --logfile /libtest-results for trusted standard Rust harnesses."
        );
    }
    let protected = plain
        && config.builtin_commands
        && std::io::stdin().is_terminal()
        && std::io::stdout().is_terminal();
    let _paste = crate::session::RepositoryPaste::start(protected)?;
    let (mut io, ui) = if plain {
        (
            crate::session::FrontendSession::terminal_inner(false, true, protected),
            None,
        )
    } else {
        let (session, input, output) = crate::session::FrontendSession::embedded();
        (session, Some((input, output)))
    };
    io.repository_host = true;
    io.usage_warning = usage_warning;
    io.task_observer = Some(state.clone());
    let security =
        ai_agents::tool_security::ToolSecurityEngine::try_new(spec.tool_security.clone())?;
    let security = if state.local.is_some() {
        security.with_reviewed_workspace_argv()
    } else {
        security
    };
    if config.builtin_commands {
        io.permissions = Some(Arc::new(permissions::Controller {
            state: state.clone(),
            initial: security.clone(),
            cargo: cargo.clone(),
            yaml: yaml.to_owned(),
            interactive: io.bridge().terminal_input && std::io::stdout().is_terminal(),
        }));
    }
    let context_manager = state
        .selection
        .as_ref()
        .filter(|f| f.instructions)
        .map(|_| {
            let manager = Arc::new(ai_agents::context::ContextManager::new(
                spec.context.clone(),
                spec.name.clone(),
                spec.version.clone(),
            ));
            manager.register_provider(selection::SOURCE, state.clone());
            manager
        });
    let mut builder = AgentBuilder::from_prepared_spec(prepared);
    if let Some(manager) = context_manager {
        builder = builder.context_manager(manager);
    }
    if output.enabled {
        let target = state.clone();
        builder = builder.tool_output_host(
            ai_agents::OutputHost::memory("default", ["command"])
                .with_revision(move || target.current()),
        );
    }
    let bindings = permissions::Installed::capture(&registry);
    let agent = builder
        .tools(registry)
        .hooks(state.clone())
        .auto_configure_llms()?
        .auto_configure_features()?
        .tool_security(security)
        .frozen_autonomy_extensions(frozen)
        .approval_handler(io.bridge())
        .task_interaction_delivery(true)
        .build_task_host()
        .await?;
    if command_enabled && state.local.is_some() {
        agent.set_command_runner(Arc::new(local::LocalRunner(state.clone())));
    }
    if let Some(cargo) = cargo {
        agent.set_command_runner(Arc::new(command::CargoRunner {
            root: root.clone(),
            toolchain: cargo,
            state: state.clone(),
        }));
    }

    if let Some(control) = &io.permissions {
        control.install(&agent, bindings)?;
    }
    for (key, value) in context {
        agent.set_context(&key, value)?;
    }
    agent.set_question_handler(Some(io.bridge()));
    if let Some(setup) = explore {
        let agent = Arc::new(agent);
        let (desk, delivery) = setup.connect(agent.clone(), state.clone())?;
        io.investigations = Some(desk.clone());
        let result = match ui {
            Some((input, output)) => {
                io.delivery = Some(Arc::new(delivery));
                crate::tui::run_prepared_shared(agent, config, theme, io, input, output, None).await
            }
            None => {
                CliRepl::with_delivery(agent, delivery)?
                    .with_config(config)
                    .task_observer(state)
                    .run_with_io(io)
                    .await
            }
        };
        // A renderer or transport error still leaves the original host responsible for all workers.
        let unresolved = desk.host.shutdown().await;
        if !unresolved.is_empty() {
            return Err(Box::new(InvestigationRecovery {
                host: desk.host.clone(),
                unresolved,
            }));
        }
        result?;
    } else {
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
    }
    Ok(())
}

/// Live recovery handoff for an embedding application. Keep the owner until cleanup is independently confirmed.
/// Neither the IDs nor an error message can recreate the host in another process.
pub struct InvestigationRecovery {
    pub host: Arc<ai_agents::autonomy::IndependentWorkHost>,
    pub unresolved: Vec<ai_agents::autonomy::WorkId>,
}
impl std::fmt::Display for InvestigationRecovery {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} investigations need recovery; cleanup not confirmed. Do not retry or remove the workspace.",
            self.unresolved.len()
        )
    }
}
impl std::fmt::Debug for InvestigationRecovery {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(self, f)
    }
}
impl std::error::Error for InvestigationRecovery {}

fn workspace_tools(
    state: &Arc<State>,
    grants: &std::collections::BTreeSet<&str>,
) -> Result<ToolRegistry> {
    build_workspace_tools(state, grants, false)
}

// Use the same guarded readers, but never install a command or mutation binding for an investigation.
fn build_workspace_tools(
    state: &Arc<State>,
    grants: &std::collections::BTreeSet<&str>,
    investigation: bool,
) -> Result<ToolRegistry> {
    let guard = WorkspaceGuard::new(state.root.clone(), WorkspaceScope::Root, Vec::new())?;
    let mut base = ToolRegistry::new();
    guard.install(&mut base)?;
    let mut registry = ToolRegistry::new();
    if let Some(data) = state
        .selection
        .as_ref()
        .and_then(|s| s.comparisons.as_ref())
    {
        data.bind(base.file_version_store())?;
        for id in changes::TOOLS {
            if grants.contains(id) {
                registry.register(Arc::new(changes::Inspection {
                    id,
                    state: state.clone(),
                }))?;
            }
        }
    }
    for id in [
        "grep",
        "glob",
        "file_read",
        "file_list",
        "file_edit",
        "file_write",
        "command",
    ] {
        if investigation && (!grants.contains(id) || !explore::reader(id)) {
            continue;
        }
        let inner = match id {
            "file_read" if !investigation => RepositoryImplementation::ForegroundRead(
                base.get(id).ok_or("workspace reader missing")?,
                base.file_version_store(),
            ),
            "file_list" => RepositoryImplementation::List(FileListTool::new()),
            "grep" if grants.contains(id) => {
                RepositoryImplementation::Grep(ai_agents::tools::GrepTool::new())
            }
            "glob" if grants.contains(id) => {
                RepositoryImplementation::Glob(ai_agents::tools::GlobTool::new())
            }
            "grep" | "glob" => continue,
            "command" => RepositoryImplementation::Tool(Arc::new(CommandTool::new(
                registry.command_runner_slot(),
            ))),
            _ => RepositoryImplementation::Tool(base.get(id).ok_or("workspace tool missing")?),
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
