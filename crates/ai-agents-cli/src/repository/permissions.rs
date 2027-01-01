//! A grant belongs to one live repository frontend, never to a saved conversation or a tool name.
use super::*;
use ai_agents::{RuntimeAgent, tool_security::ToolSecurityEngine};
use std::sync::{
    OnceLock,
    atomic::{AtomicBool, Ordering},
};
use uuid::Uuid;

// Policy descriptions are borrowed by Tool. Pin one operator policy for the host lifetime;
// a replacement file requires a fresh host rather than silently changing the effective environment.
#[derive(Default)]
pub(super) struct Binding {
    policy: OnceLock<local::Policy>,
    active: AtomicBool,
    startup: bool,
    directory: Option<fs::File>,
}

impl Binding {
    pub(super) fn new(root: &Path, policy: Option<local::Policy>) -> std::io::Result<Self> {
        let startup = policy.is_some();
        Ok(Self {
            policy: policy.map(OnceLock::from).unwrap_or_default(),
            active: AtomicBool::new(startup),
            startup,
            directory: Some(fs::File::open(root)?),
        })
    }

    // Pin the directory, not its contents: ordinary edits are allowed, substitution at the same path is not.
    pub(super) fn owns(&self, root: &Path) -> bool {
        use std::os::unix::fs::MetadataExt;
        self.directory.as_ref().is_none_or(|pinned| {
            pinned
                .metadata()
                .ok()
                .zip(root.symlink_metadata().ok())
                .is_some_and(|(a, b)| {
                    b.is_dir()
                        && (a.dev(), a.ino()) == (b.dev(), b.ino())
                        && root.canonicalize().is_ok_and(|p| p == root)
                })
        })
    }
    pub(super) fn as_ref(&self) -> Option<&local::Policy> {
        if self.active.load(Ordering::Acquire) {
            self.policy.get()
        } else {
            None
        }
    }
    pub(super) fn is_some(&self) -> bool {
        self.as_ref().is_some()
    }
    pub(super) fn is_none(&self) -> bool {
        !self.is_some()
    }
}

pub(crate) struct Controller {
    pub(super) state: Arc<State>,
    pub(super) initial: ToolSecurityEngine,
    pub(super) cargo: Option<PathBuf>,
    pub(super) yaml: String,
    pub(crate) interactive: bool,
}

impl Controller {
    // The frontend owns the only root input path. Never switch protocols while a task can still use one.
    fn switch(
        &self,
        agent: &RuntimeAgent,
        policy: Option<local::Policy>,
        p: &mut Permissions,
    ) -> anyhow::Result<()> {
        let state = &self.state;
        let on = policy.is_some();
        let owner = p
            .owner
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("unbound session"))?;
        let toolchain = self
            .cargo
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("restricted command binding unavailable"))?;
        let (security, runner): (_, Arc<dyn CommandRunner>) = if let Some(policy) = policy {
            let prepared = declaration(&self.yaml, &state.root, Some(&policy))
                .map_err(|_| anyhow::anyhow!("incompatible local policy"))?;
            let engine = ToolSecurityEngine::try_new(prepared.spec().tool_security.clone())?
                .with_reviewed_workspace_argv();
            if let Some(old) = state.local.policy.get() {
                anyhow::ensure!(
                    old.same_source(&policy),
                    "operator policy changed; restart required"
                );
            } else {
                state
                    .local
                    .policy
                    .set(policy)
                    .map_err(|_| anyhow::anyhow!("concurrent policy change"))?;
            }
            (engine, Arc::new(local::LocalRunner(state.clone())))
        } else {
            (
                self.initial.clone(),
                Arc::new(command::CargoRunner {
                    root: state.root.clone(),
                    toolchain: toolchain.clone(),
                    state: state.clone(),
                }),
            )
        };
        let capture = state.tested.lock().unwrap().check_content;
        let watch = Watch::workspace(&state.root, on, capture)?;
        anyhow::ensure!(
            !on || state
                .local
                .policy
                .get()
                .is_some_and(local::Policy::is_current),
            "operator policy changed"
        );
        owner.3 = agent
            .runtime_control()
            .replace_host_security(owner.3, security)?;
        p.runner = Some(Arc::downgrade(&runner));
        agent.set_command_runner(runner);
        state.local.active.store(on, Ordering::Release);
        *state.watch.lock().unwrap() = Some(watch);
        let mut ledger = state.tested.lock().unwrap();
        ledger.commands.clear();
        ledger.interrupt();
        state.review.lock().unwrap().take();
        Ok(())
    }

    // A downgrade first closes admission. A busy foreground keeps its original verifier until idle.
    pub(crate) fn sync(&self, agent: &RuntimeAgent) -> anyhow::Result<()> {
        let info = agent.session_info();
        let mut p = self.state.permissions.lock().unwrap();
        if !self.state.local.owns(&self.state.root) {
            p.change(Mode::Ask);
            anyhow::bail!("workspace replaced; restart required");
        }
        p.bind((
            info.id,
            info.generation,
            agent.actor_id(),
            agent.runtime_control().version(),
        ));
        if self
            .state
            .local
            .as_ref()
            .is_some_and(|policy| !policy.is_current())
        {
            p.change(Mode::Ask);
        }
        if p.mode != Mode::Full && self.state.local.is_some() && !self.state.local.startup {
            self.switch(agent, None, &mut p)?;
        }
        Ok(())
    }
}

struct Pending {
    code: String,
    mode: Mode,
    policy: Option<local::Policy>,
}

fn challenge() -> String {
    Uuid::new_v4().simple().to_string()[..10].to_owned()
}

impl Controller {
    pub(crate) fn reserved(line: &str) -> bool {
        line.split_whitespace()
            .next()
            .is_some_and(|s| s.eq_ignore_ascii_case("/permissions"))
    }

    pub(crate) fn assessment(&self, id: &str, goal: u64) -> Option<String> {
        let current = self.state.observed().is_some();
        let ledger = self.state.tested.try_lock().ok()?;
        let (run, revision, reason, unmet) = ledger.assessment.as_ref()?;
        if run != id || *revision != goal {
            return None;
        }
        if !current {
            return Some("Workspace evidence unavailable or invalidated".into());
        }
        let (wrote, confirmed) = ledger.changes();
        Some(format!(
            "Workspace assessment: wrote {wrote} | confirmed retained paths {confirmed} | unmet targets {unmet} | reason {reason:?}"
        ))
    }

    pub(crate) fn status(&self) -> String {
        let p = self.state.permissions.lock().unwrap();
        let env = match self.state.local.as_ref() {
            Some(_) if !self.state.local.startup && p.mode != Mode::Full => {
                "Blocked: restricted return pending"
            }
            Some(_) => "Trusted Local",
            None => "Restricted",
        };
        let mode = match p.mode {
            Mode::Ask => "Ask",
            Mode::Remember => "Remember",
            Mode::Full => "FULL ACCESS",
        };
        format!("{env} | {mode} | {} remembered", p.grants.len())
    }

    pub(crate) fn cancel(&self) {
        self.state.permissions.lock().unwrap().pending = None;
    }

    // Only the terminal owner can submit this control. A nonce binds consent to a newly displayed proposal,
    // so read-ahead, pasted task bodies and generic yes/no replies cannot grant standing authority.
    pub(crate) fn command(&self, agent: Option<&RuntimeAgent>, line: &str) -> String {
        match self.apply(agent, line) {
            Ok(Some(message)) => message,
            Ok(None) => self.status(),
            Err(e) => format!("Permissions unchanged or blocked: {e}"),
        }
    }

    fn apply(&self, idle: Option<&RuntimeAgent>, line: &str) -> anyhow::Result<Option<String>> {
        if let Some(agent) = idle {
            self.sync(agent)?;
        }
        let args = line
            .trim()
            .split_once(char::is_whitespace)
            .map_or("", |(_, a)| a.trim());
        let mut p = self.state.permissions.lock().unwrap();
        let pending = p.pending.take();
        match args {
            "" | "list" => {
                let mut listing = String::new();
                for (id, command) in &p.grants {
                    let name = Path::new(&command.argv[0]).file_name().unwrap_or_default();
                    listing.push_str(&format!(
                        "\n{id} {name:?} ({} arguments, cwd {:?})",
                        command.argv.len() - 1,
                        command.cwd
                    ));
                }
                drop(p);
                return Ok(Some(format!(
                    "{} at {:?}{listing}\n/permissions ask | remember | full [POLICY] | revoke ID | clear | cancel",
                    self.status(),
                    self.state.root
                )));
            }
            "paste-rejected" => {
                anyhow::bail!("pasted terminal input discarded; type a control or reply explicitly")
            }
            "ask" => p.change(Mode::Ask),
            "cancel" => (),
            "clear" => {
                let mode = p.mode;
                p.change(mode);
            }
            _ if args.starts_with("revoke ") => {
                let id = Uuid::parse_str(args[7..].trim())?;
                anyhow::ensure!(p.revoke(id), "no such current grant");
            }
            "remember" if p.mode == Mode::Full => p.change(Mode::Remember),
            _ => {
                let agent = idle.ok_or_else(|| {
                    anyhow::anyhow!("wait for an idle conversation before upgrading")
                })?;
                anyhow::ensure!(self.interactive, "interactive terminal required");
                if let Some(answer) = args.strip_prefix("confirm ") {
                    let selected = pending
                        .filter(|c| c.code == answer)
                        .ok_or_else(|| anyhow::anyhow!("expired or incorrect confirmation"))?;
                    if let Some(policy) = selected.policy {
                        self.switch(agent, Some(policy), &mut p)?;
                    }
                    anyhow::ensure!(
                        selected.mode != Mode::Full
                            || self
                                .state
                                .local
                                .as_ref()
                                .is_some_and(local::Policy::is_current),
                        "current operator policy required"
                    );
                    p.change(selected.mode);
                } else {
                    let (mode, policy, warning) = if args == "remember" {
                        (
                            Mode::Remember,
                            None,
                            "Remember only commands you select. Changed project code can run later.",
                        )
                    } else if args == "full" || args.starts_with("full ") {
                        let path = args[4..].trim();
                        let policy = if self.state.local.startup {
                            anyhow::ensure!(
                                path.is_empty(),
                                "use the startup policy; restart to replace it"
                            );
                            None
                        } else {
                            anyhow::ensure!(
                                !path.is_empty() && self.cargo.is_some(),
                                "supply an external policy for a command-enabled workspace"
                            );
                            Some(
                                local::Policy::load(Path::new(path), &self.state.root).map_err(
                                    |_| anyhow::anyhow!("invalid external operator policy"),
                                )?,
                            )
                        };
                        (
                            Mode::Full,
                            policy,
                            "FULL ACCESS: new commands and edits without individual review. Local OS privileges, not isolated. Commands and output may reach the provider.",
                        )
                    } else {
                        anyhow::bail!("use /permissions for options");
                    };
                    let code = challenge();
                    let message = format!(
                        "Workspace {:?}\n{warning}\nType /permissions confirm {code} or /permissions cancel",
                        self.state.root
                    );
                    p.pending = Some(Pending { code, mode, policy });
                    return Ok(Some(message));
                }
            }
        }
        drop(p);
        if let Some(agent) = idle {
            self.sync(agent)?;
        }
        Ok(None)
    }

    pub(crate) fn offer(&self, i: &TaskHostInteraction) -> Option<String> {
        let TaskHostPrompt::Approval {
            trigger, context, ..
        } = &i.prompt
        else {
            return None;
        };
        if !self.interactive
            || i.restoration_review.is_some()
            || trigger["name"] != "command"
            || crate::session::require_complete_approval(
                context,
                trigger,
                &ai_agents::ApprovalResult::approved(),
            )
            .is_err()
        {
            return None;
        }
        let p = self.state.permissions.lock().unwrap();
        let mut review = self.state.review.lock().unwrap();
        let r = review.as_mut()?;
        if p.mode != Mode::Remember
            || r.id != i.request_id
            || p.epoch != r.epoch
            || p.grants.len() >= MAX_GRANTS
        {
            return None;
        }
        Command::exact(&self.state.root, &r.args)?;
        let code = r.challenge.get_or_insert_with(challenge);
        Some(format!(
            "yes = once; no = reject; remember {code} = allow exact command for session, including changed project code.\n"
        ))
    }

    pub(crate) fn select(&self, i: &TaskHostInteraction, text: &str) -> bool {
        let Some(code) = text.trim().strip_prefix("remember ") else {
            return false;
        };
        let p = self.state.permissions.lock().unwrap();
        let mut review = self.state.review.lock().unwrap();
        let Some(r) = review.as_mut() else {
            return false;
        };
        if self.interactive
            && p.mode == Mode::Remember
            && r.epoch == p.epoch
            && r.id == i.request_id
            && r.challenge.as_deref() == Some(code)
            && r.token.is_some()
            && r.token == self.state.current()
        {
            r.remember = true;
            r.challenge = None;
            return true;
        }
        false
    }
}

pub(super) struct Installed {
    tools: Vec<Arc<dyn Tool>>,
    runners: ai_agents::tools::CommandRunnerSlot,
}

impl Installed {
    pub(super) fn capture(registry: &ToolRegistry) -> Self {
        Self {
            tools: ["command", "file_edit", "file_write"]
                .into_iter()
                .filter_map(|id| registry.get(id))
                .collect(),
            runners: registry.command_runner_slot(),
        }
    }
}

impl Controller {
    pub(super) fn install(
        self: &Arc<Self>,
        agent: &RuntimeAgent,
        installed: Installed,
    ) -> ai_agents::Result<()> {
        let control = Arc::downgrade(self);
        self.state.permissions.lock().unwrap().runner =
            Some(Arc::downgrade(&installed.runners.read()));
        agent.install_host_confirmation(move |agent, tool, call, args| {
            let control = control.upgrade()?;
            let state = &control.state;
            let info = agent.session_info();
            let mut p = state.permissions.lock().unwrap();
            if p.owner
                != Some((
                    info.id,
                    info.generation,
                    agent.actor_id(),
                    agent.runtime_control().version(),
                ))
                || !installed
                    .tools
                    .iter()
                    .any(|actual| Arc::ptr_eq(actual, tool))
                || p.runner
                    .as_ref()
                    .and_then(|r| r.upgrade())
                    .is_none_or(|r| !Arc::ptr_eq(&r, &installed.runners.read()))
                || p.delegated.len() >= MAX_GRANTS
                || p.delegated.contains_key(call)
                || (p.mode == Mode::Full && state.local.is_none())
            {
                return None;
            }
            let reason = p.decision(&state.root, tool.id(), args)?;
            let token = state.current()?;
            let epoch = p.epoch;
            p.delegated.insert(
                call.to_owned(),
                Review {
                    id: call.into(),
                    tool: tool.id().into(),
                    args: args.clone(),
                    token: Some(token),
                    epoch,
                    remember: false,
                    challenge: None,
                },
            );
            Some(reason)
        })
    }
}

tokio::task_local! { pub(super) static ENTRY: Review; }

impl State {
    pub(super) fn exact_review(
        &self,
        id: &str,
        args: &Value,
        ctx: &ToolExecutionContext,
    ) -> Option<Review> {
        use ai_agents::tools::ToolApprovalStatus;
        let mut p = self.permissions.lock().unwrap();
        let approval = ctx.approval.as_ref()?;
        let r = match approval.status {
            ToolApprovalStatus::NotRequired if approval.reason.is_some() => {
                p.delegated.remove(&ctx.call_id)?
            }
            ToolApprovalStatus::Approved | ToolApprovalStatus::Modified => {
                self.review.lock().unwrap().take()?
            }
            _ => return None,
        };
        (r.tool == id
            && r.args == *args
            && r.epoch == p.epoch
            && r.token.is_some()
            && r.token == self.current())
        .then_some(r)
    }

    // Hold the same short lock as revocation through the first irreversible operation, never the child wait.
    pub(super) fn enter(
        &self,
        p: &mut Permissions,
        r: &Review,
        ctx: &ToolExecutionContext,
    ) -> bool {
        if r.epoch != p.epoch
            || r.token.is_none()
            || r.token != self.current()
            || ctx.cancellation.is_cancelled()
            || p.owner
                .as_ref()
                .is_some_and(|o| o.3 != ctx.runtime_control_version)
            || (self.local.is_some() && !self.local.startup && p.mode != Mode::Full)
        {
            return false;
        }
        !r.remember || Command::exact(&self.root, &r.args).is_some_and(|c| p.remember(c))
    }

    pub(super) async fn spawn_checked(
        &self,
        req: CommandRequest,
        ctx: ToolExecutionContext,
    ) -> CommandResponse {
        let mut process = ProcessCommandRunner.run_command(req, ctx.clone());
        let mut entered = false;
        std::future::poll_fn(|cx| {
            if entered {
                return process.as_mut().poll(cx);
            }
            let mut p = self.permissions.lock().unwrap();
            if !ENTRY
                .try_with(|r| self.enter(&mut p, r, &ctx))
                .unwrap_or(false)
            {
                return std::task::Poll::Ready(command::unavailable(
                    "Command permission expired before entry",
                ));
            }
            // ProcessCommandRunner spawns synchronously on its first poll, before the first pipe or wait await.
            entered = true;
            process.as_mut().poll(cx)
        })
        .await
    }
}

const MAX_GRANTS: usize = 64;

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    #[default]
    Ask,
    Remember,
    Full,
}

// Environment, tool and runner are fixed for a binding. Rebinding invalidates the whole set.
#[derive(PartialEq, Eq)]
struct Command {
    argv: Vec<String>,
    cwd: PathBuf,
}

impl Command {
    fn exact(root: &Path, args: &Value) -> Option<Self> {
        if args.get("command").is_some() || args.get("env").is_some() {
            return None;
        }
        let argv: Vec<String> = serde_json::from_value(args.get("argv")?.clone()).ok()?;
        let cwd = PathBuf::from(args.get("cwd")?.as_str()?);
        if argv.first().is_none_or(String::is_empty)
            || argv.iter().any(|v| v.contains('\0'))
            || !cwd.starts_with(root)
            || !cwd.is_dir()
            || cwd.canonicalize().ok()? != cwd
        {
            return None;
        }
        Some(Self { argv, cwd })
    }
}

#[derive(Default)]
pub(super) struct Permissions {
    owner: Option<(Uuid, u64, Option<String>, u64)>,
    mode: Mode,
    grants: BTreeMap<Uuid, Command>,
    // An old decision stays invalid even if the operator immediately selects the same mode again.
    pub(super) epoch: Uuid,
    pub(super) delegated: BTreeMap<String, Review>,
    runner: Option<std::sync::Weak<dyn CommandRunner>>,
    pending: Option<Pending>,
}

impl Permissions {
    fn bind(&mut self, owner: (Uuid, u64, Option<String>, u64)) -> bool {
        if self.owner.as_ref() == Some(&owner) {
            return false;
        }
        self.change(Mode::Ask);
        self.owner = Some(owner);
        true
    }

    fn change(&mut self, mode: Mode) {
        self.epoch = Uuid::new_v4();
        self.pending = None;
        self.delegated.clear();
        self.grants.clear();
        self.mode = mode;
    }

    fn revoke(&mut self, id: Uuid) -> bool {
        if self.grants.remove(&id).is_none() {
            return false;
        }
        self.epoch = Uuid::new_v4();
        true
    }

    fn remember(&mut self, command: Command) -> bool {
        if self.mode != Mode::Remember || self.owner.is_none() {
            return false;
        }
        if self.grants.values().any(|v| v == &command) {
            return true;
        }
        if self.grants.len() == MAX_GRANTS {
            return false;
        }
        self.grants.insert(Uuid::new_v4(), command);
        true
    }

    fn decision(&self, root: &Path, tool: &str, args: &Value) -> Option<&'static str> {
        self.owner.as_ref()?;
        match (self.mode, tool) {
            (Mode::Full, "command" | "file_edit" | "file_write") => Some("full_access"),
            (Mode::Remember, "command") => {
                let key = Command::exact(root, args)?;
                self.grants
                    .values()
                    .any(|v| v == &key)
                    .then_some("remembered_command")
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    // Exercise the real pause, controller reply, second dispatch and revocation without spawning a subprocess.
    #[tokio::test]
    async fn permission_remember_resume_and_revoke() -> Result<()> {
        use ai_agents::autonomy::{TaskResumeInput, TaskRunStatus};
        use ai_agents::llm::{FinishReason, LLMResponse};
        use ai_agents_llm::mock::MockLLMProvider;
        struct Recorder(Arc<State>, Mutex<Vec<Option<String>>>);
        #[async_trait]
        impl CommandRunner for Recorder {
            async fn run_command(
                &self,
                request: CommandRequest,
                ctx: ToolExecutionContext,
            ) -> CommandResponse {
                assert_eq!(request.argv, ["check", "one"]);
                let mut p = self.0.permissions.lock().unwrap();
                assert!(ENTRY.with(|review| self.0.enter(&mut p, review, &ctx)));
                self.1
                    .lock()
                    .unwrap()
                    .push(ctx.approval.and_then(|r| r.reason));
                CommandResponse {
                    success: true,
                    exit_code: Some(0),
                    termination: "exited".into(),
                    execution_state: ai_agents::tools::CommandExecutionState::Finished,
                    ..Default::default()
                }
            }
        }
        let dir = tempfile::tempdir()?;
        let root = dir.path().join("work");
        fs::create_dir(&root)?;
        let path = dir.path().join("policy");
        fs::write(&path, "{}")?;
        let local = Binding::new(&root, Some(local::Policy::load(&path, &root)?))?;
        let yaml = r#"name: GrantTest
system_prompt: Inspect.
llm: {provider: openai, model: fixture}
tools: [command]
context: {workspace_root: {type: runtime, required: true}}
tool_security: {enabled: true, fail_closed: true}
autonomy: {enabled: true, completion: {response_not_empty: true}, hitl: {on_approval_required: pause_run, on_user_question: pause_run}}
states: {initial: work, states: {work: {}}}
"#;
        let prepared = declaration(yaml, &root, local.as_ref())?;
        let security = ToolSecurityEngine::try_new(prepared.spec().tool_security.clone())?
            .with_reviewed_workspace_argv();
        let state = Arc::new(State {
            root: root.clone(),
            local,
            permissions: Default::default(),
            selection: None,
            watch: Default::default(),
            review: Default::default(),
            results: None,
            tested: Default::default(),
            awaiting_validation: Default::default(),
        });
        let host = Arc::new(Controller {
            state: state.clone(),
            initial: security.clone(),
            cargo: None,
            yaml: yaml.into(),
            interactive: true,
        });
        let registry = workspace_tools(&state, &Default::default())?;
        let installed = Installed::capture(&registry);
        let mut model = MockLLMProvider::new("fixture");
        for id in ["first", "second", "third"] {
            let call =
                json!({"id":id,"name":"command","arguments":{"argv":["check","one"],"cwd":root}});
            model.add_response(
                LLMResponse::new("", FinishReason::ToolCall)
                    .with_tool_calls(vec![serde_json::from_value(call)?])?,
            );
            model.add_response(LLMResponse::new("Checked.", FinishReason::Stop));
        }
        let agent = AgentBuilder::from_prepared_spec(prepared)
            .tools(registry)
            .llm(Arc::new(model))
            .hooks(state.clone())
            .auto_configure_features()?
            .tool_security(security)
            .approval_handler(crate::CliApprovalHandler::from_metadata(None))
            .task_interaction_delivery(true)
            .build_task_host()
            .await?;
        let recorder = Arc::new(Recorder(state.clone(), Mutex::default()));
        agent.set_command_runner(recorder.clone());
        host.install(&agent, installed)?;
        host.sync(&agent)?;
        state.permissions.lock().unwrap().change(Mode::Remember);
        let runner = agent.task_runner()?;
        for index in 0..3 {
            state.starting_input("Check.")?;
            let run = runner.run("Check.", None).await?.run;
            if index == 1 {
                assert_eq!(run.status, TaskRunStatus::Completed);
                let id = *state
                    .permissions
                    .lock()
                    .unwrap()
                    .grants
                    .keys()
                    .next()
                    .unwrap();
                assert!(
                    host.command(Some(&agent), &format!("/permissions revoke {id}"))
                        .contains("0 remembered")
                );
                continue;
            }
            let id = &run.key.run_id;
            let review = runner
                .task_interaction(id, run.revision)
                .await?
                .expect("individual review");
            state.presenting(&review);
            let offer = host.offer(&review).expect("exact argv");
            assert!(!host.select(&review, "remember stale"));
            let result = if index == 0 {
                let code = offer
                    .split("remember ")
                    .nth(1)
                    .unwrap()
                    .split_whitespace()
                    .next()
                    .unwrap();
                assert!(host.select(&review, &format!("remember {code}")));
                ai_agents::ApprovalResult::approved()
            } else {
                ai_agents::ApprovalResult::rejected(None)
            };
            let reply = runner
                .resume(
                    id,
                    run.revision,
                    TaskResumeInput::Approval {
                        request_id: review.request_id,
                        result,
                    },
                )
                .await?;
            if index == 0 {
                assert_eq!(reply.run.status, TaskRunStatus::Completed);
                fs::write(root.join("input"), "new source")?;
            }
        }
        assert_eq!(
            *recorder.1.lock().unwrap(),
            [None, Some("remembered_command".into())]
        );
        // Restore the same operator and path: the saved session still cannot supply live grants.
        let snapshot = agent.save_state().await?;
        let command = json!({"argv":["check","one"],"cwd":root});
        assert!(
            state
                .permissions
                .lock()
                .unwrap()
                .remember(Command::exact(&root, &command).unwrap())
        );
        agent.restore_state(snapshot).await?;
        host.sync(&agent)?;
        assert_eq!(host.status(), "Trusted Local | Ask | 0 remembered");
        state.permissions.lock().unwrap().change(Mode::Full);
        agent.reset().await?;
        host.sync(&agent)?;
        assert_eq!(host.status(), "Trusted Local | Ask | 0 remembered");
        state.permissions.lock().unwrap().change(Mode::Full);
        agent.set_actor_id("another-operator")?;
        host.sync(&agent)?;
        assert_eq!(host.status(), "Trusted Local | Ask | 0 remembered");

        // A fresh read worker shares locks and budget, not the foreground's local command capability.
        use ai_agents::autonomy::IndependentWorkHost;
        use ai_agents::llm::{SharedBudget, SharedBudgetLimits};
        state.permissions.lock().unwrap().change(Mode::Full);
        let jobs = IndependentWorkHost::new(
            Arc::new(agent),
            SharedBudget::new(SharedBudgetLimits::default())?,
            1,
            2,
        )?;
        let reader = Investigation::prepare(
            &jobs,
            &yaml.replace("tools: [command]", "tools: [file_read]"),
            &root,
            vec!["input".into()],
            Arc::new(MockLLMProvider::new("unused")),
        )
        .await?;
        for name in ["file_edit", "file_write", "command"] {
            assert!(reader.lookup("forbidden", name, command.clone()).is_err());
        }
        let id = reader.lookup(
            "authorized",
            "file_read",
            json!({"path":root.join("input")}),
        )?;
        let done = jobs.wait(id).await?;
        assert_eq!(reader.evidence(done)?.reads.len(), 1);
        assert_eq!(jobs.budget().snapshot().command_calls, 0);
        assert_eq!(host.status(), "Trusted Local | FULL ACCESS | 0 remembered");
        assert!(jobs.shutdown().await.is_empty());
        Ok(())
    }

    #[test]
    fn permission_revoke_after_review_denies_the_unstarted_operation() {
        use ai_agents::tools::{ToolApprovalRecord, ToolApprovalStatus};
        let dir = tempfile::tempdir().unwrap();
        let s = State {
            root: dir.path().into(),
            local: Default::default(),
            permissions: Default::default(),
            selection: None,
            watch: Default::default(),
            review: Default::default(),
            results: None,
            tested: Default::default(),
            awaiting_validation: Default::default(),
        };
        let version = s.refresh().unwrap();
        let mut ctx = ToolExecutionContext::test("command");
        ctx.approval = Some(ToolApprovalRecord {
            status: ToolApprovalStatus::NotRequired,
            reason: Some("remembered_command".into()),
            modified_arguments: None,
        });
        let args = json!({"argv":["check"],"cwd":s.root});
        let mut p = s.permissions.lock().unwrap();
        p.bind((Uuid::new_v4(), 0, None, ctx.runtime_control_version));
        p.change(Mode::Remember);
        assert!(p.remember(Command::exact(&s.root, &args).unwrap()));
        let epoch = p.epoch;
        let grant = *p.grants.keys().next().unwrap();
        p.delegated.insert(
            ctx.call_id.clone(),
            Review {
                id: ctx.call_id.clone(),
                tool: "command".into(),
                args: args.clone(),
                token: Some(version),
                epoch,
                remember: false,
                challenge: None,
            },
        );
        drop(p);
        let review = s.exact_review("command", &args, &ctx).unwrap();
        assert!(s.exact_review("command", &args, &ctx).is_none());
        let mut p = s.permissions.lock().unwrap();
        assert!(s.enter(&mut p, &review, &ctx));
        assert!(p.revoke(grant));
        assert!(!s.enter(&mut p, &review, &ctx));
        assert!(p.remember(Command::exact(&s.root, &args).unwrap()));
        assert!(!s.enter(&mut p, &review, &ctx));
    }

    // Stop after review consumption but before polling the real runner, then compare a fresh call.
    #[tokio::test]
    #[ignore = "runs an explicitly authorized local process in a disposable workspace"]
    async fn permission_downgrade_before_spawn_blocks_old_call() -> Result<()> {
        use ai_agents::tools::{CommandExecutionState, ToolApprovalRecord, ToolApprovalStatus};
        let dir = tempfile::tempdir()?;
        let root = dir.path().join("work");
        fs::create_dir(&root)?;
        let policy = dir.path().join("policy");
        fs::write(&policy, "{}")?;
        let local = Binding::new(&root, Some(local::Policy::load(&policy, &root)?))?;
        let state = Arc::new(State {
            root,
            local,
            permissions: Default::default(),
            selection: None,
            watch: Default::default(),
            review: Default::default(),
            results: None,
            tested: Default::default(),
            awaiting_validation: Default::default(),
        });
        let marker = dir.path().join("spawned");
        let args = json!({"argv":["/usr/bin/touch",marker],"cwd":state.root});
        let runner = local::LocalRunner(state.clone());
        for stale in [true, false] {
            let mut ctx = ToolExecutionContext::test("command");
            ctx.approval = Some(ToolApprovalRecord {
                status: ToolApprovalStatus::NotRequired,
                reason: Some("full_access".into()),
                modified_arguments: None,
            });
            let token = state.refresh()?;
            {
                let mut p = state.permissions.lock().unwrap();
                p.bind((Uuid::new_v4(), 0, None, ctx.runtime_control_version));
                p.change(Mode::Full);
                let epoch = p.epoch;
                p.delegated.insert(
                    ctx.call_id.clone(),
                    Review {
                        id: ctx.call_id.clone(),
                        tool: "command".into(),
                        args: args.clone(),
                        token: Some(token),
                        epoch,
                        remember: false,
                        challenge: None,
                    },
                );
            }
            let entry = state.exact_review("command", &args, &ctx).unwrap();
            let request = serde_json::from_value(args.clone())?;
            let work = ENTRY.scope(entry, runner.run_command(request, ctx));
            if stale {
                state.permissions.lock().unwrap().change(Mode::Ask);
            }
            let response = work.await;
            assert_eq!(marker.exists(), !stale);
            assert_eq!(
                response.execution_state,
                if stale {
                    CommandExecutionState::NotStarted
                } else {
                    CommandExecutionState::Finished
                }
            );
        }
        Ok(())
    }

    #[test]
    fn permission_policy_is_pinned_and_inactive_after_downgrade() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("work");
        fs::create_dir(&root).unwrap();
        let path = dir.path().join("operator");
        fs::write(&path, "{}").unwrap();
        let binding =
            Binding::new(&root, Some(local::Policy::load(&path, &root).unwrap())).unwrap();
        assert!(binding.owns(&root));
        fs::rename(&root, dir.path().join("previous")).unwrap();
        fs::create_dir(&root).unwrap();
        assert!(!binding.owns(&root));
        assert!(binding.as_ref().unwrap().is_current());
        fs::rename(&path, dir.path().join("old")).unwrap();
        fs::write(&path, "{}").unwrap();
        let next = local::Policy::load(&path, &root).unwrap();
        assert!(!binding.as_ref().unwrap().same_source(&next));
        assert!(!binding.as_ref().unwrap().is_current());
        binding.active.store(false, Ordering::Release);
        assert!(binding.is_none());
    }
    use super::*;

    #[test]
    fn permission_key_is_not_a_display_string_or_a_source_version() {
        let folder = tempfile::tempdir().unwrap();
        let root = folder.path();
        let sub = root.join("src");
        fs::create_dir(&sub).unwrap();
        let a = json!({"argv":["check", "a b"], "cwd":root});
        let b = json!({"argv":["check", "a", "b"], "cwd":root});
        let mut p = Permissions::default();
        let owner = (Uuid::new_v4(), 1, None, 1);
        p.bind(owner.clone());
        assert!(!p.remember(Command::exact(root, &a).unwrap()));
        p.change(Mode::Remember);
        assert!(p.remember(Command::exact(root, &a).unwrap()));
        fs::write(sub.join("input"), "changed").unwrap();
        assert!(p.decision(root, "command", &a).is_some());
        assert!(p.decision(root, "file_edit", &a).is_none());
        for other in [
            b.clone(),
            json!({"argv":a["argv"],"cwd":sub}),
            json!({"argv":a["argv"],"cwd":root,"env":{}}),
            json!({"command":"check a b","cwd":root}),
        ] {
            assert!(p.decision(root, "command", &other).is_none());
        }
        let id = *p.grants.keys().next().unwrap();
        assert!(p.remember(Command::exact(root, &b).unwrap()));
        let epoch = p.epoch;
        assert!(p.revoke(id));
        assert_ne!(epoch, p.epoch);
        assert!(p.decision(root, "command", &a).is_none());
        assert!(p.decision(root, "command", &b).is_some());
        p.change(Mode::Full);
        assert!(p.decision(root, "file_write", &a).is_some());
        assert!(p.decision(root, "ask_user", &a).is_none());
        p.bind((owner.0, 2, None, 1));
        assert_eq!(p.mode, Mode::Ask);
        p.change(Mode::Remember);
        assert!(p.grants.is_empty());
    }
}
