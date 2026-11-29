//! Selected-workspace session with one-shot task selection. Only the host binds executable authority.
use super::*;
use ai_agents_cli::TaskInput;
use clap::Parser;
use serde_json::Value;

const DEFAULT_AGENT: &str = include_str!("../../../yaml/code-agent/interactive.yaml");

#[derive(Parser)]
#[command(name = "code-agent-setup session")]
struct Options {
    /// Absolute workspace containing all selected sources.
    workspace: PathBuf,
    /// Select an existing readable path relative to the workspace.
    #[arg(long)]
    read: Vec<PathBuf>,
    /// Also share directory listings, filenames and search matches under the workspace root.
    #[arg(long)]
    allow_discovery: bool,
    /// Select an existing readable and editable path relative to the workspace.
    #[arg(long, requires = "checker")]
    write: Vec<PathBuf>,
    /// Trusted executable outside the workspace. Receives ROOT followed by read then write paths.
    #[arg(long, requires = "write")]
    checker: Option<PathBuf>,
    /// Workspace-relative Markdown document explicitly authorized for the planning recipe.
    #[arg(long)]
    plan_file: Option<PathBuf>,
    /// Exact Markdown checklist item independently certified by a passing trusted checker (repeatable).
    #[arg(long, requires = "plan_file")]
    checker_covers: Vec<String>,
    /// Protect an additional checker input from plan or source writes.
    #[arg(long, requires = "plan_file")]
    protect: Vec<PathBuf>,
    /// Load the session declaration once. Relative source paths still use WORKSPACE.
    #[arg(long)]
    agent: Option<PathBuf>,
    /// Bind a cooperative checker revision only when the caller prevents all external writes.
    #[arg(long, requires = "checker")]
    assume_exclusive_workspace: bool,
    /// Resolve effective configuration without constructing an LLM or executing the checker.
    #[arg(long)]
    check: bool,
    /// Authorize sharing the selected source files with the configured provider.
    #[arg(long)]
    share_source: bool,
    /// Trust the supplied checker and its dependencies.
    #[arg(long)]
    trust_checker: bool,
    /// Authorize sending eligible failed-check output to the configured provider.
    #[arg(long)]
    share_checker_output: bool,
}

#[derive(Clone)]
pub(super) struct SessionConfig {
    pub(super) plan: Option<Arc<PlanDocument>>,
    pub(super) yaml_dir: Option<PathBuf>,
    writable: Vec<String>,
    inspect_tools: Vec<String>,
    feedback: bool,
}

impl SessionConfig {
    pub(super) fn route(&self, repl: CliRepl) -> CliRepl {
        if let Some(plan) = &self.plan {
            let plan = plan.clone();
            let reads = self.inspect_tools.clone();
            return repl.hint("Discuss freely; /draft REQUEST, /save ID, /review, /implement ID, /reject, /quit.")
                .with_task_input(reads.clone(),move |line| plan.select(line,&reads));
        }
        let mut next_edit = false;
        let config = self.clone();
        repl.hint(
            "Type a question to inspect. Use /edit to select one repair objective, /quit to exit.",
        )
        .with_task_input(self.inspect_tools.clone(), move |input| {
            config.select(input, &mut next_edit)
        })
    }

    fn select(&self, input: &str, next_edit: &mut bool) -> TaskInput {
        let editable = !self.writable.is_empty();
        if input == "/edit" {
            *next_edit = editable;
            return TaskInput::Notice(
                if editable {
                    "Next objective: edit (individual approvals required)."
                } else {
                    "Read-only session."
                }
                .into(),
            );
        }
        let (profile, objective) = if let Some(rest) = input.strip_prefix("/task run --profile ") {
            match rest.split_once(' ') {
                Some(pair) => pair,
                None => return TaskInput::Notice("Expected PROFILE OBJECTIVE.".into()),
            }
        } else if let Some(rest) = input.strip_prefix("/task run ") {
            ("inspect", rest)
        } else if matches!(input, "/quit" | "/exit" | "/help" | "?" | "/task list")
            || input.starts_with("/task show ")
        {
            return TaskInput::Builtin;
        } else if input.starts_with('/') {
            return TaskInput::Notice("Unknown session command. Use /edit or /quit.".into());
        } else {
            (if *next_edit { "edit" } else { "inspect" }, input)
        };
        *next_edit = false;
        let scope = match profile {
            "inspect" => self.inspect_tools.clone(),
            "edit" if editable => {
                let mut scope = self.inspect_tools.clone();
                scope.extend(["file_edit".into(), "command".into()]);
                scope
            }
            _ => return TaskInput::Notice("Profile unavailable in this session.".into()),
        };

        TaskInput::Run {
            profile: profile.into(),
            objective: objective.into(),
            tool_scope: scope,
        }
    }
}

// External declarations can configure behavior only on the host's supported surface.
// Reject unsupported I/O and authority-bearing fields before constructing providers or features.
fn fields(value: &Value, path: &str, supported: &[&str]) -> Result<()> {
    let map = value
        .as_object()
        .ok_or_else(|| format!("{path}: expected mapping"))?;
    for key in map.keys() {
        if !supported.contains(&key.as_str()) {
            return Err(format!("{path}.{key}: unsupported by selected-workspace session").into());
        }
    }
    Ok(())
}

fn inspect_declaration(raw: &Value) -> Result<()> {
    fields(
        raw,
        "agent",
        &[
            "name",
            "version",
            "description",
            "system_prompt",
            "llm",
            "tools",
            "autonomy",
            "tool_security",
            "observability",
            "max_iterations",
            "max_context_tokens",
        ],
    )?;
    if let Some(telemetry) = raw.get("observability") {
        fields(telemetry, "observability", &["enabled"])?;
    }
    fields(
        &raw["llm"],
        "llm",
        &[
            "provider",
            "model",
            "max_tokens",
            "reasoning_effort",
            "temperature",
            "tool_choice",
            "protocol",
            "timeout_seconds",
            "top_p",
        ],
    )?;
    let tools = raw["tools"]
        .as_array()
        .ok_or("tools must declare selected file tools")?;
    if !tools.contains(&json!("file_read"))
        || tools.iter().any(|v| {
            !matches!(
                v.as_str(),
                Some("file_read" | "file_edit" | "glob" | "grep" | "file_list")
            )
        })
    {
        return Err("tools must grant file_read and optionally file_edit".into());
    }
    let a = &raw["autonomy"];
    fields(
        a,
        "autonomy",
        &[
            "enabled",
            "default_profile",
            "hitl",
            "profiles",
            "max_turns",
            "max_llm_calls",
            "max_tool_calls",
            "max_command_calls",
            "max_wall_time_seconds",
            "max_active_time_seconds",
            "max_cost_usd",
        ],
    )?;
    if a["enabled"] != true
        || a["default_profile"] != "inspect"
        || a["hitl"] != json!({"on_approval_required":"pause_run","on_user_question":"pause_run"})
    {
        return Err(
            "autonomy requires inspect by default and retained approvals and questions".into(),
        );
    }
    let profiles = &a["profiles"];
    fields(profiles, "autonomy.profiles", &["inspect", "draft", "edit"])?;
    if let Some(draft) = profiles.get("draft") {
        fields(
            draft,
            "profiles.draft",
            &["objective_template", "completion"],
        )?;
        if draft["completion"] != json!({"response_not_empty": true}) {
            return Err("draft profile requires a document response".into());
        }
    }
    if profiles["inspect"] != json!({"completion":{"response_not_empty":true}}) {
        return Err("inspect requires a nonempty response without validation".into());
    }
    let edit = &profiles["edit"];
    fields(
        edit,
        "profiles.edit",
        &["validation", "completion", "premature_finish"],
    )?;
    fields(&edit["validation"], "edit.validation", &["checks"])?;
    let checks = edit["validation"]["checks"]
        .as_array()
        .ok_or("missing acceptance check")?;
    let [check] = checks.as_slice() else {
        return Err("expected one acceptance check".into());
    };
    fields(
        check,
        "acceptance",
        &["id", "adapter", "required", "schedule", "config"],
    )?;
    fields(
        &check["config"],
        "acceptance.config",
        &["host_binding", "expected_exit"],
    )?;
    if check["id"] != "acceptance"
        || check["adapter"] != "builtin.command"
        || check.get("required").is_some_and(|v| v != true)
        || check["schedule"] != "completion"
        || check["config"]["host_binding"] != "workspace-checker"
        || check["config"].get("expected_exit").is_some_and(|v| v != 0)
        || edit["completion"] != json!({"validator_passed":"acceptance"})
    {
        return Err("edit requires the host-bound passing acceptance check".into());
    }
    let finish = &edit["premature_finish"];
    if finish["action"] != "ask_user" || finish["on_unavailable"] != "stop" {
        return Err("edit requires ask_user with stop on unavailable".into());
    }
    Ok(())
}

// An explicit file allowlist can narrow only files already selected by the operator.
fn narrow(root: &Path, selected: &[String], policy: &Value, field: &str) -> Result<Vec<String>> {
    let mut paths = match policy.get(field) {
        Some(allowed) => allowed
            .as_array()
            .ok_or("expected an array of relative files")?
            .iter()
            .map(|v| {
                let path = selected_file(root, Path::new(v.as_str().ok_or("expected path")?))?;
                let word = command_word(&path)?;
                if !selected.contains(&word) {
                    return Err("path outside operator selection".into());
                }
                Ok(word)
            })
            .collect::<Result<Vec<_>>>()?,
        None => selected.to_vec(),
    };
    if let Some(blocked) = policy.get("blocked_paths") {
        for v in blocked
            .as_array()
            .ok_or("expected an array of blocked paths")?
        {
            let denied =
                protected_path(root, Path::new(v.as_str().ok_or("expected blocked path")?))?;
            paths.retain(|p| !Path::new(p).starts_with(&denied));
        }
    }
    Ok(paths)
}

fn configure(options: &Options) -> Result<WorkspaceSetup> {
    let yaml = match &options.agent {
        Some(path) => fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?,
        None => DEFAULT_AGENT.into(),
    };
    let raw: Value = serde_yaml::from_str(&yaml)?;
    inspect_declaration(&raw)?;
    let (mut spec, iterations) = PreparedAgentSpec::from_yaml_strict(&yaml)?.into_parts();
    spec.validate()?;
    let model = spec
        .llm
        .as_config()
        .ok_or("expected direct llm configuration")?;
    if let Some(choice) = &model.tool_choice {
        let provider = ai_agents::ProviderType::from_str(&model.provider)?;
        provider.validate_declared_tool_choice(
            &model.model,
            &model.to_provider_config(provider),
            model.function_calling,
            choice,
        )?;
    }
    let mut sources = options.read.clone();
    sources.extend_from_slice(&options.write);
    let mut setup = prepare_workspace(
        &options.workspace,
        &sources,
        &[],
        options.checker.as_deref(),
        &model.provider,
        &model.model,
        None,
    )?;
    if options.allow_discovery {
        setup.enable_discovery()?;
    } else if let Some(tools) = &mut spec.tools {
        tools.retain(|t| matches!(t.name(), "file_edit" | "file_read"));
    }
    let selected = setup
        .sources
        .iter()
        .map(|p| command_word(p))
        .collect::<Result<Vec<_>>>()?;
    let writable = &selected[options.read.len()..];
    let policies = &raw["tool_security"]["tools"];
    let security = &raw["tool_security"];
    fields(
        security,
        "tool_security",
        &["enabled", "fail_closed", "tools"],
    )?;
    if security["enabled"] != true || security["fail_closed"] != true {
        return Err("session requires enabled, fail-closed tool security".into());
    }
    if security.get("tools").is_some() {
        fields(
            policies,
            "tool_security.tools",
            &["file_read", "file_edit", "command"],
        )?;
        for (id, field) in [("file_read", "read_paths"), ("file_edit", "write_paths")] {
            if let Some(policy) = policies.get(id) {
                fields(policy, id, &[field, "blocked_paths"])?;
            }
        }
    }
    if let Some(command) = policies.get("command") {
        fields(command, "command", &["timeout_ms"])?;
        let timeout = command["timeout_ms"]
            .as_u64()
            .filter(|v| *v > 0 && *v <= ai_agents::MAX_TOOL_TIMEOUT_MS)
            .ok_or("expected positive checker timeout_ms within the tool timeout limit")?;
        if setup.checker.is_some() {
            setup.set_checker_timeout_ms(timeout)?;
        }
    }
    let reads = narrow(&setup.root, &selected, &policies["file_read"], "read_paths")?;
    let mut writes = narrow(&setup.root, writable, &policies["file_edit"], "write_paths")?;
    if !raw["tools"]
        .as_array()
        .unwrap()
        .contains(&json!("file_edit"))
    {
        writes.clear();
    }
    if reads.is_empty() || writes.iter().any(|p| !reads.contains(p)) {
        return Err("expected readable sources including every writable file".into());
    }
    spec.context = std::mem::take(&mut setup.spec.context);
    for (key, paths) in [("source_files", &reads), ("writable_files", &writes)] {
        spec.context.insert(
            key.into(),
            serde_json::from_value(
                json!({"type":"runtime","required":true,"default":serde_json::to_string(paths)?}),
            )?,
        );
    }
    spec.hitl = Some(Default::default());
    spec.tool_security = std::mem::take(&mut setup.spec.tool_security);
    spec.tool_security
        .tools
        .get_mut("file_read")
        .unwrap()
        .read_paths = reads.clone();
    if writes.is_empty() {
        spec.tools
            .as_mut()
            .unwrap()
            .retain(|t| t.name() != "file_edit");
        spec.autonomy.profiles.remove("edit");
        setup.checker = None;
    } else {
        let policy = spec.tool_security.tools.get_mut("file_edit").unwrap();
        policy.write_paths = writes.clone();
        policy.read_paths = reads;
        let checker = setup
            .checker
            .as_ref()
            .ok_or("editing needs a bound workspace checker")?;
        let check = spec
            .autonomy
            .profiles
            .get_mut("edit")
            .and_then(|p| p.validation.as_mut())
            .and_then(|v| v.checks.as_mut())
            .and_then(|checks| checks.iter_mut().find(|c| c.id == "acceptance"))
            .ok_or("missing edit acceptance check")?;
        check.config = Some(checker.validation_config(&setup.root));
    }
    spec.observability.export.write_report = false;
    spec.validate()?;
    if options.assume_exclusive_workspace {
        setup.assume_exclusive_workspace()?;
    }
    let planned = spec.autonomy.profiles.contains_key("draft");
    if planned != options.plan_file.is_some() || (planned && writes.is_empty()) {
        return Err("planned implementation needs a draft profile, --plan-file, writable sources and a checker together".into());
    }
    let plan = if let Some(path) = &options.plan_file {
        let protected = options
            .protect
            .iter()
            .map(|p| protected_path(&setup.root, p))
            .collect::<Result<Vec<_>>>()?;
        if writes
            .iter()
            .any(|w| protected.iter().any(|p| Path::new(w).starts_with(p)))
        {
            return Err("implementation write overlaps a protected checker input".into());
        }
        let mut plan = PlanDocument::bind(
            &setup.root,
            path,
            &setup.sources,
            &protected,
            options.agent.as_deref(),
        )?;
        if setup.guard.is_none() {
            setup.guard = Some(WorkspaceGuard::new(
                setup.root.clone(),
                WorkspaceScope::Selected(setup.sources.clone()),
                vec![],
            )?);
        }
        if setup.cooperative_revision {
            plan.workspace = setup.guard.clone();
        }
        plan.coverage = options.checker_covers.clone();
        Some(Arc::new(plan))
    } else {
        None
    };
    setup.session = Some(SessionConfig {
        plan,
        yaml_dir: options
            .agent
            .as_deref()
            .and_then(Path::parent)
            .map(Path::to_path_buf),
        writable: writes,
        inspect_tools: spec
            .tools
            .iter()
            .flatten()
            .map(|t| t.name())
            .filter(|id| *id != "file_edit")
            .map(str::to_owned)
            .collect(),
        feedback: spec
            .autonomy
            .profiles
            .get("edit")
            .and_then(|p| p.premature_finish.as_ref())
            .and_then(|p| p.validation_feedback.as_ref())
            .is_some_and(|f| f.enabled),
    });
    setup.spec = spec;
    setup.task_iteration_policy = iterations;
    let extensions = setup.extensions()?.freeze();
    let capabilities = ai_agents::autonomy::ValidationCapabilities {
        tools: setup
            .spec
            .tools
            .iter()
            .flatten()
            .map(|t| t.name().to_owned())
            .collect(),
        judge: false,
        planner: false,
        host_revisions: setup.cooperative_revision,
    };
    for name in setup.spec.autonomy.profiles.keys() {
        let profile = ai_agents::autonomy::resolve_profile(
            &setup.spec.autonomy,
            ai_agents::autonomy::AutonomyScope::Task,
            Some(name),
            None,
            None,
            Some("configuration check"),
            &Default::default(),
        )?;
        extensions.bind(&profile.settings, &capabilities)?;
    }
    Ok(setup)
}

pub fn start(args: &[String]) -> Result<()> {
    let options =
        Options::parse_from(std::iter::once("session").chain(args.iter().map(String::as_str)));
    let setup = configure(&options)?;
    let session = setup.session.as_ref().unwrap();
    let llm = setup.spec.llm.as_config().unwrap();
    println!(
        "Session provider/model: {}/{}. Readable files: {:?}. Writable: {:?}. Feedback sharing: {}. Checker timeout (ms): {:?}. Output tokens: {:?}.",
        llm.provider,
        llm.model,
        setup.spec.tool_security.tools["file_read"].read_paths,
        session.writable,
        session.feedback,
        setup.checker_timeout_ms(),
        setup.max_output_tokens()
    );
    println!(
        "Inspection tools: {:?}. Workspace-wide discovery: {}.",
        session.inspect_tools, options.allow_discovery
    );
    if let Some(plan) = &session.plan {
        println!(
            "Authorized plan document (draft and approved contents shared with the provider): {:?}.",
            plan.path()
        );
    }
    if options.check {
        let _builder = setup
            .builder()?
            .auto_configure_features()?
            .autonomy_extensions(setup.extensions()?);
        println!("Configuration ready. Edits and checker runs require individual approval.");
        return Ok(());
    }
    if !options.share_source
        || (setup.checker.is_some() && !options.trust_checker)
        || (session.feedback && !options.share_checker_output)
    {
        return Err("live session needs --share-source, --trust-checker for editing, and --share-checker-output for enabled feedback".into());
    }
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?
        .block_on(run(setup))
}

#[cfg(all(test, target_os = "linux"))]
pub(super) fn test_setup(args: &[String]) -> WorkspaceSetup {
    configure(&Options::try_parse_from(args).unwrap()).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_only_rejects_both_edit_entries() {
        let config = SessionConfig {
            plan: None,
            writable: vec![],
            inspect_tools: vec!["file_read".into()],
            feedback: false,
            yaml_dir: None,
        };
        let mut next_edit = false;
        for input in ["/edit", "/task run --profile edit Repair it"] {
            assert!(matches!(
                config.select(input, &mut next_edit),
                TaskInput::Notice(_)
            ));
            assert!(!next_edit);
        }
        assert!(
            matches!(config.select("Look again",&mut next_edit),TaskInput::Run {profile,tool_scope,..} if profile=="inspect" && tool_scope==["file_read"])
        );
    }

    #[test]
    fn declarations_cannot_replace_completion_or_authority() {
        let declaration: Value = serde_yaml::from_str(DEFAULT_AGENT).unwrap();
        for (pointer, replacement) in [
            (
                "/autonomy/profiles/edit/validation/checks/0/config",
                json!({"host_binding":"workspace-checker","expected_exit":1}),
            ),
            (
                "/autonomy/profiles/edit/completion",
                json!({"response_not_empty":true}),
            ),
            (
                "/llm",
                json!({"provider":"openai","model":"test","base_url":"https://example.invalid"}),
            ),
            ("/tools", json!(["file_read", "command"])),
        ] {
            let mut changed = declaration.clone();
            *changed.pointer_mut(pointer).unwrap() = replacement;
            assert!(inspect_declaration(&changed).is_err(), "{pointer}");
        }
        let mut io = declaration;
        io["context"] = json!({"file":{"type":"file","path":"unselected"}});
        assert!(inspect_declaration(&io).is_err());
    }
}
