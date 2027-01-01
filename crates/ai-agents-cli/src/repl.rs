#[cfg(test)]
use std::io::{self, Write};

use ai_agents::memory::{estimate_message_tokens, estimate_tokens};
use ai_agents::{AgentResponse, RuntimeAgent, TaskRunResult};
use async_trait::async_trait;
use serde_json;

#[cfg(test)]
use crate::stream_terminal::{INCOMPLETE_STREAM_ERROR, StreamDriveOutcome};

use crate::session::ConversationCommand;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplMode {
    Chat,
    Streaming,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptStyle {
    Simple,
    WithState,
}

/// Return type for custom command handlers registered via [`CliRepl::on_command`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommandResult {
    Handled,
    NotHandled,
}

type CommandHandler = Box<dyn Fn(&str, &RuntimeAgent) -> CommandResult + Send + Sync>;

/// An optional observer for foreground REPL inputs, task interactions and outcomes.
/// The preparation runs before each new task, while the result is the latest acknowledged root result when available.
/// A missing result means the foreground operation failed or lost its acknowledgement, not that cleanup succeeded.
#[async_trait]
pub trait CliTaskObserver: Send + Sync {
    /// Prepare per-task host observations before a new explicit task begins.
    async fn before_task(&self) -> Result<(), String>;

    /// Observe an ordinary user turn before chat, including turns automatically promoted to tasks.
    fn starting_input(&self, _input: &str) -> Result<(), String> {
        Ok(())
    }

    /// Observe a retained task interaction when presented; a presentation grants no authority.
    fn presenting(&self, _interaction: &ai_agents::TaskHostInteraction) {}

    /// Observe the parsed reply sent for this exact prompt. Submission does not establish acceptance.
    fn submitting_reply(
        &self,
        _prompt: &ai_agents::TaskHostInteraction,
        _operation: &ai_agents::TaskStreamOperation,
    ) {
    }

    /// Observe the exact result of this submission, including refusal or missing acknowledgement.
    fn reply_result(
        &self,
        _prompt: &ai_agents::TaskHostInteraction,
        _result: std::result::Result<&TaskRunResult, &anyhow::Error>,
    ) {
    }

    /// An explicitly addressed reply failed its request/revision check before dispatch.
    fn stale_reply(&self, _run_id: &str, _revision: u64, _request_id: &str) {}

    /// Observe the primary chat response and any later root task outcome acknowledged by the foreground driver.
    fn answered_input(
        &self,
        _response: &ai_agents::AgentResponse,
        _resumed: Option<&TaskRunResult>,
    ) {
    }

    /// Report the foreground outcome without changing its status or consuming retained decisions.
    async fn after_task(&self, result: Option<&TaskRunResult>) -> Option<String>;
}

pub(crate) fn parse_relationship_perspective(
    value: &str,
) -> Result<ai_agents::relationships::RelationshipPerspective, String> {
    match value.to_ascii_lowercase().as_str() {
        "agent_to_actor" | "agent" | "a2a" => {
            Ok(ai_agents::relationships::RelationshipPerspective::AgentToActor)
        }
        "perceived_actor_to_agent" | "perceived" | "p2a" => Ok(
            ai_agents::relationships::RelationshipPerspective::PerceivedActorToAgent,
        ),
        "mutual" | "derived_mutual" => Err(
            "mutual is derived from the two stored perspectives; update agent_to_actor or perceived_actor_to_agent instead"
                .to_string(),
        ),
        _ => Err(
            "unknown perspective. Use agent_to_actor or perceived_actor_to_agent".to_string(),
        ),
    }
}

fn preview_text(text: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }

    let mut chars = text.chars();
    let preview: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{}...", preview)
    } else {
        text.to_string()
    }
}

#[cfg(test)]
fn write_stream_error(output: &mut impl Write, message: &str) -> io::Result<()> {
    writeln!(output, "\n[Stream Error: {}]\n", message)
}

#[cfg(test)]
fn report_stream_outcome(output: &mut impl Write, outcome: StreamDriveOutcome) -> io::Result<()> {
    if outcome == StreamDriveOutcome::IncompleteEof {
        write_stream_error(output, INCOMPLETE_STREAM_ERROR)?;
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct CliReplConfig {
    pub welcome: Option<String>,
    pub prompt: PromptStyle,
    pub mode: ReplMode,
    pub show_tool_calls: bool,
    pub show_state_transitions: bool,
    pub show_timing: bool,
    pub builtin_commands: bool,
    pub hints: Vec<String>,
}

impl Default for CliReplConfig {
    fn default() -> Self {
        Self {
            welcome: None,
            prompt: PromptStyle::Simple,
            mode: ReplMode::Chat,
            show_tool_calls: false,
            show_state_transitions: false,
            show_timing: false,
            builtin_commands: true,
            hints: Vec::new(),
        }
    }
}

enum CommandAction {
    Continue,
    Quit,
}

pub struct CliRepl {
    agent: std::sync::Arc<RuntimeAgent>,
    config: CliReplConfig,
    command_handler: Option<CommandHandler>,
    task_observer: Option<std::sync::Arc<dyn CliTaskObserver>>,
    startup_task: Option<crate::session::RestoredTask>,
    delivery: Option<std::sync::Arc<ai_agents::autonomy::DeliverySession>>,
    // After explicit replacement, an actor-scoped store can still contain runs from the old conversation.
    conversation_runs: Option<std::collections::HashSet<String>>,
}

// Manual Debug impl because CommandHandler (a boxed closure) doesn't implement Debug.
impl std::fmt::Debug for CliRepl {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CliRepl")
            .field("agent", &"RuntimeAgent { .. }")
            .field("config", &self.config)
            .field(
                "command_handler",
                &if self.command_handler.is_some() {
                    "Some(<fn>)"
                } else {
                    "None"
                },
            )
            .finish()
    }
}

impl CliRepl {
    pub fn new(agent: RuntimeAgent) -> Self {
        Self {
            agent: std::sync::Arc::new(agent),
            config: CliReplConfig::default(),
            command_handler: None,
            task_observer: None,
            startup_task: None,
            delivery: None,
            conversation_runs: None,
        }
    }

    // Preserve the exact restored runtime wrapper and controller until the shared foreground host takes ownership.
    pub(crate) fn from_restored(restored: crate::session::RestoredTask) -> Self {
        Self {
            agent: restored.0.runtime().clone(),
            config: CliReplConfig::default(),
            command_handler: None,
            task_observer: None,
            startup_task: Some(restored),
            delivery: None,
            conversation_runs: None,
        }
    }

    /// Embed the live foreground and its authenticated delivery connection. The caller retains worker cleanup.
    pub fn with_delivery(
        agent: std::sync::Arc<RuntimeAgent>,
        delivery: ai_agents::autonomy::DeliverySession,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(delivery.belongs_to(&agent), "different delivery host");
        Ok(Self {
            agent,
            config: CliReplConfig::default(),
            command_handler: None,
            task_observer: None,
            startup_task: None,
            delivery: Some(std::sync::Arc::new(delivery)),
            conversation_runs: None,
        })
    }

    pub fn with_config(mut self, config: CliReplConfig) -> Self {
        self.config = config;
        self
    }

    pub fn welcome(mut self, msg: impl Into<String>) -> Self {
        self.config.welcome = Some(msg.into());
        self
    }

    pub fn hint(mut self, msg: impl Into<String>) -> Self {
        self.config.hints.push(msg.into());
        self
    }

    pub fn prompt(mut self, style: PromptStyle) -> Self {
        self.config.prompt = style;
        self
    }

    pub fn streaming(mut self) -> Self {
        self.config.mode = ReplMode::Streaming;
        self
    }

    pub fn show_tool_calls(mut self) -> Self {
        self.config.show_tool_calls = true;
        self
    }

    pub fn show_state(mut self) -> Self {
        self.config.show_state_transitions = true;
        self.config.prompt = PromptStyle::WithState;
        self
    }

    pub fn show_timing(mut self) -> Self {
        self.config.show_timing = true;
        self
    }

    pub fn no_builtin_commands(mut self) -> Self {
        self.config.builtin_commands = false;
        self
    }

    /// Register a custom command handler, called before built-in commands.
    pub fn on_command<F>(mut self, handler: F) -> Self
    where
        F: Fn(&str, &RuntimeAgent) -> CommandResult + Send + Sync + 'static,
    {
        self.command_handler = Some(Box::new(handler));
        self
    }

    /// Install an observer for this REPL. Ordinary-input and presentation callbacks are opt-in trait methods.
    pub fn task_observer(mut self, observer: std::sync::Arc<dyn CliTaskObserver>) -> Self {
        self.task_observer = Some(observer);
        self
    }

    pub async fn run(self) -> ai_agents::Result<()> {
        let io = crate::session::FrontendSession::terminal(false, true);
        self.agent.set_question_handler(Some(io.bridge()));
        self.run_with_io(io)
            .await
            .map_err(|error| ai_agents::error::AgentError::Other(error.to_string()))
    }

    /// The REPL owns the terminal and its foreground driver until shutdown.
    /// Keep that driver behind one allocation so callers do not store the full poll state inline.
    pub(crate) fn run_with_io(
        self,
        io: crate::session::FrontendSession,
    ) -> futures::future::LocalBoxFuture<'static, anyhow::Result<()>> {
        Box::pin(self.run_loop(io))
    }

    // Polls operations in the original task so the terminal session and foreground work share one lifetime.
    async fn run_loop(mut self, mut io: crate::session::FrontendSession) -> anyhow::Result<()> {
        io.delivery.clone_from(&self.delivery);
        io.dashboard = Some(crate::dashboard::Dashboard::new(&self.agent, Some(&io)));
        io.task_observer.clone_from(&self.task_observer);
        io.conversation_commands = self.config.builtin_commands;
        if let Some(ref welcome) = self.config.welcome {
            println!("{}", welcome);
            println!();
        }

        let info = self.agent.info();
        println!("Agent: {} v{}", info.name, info.version);
        if let Some(state) = self.agent.current_state() {
            println!("State: {}", state);
        }

        if !self.config.hints.is_empty() {
            println!();
            for hint in &self.config.hints {
                println!("  {}", hint);
            }
        }

        println!();
        if self.config.builtin_commands {
            println!("Type '/help' for commands, '/quit' to exit.");
        } else {
            println!("Type '/quit' to exit.");
        }
        println!();

        if let Some(restored) = self.startup_task.take() {
            let result = io.drive_restored(restored).await?;
            if let crate::session::OperationResult::Task(initial) = &result.primary {
                let done = result
                    .results
                    .get(&initial.run.key.run_id)
                    .unwrap_or(initial);
                io.write(format!(
                    "Task {} revision {}: {:?}\n",
                    done.run.key.run_id, done.run.revision, done.run.status
                ))
                .await?;
                if let Some(response) = &done.final_response {
                    io.write(format!("Agent: {}\n", response.content)).await?;
                }
            }
            if result.quit {
                return Ok(());
            }
        }

        // The foreground adapter and ordinary callbacks share exactly one bounded input reader.
        use crate::attachments::{Action, Draft, suggestion};
        let terminal_input = io.bridge().terminal_input;
        let mut draft = Draft::new(self.config.builtin_commands && terminal_input);
        let save_dialog = crate::image_save::SaveDialog::default();
        if draft.active(&self.agent) {
            io.write(format!("{}\n", crate::attachments::HELP)).await?;
        }
        loop {
            draft.sync(&self.agent);
            #[cfg(target_os = "linux")]
            if let Some(control) = &io.permissions {
                control.sync(&self.agent)?;
                if control.interactive {
                    io.write(format!("[{}] /permissions\n", control.status()))
                        .await?;
                }
            }
            let prompt_str = match self.config.prompt {
                PromptStyle::Simple => "You > ".to_string(),
                PromptStyle::WithState => {
                    let state = self.agent.current_state().unwrap_or_else(|| "—".into());
                    format!("[{}] You > ", state)
                }
            };

            io.write(prompt_str).await?;
            io.finish().await?;
            let line = if let Some(delivery) = &self.delivery
                && !draft.waiting()
                && !save_dialog.pending()
            {
                tokio::select! { biased;
                    line = io.next_line() => line?,
                    Ok(notice) = delivery.wait() => {
                        io.send_ui(crate::session::Output::Notice(std::sync::Arc::downgrade(delivery),notice)).await?;
                        io.finish().await?;
                        continue;
                    }
                }
            } else {
                io.next_line().await?
            };
            let Some(line) = line else {
                break;
            };
            let input = line.text.trim();
            if input.is_empty() {
                continue;
            }

            if crate::dashboard::command(input).is_some() {
                if draft.has_items() || draft.waiting() || save_dialog.pending() {
                    io.write("Finish the pending input before inspection.\n")
                        .await?;
                } else if let Some(board) = io.dashboard.clone()
                    && let Some(request) = board.request(input)
                {
                    // Only the idle command samples memory. A slow custom store cannot block cancellation.
                    let Some(reading) = io
                        .observe(tokio::time::timeout(
                            std::time::Duration::from_millis(250),
                            self.agent.memory_context(),
                        ))
                        .await
                    else {
                        break;
                    };
                    board.retained(
                        reading
                            .ok()
                            .and_then(Result::ok)
                            .map(|ctx| (ctx.messages.len(), ctx.estimated_tokens())),
                    );
                    io.send_ui(crate::session::Output::Dashboard(request))
                        .await?;
                } else {
                    io.write("Dashboard unavailable\n").await?;
                }
                continue;
            }
            #[cfg(target_os = "linux")]
            if let Some(control) = &io.permissions {
                if crate::repository::permissions::Controller::reserved(input) {
                    io.write(format!("{}\n", control.command(Some(&self.agent), input)))
                        .await?;
                    continue;
                }
                control.cancel();
            }
            #[cfg(target_os = "linux")]
            if io.repository_host && crate::repository::investigations::reserved(input) {
                let message = io.explore_control(input).await;
                io.write(format!("{message}\n")).await?;
                continue;
            }
            // Attachment commands must not become model text on unsupported terminals or malformed input.
            let mut prepared = None;
            let command = input
                .split_whitespace()
                .next()
                .unwrap_or_default()
                .to_ascii_lowercase();
            if command == "/save-confirm" || (command == "/save" && self.agent.persistent_images())
            {
                let cancelling =
                    command == "/save-confirm" && input.split_whitespace().nth(1) == Some("cancel");
                let message = if draft.waiting() && !cancelling {
                    "Confirm the pending image request or /cancel-image before saving".into()
                } else if self.config.builtin_commands && !terminal_input {
                    "[Error] interactive storage confirmation required".into()
                } else if self.config.builtin_commands {
                    save_dialog
                        .command(&self.agent, input, true)
                        .await
                        .unwrap_or_else(|e| format!("[Error] {e:#}"))
                } else {
                    "Storage commands disabled".into()
                };
                io.write(format!("{message}\n")).await?;
                continue;
            }
            if Draft::reserved(input) {
                let mut action = draft.command(&self.agent, input);
                if let Ok(Action::Acquire(job)) = action {
                    let Some(result) = io.observe(job.run()).await else {
                        break;
                    };
                    action = result.and_then(|ready| draft.finish(&self.agent, ready));
                }
                match action {
                    Ok(Action::Send(s)) => prepared = Some(s),
                    Ok(Action::Notice(message)) => {
                        io.write(format!("{message}\n")).await?;
                        continue;
                    }
                    Ok(Action::Insert(_) | Action::Remove(_)) => {
                        io.write(format!("Draft: {}\n", draft.list())).await?;
                        continue;
                    }
                    Ok(Action::Acquire(_)) => unreachable!(),
                    Err(error) => {
                        if !draft.waiting() {
                            draft.failed();
                        }
                        io.write(format!("[image] {error}; retry or /cancel-image\n"))
                            .await?;
                        continue;
                    }
                }
            }
            if prepared.is_none() {
                // 1. Try the user-supplied custom command handler first
                if let Some(ref handler) = self.command_handler
                    && handler(input, &self.agent) == CommandResult::Handled
                {
                    continue;
                }

                if self.config.builtin_commands
                    && let Some(cmd) = ConversationCommand::parse(input)
                {
                    if cmd == ConversationCommand::New && (draft.waiting() || draft.has_items()) {
                        io.write(
                            "Finish or cancel the image draft before starting a new session.\n",
                        )
                        .await?;
                        continue;
                    }
                    let Some(result) = io
                        .observe(Box::pin(cmd.execute(&self.agent, &save_dialog)))
                        .await
                    else {
                        break;
                    };
                    match result {
                        Ok(text) => {
                            if cmd == ConversationCommand::New {
                                self.conversation_runs = Some(Default::default());
                                draft = Draft::new(self.config.builtin_commands && terminal_input);
                            }
                            io.write(format!("{text}\n")).await?;
                        }
                        Err(error) => io.write(format!("[Error] {error}\n")).await?,
                    }
                    continue;
                }
                // Task commands retain the same runtime; they are not routed back into model input.
                if let Some(rest) = input.strip_prefix("/task run ") {
                    let (profile, objective) = if let Some(rest) = rest.strip_prefix("--profile ") {
                        let (profile, objective) = rest.split_once(' ').ok_or_else(|| {
                            anyhow::anyhow!("expected /task run --profile ID OBJECTIVE")
                        })?;
                        (Some(profile.to_string()), objective)
                    } else {
                        (None, rest)
                    };
                    if let Some(observer) = &self.task_observer {
                        match io.observe(observer.before_task()).await {
                            Some(Ok(())) => {}
                            Some(Err(error)) => {
                                eprintln!("Task preparation failed: {error}");
                                continue;
                            }
                            None => break,
                        }
                    }
                    let (tx, rx) = tokio::sync::mpsc::channel(32);
                    let result = io
                        .drive(
                            crate::session::task_work(
                                self.agent.clone(),
                                ai_agents::TaskStreamOperation::Run {
                                    objective: objective.into(),
                                    profile,
                                },
                                tx,
                                false,
                            ),
                            rx,
                        )
                        .await;
                    let result = match result {
                        Ok(result) => result,
                        Err(error) => {
                            if let Some(observer) = &self.task_observer
                                && let Some(Some(report)) =
                                    io.observe(observer.after_task(None)).await
                                && !io.output_suppressed()
                            {
                                let _ = io.write(report).await;
                            }
                            if !error.is::<crate::session::ProtectedSession>()
                                && !io.output_closed()
                            {
                                eprintln!("[Error] {error}");
                                continue;
                            }
                            return Err(error);
                        }
                    };
                    if result.quit && io.output_suppressed() {
                        eprintln!(
                            "Foreground shutdown returned; stdout delivery suppressed. Protected effects are not rollback."
                        );
                        break;
                    }
                    if let Some(runs) = &mut self.conversation_runs {
                        runs.extend(result.results.keys().cloned());
                    }
                    if let crate::session::OperationResult::Task(initial) = result.primary {
                        if let Some(runs) = &mut self.conversation_runs {
                            runs.insert(initial.run.key.run_id.clone());
                        }
                        let done = result
                            .results
                            .get(&initial.run.key.run_id)
                            .unwrap_or(&initial);
                        io.write(format!(
                            "Task {} revision {}: {:?}\n",
                            done.run.key.run_id, done.run.revision, done.run.status
                        ))
                        .await?;
                        if let Some(response) = &done.final_response {
                            io.write(self.response_text(response)).await?;
                        }
                        if let Some(observer) = &self.task_observer
                            && let Some(Some(report)) =
                                io.observe(observer.after_task(Some(done))).await
                        {
                            io.write(report).await?;
                        }
                    } else if let Some(observer) = &self.task_observer
                        && let Some(Some(report)) = io.observe(observer.after_task(None)).await
                    {
                        io.write(report).await?;
                    }
                    if result.quit {
                        break;
                    }
                    continue;
                }
                // 2. Try built-in commands
                match self.handle_command(input).await {
                    Some(CommandAction::Quit) => {
                        println!("Goodbye!");
                        break;
                    }
                    Some(CommandAction::Continue) => continue,
                    None => {}
                }
            }
            let submission = if let Some(prepared) = prepared {
                prepared
            } else {
                match draft.submit(&self.agent, input, None) {
                    Ok(Action::Send(s)) => s,
                    Ok(Action::Notice(message)) => {
                        io.write(format!("{message}\n")).await?;
                        continue;
                    }
                    Err(error) => {
                        io.write(format!("[image] {error}\n")).await?;
                        continue;
                    }
                    _ => unreachable!(),
                }
            };
            let input = submission.text.as_str();
            // 3. Normal chat / streaming
            if let Some(observer) = &self.task_observer
                && let Err(error) = observer.starting_input(input)
            {
                eprintln!("Input preparation failed: {error}");
                continue;
            }
            draft.accepted();
            let start = std::time::Instant::now();
            let facts_before = self.agent.actor_facts().len();

            let (tx, rx) = tokio::sync::mpsc::channel(32);
            let result = io
                .drive(
                    crate::session::chat_work(
                        self.agent.clone(),
                        submission,
                        self.config.clone(),
                        tx,
                    ),
                    rx,
                )
                .await;
            let result = match result {
                Ok(result) => result,
                Err(error)
                    if !error.is::<crate::session::ProtectedSession>() && !io.output_closed() =>
                {
                    eprintln!("[Error] {error}");
                    continue;
                }
                Err(error) => return Err(error),
            };
            if result.quit && io.output_suppressed() {
                eprintln!(
                    "Foreground shutdown returned; stdout delivery suppressed. Protected effects are not rollback."
                );
                break;
            }
            if let Some(runs) = &mut self.conversation_runs {
                runs.extend(result.results.keys().cloned());
            }
            if let crate::session::OperationResult::Chat(response) = result.primary {
                if let Some(message) = suggestion(&self.agent, &response.content) {
                    io.write(format!("\n{message}\n")).await?;
                }
                let task_id = response
                    .metadata
                    .as_ref()
                    .and_then(|m| m.get("task_run"))
                    .and_then(|m| m.get("run_id"))
                    .and_then(|v| v.as_str());
                let task = task_id.and_then(|id| result.results.get(id));
                if let Some(observer) = &self.task_observer {
                    observer.answered_input(&response, task);
                }
                if let Some(task) = task {
                    io.write(format!(
                        "\nTask {} revision {}: {:?}\n",
                        task.run.key.run_id, task.run.revision, task.run.status
                    ))
                    .await?;
                    if let Some(response) = &task.final_response {
                        io.write(self.response_text(response)).await?;
                    }
                } else if self.config.mode != ReplMode::Streaming {
                    io.write(self.response_text(&response)).await?;
                } else {
                    io.write("\n").await?;
                }
            }
            let facts_after = self.agent.actor_facts().len();
            if facts_after > facts_before {
                io.write(format!(
                    "[facts] {} new fact(s) extracted ({} total). Use /facts to inspect.\n",
                    facts_after - facts_before,
                    facts_after
                ))
                .await?;
            }
            if result.quit {
                break;
            }

            if self.config.show_timing {
                let elapsed = start.elapsed();
                io.write(format!("  ({:.1}s)\n", elapsed.as_secs_f64()))
                    .await?;
            }
        }

        if !io.output_suppressed() {
            io.finish().await?;
        }
        Ok(())
    }

    async fn handle_command(&self, input: &str) -> Option<CommandAction> {
        if input == "/task list" || input.starts_with("/task show ") {
            let inspected = async {
                let runner = self.agent.task_runner()?;
                if input == "/task list" {
                    for row in runner.task_store().list().await? {
                        if self
                            .conversation_runs
                            .as_ref()
                            .is_some_and(|runs| !runs.contains(&row.key.run_id))
                        {
                            continue;
                        }
                        println!("{} {} {:?}", row.key.run_id, row.revision, row.status);
                    }
                } else {
                    let id = input.trim_start_matches("/task show ").trim();
                    if self
                        .conversation_runs
                        .as_ref()
                        .is_some_and(|runs| !runs.contains(id))
                    {
                        return Err(ai_agents::error::AgentError::Other(
                            "No observed run in this conversation".into(),
                        ));
                    }
                    let view = runner.task_display(id).await?;
                    println!("{}", serde_json::to_string_pretty(&view)?);
                }
                Ok::<_, ai_agents::error::AgentError>(())
            }
            .await;
            if let Err(error) = inspected {
                eprintln!("Task inspection failed: {error}");
            }
            return Some(CommandAction::Continue);
        }
        if input.starts_with("/task ") {
            eprintln!(
                "Task controls resume/cancel/stop/objective/limits apply to the exact run/revision while its foreground session is retained. Use /task run, /task list or /task show RUN."
            );
            return Some(CommandAction::Continue);
        }
        if !self.config.builtin_commands {
            return match input.to_lowercase().as_str() {
                "/quit" | "/exit" => Some(CommandAction::Quit),
                _ => None,
            };
        }

        // Commands that need the original input (preserve agent ID casing).
        let lower = input.to_lowercase();
        if lower.starts_with("/save") {
            if self.agent.persistent_images() || lower.starts_with("/save-confirm") {
                eprintln!("Use /save and confirm the storage decision");
                return Some(CommandAction::Continue);
            }
            self.handle_save(input).await;
            return Some(CommandAction::Continue);
        }
        if lower.starts_with("/load") {
            self.handle_load(input).await;
            return Some(CommandAction::Continue);
        }
        if lower.starts_with("/delete") {
            self.handle_delete(input).await;
            return Some(CommandAction::Continue);
        }
        if lower.starts_with("/context") {
            self.handle_context(input).await;
            return Some(CommandAction::Continue);
        }
        if lower.starts_with("/actor") {
            self.handle_actor(input).await;
            return Some(CommandAction::Continue);
        }
        if lower.starts_with("/facts") {
            self.handle_facts(input).await;
            return Some(CommandAction::Continue);
        }
        if lower.starts_with("/relationship") || lower.starts_with("/rel") {
            self.handle_relationship(input).await;
            return Some(CommandAction::Continue);
        }

        match lower.as_str() {
            "/quit" | "/exit" => Some(CommandAction::Quit),
            "/help" | "?" => {
                self.print_help();
                Some(CommandAction::Continue)
            }
            "/reset" => {
                if let Err(e) = self.agent.reset().await {
                    eprintln!("[Error] Reset failed: {}", e);
                } else {
                    println!("Agent reset.");
                    if let Some(state) = self.agent.current_state() {
                        println!("State: {}", state);
                    }
                }
                Some(CommandAction::Continue)
            }
            "/state" => {
                match self.agent.current_state() {
                    Some(state) => println!("Current state: {}", state),
                    None => println!("No state machine active."),
                }
                Some(CommandAction::Continue)
            }
            "/history" => {
                let history = self.agent.state_history();
                if history.is_empty() {
                    println!("No state transitions yet.");
                } else {
                    println!("State transitions:");
                    for event in &history {
                        println!("  {} -> {} ({})", event.from, event.to, event.reason);
                    }
                }
                Some(CommandAction::Continue)
            }
            "/info" => {
                let info = self.agent.info();
                println!("Agent: {} v{}", info.name, info.version);
                if let Some(ref desc) = info.description {
                    println!("Description: {}", desc);
                }
                println!("Skills: {}", self.agent.skills().len());
                if let Some(state) = self.agent.current_state() {
                    println!("State: {}", state);
                }
                if self.agent.has_spawner()
                    && let Some(registry) = self.agent.spawner_registry()
                {
                    println!("Spawned agents: {}", registry.list().len());
                }
                Some(CommandAction::Continue)
            }
            "/memory" | "/mem" => {
                self.print_memory_status().await;
                Some(CommandAction::Continue)
            }
            "/cleanup" => {
                self.handle_cleanup().await;
                Some(CommandAction::Continue)
            }
            _ => {
                if lower.starts_with("/sessions") {
                    self.handle_sessions(input).await;
                    return Some(CommandAction::Continue);
                }
                None
            }
        }
    }

    fn print_help(&self) {
        println!("Commands:");
        println!("  /task run [--profile ID] OBJECTIVE  Run an explicit task on this same host");
        println!("  /task list | /task show RUN         Inspect retained task metadata");
        println!(
            "  /task dashboard [RUN|#JOB]          Inspect this conversation without answering a task"
        );
        println!("  During work: /task resume RUN REV REQUEST ANSWER, /task cancel RUN REV");
        println!(
            "  During pauses: /task stop RUN REV, /task objective RUN REV TEXT, /task limits RUN REV JSON"
        );
        println!("  /help, ?             Show this help message");
        println!("  /quit, /exit         Exit the REPL");
        println!("  /new                 Start a new conversation; discard unsaved history");
        println!(
            "  /session info        Show conversation identity, generation, binding and message count"
        );
        println!(
            "  /reset               Clear memory and reset state without refreshing session context"
        );
        println!("  /state               Show current state");
        println!("  /history             Show state transition history");
        println!("  /info                Show agent information");
        println!("  /memory, /mem        Show memory status and token budget");
        println!("  /save [name]         Save session (parent + all spawned agents)");
        println!(
            "  /save-confirm originals|text|cancel CODE    Confirm persistent storage, not model disclosure"
        );
        println!("  /save self [name]    Save parent session only");
        println!("  /save agent <id>     Save one spawned agent's session");
        println!("  /load [name]         Load session (parent + restore spawned agents)");
        println!("  /load self [name]    Load parent session only");
        println!("  /load agent <id>     Load one spawned agent's session");
        println!("  /sessions            List saved sessions");
        println!("  /sessions --actor <id>   Filter sessions by actor ID");
        println!("  /sessions --tag <tag>    Filter sessions by tag");
        println!("  /cleanup             Clean expired sessions in the authorized scope only");
        println!("  /delete <name>       Delete a saved session");
        if self.agent.persistent_images() {
            println!(
                "  A missing versioned child blocks group deletion without an exact unlink receipt."
            );
        }
        println!("  /context             Show current context values");
        println!("  /context set <k> <v> Set a context value");
        println!("  /context unset <k>   Remove a context value");
        println!("  /actor               Show current actor ID");
        println!("  /actor set <id>      Set actor ID");
        println!("  /actor facts [cat]   Show facts for current actor");
        println!("  /actor delete        Delete all actor data");
        println!("  /facts extract [n]   Extract facts from recent messages");
        println!("  /relationship        Show current actor relationship");
        println!("  /relationship events Show notable relationship events");
        println!("  /relationship set <dimension> <delta> [reason]");
        println!("  /relationship setp <perspective> <dimension> <delta> [reason]");
        println!();
    }

    async fn handle_context(&self, input: &str) {
        let parts: Vec<&str> = input.split_whitespace().collect();
        match parts.get(1).map(|s| s.to_lowercase()).as_deref() {
            None => {
                let ctx = self.agent.get_context();
                if ctx.is_empty() {
                    println!("\n  (no context values)\n");
                    return;
                }
                println!();
                let mut keys: Vec<&String> = ctx.keys().collect();
                keys.sort();
                for key in keys {
                    let value = &ctx[key];
                    match value {
                        serde_json::Value::Object(map) => {
                            println!("  {}:", key);
                            let mut subkeys: Vec<&String> = map.keys().collect();
                            subkeys.sort();
                            for sk in subkeys {
                                let sv = &map[sk];
                                let display = match sv {
                                    serde_json::Value::String(s) => format!("\"{}\"", s),
                                    other => other.to_string(),
                                };
                                println!("    {}: {}", sk, display);
                            }
                        }
                        serde_json::Value::String(s) => println!("  {}: \"{}\"", key, s),
                        other => println!("  {}: {}", key, other),
                    }
                }
                println!();
            }
            Some("set") => {
                let key = match parts.get(2) {
                    Some(k) => *k,
                    None => {
                        eprintln!("Usage: /context set <key> <value>");
                        return;
                    }
                };
                let raw_value = parts[3..].join(" ");
                if raw_value.is_empty() {
                    eprintln!("Usage: /context set <key> <value>");
                    return;
                }
                let value: serde_json::Value = serde_json::from_str(&raw_value)
                    .unwrap_or(serde_json::Value::String(raw_value));
                match self.agent.set_context(key, value) {
                    Ok(()) => println!("  Set: {}", key),
                    Err(e) => eprintln!("[Error] Failed to set context: {}", e),
                }
            }
            Some("unset") => {
                let key = match parts.get(2) {
                    Some(k) => *k,
                    None => {
                        eprintln!("Usage: /context unset <key>");
                        return;
                    }
                };
                match self.agent.remove_context(key) {
                    Ok(Some(_)) => println!("  Removed: {}", key),
                    Ok(None) => println!("  Key not found: {}", key),
                    Err(error) => eprintln!("  Context removal failed: {}", error),
                }
            }
            Some(other) => {
                eprintln!(
                    "Unknown context command: {}. Use: /context, /context set, /context unset",
                    other
                );
            }
        }
    }

    // Session persistence commands

    /// Ensure storage is initialized. Returns true if storage is available.
    async fn ensure_storage(&self) -> bool {
        if self.agent.storage().is_some() {
            return true;
        }
        if let Err(e) = self.agent.init_storage().await {
            eprintln!("[Error] Failed to init storage: {}", e);
            return false;
        }
        if self.agent.storage().is_some() {
            return true;
        }
        eprintln!("No storage configured. Add a storage: section to the YAML.");
        false
    }

    async fn handle_save(&self, input: &str) {
        if !self.ensure_storage().await {
            return;
        }
        let (scope, name) = match parse_save_load_args(input) {
            Some(parsed) => parsed,
            None => return,
        };
        match scope {
            SaveScope::All => self.save_all(&name).await,
            SaveScope::SelfOnly => self.save_self(&name).await,
            SaveScope::Agent(id) => self.save_agent(&id, &name).await,
        }
    }

    async fn save_all(&self, name: &str) {
        if let Err(e) = self.agent.save_parent_with_manifest(name).await {
            eprintln!("[Error] Failed to save parent session: {}", e);
            return;
        }

        let mut child_count = 0;
        let mut failed = 0;
        if let Some(registry) = self.agent.spawner_registry() {
            for info in registry.list() {
                let Some(agent) = registry.get(&info.id) else {
                    eprintln!("  [Warn] Child {} no longer registered", info.id);
                    failed += 1;
                    continue;
                };
                let result = match agent.init_storage().await {
                    Ok(()) => agent.save_session(name).await,
                    Err(error) => Err(error),
                };
                if let Err(error) = result {
                    eprintln!("  [Warn] Failed to save {}: {}", info.id, error);
                    failed += 1;
                    continue;
                }
                child_count += 1;
            }
        }

        if failed > 0 {
            eprintln!(
                "[Warn] Partial save '{name}': parent committed, {child_count} children acknowledged, {failed} unconfirmed; inspect before restoring"
            );
        } else if child_count > 0 {
            println!("Saved session '{}' (parent + {} agents)", name, child_count);
        } else {
            println!("Saved session '{}'", name);
        }
    }

    async fn save_self(&self, name: &str) {
        if let Err(e) = self.agent.save_session(name).await {
            eprintln!("[Error] Failed to save session: {}", e);
            return;
        }
        println!("Saved session '{}' (parent only)", name);
    }

    async fn save_agent(&self, id: &str, name: &str) {
        let registry = match self.agent.spawner_registry() {
            Some(r) => r,
            None => {
                eprintln!("No spawner configured.");
                return;
            }
        };
        let agent = match registry.get(id) {
            Some(a) => a,
            None => {
                eprintln!("Agent not found: {}", id);
                return;
            }
        };
        if agent.persistent_images() {
            eprintln!("[Error] Persistent child requires storage confirmation");
            return;
        }
        if let Err(e) = agent.init_storage().await {
            eprintln!("[Error] {e}");
            return;
        }
        if let Err(e) = agent.save_session(name).await {
            eprintln!("[Error] Failed to save {}: {}", id, e);
            return;
        }
        println!("Saved agent '{}' session '{}'", id, name);
    }

    async fn handle_load(&self, input: &str) {
        if !self.ensure_storage().await {
            return;
        }
        let (scope, name) = match parse_save_load_args(input) {
            Some(parsed) => parsed,
            None => return,
        };
        match scope {
            SaveScope::All => self.load_all(&name).await,
            SaveScope::SelfOnly => self.load_self(&name).await,
            SaveScope::Agent(id) => self.load_agent(&id, &name).await,
        }
    }

    async fn load_all(&self, name: &str) {
        match self.restore_all(name).await {
            Ok(child_count) if child_count > 0 => {
                println!(
                    "Loaded session '{}' (parent + {} agents)",
                    name, child_count
                );
            }
            Ok(_) => println!("Loaded session '{}'", name),
            Err(error) => eprintln!("[Error] Session '{}' was not restored: {}", name, error),
        }
    }

    async fn restore_all(&self, name: &str) -> Result<usize, String> {
        self.agent
            .restore_session_full(name)
            .await
            .map_err(|error| error.to_string())
    }

    async fn load_self(&self, name: &str) {
        match self.agent.load_session(name).await {
            Ok(true) => println!("Loaded session '{}' (parent only)", name),
            Ok(false) => eprintln!("Session '{}' not found.", name),
            Err(e) => eprintln!("[Error] Failed to load session: {}", e),
        }
    }

    async fn load_agent(&self, id: &str, name: &str) {
        let registry = match self.agent.spawner_registry() {
            Some(r) => r,
            None => {
                eprintln!("No spawner configured.");
                return;
            }
        };
        let agent = match registry.get(id) {
            Some(a) => a,
            None => {
                eprintln!("Agent not found: {}. Must be registered first.", id);
                return;
            }
        };
        if let Err(e) = agent.init_storage().await {
            eprintln!("[Error] {e}");
            return;
        }
        if self.agent.persistent_images()
            && let Err(e) = self.agent.check_image_child(id, &agent)
        {
            eprintln!("[Error] {e}");
            return;
        }
        match agent.load_session(name).await {
            Ok(true) => println!("Loaded agent '{}' session '{}'", id, name),
            Ok(false) => eprintln!("No saved session '{}' for agent '{}'", name, id),
            Err(e) => eprintln!("[Error] Failed to load {}: {}", id, e),
        }
    }

    async fn handle_sessions(&self, input: &str) {
        if !self.ensure_storage().await {
            return;
        }

        // Parse optional filter flags: --actor <id>, --tag <tag>.
        let parts: Vec<&str> = input.split_whitespace().collect();
        let mut actor_filter: Option<String> = None;
        let mut tag_filter: Option<String> = None;
        let mut i = 1;
        while i < parts.len() {
            match parts[i] {
                "--actor" => {
                    if let Some(v) = parts.get(i + 1) {
                        actor_filter = Some(v.to_string());
                        i += 2;
                        continue;
                    }
                }
                "--tag" => {
                    if let Some(v) = parts.get(i + 1) {
                        tag_filter = Some(v.to_string());
                        i += 2;
                        continue;
                    }
                }
                _ => {}
            }
            i += 1;
        }

        // Filtered listing uses session metadata stored alongside each snapshot.
        if actor_filter.is_some() || tag_filter.is_some() {
            let filter = ai_agents::facts::SessionFilter {
                actor_id: actor_filter.clone(),
                tags: tag_filter.clone().map(|t| vec![t]),
                agent_id: None,
                created_after: None,
                created_before: None,
                limit: None,
            };
            match self.agent.list_sessions_filtered(&filter).await {
                Ok(summaries) => {
                    if summaries.is_empty() {
                        println!("No sessions match the filter.");
                        return;
                    }
                    println!("Sessions ({} matched):", summaries.len());
                    for s in &summaries {
                        let actor = s.actor_id.as_deref().unwrap_or("-");
                        let tags = if s.tags.is_empty() {
                            String::new()
                        } else {
                            format!(" [{}]", s.tags.join(","))
                        };
                        println!(
                            "  {}  actor={}{}  msgs={}  active={}",
                            s.session_id,
                            actor,
                            tags,
                            s.message_count,
                            s.last_active.format("%Y-%m-%d %H:%M")
                        );
                    }
                }
                Err(e) => eprintln!("[Error] {}", e),
            }
            return;
        }

        match self.agent.list_sessions().await {
            Ok(sessions) => {
                if sessions.is_empty() {
                    println!("No saved sessions.");
                    return;
                }
                let mut parent_keys = Vec::new();
                let mut child_keys = Vec::new();
                for s in &sessions {
                    if s.contains('/') {
                        child_keys.push(s.as_str());
                    } else {
                        parent_keys.push(s.as_str());
                    }
                }
                println!("Saved sessions:");
                for s in &parent_keys {
                    println!("  {}", s);
                }
                if !child_keys.is_empty() {
                    println!("Agent sessions:");
                    for s in &child_keys {
                        println!("  {}", s);
                    }
                }
            }
            Err(e) => eprintln!("[Error] {}", e),
        }
    }

    async fn handle_cleanup(&self) {
        if !self.ensure_storage().await {
            return;
        }
        match self.agent.cleanup_expired_sessions().await {
            Ok(0) => println!("No expired sessions to clean up."),
            Ok(n) => println!("Cleaned up {} expired session(s).", n),
            Err(e) => eprintln!("[Error] Cleanup failed: {}", e),
        }
    }

    async fn handle_delete(&self, input: &str) {
        let parts: Vec<&str> = input.split_whitespace().collect();
        let name = match parts.get(1) {
            Some(n) => n.to_string(),
            None => {
                eprintln!("Usage: /delete <session_name>");
                return;
            }
        };

        if !self.ensure_storage().await {
            return;
        }

        if self.agent.persistent_images() {
            match self.agent.delete_session_full(&name).await {
                Ok(n) => println!(
                    "Unlinked session '{name}' ({n} children); /cleanup reclaims unused originals"
                ),
                Err(e) => eprintln!("[Error] {e}"),
            };
            return;
        }
        if let Err(error) = RuntimeAgent::check_session_name(&name) {
            eprintln!("[Error] {error}");
            return;
        }
        // Read manifest from saved snapshot so we can delete child sessions
        // even if those agents are no longer in the registry.
        let manifest_ids: Vec<String> = if let Some(storage) = self.agent.storage() {
            match storage.load(&name).await {
                Ok(Some(snapshot)) => snapshot
                    .spawned_agents
                    .unwrap_or_default()
                    .iter()
                    .map(|e| e.id.clone())
                    .collect(),
                Ok(None) => Vec::new(),
                Err(e) => {
                    eprintln!("[Error] Failed to load child manifest: {e}");
                    return;
                }
            }
        } else {
            Vec::new()
        };

        // Delete child sessions using the manifest.
        let mut child_count = 0;
        if let Some(storage) = self.agent.storage() {
            for id in &manifest_ids {
                use ai_agents::AgentStorage;
                let child = ai_agents::spawner::NamespacedStorage::new(storage.clone(), id.clone());
                if let Err(e) = child.delete(&name).await {
                    eprintln!("[Error] Failed to delete child {id}: {e}; parent retained");
                    return;
                }
                child_count += 1;
            }
        }

        if let Err(e) = self.agent.delete_session(&name).await {
            eprintln!("[Error] Failed to delete session: {}", e);
            return;
        }
        if child_count > 0 {
            println!(
                "Deleted session '{}' (parent + {} agents)",
                name, child_count
            );
        } else {
            println!("Deleted session '{}'", name);
        }
    }

    async fn handle_actor(&self, input: &str) {
        let parts: Vec<&str> = input.split_whitespace().collect();

        match parts.get(1).map(|s| s.to_lowercase()).as_deref() {
            None | Some("") => match self.agent.actor_id() {
                Some(id) => println!("Actor: {}", id),
                None => println!("No actor ID set. Use /actor set <id>"),
            },
            Some("set") => {
                if let Some(id) = parts.get(2) {
                    match self.agent.set_actor_id(id) {
                        Ok(()) => {
                            println!("Actor ID set to: {}", id);
                            if let Err(e) = self.agent.load_actor_memory().await {
                                eprintln!("[Warning] Failed to load actor memory: {}", e);
                            } else {
                                let facts = self.agent.actor_facts();
                                if !facts.is_empty() {
                                    println!("  Loaded {} facts from storage.", facts.len());
                                }
                            }
                        }
                        Err(e) => eprintln!("[Error] {}", e),
                    }
                } else {
                    println!("Usage: /actor set <id>");
                }
            }
            Some("facts") => {
                let actor_id = match self.agent.actor_id() {
                    Some(id) => id,
                    None => {
                        println!("No actor ID set. Use /actor set <id>");
                        return;
                    }
                };

                let facts = self.agent.actor_facts();
                if facts.is_empty() {
                    println!("No facts stored for actor: {}", actor_id);
                    return;
                }

                let cat_filter = parts.get(2).map(|s| s.to_lowercase());
                let filtered: Vec<_> = if let Some(ref cat) = cat_filter {
                    facts
                        .iter()
                        .filter(|f| f.category.to_string().to_lowercase() == *cat)
                        .collect()
                } else {
                    facts.iter().collect()
                };

                println!(
                    "Facts for actor {} ({} total, {} shown):",
                    actor_id,
                    facts.len(),
                    filtered.len()
                );
                for fact in &filtered {
                    println!(
                        "  [{}] {} (confidence: {:.2})",
                        fact.category, fact.content, fact.confidence
                    );
                }
            }
            Some("delete") => {
                let actor_id = match self.agent.actor_id() {
                    Some(id) => id,
                    None => {
                        println!("No actor ID set. Use /actor set <id>");
                        return;
                    }
                };
                // Goes through the runtime so privacy.allow_deletion is honored.
                match self.agent.delete_actor_data(&actor_id).await {
                    Ok(()) => println!("All data deleted for actor: {}", actor_id),
                    Err(e) => eprintln!("[Error] Failed to delete actor data: {}", e),
                }
            }
            _ => {
                println!("Usage: /actor [set <id> | facts [category] | delete]");
            }
        }
    }

    async fn handle_relationship(&self, input: &str) {
        let parts: Vec<&str> = input.split_whitespace().collect();
        let Some(manager) = self.agent.relationship_manager() else {
            println!("Relationship memory is not configured.");
            return;
        };
        let actor_id = match self.agent.actor_id() {
            Some(id) => id,
            None => {
                println!("No actor ID set. Use /actor set <id>");
                return;
            }
        };

        let _ = self.agent.load_actor_relationship().await;

        match parts.get(1).map(|s| s.to_lowercase()).as_deref() {
            None | Some("") => {
                let relationship = manager.get_or_create(&actor_id, None);
                println!("Relationship for actor {}:", actor_id);
                println!("  agent_to_actor:");
                let mut dimensions: Vec<_> = relationship.dimensions.iter().collect();
                dimensions.sort_by(|a, b| a.0.cmp(b.0));
                for (name, value) in dimensions {
                    println!("    {}: {:.2}", name, value);
                }
                if !relationship.perceived_actor_to_agent.is_empty() {
                    println!("  perceived_actor_to_agent:");
                    let mut perceived: Vec<_> =
                        relationship.perceived_actor_to_agent.iter().collect();
                    perceived.sort_by(|a, b| a.0.cmp(b.0));
                    for (name, value) in perceived {
                        println!("    {}: {:.2}", name, value);
                    }
                    println!("  derived_mutual:");
                    let mutual = relationship.mutual_dimensions();
                    let mut mutual_dims: Vec<_> = mutual.iter().collect();
                    mutual_dims.sort_by(|a, b| a.0.cmp(b.0));
                    for (name, value) in mutual_dims {
                        println!("    {}: {:.2}", name, value);
                    }
                }
                println!("  interactions: {}", relationship.interaction_count);
                println!("  notable events: {}", relationship.notable_events.len());
            }
            Some("events") => {
                let relationship = manager.get_or_create(&actor_id, None);
                if relationship.notable_events.is_empty() {
                    println!("No notable relationship events for actor: {}", actor_id);
                    return;
                }
                println!("Relationship events for actor {}:", actor_id);
                for event in &relationship.notable_events {
                    println!(
                        "  [{}] ({:.2}) {}",
                        event.timestamp.to_rfc3339(),
                        event.significance,
                        event.description
                    );
                }
            }
            Some("actors") => {
                let actors = manager.list_actors();
                if actors.is_empty() {
                    println!("No loaded relationship actors.");
                } else {
                    println!("Relationship actors:");
                    for actor in actors {
                        println!("  {}", actor);
                    }
                }
            }
            Some("set") => {
                let dimension = match parts.get(2) {
                    Some(d) => *d,
                    None => {
                        println!("Usage: /relationship set <dimension> <delta> [reason]");
                        return;
                    }
                };
                let delta = match parts.get(3).and_then(|s| s.parse::<f64>().ok()) {
                    Some(v) => v,
                    None => {
                        println!("Usage: /relationship set <dimension> <delta> [reason]");
                        return;
                    }
                };
                let reason = if parts.len() > 4 {
                    Some(parts[4..].join(" "))
                } else {
                    None
                };
                match self
                    .agent
                    .update_relationship_dimension(dimension, delta, reason.as_deref())
                    .await
                {
                    Ok(change) => println!(
                        "Updated {} {}: {:.2} -> {:.2} ({:+.2})",
                        change.perspective,
                        change.dimension,
                        change.previous,
                        change.current,
                        change.delta
                    ),
                    Err(e) => eprintln!("[Error] Failed to update relationship: {}", e),
                }
            }
            Some("setp") => {
                let perspective = match parts.get(2) {
                    Some(value) => match parse_relationship_perspective(value) {
                        Ok(p) => p,
                        Err(e) => {
                            println!("{}", e);
                            println!(
                                "Usage: /relationship setp <perspective> <dimension> <delta> [reason]"
                            );
                            return;
                        }
                    },
                    None => {
                        println!(
                            "Usage: /relationship setp <perspective> <dimension> <delta> [reason]"
                        );
                        return;
                    }
                };
                let dimension = match parts.get(3) {
                    Some(d) => *d,
                    None => {
                        println!(
                            "Usage: /relationship setp <perspective> <dimension> <delta> [reason]"
                        );
                        return;
                    }
                };
                let delta = match parts.get(4).and_then(|s| s.parse::<f64>().ok()) {
                    Some(v) => v,
                    None => {
                        println!(
                            "Usage: /relationship setp <perspective> <dimension> <delta> [reason]"
                        );
                        return;
                    }
                };
                let reason = if parts.len() > 5 {
                    Some(parts[5..].join(" "))
                } else {
                    None
                };
                match self
                    .agent
                    .update_relationship_dimension_for_perspective(
                        perspective,
                        dimension,
                        delta,
                        reason.as_deref(),
                    )
                    .await
                {
                    Ok(change) => println!(
                        "Updated {} {}: {:.2} -> {:.2} ({:+.2})",
                        change.perspective,
                        change.dimension,
                        change.previous,
                        change.current,
                        change.delta
                    ),
                    Err(e) => eprintln!("[Error] Failed to update relationship: {}", e),
                }
            }
            Some(other) => println!(
                "Unknown relationship command: {}. Use: /relationship, /relationship events, /relationship actors, /relationship set, /relationship setp",
                other
            ),
        }
    }

    async fn handle_facts(&self, input: &str) {
        let parts: Vec<&str> = input.split_whitespace().collect();

        match parts.get(1).map(|s| s.to_lowercase()).as_deref() {
            Some("extract") => {
                let n: usize = parts.get(2).and_then(|s| s.parse().ok()).unwrap_or(10);

                match self.agent.extract_facts(n).await {
                    Ok(facts) => {
                        if facts.is_empty() {
                            println!("No new facts extracted.");
                        } else {
                            println!("Extracted {} facts:", facts.len());
                            for fact in &facts {
                                println!(
                                    "  [{}] {} (confidence: {:.2})",
                                    fact.category, fact.content, fact.confidence
                                );
                            }
                        }
                    }
                    Err(e) => eprintln!("[Error] Fact extraction failed: {}", e),
                }
            }
            _ => {
                // Default: show current actor facts (alias for /actor facts).
                let facts = self.agent.actor_facts();
                if facts.is_empty() {
                    println!("No facts stored for current actor.");
                } else {
                    println!("Facts ({}):", facts.len());
                    for fact in &facts {
                        println!(
                            "  [{}] {} (confidence: {:.2})",
                            fact.category, fact.content, fact.confidence
                        );
                    }
                }
            }
        }
    }

    async fn print_memory_status(&self) {
        let snapshot = match self.agent.memory_context().await {
            Ok(s) => s,
            Err(e) => {
                eprintln!("[Error] Failed to read memory: {}\n", e);
                return;
            }
        };

        let msg_count = snapshot.messages.len();
        let has_summary = snapshot.summary.is_some();

        println!("\n--- Memory Status ---");

        // Message counts
        if has_summary {
            println!("  Messages: {} recent + summary", msg_count);
        } else {
            println!("  Messages: {}", msg_count);
        }

        // Summary info
        if let Some(ref summary) = snapshot.summary {
            let tokens = estimate_tokens(summary);
            let preview = preview_text(summary, 80);
            println!("  Summary:  {} tokens", tokens);
            println!("            \"{}\"", preview);
        } else {
            println!("  Summary:  none");
        }

        // Token budget display
        if let Some(budget) = self.agent.memory_token_budget() {
            let recent_tokens: u32 = snapshot.messages.iter().map(estimate_message_tokens).sum();
            let summary_tokens = snapshot
                .summary
                .as_ref()
                .map(|s| estimate_tokens(s))
                .unwrap_or(0);
            let relationship_text = self.agent.relationship_memory_text().unwrap_or_default();
            let relationship_tokens = if relationship_text.is_empty() {
                0
            } else {
                estimate_tokens(&relationship_text)
            };
            let used = snapshot.estimated_tokens();
            let pct = if budget.total > 0 {
                used as f64 / budget.total as f64 * 100.0
            } else {
                0.0
            };

            println!();
            println!(
                "  Managed conversation budget (estimated tokens, including incomplete history):"
            );
            println!(
                "    Total:           {:>5} / {:>5} ({:.1}%)",
                used, budget.total, pct
            );

            let s_pct = if budget.allocation.summary > 0 {
                summary_tokens as f64 / budget.allocation.summary as f64 * 100.0
            } else {
                0.0
            };
            println!(
                "    Summary:         {:>5} / {:>5} ({:.1}%)",
                summary_tokens, budget.allocation.summary, s_pct
            );

            let r_pct = if budget.allocation.recent_messages > 0 {
                recent_tokens as f64 / budget.allocation.recent_messages as f64 * 100.0
            } else {
                0.0
            };
            println!(
                "    Recent messages: {:>5} / {:>5} ({:.1}%)",
                recent_tokens, budget.allocation.recent_messages, r_pct
            );

            let facts_count = self.agent.actor_facts().len();
            let facts_tokens: u32 = self
                .agent
                .actor_facts()
                .iter()
                .map(|f| (f.content.len() as u32 / 4) + 10)
                .sum();
            println!("    Overflow:        {:?}", budget.overflow_strategy);
            println!("    Warning at:      {}%", budget.warn_at_percent);

            if facts_count > 0 {
                println!();
                println!(
                    "  Actor Facts (separate): {} cached, ~{} tokens",
                    facts_count, facts_tokens
                );
            }
            if relationship_tokens > 0 {
                println!(
                    "  Relationship prompt (separate): ~{} tokens",
                    relationship_tokens
                );
            }
        }

        // Show actor and facts info even without token budget.
        if self.agent.memory_token_budget().is_none() {
            let actor = self.agent.actor_id();
            let facts = self.agent.actor_facts();
            if actor.is_some() || !facts.is_empty() {
                println!();
                if let Some(ref id) = actor {
                    println!("  Actor: {}", id);
                }
                if !facts.is_empty() {
                    println!("  Facts: {} stored", facts.len());
                    for fact in facts.iter().take(5) {
                        println!(
                            "    [{}] {} ({:.2})",
                            fact.category, fact.content, fact.confidence
                        );
                    }
                    if facts.len() > 5 {
                        println!("    ... +{} more", facts.len() - 5);
                    }
                }
            }
        }

        println!("---------------------\n");
    }

    fn response_text(&self, response: &AgentResponse) -> String {
        let mut text = format!("\nAgent: {}\n", response.content);

        if self.config.show_tool_calls
            && let Some(ref calls) = response.tool_calls
            && !calls.is_empty()
        {
            let names: Vec<&str> = calls.iter().map(|t| t.name.as_str()).collect();
            text.push_str(&format!("  Tools used: {}\n", names.join(", ")));
        }
        text
    }
}

// Command parsing helpers

pub(crate) enum SaveScope {
    All,
    SelfOnly,
    Agent(String),
}

/// Parse /save and /load arguments into (scope, session_name).
pub(crate) fn parse_save_load_args(input: &str) -> Option<(SaveScope, String)> {
    let parts: Vec<&str> = input.split_whitespace().collect();
    // parts[0] = "/save" or "/load"
    match parts.get(1).map(|s| s.to_lowercase()).as_deref() {
        None => Some((SaveScope::All, "default".to_string())),
        Some("self") => {
            let name = parts.get(2).unwrap_or(&"default").to_string();
            Some((SaveScope::SelfOnly, name))
        }
        Some("agent") => {
            let id = match parts.get(2) {
                Some(id) if !id.is_empty() => id.to_string(),
                _ => {
                    eprintln!("Usage: {} agent <id> [name]", parts[0]);
                    return None;
                }
            };
            let name = parts
                .get(3)
                .map(|s| s.to_string())
                .unwrap_or_else(|| id.clone());
            Some((SaveScope::Agent(id), name))
        }
        Some(name) => Some((SaveScope::All, name.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TaskObserver {
        starts: std::sync::atomic::AtomicUsize,
        results: std::sync::Mutex<Vec<(String, ai_agents::TaskRunStatus)>>,
    }

    #[async_trait::async_trait]
    impl CliTaskObserver for TaskObserver {
        async fn before_task(&self) -> Result<(), String> {
            self.starts
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        }

        async fn after_task(&self, result: Option<&TaskRunResult>) -> Option<String> {
            let run = &result.expect("acknowledged task result").run;
            self.results
                .lock()
                .unwrap()
                .push((run.key.run_id.clone(), run.status));
            Some("observer report\n".into())
        }
    }

    struct TaskProvider;

    #[async_trait::async_trait]
    impl ai_agents::llm::LLMProvider for TaskProvider {
        async fn complete(
            &self,
            _: &[ai_agents::llm::ChatMessage],
            _: Option<&ai_agents::llm::LLMConfig>,
        ) -> Result<ai_agents::llm::LLMResponse, ai_agents::llm::LLMError> {
            Ok(ai_agents::llm::LLMResponse::new(
                "done",
                ai_agents::llm::FinishReason::Stop,
            ))
        }

        async fn complete_stream(
            &self,
            _: &[ai_agents::llm::ChatMessage],
            _: Option<&ai_agents::llm::LLMConfig>,
        ) -> Result<
            Box<
                dyn futures::Stream<
                        Item = Result<ai_agents::llm::LLMChunk, ai_agents::llm::LLMError>,
                    > + Unpin
                    + Send,
            >,
            ai_agents::llm::LLMError,
        > {
            Err(ai_agents::llm::LLMError::Config("unexpected stream".into()))
        }

        fn provider_name(&self) -> &str {
            "task-observer-test"
        }
        fn supports(&self, _: ai_agents::llm::LLMFeature) -> bool {
            false
        }
    }

    #[tokio::test]
    async fn ordinary_manifest_partial_save_and_reserved_delete_preserve_foreign_sessions() {
        use ai_agents::{
            AgentBuilder, AgentSnapshot, AgentStorage, SqliteStorage,
            spawner::{AgentRegistry, AgentSpawner, NamespacedStorage, SpawnedAgent},
        };
        use std::sync::Arc;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("shared.db");
        let db = Arc::new(SqliteStorage::new(path.to_str().unwrap()).await.unwrap());
        let registry = Arc::new(AgentRegistry::new());
        for id in ["ok", "blocked"] {
            let spec = ai_agents::spec::AgentSpec {
                name: id.into(),
                system_prompt: "base".into(),
                ..Default::default()
            };
            let child = AgentBuilder::new()
                .system_prompt("base")
                .llm(Arc::new(TaskProvider))
                .storage(Arc::new(NamespacedStorage::new(db.clone(), id)))
                .build()
                .unwrap();
            registry
                .register(SpawnedAgent::from_runtime(id.into(), child, spec))
                .await
                .unwrap();
        }
        let parent = AgentBuilder::new()
            .system_prompt("base")
            .llm(Arc::new(TaskProvider))
            .storage(db.clone())
            .build()
            .unwrap()
            .with_spawner_handles(
                Arc::new(AgentSpawner::new().with_shared_storage(db.clone())),
                registry,
            );
        let repl = CliRepl::new(parent);
        let key = "a7ns1_session_626c6f636b6564_726576696577";
        let mut foreign = AgentSnapshot::new("foreign".into());
        foreign.spawned_agents = Some(vec![ai_agents::SpawnedAgentEntry {
            id: "ok".into(),
            name: "ok".into(),
            spec_yaml: String::new(),
        }]);
        db.save(key, &foreign).await.unwrap();
        let child = NamespacedStorage::new(db.clone(), "ok");
        child
            .save(key, &AgentSnapshot::new("nested".into()))
            .await
            .unwrap();
        repl.save_all("review").await;
        repl.handle_delete(&format!("/delete {key}")).await;
        db.close().await;
        let db = Arc::new(SqliteStorage::new(path.to_str().unwrap()).await.unwrap());
        let child = NamespacedStorage::new(db.clone(), "ok");
        assert_eq!(
            db.load("review")
                .await
                .unwrap()
                .unwrap()
                .spawned_agents
                .unwrap()
                .len(),
            2
        );
        assert!(child.load("review").await.unwrap().is_some());
        assert_eq!(child.load(key).await.unwrap().unwrap().agent_id, "nested");
        assert_eq!(db.load(key).await.unwrap().unwrap().agent_id, "foreign");
        db.close().await;
    }

    #[tokio::test]
    async fn plain_idle_delivery_rechecks_before_write_without_input() {
        use crate::session::{FrontendSession, Input, Output, write_notice};
        use ai_agents::autonomy::{
            DeliveryRecipient, HostRevisionSource, IndependentWorkHost, WorkOperation, WorkStatus,
        };
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };
        struct Policy(AtomicBool);
        impl HostRevisionSource for Policy {
            fn revision(&self) -> ai_agents::Result<String> {
                Ok("immutable".into())
            }
        }
        impl DeliveryRecipient for Policy {
            fn authorize(
                &self,
                _: ai_agents::ConversationInfo,
                _: Option<&str>,
                _: Option<WorkStatus>,
            ) -> bool {
                self.0.load(Ordering::SeqCst)
            }
            fn disclosure_revision(&self, _: WorkStatus) -> u64 {
                0
            }
        }
        for revoke in [false, true] {
            let scenario = async {
                let agent = Arc::new(
                    ai_agents::AgentBuilder::new()
                        .system_prompt("foreground")
                        .llm(Arc::new(TaskProvider))
                        .build()
                        .unwrap(),
                );
                let host = Arc::new(
                    IndependentWorkHost::new(
                        agent.clone(),
                        ai_agents::llm::SharedBudget::new(Default::default()).unwrap(),
                        1,
                        1,
                    )
                    .unwrap(),
                );
                let policy = Arc::new(Policy(AtomicBool::new(true)));
                let session = host.connect_delivery(policy.clone(), 1).unwrap();
                let repl = CliRepl::with_delivery(agent, session).unwrap();
                let (io, input, mut output) = FrontendSession::embedded();
                let yaml = "name: Work\nsystem_prompt: Read\nautonomy:\n  enabled: true\n  completion: {response_not_empty: true}\n";
                let worker = host
                    .worker_builder(ai_agents::AgentBuilder::from_yaml(yaml).unwrap())
                    .llm(Arc::new(TaskProvider))
                    .build_task_host()
                    .await
                    .unwrap();
                let reader = async {
                    let mut started = false;
                    let mut received = false;
                    let mut bytes = Vec::new();
                    while let Some(message) = output.recv().await {
                        match message {
                            Output::Flush(ack) => {
                                let _ = ack.send(());
                                if !started {
                                    started = true;
                                    let goal = host
                                        .delivery_goal(
                                            None,
                                            std::time::Instant::now()
                                                + std::time::Duration::from_secs(30),
                                        )
                                        .unwrap();
                                    let id = host
                                        .submit(
                                            "work",
                                            WorkOperation::Task {
                                                runner: worker.task_runner().unwrap(),
                                                objective: "private objective".into(),
                                            },
                                            policy.clone(),
                                        )
                                        .unwrap();
                                    host.bind_delivery(goal, id).unwrap();
                                }
                            }
                            Output::Notice(endpoint, notice) => {
                                assert!(!received);
                                received = true;
                                policy.0.store(!revoke, Ordering::SeqCst);
                                write_notice(&mut bytes, endpoint, notice).unwrap();
                                input
                                    .send(Input::Line("next question".into()))
                                    .await
                                    .unwrap();
                            }
                            Output::Text(line) if line.contains("done") => {
                                input.send(Input::Line("/quit".into())).await.unwrap();
                            }
                            _ => (),
                        }
                    }
                    assert!(received);
                    let text = String::from_utf8(bytes).unwrap();
                    assert_eq!(
                        text.contains("Execution: Completed - no verified report"),
                        !revoke
                    );
                    assert!(!text.contains("private objective"));
                    if revoke {
                        assert!(text.is_empty());
                    }
                };
                let (result, ()) = tokio::join!(repl.run_with_io(io), reader);
                result.unwrap();
                assert_eq!(host.budget().snapshot().llm_calls, 2);
                assert!(host.shutdown().await.is_empty());
            };
            tokio::time::timeout(std::time::Duration::from_secs(10), scenario)
                .await
                .unwrap();
        }
    }

    #[tokio::test]
    async fn new_session_plain_commands_are_local_and_distinct_from_sessions() {
        use crate::session::{FrontendSession, Input, Output};
        use ai_agents::Agent;
        assert!(ConversationCommand::parse("/sessions").is_none());
        let agent = ai_agents::AgentBuilder::new()
            .system_prompt("test")
            .llm(std::sync::Arc::new(TaskProvider))
            .build()
            .unwrap();
        agent.chat("before").await.unwrap();
        let old = agent.session_info();
        let repl = CliRepl::new(agent);
        let live = repl.agent.clone();
        let (io, input, mut output) = FrontendSession::embedded();
        for command in [
            "/new extra",
            "/session info",
            "/new",
            "/session info",
            "/quit",
        ] {
            input.send(Input::Line(command.into())).await.unwrap();
        }
        let reader = async move {
            let mut text = String::new();
            while let Some(event) = output.recv().await {
                match event {
                    Output::Flush(ack) => {
                        let _ = ack.send(());
                    }
                    Output::Text(s) => text.push_str(&s),
                    _ => {}
                }
            }
            text
        };
        let (result, output) = tokio::join!(repl.run_with_io(io), reader);
        result.unwrap();
        let new = live.session_info();
        assert_eq!(new.generation, old.generation + 1);
        assert_eq!(new.message_count, 0);
        assert!(output.contains("Usage: /new"));
        assert!(output.contains(&old.id.to_string()) && output.contains(&new.id.to_string()));
        assert!(output.contains("Messages: 2") && output.contains("Messages: 0"));
    }

    #[tokio::test]
    async fn task_observer_sees_each_explicit_foreground_task_once() {
        use crate::session::{FrontendSession, Input, Output};
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };
        use std::time::Duration;
        let (io, input, mut output) = FrontendSession::embedded();
        let agent = ai_agents::AgentBuilder::from_yaml("name: ObserverTest\nsystem_prompt: Answer.\ntools: []\nautonomy:\n  enabled: true\n  completion: {response_not_empty: true}\n")
            .unwrap().llm(Arc::new(TaskProvider)).build_task_host().await.unwrap();
        let observer = Arc::new(TaskObserver {
            starts: AtomicUsize::new(0),
            results: std::sync::Mutex::new(Vec::new()),
        });
        let driver = CliRepl::new(agent)
            .task_observer(observer.clone())
            .run_with_io(io);
        let (text_tx, mut texts) = tokio::sync::mpsc::unbounded_channel();
        let collector = tokio::spawn(async move {
            while let Some(output) = output.recv().await {
                match output {
                    Output::Flush(ack) => {
                        let _ = ack.send(());
                    }
                    Output::Text(text) => {
                        let _ = text_tx.send(text);
                    }
                    _ => {}
                }
            }
        });
        let user = async {
            for objective in ["first", "second"] {
                input
                    .send(Input::Line(format!("/task run {objective}")))
                    .await
                    .unwrap();
                while let Some(text) = texts.recv().await {
                    if text.contains("observer report") {
                        break;
                    }
                }
            }
            input.send(Input::Line("/quit".into())).await.unwrap();
        };
        tokio::time::timeout(Duration::from_secs(40), async {
            let (result, ()) = tokio::join!(driver, user);
            result.unwrap();
        })
        .await
        .expect("foreground tasks timed out");
        collector.await.unwrap();
        assert_eq!(observer.starts.load(Ordering::SeqCst), 2);
        let results = observer.results.lock().unwrap();
        assert_eq!(results.len(), 2);
        assert_ne!(results[0].0, results[1].0);
        assert!(
            results
                .iter()
                .all(|(_, status)| *status == ai_agents::TaskRunStatus::Completed)
        );
    }

    #[test]
    fn terminal_error_is_not_followed_by_incomplete_eof_output() {
        let mut output = Vec::new();

        write_stream_error(&mut output, "failed").unwrap();
        report_stream_outcome(&mut output, StreamDriveOutcome::TerminalError).unwrap();

        let rendered = String::from_utf8(output).unwrap();
        assert_eq!(rendered.matches("[Stream Error:").count(), 1);
        assert!(rendered.contains("failed"));
        assert!(!rendered.contains(INCOMPLETE_STREAM_ERROR));
    }

    #[test]
    fn incomplete_eof_writes_one_explicit_error() {
        let mut output = Vec::new();

        report_stream_outcome(&mut output, StreamDriveOutcome::IncompleteEof).unwrap();

        let rendered = String::from_utf8(output).unwrap();
        assert_eq!(rendered.matches("[Stream Error:").count(), 1);
        assert!(rendered.contains(INCOMPLETE_STREAM_ERROR));
    }

    #[test]
    fn successful_or_cancelled_streams_add_no_terminal_error() {
        for outcome in [
            StreamDriveOutcome::Final,
            StreamDriveOutcome::TerminalError,
            StreamDriveOutcome::ConsumerClosed,
        ] {
            let mut output = Vec::new();

            report_stream_outcome(&mut output, outcome).unwrap();

            assert!(output.is_empty());
        }
    }
}
