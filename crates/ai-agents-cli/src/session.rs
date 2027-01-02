//! Terminal-independent foreground I/O adapter; execution authority remains in the runtime controller.

use ai_agents::autonomy::{ExternalSignal, TaskResumeInput, TaskRunLimits};
use ai_agents::tools::{QuestionHandler, QuestionRequest, QuestionResponse};
use ai_agents::{
    AgentResponse, AgentStreamEvent, ApprovalHandler, ApprovalRequest, ApprovalResult,
    RuntimeAgent, TaskHostInteraction, TaskHostPrompt, TaskHostRun, TaskHostSession,
    TaskRunDisplay, TaskRunResult, TaskRunStatus, TaskStreamOperation,
};
use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use futures::{StreamExt, future::BoxFuture, stream::FuturesUnordered};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashSet, VecDeque},
    future::Future,
    io::{self, BufRead, IsTerminal, Read, Write},
    sync::Arc,
};
use tokio::sync::{mpsc, oneshot};

use crate::attachments::Submission;
const INPUT_BYTES: usize = 65_536;

pub(crate) enum Input {
    Submit {
        generation: u64,
        submission: Submission,
    },
    UiLine {
        generation: u64,
        line: String,
    },
    Reply {
        id: u64,
        line: String,
    },
    Line(String),
    // Plain terminal paste is data only, never a control or a queued reply.
    Paste(String),
    Eof,
    Error,
}
pub(crate) enum Output {
    Dashboard(crate::dashboard::Request),
    // Never put an already disclosed report in the bounded terminal queue.
    Notice(
        std::sync::Weak<ai_agents::autonomy::DeliverySession>,
        ai_agents::autonomy::DeliveryNotice,
    ),
    Accepted(u64),
    Prompt {
        id: u64,
        text: String,
        question: Option<QuestionRequest>,
    },
    PromptClosed(u64),
    View {
        display: Box<TaskRunDisplay>,
        details: Option<(u64, ai_agents::TaskHostDetails)>,
    },
    Result {
        generation: u64,
        result: Box<SessionResult>,
    },
    #[cfg(target_os = "linux")]
    Control {
        generation: u64,
        message: String,
    },
    Rejected {
        generation: u64,
        message: String,
    },
    Text(String),
    Diagnostic(String),
    Flush(oneshot::Sender<()>),
}
// Output admission follows queueing and acquiring stdout. A flush confirms the write, not receipt.
pub(crate) fn write_notice(
    writer: &mut impl Write,
    endpoint: std::sync::Weak<ai_agents::autonomy::DeliverySession>,
    notice: ai_agents::autonomy::DeliveryNotice,
) -> io::Result<()> {
    if let Some(connection) = endpoint.upgrade()
        && let Ok((attempt, text)) = connection.present(notice)
    {
        writeln!(writer, "\n[Work] {text}")?;
        writer.flush()?;
        let _ = connection.displayed(attempt);
    }
    Ok(())
}

enum Callback {
    Approval(ApprovalRequest, oneshot::Sender<ApprovalResult>),
    Question(QuestionRequest, oneshot::Sender<QuestionResponse>),
}

/// One input bridge is shared by ordinary callback UI; task responses never enter this callback protocol.
#[derive(Clone)]
pub(crate) struct InputBridge {
    // A negative result rules out interactive image commands without probing a pipe during a pending read.
    pub(crate) terminal_input: bool,
    tx: mpsc::Sender<Callback>,
    show_context: Arc<std::sync::atomic::AtomicBool>,
    auto_approval: Arc<std::sync::atomic::AtomicU8>,
}
impl InputBridge {
    pub(crate) fn set_auto_approval(&self, decision: Option<bool>) {
        self.auto_approval.store(
            match decision {
                None => 0,
                Some(true) => 1,
                Some(false) => 2,
            },
            std::sync::atomic::Ordering::Release,
        );
    }
    pub(crate) fn set_show_context(&self, available: bool) {
        self.show_context
            .store(available, std::sync::atomic::Ordering::Release);
    }
}
#[async_trait]
impl ApprovalHandler for InputBridge {
    async fn request_approval(&self, request: ApprovalRequest) -> ApprovalResult {
        match self
            .auto_approval
            .load(std::sync::atomic::Ordering::Acquire)
        {
            1 => return ApprovalResult::approved(),
            2 => return ApprovalResult::rejected(None),
            _ => {}
        }
        let (tx, rx) = oneshot::channel();
        if self.tx.send(Callback::Approval(request, tx)).await.is_err() {
            return ApprovalResult::rejected(None);
        }
        rx.await.unwrap_or_else(|_| ApprovalResult::rejected(None))
    }
}
#[async_trait]
impl QuestionHandler for InputBridge {
    async fn ask_question(&self, request: QuestionRequest) -> QuestionResponse {
        let (tx, rx) = oneshot::channel();
        if self.tx.send(Callback::Question(request, tx)).await.is_err() {
            return unavailable_question();
        }
        rx.await.unwrap_or_else(|_| unavailable_question())
    }
}
fn unavailable_question() -> QuestionResponse {
    QuestionResponse {
        answered: false,
        selected: vec![],
        other_text: None,
        timed_out: false,
        unavailable: true,
    }
}

/// Bounded display forwarding is independent of exact task results and backpressures the original foreground future.
pub(crate) type DisplaySender = mpsc::Sender<String>;
#[derive(Debug)]
pub(crate) struct ProtectedSession;
impl std::fmt::Display for ProtectedSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("foreground task ownership remains protected; inspect before recovery or further execution")
    }
}
impl std::error::Error for ProtectedSession {}
#[derive(Debug)]
struct InputRejection(String);
impl std::fmt::Display for InputRejection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for InputRejection {}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ConversationCommand {
    New,
    Info,
    Invalid,
}

impl ConversationCommand {
    // Match whole tokens: /sessions lists stored sessions, and malformed commands must not reach the model.
    pub(crate) fn parse(line: &str) -> Option<Self> {
        let mut words = line.split_whitespace();
        let command = words.next()?;
        if command.eq_ignore_ascii_case("/new") {
            return Some(if words.next().is_none() {
                Self::New
            } else {
                Self::Invalid
            });
        }
        if !command.eq_ignore_ascii_case("/session") {
            return None;
        }
        Some(
            if words.next().is_some_and(|s| s.eq_ignore_ascii_case("info"))
                && words.next().is_none()
            {
                Self::Info
            } else {
                Self::Invalid
            },
        )
    }

    pub(crate) async fn execute(
        self,
        agent: &RuntimeAgent,
        dialog: &crate::image_save::SaveDialog,
    ) -> Result<String> {
        match self {
            Self::New => {
                if dialog.pending() {
                    bail!("Finish or cancel the pending save first");
                }
                agent.start_new_session().await?;
                Ok("New conversation started. Previous unsaved history was cleared.".into())
            }
            Self::Info => {
                let info = agent.session_info();
                Ok(format!(
                    "Session: {}\nGeneration: {}\nStorage binding: {}\nMessages: {}",
                    info.id,
                    info.generation,
                    if info.storage_bound { "yes" } else { "no" },
                    info.message_count
                ))
            }
            Self::Invalid => bail!("Usage: /new or /session info"),
        }
    }
}

pub(crate) enum OperationResult {
    Chat(AgentResponse),
    Task(Box<TaskRunResult>),
}
pub(crate) type RestoredTask = (Arc<ai_agents::autonomy::AutonomyRunner>, TaskRunResult);
pub(crate) struct SessionResult {
    pub primary: OperationResult,
    pub results: BTreeMap<String, TaskRunResult>,
    pub quit: bool,
    pub prepared_pauses: BTreeMap<String, u64>,
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Endpoint {
    Open,
    Closed,
    Shutdown,
}

struct TaskPrompt {
    run: TaskHostRun,
    interaction: TaskHostInteraction,
}
enum Prompt {
    Task(Box<TaskPrompt>),
    Callback(Callback),
}
struct View {
    restart_prepared: bool,
    details: Option<(u64, ai_agents::TaskHostDetails)>,
    run: TaskHostRun,
    display: TaskRunDisplay,
    interaction: Option<TaskHostInteraction>,
}
type Control = BoxFuture<'static, (String, Result<Option<TaskRunResult>>)>;
type InputResponse = std::result::Result<Option<(String, Control)>, (Box<Prompt>, anyhow::Error)>;

/// Owns only terminal input/output and polling, not task state, execution ordering, admission or cleanup semantics.
pub(crate) struct FrontendSession {
    pub(crate) dashboard: Option<Arc<crate::dashboard::Dashboard>>,
    pub(crate) usage_warning: crate::dashboard::Warnings,
    pub(crate) conversation_commands: bool,
    pub(crate) delivery: Option<Arc<ai_agents::autonomy::DeliverySession>>,
    #[cfg(target_os = "linux")]
    pub(crate) repository_host: bool,
    #[cfg(target_os = "linux")]
    pub(crate) investigations: Option<Arc<crate::repository::investigations::Desk>>,
    #[cfg(target_os = "linux")]
    pub(crate) permissions: Option<Arc<crate::repository::permissions::Controller>>,
    pub(crate) task_observer: Option<Arc<dyn crate::CliTaskObserver>>,
    input: mpsc::Receiver<Input>,
    ui: bool,
    ui_generation: u64,
    endpoint: Option<tokio::sync::watch::Receiver<Endpoint>>,
    prompt_sequence: u64,
    queued: VecDeque<String>,
    callbacks: mpsc::Receiver<Callback>,
    bridge: Arc<InputBridge>,
    eof: bool,
    json: bool,
    output: mpsc::Sender<Output>,
    output_failed: mpsc::Receiver<()>,
    suppressed_output: bool,
    interrupt: std::pin::Pin<Box<dyn Future<Output = io::Result<()>> + Send>>,
}

#[cfg(target_os = "linux")]
pub(crate) struct RepositoryPaste;

#[cfg(target_os = "linux")]
impl RepositoryPaste {
    pub(crate) fn start(enabled: bool) -> io::Result<Option<Self>> {
        if !enabled {
            return Ok(None);
        }
        crossterm::execute!(io::stdout(), crossterm::event::EnableBracketedPaste)?;
        Ok(Some(Self))
    }
}

#[cfg(target_os = "linux")]
impl Drop for RepositoryPaste {
    fn drop(&mut self) {
        let _ = crossterm::execute!(io::stdout(), crossterm::event::DisableBracketedPaste);
    }
}

// A paste can span many canonical terminal lines. Reject the entire frame, including a final partial control.
fn pasted_line(line: &str, inside: &mut bool) -> bool {
    let mut reject = *inside;
    for part in line.split('\x1b').skip(1) {
        if part.starts_with("[200~") || part.starts_with("[201~") {
            reject = true;
            *inside = part.starts_with("[200~");
        }
    }
    reject
}

impl FrontendSession {
    pub(crate) fn terminal(json: bool, input_available: bool) -> Self {
        Self::terminal_inner(json, input_available, false)
    }

    pub(crate) fn terminal_inner(json: bool, input_available: bool, protected: bool) -> Self {
        // On Windows, querying a synchronous pipe for terminal information can wait behind read_line.
        // Check before the reader starts; this is not a substitute for live disclosure or save approval.
        let terminal_input = input_available && io::stdin().is_terminal();
        let (tx, input) = mpsc::channel(16);
        if input_available {
            // The single read-only OS input thread cannot keep Tokio shutdown waiting for an uninterruptible stdin read.
            // It owns no runtime or work capability and stops when its bounded receiver disappears or EOF is observed.
            std::thread::spawn(move || {
                let stdin = io::stdin();
                let mut reader = stdin.lock();
                let mut inside = false;
                loop {
                    let mut line = String::new();
                    let read = reader
                        .by_ref()
                        .take((INPUT_BYTES + 1) as u64)
                        .read_line(&mut line);
                    let event = match read {
                        Ok(0) => Input::Eof,
                        Ok(_) if line.len() <= INPUT_BYTES => {
                            let text = line.trim_end_matches(['\r', '\n']);
                            let continued = inside;
                            if protected && pasted_line(text, &mut inside) {
                                if inside {
                                    continue;
                                }
                                let plain = text.replace("\x1b[200~", "").replace("\x1b[201~", "");
                                if continued
                                    || plain.trim_start().starts_with('/')
                                    || plain.chars().any(char::is_control)
                                {
                                    Input::Line("/permissions paste-rejected".into())
                                } else {
                                    Input::Paste(plain)
                                }
                            } else {
                                Input::Line(text.to_string())
                            }
                        }
                        _ => Input::Error,
                    };
                    let terminal = !matches!(event, Input::Line(_) | Input::Paste(_));
                    if tx.blocking_send(event).is_err() || terminal {
                        break;
                    }
                }
            });
        }
        let (output, mut writes) = mpsc::channel::<Output>(32);
        let (failed_tx, output_failed) = mpsc::channel(1);
        // A slow or closed output pipe never owns task polling or runtime locks.
        std::thread::spawn(move || {
            let stdout = io::stdout();
            while let Some(message) = writes.blocking_recv() {
                let text = match message {
                    Output::Dashboard(request) => {
                        request.refresh();
                        let mut writer = stdout.lock();
                        if let Some(text) = request.text()
                            && writer
                                .write_all(text.as_bytes())
                                .and_then(|_| writer.flush())
                                .is_err()
                        {
                            let _ = failed_tx.blocking_send(());
                            break;
                        }
                        continue;
                    }
                    Output::Notice(endpoint, notice) => {
                        let mut writer = stdout.lock();
                        if write_notice(&mut writer, endpoint, notice).is_err() {
                            let _ = failed_tx.blocking_send(());
                            break;
                        }
                        continue;
                    }
                    Output::Text(text) => text,
                    Output::Diagnostic(text) => {
                        if io::stderr()
                            .write_all(text.as_bytes())
                            .and_then(|_| io::stderr().flush())
                            .is_err()
                        {
                            let _ = failed_tx.blocking_send(());
                            break;
                        }
                        continue;
                    }
                    #[cfg(target_os = "linux")]
                    Output::Control { .. } => continue,
                    Output::Accepted(_)
                    | Output::Result { .. }
                    | Output::Rejected { .. }
                    | Output::Prompt { .. }
                    | Output::PromptClosed(_)
                    | Output::View { .. } => {
                        continue;
                    }
                    Output::Flush(ack) => {
                        let _ = ack.send(());
                        continue;
                    }
                };
                let mut writer = stdout.lock();
                if writer
                    .write_all(text.as_bytes())
                    .and_then(|_| writer.flush())
                    .is_err()
                {
                    let _ = failed_tx.blocking_send(());
                    break;
                }
            }
        });
        let (callback_tx, callbacks) = mpsc::channel(32);
        Self {
            input,
            usage_warning: Default::default(),
            dashboard: None,
            delivery: None,
            #[cfg(target_os = "linux")]
            investigations: None,
            #[cfg(target_os = "linux")]
            repository_host: false,
            ui: false,
            ui_generation: 0,
            endpoint: None,
            #[cfg(target_os = "linux")]
            permissions: None,
            task_observer: None,
            prompt_sequence: 0,
            queued: VecDeque::new(),
            callbacks,
            bridge: Arc::new(InputBridge {
                terminal_input,
                tx: callback_tx,
                show_context: Arc::new(std::sync::atomic::AtomicBool::new(true)),
                auto_approval: Arc::new(std::sync::atomic::AtomicU8::new(0)),
            }),
            eof: !input_available,
            json,
            output,
            output_failed,
            suppressed_output: false,
            conversation_commands: false,
            interrupt: Box::pin(tokio::signal::ctrl_c()),
        }
    }

    /// Creates bounded in-process transport without a stdin reader or terminal-writing worker.
    pub(crate) fn embedded() -> (Self, mpsc::Sender<Input>, mpsc::Receiver<Output>) {
        let (tx, input) = mpsc::channel(16);
        let (output, events) = mpsc::channel(32);
        let (_, output_failed) = mpsc::channel(1);
        let (callback_tx, callbacks) = mpsc::channel(32);
        (
            Self {
                input,
                ui: true,
                usage_warning: Default::default(),
                dashboard: None,
                delivery: None,
                ui_generation: 0,
                conversation_commands: false,
                #[cfg(target_os = "linux")]
                investigations: None,
                #[cfg(target_os = "linux")]
                repository_host: false,
                endpoint: None,
                #[cfg(target_os = "linux")]
                permissions: None,
                task_observer: None,
                prompt_sequence: 0,
                queued: VecDeque::new(),
                callbacks,
                bridge: Arc::new(InputBridge {
                    terminal_input: io::stdin().is_terminal(),
                    tx: callback_tx,
                    show_context: Arc::new(std::sync::atomic::AtomicBool::new(true)),
                    auto_approval: Arc::new(std::sync::atomic::AtomicU8::new(0)),
                }),
                eof: false,
                json: false,
                output,
                output_failed,
                suppressed_output: false,
                interrupt: Box::pin(tokio::signal::ctrl_c()),
            },
            tx,
            events,
        )
    }

    fn task_text(&self, task: &TaskPrompt) -> String {
        let text = render_task_prompt(task);
        #[cfg(target_os = "linux")]
        if let Some(offer) = self
            .permissions
            .as_ref()
            .and_then(|p| p.offer(&task.interaction))
        {
            return format!("{}{offer}Reply > ", text.trim_end_matches("Reply > "));
        }
        text
    }

    fn permission_reply<'a>(&self, prompt: Option<&Prompt>, line: &'a str) -> &'a str {
        #[cfg(target_os = "linux")]
        if let Some(Prompt::Task(task)) = prompt
            && self
                .permissions
                .as_ref()
                .is_some_and(|p| p.select(&task.interaction, line))
        {
            return "yes";
        }
        #[cfg(not(target_os = "linux"))]
        let _ = prompt;
        line
    }

    fn prompt_output(&mut self, prompt: &Prompt) -> Output {
        if let (Some(observer), Prompt::Task(task)) = (&self.task_observer, prompt) {
            observer.presenting(&task.interaction);
        }
        if !self.ui {
            return diagnostic(
                match prompt {
                    Prompt::Task(p) => self.task_text(p),
                    Prompt::Callback(c) => render_callback(
                        c,
                        self.bridge
                            .show_context
                            .load(std::sync::atomic::Ordering::Acquire),
                    ),
                },
                self.json,
            );
        }
        self.prompt_sequence = self.prompt_sequence.wrapping_add(1);
        let (text, question) = match prompt {
            Prompt::Task(p) => (
                self.task_text(p),
                match &p.interaction.prompt {
                    TaskHostPrompt::Question(q)
                        if p.interaction
                            .restoration_review
                            .as_ref()
                            .is_none_or(|r| r.approved) =>
                    {
                        Some(q.clone())
                    }
                    _ => None,
                },
            ),
            Prompt::Callback(c) => (
                render_callback(
                    c,
                    self.bridge
                        .show_context
                        .load(std::sync::atomic::Ordering::Acquire),
                ),
                match c {
                    Callback::Question(q, _) => Some(q.clone()),
                    _ => None,
                },
            ),
        };
        Output::Prompt {
            id: self.prompt_sequence,
            text,
            question,
        }
    }

    pub(crate) fn send_ui(&self, output: Output) -> BoxFuture<'static, Result<()>> {
        let tx = self.output.clone();
        Box::pin(async move {
            tx.send(output)
                .await
                .map_err(|_| anyhow::anyhow!("UI output closed; cleanup is not implied"))
        })
    }

    pub(crate) fn set_endpoint(&mut self, endpoint: tokio::sync::watch::Receiver<Endpoint>) {
        self.endpoint = Some(endpoint);
    }
    pub(crate) fn generation(&self) -> u64 {
        self.ui_generation
    }

    pub(crate) fn output_suppressed(&self) -> bool {
        self.suppressed_output
    }

    pub(crate) fn output_closed(&self) -> bool {
        self.output.is_closed()
    }

    pub(crate) fn bridge(&self) -> Arc<InputBridge> {
        self.bridge.clone()
    }

    pub(crate) fn write(&self, text: impl Into<String>) -> BoxFuture<'static, Result<()>> {
        let tx = self.output.clone();
        let text = text.into();
        Box::pin(async move {
            tx.send(Output::Text(text))
                .await
                .map_err(|_| anyhow::anyhow!("output unavailable; task cleanup is not implied"))
        })
    }

    pub(crate) async fn finish(&self) -> Result<()> {
        let (tx, rx) = oneshot::channel();
        self.output
            .send(Output::Flush(tx))
            .await
            .map_err(|_| anyhow::anyhow!("output unavailable"))?;
        rx.await.context("output flush was not acknowledged")
    }

    // Host-only observations must not prevent foreground shutdown; dropping them does not cancel task work.
    pub(crate) async fn observe<T>(&mut self, observation: impl Future<Output = T>) -> Option<T> {
        tokio::select! {
            result = observation => Some(result),
            _ = &mut self.interrupt => None,
        }
    }

    // Keep unavailable local controls out of model history and never reinterpret pasted controls as operator intent.
    #[cfg(target_os = "linux")]
    pub(crate) async fn explore_control(&mut self, line: &str) -> String {
        match &self.investigations {
            Some(desk) => desk.command(line).await,
            None => "[Explore] Not enabled; no input sent".into(),
        }
    }

    pub(crate) async fn next_line(&mut self) -> Result<Option<Submission>> {
        if let Some(line) = self.queued.pop_front() {
            return Ok(Some(line.into()));
        }
        if self.eof {
            return Ok(None);
        }
        let mut endpoint = self.endpoint.clone();
        if endpoint
            .as_ref()
            .is_some_and(|rx| *rx.borrow() != Endpoint::Open)
        {
            self.eof = true;
            return Ok(None);
        }
        let input = tokio::select! {
            _=async {endpoint.as_mut().unwrap().changed().await}, if endpoint.is_some()=>{self.eof=true;None},
            input=self.input.recv()=>input,
            _=&mut self.interrupt=>{self.eof=true;None},
        };
        match input {
            Some(Input::Submit {
                generation,
                submission,
            }) => {
                self.ui_generation = generation;
                Ok(Some(Submission {
                    literal: true,
                    ..submission
                }))
            }
            Some(Input::UiLine { generation, line }) => {
                self.ui_generation = generation;
                Ok(Some(line.into()))
            }
            Some(Input::Line(line) | Input::Paste(line)) => Ok(Some(line.into())),
            Some(Input::Reply { .. }) => Ok(Some(String::new().into())),
            Some(Input::Error) => {
                self.eof = true;
                bail!("stdin failed or input exceeds 64 KiB");
            }
            _ => {
                self.eof = true;
                Ok(None)
            }
        }
    }

    /// Polls the original operation and exact controls together, including ordinary parents waiting on independently hosted children.
    pub(crate) async fn drive<F>(
        &mut self,
        work: F,
        events: mpsc::Receiver<String>,
    ) -> Result<SessionResult>
    where
        F: Future<Output = Result<OperationResult>> + Send,
    {
        self.drive_observed(work, events, None).await
    }

    async fn drive_observed<F>(
        &mut self,
        work: F,
        events: mpsc::Receiver<String>,
        restored: Option<RestoredTask>,
    ) -> Result<SessionResult>
    where
        F: Future<Output = Result<OperationResult>> + Send,
    {
        // The opaque attribution tag is not a control or storage identity. Include callbacks and resumes.
        let window = self.dashboard.as_ref().and_then(|board| board.window());
        let delivery = self.delivery.clone();
        let operation = Box::pin(self.drive_inner(work, events, restored));
        let drive = async move {
            if let Some(delivery) = delivery {
                delivery.foreground(operation).await
            } else {
                operation.await
            }
        };
        if let Some(window) = window {
            ai_agents::observability::with_updated_observation_context(
                |ctx| ctx.with_tag("runtime.usage_scope", window),
                Box::pin(drive),
            )
            .await
        } else {
            drive.await
        }
    }

    // Startup uses the same foreground loop and exact controls; the restored runner remains an actual live owner throughout delivery.
    pub(crate) async fn drive_restored(&mut self, restored: RestoredTask) -> Result<SessionResult> {
        let initial = restored.1.clone();
        let (tx, rx) = mpsc::channel(1);
        drop(tx);
        self.drive_observed(
            async { Ok(OperationResult::Task(Box::new(initial))) },
            rx,
            Some(restored),
        )
        .await
    }

    // The optional initial result is an actual reconstructed operation, not a checkpoint or label adopted as execution authority.
    async fn drive_inner<F>(
        &mut self,
        work: F,
        mut events: mpsc::Receiver<String>,
        restored: Option<RestoredTask>,
    ) -> Result<SessionResult>
    where
        F: Future<Output = Result<OperationResult>> + Send,
    {
        // Register and retain the interrupt listener before admitting work; recreating it on every select can lose a signal between receivers.
        let early_signal = futures::future::poll_fn(|cx| {
            std::task::Poll::Ready(match self.interrupt.as_mut().poll(cx) {
                std::task::Poll::Ready(result) => Some(result),
                std::task::Poll::Pending => None,
            })
        })
        .await;
        if let Some(result) = early_signal {
            self.eof = true;
            self.interrupt = Box::pin(tokio::signal::ctrl_c());
            result?;
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "foreground interrupted before task admission",
            )
            .into());
        }
        let host = TaskHostSession::new(!self.eof || !self.queued.is_empty());
        if let Some((runner, result)) = restored {
            host.observe_result(runner, &result).await?;
        }
        let scoped = host.clone();
        let mut work = Box::pin(async move { scoped.scope(work).await });
        let mut primary = None;
        let mut controls = FuturesUnordered::<Control>::new();
        let (updates_tx, mut updates_rx) = mpsc::channel::<String>(32);
        let mut work_finished = false;
        let mut failed_runs = HashSet::<String>::new();
        let mut observation_tick = tokio::time::interval(std::time::Duration::from_millis(100));
        let mut busy = HashSet::<String>::new();
        let mut cancelled = HashSet::<String>::new();
        let mut results = BTreeMap::new();
        let mut views: Vec<View> = vec![];
        let mut refresh: Option<BoxFuture<'static, Result<Vec<View>>>> = None;
        let mut dirty = true;
        let mut presented: Option<Prompt> = None;
        let mut pending_output = None::<Output>;
        #[cfg(target_os = "linux")]
        let permission_input = !self.ui && self.permissions.as_ref().is_some_and(|c| c.interactive);
        #[cfg(not(target_os = "linux"))]
        let permission_input = false;
        let mut permission_notice = None::<Output>;
        let mut inspection_reply = None::<Output>;
        let mut stopping = false;
        let mut quit = false;
        let mut output_lost = false;
        let mut events_open = true;
        let mut operation_error = None;
        let mut input_closed = false;
        let output = self.output.clone();
        let mut endpoint = self.endpoint.clone();
        let mut visible_prompt = None;
        let mut sent_views = BTreeMap::new();
        loop {
            // Once shutdown begins, display backpressure must not hold execution or control futures hostage.
            // The read-only output worker may remain blocked, but it owns no runtime work and final delivery is explicitly suppressed.
            if stopping {
                pending_output = None;
                if let Some(Prompt::Callback(callback)) = presented.take() {
                    reject_callback(callback);
                }
            }
            let callback_closed = match &presented {
                Some(Prompt::Callback(Callback::Approval(_, tx))) => tx.is_closed(),
                Some(Prompt::Callback(Callback::Question(_, tx))) => tx.is_closed(),
                _ => false,
            };
            if callback_closed {
                presented = None;
            }
            if self.eof && self.queued.is_empty() && !input_closed {
                host.close_input();
                input_closed = true;
                dirty = true;
            }
            if dirty && refresh.is_none() {
                let session = host.clone();
                let ui = self.ui;
                refresh = Some(Box::pin(async move { inspect(&session, ui).await }));
                dirty = false;
            }
            if refresh.is_none() && !dirty {
                if let Some(Prompt::Task(prompt)) = &presented
                    && views.iter().any(|v| {
                        v.run.key.run_id == prompt.run.key.run_id
                            && v.display.summary.revision != prompt.interaction.revision
                    })
                {
                    presented = None;
                }
                if self.ui
                    && presented.is_none()
                    && pending_output.is_none()
                    && let Some(id) = visible_prompt.take()
                {
                    pending_output = Some(Output::PromptClosed(id));
                }
                for view in &mut views {
                    let id = view.run.key.run_id.clone();
                    if busy.contains(&id) || failed_runs.contains(&id) {
                        continue;
                    }
                    if view.display.summary.status == TaskRunStatus::Paused
                        && (view.run.published_revision() == Some(view.display.summary.revision)
                            || (view.display.summary.cancel_requested
                                && view.run.published_revision().is_some()))
                        && !(view.restart_prepared
                            && !stopping
                            && !view.display.summary.cancel_requested
                            && !host.interaction_available())
                        && (stopping
                            || !host.interaction_available()
                            || view.display.summary.cancel_requested)
                    {
                        let run = view.run.clone();
                        let revision = view.display.summary.revision;
                        let scoped = host.clone();
                        busy.insert(id.clone());
                        let cancel = stopping || view.display.summary.cancel_requested;
                        controls.push(Box::pin(async move {
                            let result = scoped
                                .scope(async {
                                    if cancel {
                                        run.runner.cancel_paused(&run.key.run_id, revision).await
                                    } else {
                                        run.runner
                                            .input_unavailable_paused(&run.key.run_id, revision)
                                            .await
                                    }
                                })
                                .await
                                .map(Some)
                                .map_err(Into::into);
                            (id, result)
                        }));
                        presented = None;
                    } else if stopping
                        && view.run.execution_admitted()
                        && view.display.summary.status == TaskRunStatus::Running
                        && cancelled.insert(id.clone())
                    {
                        let run = view.run.clone();
                        let scoped = host.clone();
                        busy.insert(id.clone());
                        controls.push(Box::pin(async move {
                            let result = scoped
                                .scope(run.runner.request_running_cancel(&run.key.run_id))
                                .await
                                .map(|_| None)
                                .map_err(Into::into);
                            (id, result)
                        }));
                    }
                }
                if presented.is_none()
                    && pending_output.is_none()
                    && host.interaction_available()
                    && !stopping
                    && let Some(view) = views
                        .iter_mut()
                        .find(|v| v.interaction.is_some() && !busy.contains(&v.run.key.run_id))
                {
                    let prompt = TaskPrompt {
                        run: view.run.clone(),
                        interaction: view.interaction.take().unwrap(),
                    };
                    let prompt = Prompt::Task(Box::new(prompt));
                    pending_output = Some(self.prompt_output(&prompt));
                    visible_prompt = Some(self.prompt_sequence);
                    presented = Some(prompt);
                }
                if !self.ui
                    && !stopping
                    && let Some(board) = &self.dashboard
                {
                    for view in &views {
                        let id = &view.run.key.run_id;
                        if sent_views.get(id) != Some(&view.display.summary.revision) {
                            board.record(view.display.clone(), view.details.clone());
                            sent_views.insert(id.clone(), view.display.summary.revision);
                        }
                    }
                }
                if self.ui
                    && pending_output.is_none()
                    && !stopping
                    && let Some(view) = views.iter().find(|v| {
                        sent_views.get(&v.run.key.run_id) != Some(&v.display.summary.revision)
                    })
                {
                    sent_views.insert(view.run.key.run_id.clone(), view.display.summary.revision);
                    pending_output = Some(Output::View {
                        display: Box::new(view.display.clone()),
                        details: view.details.clone(),
                    });
                }
                // RecoveryRequired ends this foreground operation but deliberately retains protected runtime custody.
                let all_settled = views.iter().all(|view| {
                    view.display.summary.status.is_terminal()
                        || (view.restart_prepared && !stopping && !host.interaction_available())
                        || (view.display.summary.status == TaskRunStatus::RecoveryRequired
                            && view.run.published_revision() == Some(view.display.summary.revision))
                });
                if primary.is_some()
                    && controls.is_empty()
                    && all_settled
                    && presented.is_none()
                    && !events_open
                    && updates_rx.is_empty()
                    && pending_output.is_none()
                {
                    break;
                }
                if operation_error.is_some()
                    && work_finished
                    && controls.is_empty()
                    && !dirty
                    && pending_output.is_none()
                {
                    break;
                }
            }
            // Buffered plain replies wait for a real prompt; input read-ahead is bounded and never creates speculative chat turns.
            if pending_output.is_none() && !stopping {
                pending_output = permission_notice.take().or_else(|| inspection_reply.take());
            }
            if presented.is_some()
                && (!permission_input || pending_output.is_none())
                && !self.queued.is_empty()
            {
                let line = self.queued.pop_front().unwrap();
                let answer = self.permission_reply(presented.as_ref(), &line);
                match respond(
                    presented.take().unwrap(),
                    answer,
                    self.task_observer.clone(),
                    host.clone(),
                    updates_tx.clone(),
                    self.json,
                ) {
                    Ok(Some((id, control))) => {
                        busy.insert(id);
                        controls.push(control);
                    }
                    Ok(None) => {
                        dirty = true;
                    }
                    Err((prompt, error)) => {
                        presented = Some(*prompt);
                        pending_output =
                            Some(diagnostic(format!("[input error] {error}\n"), self.json));
                    }
                }
                continue;
            }
            tokio::select! {
                changed=async {endpoint.as_mut().unwrap().changed().await}, if endpoint.is_some() => {
                    if changed.is_err() {endpoint=None;} else {
                        let state=*endpoint.as_ref().unwrap().borrow();
                        if state!=Endpoint::Open {self.eof=true;host.close_input();if let Some(Prompt::Callback(callback))=presented.take(){reject_callback(callback);}dirty=true;}
                        if state==Endpoint::Shutdown {stopping=true;quit=true;self.suppressed_output=true;}
                    }
                }
                result=&mut work, if !work_finished => {
                    work_finished=true;
                    match result {
                        Ok(value) => { if let OperationResult::Task(task)=&value { record_result(&mut results,(**task).clone()); } primary=Some(value); }
                        Err(error) => { operation_error=Some(error); stopping=true; host.close_input(); }
                    }
                    dirty=true;
                }
                Some((id,result))=controls.next(), if !controls.is_empty() => {
                    busy.remove(&id);
                    match result {
                        Ok(Some(result)) => {record_result(&mut results,result);}
                        Ok(None) => {},
                        Err(error) => {
                            // Never retry an ambiguous write or rebind a stale response to a newer revision.
                            if stopping || !host.interaction_available() || !response_rejection(&error) {
                                failed_runs.insert(id); operation_error=Some(error); stopping=true;host.close_input();
                            }
                            else { pending_output=Some(diagnostic(format!("[control rejected] {error}\n"),self.json)); }
                        }
                    }
                    dirty=true;
                }
                value=async { refresh.as_mut().unwrap().await }, if refresh.is_some() => {
                    refresh=None;
                    // Start the next periodic wait after this read. A timer alone cannot invalidate the view before settlement considers it.
                    observation_tick.reset();
                    match value { Ok(new_views)=>views=new_views, Err(error)=>{operation_error=Some(error);stopping=true;host.close_input();} }
                }
                _=host.changed() => {dirty=true;}
                _=observation_tick.tick(), if refresh.is_none() && !dirty && !host.runs().is_empty() => {dirty=true;}
                update=updates_rx.recv(), if pending_output.is_none() => {if let Some(text)=update && !stopping {pending_output=Some(Output::Text(text));}}
                callback=self.callbacks.recv(), if presented.is_none() && pending_output.is_none() => {
                    if let Some(callback)=callback {
                        if stopping || !host.interaction_available() { reject_callback(callback); }
                        else { let prompt=Prompt::Callback(callback); pending_output=Some(self.prompt_output(&prompt));visible_prompt=Some(self.prompt_sequence);presented=Some(prompt); }
                    }
                }
                event=events.recv(), if events_open && pending_output.is_none() => {
                    match event { Some(text)=>{if !stopping {pending_output=Some(Output::Text(text));}}, None=>events_open=false }
                }
                permit=output.reserve(), if pending_output.is_some() && !output_lost && !stopping => {
                    match permit {
                        Ok(permit)=>{ permit.send(pending_output.take().unwrap()); }
                        Err(_)=>{output_lost=true;self.suppressed_output=true;pending_output=None;stopping=true;host.close_input();}
                    }
                }
                failed=self.output_failed.recv(), if !output_lost && !self.ui => {
                    if failed.is_some() {output_lost=true;self.suppressed_output=true;pending_output=None;stopping=true;host.close_input();}
                }
                input=self.input.recv(), if !self.eof && (self.queued.len()<16 || permission_input) => {
                    match input {
                        Some(Input::Submit{generation,..}) => { pending_output=Some(Output::Rejected{generation,message:"Foreground already occupied; draft not submitted".into()}); }
                        Some(Input::UiLine { generation, line }) => {
                            if generation != self.ui_generation {pending_output=Some(Output::Diagnostic("stale operation input was not submitted\n".into()));}
                            else if let Some(reply) = inspect_line(&line, &views, self.json) {
                                inspection_reply = Some(reply);
                            } else if line.starts_with("/task ") {
                                match command(&line,&host,updates_tx.clone(),self.json,self.task_observer.clone()) {
                                    Ok((id,control))=>{busy.insert(id);controls.push(control);},
                                    Err(error)=>pending_output=Some(Output::Diagnostic(format!("[control rejected] {error}\n"))),
                                }
                            } else {pending_output=Some(Output::Diagnostic("Work is retained; answer its exact prompt instead of starting another message\n".into()));}
                        }
                        Some(Input::Reply { id, line }) => {

                            if visible_prompt != Some(id) || presented.is_none() {
                                pending_output=Some(Output::Diagnostic("[input error] stale or closed prompt\n".into()));
                            } else {
                                let answer = self.permission_reply(presented.as_ref(), &line);
                                match respond(presented.take().unwrap(), answer, self.task_observer.clone(), host.clone(), updates_tx.clone(), self.json) {
                                    Ok(Some((id, control))) => {busy.insert(id); controls.push(control);dirty=true;},
                                    Ok(None) => {dirty=true;},
                                    Err((prompt,error)) => {presented=Some(*prompt);pending_output=Some(Output::Diagnostic(format!("[input error] {error}\n")));}
                                }
                            }
                        }
                        #[cfg(target_os = "linux")]
                        Some(Input::Line(line)) if self.permissions.is_some() && crate::repository::permissions::Controller::reserved(&line) => {
                            let message = self.permissions.as_ref().unwrap().command(None, &line);
                            permission_notice=Some(Output::Diagnostic(format!("{message}\n")));
                        }
                        #[cfg(target_os = "linux")]
                        Some(Input::Line(line)) if self.repository_host && crate::repository::investigations::reserved(&line) => {
                            permission_notice=Some(Output::Diagnostic("Explore controls require an idle foreground; input discarded.\n".into()));
                        }
                        Some(Input::Paste(_)) => {
                            permission_notice = Some(Output::Diagnostic("Paste discarded while work is busy; type an explicit reply.\n".into()));
                        }
                        Some(Input::Line(line)) if (line=="/quit" || line=="/exit") && !host.runs().is_empty() => {stopping=true;quit=true;self.suppressed_output=true;host.close_input(); if let Some(Prompt::Callback(callback))=presented.take(){reject_callback(callback);} dirty=true;}
                        Some(Input::Line(line)) if !matches!(presented, Some(Prompt::Callback(_))) && crate::dashboard::command(&line).is_some() => {
                            inspection_reply = self.dashboard.as_ref().and_then(|d|d.request(&line)).map(Output::Dashboard).or_else(|| Some(diagnostic("Dashboard unavailable\n".into(),self.json)));
                        }
                        Some(Input::Line(line)) if !matches!(presented, Some(Prompt::Callback(_))) && is_inspection(&line) => {
                            // Never take the prompt or mark its run busy for a read. Callback text remains literal.
                            inspection_reply = inspect_line(&line, &views, self.json);
                        }
                        Some(Input::Line(line)) if line.starts_with("/task ") && presented.is_none() => {
                            match command(&line, &host,updates_tx.clone(),self.json,self.task_observer.clone()) {
                                Ok((id,control))=>{busy.insert(id);controls.push(control);},
                                Err(error)=>pending_output=Some(diagnostic(format!("[control rejected] {error}\n"),self.json)),
                            }
                        }
                        Some(Input::Line(line)) if self.conversation_commands && ConversationCommand::parse(&line).is_some() => {
                            pending_output=Some(diagnostic("Session commands require an idle conversation; input discarded.\n".into(),self.json));
                        }
                        Some(Input::Line(_)) if self.ui => {pending_output=Some(Output::Diagnostic("Use the displayed prompt identity for TUI responses\n".into()));}
                        Some(Input::Line(line)) if crate::attachments::Draft::reserved(line.trim()) => {
                            pending_output=Some(diagnostic("Image commands require an idle conversation; input discarded.\n".into(),self.json));
                        }
                        #[cfg(target_os = "linux")]
                        Some(Input::Line(_)) if permission_input && self.queued.len() >= 16 => {
                            // Leave room for revocation even if an unattended operation never asks another question.
                            self.permissions.as_ref().unwrap().command(None, "/permissions ask");
                            self.queued.clear();
                            permission_notice=Some(Output::Diagnostic("Input queue full; buffered input discarded and standing permission revoked.\n".into()));
                        }
                        Some(Input::Line(line))=>self.queued.push_back(line),
                        _=>{ self.eof=true; if self.queued.is_empty(){host.close_input(); if let Some(Prompt::Callback(callback))=presented.take(){reject_callback(callback);} dirty=true;} }
                    }
                }
                signal=&mut self.interrupt => {
                    self.interrupt=Box::pin(tokio::signal::ctrl_c());
                    if signal.is_ok() {
                        if stopping {if self.ui {bail!("forced exit: cleanup is unconfirmed; inspect task ownership before recovery");} eprintln!("Forced exit: cleanup is unconfirmed; inspect task ownership before recovery."); std::process::exit(1);}
                        stopping=true;quit=true;self.suppressed_output=true;host.close_input(); if let Some(Prompt::Callback(callback))=presented.take(){reject_callback(callback);} dirty=true;
                    } else {
                        self.interrupt=Box::pin(std::future::pending());
                        operation_error=Some(anyhow::anyhow!("interrupt delivery failed"));stopping=true;host.close_input();dirty=true;
                    }
                }
            }
            if output_lost {
                pending_output = None;
            }
        }
        if output_lost {
            bail!("output unavailable; foreground settlement was attempted, not rollback");
        }
        if let Some(error) = operation_error {
            return Err(if host.has_protected_work() {
                error.context(ProtectedSession)
            } else {
                error
            });
        }
        Ok(SessionResult {
            prepared_pauses: views
                .iter()
                .filter(|view| view.restart_prepared)
                .map(|view| (view.run.key.run_id.clone(), view.display.summary.revision))
                .collect(),
            primary: primary.context("foreground operation returned no result")?,
            results,
            quit,
        })
    }
}

fn is_inspection(line: &str) -> bool {
    matches!(line.split_once(' '), Some(("/task", rest)) if matches!(rest.split(' ').next(), Some("list" | "show")))
}

// The driver's last completed read is bounded to actual participants. Inspection must not
// contend with control futures, acquire a second owner or turn a read failure into shutdown.
fn inspect_line(line: &str, views: &[View], json_mode: bool) -> Option<Output> {
    if !is_inspection(line) {
        return None;
    }
    let mut text = String::new();
    if line == "/task list" {
        for view in views {
            text.push_str(&serde_json::to_string(&view.display.summary).ok()?);
            text.push('\n');
        }
    } else if let Some(id) = line.strip_prefix("/task show ")
        && let Some(view) = views.iter().find(|v| v.run.key.run_id == id)
    {
        if !json_mode {
            text.push('\n');
        }
        text.push_str(&serde_json::to_string(&view.display).ok()?);
        text.push('\n');
    } else {
        return Some(diagnostic(
            "No matching observed foreground run\n".into(),
            json_mode,
        ));
    }
    Some(Output::Text(text))
}

async fn inspect(session: &TaskHostSession, ui: bool) -> Result<Vec<View>> {
    let mut views = vec![];
    for run in session.runs() {
        // Admission can publish its handle before initial storage setup; no missing row is treated as execution success.
        let Some((display, details)) = run.runner.task_panel(&run.key.run_id, ui).await? else {
            continue;
        };
        let interaction = if display.summary.status == TaskRunStatus::Paused
            && run.published_revision() == Some(display.summary.revision)
        {
            match run
                .runner
                .task_interaction(&run.key.run_id, display.summary.revision)
                .await
            {
                Ok(interaction) => interaction,
                Err(ai_agents::error::AgentError::TaskRunStorage(
                    ai_agents::TaskRunStorageError::Conflict,
                )) => None,
                Err(error) => return Err(error.into()),
            }
        } else {
            None
        };

        views.push(View {
            restart_prepared: if display.summary.status == TaskRunStatus::Paused
                && run.published_revision() == Some(display.summary.revision)
            {
                // A concurrent acknowledged control can replace this display revision while the observation awaits storage.
                // Withhold restart readiness until the next view; actual control-operation conflicts remain errors.
                match run
                    .runner
                    .prepared_restart_available(&run.key.run_id, display.summary.revision)
                    .await
                {
                    Ok(ready) => ready,
                    Err(ai_agents::error::AgentError::TaskRunStorage(
                        ai_agents::TaskRunStorageError::Conflict,
                    )) => false,
                    Err(error) => return Err(error.into()),
                }
            } else {
                false
            },
            details,
            run,
            display,
            interaction,
        });
    }
    #[cfg(test)]
    if !views.is_empty()
        && views
            .iter()
            .all(|view| view.display.summary.status.is_terminal())
        && let Ok(barriers) = tests::SETTLED_INSPECTION.try_with(Clone::clone)
    {
        let (release, wait) = oneshot::channel();
        barriers.send(release).await?;
        wait.await?;
    }
    Ok(views)
}

fn diagnostic(text: String, json_mode: bool) -> Output {
    if json_mode {
        Output::Diagnostic(text)
    } else {
        Output::Text(text)
    }
}

fn render_task_prompt(prompt: &TaskPrompt) -> String {
    let i = &prompt.interaction;
    let description = match &i.prompt {
        TaskHostPrompt::Approval {
            message,
            context,
            trigger,
        } => {
            let review = json!({"trigger":trigger,"context":context});
            let unavailable = match serde_json::to_string_pretty(&review) {
                Ok(text) => text.chars().count() > 16_384,
                Err(_) => true,
            };
            let mut preview = String::new();
            if !unavailable && trigger["name"] == "file_edit" {
                let args = &trigger["args"];
                if let (Some(path), Some(old), Some(new)) = (
                    args["path"].as_str(),
                    args["old_text"].as_str(),
                    args["new_text"].as_str(),
                ) {
                    // Debug formatting escapes control characters in model-supplied terminal text.
                    preview = format!("Proposed edit in {path:?}\n- {old:?}\n+ {new:?}\n");
                }
            }
            format!(
                "{preview}Approval: {message}\n{}{}\nEnter yes / no, or JSON {{\"changes\":{{...}}}}",
                approval_context(&review),
                if unavailable {
                    "\n[approval is unavailable: reject, stop or cancel]"
                } else {
                    ""
                },
            )
        }
        TaskHostPrompt::ObjectiveReview { objective } => {
            let expiry = i
                .controller_expires_at
                .map(|v| format!(" (expires {})", v.to_rfc3339()))
                .unwrap_or_default();
            format!("Replace the current objective with {objective:?}?{expiry} Enter yes or no.")
        }
        TaskHostPrompt::Question(q) => format!(
            "Question: {}\nOptions: {:?}; multi-select: {}; free text: {}\nEnter option numbers, free text, or an exact JSON answer",
            q.question, q.options, q.multi_select, q.allow_other
        ),
        TaskHostPrompt::Continue => "Host continuation: enter continue (or stop/cancel)".into(),
        TaskHostPrompt::Capacity {
            reason,
            original_limits,
        } => format!(
            "Capacity: {reason}\nCurrent limits: {original_limits:?}\nUse /task limits RUN REV JSON, or stop/cancel"
        ),
        TaskHostPrompt::StageReview {
            next_stage,
            finishes_lifecycle,
            instruction,
        } => format!(
            "Stage review: next={next_stage:?}, finishes_lifecycle={finishes_lifecycle}\n{}\nEnter yes / no",
            instruction.as_deref().unwrap_or("")
        ),
        TaskHostPrompt::PlanReview { instruction } => {
            format!("Plan review: {instruction}\nEnter yes / no")
        }
        TaskHostPrompt::ExternalCondition { binding } => format!(
            "External condition: {binding}\nEnter explicit signal JSON with event_id, target_revision and payload, or stop/cancel"
        ),
        TaskHostPrompt::ValidationObservation => {
            "Validation observation: enter yes / no, or an exact JSON answer".into()
        }
    };
    let description = if let Some(review) = &i.restoration_review
        && !review.approved
    {
        format!(
            "Restoration review {}: explicitly enter yes / no; this decision does not answer the original pending request",
            review.id
        )
    } else {
        description
    };
    // Exact prompts are deliberately a local interaction surface, never copied into JSON event/export output.
    format!(
        "\n[task {} revision {} request {}]\n{description}\nReply > ",
        i.key.run_id, i.revision, i.request_id
    )
}
// HITL or the authenticated host has already selected these review fields; a frontend must not replace that contract with domain-specific key filters.
// Exact local review is separate from diagnostics and safe exports, and never includes the recovery checkpoint itself.
fn approval_context(context: &Value) -> String {
    let text = serde_json::to_string_pretty(context).unwrap_or_default();
    if text.chars().count() > 16_384 {
        format!(
            "{}\n[review display truncated; stop if the operation cannot be verified]",
            text.chars().take(16_384).collect::<String>()
        )
    } else {
        text
    }
}

fn render_callback(callback: &Callback, show_context: bool) -> String {
    match callback {
        Callback::Approval(request, _) => {
            format!(
                "\n[ordinary approval] {}\n{}\nApprove? [y/N] ",
                request.message,
                if show_context {
                    approval_context(&json!(request.context))
                } else {
                    String::new()
                }
            )
        }
        Callback::Question(request, _) => format!(
            "\n[ordinary question] {}\nOptions: {:?}\nReply > ",
            request.question, request.options
        ),
    }
}
fn reject_callback(callback: Callback) {
    match callback {
        Callback::Approval(_, tx) => {
            let _ = tx.send(ApprovalResult::rejected(None));
        }
        Callback::Question(_, tx) => {
            let _ = tx.send(unavailable_question());
        }
    }
}
fn approval(line: &str) -> Result<ApprovalResult> {
    match line.trim().to_ascii_lowercase().as_str() {
        "yes" | "y" | "approve" => Ok(ApprovalResult::approved()),
        "" | "no" | "n" | "reject" => Ok(ApprovalResult::rejected(None)),
        _ => {
            let value: Value =
                serde_json::from_str(line).context("expected explicit yes/no or changes JSON")?;
            Ok(ApprovalResult::modified(serde_json::from_value(
                value.get("changes").cloned().context("missing changes")?,
            )?))
        }
    }
}
fn record_result(results: &mut BTreeMap<String, TaskRunResult>, result: TaskRunResult) {
    let id = result.run.key.run_id.clone();
    if results
        .get(&id)
        .is_none_or(|old| !old.run.status.is_terminal() && old.run.revision < result.run.revision)
    {
        results.insert(id, result);
    }
}

// Keep the exact operation error as the cause, even if its type can also describe a bad answer.
#[derive(Debug)]
struct InterruptedResponse;
impl std::fmt::Display for InterruptedResponse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("task response failed without a confirmed reusable prompt")
    }
}

fn response_rejection(error: &anyhow::Error) -> bool {
    if error.is::<InterruptedResponse>() {
        return false;
    }
    if error.is::<InputRejection>() {
        return true;
    }
    use ai_agents::TaskRunStorageError;
    use ai_agents::error::AgentError;
    matches!(
        error.downcast_ref::<AgentError>(),
        Some(
            AgentError::Config(_)
                | AgentError::InvalidSpec(_)
                | AgentError::HITLTimeout
                | AgentError::TaskRunStorage(
                    TaskRunStorageError::Conflict
                        | TaskRunStorageError::NotResumable
                        | TaskRunStorageError::AdmissionExpired
                )
        )
    )
}

fn event_text(event: &ai_agents::TaskRunEvent, json_mode: bool) -> String {
    if json_mode {
        format!(
            "{}\n",
            serde_json::to_string(event).expect("bounded task event serialization")
        )
    } else {
        format!(
            "[task {} revision {:?}: {:?}] {}\n",
            event.run_id.as_deref().unwrap_or("pending"),
            event.revision,
            event.kind,
            event.data
        )
    }
}

fn question(request: &QuestionRequest, line: &str) -> Result<Value> {
    if line.trim().is_empty() {
        let default = request
            .default
            .clone()
            .context("empty input is not an answer; no default is configured")?;
        return serde_json::to_value(crate::question::response_from_default(Some(default), false))
            .map_err(Into::into);
    }
    if let Ok(value) = serde_json::from_str::<Value>(line)
        && (value.is_object() || value.is_string())
    {
        return Ok(value);
    }
    let numbers = line
        .split(',')
        .map(|part| part.trim().parse::<usize>())
        .collect::<std::result::Result<Vec<_>, _>>();
    if let Ok(numbers) = numbers
        && !request.options.is_empty()
    {
        let selected = numbers
            .into_iter()
            .map(|n| {
                n.checked_sub(1)
                    .and_then(|i| request.options.get(i))
                    .cloned()
                    .context("option out of range")
            })
            .collect::<Result<Vec<_>>>()?;
        if !request.multi_select && selected.len() != 1 {
            bail!("select exactly one option");
        }
        return Ok(json!({"answered":true,"selected":selected}));
    }
    if request.options.iter().any(|option| option == line) {
        return Ok(json!({"answered":true,"selected":[line]}));
    }
    if request.allow_other {
        Ok(json!({"answered":true,"other_text":line}))
    } else {
        bail!("select a declared option or supply a valid JSON answer")
    }
}
fn respond(
    prompt: Prompt,
    line: &str,
    observer: Option<Arc<dyn crate::CliTaskObserver>>,
    session: TaskHostSession,
    updates: DisplaySender,
    json_mode: bool,
) -> InputResponse {
    match prompt {
        Prompt::Callback(callback) => match callback {
            Callback::Approval(request, tx) => match approval(line) {
                Ok(answer) => {
                    let _ = tx.send(answer);
                    Ok(None)
                }
                Err(error) => Err((
                    Box::new(Prompt::Callback(Callback::Approval(request, tx))),
                    error,
                )),
            },
            Callback::Question(request, tx) => match question(&request, line).and_then(|v| {
                if v.is_string() {
                    Ok(QuestionResponse {
                        answered: true,
                        selected: vec![v.as_str().unwrap().into()],
                        other_text: None,
                        timed_out: false,
                        unavailable: false,
                    })
                } else {
                    serde_json::from_value(v).map_err(Into::into)
                }
            }) {
                Ok(answer) => {
                    let _ = tx.send(answer);
                    Ok(None)
                }
                Err(error) => Err((
                    Box::new(Prompt::Callback(Callback::Question(request, tx))),
                    error,
                )),
            },
        },
        Prompt::Task(prompt) => {
            let operation = if line.starts_with("/task ") {
                return match command(line, &session, updates.clone(), json_mode, observer) {
                    Ok(control) => Ok(Some(control)),
                    Err(error) => Err((Box::new(Prompt::Task(prompt)), error)),
                };
            } else {
                match response_operation(&prompt, line) {
                    Ok(value) => value,
                    Err(error) => return Err((Box::new(Prompt::Task(prompt)), error)),
                }
            };
            let id = prompt.run.key.run_id.clone();
            let TaskPrompt { run, interaction } = *prompt;
            Ok(Some((
                id.clone(),
                Box::pin(async move {
                    let result = session
                        .scope(async {
                            dispatch_control(
                                &run,
                                operation,
                                Some(&interaction),
                                observer.as_deref(),
                                &updates,
                                json_mode,
                            )
                            .await
                        })
                        .await
                        .map(Some);
                    (id, result)
                }),
            )))
        }
    }
}
// Local approval requires the whole retained trigger and context to fit the displayed review.
pub(crate) fn require_complete_approval(
    context: &Value,
    trigger: &Value,
    result: &ApprovalResult,
) -> Result<()> {
    let review = serde_json::to_string_pretty(&json!({"trigger":trigger,"context":context}))?;
    if review.chars().count() > 16_384 && !matches!(result, ApprovalResult::Rejected { .. }) {
        bail!("approval details exceed the review limit; reject, stop or cancel instead");
    }
    Ok(())
}

fn response_operation(prompt: &TaskPrompt, line: &str) -> Result<TaskStreamOperation> {
    let i = &prompt.interaction;
    let base = |input| TaskStreamOperation::Resume {
        run_id: i.key.run_id.clone(),
        revision: i.revision,
        input,
    };
    if line == "cancel" {
        return Ok(TaskStreamOperation::Cancel {
            run_id: i.key.run_id.clone(),
            revision: i.revision,
        });
    }
    if line == "stop" {
        return Ok(TaskStreamOperation::Stop {
            run_id: i.key.run_id.clone(),
            revision: i.revision,
            reason: "host requested stop".into(),
        });
    }
    if let Some(review) = &i.restoration_review {
        // A fresh restoration review is a distinct decision and cannot also consume the original pending answer.
        if !review.approved {
            return Ok(TaskStreamOperation::RestorationReview {
                run_id: i.key.run_id.clone(),
                revision: i.revision,
                review_id: review.id.clone(),
                decision: approval(line)?,
            });
        }
    }
    Ok(match &i.prompt {
        TaskHostPrompt::ObjectiveReview { objective } => match approval(line)? {
            ApprovalResult::Approved => TaskStreamOperation::ConfirmObjective {
                run_id: i.key.run_id.clone(),
                revision: i.revision,
                objective: objective.clone(),
                request_id: i.request_id.clone(),
            },
            ApprovalResult::Rejected { .. } => base(TaskResumeInput::UserAnswer {
                request_id: i.request_id.clone(),
                answer: json!("Keep the existing objective."),
            }),
            _ => bail!("enter yes or no for the displayed objective"),
        },
        TaskHostPrompt::Question(request) => base(TaskResumeInput::UserAnswer {
            request_id: i.request_id.clone(),
            answer: question(request, line)?,
        }),
        TaskHostPrompt::Continue => {
            if line != "continue" {
                bail!("enter continue, stop or cancel");
            }
            base(TaskResumeInput::Continue)
        }
        TaskHostPrompt::Capacity { .. } => {
            if line != "continue" {
                bail!(
                    "revise limits with /task limits RUN REV JSON, then explicitly continue, or stop/cancel"
                );
            }
            base(TaskResumeInput::Continue)
        }
        TaskHostPrompt::ExternalCondition { .. } => {
            let value: Value = serde_json::from_str(line)?;
            base(TaskResumeInput::ExternalSignal(ExternalSignal {
                request_id: i.request_id.clone(),
                event_id: value["event_id"]
                    .as_str()
                    .context("missing event_id")?
                    .into(),
                target_revision: value["target_revision"].as_str().map(str::to_owned),
                payload: value.get("payload").cloned().unwrap_or(Value::Null),
            }))
        }
        TaskHostPrompt::Approval {
            context, trigger, ..
        } => {
            let result = approval(line)?;
            require_complete_approval(context, trigger, &result)?;
            base(TaskResumeInput::Approval {
                request_id: i.request_id.clone(),
                result,
            })
        }
        TaskHostPrompt::ValidationObservation => {
            if let Ok(result) = approval(line) {
                base(TaskResumeInput::Approval {
                    request_id: i.request_id.clone(),
                    result,
                })
            } else {
                base(TaskResumeInput::UserAnswer {
                    request_id: i.request_id.clone(),
                    answer: serde_json::from_str(line)?,
                })
            }
        }
        _ => base(TaskResumeInput::Approval {
            request_id: i.request_id.clone(),
            result: approval(line)?,
        }),
    })
}

fn command(
    line: &str,
    session: &TaskHostSession,
    updates: DisplaySender,
    json_mode: bool,
    observer: Option<Arc<dyn crate::CliTaskObserver>>,
) -> Result<(String, Control)> {
    let mut words = line.splitn(5, ' ');
    let _ = words.next();
    let action = words.next().context("missing task action")?.to_owned();
    if !matches!(
        action.as_str(),
        "resume" | "cancel" | "stop" | "objective" | "limits"
    ) {
        bail!("supported controls: list/show/resume/cancel/stop/objective/limits");
    }
    let id = words
        .next()
        .context("expected /task ACTION RUN REV [PAYLOAD]")?
        .to_owned();
    let revision = words
        .next()
        .context("missing exact revision")?
        .parse::<u64>()?;
    let payload = words.next().unwrap_or("").to_owned();
    if action == "resume" {
        payload.split_once(' ').context("expected REQUEST ANSWER")?;
    }
    if action == "objective" && payload.trim().is_empty() {
        bail!("objective must not be empty");
    }
    if action == "limits" {
        serde_json::from_str::<TaskRunLimits>(&payload)?;
    }
    let run = session
        .runs()
        .into_iter()
        .find(|run| run.key.run_id == id)
        .context("run is not a participant in this foreground session")?;
    let session = session.clone();
    let result_id = id.clone();
    Ok((
        id.clone(),
        Box::pin(async move {
            let result = session
                .scope(async {
                    if action == "cancel" {
                        let view = run.runner.task_display(&id).await?;
                        if view.summary.status == TaskRunStatus::Paused {
                            return run
                                .runner
                                .cancel_paused(&id, revision)
                                .await
                                .map(Some)
                                .map_err(Into::into);
                        }
                        let receipt = run.runner.cancel_task(&id, revision).await?;
                        updates
                            .send(format!("{}\n", serde_json::to_string(&receipt)?))
                            .await
                            .ok();
                        return Ok(None);
                    }
                    let mut replied_prompt = None;
                    let operation = match action.as_str() {
                        "stop" => TaskStreamOperation::Stop {
                            run_id: id,
                            revision,
                            reason: if payload.is_empty() {
                                "host requested stop".into()
                            } else {
                                payload
                            },
                        },
                        "objective" => TaskStreamOperation::ModifyObjective {
                            run_id: id,
                            revision,
                            objective: payload,
                            reason: "foreground objective revision".into(),
                        },
                        "limits" => TaskStreamOperation::ReviseLimits {
                            run_id: id,
                            revision,
                            limits: serde_json::from_str::<TaskRunLimits>(&payload)?,
                            reason: "foreground limit revision".into(),
                        },
                        "resume" => {
                            let (request, answer) =
                                payload.split_once(' ').context("expected REQUEST ANSWER")?;
                            let stale = || {
                                if let Some(observer) = observer.as_deref() {
                                    observer.stale_reply(&id, revision, request);
                                }
                            };
                            let interaction = run
                                .runner
                                .task_interaction(&id, revision)
                                .await
                                .inspect_err(|error| {
                                    if matches!(
                                        error,
                                        ai_agents::error::AgentError::TaskRunStorage(
                                            ai_agents::TaskRunStorageError::Conflict
                                        )
                                    ) {
                                        stale();
                                    }
                                })?
                                .ok_or_else(|| {
                                    stale();
                                    ai_agents::TaskRunStorageError::NotResumable
                                })?;
                            if interaction.request_id != request {
                                stale();
                                return Err(ai_agents::error::AgentError::Config(
                                    "request identity mismatch".into(),
                                )
                                .into());
                            }
                            let prompt = TaskPrompt {
                                run: run.clone(),
                                interaction,
                            };
                            let operation = response_operation(&prompt, answer)
                                .map_err(|error| InputRejection(error.to_string()))?;
                            replied_prompt = Some(prompt.interaction);
                            operation
                        }
                        _ => bail!("supported controls: resume/cancel/stop/objective/limits"),
                    };
                    dispatch_control(
                        &run,
                        operation,
                        replied_prompt.as_ref(),
                        observer.as_deref(),
                        &updates,
                        json_mode,
                    )
                    .await
                    .map(Some)
                })
                .await;
            (result_id, result)
        }),
    ))
}

// Use the operation's own acknowledged result. Reading the latest run after dispatch can race a later control.
async fn dispatch_control(
    run: &TaskHostRun,
    operation: TaskStreamOperation,
    prompt: Option<&TaskHostInteraction>,
    observer: Option<&dyn crate::CliTaskObserver>,
    updates: &DisplaySender,
    json_mode: bool,
) -> Result<TaskRunResult> {
    let observed = observer.zip(prompt);
    if let Some((observer, prompt)) = observed {
        observer.submitting_reply(prompt, &operation);
    }
    let result = async {
        let mut stream = run.runner.stream_operation(operation, Default::default())?;
        while let Some(event) = stream.next_event().await {
            updates.send(event_text(&event, json_mode)).await.ok();
        }
        stream
            .take_result()
            .context("control returned no exact result")?
            .map_err(Into::into)
    }
    .await;
    if let Some((observer, prompt)) = observed {
        observer.reply_result(prompt, result.as_ref());
    }
    // A resumed batch may have consumed the prompt before preparation of the next request failed.
    // Inspect only the submitted revision for retry eligibility. Never infer an operation result or
    // transfer an answer to a successor from this read. New published prompts are displayed afresh.
    if let (Some(prompt), Err(error)) = (prompt, &result)
        && response_rejection(error)
    {
        let current = run
            .runner
            .task_interaction(&run.key.run_id, prompt.revision)
            .await;
        let reusable = matches!(current, Ok(Some(ref active)) if active.locally_retained
            && active.key == prompt.key && active.request_id == prompt.request_id
            && run.published_revision() == Some(prompt.revision));
        let superseded = matches!(
            current,
            Err(ai_agents::error::AgentError::TaskRunStorage(
                ai_agents::TaskRunStorageError::Conflict
            ))
        ) && run
            .published_revision()
            .is_some_and(|revision| revision > prompt.revision);
        if !reusable && !superseded {
            return result.context(InterruptedResponse);
        }
    }
    result
}

pub(crate) async fn task_work(
    agent: Arc<RuntimeAgent>,
    operation: TaskStreamOperation,
    events: DisplaySender,
    json_mode: bool,
) -> Result<OperationResult> {
    let runner = agent.task_runner()?;
    let mut stream = agent.task_operation_stream(&runner, operation, Default::default())?;
    while let Some(event) = stream.next_event().await {
        let text = event_text(&event, json_mode);
        if events.send(text).await.is_err() {
            return stream
                .close()
                .await
                .context("interrupted before execution acknowledgement")?
                .map(|r| OperationResult::Task(Box::new(r)))
                .map_err(Into::into);
        }
    }
    Ok(OperationResult::Task(Box::new(
        stream
            .take_result()
            .context("task stream ended without an exact result")??,
    )))
}

pub(crate) async fn chat_work(
    agent: Arc<RuntimeAgent>,
    input: Submission,
    config: crate::repl::CliReplConfig,
    events: DisplaySender,
) -> Result<OperationResult> {
    if config.mode != crate::repl::ReplMode::Streaming {
        return input
            .chat(&agent)
            .await
            .map(OperationResult::Chat)
            .map_err(Into::into);
    }
    let mut stream = input.stream(&agent).await?;
    let mut content = String::new();
    let mut observed_tools = Vec::new();
    while let Some(event) = stream.next().await {
        match event {
            AgentStreamEvent::Task(event) => {
                events.send(format!("[task {:?}]\n", event.kind)).await.ok();
            }
            AgentStreamEvent::Chunk(ai_agents::StreamChunk::Content { text }) => {
                content.push_str(&text);
                events.send(text).await.ok();
            }
            AgentStreamEvent::Chunk(ai_agents::StreamChunk::ToolCallStart { name, id }) => {
                if !observed_tools.contains(&name) {
                    observed_tools.push(name.clone());
                }
                if config.show_tool_calls {
                    let line = crate::stream_reconcile::tool_line(&id, &name, None);
                    events.send(format!("\n{line}\n")).await.ok();
                }
            }
            AgentStreamEvent::Chunk(ai_agents::StreamChunk::ToolResult {
                id,
                name,
                output,
                success,
            }) => {
                if config.show_tool_calls {
                    let line = crate::stream_reconcile::tool_line(&id, &name, Some(success));
                    let detail = if success {
                        String::new()
                    } else {
                        format!(": {output}")
                    };
                    events.send(format!("{line}{detail}\n")).await.ok();
                }
            }
            AgentStreamEvent::Chunk(ai_agents::StreamChunk::StateTransition { from, to }) => {
                if config.show_state_transitions {
                    let line = crate::stream_reconcile::state_line(from.as_deref(), &to);
                    events.send(format!("\n{line}\n")).await.ok();
                }
            }
            AgentStreamEvent::Chunk(ai_agents::StreamChunk::Error { message }) => {
                bail!("{message}")
            }
            AgentStreamEvent::Final(response) => {
                match crate::stream_reconcile::reconcile_final_content(&content, &response.content)
                {
                    crate::stream_reconcile::FinalContent::Unchanged => {}
                    crate::stream_reconcile::FinalContent::Suffix(suffix) => {
                        events.send(suffix.to_string()).await.ok();
                    }
                    crate::stream_reconcile::FinalContent::Authoritative(content) => {
                        events
                            .send(format!("\nAgent (authoritative final): {content}\n"))
                            .await
                            .ok();
                    }
                }
                if config.show_tool_calls {
                    let names = crate::stream_reconcile::unseen_unique_tool_names(
                        response
                            .tool_calls
                            .as_ref()
                            .into_iter()
                            .flatten()
                            .map(|call| call.name.clone()),
                        &observed_tools,
                    );
                    if !names.is_empty() {
                        events
                            .send(format!("\nTools used: {}\n", names.join(", ")))
                            .await
                            .ok();
                    }
                }
                return Ok(OperationResult::Chat(response));
            }
            _ => {}
        }
    }
    bail!("stream ended before Final")
}

#[cfg(test)]
mod tests {
    use super::*;

    tokio::task_local! {
        pub(super) static SETTLED_INSPECTION: mpsc::Sender<oneshot::Sender<()>>;
    }
    #[tokio::test]
    async fn configured_auto_approval_uses_the_bridge_without_terminal_io() {
        let (io, _input, mut output) = FrontendSession::embedded();
        for allowed in [true, false] {
            io.bridge.set_auto_approval(Some(allowed));
            let request = ApprovalRequest::new(
                ai_agents::hitl::ApprovalTrigger::tool("echo", json!({})),
                "Review",
            );
            assert_eq!(
                io.bridge.request_approval(request).await.is_approved(),
                allowed
            );
            assert!(output.try_recv().is_err());
        }
    }

    #[tokio::test]
    async fn interrupt_stops_host_observation_before_task_admission() {
        let (mut io, _input, _output) = FrontendSession::embedded();
        io.interrupt = Box::pin(async { Ok(()) });
        let result = io.observe(std::future::pending::<()>()).await;
        assert!(result.is_none());
    }

    #[test]
    fn pasted_permission_frames_cannot_supply_a_reply_or_confirmation() {
        let mut inside = false;
        for line in [
            "\x1b[200~text",
            "/permissions confirm 1234",
            "remember 1234",
            "yes\x1b[201~",
        ] {
            assert!(pasted_line(line, &mut inside));
        }
        assert!(!pasted_line("yes", &mut inside));
        assert!(pasted_line(
            "/permissions \x1b[200~confirm 1234\x1b[201~",
            &mut inside
        ));
    }

    #[test]
    fn truncated_approval_cannot_be_accepted_or_modified() {
        let context = json!({});
        let trigger =
            json!({"type":"tool","name":"file_write","args":{"content":"x".repeat(20_000)}});
        assert!(
            require_complete_approval(&context, &trigger, &ApprovalResult::approved()).is_err()
        );
        assert!(
            require_complete_approval(&context, &trigger, &ApprovalResult::rejected(None)).is_ok()
        );
        let small = json!({"type":"tool","name":"file_edit","args":{"path":"source.rs"}});
        assert!(require_complete_approval(&context, &small, &ApprovalResult::approved()).is_ok());
        assert!(
            approval_context(&json!({"trigger":small,"context":context})).contains("source.rs")
        );
    }

    #[test]
    fn configured_approval_review_fields_are_preserved_without_domain_key_filters() {
        let context = json!({"method":"POST","url":"https://fixture.invalid/approve","amount":42,"recipient":"team","custom_domain_field":"review me"});
        let review = approval_context(&context);
        for name in [
            "method",
            "url",
            "amount",
            "recipient",
            "custom_domain_field",
        ] {
            assert!(
                review.contains(name),
                "configured review field lost: {name}"
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn plain_stream_pairs_repeated_calls_with_real_results() {
        #[derive(Default)]
        struct Records(std::sync::Mutex<Vec<ai_agents_core::ToolExecutionRecord>>);
        #[async_trait]
        impl ai_agents::AgentHooks for Records {
            async fn on_tool_execution_record(&self, record: &ai_agents_core::ToolExecutionRecord) {
                self.0.lock().unwrap().push(record.clone());
            }
        }
        for native in [false, true] {
            for fail_first in [false, true] {
                let records = Arc::new(Records::default());
                let mut provider = ai_agents_llm::mock::MockLLMProvider::new("plain");
                let calls:Vec<_> = ["first","second"].into_iter().map(|id|ai_agents_core::ToolCall {
                    id:id.into(),name:"calculator".into(),arguments: json!({"expression": if (id=="first")==fail_first {"invalid +"} else {"1+1"}})
                }).collect();
                if native {
                    provider.set_tool_choice(Some(ai_agents_core::ToolChoice::Required));
                    provider.add_response(
                        ai_agents_core::LLMResponse::new(
                            "",
                            ai_agents_core::FinishReason::ToolCall,
                        )
                        .with_tool_calls(calls)
                        .unwrap(),
                    );
                } else {
                    let batch: Vec<_> = calls
                        .iter()
                        .map(|c| json!({"tool":c.name,"id":c.id,"arguments":c.arguments}))
                        .collect();
                    provider.add_response(ai_agents_core::LLMResponse::new(
                        json!(batch).to_string(),
                        ai_agents_core::FinishReason::Stop,
                    ));
                }
                provider.add_response(ai_agents_core::LLMResponse::new(
                    "finished",
                    ai_agents_core::FinishReason::Stop,
                ));
                let agent = Arc::new(
                    ai_agents::AgentBuilder::from_yaml(
                        "name: Test\nsystem_prompt: test\ntools: [calculator]\n",
                    )
                    .unwrap()
                    .llm(Arc::new(provider))
                    .hooks(records.clone())
                    .auto_configure_features()
                    .unwrap()
                    .build()
                    .unwrap(),
                );
                let config = crate::repl::CliReplConfig {
                    mode: crate::repl::ReplMode::Streaming,
                    show_tool_calls: true,
                    ..Default::default()
                };
                let (tx, mut rx) = mpsc::channel(64);
                chat_work(agent.clone(), String::from("both").into(), config, tx)
                    .await
                    .unwrap();
                let mut output = String::new();
                while let Some(text) = rx.recv().await {
                    output.push_str(&text);
                }
                assert!(output.contains("finished"));
                assert_eq!(agent.tool_call_history().len(), 2);
                let actual = records.0.lock().unwrap();
                assert_eq!(actual.len(), 2);
                for (id, ok) in [("first", !fail_first), ("second", fail_first)] {
                    let record = actual.iter().find(|r| r.call_id == id).unwrap();
                    assert!(record.executed);
                    assert_eq!(record.success, ok);
                    let status = if ok { "ok" } else { "failed" };
                    assert!(output.contains(&format!("({id}) {status}]")), "{output}");
                }
            }
        }
    }

    // Revoke a private native exchange only after an approved tool has actually executed.
    #[cfg(target_os = "linux")]
    #[tokio::test(start_paused = true)]
    async fn automatic_review_error_after_effect_exits_instead_of_waiting_for_input() {
        use ai_agents_core::{
            FinishReason, LLMFeature, LLMResponse, NativeCallBinding, NativeProviderState,
            NativeProviderTarget, ToolCall, ToolChoice,
        };
        use ai_agents_llm::mock::MockLLMProvider;
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct Catalog;
        #[async_trait]
        impl ai_agents_core::Tool for Catalog {
            fn id(&self) -> &str {
                "catalog"
            }
            fn name(&self) -> &str {
                self.id()
            }
            fn description(&self) -> &str {
                "Read the current catalog"
            }
            fn input_schema(&self) -> Value {
                json!({"type":"object"})
            }
            fn safety_metadata(&self) -> ai_agents_core::ToolSafetyMetadata {
                ai_agents_core::ToolSafetyMetadata::compute()
            }
            async fn execute(
                &self,
                _: Value,
                ctx: ai_agents_core::ToolExecutionContext,
            ) -> ai_agents_core::ToolResult {
                ai_agents::tools::output::capture_text(&ctx, "entry");
                ai_agents_core::ToolResult::ok("preview")
            }
        }
        struct Workflow(MockLLMProvider, AtomicUsize);
        #[async_trait]
        impl ai_agents::AgentHooks for Workflow {
            fn task_providers(&self) -> Option<Vec<Arc<dyn ai_agents_core::LLMProvider>>> {
                Some(vec![])
            }
            async fn on_tool_execution_record(&self, record: &ai_agents_core::ToolExecutionRecord) {
                if record.canonical_id == "calculator" {
                    assert!(record.executed && record.success);
                    self.1.fetch_add(1, Ordering::SeqCst);
                }
                if record.canonical_id != "catalog" {
                    return;
                }
                let reference = record.metadata["_retained_output"]["output_ref"]
                    .as_str()
                    .unwrap();
                let call = ToolCall {
                    id: "page".into(),
                    name: "read_output".into(),
                    arguments: json!({"ref":reference,"stream":"text","start_line":1,"limit":1}),
                };
                let state = NativeProviderState::new(
                    "exchange",
                    "fixture",
                    "native-tools",
                    NativeProviderTarget::new("https://fixture.invalid/", "catalog").unwrap(),
                    json!({"parts":[{"functionCall":{"name":call.name,"args":call.arguments}}]}),
                    vec![NativeCallBinding::new("page", 0).unwrap()],
                )
                .unwrap();
                let mut model = self.0.clone();
                model.set_responses(vec![], false);
                model.add_response(
                    LLMResponse::new("", FinishReason::ToolCall)
                        .with_provider_state(state)
                        .unwrap()
                        .with_tool_calls(vec![call])
                        .unwrap(),
                );
                model.add_response(
                    LLMResponse::new("", FinishReason::ToolCall)
                        .with_tool_calls(vec![ToolCall {
                            id: "review".into(),
                            name: "calculator".into(),
                            arguments: json!({"expression":"1+1"}),
                        }])
                        .unwrap(),
                );
                model.add_response(LLMResponse::new("done", FinishReason::Stop));
            }
        }
        for ui in [true, false] {
            let mut model = MockLLMProvider::new("catalog");
            model.set_tool_choice(Some(ToolChoice::Auto));
            model.set_feature_support(LLMFeature::FunctionCalling, true);
            model.add_response(
                LLMResponse::new("", FinishReason::ToolCall)
                    .with_tool_calls(vec![ToolCall {
                        id: "produce".into(),
                        name: "catalog".into(),
                        arguments: json!({}),
                    }])
                    .unwrap(),
            );
            let hooks = Arc::new(Workflow(model.clone(), 0.into()));
            let source = hooks.clone();
            let host = ai_agents::OutputHost::memory("default", ["catalog"])
                .with_revision(move || Some(source.1.load(Ordering::SeqCst).to_string()));
            let yaml = "name: Catalog\nsystem_prompt: inspect\ntools: [catalog, read_output, calculator]\ntool_output: {enabled: true}\nhitl:\n  tools:\n    calculator: {require_approval: true}\nstates:\n  initial: work\n  states:\n    work:\n      autonomy:\n        enabled: true\n        mode: state_until_exit\n        hitl: {on_approval_required: pause_run}\n        completion: {response_contains: done}\n";
            let agent = Arc::new(
                ai_agents::AgentBuilder::from_yaml(yaml)
                    .unwrap()
                    .llm(Arc::new(model.clone()))
                    .tool(Arc::new(Catalog))
                    .tool(Arc::new(ai_agents::tools::CalculatorTool::new()))
                    .auto_configure_features()
                    .unwrap()
                    .hooks(hooks.clone())
                    .tool_output_host(host)
                    .build()
                    .unwrap(),
            );
            let (mut io, input, mut output) = FrontendSession::embedded();
            io.ui = ui;
            let (_guard, failures) = mpsc::channel(1);
            io.output_failed = failures;
            let (tx, rx) = mpsc::channel(32);
            let work = io.drive(
                chat_work(
                    agent.clone(),
                    String::from("inspect").into(),
                    Default::default(),
                    tx,
                ),
                rx,
            );
            let operator = async {
                while let Some(event) = output.recv().await {
                    let reply = match event {
                        Output::Prompt { id, .. } => Input::Reply {
                            id,
                            line: "yes".into(),
                        },
                        Output::Diagnostic(text) | Output::Text(text)
                            if text.contains("Approval:") =>
                        {
                            Input::Line("yes".into())
                        }
                        Output::Diagnostic(text) | Output::Text(text)
                            if text.contains("[control rejected]") =>
                        {
                            panic!("consumed response treated as invalid input: {text}")
                        }
                        _ => continue,
                    };
                    input.send(reply).await.unwrap();
                }
            };
            let result = tokio::select! {
                result = work => result,
                _ = operator => panic!("lost foreground"),
                _ = tokio::time::sleep(std::time::Duration::from_secs(10)) => panic!("foreground waiting after {} effects", hooks.1.load(Ordering::SeqCst)),
            };
            let error = result.err().expect("must preserve the disclosure refusal");
            assert!(error.is::<ProtectedSession>(), "{error:#}");
            assert!(
                matches!(error.downcast_ref::<ai_agents_core::AgentError>(),Some(ai_agents_core::AgentError::Config(reason)) if reason.contains("disclosure expired or revoked"))
            );
            assert_eq!(hooks.1.load(Ordering::SeqCst), 1);
            assert_eq!(model.call_count(), 3);
        }
    }

    struct DoneProvider;
    #[async_trait]
    impl ai_agents::llm::LLMProvider for DoneProvider {
        async fn complete(
            &self,
            _: &[ai_agents::llm::ChatMessage],
            _: Option<&ai_agents::llm::LLMConfig>,
        ) -> std::result::Result<ai_agents::llm::LLMResponse, ai_agents::llm::LLMError> {
            Ok(ai_agents::llm::LLMResponse::new(
                "done",
                ai_agents::llm::FinishReason::Stop,
            ))
        }
        async fn complete_stream(
            &self,
            _: &[ai_agents::llm::ChatMessage],
            _: Option<&ai_agents::llm::LLMConfig>,
        ) -> std::result::Result<
            Box<
                dyn futures::Stream<
                        Item = std::result::Result<
                            ai_agents::llm::LLMChunk,
                            ai_agents::llm::LLMError,
                        >,
                    > + Unpin
                    + Send,
            >,
            ai_agents::llm::LLMError,
        > {
            Ok(Box::new(futures::stream::empty()))
        }
        fn provider_name(&self) -> &str {
            "done-fixture"
        }
        fn supports(&self, _: ai_agents::llm::LLMFeature) -> bool {
            false
        }
    }

    #[tokio::test(start_paused = true)]
    async fn slow_inspection_does_not_starve_foreground_exit() {
        let agent = ai_agents::AgentBuilder::from_yaml(
            "name: SlowInspection\nsystem_prompt: Helpful\nautonomy:\n  enabled: true\n  completion: {response_contains: done}\n",
        )
        .unwrap()
        .llm(Arc::new(DoneProvider))
        .build_task_host()
        .await
        .unwrap();
        let runner = agent.task_runner().unwrap();
        let completed = runner.run("analysis", None).await.unwrap();
        let (mut io, _input, _output) = FrontendSession::embedded();
        io.eof = true;
        let (barriers, mut inspections) = mpsc::channel(1);
        let work = SETTLED_INSPECTION.scope(barriers, io.drive_restored((runner, completed)));
        let release_slow_reads = async {
            while let Some(release) = inspections.recv().await {
                // Keep each real inspection in flight across periodic observation ticks.
                tokio::time::sleep(std::time::Duration::from_millis(200)).await;
                release.send(()).unwrap();
            }
        };
        let result = tokio::time::timeout(std::time::Duration::from_secs(2), async {
            tokio::select! {
                result = work => result,
                _ = release_slow_reads => panic!("the foreground closed without its result"),
            }
        })
        .await
        .expect("a display refresh must not prevent a settled operation from exiting")
        .unwrap();
        let OperationResult::Task(result) = result.primary else {
            panic!("expected task result");
        };
        assert_eq!(result.run.status, TaskRunStatus::Completed);
        assert_eq!(result.run.counters.llm_attempts, 1);
    }

    #[tokio::test]
    async fn shutdown_drains_execution_when_the_display_sink_is_full() {
        let provider = DoneProvider;
        let agent=Arc::new(ai_agents::AgentBuilder::from_yaml("name: Backpressure\nsystem_prompt: Helpful\nautonomy:\n  enabled: true\n  completion: {response_contains: done}\n").unwrap().llm(Arc::new(provider)).build_task_host().await.unwrap());
        let runner = agent.task_runner().unwrap();
        let (input_tx, input) = mpsc::channel(1);
        let (callback_tx, callbacks) = mpsc::channel(1);
        let (output, _blocked_receiver) = mpsc::channel(1);
        output
            .send(Output::Text("already full".into()))
            .await
            .unwrap();
        let (_failure_guard, output_failed) = mpsc::channel(1);
        let mut io = FrontendSession {
            usage_warning: Default::default(),
            dashboard: None,
            delivery: None,
            #[cfg(target_os = "linux")]
            investigations: None,
            #[cfg(target_os = "linux")]
            repository_host: false,
            input,
            conversation_commands: false,
            ui: false,
            ui_generation: 0,
            endpoint: None,
            #[cfg(target_os = "linux")]
            permissions: None,
            task_observer: None,
            prompt_sequence: 0,
            queued: VecDeque::new(),
            callbacks,
            bridge: Arc::new(InputBridge {
                terminal_input: false,
                tx: callback_tx,
                show_context: Arc::new(std::sync::atomic::AtomicBool::new(true)),
                auto_approval: Arc::new(std::sync::atomic::AtomicU8::new(0)),
            }),
            eof: false,
            json: true,
            output,
            output_failed,
            suppressed_output: false,
            interrupt: Box::pin(std::future::pending()),
        };
        let (tx, rx) = mpsc::channel(1);
        let done = {
            let work = io.drive(
                task_work(
                    agent.clone(),
                    TaskStreamOperation::Run {
                        objective: "analysis".into(),
                        profile: None,
                    },
                    tx,
                    true,
                ),
                rx,
            );
            tokio::pin!(work);
            tokio::time::timeout(std::time::Duration::from_secs(10),async {
                loop {
                    tokio::select! {
                        result=&mut work=>panic!("output unexpectedly drained: {}",result.is_ok()),
                        _=tokio::task::yield_now()=>{
                            if runner.task_store().list().await.unwrap().iter().any(|row|row.status==TaskRunStatus::Completed){break;}
                        }
                    }
                }
            }).await.unwrap();
            input_tx.send(Input::Line("/quit".into())).await.unwrap();
            tokio::time::timeout(std::time::Duration::from_secs(10), &mut work)
                .await
                .expect("display pressure must not stop foreground settlement")
                .unwrap()
        };
        assert!(done.quit);
        let OperationResult::Task(result) = done.primary else {
            panic!("expected task result")
        };
        assert_eq!(result.run.status, TaskRunStatus::Completed);
        assert_eq!(result.run.counters.llm_attempts, 1);
        let mut recorded = BTreeMap::new();
        record_result(&mut recorded, (*result).clone());
        let mut late = (*result).clone();
        late.run.status = TaskRunStatus::Paused;
        late.run.revision -= 1;
        record_result(&mut recorded, late);
        assert_eq!(
            recorded[&result.run.key.run_id].run.status,
            TaskRunStatus::Completed
        );
    }
}
