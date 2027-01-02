//! Bounded same-process hosting. Only the trusted host holds the actual runners and exact results.
use super::{
    AutonomyRunner, HostRevisionSource, TaskFinalAdmission, TaskHostSession, TaskResumeInput,
    TaskRunResult, TaskRunStatus, invocation::InvocationScope,
};
use crate::{Agent, AgentResponse, RuntimeAgent, SharedBudget};
use ai_agents_core::{
    AgentError, Result, ToolCallSource, ToolExecutionContext, ToolExecutionRecord,
    ToolExecutionRequest, ToolInvoker,
};
use parking_lot::Mutex;
use serde_json::Value;
use std::{
    collections::BTreeMap,
    sync::{Arc, Weak},
};
use tokio::sync::{Notify, Semaphore, watch};
use uuid::Uuid;

#[path = "delivery.rs"]
mod delivery;
pub use delivery::*;

/// A lookup key within one live host, never a bearer credential.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct WorkId(Uuid);

impl WorkId {
    /// Opaque correlation label for numeric observations only. It cannot reconstruct a work handle.
    pub fn observation_id(self) -> Uuid {
        self.0
    }
}

/// A trusted host supplies a dedicated, exclusively owned runtime with only authorized read bindings.
/// The direct path uses the shared executor without requesting a model turn.
#[derive(Clone)]
pub enum WorkOperation {
    Task {
        runner: Arc<AutonomyRunner>,
        objective: String,
    },
    Read {
        agent: Arc<RuntimeAgent>,
        tool: String,
        arguments: Value,
    },
}

impl WorkOperation {
    // Different controller wrappers may still share one mutable runtime.
    fn runtime(&self) -> &Arc<RuntimeAgent> {
        match self {
            Self::Task { runner, .. } => runner.runtime(),
            Self::Read { agent, .. } => agent,
        }
    }

    // A retry of the original submission cannot replace a binding, even after a correction.
    fn same(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::Task {
                    runner: a,
                    objective: x,
                },
                Self::Task {
                    runner: b,
                    objective: y,
                },
            ) => Arc::ptr_eq(a, b) && x == y,
            (
                Self::Read {
                    agent: a,
                    tool: x,
                    arguments: i,
                },
                Self::Read {
                    agent: b,
                    tool: y,
                    arguments: j,
                },
            ) => a.same_runtime(b) && x == y && i == j,
            _ => false,
        }
    }
}

/// A pause is acknowledged and resumable; uncertain cleanup never becomes an ordinary terminal result.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WorkPhase {
    Queued,
    Running,
    Paused,
    Revising,
    Cancelling,
    Finished(TaskRunStatus),
    RecoveryRequired,
}

/// Compare the entire observed status on control. A host revision is not a task checkpoint revision.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WorkStatus {
    pub id: WorkId,
    pub revision: u64,
    pub objective_revision: u64,
    pub attempt: u64,
    pub phase: WorkPhase,
    pub correction_pending: bool,
    /// The original terminal result won a race with a correction that was never applied.
    pub correction_missed: bool,
}

/// Exact local evidence. Do not export raw task results, prompts or tool arguments to other actors.
#[derive(Clone)]
pub enum WorkOutcome {
    Task(Arc<TaskRunResult>),
    Read(Arc<ToolExecutionRecord>),
}

struct State {
    status: WorkStatus,
    usage_scope: Uuid,
    outcome: Option<WorkOutcome>,
    resume: Option<TaskResumeInput>,
    correction: Option<String>,
    cancelled: bool,
    stopped: bool,
}

pub(crate) type ReadCustody = Arc<Mutex<Vec<Box<dyn Send>>>>;

pub(super) struct Job {
    custody: ReadCustody,
    foreground: Arc<RuntimeAgent>,
    conversation: crate::ConversationInfo,
    actor: Option<String>,
    original: WorkOperation,
    target: Arc<dyn HostRevisionSource>,
    version: String,
    binding: (u64, u64),
    context: u64,
    session: TaskHostSession,
    state: Mutex<State>,
    changed: watch::Sender<()>,
    host_changed: watch::Sender<()>,
    ordinal: usize,
    signal: Notify,
}

impl Drop for Job {
    // Direct reads have no retained runner; a dropped host must not release uncertain effects into live chat.
    fn drop(&mut self) {
        let mut guards = self.custody.lock();
        if !guards.is_empty() {
            self.foreground.retain_abandoned_reads(&mut guards);
        }
    }
}

struct Registry {
    closed: bool,
    jobs: BTreeMap<String, Arc<Job>>,
}

/// One authenticated conversation's bounded work set. Keep it alive through shutdown and recovery.
/// The caller owns authentication, exclusive worker runtimes, external writer exclusion and target revocation.
/// All accepted keys, including terminal tombstones, count against capacity for this host's lifetime.
pub struct IndependentWorkHost {
    chat: Arc<RuntimeAgent>,
    conversation: crate::ConversationInfo,
    actor: Option<String>,
    budget: SharedBudget,
    slots: Arc<Semaphore>,
    capacity: usize,
    registry: Mutex<Registry>,
    changes: watch::Sender<()>,
    delivery: Mutex<delivery::Book>,
}

// Do not expose a private request, a path or an authorization token in an admission error.
fn denied() -> AgentError {
    AgentError::Config("independent work unavailable or stale".into())
}

impl IndependentWorkHost {
    /// Create a finite host. No worker starts until a submission succeeds.
    pub fn new(
        chat: Arc<RuntimeAgent>,
        budget: SharedBudget,
        parallel: usize,
        capacity: usize,
    ) -> Result<Self> {
        if parallel == 0 || parallel > capacity || parallel > Semaphore::MAX_PERMITS {
            return Err(denied());
        }
        Ok(Self {
            conversation: chat.session_info(),
            actor: chat.actor_id(),
            chat,
            budget,
            slots: Arc::new(Semaphore::new(parallel)),
            capacity,
            changes: watch::channel(()).0,
            delivery: Mutex::default(),
            registry: Mutex::new(Registry {
                closed: false,
                jobs: BTreeMap::new(),
            }),
        })
    }

    /// Attach a new worker builder to the foreground lock table before configuring any spawners.
    /// This does not grant tools or protect against external writers.
    pub fn worker_builder(&self, builder: crate::AgentBuilder) -> crate::AgentBuilder {
        self.chat.independent_builder(builder)
    }

    /// Use this same live account for additional foreground operations, including stream consumption.
    pub fn budget(&self) -> &SharedBudget {
        &self.budget
    }

    /// Run an ordinary foreground turn without joining any worker or modifying its pending interaction.
    pub async fn chat(&self, input: &str) -> Result<AgentResponse> {
        self.check()?;
        self.budget.scope(self.chat.chat(input)).await
    }

    // Session identity is a restriction on this live capability, not a way to acquire one.
    fn check(&self) -> Result<()> {
        let now = self.chat.session_info();
        if now.id != self.conversation.id
            || now.generation != self.conversation.generation
            || self.actor != self.chat.actor_id()
        {
            return Err(denied());
        }
        Ok(())
    }

    /// Capture owned input and a non-reusable target generation before publishing a receipt.
    /// An observed foreground provider shared with a worker can attribute calls without importing foreground context.
    /// Submit from the trusted host, not from inside managed work or a fixed-operation invocation.
    pub fn submit(
        &self,
        key: &str,
        operation: WorkOperation,
        target: Arc<dyn HostRevisionSource>,
    ) -> Result<WorkId> {
        self.check()?;
        if key.trim().is_empty()
            || key.len() > 256
            || super::current_execution().is_some()
            || CURRENT.try_with(|_| ()).is_ok()
            || !ai_agents_llm::current_invocation_evidence().is_empty()
            || matches!(&operation,WorkOperation::Task{objective,..} if objective.trim().is_empty())
            || operation.runtime().same_runtime(&self.chat)
        {
            return Err(denied());
        }
        let handle = tokio::runtime::Handle::try_current().map_err(|_| denied())?;
        let version = target.revision()?;
        if version.is_empty() {
            return Err(denied());
        }
        let mut registry = self.registry.lock();
        if registry.closed {
            return Err(denied());
        }
        if let Some(old) = registry.jobs.get(key) {
            if old.original.same(&operation)
                && Arc::ptr_eq(&old.target, &target)
                && old.version == version
            {
                return Ok(old.state.lock().status.id);
            }
            return Err(denied());
        }
        let agent = operation.runtime();
        if registry.jobs.len() >= self.capacity
            || agent.captured_task_owner().is_some()
            || registry
                .jobs
                .values()
                .any(|j| j.original.runtime().same_runtime(agent))
        {
            return Err(denied());
        }
        let id = WorkId(Uuid::new_v4());
        let job = Arc::new(Job {
            custody: Default::default(),
            foreground: self.chat.clone(),
            conversation: self.conversation,
            actor: self.actor.clone(),
            target,
            version,
            binding: agent.independent_binding(),
            context: agent.context_manager().revision(),
            original: operation,
            session: TaskHostSession::new(true),
            changed: watch::channel(()).0,
            host_changed: self.changes.clone(),
            ordinal: registry.jobs.len(),
            signal: Notify::new(),
            state: Mutex::new(State {
                usage_scope: Uuid::new_v4(),
                status: WorkStatus {
                    id,
                    revision: 0,
                    objective_revision: 0,
                    attempt: 0,
                    phase: WorkPhase::Queued,
                    correction_pending: false,
                    correction_missed: false,
                },
                outcome: None,
                resume: None,
                correction: None,
                cancelled: false,
                stopped: false,
            }),
        });
        let owner = Owner(job.clone());
        let slots = self.slots.clone();
        let inherited = InvocationScope::independent();
        let budget = self.budget.clone();
        registry.jobs.insert(key.to_owned(), job);
        handle.spawn(Box::pin(async move {
            owner.0.drive(slots, inherited, budget).await;
            drop(owner);
        }));
        Ok(id)
    }

    // A caller must retain the original host; no task or owner is adopted from an ID.
    fn job(&self, id: WorkId) -> Result<Arc<Job>> {
        self.check()?;
        self.registry
            .lock()
            .jobs
            .values()
            .find(|j| j.state.lock().status.id == id)
            .cloned()
            .ok_or_else(denied)
    }

    /// Attribute a hook observation to the running attempt. This snapshot cannot grant access or prove completion.
    pub fn current_work() -> Option<WorkStatus> {
        CURRENT.try_with(|job| job.state.lock().status).ok()
    }

    /// Observe control state without exposing task data or claiming a checkpoint.
    pub fn status(&self, id: WorkId) -> Result<WorkStatus> {
        Ok(self.job(id)?.state.lock().status)
    }

    /// Wait only for this job's next actionable pause or settled driver disposition.
    /// Dropping this wait does not cancel work or release guards.
    pub async fn wait(&self, id: WorkId) -> Result<WorkStatus> {
        let job = self.job(id)?;
        let mut changes = job.changed.subscribe();
        loop {
            self.check()?;
            {
                let state = job.state.lock();
                if state.status.phase == WorkPhase::Paused || state.stopped {
                    return Ok(state.status);
                }
            }
            changes.changed().await.map_err(|_| denied())?;
        }
    }

    /// Read exact evidence only at a current acknowledged boundary. Recheck before any later disclosure.
    pub fn outcome(&self, id: WorkId) -> Result<WorkOutcome> {
        let job = self.job(id)?;
        job.current()?;
        let state = job.state.lock();
        if !matches!(
            state.status.phase,
            WorkPhase::Paused | WorkPhase::Finished(_)
        ) || state.status.correction_pending
        {
            return Err(denied());
        }
        state.outcome.clone().ok_or_else(denied)
    }

    /// Read the exact coordinating prompt only while its acknowledged revision and owner are still current.
    pub async fn interaction(&self, seen: WorkStatus) -> Result<super::TaskHostInteraction> {
        let job = self.job(seen.id)?;
        let WorkOperation::Task { runner, .. } = &job.original else {
            return Err(denied());
        };
        let WorkOutcome::Task(result) = self.outcome(seen.id)? else {
            return Err(denied());
        };
        if seen.phase != WorkPhase::Paused || self.status(seen.id)? != seen {
            return Err(denied());
        }
        let prompt = runner
            .task_interaction(&result.run.key.run_id, result.run.revision)
            .await?
            .ok_or_else(denied)?;
        self.target_revision(seen)?;
        Ok(prompt)
    }

    /// Return the observed target generation for a still-current result, never a fresh execution grant.
    pub fn target_revision(&self, seen: WorkStatus) -> Result<String> {
        let job = self.job(seen.id)?;
        job.current()?;
        if job.state.lock().status != seen {
            return Err(denied());
        }
        Ok(job.version.clone())
    }

    /// Resume the displayed coordinating request. The runner checks the prompt and checkpoint again.
    pub fn resume(&self, seen: WorkStatus, input: TaskResumeInput) -> Result<()> {
        let job = self.job(seen.id)?;
        job.current()?;
        let mut state = job.state.lock();
        if state.status != seen || seen.phase != WorkPhase::Paused {
            return Err(denied());
        }
        let Some(WorkOutcome::Task(result)) = &state.outcome else {
            return Err(denied());
        };
        let pending = result.run.pending.as_ref().ok_or_else(denied)?;
        let matches = match (&pending.kind, &input) {
            (super::TaskPendingKind::HostContinue, TaskResumeInput::Continue) => true,
            (super::TaskPendingKind::Approval, TaskResumeInput::Approval { request_id, .. })
            | (
                super::TaskPendingKind::UserQuestion,
                TaskResumeInput::UserAnswer { request_id, .. },
            ) => request_id == &pending.id,
            _ => false,
        };
        if !matches {
            return Err(denied());
        }
        state.resume = Some(input);
        job.publish(&mut state, WorkPhase::Queued);
        job.signal.notify_one();
        Ok(())
    }

    /// Request a managed goal change. Only a safe acknowledged pause can apply it; Continue is separate.
    pub fn correct(&self, seen: WorkStatus, objective: String) -> Result<()> {
        let job = self.job(seen.id)?;
        job.current()?;
        let mut state = job.state.lock();
        if !matches!(job.original, WorkOperation::Task { .. })
            || objective.trim().is_empty()
            || state.status != seen
            || seen.correction_pending
            || !matches!(seen.phase, WorkPhase::Running | WorkPhase::Paused)
        {
            return Err(denied());
        }
        state.correction = Some(objective);
        state.status.correction_pending = true;
        job.publish(&mut state, WorkPhase::Revising);
        job.signal.notify_one();
        Ok(())
    }

    /// Request cancellation without claiming the body stopped, rolled back or settled.
    pub fn cancel(&self, seen: WorkStatus) -> Result<()> {
        self.job(seen.id)?.cancel(Some(seen))
    }

    /// A trusted operator attests that this exact direct read has stopped and its effects were reconciled.
    /// This releases only held locks, never refunds costs, repeats the read or certifies a successful result.
    pub fn acknowledge_read_cleanup(&self, seen: WorkStatus) -> Result<()> {
        let job = self.job(seen.id)?;
        let mut state = job.state.lock();
        if !matches!(job.original, WorkOperation::Read { .. })
            || state.status != seen
            || seen.phase != WorkPhase::RecoveryRequired
            || !state.stopped
        {
            return Err(denied());
        }
        job.custody.lock().clear();
        job.publish(&mut state, WorkPhase::Finished(TaskRunStatus::Incomplete));
        Ok(())
    }

    /// Stop intake, request cancellation and await every owner. Unresolved IDs must remain protected.
    /// A caller may bound the wait and retry shutdown; this never drops the owned operations.
    pub async fn shutdown(&self) -> Vec<WorkId> {
        let jobs = self.close();
        let mut unresolved = Vec::new();
        for job in jobs {
            let mut changed = job.changed.subscribe();
            while !job.state.lock().stopped {
                if changed.changed().await.is_err() {
                    break;
                }
            }
            let state = job.state.lock();
            if state.status.phase == WorkPhase::RecoveryRequired || job.session.has_protected_work()
            {
                unresolved.push(state.status.id);
            }
        }
        unresolved
    }

    // Closing must wake idle delivery even when no cancellable job remains.
    // Cleanup remains possible even after conversation replacement invalidates ordinary control.
    fn close(&self) -> Vec<Arc<Job>> {
        let jobs = {
            let mut registry = self.registry.lock();
            registry.closed = true;
            self.changes.send_replace(());
            registry.jobs.values().cloned().collect::<Vec<_>>()
        };
        for job in &jobs {
            let _ = job.cancel(None);
        }
        jobs
    }
}

impl Drop for IndependentWorkHost {
    // Signal retained owners. Only explicit shutdown can report acknowledged cleanup.
    fn drop(&mut self) {
        self.close();
    }
}

struct Owner(Arc<Job>);
impl Drop for Owner {
    // Even a panic or executor shutdown before the first poll must wake observers conservatively.
    fn drop(&mut self) {
        let mut state = self.0.state.lock();
        if !matches!(state.status.phase, WorkPhase::Finished(_)) {
            self.0.publish(&mut state, WorkPhase::RecoveryRequired);
        }
        state.stopped = true;
        self.0.changed.send_replace(());
        self.0.host_changed.send_replace(());
    }
}

tokio::task_local! {static CURRENT: Arc<Job>;}

// Direct tool execution has no task journal to hold its guards. Never displace an existing task owner.
pub(crate) fn read_custody() -> Option<ReadCustody> {
    CURRENT
        .try_with(|job| {
            matches!(job.original, WorkOperation::Read { .. }).then(|| job.custody.clone())
        })
        .ok()
        .flatten()
}

// Explicitly transport the read restriction into framework-spawned work, without extending job custody.
pub(super) fn capture() -> Option<Weak<Job>> {
    CURRENT.try_with(Arc::downgrade).ok()
}

// The invocation evidence guard denies entry if the original job has already disappeared.
pub(super) async fn scoped<F: std::future::Future>(job: Option<Weak<Job>>, work: F) -> F::Output {
    match job.and_then(|job| job.upgrade()) {
        Some(job) => CURRENT.scope(job, work).await,
        None => work.await,
    }
}

// Restrict direct lookups to their exact accepted arguments, including after approval changes.
pub(crate) fn allows(ctx: &ToolExecutionContext, args: &Value) -> bool {
    CURRENT
        .try_with(|job| {
            ctx.classification.read_only
                && !ctx.classification.destructive
                && match &job.original {
                    WorkOperation::Task { .. } => true,
                    WorkOperation::Read {
                        tool, arguments, ..
                    } => tool == &ctx.canonical_id && arguments == args,
                }
        })
        .unwrap_or(true)
}

// Only the hosting controller may stop at its own post-turn correction boundary.
pub(super) fn correcting(runner: &AutonomyRunner) -> bool {
    CURRENT.try_with(|job|matches!(&job.original,WorkOperation::Task{runner:bound,..} if std::ptr::eq(bound.as_ref(),runner)) && job.state.lock().status.correction_pending).unwrap_or(false)
}

struct Admission(Weak<Job>);
impl std::fmt::Debug for Admission {
    // Never include the host's original input in a guard diagnostic.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("IndependentAdmission")
    }
}
impl TaskFinalAdmission for Admission {
    // Enforce revocation and target freshness at actual provider and tool entry, not just submission.
    fn validate(&self) -> Result<()> {
        let job = self.0.upgrade().ok_or_else(denied)?;
        if job.state.lock().cancelled {
            return Err(denied());
        }
        job.current()
    }
    // A late cancellation must not prevent accounting for already dispatched work.
    fn validate_dispatched(&self) -> Result<()> {
        Ok(())
    }
}

impl Job {
    // The target source is live and must reject revoked access even if bytes did not change.
    fn current(&self) -> Result<()> {
        let now = self.foreground.session_info();
        if now.id != self.conversation.id
            || now.generation != self.conversation.generation
            || self.actor != self.foreground.actor_id()
            || self.target.revision()? != self.version
            || self.original.runtime().independent_binding() != self.binding
        {
            return Err(denied());
        }
        Ok(())
    }

    // Wake both selective waits and idle delivery, including cancellation before entry and cleanup transitions.
    // Neither wakeup carries evidence or consumes another job's outcome.
    fn publish(&self, state: &mut State, phase: WorkPhase) {
        state.status.phase = phase;
        state.status.revision += 1;
        self.changed.send_replace(());
        self.host_changed.send_replace(());
    }

    // A stale control must not cancel a later continuation, even for the same job.
    fn cancel(&self, seen: Option<WorkStatus>) -> Result<()> {
        let mut state = self.state.lock();
        if seen.is_some_and(|s| s != state.status)
            || matches!(
                state.status.phase,
                WorkPhase::Finished(_) | WorkPhase::RecoveryRequired
            )
        {
            return Err(denied());
        }
        if !state.cancelled {
            state.cancelled = true;
            self.publish(&mut state, WorkPhase::Cancelling);
            self.signal.notify_one();
        }
        Ok(())
    }

    // Waits and human pauses do not consume active budget. A queued resume still owns the old pause.
    // A wall expiry can interrupt queueing, never the original in-flight operation or its mandatory cleanup.
    // Attribute calls to one attempt; a confirmed correction rotates the label before publishing the next pause.
    async fn drive(
        self: &Arc<Self>,
        slots: Arc<Semaphore>,
        inherited: InvocationScope,
        budget: SharedBudget,
    ) {
        let mut paused: Option<Arc<TaskRunResult>> = None;
        loop {
            let wall = budget.snapshot().remaining_wall;
            let permit = if self.state.lock().cancelled {
                None
            } else {
                tokio::select! {biased;
                    _ = self.signal.notified() => None,
                    _ = tokio::time::sleep(wall.unwrap_or_default()), if wall.is_some() => None,
                    permit = slots.acquire() => permit.ok(),
                }
            };
            let cancel = self.state.lock().cancelled;
            let expired = budget
                .snapshot()
                .remaining_wall
                .is_some_and(|left| left.is_zero());
            if cancel || expired || self.current().is_err() {
                if let (Some(old), WorkOperation::Task { runner, .. }) = (&paused, &self.original) {
                    let cleanup = runner.cancel_paused(&old.run.key.run_id, old.run.revision);
                    let result = self
                        .session
                        .scope_runner(runner.clone(), budget.scope(Box::pin(cleanup)))
                        .await;
                    if let Ok(result) = result {
                        self.finish(WorkOutcome::Task(Arc::new(result)));
                    }
                } else {
                    let status = if cancel {
                        TaskRunStatus::Cancelled
                    } else if expired {
                        TaskRunStatus::LimitReached
                    } else {
                        TaskRunStatus::Failed
                    };
                    self.publish(&mut self.state.lock(), WorkPhase::Finished(status));
                }
                return;
            }
            if permit.is_none() {
                continue;
            }
            let (input, correction) = {
                let mut state = self.state.lock();
                if state.cancelled {
                    continue;
                }
                if paused.is_none()
                    && self.original.runtime().context_manager().revision() != self.context
                {
                    self.publish(&mut state, WorkPhase::Finished(TaskRunStatus::Failed));
                    return;
                }
                if !state.status.correction_pending {
                    self.publish(&mut state, WorkPhase::Running);
                }
                // A second correction arriving after publication belongs to the next safe boundary.
                (state.resume.take(), state.correction.take())
            };
            let guard = Arc::new(Admission(Arc::downgrade(self)));
            let operation = self.execute(paused.as_deref(), input, correction);
            let scoped = ai_agents_llm::scope_invocation_evidence(
                vec![guard],
                CURRENT.scope(self.clone(), operation),
            );
            let drive = inherited.clone().scope(budget.scope(Box::pin(scoped)));
            let result = if self.foreground.observability().is_some() {
                let label = self.state.lock().usage_scope.to_string();
                let context = ai_agents_observability::SpanContext::new_root("independent")
                    .with_tag("independent_work", label);
                ai_agents_observability::with_observation_context(context, Box::pin(drive)).await
            } else {
                drive.await
            };
            drop(permit);
            let Ok(outcome) = result else {
                return;
            };
            if let WorkOutcome::Task(ref task) = outcome
                && task.run.status == TaskRunStatus::Paused
            {
                paused = Some(task.clone());
                let wait = {
                    let mut state = self.state.lock();
                    state.outcome = Some(outcome.clone());
                    if state.cancelled || state.correction.is_some() {
                        false
                    } else {
                        if state.status.objective_revision != task.run.objective_revision {
                            state.status.attempt += 1;
                            state.usage_scope = Uuid::new_v4();
                        }
                        state.status.objective_revision = task.run.objective_revision;
                        state.status.correction_pending = false;
                        self.publish(&mut state, WorkPhase::Paused);
                        true
                    }
                };
                while wait && self.state.lock().status.phase == WorkPhase::Paused {
                    self.signal.notified().await;
                }
            } else {
                self.finish(outcome);
                return;
            }
        }
    }

    // Pin and drain the real operation, including a cancellation racing initial owner installation.
    async fn execute(
        &self,
        paused: Option<&TaskRunResult>,
        input: Option<TaskResumeInput>,
        correction: Option<String>,
    ) -> Result<WorkOutcome> {
        match &self.original {
            WorkOperation::Read {
                agent,
                tool,
                arguments,
            } => {
                let request = ToolExecutionRequest::new(
                    self.state.lock().status.id.0.to_string(),
                    tool.clone(),
                    arguments.clone(),
                    ToolCallSource::Manual,
                );
                let read = agent.invoke_tool(request);
                tokio::pin!(read);
                let record = tokio::select! {
                    result = &mut read => result?,
                    _ = self.signal.notified() => {
                        if self.state.lock().cancelled { agent.runtime_control().cancel_all(); }
                        read.await?
                    }
                };
                Ok(WorkOutcome::Read(Arc::new(record)))
            }
            WorkOperation::Task { runner, objective } => {
                let operation = async {
                    match (paused, input, correction) {
                        (None, None, None) => Box::pin(runner.run(objective, None)).await,
                        (Some(old), Some(input), None) => {
                            Box::pin(runner.resume(&old.run.key.run_id, old.run.revision, input))
                                .await
                        }
                        (Some(old), None, Some(next)) => {
                            Box::pin(runner.modify_objective_paused(
                                &old.run.key.run_id,
                                old.run.revision,
                                &next,
                                "host correction",
                            ))
                            .await
                        }
                        _ => Err(denied()),
                    }
                };
                let work = self
                    .session
                    .scope_runner(runner.clone(), Box::pin(operation));
                tokio::pin!(work);
                let result = loop {
                    tokio::select! {
                        result=&mut work=>break result?,
                        _=self.signal.notified()=>(),
                        _=self.session.changed()=>(),
                    }
                    if self.state.lock().cancelled
                        && let Some(run) = self
                            .session
                            .runs()
                            .into_iter()
                            .find(|r| r.execution_admitted() && Arc::ptr_eq(&r.runner, runner))
                    {
                        let cancel = runner.request_running_cancel(&run.key.run_id);
                        tokio::pin!(cancel);
                        break tokio::select! { result=&mut work=>result?, _=&mut cancel=>work.await? };
                    }
                };
                self.session.observe_result(runner.clone(), &result).await?;
                Ok(WorkOutcome::Task(Arc::new(result)))
            }
        }
    }

    // Only an acknowledged terminal observation with no outstanding ownership can finish normally.
    fn finish(&self, outcome: WorkOutcome) {
        let status = match &outcome {
            WorkOutcome::Task(task) => task.run.status,
            WorkOutcome::Read(record)
                if record.executed
                    && (record.timed_out
                        || record.cancelled
                        || record.metadata.get("task_effect_uncertain")
                            == Some(&Value::Bool(true))) =>
            {
                TaskRunStatus::RecoveryRequired
            }
            WorkOutcome::Read(record) if record.output_truncated => TaskRunStatus::Incomplete,
            WorkOutcome::Read(record) if record.success && record.executed => {
                TaskRunStatus::Completed
            }
            WorkOutcome::Read(_) => TaskRunStatus::Failed,
        };
        let phase = if !status.is_terminal()
            || self.session.has_protected_work()
            || !self.custody.lock().is_empty()
        {
            WorkPhase::RecoveryRequired
        } else {
            WorkPhase::Finished(status)
        };
        let mut state = self.state.lock();
        // A late correction cannot hide the winning result or relabel it with a newer objective.
        state.status.correction_missed = state.correction.take().is_some();
        state.status.correction_pending = false;
        state.outcome = Some(outcome);
        self.publish(&mut state, phase);
    }
}
