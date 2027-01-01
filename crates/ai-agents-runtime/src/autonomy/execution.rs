//! One conditional task ledger for real invocation attempts, active clocks and terminal settlement.

use super::*;
use ai_agents_core::{AgentError, LLMError, Result};
use async_trait::async_trait;
use serde_json::{Value, json};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU64, Ordering},
};
use std::time::Instant;

/// Live state supplements, never replaces, the durable owner/revision and dispatched-effect markers.
pub(crate) struct RunExecution {
    pub(crate) store: Arc<dyn TaskRunStore>,
    pub(crate) owner: Arc<RunOwner>,
    pub(crate) participants: Arc<super::participants::Participants>,
    pub(crate) targets: Arc<super::CompositionTargets>,
    acknowledged: parking_lot::RwLock<TaskRunSnapshot>,
    limits: TaskRunLimits,
    pub(crate) expiry_projection: Option<Instant>,
    pub(crate) inherited_projection: Option<Instant>,
    inherited_utc: Option<chrono::DateTime<chrono::Utc>>,
    pub(crate) run_id: String,
    pub(crate) owner_token: String,
    pub(crate) revision: Arc<AtomicU64>,
    pub(crate) serial: Arc<tokio::sync::Mutex<()>>,
    // Slot validation and frame publication are atomic with respect to other message installers, not child execution.
    pub(crate) message_admission: tokio::sync::Mutex<()>,
    pub(crate) cancellation: Arc<AtomicBool>,
    started: Instant,
    initial_active_millis: u64,
    interrupted_millis: u64,
    pub(crate) parked_approvals: parking_lot::Mutex<
        std::collections::BTreeMap<String, Vec<super::suspension::BatchApproval>>,
    >,
    pub(crate) approval_deadlines: parking_lot::Mutex<std::collections::BTreeMap<String, Instant>>,
    pub(crate) controller: parking_lot::Mutex<Option<Box<ControllerContinuation>>>,
    pub(crate) capacity_model: parking_lot::Mutex<Option<Box<TaskLoopState>>>,
    // Only the next coordinating model position can consume this selection. A resumed controller rebuilds it.
    pub(crate) working_context: parking_lot::Mutex<Option<Box<WorkingSet>>>,
    pub(crate) parked_batches:
        parking_lot::Mutex<std::collections::BTreeMap<String, TaskBatchState>>,
    pub(crate) parked_executor_cursors: parking_lot::Mutex<
        std::collections::BTreeMap<(String, String), super::suspension::TaskExecutorCursor>,
    >,
    // Declared dispatch and batch coordinators use runtime keys; message invocations use their private frame IDs.
    pub(crate) delegate_frames:
        parking_lot::Mutex<std::collections::BTreeMap<String, super::composition::DelegateFrame>>,
    stop: parking_lot::RwLock<Option<String>>,
    storage_failed: AtomicBool,
    final_evidence: parking_lot::RwLock<Option<Arc<dyn TaskFinalAdmission>>>,
    lifecycle: parking_lot::RwLock<(AutonomyProfile, LifecycleState)>,
    scope: parking_lot::RwLock<Option<EvaluationScope>>,
    mutation_generation: AtomicU64,
    todos:
        parking_lot::RwLock<Option<(ai_agents_tools::TodoStore, ai_agents_tools::TodoRunBinding)>>,
}

// Sample UTC before the remaining parent allowance so descheduling can only shorten, never extend, the saved restriction.
pub(crate) fn sample_inherited_deadline() -> Result<Option<(chrono::DateTime<chrono::Utc>, Instant)>>
{
    let Some(bound) = ai_agents_llm::current_invocation_bounds() else {
        return Ok(None);
    };
    let utc = chrono::Utc::now();
    let monotonic = Instant::now();
    let remaining = bound.remaining();
    if remaining.is_zero() {
        return Err(TaskRunStorageError::AdmissionExpired.into());
    }
    let delta = chrono::Duration::from_std(remaining)
        .map_err(|_| AgentError::Config("inherited task deadline overflow".into()))?;
    let utc = utc
        .checked_add_signed(delta)
        .ok_or_else(|| AgentError::Config("inherited task deadline overflow".into()))?;
    let monotonic = monotonic
        .checked_add(remaining)
        .ok_or_else(|| AgentError::Config("inherited task deadline overflow".into()))?;
    Ok(Some((utc, monotonic)))
}

impl RunExecution {
    /// Called only after an acknowledged running claim; restart clocks cannot be refilled here.
    /// A fresh collector cannot certify a missing historical observation interval.
    pub(crate) fn new(
        store: Arc<dyn TaskRunStore>,
        snapshot: &TaskRunSnapshot,
        lifecycle: LifecycleState,
        owner: Arc<RunOwner>,
        started: Instant,
    ) -> Result<Arc<Self>> {
        let payload: TaskCheckpointPayload = serde_json::from_value(snapshot.payload.clone())?;
        // A new collector cannot certify an earlier unobserved execution interval from a legacy image.
        if snapshot.revision > 0
            && (payload.counters.llm_attempts > 0 || payload.counters.tool_attempts > 0)
            && !payload
                .adapters
                .iter()
                .any(|adapter| adapter.id == "runtime.telemetry")
        {
            owner.telemetry.mark_missing();
        }
        // A resumed parent may impose a tighter bound; keep its monotonic cut and conservative UTC projection independently from wall revisions.
        let sampled = sample_inherited_deadline()?;
        let inherited_utc = match (
            payload.clocks.inherited_expires_at,
            sampled.map(|sample| sample.0),
        ) {
            (Some(old), Some(new)) => Some(old.min(new)),
            (old, new) => old.or(new),
        };
        let saved_inherited = payload
            .clocks
            .inherited_expires_at
            .map(|expiry| {
                let anchor = Instant::now();
                anchor
                    .checked_add((expiry - chrono::Utc::now()).to_std().unwrap_or_default())
                    .ok_or_else(|| AgentError::Config("inherited task deadline overflow".into()))
            })
            .transpose()?;
        let inherited_projection = match (saved_inherited, sampled.map(|sample| sample.1)) {
            (Some(old), Some(new)) => Some(old.min(new)),
            (old, new) => old.or(new),
        };
        let execution = Arc::new(Self {
            store,
            owner: owner.clone(),
            participants: Arc::new(super::participants::Participants::default()),
            targets: owner.targets.clone(),
            acknowledged: parking_lot::RwLock::new(snapshot.clone()),
            limits: payload.limits.clone(),
            expiry_projection: payload
                .clocks
                .expires_at
                .map(|expiry| {
                    let remaining = (expiry - chrono::Utc::now()).to_std().unwrap_or_default();
                    Instant::now()
                        .checked_add(remaining)
                        .ok_or_else(|| AgentError::Config("expiry projection overflow".into()))
                })
                .transpose()?
                .map_or(inherited_projection, |expiry| {
                    Some(inherited_projection.map_or(expiry, |inherited| expiry.min(inherited)))
                }),
            inherited_projection,
            inherited_utc,
            run_id: snapshot.key.run_id.clone(),
            owner_token: snapshot
                .owner_token
                .clone()
                .ok_or(TaskRunStorageError::Owned)?,
            revision: Arc::new(AtomicU64::new(snapshot.revision)),
            serial: Arc::new(tokio::sync::Mutex::new(())),
            message_admission: tokio::sync::Mutex::new(()),
            cancellation: Arc::new(AtomicBool::new(false)),
            started,
            initial_active_millis: payload.clocks.active_millis,
            interrupted_millis: payload.clocks.interrupted_interval_millis,
            parked_approvals: Default::default(),
            approval_deadlines: Default::default(),
            parked_batches: Default::default(),
            controller: Default::default(),
            capacity_model: Default::default(),
            working_context: Default::default(),
            parked_executor_cursors: Default::default(),
            delegate_frames: Default::default(),
            stop: parking_lot::RwLock::new(None),
            storage_failed: AtomicBool::new(false),
            final_evidence: parking_lot::RwLock::new(None),
            lifecycle: parking_lot::RwLock::new((payload.settings, lifecycle)),
            scope: parking_lot::RwLock::new(None),
            mutation_generation: AtomicU64::new(
                payload
                    .evidence
                    .tool_calls
                    .iter()
                    .filter_map(|capture| {
                        capture
                            .record
                            .metadata
                            .get("_task_identity")
                            .and_then(|identity| identity.get("mutation_generation"))
                            .and_then(Value::as_u64)
                    })
                    .max()
                    .unwrap_or(0),
            ),
            todos: parking_lot::RwLock::new(None),
        });
        if let Some(sink) = super::events::current_sink() {
            *owner.events.write() = Some(sink.clone());
            sink.owner(&owner);
            // Resume still needs exclusive Arc initialization; publish weak execution handles only when entering its scope.
        }
        Ok(execution)
    }

    /// Explicit recovery retires the original canonical binding; it cannot replace another run's list.
    pub(crate) fn release_reconciled_todos(&self) -> Result<()> {
        let mut todos = self.todos.write();
        if let Some((store, binding)) = todos.as_ref()
            && store.list_for_run(binding).is_some()
            && !store.release_run(binding)
        {
            return Err(TaskRunStorageError::Conflict.into());
        }
        *todos = None;
        Ok(())
    }

    /// Returns the immutable expiry; pause/resume must never derive it from a later admission.
    pub(crate) fn expiry(&self) -> Option<chrono::DateTime<chrono::Utc>> {
        self.acknowledged
            .read()
            .payload
            .get("clocks")
            .and_then(|clocks| clocks.get("expires_at"))
            .and_then(|expiry| serde_json::from_value(expiry.clone()).ok())
    }

    /// Rechecks a selected failed validation against the same run, next cycle and current mutation generation before provider exposure.
    /// Target revisions also require a separately retained live host admission at the provider boundary.
    pub(crate) fn validation_feedback_current(&self, identity: &EvidenceIdentity) -> bool {
        self.scope.read().as_ref().is_some_and(|scope| {
            !self.owner.work.unsettled()
                && !self.participants.unsettled()
                && identity.key == scope.key
                && identity.objective_revision == scope.objective_revision
                && identity.cycle.checked_add(1) == Some(scope.cycle)
                && identity.stage == scope.stage
                && identity.mutation_generation == self.mutation_generation()
        })
    }

    // A prepared disclosure belongs to one live coordinating cycle, including its exact target and validation attempts.
    pub(crate) fn working_context_current(&self, scope: &EvaluationScope) -> bool {
        !self.owner.is_abandoned()
            && !self.owner.work.unsettled()
            && !self.participants.unsettled()
            && self.mutation_generation() == scope.mutation_generation
            && self.scope.read().as_ref() == Some(scope)
    }

    /// Captures immutable profile policy for interaction bridges without exposing mutable controller authority.
    pub(crate) fn lifecycle_profile(&self) -> AutonomyProfile {
        self.lifecycle.read().0.clone()
    }

    /// Reads the selected interaction policy without permitting controller instructions to grant approval.
    pub(crate) fn task_interaction_policy(&self) -> Option<InteractionAction> {
        self.lifecycle
            .read()
            .0
            .hitl
            .as_ref()
            .and_then(|policy| policy.on_approval_required)
    }

    /// Questions are data requests, so restrictive profiles cannot manufacture an answer or approval.
    pub(crate) fn rejects_question(&self) -> bool {
        matches!(
            self.lifecycle
                .read()
                .0
                .hitl
                .as_ref()
                .and_then(|policy| policy.on_user_question),
            Some(InteractionAction::Reject | InteractionAction::AutoIfPolicy)
        )
    }

    /// Recomputes cumulative elapsed time; overlapping child/provider durations are not summed.
    pub(crate) fn active_millis(&self) -> Result<u64> {
        self.initial_active_millis
            .checked_add(
                u64::try_from(self.started.elapsed().as_millis())
                    .map_err(|_| AgentError::Config("active clock overflow".into()))?,
            )
            .ok_or_else(|| AgentError::Config("active clock overflow".into()))
    }

    /// Identifies the coordinating runtime within an already-admitted private execution scope.
    pub(crate) fn is_coordinator(&self, runtime_id: &str) -> bool {
        self.acknowledged.read().key.agent_id == runtime_id
    }

    /// Interrupted intervals consume admission allowance but are not folded into the persisted active counter twice.
    pub(crate) fn consumed_active_millis(&self) -> Result<u64> {
        self.active_millis()?
            .checked_add(self.interrupted_millis)
            .ok_or_else(|| AgentError::Config("recovered active clock overflow".into()))
    }

    /// Records failure provenance independently of a custom store's error variant or an earlier timeout reason.
    pub(crate) fn storage_failure(&self) {
        self.storage_failed.store(true, Ordering::Release);
        self.stop("storage_failure");
    }

    /// Ambiguous storage failures forbid normal interruption cleanup and owner release.
    pub(crate) fn has_storage_failure(&self) -> bool {
        self.storage_failed.load(Ordering::Acquire)
    }

    /// Pins the evaluated live evidence for rechecking inside the final backend write admission.
    pub(crate) fn set_final_evidence(&self, guard: Arc<dyn TaskFinalAdmission>) {
        *self.final_evidence.write() = Some(guard);
    }

    /// Stops admission even if a legacy optional-feature error handler swallows the original error.
    pub(crate) fn stop(&self, reason: &str) {
        let mut stop = self.stop.write();
        if stop.is_none() {
            *stop = Some(reason.into());
        }
    }

    /// A pure maintenance capacity refusal is a truthful limit, not an uncertain effect or a resumable model cursor.
    /// Opaque callback futures cannot be replayed as controller turns; already admitted provider reservations retain their own custody.
    pub(crate) fn stop_maintenance(&self, effects_started: bool) {
        let mut reason = self.stop.write();
        if !effects_started
            && matches!(
                reason.as_deref(),
                Some("llm_capacity" | "tool_capacity" | "priced_capacity" | "write_capacity")
            )
        {
            *reason = Some("maintenance_capacity".into());
        } else if reason.is_none() {
            *reason = Some("maintenance_failed".into());
        }
    }

    /// Only the exact pre-body capacity refusal may become a safe wait; cancellation, uncertainty and other stop reasons remain latched.
    pub(crate) fn clear_capacity_stop(&self, reason: &str) {
        let mut stopped = self.stop.write();
        if stopped.as_deref() == Some(reason)
            && matches!(
                reason,
                "llm_capacity" | "tool_capacity" | "priced_capacity" | "write_capacity"
            )
        {
            *stopped = None;
        }
    }

    /// Cancellation remains distinct from unknown effect outcomes and terminal storage status.
    pub(crate) fn stop_reason(&self) -> Option<String> {
        if self.cancellation.load(Ordering::Acquire) {
            Some("cancel_requested".into())
        } else {
            self.stop.read().clone()
        }
    }

    /// Serializes a retained-owner cancellation request with admission and signals only after the CAS is acknowledged.
    pub(crate) async fn request_cancel(&self) -> Result<TaskRunSummary> {
        self.request_cancel_at_revision(None).await
    }

    /// Checks an optional host revision under the same serial boundary as cancellation admission and validates the exact write receipt.
    /// Ambiguous writes retain recovery protection; a cancellation flag or signal alone never acknowledges cleanup.
    pub(crate) async fn request_cancel_at_revision(
        &self,
        expected: Option<u64>,
    ) -> Result<TaskRunSummary> {
        let _serial = self.serial.lock().await;
        let snapshot = self.load_owned_locked(&_serial).await?;
        if expected.is_some_and(|revision| revision != snapshot.revision) {
            return Err(TaskRunStorageError::Conflict.into());
        }
        if snapshot.cancel_requested {
            self.cancellation.store(true, Ordering::Release);
            return Ok(snapshot.summary());
        }
        let mutation = TaskRunMutation::RequestCancel {
            expected_revision: snapshot.revision,
        };
        let saved = self
            .store
            .mutate(&self.run_id, &mutation)
            .await
            .inspect_err(|_| self.storage_failure())?;
        super::store::verify_checkpoint_receipt(&snapshot, &mutation, &saved)
            .inspect_err(|_| self.storage_failure())?;
        self.revision.store(saved.revision, Ordering::Release);
        self.acknowledge_snapshot(&saved);
        self.cancellation.store(true, Ordering::Release);
        Ok(saved.summary())
    }

    /// Returns the last acknowledged state for retaining pause authority without reading an unowned claim again.
    pub(crate) fn acknowledged_snapshot(&self) -> TaskRunSnapshot {
        self.acknowledged.read().clone()
    }

    // Only the coordinator enforcing this goal's evidence ceiling can use the retained executable.
    // A new objective or a child must never inherit an earlier host selection.
    pub(crate) fn evidence_backend(
        &self,
        agent: &crate::RuntimeAgent,
        id: &str,
    ) -> Option<ai_agents_core::HostToolBinding> {
        let binding = self.owner.evidence_backends.read().get(id).cloned()?;
        if super::current_child_operation().is_some()
            || !Arc::ptr_eq(&agent.captured_task_owner()?, &self.owner)
        {
            return None;
        }
        let snapshot = self.acknowledged.read();
        let payload = &snapshot.payload;
        let (_, work) = super::rework::restriction(
            payload["evidence"]["records"]
                .as_array()?
                .iter()
                .filter(|r| r["origin"] == "controller")
                .map(|r| &r["data"]),
            payload["objective_revision"].as_u64()?,
        )?;
        work["work"].get("evidence").map(|_| binding)
    }

    // Read only the last acknowledged controller decision; serialized IDs never add to the caller's grants.
    pub(crate) fn rework_allows(
        &self,
        agent: &crate::RuntimeAgent,
        tool: &str,
        args: &Value,
        dispatched: bool,
    ) -> bool {
        let snapshot = self.acknowledged.read();
        let payload = &snapshot.payload;
        let Some(records) = payload["evidence"]["records"].as_array() else {
            return false;
        };
        let Some(goal) = payload["objective_revision"].as_u64() else {
            return false;
        };
        let Some((scope, value)) = super::rework::restriction(
            records
                .iter()
                .filter(|r| r["origin"] == "controller")
                .map(|r| &r["data"]),
            goal,
        ) else {
            return true;
        };
        if !payload["counters"]["tool_attempts"]
            .as_u64()
            .is_some_and(|attempts| super::rework::permits(value, attempts, tool, args, dispatched))
            || super::current_child_operation().is_some()
            || snapshot.cancel_requested
            || self.owner.check().is_err()
        {
            return false;
        }
        // Sample host sources outside the journal lock. An earlier approval cannot renew a stale evidence target.
        let evidence_scope = if value["work"].get("evidence").is_some() {
            let Ok(scope) = serde_json::from_value::<EvaluationScope>(scope.clone()) else {
                return false;
            };
            if scope.key != snapshot.key {
                return false;
            }
            Some(scope)
        } else {
            None
        };
        drop(snapshot);
        agent
            .captured_task_owner()
            .is_some_and(|owner| Arc::ptr_eq(&owner, &self.owner))
            && evidence_scope.is_none_or(|scope| {
                agent.evidence_backend_current(&self.owner, tool)
                    && agent
                        .autonomy_extensions()
                        .ensure_targets_current(&scope)
                        .is_ok()
            })
    }

    // Return only the unique acknowledged retained answer from the live coordinator's current goal.
    // A second question is ambiguous even when its result failed. Never fall back to an earlier positive answer.
    pub(crate) fn retained_choice(
        &self,
        question: &str,
        registry: u64,
    ) -> Option<(Value, String, Value)> {
        let snapshot = self.acknowledged.read();
        if snapshot.cancel_requested
            || snapshot.owner_token.as_deref() != Some(&self.owner_token)
            || self.stop_reason().is_some()
            || self.owner.check().is_err()
        {
            return None;
        }
        let goal = snapshot.payload.get("objective_revision")?.as_u64()?;
        let mut answer = None;
        for item in snapshot
            .payload
            .get("evidence")?
            .get("tool_calls")?
            .as_array()?
        {
            if item["record"]["canonical_id"] != question {
                continue;
            }
            let capture: TaskToolEvidence = serde_json::from_value(item.clone()).ok()?;
            let record = capture.record;
            let identity: EvidenceIdentity =
                serde_json::from_value(record.metadata.get("_task_identity")?.clone()).ok()?;
            if identity.objective_revision != goal {
                continue;
            }
            if answer.is_some()
                || identity.key != snapshot.key
                || capture.run_id != self.run_id
                || capture.origin != "shared_executor"
                || capture.sequence != identity.sequence
                || record.metadata.get("_task_runtime_id")?.as_str()? != snapshot.key.agent_id
                || !record.metadata.get("_task_child_operation")?.is_null()
                || record.registry_version != registry
                || !tool_record_eligible(&record)
                || !record.success
                || record.output_truncated
            {
                return None;
            }
            let digest = record.metadata.get("_task_retained_question")?.clone();
            let response: ai_agents_tools::QuestionResponse =
                serde_json::from_str(&record.output).ok()?;
            let [choice] = response.selected.as_slice() else {
                return None;
            };
            if !response.answered
                || response.unavailable
                || response.timed_out
                || response.other_text.is_some()
            {
                return None;
            }
            answer = Some((record.executed_arguments, choice.clone(), digest));
        }
        answer
    }

    /// Copies a lifecycle decision before later executor admission; it can only narrow grants.
    pub(crate) fn set_lifecycle(&self, profile: &AutonomyProfile, state: &LifecycleState) {
        *self.lifecycle.write() = (profile.clone(), state.clone());
    }

    /// Read the context policy of this admitted run, including after a checkpoint resume.
    pub(crate) fn conversation_context(&self) -> Option<TaskConversationContext> {
        self.lifecycle.read().0.conversation_context
    }

    // A paused task may keep its owner while changing goals, so the run ID alone cannot authorize output.
    pub(crate) fn output_revision(&self) -> Option<u64> {
        self.scope.read().as_ref().map(|s| s.objective_revision)
    }

    /// Child operation cursors share the coordinator cycle rather than restarting their own allowance.
    pub(crate) fn current_cycle(&self) -> u64 {
        self.scope.read().as_ref().map_or(0, |scope| scope.cycle)
    }

    /// Installs the controller's immutable capture identity before dispatching this cycle.
    /// Seed the inventory fence on reconstructed owners as well as on first entry.
    /// Stage attribution changes only for subsequent spans; already dispatched provider/background spans keep their captured labels.
    pub(crate) fn set_scope(&self, scope: &EvaluationScope) {
        self.owner.observed_goal.fetch_max(
            scope.objective_revision,
            std::sync::atomic::Ordering::Release,
        );
        ai_agents_observability::context::update_observation_tags(std::collections::HashMap::from(
            [(
                "custom:task_stage".into(),
                scope
                    .stage
                    .as_deref()
                    .map(super::events::safe_text)
                    .unwrap_or(Value::Null)
                    .to_string(),
            )],
        ));
        *self.scope.write() = Some(scope.clone());
    }

    /// Retains only the canonical run binding; checkpoint copies never authorize live progress-gated work.
    pub(crate) fn install_todos(
        &self,
        store: ai_agents_tools::TodoStore,
        binding: ai_agents_tools::TodoRunBinding,
    ) {
        *self.todos.write() = Some((store, binding));
    }

    /// Task-local todo authority is captured before polling, including across framework spawn boundaries.
    pub(crate) fn task_todos(
        &self,
    ) -> Option<(ai_agents_tools::TodoStore, ai_agents_tools::TodoRunBinding)> {
        self.todos.read().clone()
    }

    /// Progress exemptions waive only this predicate and require private host authority for validation work.
    pub(crate) fn progress_allows(
        &self,
        args: &Value,
        ctx: &ai_agents_core::ToolExecutionContext,
    ) -> bool {
        let lifecycle = self.lifecycle.read();
        let Some(progress) = &lifecycle.0.progress else {
            return true;
        };
        if ctx.canonical_id == progress.todo_tool.as_deref().unwrap_or("todo")
            || ctx.canonical_id == "ask_user"
        {
            return true;
        }
        let request = ai_agents_core::ToolExecutionRequest::new(
            &ctx.call_id,
            &ctx.requested_name,
            args.clone(),
            ctx.source.clone(),
        );
        if super::validation_extra_grant(
            &self.acknowledged.read().key.agent_id,
            &request,
            &ctx.canonical_id,
            args,
        )
        .is_some()
        {
            return true;
        }
        if progress
            .enforce_for_tools
            .as_ref()
            .is_some_and(|tools| !tools.contains(&ctx.canonical_id))
        {
            return true;
        }
        if progress.require_todos != Some(true) && progress.require_active_todo != Some(true) {
            return true;
        }
        let todos = self.todos.read();
        let Some((store, binding)) = todos.as_ref() else {
            return false;
        };
        let Some(items) = store.list_for_run(binding) else {
            return false;
        };
        (progress.require_todos != Some(true) || !items.is_empty())
            && (progress.require_active_todo != Some(true)
                || items
                    .iter()
                    .filter(|item| item.status == ai_agents_tools::TodoStatus::InProgress)
                    .count()
                    == 1)
    }

    /// Managed mutation attempts invalidate old validation even when their final effect is uncertain.
    pub(crate) fn mutation_generation(&self) -> u64 {
        self.mutation_generation.load(Ordering::Acquire)
    }

    /// A finalized shared-executor hop is captured once with private run/cycle authority.
    /// Fallbacks keep the model call ID but must not collapse distinct logical hops into an ancestor's evidence.
    /// Only a newly acknowledged capture emits a redacted result event, outside ledger serialization; event delivery supplies no completion credit.
    pub(crate) async fn capture_tool_record(
        &self,
        record: &ai_agents_core::ToolExecutionRecord,
        runtime_id: &str,
    ) -> Result<()> {
        let mut scope = self
            .scope
            .read()
            .clone()
            .ok_or_else(|| AgentError::Config("task evidence scope missing".into()))?;
        if record.executed
            && record
                .metadata
                .get("classification")
                .and_then(|value| value.get("read_only"))
                .and_then(Value::as_bool)
                != Some(true)
        {
            self.mutation_generation
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |generation| {
                    generation.checked_add(1)
                })
                .map_err(|_| AgentError::Config("mutation generation overflow".into()))?;
        }
        scope.mutation_generation = self.mutation_generation();
        let operation = super::current_child_operation();
        let mut fresh = false;
        self.update(|payload| {
            if payload.evidence.tool_calls.iter().any(|capture| {
                capture.record.call_id == record.call_id
                    && capture
                        .record
                        .metadata
                        .get("_task_runtime_id")
                        .and_then(Value::as_str)
                        == Some(runtime_id)
                    && capture.record.metadata.get("_task_child_operation")
                        == Some(&serde_json::to_value(&operation).unwrap_or(Value::Null))
                    && capture.record.metadata.get("_task_executor_hop")
                        == record.metadata.get("_task_executor_hop")
            }) {
                return Ok(());
            }
            fresh = true;
            let sequence = payload.evidence.tool_calls.len() as u64;
            let identity = EvidenceIdentity {
                key: scope.key.clone(),
                objective_revision: scope.objective_revision,
                cycle: scope.cycle,
                sequence,
                stage: scope.stage.clone(),
                attempt: None,
                config_identity: String::new(),
                target: None,
                target_revision: None,
                mutation_generation: scope.mutation_generation,
                validation_dependencies: Default::default(),
            };
            let mut record = record.clone();
            record
                .metadata
                .insert("_task_runtime_id".into(), json!(runtime_id));
            record
                .metadata
                .insert("_task_child_operation".into(), json!(operation));
            record
                .metadata
                .insert("_task_identity".into(), serde_json::to_value(identity)?);
            payload.evidence.tool_calls.push(TaskToolEvidence {
                run_id: self.run_id.clone(),
                sequence,
                stage: scope.stage,
                attempt: None,
                origin: "shared_executor".into(),
                record,
            });
            Ok(())
        })
        .await?;
        if fresh {
            super::events::emit(self, super::events::TaskRunEventKind::ToolCompleted, || json!({"runtime":super::events::safe_text(runtime_id),"operation":operation.as_deref().map(super::events::safe_text),"call":super::events::safe_text(&record.call_id),"tool":super::events::safe_text(&record.canonical_id),"source":super::events::safe_source(&record.source),"executed":record.executed,"success":record.success,"eligible_at_record":super::evidence::executed(record),"output":super::events::safe_text(&record.output)})).await;
        }
        Ok(())
    }

    /// Final invocation checks the current stage, not a predicate cached before approval.
    pub(crate) fn allows_tool(&self, tool: &str) -> bool {
        let state = self.lifecycle.read();
        state.1.allows_tool(&state.0, tool)
    }

    /// Serializes controller and journal writes; new active intervals use acknowledged storage time so wall-clock rollback cannot invalidate them.
    /// Monotonic active accounting is unchanged; heap-owned decoding bounds nested participant polling stacks.
    pub(crate) fn update<'a>(
        &'a self,
        change: impl FnOnce(&mut TaskCheckpointPayload) -> Result<()> + Send + 'a,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<TaskRunSnapshot>> + Send + 'a>>
    {
        Box::pin(async move {
            let _serial = self.serial.lock().await;
            let snapshot = self.load_owned_locked(&_serial).await?;
            let mut payload: Box<TaskCheckpointPayload> =
                serde_json::from_value(snapshot.payload.clone())?;
            let was_active = payload.clocks.active_interval_started_at.is_some();
            change(&mut payload)?;
            if !was_active && payload.clocks.active_interval_started_at.is_some() {
                payload.clocks.active_interval_started_at = Some(snapshot.updated_at);
            }
            payload.clocks.active_millis = self.active_millis()?;
            self.save(snapshot, payload, TaskRunStatus::Running).await
        })
    }

    /// Owned reads share the writer boundary so a sibling acknowledgement cannot invalidate a snapshot while storage is returning it.
    pub(crate) async fn load_owned(&self) -> Result<TaskRunSnapshot> {
        let serial = self.serial.lock().await;
        Box::pin(self.load_owned_locked(&serial)).await
    }

    /// Callers already holding the exact journal mutex avoid recursive acquisition without weakening ownership or cancellation checks.
    pub(crate) async fn load_owned_locked(
        &self,
        serial: &tokio::sync::MutexGuard<'_, ()>,
    ) -> Result<TaskRunSnapshot> {
        if !std::ptr::eq(tokio::sync::MutexGuard::mutex(serial), self.serial.as_ref()) {
            return Err(AgentError::Config(
                "owned task read requires its own journal guard".into(),
            ));
        }
        let snapshot = self
            .store
            .load(&self.run_id)
            .await
            .inspect_err(|_| self.storage_failure())?
            .ok_or_else(|| {
                self.storage_failure();
                AgentError::from(TaskRunStorageError::NotFound)
            })?;
        if snapshot.cancel_requested {
            self.cancellation.store(true, Ordering::Release);
            let acknowledged = self.acknowledged.read().clone();
            if snapshot.status == TaskRunStatus::Running
                && snapshot.owner_token == acknowledged.owner_token
                && snapshot.key == acknowledged.key
                && snapshot.actor_id == acknowledged.actor_id
                && snapshot.created_at == acknowledged.created_at
                && snapshot.payload == acknowledged.payload
                && snapshot.revision > acknowledged.revision
            {
                self.revision.store(snapshot.revision, Ordering::Release);
                *self.acknowledged.write() = snapshot.clone();
            }
        }
        if snapshot.owner_token.as_deref() != Some(&self.owner_token)
            || snapshot.revision != self.revision.load(Ordering::Acquire)
            || snapshot.status != TaskRunStatus::Running
        {
            self.stop("owner_conflict");
            return Err(TaskRunStorageError::Conflict.into());
        }
        if snapshot.cancel_requested {
            self.cancellation.store(true, Ordering::Release);
        }
        Ok(snapshot)
    }

    /// Credits only the admitted coordinating skill while its original live binding still holds across load and save acknowledgements.
    /// A stale or uncertain committed write is not usable completion authority and does not certify rollback of already executed effects.
    pub(crate) async fn complete_skill_segment(
        &self,
        skill: &ai_agents_skills::SkillDefinition,
        binding: &dyn TaskFinalAdmission,
    ) -> Result<()> {
        let admitted = self.owner.skill.read().clone();
        if admitted.as_ref().is_none_or(|entry| entry.id != skill.id)
            || self.lifecycle.read().1.strategy != ExecutionStrategy::Skill
        {
            return Ok(());
        }
        if serde_json::to_value(admitted.as_ref().unwrap())? != serde_json::to_value(skill)? {
            return Err(TaskRunStorageError::InvalidCheckpoint.into());
        }
        self.update(|payload| {
            binding.validate()?;
            let controller = payload
                .adapters
                .iter_mut()
                .find(|adapter| adapter.id == "runtime.controller")
                .ok_or(TaskRunStorageError::InvalidCheckpoint)?;
            let mut lifecycle: LifecycleState =
                serde_json::from_value(controller.state["lifecycle"].clone())?;
            lifecycle.skill_segment_completed = true;
            controller.state["lifecycle"] = serde_json::to_value(lifecycle)?;
            Ok(())
        })
        .await?;
        binding.validate()?;
        self.lifecycle.write().1.skill_segment_completed = true;
        Ok(())
    }

    /// Scope identity does not force scripted work when the explicitly selected execution strategy is model-led or lifecycle-led.
    pub(crate) fn needs_skill_segment(&self) -> bool {
        self.lifecycle.read().1.needs_skill_segment()
    }

    /// Returns the acknowledged live lifecycle after a nested skill completes, without replacing controller stage ownership.
    pub(crate) fn skill_segment_completed(&self) -> bool {
        self.lifecycle.read().1.skill_segment_completed
    }

    /// Persisted marker and final checks precede dispatch; an exact-cap result is allowed to complete.
    pub(crate) async fn admit(&self, tool: Option<&str>) -> Result<String> {
        Box::pin(self.admit_resources(tool, None, None, None)).await
    }

    /// Footprints are computed from the actual implementation and approved arguments while existing executor locks are held.
    /// Box the conditional resource journal before nesting child-tool polling so exact checkpoint temporaries do not multiply on the host stack.
    #[cfg(test)]
    pub(crate) async fn admit_tool(
        &self,
        tool: &dyn ai_agents_core::Tool,
        args: &Value,
        ctx: &ai_agents_core::ToolExecutionContext,
    ) -> Result<(String, Option<ToolWriteFootprint>)> {
        let (id, prepared) = self.admit_tool_path(tool, args, ctx, false).await?;
        Ok((id, prepared.map(|prepared| prepared.footprint)))
    }

    /// Selects the actual ordinary or resumed-answer implementation and retains its exact live footprint binding through admission.
    /// The caller keeps that binding through final revalidation, body execution and settlement; only inert target data is journaled.
    pub(crate) async fn admit_tool_path(
        &self,
        tool: &dyn ai_agents_core::Tool,
        args: &Value,
        ctx: &ai_agents_core::ToolExecutionContext,
        question: bool,
    ) -> Result<(String, Option<ai_agents_core::autonomy::ToolWriteAdmission>)> {
        if !self.progress_allows(args, ctx) {
            return Err(AgentError::Tool(
                "task work requires canonical todo progress before invocation".into(),
            ));
        }
        let footprint = if let Some(limit) = self.limits.max_declared_write_paths {
            Some(
                if question {
                    tool.prepare_question_write_footprint(
                        args,
                        ctx,
                        usize::try_from(limit).unwrap_or(usize::MAX),
                    )
                } else {
                    tool.prepare_write_footprint(
                        args,
                        ctx,
                        usize::try_from(limit).unwrap_or(usize::MAX),
                    )
                }?
                .ok_or_else(|| {
                    AgentError::Tool(
                        "declared write limit requires a verified footprint binding".into(),
                    )
                })?,
            )
        } else {
            None
        };
        let id = Box::pin(self.admit_resources(
            Some(&ctx.canonical_id),
            Some(args),
            None,
            footprint.as_ref().map(|prepared| &prepared.footprint),
        ))
        .await?;
        Ok((id, footprint))
    }

    /// Commit a restricted evidence attempt under the same serial guard as its cumulative counter.
    /// Atomic commitment includes settled charges and every outstanding conservative upper bound or target union.
    /// Live witnesses distinguish a pure resource refusal from any acknowledged admission; only the former can suspend without uncertain execution.
    async fn admit_resources(
        &self,
        tool: Option<&str>,
        args: Option<&Value>,
        priced: Option<ProviderCostBound>,
        footprint: Option<&ToolWriteFootprint>,
    ) -> Result<String> {
        let id = uuid::Uuid::new_v4().to_string();
        self.update(|payload| {
            self.check(payload)?;
            if tool.is_none()
                && let Some(limit) = payload.limits.max_micro_usd
            {
                let bound = priced.as_ref().ok_or_else(|| {
                    self.stop("priced_capability_missing");
                    AgentError::Config(
                        "priced request has no verified provider accounting binding".into(),
                    )
                })?;
                bound.validate(&bound.request_id)?;
                let pin_id = format!("priced-provider:{}", bound.provider_identity);
                let config = json!({"pricing_identity":bound.pricing_identity});
                if let Some(pin) = payload.adapters.iter().find(|binding| binding.id == pin_id) {
                    if pin.config != config {
                        self.stop("pricing_identity_changed");
                        return Err(AgentError::Config("run pricing identity changed".into()));
                    }
                } else {
                    payload.adapters.push(TaskAdapterCheckpoint {
                        id: pin_id,
                        adapter: "runtime.priced_provider".into(),
                        contract_version: 1,
                        config,
                        state: Value::Null,
                    });
                }
                let committed = payload
                    .reservations
                    .iter()
                    .filter(|reservation| {
                        matches!(
                            reservation.state,
                            TaskEffectState::Reserved
                                | TaskEffectState::Dispatched
                                | TaskEffectState::Suspended
                                | TaskEffectState::Uncertain
                        )
                    })
                    .try_fold(payload.counters.charged_micro_usd, |total, reservation| {
                        total.checked_add(
                            reservation
                                .reserved_micro_usd
                                .saturating_sub(reservation.charged_micro_usd),
                        )
                    })
                    .and_then(|total| total.checked_add(bound.max_micro_usd));
                if committed.is_none_or(|total| total > limit) {
                    super::invocation::capacity_denied("priced_capacity");
                    self.stop("priced_capacity");
                    return Err(AgentError::Other(
                        "autonomy priced capacity exhausted".into(),
                    ));
                }
                payload.adapters.push(TaskAdapterCheckpoint {
                    id: format!("priced-attempt:{id}"),
                    adapter: "runtime.priced_request".into(),
                    contract_version: 1,
                    config: serde_json::to_value(bound)?,
                    state: Value::Null,
                });
            }
            if let Some(footprint) = footprint {
                if footprint.binding_identity.trim().is_empty()
                    || footprint.targets.iter().any(|target| target.is_empty())
                {
                    return Err(AgentError::Config("invalid footprint binding".into()));
                }
                let mut targets: std::collections::BTreeSet<_> =
                    payload.declared_write_targets.iter().cloned().collect();
                targets.extend(footprint.targets.iter().cloned());
                if payload
                    .limits
                    .max_declared_write_paths
                    .is_some_and(|limit| targets.len() > limit as usize)
                {
                    super::invocation::capacity_denied("write_capacity");
                    self.stop("write_capacity");
                    return Err(AgentError::Tool(
                        "autonomy declared write capacity exhausted".into(),
                    ));
                }
                payload.declared_write_targets = targets.into_iter().collect();
                payload.adapters.push(TaskAdapterCheckpoint {
                    id: format!("footprint-attempt:{id}"),
                    adapter: "runtime.write_footprint".into(),
                    contract_version: 1,
                    config: serde_json::to_value(footprint)?,
                    state: Value::Null,
                });
            }
            if let Some(tool) = tool {
                if let Some((_, value)) = super::rework::restriction(
                    payload
                        .evidence
                        .records
                        .iter()
                        .filter(|r| r.origin == "controller")
                        .map(|r| &r.data),
                    payload.objective_revision,
                ) && !args.is_some_and(|a| {
                    super::rework::permits(value, payload.counters.tool_attempts, tool, a, false)
                }) {
                    return Err(AgentError::Tool(
                        "task rework does not allow this operation".into(),
                    ));
                }
                if !self.allows_tool(tool) {
                    return Err(AgentError::Tool("autonomy lifecycle denies tool".into()));
                }
                if payload
                    .limits
                    .max_tool_calls
                    .is_some_and(|limit| payload.counters.tool_attempts >= u64::from(limit))
                    || (tool == "command"
                        && payload.limits.max_command_calls.is_some_and(|limit| {
                            payload.counters.command_attempts >= u64::from(limit)
                        }))
                {
                    super::invocation::capacity_denied("tool_capacity");
                    self.stop("tool_capacity");
                    return Err(AgentError::Other("autonomy tool capacity exhausted".into()));
                }
                payload.counters.tool_attempts = payload
                    .counters
                    .tool_attempts
                    .checked_add(1)
                    .ok_or_else(|| AgentError::Config("tool counter overflow".into()))?;
                if tool == "command" {
                    payload.counters.command_attempts = payload
                        .counters
                        .command_attempts
                        .checked_add(1)
                        .ok_or_else(|| AgentError::Config("command counter overflow".into()))?;
                }
            } else {
                if payload
                    .limits
                    .max_llm_calls
                    .is_some_and(|limit| payload.counters.llm_attempts >= u64::from(limit))
                {
                    super::invocation::capacity_denied("llm_capacity");
                    self.stop("llm_capacity");
                    return Err(AgentError::Other("autonomy LLM capacity exhausted".into()));
                }
                payload.counters.llm_attempts = payload
                    .counters
                    .llm_attempts
                    .checked_add(1)
                    .ok_or_else(|| AgentError::Config("LLM counter overflow".into()))?;
            }
            payload.adapters.push(TaskAdapterCheckpoint {
                id: format!("invocation:{id}"),
                adapter: "runtime.invocation".into(),
                contract_version: 1,
                config: json!({"tool":tool}),
                state: Value::Null,
            });
            payload.reservations.push(TaskReservation {
                id: id.clone(),
                state: TaskEffectState::Dispatched,
                reserved_micro_usd: priced.as_ref().map_or(0, |bound| bound.max_micro_usd),
                charged_micro_usd: 0,
                write_targets: footprint
                    .map_or_else(Vec::new, |footprint| footprint.targets.clone()),
                result: None,
            });
            Ok(())
        })
        .await?;
        super::invocation::capacity_admitted(&id);
        // Reload under serialization so a sibling settlement cannot turn an owned revision into a spurious conflict.
        let admission_check = {
            let _serial = self.serial.lock().await;
            let snapshot = self.load_owned_locked(&_serial).await?;
            if snapshot.cancel_requested {
                self.cancellation.store(true, Ordering::Release);
            }
            let payload: TaskCheckpointPayload = serde_json::from_value(snapshot.payload)?;
            self.check(&payload)
        };
        if let Err(error) = admission_check {
            self.settle(&id, json!({"not_invoked":true}), false).await?;
            return Err(error);
        }
        Ok(id)
    }

    /// Exact results are acknowledged before publication; uncertain effects remain non-replayable.
    pub(crate) async fn settle(&self, id: &str, result: Value, uncertain: bool) -> Result<()> {
        self.settle_with_cost(id, result, uncertain, None).await
    }

    /// Trustworthy request-matched billing releases unused price commitment; errors and missing usage retain the full bound.
    async fn settle_with_cost(
        &self,
        id: &str,
        result: Value,
        uncertain: bool,
        settlement: Option<ProviderCostSettlement>,
    ) -> Result<()> {
        if uncertain {
            self.stop("uncertain_effect");
        }
        self.update(|payload| {
            let bound = payload
                .adapters
                .iter()
                .find(|binding| binding.id == format!("priced-attempt:{id}"))
                .map(|binding| serde_json::from_value::<ProviderCostBound>(binding.config.clone()))
                .transpose()?;
            if let Some(settlement) = &settlement {
                let bound = bound.as_ref().ok_or_else(|| {
                    AgentError::Config("settlement lacks a priced admission".into())
                })?;
                validate_cost_settlement(bound, settlement)?;
            }
            let reservation = payload
                .reservations
                .iter_mut()
                .find(|r| r.id == id)
                .ok_or(TaskRunStorageError::InvalidCheckpoint)?;
            if !matches!(
                reservation.state,
                TaskEffectState::Dispatched | TaskEffectState::Suspended
            ) {
                return Err(TaskRunStorageError::Conflict.into());
            }
            reservation.state = if uncertain {
                TaskEffectState::Uncertain
            } else {
                TaskEffectState::Completed
            };
            if !uncertain {
                let charge = if result.get("not_invoked") == Some(&Value::Bool(true)) {
                    0
                } else {
                    settlement
                        .as_ref()
                        .map_or(reservation.reserved_micro_usd, |settlement| {
                            settlement.charged_micro_usd
                        })
                };
                reservation.charged_micro_usd = charge;
                payload.counters.charged_micro_usd = payload
                    .counters
                    .charged_micro_usd
                    .checked_add(charge)
                    .ok_or_else(|| AgentError::Config("priced settlement overflow".into()))?;
            }
            let not_invoked = !uncertain && result.get("not_invoked") == Some(&Value::Bool(true));
            let released_targets = reservation.write_targets.clone();
            reservation.result = Some(result);
            if not_invoked {
                let invocation = payload
                    .adapters
                    .iter()
                    .find(|binding| binding.id == format!("invocation:{id}"))
                    .ok_or(TaskRunStorageError::InvalidCheckpoint)?;
                if let Some(tool) = invocation.config.get("tool").and_then(Value::as_str) {
                    payload.counters.tool_attempts = payload
                        .counters
                        .tool_attempts
                        .checked_sub(1)
                        .ok_or(TaskRunStorageError::InvalidCheckpoint)?;
                    if tool == "command" {
                        payload.counters.command_attempts = payload
                            .counters
                            .command_attempts
                            .checked_sub(1)
                            .ok_or(TaskRunStorageError::InvalidCheckpoint)?;
                    }
                } else {
                    payload.counters.llm_attempts = payload
                        .counters
                        .llm_attempts
                        .checked_sub(1)
                        .ok_or(TaskRunStorageError::InvalidCheckpoint)?;
                }
                payload.declared_write_targets.retain(|target| {
                    !released_targets.contains(target)
                        || payload.reservations.iter().any(|reservation| {
                            reservation.write_targets.contains(target)
                                && !(reservation.state == TaskEffectState::Completed
                                    && reservation
                                        .result
                                        .as_ref()
                                        .and_then(|result| result.get("not_invoked"))
                                        == Some(&Value::Bool(true)))
                        })
                });
            }
            Ok(())
        })
        .await?;
        Ok(())
    }

    /// Intersect live shared, task and inherited clocks without exporting an active budget as a permanent wall deadline.
    /// Local composition time does not replace the coordinating run's independent aggregate clock.
    pub(crate) fn remaining_duration(&self) -> Option<std::time::Duration> {
        let consumed = match self.consumed_active_millis() {
            Ok(consumed) => consumed,
            Err(_) => {
                self.stop("time_violation");
                return Some(std::time::Duration::ZERO);
            }
        };
        let active = self.limits.max_active_time_seconds.map(|seconds| {
            std::time::Duration::from_secs(seconds)
                .saturating_sub(std::time::Duration::from_millis(consumed))
        });
        [
            active,
            self.owner.budgets.remaining(),
            self.expiry_projection
                .map(|expiry| expiry.saturating_duration_since(Instant::now())),
            super::composition::current_composition_deadline()
                .map(|deadline| deadline.saturating_duration_since(super::invocation_clock::now())),
        ]
        .into_iter()
        .flatten()
        .min()
    }

    /// Projects the existing allowance from an earlier anchor so storage waits cannot renew the original bound.
    pub(crate) fn final_deadline(&self) -> Result<Option<Instant>> {
        let anchor = Instant::now();
        self.remaining_duration()
            .map(|remaining| {
                anchor
                    .checked_add(remaining)
                    .ok_or_else(|| AgentError::Config("final deadline overflow".into()))
            })
            .transpose()
    }

    /// Gate waits retain owner, cancellation and inherited operation restrictions even when no aggregate timer exists.
    pub(crate) async fn acquire_runtime_gate(
        &self,
        gate: Arc<tokio::sync::Mutex<()>>,
    ) -> Result<tokio::sync::OwnedMutexGuard<()>> {
        let inherited = ai_agents_llm::current_invocation_bounds();
        let waiting = async {
            let lock = gate.lock_owned();
            tokio::pin!(lock);
            loop {
                if self.cancellation.load(Ordering::Acquire)
                    || inherited.is_some_and(|bound| bound.remaining().is_zero())
                    || ai_agents_core::autonomy::InvocationAdmission::execution_stopped(self)
                {
                    return Err(AgentError::Other(
                        "task runtime gate admission cancelled or expired".into(),
                    ));
                }
                tokio::select! {
                    guard = &mut lock => {
                        if self.cancellation.load(Ordering::Acquire)
                            || inherited.is_some_and(|bound| bound.remaining().is_zero())
                            || ai_agents_core::autonomy::InvocationAdmission::execution_stopped(self)
                        {
                            return Err(AgentError::Other("task runtime gate admission cancelled or expired".into()));
                        }
                        return Ok(guard);
                    }
                    _ = tokio::time::sleep(std::time::Duration::from_millis(10)) => {}
                }
            }
        };
        let duration = match (
            self.remaining_duration(),
            inherited.map(|bound| bound.remaining()),
        ) {
            (Some(run), Some(inherited)) => Some(run.min(inherited)),
            (run, inherited) => run.or(inherited),
        };
        if let Some(duration) = duration {
            tokio::time::timeout(duration, waiting)
                .await
                .map_err(|_| AgentError::Other("task runtime gate deadline exceeded".into()))?
        } else {
            waiting.await
        }
    }

    /// Journal successors update the same acknowledged snapshot used to recognize cancellation-only revisions.
    /// Withdraw old goal inventory before publishing the new snapshot, including while waiting for Continue.
    pub(crate) fn acknowledge_snapshot(&self, snapshot: &TaskRunSnapshot) {
        if let Some(goal) = snapshot.payload["objective_revision"].as_u64() {
            self.owner
                .observed_goal
                .fetch_max(goal, std::sync::atomic::Ordering::Release);
        }
        *self.acknowledged.write() = snapshot.clone();
    }

    /// Run and composition windows are cooperative admission checks; synchronous host work may overrun and remains charged.
    /// Terminal work closure also rejects captured producers while already dispatched work retains its settlement path.
    pub(crate) fn check(&self, payload: &TaskCheckpointPayload) -> Result<()> {
        // Captured task scopes must not admit new work after their foreground owner is dropped.
        if let Err(error) = self.owner.check() {
            self.stop("owner_abandoned");
            return Err(error);
        }
        if self.owner.work.closed() {
            return Err(AgentError::Other(
                "autonomy work admission is closed".into(),
            ));
        }
        if let Some(reason) = self.stop_reason() {
            return Err(AgentError::Other(format!("autonomy stopped: {reason}")));
        }
        if super::composition::current_composition_deadline()
            .is_some_and(|deadline| super::invocation_clock::now() >= deadline)
        {
            self.stop("composition_timeout");
            return Err(AgentError::Other("composition deadline exceeded".into()));
        }
        let consumed = self.consumed_active_millis()?;
        if self
            .remaining_duration()
            .is_some_and(|remaining| remaining.is_zero())
            || payload.limits.max_active_time_seconds.is_some_and(|limit| {
                std::time::Duration::from_millis(consumed) >= std::time::Duration::from_secs(limit)
            })
            || payload
                .clocks
                .expires_at
                .is_some_and(|expiry| chrono::Utc::now() >= expiry)
        {
            self.stop("time_violation");
            return Err(AgentError::Other("autonomy deadline exceeded".into()));
        }
        Ok(())
    }

    /// Only confirmed accounting and quiescent participants can hand a controller back to ordinary guidance.
    pub(super) fn has_unsettled_effects(&self, payload: &TaskCheckpointPayload) -> bool {
        self.participants.unsettled()
            || self.owner.work.unsettled()
            || payload.children.iter().any(|child| child.result.is_none())
            || payload.reservations.iter().any(|r| {
                matches!(
                    r.state,
                    TaskEffectState::Dispatched
                        | TaskEffectState::Suspended
                        | TaskEffectState::Uncertain
                )
            })
    }

    /// Final cancellation/time checks and CAS share owner admission; failed persistence never publishes success.
    /// A conservative final millisecond closes an active interval even when its last acknowledged write occurred in the same tick.
    /// Close maintenance admission before sampling its live custody; unsettled tails cannot publish successful completion.
    pub(crate) async fn terminal(
        &self,
        mut status: TaskRunStatus,
        reason: String,
    ) -> Result<TaskRunSnapshot> {
        self.owner.work.close();
        let _serial = self.serial.lock().await;
        let snapshot = self.load_owned_locked(&_serial).await?;
        let mut payload: Box<TaskCheckpointPayload> =
            serde_json::from_value(snapshot.payload.clone())?;
        payload.clocks.active_millis = self.active_millis()?.max(
            payload
                .clocks
                .active_millis
                .checked_add(1)
                .ok_or_else(|| AgentError::Config("terminal active clock overflow".into()))?,
        );
        let uncertain = self.has_unsettled_effects(&payload);
        let consumed = payload
            .clocks
            .active_millis
            .checked_add(payload.clocks.interrupted_interval_millis)
            .ok_or_else(|| AgentError::Config("terminal active clock overflow".into()))?;
        if uncertain {
            status = TaskRunStatus::RecoveryRequired;
        } else if snapshot.cancel_requested || self.cancellation.load(Ordering::Acquire) {
            status = TaskRunStatus::Cancelled;
        } else if payload.limits.max_active_time_seconds.is_some_and(|limit| {
            std::time::Duration::from_millis(consumed) > std::time::Duration::from_secs(limit)
        }) || payload
            .clocks
            .expires_at
            .is_some_and(|expiry| chrono::Utc::now() >= expiry)
        {
            status = TaskRunStatus::LimitReached;
        }
        if status == TaskRunStatus::LimitReached
            && payload
                .settings
                .on_limit
                .as_ref()
                .is_some_and(|policy| policy.action == Some(LimitAction::Fail))
        {
            status = TaskRunStatus::Failed;
        }
        if !uncertain && status == TaskRunStatus::Completed && self.stop_reason().is_some() {
            status = TaskRunStatus::Failed;
        }
        payload.clocks.active_interval_started_at = None;
        payload.stop_reason = Some(if uncertain {
            "uncertain_effect".into()
        } else {
            reason
        });
        self.save(snapshot, payload, status).await
    }

    /// Writes and verifies one exact successor without holding a database transaction over external work.
    /// A malformed receipt cannot transfer live revision authority or release custody.
    /// Running writes bind a sampled usage anchor separately from backend metadata, and invalidate old prepared images before semantic work.
    /// Numeric collector cuts share the exact payload ACK; a lost or malformed receipt cannot advance their live cursors.
    async fn save(
        &self,
        previous: TaskRunSnapshot,
        mut payload: Box<TaskCheckpointPayload>,
        status: TaskRunStatus,
    ) -> Result<TaskRunSnapshot> {
        // Persist newly inherited restrictions before any later pause or reconstruction can outlive their originating invocation.
        if let Some(inherited) = self.inherited_utc {
            if payload.version == 1 && payload.clocks.inherited_expires_at.is_none() {
                // New restriction metadata upgrades the representation without changing any stored finite allowance.
                payload.version = TASK_PAYLOAD_VERSION;
            }
            payload.clocks.inherited_expires_at = Some(
                payload
                    .clocks
                    .inherited_expires_at
                    .map_or(inherited, |old| old.min(inherited)),
            );
            payload.clocks.expires_at = Some(
                payload
                    .clocks
                    .expires_at
                    .map_or(inherited, |old| old.min(inherited)),
            );
        }
        let telemetry = self.owner.telemetry.prepare(&mut payload, &self.run_id)?;
        if status == TaskRunStatus::Running && payload.clocks.active_interval_started_at.is_some() {
            let sampled_at = chrono::Utc::now();
            payload.clocks.active_millis = payload.clocks.active_millis.max(self.active_millis()?);
            let marker = TaskAdapterCheckpoint {
                id: "runtime.recovery_clock".into(),
                adapter: "runtime.recovery_clock".into(),
                contract_version: 1,
                config: json!({"contract":"sampled_active_utc_v1"}),
                state: json!({"sampled_at":sampled_at,"active_millis":payload.clocks.active_millis}),
            };
            if let Some(old) = payload.adapters.iter_mut().find(|a| a.id == marker.id) {
                *old = marker;
            } else {
                payload.adapters.push(marker);
            }
            if let Some(work) = payload
                .adapters
                .iter_mut()
                .find(|a| a.id == "runtime.restore_work")
            {
                work.state["phase"] = json!("execution");
            }
        }
        let mutation = if status == TaskRunStatus::Running {
            TaskRunMutation::Checkpoint {
                expected_revision: previous.revision,
                owner_token: self.owner_token.clone(),
                status,
                payload: serde_json::to_value(payload)?,
                release: false,
            }
        } else {
            TaskRunMutation::FinalCheckpoint {
                expected_revision: previous.revision,
                owner_token: self.owner_token.clone(),
                status,
                expires_at: payload.clocks.expires_at,
                evidence: self.final_evidence.read().clone(),
                payload: serde_json::to_value(payload)?,
                release: true,
                deadline: self.final_deadline()?,
            }
        };
        let saved = self
            .store
            .mutate(&self.run_id, &mutation)
            .await
            .inspect_err(|_| self.storage_failure())?;
        super::store::verify_checkpoint_receipt(&previous, &mutation, &saved)
            .inspect_err(|_| self.storage_failure())?;
        self.revision.store(saved.revision, Ordering::Release);
        self.acknowledge_snapshot(&saved);
        self.owner.telemetry.acknowledge(telemetry);
        Ok(saved)
    }
}

#[async_trait]
impl ai_agents_core::autonomy::InvocationAdmission for RunExecution {
    /// Provider wrappers reserve every attempt, including validation and auxiliary calls.
    async fn admit_llm(&self) -> std::result::Result<String, LLMError> {
        self.admit(None)
            .await
            .map_err(|error| LLMError::Other(error.to_string()))
    }
    /// Unsupported requests stop the run before dispatch rather than escaping through recovery or fallback.
    async fn admit_priced_llm(
        &self,
        bound: Option<ProviderCostBound>,
    ) -> std::result::Result<String, LLMError> {
        self.admit_resources(None, None, bound, None)
            .await
            .map_err(|error| LLMError::Other(error.to_string()))
    }
    /// Price proof failures stop admission even if a legacy consumer catches the provider error.
    fn reject_priced_request(&self) {
        self.stop("priced_capability_missing");
    }
    // This host ceiling cannot be raised by a task-only limit revision.
    fn reject_shared_budget(&self) {
        self.stop("shared_budget");
    }
    /// Frozen wrappers request billing proof only for hard-priced runs.
    fn requires_priced_llm(&self) -> bool {
        self.limits.max_micro_usd.is_some()
    }
    /// Only a response with an acknowledged ledger write can support a subsequent decoder failure.
    /// A returned transport error still consumes its original allowance without proving receipt.
    /// The ledger retains receipt and pricing evidence, not a second copy of private reader operands.
    async fn settle_priced_llm(
        &self,
        id: &str,
        result: Value,
        settlement: Option<ProviderCostSettlement>,
    ) -> std::result::Result<(), LLMError> {
        let received = result.get("response").is_some_and(Value::is_object);
        let result = crate::RuntimeAgent::output_settlement(result);
        self.settle_with_cost(id, result, false, settlement)
            .await
            .map_err(|error| LLMError::Other(error.to_string()))?;
        if received {
            super::invocation::response_acknowledged(id);
        }
        Ok(())
    }
    /// Store failure is an execution failure, never a model success that bypasses the journal.
    async fn settle_llm(&self, id: &str, result: Value) -> std::result::Result<(), LLMError> {
        self.settle(id, crate::RuntimeAgent::output_settlement(result), false)
            .await
            .map_err(|error| LLMError::Other(error.to_string()))
    }
    /// A dropped stream/provider future keeps its pre-dispatch reservation for explicit recovery.
    fn abandon_llm(&self, _id: &str) {
        self.stop("uncertain_effect");
    }
    /// Recovery must not route around a run-wide stop using another provider alias.
    /// A local composition cut remains an incomplete operation, not fabricated exhaustion of the coordinating run's own clock.
    fn execution_stopped(&self) -> bool {
        if self.owner.check().is_err() {
            self.stop("owner_abandoned");
        }
        if super::composition::current_composition_deadline()
            .is_some_and(|deadline| super::invocation_clock::now() >= deadline)
        {
            self.stop("composition_timeout");
        } else if self
            .remaining_duration()
            .is_some_and(|remaining| remaining.is_zero())
        {
            self.stop("time_violation");
        }
        self.stop_reason().is_some()
    }
    /// Provider waits receive the same shrinking run allowance as tool attempts.
    fn remaining_duration(&self) -> Option<std::time::Duration> {
        RunExecution::remaining_duration(self)
    }
}

tokio::task_local! { static RUN_EXECUTION: Arc<RunExecution>; }

/// Captures live ledger authority for explicit task-boundary propagation, not serialization.
pub(crate) fn current_execution() -> Option<Arc<RunExecution>> {
    RUN_EXECUTION.try_with(Arc::clone).ok()
}

/// Framework task boundaries carry live restrictions and mutation tracking as well as the ledger; none is reconstructed from labels.
pub(crate) async fn scope_inherited_execution<F: std::future::Future>(
    execution: Option<Arc<RunExecution>>,
    invocation: super::invocation::InvocationScope,
    future: F,
) -> F::Output {
    invocation
        .scope(async {
            if let Some(execution) = execution {
                scope_execution(execution, future).await
            } else {
                future.await
            }
        })
        .await
}

/// Installs the same ledger for the controller, tool executor and every frozen provider consumer.
/// Opaque run attribution follows the existing observation context without granting execution or mixing ordinary session telemetry.
pub(crate) async fn scope_execution<F: std::future::Future>(
    execution: Arc<RunExecution>,
    future: F,
) -> F::Output {
    // Resume has finished exclusive initialization before this scope publishes a cancellation handle.
    if let Some(sink) = super::events::current_sink() {
        *execution.owner.events.write() = Some(sink.clone());
        sink.execution(&execution);
    }
    // Resume reinstalls the original live accounts, intersecting any narrower caller scope.
    let budgets = execution.owner.budgets.clone();
    let todos = execution.task_todos();
    let run_id = execution.run_id.clone();
    let snapshot = execution.acknowledged_snapshot();
    let profile = snapshot
        .payload
        .get("profile")
        .map(super::events::safe_value)
        .unwrap_or(Value::Null)
        .to_string();
    let stage = snapshot
        .payload
        .get("stage")
        .map(super::events::safe_value)
        .unwrap_or(Value::Null)
        .to_string();
    let scoped = ai_agents_llm::scope_invocation_admission(
        execution.clone(),
        RUN_EXECUTION.scope(
            execution,
            ai_agents_observability::with_updated_observation_context(
                |mut context| {
                    context.agent_id = snapshot.key.agent_id;
                    context
                        .with_tag("task_run", run_id.clone())
                        .with_tag("custom:task_run", run_id)
                        .with_tag("custom:task_profile", profile)
                        .with_tag("custom:task_stage", stage)
                },
                future,
            ),
        ),
    );
    let scoped = Box::pin(budgets.scope(scoped));
    if let Some((store, binding)) = todos {
        ai_agents_tools::scope_task_todos(store, binding, scoped).await
    } else {
        scoped.await
    }
}

#[cfg(test)]
mod owned_read_tests {
    use super::*;

    struct ReadBarrierStore {
        inner: Arc<ScopedTaskRunStore>,
        block: AtomicBool,
        entered: tokio::sync::Semaphore,
        release: tokio::sync::Semaphore,
        writes: tokio::sync::Semaphore,
    }

    #[async_trait]
    impl TaskRunStore for ReadBarrierStore {
        async fn create(&self, snapshot: &TaskRunSnapshot) -> Result<()> {
            self.inner.create(snapshot).await
        }
        async fn load(&self, run_id: &str) -> Result<Option<TaskRunSnapshot>> {
            let snapshot = self.inner.load(run_id).await?;
            if self.block.swap(false, Ordering::AcqRel) {
                self.entered.add_permits(1);
                self.release.acquire().await.unwrap().forget();
            }
            Ok(snapshot)
        }
        async fn mutate(
            &self,
            run_id: &str,
            mutation: &TaskRunMutation,
        ) -> Result<TaskRunSnapshot> {
            self.writes.add_permits(1);
            self.inner.mutate(run_id, mutation).await
        }
        async fn list(&self) -> Result<Vec<TaskRunSummary>> {
            self.inner.list().await
        }
        async fn delete(&self, run_id: &str, revision: u64) -> Result<()> {
            self.inner.delete(run_id, revision).await
        }
    }

    // A real conditional store pauses delivery of a snapshot after its read, not by replacing ownership enforcement.
    async fn fixture() -> (Arc<RunExecution>, Arc<ReadBarrierStore>) {
        let snapshot = super::super::tests::checkpoint("owned-read");
        let inner = Arc::new(
            ScopedTaskRunStore::in_memory("agent".into(), None, "config-v1".into()).unwrap(),
        );
        inner.create(&snapshot).await.unwrap();
        let running = inner
            .mutate(
                "owned-read",
                &TaskRunMutation::Claim {
                    expected_revision: 0,
                    owner_token: "owner".into(),
                },
            )
            .await
            .unwrap();
        let payload: TaskCheckpointPayload =
            serde_json::from_value(running.payload.clone()).unwrap();
        let lifecycle = LifecycleState::new(&payload.settings, false).unwrap();
        let owner = RunOwner::new(
            "owned-read".into(),
            Arc::new(tokio::sync::Mutex::new(())),
            None,
        )
        .unwrap();
        let store = Arc::new(ReadBarrierStore {
            inner,
            block: AtomicBool::new(false),
            entered: tokio::sync::Semaphore::new(0),
            release: tokio::sync::Semaphore::new(0),
            writes: tokio::sync::Semaphore::new(0),
        });
        let execution =
            RunExecution::new(store.clone(), &running, lifecycle, owner, Instant::now()).unwrap();
        (execution, store)
    }

    // An acknowledged sibling write cannot overtake an owned read and turn the old delivered revision into a false owner conflict.
    #[tokio::test]
    async fn owned_read_serializes_snapshot_delivery_with_sibling_acknowledgement() {
        let (execution, store) = fixture().await;
        store.block.store(true, Ordering::Release);
        let reading = execution.clone();
        let reader = tokio::spawn(async move { reading.load_owned().await });
        tokio::time::timeout(std::time::Duration::from_secs(10), store.entered.acquire())
            .await
            .unwrap()
            .unwrap()
            .forget();
        let started = Arc::new(tokio::sync::Semaphore::new(0));
        let writing = execution.clone();
        let signalled = started.clone();
        let writer = tokio::spawn(async move {
            signalled.add_permits(1);
            writing
                .update(|payload| {
                    payload.controller_state = json!({"acknowledged":true});
                    Ok(())
                })
                .await
        });
        started.acquire().await.unwrap().forget();
        assert!(store.writes.try_acquire().is_err());
        store.release.add_permits(1);
        let snapshot = tokio::time::timeout(std::time::Duration::from_secs(10), reader)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(snapshot.revision, 1);
        let written = tokio::time::timeout(std::time::Duration::from_secs(10), writer)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(written.revision, 2);
        assert_eq!(execution.load_owned().await.unwrap().revision, 2);
        assert!(execution.stop_reason().is_none());
    }

    // A guard for another run's mutex cannot opt out of this execution's owned-read serialization.
    #[tokio::test]
    async fn owned_read_rejects_foreign_serialization_guard() {
        let (execution, _) = fixture().await;
        let foreign = tokio::sync::Mutex::new(());
        let guard = foreign.lock().await;
        assert!(execution.load_owned_locked(&guard).await.is_err());
    }
}
