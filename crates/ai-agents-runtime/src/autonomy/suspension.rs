//! Reconstructible committed tool batches preserve out-of-order results separately from native history.

use super::*;
use ai_agents_core::{AgentError, Result, ToolCall, ToolExecutionRequest};
use ai_agents_hitl::{ApprovalRequest, ApprovalResult};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::HashMap, future::Future};

/// A response is bound to one acknowledged checkpoint revision and one pending request.
#[derive(Debug, Clone)]
pub enum TaskResumeInput {
    /// Explicit host continuation consumes only a newly acknowledged objective boundary at the expected revision.
    Continue,
    Approval {
        request_id: String,
        result: ApprovalResult,
    },
    UserAnswer {
        request_id: String,
        answer: Value,
    },
    QuestionTimeout {
        request_id: String,
    },
    ExternalSignal(ExternalSignal),
}

tokio::task_local! { static TIMEOUT_APPROVAL: Option<String>; }

/// Only host response admission can retain a configured timeout approval for this exact pending identity.
/// This live disposition is neither serialized nor transferable to a later proposal.
pub(crate) async fn scope_timeout_approval<F: std::future::Future>(
    id: Option<String>,
    future: F,
) -> F::Output {
    TIMEOUT_APPROVAL.scope(id, future).await
}

/// Late ordinary approvals do not receive the explicit host timeout-policy disposition.
pub(crate) fn timeout_approved(id: &str) -> bool {
    TIMEOUT_APPROVAL
        .try_with(|approved| approved.as_deref() == Some(id))
        .unwrap_or(false)
}

/// Keeps question data separate from approval authority while using the same exact batch cursor.
#[derive(Debug, Clone)]
pub(crate) enum BatchResponse {
    Capacity,
    Approval(ApprovalResult),
    UserAnswer(Value),
    QuestionTimeout,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct TaskLoopState {
    pub version: u32,
    pub processed_input: String,
    pub input_context: HashMap<String, Value>,
    pub reasoning_mode: ai_agents_reasoning::ReasoningMode,
    pub auto_detected: bool,
    pub iterations: u32,
    // Legacy cursors omitted this field; preserving its shape keeps exact retained-review identity intact.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_iteration_policy: Option<crate::spec::TaskIterationPolicy>,
    pub all_tool_calls: Vec<ToolCall>,
    pub thinking_content: Option<String>,
    #[serde(default)]
    pub native_exchanges: Vec<TaskNativeExchange>,
    #[serde(default)]
    pub deferred_final: Option<Box<super::location::TaskModelFinal>>,
    // A completed feedback hook is retained only for the first provider position after a capacity pause.
    #[serde(default, skip_serializing_if = "feedback_hook_not_completed")]
    pub feedback_hook_completed: bool,
    // A capacity pause retains the already prepared advisory projection; it is trusted checkpoint data, not authority.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prepared_instructions: Option<String>,
    // Only this model position may resume an applied prefix, pending merge or completed no-progress decision.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prepared_prefix: Option<Box<crate::runtime::PreparedCompaction>>,
}

// Omit the new marker from legacy cursor images unless it protects completed callback work.
fn feedback_hook_not_completed(completed: &bool) -> bool {
    !completed
}

impl TaskLoopState {
    // A v1 cursor has no source witness; the feedback marker only describes the first provider position.
    pub(crate) fn validate_policy_shape(&self) -> Result<()> {
        if self.feedback_hook_completed && (self.iterations != 0 || self.deferred_final.is_some()) {
            return Err(TaskRunStorageError::InvalidCheckpoint.into());
        }
        if self
            .prepared_instructions
            .as_ref()
            .is_some_and(|snapshot| snapshot.len() > 256 * 1024)
        {
            return Err(TaskRunStorageError::InvalidCheckpoint.into());
        }
        if matches!(
            (self.version, &self.task_iteration_policy),
            (1, None) | (2, Some(_))
        ) {
            Ok(())
        } else {
            Err(TaskRunStorageError::InvalidCheckpoint.into())
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct BatchApproval {
    // Older receipts and non-tool reviews have no gate. Never invent a fresh expiry for them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate: Option<ToolGate>,
    pub call_id: String,
    pub request_id: String,
    pub trigger: Value,
    pub context: Value,
    pub message: String,
    pub timeout_millis: Option<u64>,
    pub expires_at: Option<chrono::DateTime<chrono::Utc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub question: Option<Value>,
}

// The executor chooses the gate, never the handler, trigger payload or displayed message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ToolGate {
    Mandatory,
    Configured,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct TaskBatchState {
    pub version: u32,
    pub content: String,
    pub calls: Vec<ToolCall>,
    pub results: Vec<Option<std::result::Result<String, String>>>,
    pub appended: usize,
    pub approvals: Vec<BatchApproval>,
    pub loop_state: Option<TaskLoopState>,
    #[serde(default)]
    pub authorized: Vec<BatchAuthorization>,
    #[serde(default)]
    pub rejected: bool,
    #[serde(default)]
    pub executor_cursors: Vec<TaskExecutorCursor>,
    #[serde(default)]
    pub location: Option<super::location::TaskLocation>,
    #[serde(default)]
    pub interaction: Option<Box<super::interaction::TaskInteraction>>,
}

/// A parked fallback keeps its actual request and canonical ancestry rather than replaying a failed ancestor.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct TaskExecutorCursor {
    pub request: ToolExecutionRequest,
    pub ancestry: Vec<String>,
    #[serde(default)]
    pub started_at: Option<chrono::DateTime<chrono::Utc>>,
    #[serde(default)]
    pub retry_index: u32,
    #[serde(default)]
    pub invoked: bool,
    // A synchronous review can precede a capacity pause. Transfer its original binding only if this hop actually parks.
    #[serde(skip)]
    pub direct_reviews: Vec<(
        BatchAuthorization,
        std::sync::Arc<super::response::RetainedResponse>,
    )>,
}

impl TaskExecutorCursor {
    // Each hop owns its retry position and live approvals independently of the model call ID.
    pub(crate) fn new(request: ToolExecutionRequest, ancestry: Vec<String>) -> Self {
        Self {
            request,
            ancestry,
            started_at: None,
            retry_index: 0,
            invoked: false,
            direct_reviews: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct BatchAuthorization {
    // Older receipts and non-tool reviews have no gate. Never invent a fresh expiry for them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate: Option<ToolGate>,
    pub request_id: String,
    pub call_id: String,
    pub trigger: Value,
    pub context: Value,
    pub result: ApprovalResult,
}

impl BatchApproval {
    /// Capacity metadata is an exact wait requirement, never an approval trigger or implementation permit.
    pub(crate) fn capacity(&self) -> Result<Option<super::controller::ControllerLimit>> {
        self.trigger
            .get("capacity")
            .cloned()
            .map(serde_json::from_value)
            .transpose()
            .map_err(Into::into)
    }
}

impl TaskBatchState {
    /// The committed model call stays immutable while a resumed fallback uses its exact pending request.
    pub(crate) fn pending_call(&self, call: &ToolCall) -> ToolCall {
        self.executor_cursors
            .iter()
            .find(|cursor| cursor.request.call_id == call.id)
            .map(|cursor| ToolCall {
                id: call.id.clone(),
                name: cursor.request.requested_name.clone(),
                arguments: cursor.request.arguments.clone(),
            })
            .unwrap_or_else(|| call.clone())
    }

    /// Parent and child snapshots use the same exact ordered native cursor and preserved batch results.
    pub(crate) fn bind_runtime(
        &self,
        runtime: &mut TaskRuntimeCheckpoint,
        run_id: &str,
        cycle: u64,
    ) -> Result<()> {
        self.validate()?;
        if let Some(interaction) = &self.interaction {
            runtime.continuation = TaskContinuation::Suspended {
                request_id: self.approvals[0].request_id.clone(),
                turn_id: format!("{run_id}:{cycle}"),
                user_message_committed: interaction.user_message_committed,
                finalized: false,
                skill: None,
                batch: None,
            };
            return runtime.validate();
        }
        runtime.continuation = TaskContinuation::Suspended {
            request_id: self.approvals[0].request_id.clone(),
            turn_id: format!("{run_id}:{cycle}"),
            user_message_committed: self
                .location
                .as_ref()
                .is_none_or(|location| location.root_state().0),
            finalized: false,
            skill: self.location.as_ref().and_then(|location| match location {
                super::location::TaskLocation::Skill(state) => Some(TaskSkillCursor {
                    skill_id: state.cursor.definition.id.clone(),
                    next_step: state.cursor.next_step,
                    results: state
                        .cursor
                        .context
                        .step_results
                        .iter()
                        .map(|result| result.result.clone())
                        .collect(),
                }),
                super::location::TaskLocation::Actions(_)
                | super::location::TaskLocation::Observation(_) => None,
            }),
            batch: Some(TaskToolBatchCursor {
                messages: runtime.snapshot.memory.messages.clone(),
                call_ids: self.calls.iter().map(|call| call.id.clone()).collect(),
                next_call: self.appended,
                completed_results: self.prefix_outputs(),
            }),
        };
        runtime.validate()
    }

    /// Cross-checks executable calls and reviewed action against the committed history before any resume claim.
    pub(crate) fn validate_checkpoint(&self, payload: &TaskCheckpointPayload) -> Result<()> {
        self.validate_runtime_checkpoint(&payload.runtime, payload.pending.as_ref())
    }

    /// Validates the same complete request/history contract against borrowed root or child state without copying unrelated siblings and evidence.
    pub(crate) fn validate_runtime_checkpoint(
        &self,
        runtime: &TaskRuntimeCheckpoint,
        pending: Option<&TaskPendingRequest>,
    ) -> Result<()> {
        self.validate()?;
        let invalid = || AgentError::from(TaskRunStorageError::InvalidCheckpoint);
        let pending = pending.ok_or_else(invalid)?;
        if matches!(pending.kind, TaskPendingKind::UserQuestion)
            != self.approvals[0].question.is_some()
            || matches!(pending.kind, TaskPendingKind::Limit)
                != self.approvals[0].capacity()?.is_some()
            || !matches!(
                pending.kind,
                TaskPendingKind::Approval | TaskPendingKind::UserQuestion | TaskPendingKind::Limit
            )
            || pending.reviewed_action != serde_json::to_value(&self.approvals[0])?
            || pending.id != self.approvals[0].request_id
        {
            return Err(invalid());
        }
        if self.interaction.is_some() {
            if !matches!(&runtime.continuation, TaskContinuation::Suspended {request_id, batch: None, ..} if request_id == &pending.id)
            {
                return Err(invalid());
            }
            return self.validate_model_history(runtime);
        }
        let TaskContinuation::Suspended {
            batch: Some(cursor),
            request_id,
            ..
        } = &runtime.continuation
        else {
            return Err(invalid());
        };
        if *request_id != pending.id
            || cursor.next_call != self.appended
            || cursor.call_ids
                != self
                    .calls
                    .iter()
                    .map(|call| call.id.clone())
                    .collect::<Vec<_>>()
            || cursor.completed_results != self.prefix_outputs()
            || (self.location.is_none()
                && runtime
                    .snapshot
                    .memory
                    .messages
                    .iter()
                    .rev()
                    .find(|message| message.role == ai_agents_core::Role::Assistant)
                    .is_none_or(|message| message.content != self.content))
        {
            return Err(invalid());
        }
        if self.location.is_some() {
            self.validate_model_history(runtime)?;
            return Ok(());
        }
        if self
            .loop_state
            .as_ref()
            .unwrap()
            .native_exchanges
            .iter()
            .any(|expected| {
                !runtime
                    .native_exchanges
                    .iter()
                    .any(|actual| actual == expected)
            })
        {
            return Err(invalid());
        }
        if let Some(native) =
            ai_agents_core::decode_native_tool_call_markers(&self.content).map_err(|_| invalid())?
            && serde_json::to_value(native.calls())? != serde_json::to_value(&self.calls)?
        {
            return Err(invalid());
        }
        Ok(())
    }

    /// Group parents retain the same normalized calls and signed expectations as foreground batches.
    pub(crate) fn validate_model_history(&self, runtime: &TaskRuntimeCheckpoint) -> Result<()> {
        self.validate()?;
        let invalid = || AgentError::from(TaskRunStorageError::InvalidCheckpoint);
        if let Some(interaction) = &self.interaction {
            if interaction
                .native_exchanges
                .iter()
                .any(|expected| !runtime.native_exchanges.contains(expected))
            {
                return Err(invalid());
            }
            return Ok(());
        }
        if let Some(location) = &self.location {
            let request = location.request()?;
            if !self.content.is_empty()
                || self.calls.len() != 1
                || self.calls[0].id != request.call_id
                || self.calls[0].name != request.requested_name
                || self.calls[0].arguments != request.arguments
                || location
                    .root_state()
                    .1
                    .iter()
                    .any(|expected| !runtime.native_exchanges.contains(expected))
            {
                return Err(invalid());
            }
            return Ok(());
        }
        if runtime
            .snapshot
            .memory
            .messages
            .iter()
            .rev()
            .find(|message| message.role == ai_agents_core::Role::Assistant)
            .is_none_or(|message| message.content != self.content)
        {
            return Err(invalid());
        }
        if let Some(native) =
            ai_agents_core::decode_native_tool_call_markers(&self.content).map_err(|_| invalid())?
            && serde_json::to_value(native.calls())? != serde_json::to_value(&self.calls)?
        {
            return Err(invalid());
        }
        if self
            .loop_state
            .as_ref()
            .ok_or_else(invalid)?
            .native_exchanges
            .iter()
            .any(|expected| {
                !runtime
                    .native_exchanges
                    .iter()
                    .any(|actual| actual == expected)
            })
        {
            return Err(invalid());
        }
        Ok(())
    }

    /// Native results use the same JSON-or-string projection as the shared history encoder.
    fn prefix_outputs(&self) -> Vec<Value> {
        self.results[..self.appended]
            .iter()
            .map(|result| {
                let output = match result.as_ref().unwrap() {
                    Ok(output) => output.clone(),
                    Err(error) => format!("Error: {error}"),
                };
                serde_json::from_str(&output).unwrap_or(Value::String(output))
            })
            .collect()
    }

    /// The executable state is bounded independently of the opaque adapter payload and agrees with its native cursor.
    pub(crate) fn validate(&self) -> Result<()> {
        if let Some(interaction) = &self.interaction {
            if self.version != 1 {
                return Err(TaskRunStorageError::InvalidCheckpoint.into());
            }
            return interaction.validate(self);
        }
        if self.version != 1
            || self.calls.is_empty()
            || self.calls.len() > MAX_TASK_CHECKPOINT_RECORDS
            || self.results.len() != self.calls.len()
            || self.appended > self.calls.len()
            || self.results[..self.appended].iter().any(Option::is_none)
            || self.loop_state.as_ref().is_some_and(|state| {
                state.feedback_hook_completed
                    || state.prepared_prefix.is_some()
                    || state.prepared_instructions.is_some()
                    || state.validate_policy_shape().is_err()
            })
        {
            return Err(TaskRunStorageError::InvalidCheckpoint.into());
        }
        if self.loop_state.is_none() && self.location.is_none() {
            return Err(TaskRunStorageError::InvalidCheckpoint.into());
        }
        if let Some(location) = &self.location {
            location.validate()?;
        }
        let mut calls = std::collections::HashSet::new();
        let mut requests = std::collections::HashSet::new();
        for call in &self.calls {
            if call.id.is_empty() || !calls.insert(&call.id) {
                return Err(TaskRunStorageError::InvalidCheckpoint.into());
            }
        }
        for approval in &self.approvals {
            if approval.request_id.is_empty()
                || !requests.insert(&approval.request_id)
                || !self
                    .calls
                    .iter()
                    .enumerate()
                    .any(|(i, call)| call.id == approval.call_id && self.results[i].is_none())
            {
                return Err(TaskRunStorageError::InvalidCheckpoint.into());
            }
        }
        if self.approvals.is_empty()
            || self.calls.iter().enumerate().any(|(index, call)| {
                self.results[index].is_none()
                    && self
                        .approvals
                        .iter()
                        .filter(|approval| approval.call_id == call.id)
                        .count()
                        != 1
            })
            || self.authorized.len() > MAX_TASK_CHECKPOINT_RECORDS
        {
            return Err(TaskRunStorageError::InvalidCheckpoint.into());
        }
        let mut executor_calls = std::collections::HashSet::new();
        for cursor in &self.executor_cursors {
            if !executor_calls.insert(&cursor.request.call_id)
                || cursor.ancestry.len() > 16
                || !self.calls.iter().enumerate().any(|(index, call)| {
                    call.id == cursor.request.call_id && self.results[index].is_none()
                })
            {
                return Err(TaskRunStorageError::InvalidCheckpoint.into());
            }
            match &cursor.request.source {
                ai_agents_core::ToolCallSource::Model => {
                    if !cursor.ancestry.is_empty()
                        || !self.calls.iter().any(|call| {
                            call.id == cursor.request.call_id
                                && call.name == cursor.request.requested_name
                                && call.arguments == cursor.request.arguments
                        })
                    {
                        return Err(TaskRunStorageError::InvalidCheckpoint.into());
                    }
                }
                ai_agents_core::ToolCallSource::Fallback { original_tool } => {
                    if cursor.ancestry.last() != Some(original_tool) {
                        return Err(TaskRunStorageError::InvalidCheckpoint.into());
                    }
                }
                _ if self.location.as_ref().is_some_and(|location| {
                    location.request().is_ok_and(|request| {
                        serde_json::to_value(request).ok()
                            == serde_json::to_value(&cursor.request).ok()
                    })
                }) && cursor.ancestry.is_empty() => {}
                _ => return Err(TaskRunStorageError::InvalidCheckpoint.into()),
            }
        }
        bounded_value(&serde_json::to_value(self)?, MAX_TASK_CHECKPOINT_BYTES)
    }
}

tokio::task_local! {
    static TASK_REQUEST: ToolExecutionRequest;
    static TASK_BATCH: bool;
    static RESUMED_APPROVAL: std::cell::RefCell<Vec<BatchAuthorization>>;
    static RESUMED_QUESTION: std::cell::RefCell<Option<(String, String, Value, Value)>>;
    static RESUMED_EXECUTOR: std::cell::RefCell<Vec<TaskExecutorCursor>>;
    static EXECUTOR_PROGRESS: std::cell::RefCell<TaskExecutorCursor>;
    static SETTLED_TOOL_RESULT: std::cell::RefCell<Option<(String, ai_agents_core::ToolResult)>>;
}

/// The shared executor retains logical lifecycle and retry progress across typed transfer.
pub(crate) async fn scope_executor_progress<F: Future>(
    cursor: TaskExecutorCursor,
    future: F,
) -> F::Output {
    EXECUTOR_PROGRESS
        .scope(std::cell::RefCell::new(cursor), future)
        .await
}

/// Only the live executor publishes progress; serialized labels cannot install a settled implementation result.
pub(crate) fn executor_progress() -> Option<TaskExecutorCursor> {
    EXECUTOR_PROGRESS
        .try_with(|state| state.borrow().clone())
        .ok()
}

/// Progress changes occur within the owning hop, before the next implementation can suspend.
pub(crate) fn update_executor_progress(update: impl FnOnce(&mut TaskExecutorCursor)) {
    let _ = EXECUTOR_PROGRESS.try_with(|state| update(&mut state.borrow_mut()));
}

/// A reauthorized and settled message result returns to recovery without another delivery, admission or settlement.
pub(crate) async fn scope_settled_tool_result<F: Future>(
    call_id: String,
    result: ai_agents_core::ToolResult,
    future: F,
) -> F::Output {
    SETTLED_TOOL_RESULT
        .scope(std::cell::RefCell::new(Some((call_id, result))), future)
        .await
}

/// The private result can be consumed once by its exact logical executor request.
pub(crate) fn take_settled_tool_result(call_id: &str) -> Option<ai_agents_core::ToolResult> {
    SETTLED_TOOL_RESULT
        .try_with(|state| {
            let mut state = state.borrow_mut();
            if state.as_ref().is_some_and(|(id, _)| id == call_id) {
                state.take().map(|(_, result)| result)
            } else {
                None
            }
        })
        .ok()
        .flatten()
}

/// Message dispatch may park only inside a reconstructible model batch with a live task request.
pub(crate) fn message_request() -> Option<ToolExecutionRequest> {
    if !TASK_BATCH.try_with(|enabled| *enabled).unwrap_or(false) {
        return None;
    }
    TASK_REQUEST.try_with(Clone::clone).ok().filter(|request| {
        matches!(
            request.source,
            ai_agents_core::ToolCallSource::Model
                | ai_agents_core::ToolCallSource::Fallback { .. }
                | ai_agents_core::ToolCallSource::Skill { .. }
                | ai_agents_core::ToolCallSource::StateAction { .. }
                | ai_agents_core::ToolCallSource::Task
        )
    })
}

/// Each hop pins its exact retained responses before preparation; heap erasure keeps deeply nested message consumers on the default stack.
pub(crate) fn scope_task_request<'a, F: Future + Send + 'a>(
    request: ToolExecutionRequest,
    future: F,
) -> std::pin::Pin<Box<dyn Future<Output = F::Output> + Send + 'a>> {
    let mut ids = RESUMED_APPROVAL
        .try_with(|receipts| {
            receipts
                .borrow()
                .iter()
                .map(|receipt| receipt.request_id.clone())
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    if let Ok(Some(id)) = RESUMED_QUESTION
        .try_with(|question| question.borrow().as_ref().map(|(id, _, _, _)| id.clone()))
    {
        ids.push(id);
    }
    Box::pin(super::response::scope_response_admission(
        request.clone(),
        ids,
        TASK_REQUEST.scope(request, future),
    ))
}

/// Only batches whose caller can persist its exact loop state may transfer control by suspension.
pub(crate) async fn scope_task_batch<F: Future>(future: F) -> F::Output {
    TASK_BATCH.scope(true, future).await
}

/// Reauthorization encounters the approved action again and consumes this private receipt once.
pub(crate) async fn scope_resumed_approval<F: Future>(
    receipts: Vec<BatchAuthorization>,
    future: F,
) -> F::Output {
    RESUMED_APPROVAL
        .scope(std::cell::RefCell::new(receipts), future)
        .await
}

/// Returns a bound response only for the exact action rechecked by the executor; changed actions require new approval.
pub(crate) fn take_resumed_approval(
    request: &ApprovalRequest,
    gate: ToolGate,
) -> Result<Option<ApprovalResult>> {
    let call = TASK_REQUEST
        .try_with(|request| request.call_id.clone())
        .ok();
    let trigger = serde_json::to_value(&request.trigger)?;
    let context = serde_json::to_value(&request.context)?;
    let authorization = RESUMED_APPROVAL
        .try_with(|slot| {
            let mut receipt = slot.borrow_mut();
            receipt
                .iter()
                .position(|authorization| {
                    Some(&authorization.call_id) == call.as_ref()
                        && authorization.gate.is_none_or(|saved| saved == gate)
                        && authorization.trigger == trigger
                        && authorization.context == context
                })
                .map(|index| receipt.remove(index))
        })
        .ok()
        .flatten();
    if let Some(authorization) = &authorization {
        let timed_out =
            super::response::bind_response(&authorization.request_id, &authorization.call_id)?;
        // Legacy receipts have no origin. In particular a timeout disposition is never human consent.
        if gate == ToolGate::Mandatory
            && matches!(
                authorization.result,
                ApprovalResult::Approved | ApprovalResult::Modified { .. }
            )
            && timed_out
        {
            return Err(AgentError::HITLTimeout);
        }
    }
    Ok(authorization.map(|authorization| authorization.result))
}

/// Live resume custody supplies the actual pending executor request once; stored source labels cannot install it.
pub(crate) async fn scope_resumed_executor<F: Future>(
    cursors: Vec<TaskExecutorCursor>,
    future: F,
) -> F::Output {
    RESUMED_EXECUTOR
        .scope(std::cell::RefCell::new(cursors), future)
        .await
}

/// Only the exact original call can consume its saved fallback location.
pub(crate) fn take_resumed_executor(call_id: &str) -> Option<TaskExecutorCursor> {
    RESUMED_EXECUTOR
        .try_with(|slot| {
            let mut cursors = slot.borrow_mut();
            cursors
                .iter()
                .position(|cursor| cursor.request.call_id == call_id)
                .map(|index| cursors.remove(index))
        })
        .ok()
        .flatten()
}

/// Retains a validated response only while the exact resumed invocation is polled.
pub(crate) async fn scope_resumed_question<F: Future>(
    request_id: String,
    call_id: String,
    args: Value,
    answer: Value,
    future: F,
) -> F::Output {
    RESUMED_QUESTION
        .scope(
            std::cell::RefCell::new(Some((request_id, call_id, args, answer))),
            future,
        )
        .await
}

/// Question preparation checks availability without consuming the response before final invocation.
pub(crate) fn has_resumed_question(call_id: &str, args: &Value) -> bool {
    RESUMED_QUESTION
        .try_with(|slot| {
            slot.borrow()
                .as_ref()
                .is_some_and(|(request_id, id, reviewed, _)| {
                    if id != call_id || reviewed != args {
                        return false;
                    }
                    let _ = super::response::bind_response(request_id, call_id);
                    true
                })
        })
        .unwrap_or(false)
}

// Hash only a real retained single choice. Do not copy private prompt text into record metadata.
pub(crate) fn choice_digest(prompt: &Value, choice: &str) -> Option<Value> {
    use sha2::{Digest, Sha256};
    let question: ai_agents_tools::QuestionRequest = serde_json::from_value(prompt.clone()).ok()?;
    if question.default.is_some()
        || question.multi_select
        || choice.trim().is_empty()
        || question
            .options
            .iter()
            .filter(|option| option.as_str() == choice)
            .count()
            != 1
    {
        return None;
    }
    Some(Value::String(format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(&(prompt, choice)).ok()?)
    )))
}

// Capture the validated host response before consumption. A successful tool-shaped fallback is not that response.
pub(crate) fn resumed_choice_digest(call: &str, args: &Value, prompt: &Value) -> Option<Value> {
    RESUMED_QUESTION
        .try_with(|slot| {
            let slot = slot.borrow();
            let (_, id, reviewed, answer) = slot.as_ref()?;
            if id != call || reviewed != args {
                return None;
            }
            let response: ai_agents_tools::QuestionResponse =
                serde_json::from_value(answer.clone()).ok()?;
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
            choice_digest(prompt, choice)
        })
        .ok()
        .flatten()
}

/// A sibling or changed argument set cannot consume another question's response.
pub(crate) fn take_resumed_question(call_id: &str, args: &Value) -> Option<Value> {
    RESUMED_QUESTION
        .try_with(|slot| {
            let mut response = slot.borrow_mut();
            if response
                .as_ref()
                .is_some_and(|(_, id, reviewed, _)| id == call_id && reviewed == args)
            {
                response.take().map(|(request_id, _, _, answer)| {
                    let _ = super::response::bind_response(&request_id, call_id);
                    answer
                })
            } else {
                None
            }
        })
        .ok()
        .flatten()
}

impl RunExecution {
    /// Converts only an actual pre-body resource refusal into a typed wait; it adds no approval and consumes no invocation slot.
    pub(crate) fn park_capacity(
        &self,
        runtime_id: &str,
        ctx: &ai_agents_core::ToolExecutionContext,
        args: &Value,
    ) -> Result<Option<String>> {
        if !self
            .owner
            .interaction_delivery
            .load(std::sync::atomic::Ordering::Acquire)
            || !matches!(
                self.lifecycle_profile()
                    .on_limit
                    .as_ref()
                    .and_then(|p| p.action),
                Some(LimitAction::AskUser | LimitAction::PauseRun)
            )
            || !TASK_BATCH.try_with(|enabled| *enabled).unwrap_or(false)
            || !(self.is_coordinator(runtime_id)
                || current_child_operation().is_some_and(|op| self.has_composition_child(&op)))
        {
            return Ok(None);
        }
        let Some(reason) = self
            .stop_reason()
            .filter(|reason| matches!(reason.as_str(), "tool_capacity" | "write_capacity"))
        else {
            return Ok(None);
        };
        let payload: TaskCheckpointPayload =
            serde_json::from_value(self.acknowledged_snapshot().payload)?;
        let limit = super::controller::ControllerLimit {
            reason: reason.clone(),
            original: payload.limits,
            resume_turn: true,
            skill: None,
            model: None,
            tool: Some(ctx.canonical_id.clone()),
        };
        let request_id = uuid::Uuid::new_v4().to_string();
        super::composition::close_composition_admission();
        self.parked_approvals
            .lock()
            .entry(runtime_id.into())
            .or_default()
            .push(BatchApproval {
                gate: None,
                call_id: ctx.call_id.clone(),
                request_id: request_id.clone(),
                trigger: json!({"capacity":limit}),
                context: args.clone(),
                message: format!("Host capacity revision is required: {reason}"),
                timeout_millis: None,
                expires_at: None,
                question: None,
            });
        self.clear_capacity_stop(&reason);
        Ok(Some(request_id))
    }

    /// Questions share exact batch safety requirements, but use their own configured interaction policy.
    pub(crate) fn pauses_question(&self, runtime_id: &str) -> bool {
        matches!(
            self.lifecycle_profile()
                .hitl
                .as_ref()
                .and_then(|policy| policy.on_user_question),
            Some(InteractionAction::PauseRun | InteractionAction::AskEachTime)
        ) && TASK_BATCH.try_with(|enabled| *enabled).unwrap_or(false)
            && (self.is_coordinator(runtime_id)
                || current_child_operation()
                    .is_some_and(|operation| self.has_composition_child(&operation)))
            && TASK_REQUEST
                .try_with(|request| {
                    matches!(
                        request.source,
                        ai_agents_core::ToolCallSource::Model
                            | ai_agents_core::ToolCallSource::Fallback { .. }
                            | ai_agents_core::ToolCallSource::Skill { .. }
                            | ai_agents_core::ToolCallSource::StateAction { .. }
                            | ai_agents_core::ToolCallSource::Task
                    )
                })
                .unwrap_or(false)
    }

    /// Parks an implementation-validated question before attempt admission; ordinary handlers are not polled.
    pub(crate) fn park_question(
        &self,
        runtime_id: &str,
        call_id: &str,
        args: &Value,
        question: Value,
    ) -> Result<String> {
        super::composition::close_composition_admission();
        let request_id = uuid::Uuid::new_v4().to_string();
        let timeout_millis = question
            .get("timeout_seconds")
            .and_then(Value::as_u64)
            .map(|seconds| {
                seconds
                    .checked_mul(1000)
                    .ok_or_else(|| AgentError::Config("question timeout overflow".into()))
            })
            .transpose()?;
        let expires_at = timeout_millis
            .map(|millis| {
                let duration = chrono::Duration::milliseconds(
                    i64::try_from(millis)
                        .map_err(|_| AgentError::Config("question deadline overflow".into()))?,
                );
                let deadline = std::time::Instant::now()
                    .checked_add(std::time::Duration::from_millis(millis))
                    .ok_or_else(|| AgentError::Config("question deadline overflow".into()))?;
                let expiry = chrono::Utc::now()
                    .checked_add_signed(duration)
                    .ok_or_else(|| AgentError::Config("question deadline overflow".into()))?;
                self.approval_deadlines
                    .lock()
                    .insert(request_id.clone(), deadline);
                Ok::<_, AgentError>(expiry)
            })
            .transpose()?;
        let message = question
            .get("question")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        self.owner.responses.lock().insert(
            request_id.clone(),
            std::sync::Arc::new(super::response::RetainedResponse {
                runtime_id: runtime_id.into(),
                request: TASK_REQUEST
                    .try_with(Clone::clone)
                    .map_err(|_| TaskRunStorageError::InvalidCheckpoint)?,
                expires_at,
                deadline: self.approval_deadlines.lock().get(&request_id).copied(),
                review: None,
                timeout_disposition: std::sync::atomic::AtomicBool::new(false),
                applied: std::sync::atomic::AtomicBool::new(false),
            }),
        );
        self.parked_approvals
            .lock()
            .entry(runtime_id.into())
            .or_default()
            .push(BatchApproval {
                gate: None,
                call_id: call_id.into(),
                request_id: request_id.clone(),
                trigger: Value::Null,
                context: args.clone(),
                message,
                timeout_millis,
                expires_at,
                question: Some(question),
            });
        Ok(request_id)
    }

    /// Suspension is opt-in and never silently replaces ordinary host approval waits.
    pub(crate) fn pauses_approval(&self, runtime_id: &str) -> bool {
        if !matches!(
            self.task_interaction_policy(),
            Some(InteractionAction::PauseRun | InteractionAction::AskEachTime)
        ) || !TASK_BATCH.try_with(|enabled| *enabled).unwrap_or(false)
        {
            return false;
        }
        let Ok(request) = TASK_REQUEST.try_with(Clone::clone) else {
            return false;
        };
        if !matches!(
            request.source,
            ai_agents_core::ToolCallSource::Model
                | ai_agents_core::ToolCallSource::Fallback { .. }
                | ai_agents_core::ToolCallSource::Skill { .. }
                | ai_agents_core::ToolCallSource::StateAction { .. }
                | ai_agents_core::ToolCallSource::Task
        ) {
            return false;
        }
        // Child suspension requires an exact live parent frame, not merely an inherited task label.
        self.is_coordinator(runtime_id)
            || current_child_operation()
                .is_some_and(|operation| self.has_composition_child(&operation))
    }

    /// Rejects a stale original review before publishing any deadline or receipt; resume checks the same live guard again.
    /// Both forms of the approval deadline start here, before publishing the pause.
    pub(crate) fn park_approval(
        &self,
        runtime_id: &str,
        request: &ApprovalRequest,
        gate: ToolGate,
        review: std::sync::Arc<dyn TaskFinalAdmission>,
    ) -> Result<String> {
        if let Err(error) = review.validate() {
            // A tool error alone can return control to the model and let it claim completion without the reviewed operation.
            self.stop("retained_response_invalid");
            return Err(error);
        }
        super::composition::close_composition_admission();
        let call_id = TASK_REQUEST
            .try_with(|request| request.call_id.clone())
            .map_err(|_| AgentError::Config("approval has no executable task request".into()))?;
        if let Some(timeout) = request.timeout {
            let deadline = super::approval_clock::now()
                .checked_add(timeout)
                .ok_or_else(|| AgentError::Config("approval monotonic deadline overflow".into()))?;
            self.approval_deadlines
                .lock()
                .insert(request.id.clone(), deadline);
        }
        let expires_at = request
            .timeout
            .map(|timeout| {
                let duration = chrono::Duration::from_std(timeout)
                    .map_err(|_| AgentError::Config("approval deadline overflow".into()))?;
                super::approval_clock::utc_now()
                    .checked_add_signed(duration)
                    .ok_or_else(|| AgentError::Config("approval deadline overflow".into()))
            })
            .transpose()?;
        self.owner.responses.lock().insert(
            request.id.clone(),
            std::sync::Arc::new(super::response::RetainedResponse {
                runtime_id: runtime_id.into(),
                request: TASK_REQUEST
                    .try_with(Clone::clone)
                    .map_err(|_| TaskRunStorageError::InvalidCheckpoint)?,
                expires_at,
                deadline: self.approval_deadlines.lock().get(&request.id).copied(),
                review: Some(review),
                timeout_disposition: std::sync::atomic::AtomicBool::new(false),
                applied: std::sync::atomic::AtomicBool::new(false),
            }),
        );
        let approval = BatchApproval {
            gate: Some(gate),
            question: None,
            expires_at,
            call_id,
            request_id: request.id.clone(),
            trigger: serde_json::to_value(&request.trigger)?,
            context: serde_json::to_value(&request.context)?,
            message: request.message.clone(),
            timeout_millis: request
                .timeout
                .map(|timeout| u64::try_from(timeout.as_millis()))
                .transpose()
                .map_err(|_| AgentError::Config("approval timeout overflow".into()))?,
        };
        self.parked_approvals
            .lock()
            .entry(runtime_id.into())
            .or_default()
            .push(approval);
        Ok(request.id.clone())
    }

    /// A completed parallel sibling remains recorded even when an earlier call still awaits approval.
    pub(crate) fn take_parked_approvals(&self, runtime_id: &str) -> Vec<BatchApproval> {
        self.parked_approvals
            .lock()
            .remove(runtime_id)
            .unwrap_or_default()
    }

    /// The admitted caller attaches loop state before persisting this batch; missing state fails closed.
    pub(crate) fn retain_batch(&self, runtime_id: &str, state: TaskBatchState) {
        self.parked_batches.lock().insert(runtime_id.into(), state);
    }

    /// A coordinating batch can park alongside acknowledged completed children, whose live owners remain retained.
    /// Pending child work still requires its own exact group cursor and cannot be mistaken for quiescence.
    pub(crate) async fn pause_batch(
        &self,
        mut runtime: TaskRuntimeCheckpoint,
        runtime_id: &str,
        todos: Option<TaskTodoCheckpoint>,
    ) -> Result<TaskRunSnapshot> {
        let _work_barrier = self.owner.work.seal()?;
        let _serial = self.serial.lock().await;
        let previous = self.load_owned_locked(&_serial).await?;
        let mut payload: TaskCheckpointPayload = serde_json::from_value(previous.payload.clone())?;
        self.check(&payload)?;
        if self.participants.unsettled()
            || self.owner.work.unsettled()
            || payload
                .children
                .iter()
                .any(|child| child.result.is_none() || child.pending.is_some())
        {
            return Err(AgentError::Config(
                "group suspension requires exact composition continuation".into(),
            ));
        }
        let state = self
            .parked_batches
            .lock()
            .get(runtime_id)
            .cloned()
            .ok_or(TaskRunStorageError::InvalidCheckpoint)?;
        state.validate()?;
        let pending = state
            .approvals
            .first()
            .ok_or(TaskRunStorageError::InvalidCheckpoint)?;
        state.bind_runtime(&mut runtime, &self.run_id, self.current_cycle())?;
        payload.runtime = runtime;
        payload.todos = todos;
        if let Some(previous) = &payload.pending
            && previous.id != pending.request_id
        {
            payload.consumed_request_ids.push(previous.id.clone());
        }
        payload.pending = Some(TaskPendingRequest {
            id: pending.request_id.clone(),
            issued_revision: previous.revision + 1,
            kind: if pending.capacity()?.is_some() {
                TaskPendingKind::Limit
            } else if pending.question.is_some() {
                TaskPendingKind::UserQuestion
            } else {
                TaskPendingKind::Approval
            },
            reviewed_action: json!(pending),
        });
        payload.pause_reason = Some(
            if pending.capacity()?.is_some() {
                "limit_reached"
            } else if pending.question.is_some() {
                "user_question"
            } else {
                "approval_required"
            }
            .into(),
        );
        payload.clocks.active_millis = self.active_millis()?;
        let adapter = TaskAdapterCheckpoint {
            id: "runtime.tool_batch".into(),
            adapter: "runtime.tool_batch".into(),
            contract_version: 1,
            config: json!({"runtime_id":runtime_id}),
            state: serde_json::to_value(state)?,
        };
        if let Some(existing) = payload
            .adapters
            .iter_mut()
            .find(|item| item.id == adapter.id)
        {
            *existing = adapter;
        } else {
            payload.adapters.push(adapter);
        }
        // Persist the parked continuation while ownership and the active clock remain held across storage acknowledgement.
        let anchor = TaskRunMutation::Checkpoint {
            expected_revision: previous.revision,
            owner_token: self.owner_token.clone(),
            status: TaskRunStatus::Running,
            payload: serde_json::to_value(&payload)?,
            release: false,
        };
        let anchored = self
            .store
            .mutate(&self.run_id, &anchor)
            .await
            .inspect_err(|_| self.storage_failure())?;
        super::store::verify_checkpoint_receipt(&previous, &anchor, &anchored)
            .inspect_err(|_| self.storage_failure())?;
        self.acknowledge_snapshot(&anchored);
        self.revision
            .store(anchored.revision, std::sync::atomic::Ordering::Release);
        // Millisecond rounding must not erase a live interval when its last write and stop occur within the same tick.
        payload.clocks.active_millis = self.active_millis()?.max(
            payload
                .clocks
                .active_millis
                .checked_add(1)
                .ok_or_else(|| AgentError::Config("pause active clock overflow".into()))?,
        );
        payload.clocks.active_interval_started_at = None;
        // Seal completed wrapper telemetry with the safe pause; ordinary ledger updates may precede wrapper event emission.
        let telemetry = self.owner.telemetry.prepare(&mut payload, &self.run_id)?;
        let publication = TaskRunMutation::FinalCheckpoint {
            expected_revision: anchored.revision,
            owner_token: self.owner_token.clone(),
            status: TaskRunStatus::Paused,
            payload: serde_json::to_value(payload)?,
            release: true,
            expires_at: self.expiry(),
            evidence: None,
            deadline: self.final_deadline()?,
        };
        let saved = self
            .store
            .mutate(&self.run_id, &publication)
            .await
            .inspect_err(|_| self.storage_failure())?;
        super::store::verify_checkpoint_receipt(&anchored, &publication, &saved)
            .inspect_err(|_| self.storage_failure())?;
        self.acknowledge_snapshot(&saved);
        self.owner.telemetry.acknowledge(telemetry);
        self.revision
            .store(saved.revision, std::sync::atomic::Ordering::Release);
        Ok(saved)
    }
}
