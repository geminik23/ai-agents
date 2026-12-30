//! A journal can identify a parked position, but only the original run can reopen its private material.
use super::*;
use crate::autonomy::location::TaskStateReturn;
use crate::autonomy::suspension::{BatchApproval, BatchAuthorization};
use crate::autonomy::{TaskBatchState, TaskHostPrompt, TaskPendingRequest, TaskRunStorageError};
use ai_agents_core::autonomy::TaskFinalAdmission;
use ai_agents_hitl::ApprovalRequest;

#[derive(Default)]
pub(crate) struct PrivatePauses {
    slots: HashMap<String, PrivateSlot>,
    routes: HashMap<String, (Owner, TaskStateReturn, usize)>,
}

struct PrivateSlot {
    bytes: usize,
    owner: Owner,
    call: ToolCall,
    pending: BatchApproval,
    approvals: Vec<BatchAuthorization>,
}

impl PrivatePauses {
    // A prepared restart cannot reconstitute a live reader, even with the same serialized IDs.
    pub(crate) fn is_empty(&self) -> bool {
        self.slots.is_empty() && self.routes.is_empty()
    }

    // Bound the combined live payload, not just each of many individually valid siblings.
    fn reserve(&self, id: &str, bytes: usize) -> Result<()> {
        let used = self
            .slots
            .values()
            .map(|s| s.bytes)
            .chain(self.routes.values().map(|(_, _, size)| *size))
            .sum::<usize>();
        if self.slots.len() + self.routes.len() >= crate::autonomy::MAX_TASK_CHECKPOINT_RECORDS
            || self.slots.contains_key(id)
            || self.routes.contains_key(id)
            || used.saturating_add(bytes) > ai_agents_core::autonomy::MAX_TASK_CHECKPOINT_BYTES
        {
            return Err(TaskRunStorageError::InvalidCheckpoint.into());
        }
        Ok(())
    }

    // An intact owner does not imply the original or an approved replacement source still exists.
    // Reject before exposing a prompt or claiming the revision so cancellation remains available.
    pub(crate) fn check_host(&self, id: &str, revision: u64) -> Result<()> {
        let owner = self
            .slots
            .get(id)
            .map(|s| &s.owner)
            .or_else(|| self.routes.get(id).map(|(owner, _, _)| owner));
        if owner.is_some_and(|owner| {
            owner.task.as_ref().is_none_or(|(_, v, _)| *v != revision) || !owner.current_host()
        }) || self
            .slots
            .get(id)
            .is_some_and(|slot| !slot.sources_current())
        {
            return Err(TaskRunStorageError::NotResumable.into());
        }
        Ok(())
    }

    // Project exact local review data only for the current approved host query, not a general run inspection.
    pub(crate) fn review(
        &self,
        pending: &TaskPendingRequest,
        revision: u64,
    ) -> Result<Option<TaskHostPrompt>> {
        let Some(slot) = self.slots.get(&pending.id) else {
            return Ok(None);
        };
        if slot.pending.capacity()?.is_some() {
            return Ok(None);
        }
        self.check_host(&pending.id, revision)?;
        if pending.reviewed_action != serde_json::to_value(slot.projection()?)? {
            return Err(TaskRunStorageError::InvalidCheckpoint.into());
        }
        Ok(Some(TaskHostPrompt::Approval {
            message: slot.pending.message.clone(),
            context: slot.pending.context.clone(),
            trigger: slot.pending.trigger.clone(),
        }))
    }
}

impl PrivateSlot {
    // Use only the caller's live request and review data. Neither a journal ID nor an old approval extends TTL.
    fn sources_current(&self) -> bool {
        let Some(agent) = self.owner.runtime.upgrade() else {
            return false;
        };
        let Some(store) = &agent.output_store else {
            return false;
        };
        let Some(original) = self.call.arguments.get("ref").and_then(Value::as_str) else {
            return false;
        };
        let current = |id: &str| {
            let entry = store.state.lock().entries.get(id).cloned();
            entry.is_some_and(|entry| self.owner.same(&entry.owner) && entry.source_current(&agent))
        };
        current(original)
            && self
                .pending
                .context
                .get("ref")
                .and_then(Value::as_str)
                .is_none_or(current)
    }

    // The controller still needs the capacity requirement, request identity and original review clocks.
    fn projection(&self) -> Result<BatchApproval> {
        let mut safe = self.pending.clone();
        safe.context = Value::Null;
        if safe.capacity()?.is_none() {
            safe.trigger = json!({"private_output":true});
            safe.message = "Private output lookup requires local review".into();
        }
        Ok(safe)
    }
}

// A speculative selection can retain a provisional response even before a winning batch exists.
fn route_calls(position: &mut TaskStateReturn) -> Option<(&mut String, &mut Vec<ToolCall>)> {
    match position {
        TaskStateReturn::BeforeCalls { saved } => Some((&mut saved.content, &mut saved.calls)),
        TaskStateReturn::SpeculativeSelection { selection } => match selection.draft.as_mut()? {
            MainResponseDraft::ToolCalls {
                raw_content, calls, ..
            } => Some((raw_content, calls)),
            _ => None,
        },
        _ => None,
    }
}

impl RuntimeAgent {
    // Only a still undecided transition can return to its original model calls after a rejected route.
    pub(in crate::runtime) fn project_output_route(
        &self,
        position: &mut TaskStateReturn,
        request: Option<&str>,
    ) -> Result<()> {
        if self.output_store.is_none() {
            return Ok(());
        }
        let Some((_, calls)) = route_calls(position) else {
            return Ok(());
        };
        if !calls.iter().any(|call| self.is_output_reader(call)) {
            return Ok(());
        }
        if let Some(id) = request {
            let bytes = serde_json::to_vec(&position)?.len();
            let execution = crate::autonomy::current_execution()
                .ok_or(TaskRunStorageError::InvalidCheckpoint)?;
            let owner = self
                .output_owner()
                .ok_or(TaskRunStorageError::InvalidCheckpoint)?;
            let mut pauses = execution.owner.output_pauses.lock();
            pauses.reserve(id, bytes)?;
            pauses
                .routes
                .insert(id.into(), (owner, position.clone(), bytes));
        }
        let (body, calls) = route_calls(position).ok_or(TaskRunStorageError::InvalidCheckpoint)?;
        body.clear();
        calls.clear();
        Ok(())
    }

    // The winning transition discards the provisional response. A rejected one needs the identical live owner.
    pub(in crate::runtime) fn resume_output_route(
        &self,
        position: &mut TaskStateReturn,
        id: &str,
        approved: bool,
    ) -> Result<()> {
        if self.output_store.is_none() {
            return Ok(());
        }
        let execution =
            crate::autonomy::current_execution().ok_or(TaskRunStorageError::InvalidCheckpoint)?;
        let original = execution.owner.output_pauses.lock().routes.remove(id);
        if !approved
            && route_calls(position)
                .is_some_and(|(body, calls)| body.is_empty() && calls.is_empty())
        {
            let (owner, saved, _) = original.ok_or(TaskRunStorageError::InvalidCheckpoint)?;
            if !self
                .output_owner()
                .is_some_and(|current| current.same(&owner))
            {
                return Err(TaskRunStorageError::InvalidCheckpoint.into());
            }
            *position = saved;
        }
        Ok(())
    }

    // A synchronous approval is not a durable grant. Keep its exact gate and monotonic deadline only for a later pre-body wait.
    pub(in crate::runtime) fn remember_reader_review(
        &self,
        request: &ApprovalRequest,
        result: &ApprovalResult,
        gate: ToolGate,
        review: &RetainedToolReview,
        deadline: Option<Instant>,
    ) -> Result<()> {
        if crate::autonomy::current_execution().is_none()
            || !matches!(
                result,
                ApprovalResult::Approved | ApprovalResult::Modified { .. }
            )
        {
            return Ok(());
        }
        review.validate()?;
        let trigger = serde_json::to_value(&request.trigger)?;
        let context = serde_json::to_value(&request.context)?;
        crate::autonomy::suspension::update_executor_progress(|cursor| {
            let authorization = BatchAuthorization {
                gate: Some(gate),
                request_id: request.id.clone(),
                call_id: cursor.request.call_id.clone(),
                trigger,
                context,
                result: result.clone(),
            };
            let binding = crate::autonomy::response::RetainedResponse {
                runtime_id: self.info.id.clone(),
                request: cursor.request.clone(),
                expires_at: None,
                deadline,
                review: Some(Arc::new(review.clone())),
                timeout_disposition: AtomicBool::new(false),
                applied: AtomicBool::new(false),
            };
            cursor
                .direct_reviews
                .push((authorization, Arc::new(binding)));
        });
        Ok(())
    }

    // Project every copy of an unresolved reader together. Completed slots and other requests never supply its authority.
    pub(in crate::runtime) fn park_output_slot(
        &self,
        batch: &mut TaskBatchState,
        call: &ToolCall,
    ) -> Result<()> {
        if self.output_store.is_none() || !self.is_output_reader(call) {
            return Ok(());
        }
        let invalid = || AgentError::from(TaskRunStorageError::InvalidCheckpoint);
        let execution = crate::autonomy::current_execution().ok_or_else(invalid)?;
        let owner = self.output_owner().ok_or_else(invalid)?;
        let pending = batch
            .approvals
            .iter_mut()
            .find(|a| a.call_id == call.id)
            .ok_or_else(invalid)?;
        let cursor = batch
            .executor_cursors
            .iter_mut()
            .find(|c| c.request.call_id == call.id)
            .ok_or_else(invalid)?;
        if cursor.request.requested_name != call.name
            || cursor.request.arguments != call.arguments
            || !matches!(cursor.request.source, ToolCallSource::Model)
        {
            return Err(invalid());
        }
        for (authorization, binding) in cursor.direct_reviews.drain(..) {
            execution
                .owner
                .responses
                .lock()
                .insert(authorization.request_id.clone(), binding);
            batch.authorized.push(authorization);
        }
        let mut approvals = Vec::new();
        for prior in batch.authorized.iter_mut().filter(|a| a.call_id == call.id) {
            approvals.push(prior.clone());
            prior.trigger = json!({"private_output":true});
            prior.context = Value::Null;
            if let ApprovalResult::Modified { changes } = &mut prior.result {
                changes.clear()
            }
        }
        let bytes = serde_json::to_vec(&(call, &*pending, &approvals))?.len();
        let slot = PrivateSlot {
            bytes,
            owner,
            call: call.clone(),
            pending: pending.clone(),
            approvals,
        };
        *pending = slot.projection()?;
        cursor.request.arguments = batch
            .calls
            .iter()
            .find(|c| c.id == call.id)
            .ok_or_else(invalid)?
            .arguments
            .clone();
        let mut pauses = execution.owner.output_pauses.lock();
        pauses.reserve(&pending.request_id, bytes)?;
        pauses.slots.insert(pending.request_id.clone(), slot);
        Ok(())
    }

    // A claim can cross the source expiry. Recheck under the runtime gate before restoring the live operands.
    pub(in crate::runtime) fn reopen_output_slot(
        &self,
        batch: &mut TaskBatchState,
        index: usize,
        approval: &mut BatchApproval,
    ) -> Result<Option<ToolCall>> {
        if self.output_store.is_none() || !self.is_output_reader(&batch.calls[index]) {
            return Ok(None);
        }
        let invalid = || AgentError::from(TaskRunStorageError::InvalidCheckpoint);
        let execution = crate::autonomy::current_execution().ok_or_else(invalid)?;
        let slot = execution
            .owner
            .output_pauses
            .lock()
            .slots
            .remove(&approval.request_id)
            .ok_or_else(invalid)?;
        if !self.output_owner().is_some_and(|now| now.same(&slot.owner))
            || !slot.sources_current()
            || slot.call.id != batch.calls[index].id
            || slot.call.name != batch.calls[index].name
            || serde_json::to_value(slot.projection()?)? != serde_json::to_value(&*approval)?
        {
            return Err(invalid());
        }
        let cursor = batch
            .executor_cursors
            .iter_mut()
            .find(|c| c.request.call_id == slot.call.id)
            .ok_or_else(invalid)?;
        if cursor.request.arguments != batch.calls[index].arguments
            || cursor.request.requested_name != slot.call.name
        {
            return Err(invalid());
        }
        cursor.request.arguments = slot.call.arguments.clone();
        batch.authorized.retain(|a| a.call_id != slot.call.id);
        batch.authorized.extend(slot.approvals);
        *approval = slot.pending;
        Ok(Some(slot.call))
    }
}
