//! Owner-authorized committed continuation never reroutes or repeats assistant batch commit.

use super::*;
use crate::autonomy::{TaskBatchState, TaskContinuation, TaskLoopState, TaskRuntimeCheckpoint};
use serde_json::json;

impl RuntimeAgent {
    /// Checks the live parent's definition and registered target before a group response can claim execution.
    pub(crate) fn task_group_child(
        &self,
        group: &crate::autonomy::TaskGroupState,
        targets: &crate::autonomy::CompositionTargets,
    ) -> Result<Arc<RuntimeAgent>> {
        self.task_group_child_with_policy(group, targets, true)
    }

    // Cancellation-only reconstruction needs live topology and tool bindings but never executes the saved model cursor.
    pub(crate) fn task_group_child_for_cleanup(
        &self,
        group: &crate::autonomy::TaskGroupState,
        targets: &crate::autonomy::CompositionTargets,
    ) -> Result<Arc<RuntimeAgent>> {
        self.task_group_child_with_policy(group, targets, false)
    }

    // The same topology resolution serves execution and cleanup; only execution requires a matching model-loop policy.
    fn task_group_child_with_policy(
        &self,
        group: &crate::autonomy::TaskGroupState,
        targets: &crate::autonomy::CompositionTargets,
        execution: bool,
    ) -> Result<Arc<RuntimeAgent>> {
        let child = self.task_composition_target(
            &group.frame,
            &group.frames,
            targets,
            &group.child_operation,
            &mut Vec::new(),
            execution,
        )?;
        if child.info.id != group.child_runtime_id {
            return Err(AgentError::Config(
                "group child implementation binding changed".into(),
            ));
        }
        Ok(child)
    }

    /// Resolves only the selected leaf along checked live registry edges; IDs cannot substitute for parent configuration binding.
    fn task_composition_target(
        &self,
        frame: &crate::autonomy::DelegateFrame,
        frames: &std::collections::BTreeMap<String, crate::autonomy::DelegateFrame>,
        targets: &crate::autonomy::CompositionTargets,
        operation: &str,
        ancestry: &mut Vec<String>,
        execution: bool,
    ) -> Result<Arc<RuntimeAgent>> {
        if ancestry.len() >= 32 || ancestry.contains(&self.info.id) {
            return Err(crate::autonomy::TaskRunStorageError::InvalidCheckpoint.into());
        }
        ancestry.push(self.info.id.clone());
        use crate::autonomy::composition::CompositionDispatch;
        if frame.dispatch == CompositionDispatch::ToolBatch {
            let ids: Vec<String> = serde_json::from_value(frame.definition["messages"].clone())?;
            let mut selected = None;
            for id in ids {
                let invocation = frames
                    .get(&id)
                    .ok_or(crate::autonomy::TaskRunStorageError::InvalidCheckpoint)?;
                self.check_message_frame(invocation, targets, execution)?;
                if invocation.contains_operation(operation, frames, &mut Vec::new()) {
                    selected = Some(self.task_composition_target(
                        invocation,
                        frames,
                        targets,
                        operation,
                        &mut Vec::new(),
                        execution,
                    )?);
                }
            }
            ancestry.pop();
            return selected
                .ok_or_else(|| crate::autonomy::TaskRunStorageError::InvalidCheckpoint.into());
        }
        if frame.dispatch == CompositionDispatch::ToolMessage {
            self.check_message_frame(frame, targets, execution)?;
            for slot in frame.children.iter().chain(&frame.calls) {
                let target = targets.resolve(&slot.operation)?;
                if slot.operation == operation {
                    ancestry.pop();
                    return Ok(target);
                }
                if let Some(nested) = frames.get(&slot.runtime_id).filter(|nested| {
                    nested.parent_operation.as_deref() == Some(slot.operation.as_str())
                        && nested.contains_operation(operation, frames, &mut Vec::new())
                }) {
                    let selected = target.task_composition_target(
                        nested, frames, targets, operation, ancestry, execution,
                    )?;
                    ancestry.pop();
                    return Ok(selected);
                }
            }
            return Err(crate::autonomy::TaskRunStorageError::InvalidCheckpoint.into());
        }
        let definition = self
            .state_machine
            .as_ref()
            .and_then(|machine| machine.current_definition())
            .ok_or(crate::autonomy::TaskRunStorageError::InvalidCheckpoint)?;
        let binding_matches = match frame.dispatch {
            CompositionDispatch::Delegate => {
                serde_json::to_value(&definition)? == frame.definition
                    && definition.delegate.as_deref() == Some(frame.delegate_id.as_str())
            }
            CompositionDispatch::Concurrent => {
                serde_json::to_value(&definition.concurrent)? == frame.definition
            }
            CompositionDispatch::Pipeline => {
                serde_json::to_value(&definition.pipeline)? == frame.definition
            }
            CompositionDispatch::Handoff => {
                serde_json::to_value(&definition.handoff)? == frame.definition
            }
            CompositionDispatch::GroupChat => {
                serde_json::to_value(&definition.group_chat)? == frame.definition
            }
            CompositionDispatch::ToolMessage | CompositionDispatch::ToolBatch => {
                unreachable!("message frames are checked separately")
            }
        };
        if frame.runtime_id != self.info.id || !binding_matches {
            return Err(AgentError::Config(
                "parent composition configuration changed".into(),
            ));
        }
        let slots = if frame.dispatch == CompositionDispatch::Delegate {
            vec![crate::autonomy::composition::CompositionChild {
                registry_id: frame.delegate_id.clone(),
                runtime_id: frame.delegate_runtime_id.clone(),
                operation: frame.child_operation.clone(),
            }]
        } else {
            frame.children.iter().chain(&frame.calls).cloned().collect()
        };
        let registry = self
            .spawner_registry
            .as_ref()
            .ok_or(crate::autonomy::TaskRunStorageError::InvalidCheckpoint)?;
        let mut selected = None;
        for slot in &slots {
            let target = registry
                .get(&slot.registry_id)
                .ok_or(crate::autonomy::TaskRunStorageError::InvalidCheckpoint)?;
            let captured = targets.resolve(&slot.operation)?;
            if target.info.id != slot.runtime_id || !Arc::ptr_eq(&target, &captured) {
                return Err(AgentError::Config("group topology binding changed".into()));
            }
            target.preflight_standalone_autonomy()?;
            if slot.operation == operation {
                selected = Some(target);
            } else if let Some(nested) = frames.get(&slot.runtime_id)
                && nested.parent_operation.as_deref() == Some(slot.operation.as_str())
                && nested.contains_operation(operation, frames, &mut Vec::new())
            {
                selected = Some(target.task_composition_target(
                    nested, frames, targets, operation, ancestry, execution,
                )?);
            }
        }
        ancestry.pop();
        selected.ok_or_else(|| crate::autonomy::TaskRunStorageError::InvalidCheckpoint.into())
    }

    /// Resumes only the saved parent dispatch frame; the child consumes its exact request through inherited live authority.
    pub(crate) async fn resume_task_group(
        &self,
        input: crate::autonomy::AutonomyTurnInput,
        group: crate::autonomy::TaskGroupState,
        response: crate::autonomy::suspension::BatchResponse,
    ) -> Result<AgentResponse> {
        let execution = crate::autonomy::current_execution()
            .ok_or(crate::autonomy::TaskRunStorageError::InvalidCheckpoint)?;
        self.task_group_child(&group, &execution.targets)?;
        crate::autonomy::composition::scope_group_response(
            group.child_operation,
            group.child_request.id,
            response,
            Box::pin(self.resume_task_parent_frame(input, group.frame)),
        )
        .await
    }

    /// Restores only a parent's saved dispatch location under its retained owner; nested parents inherit existing response custody.
    pub(super) async fn resume_task_parent_frame(
        &self,
        input: crate::autonomy::AutonomyTurnInput,
        frame: crate::autonomy::DelegateFrame,
    ) -> Result<AgentResponse> {
        if self
            .autonomy_owner
            .read()
            .as_ref()
            .is_none_or(|owner| !Arc::ptr_eq(owner, &input.owner))
        {
            return Err(AgentError::Other("group resume owner mismatch".into()));
        }
        let identities = current_runtime_gate_identity_stack();
        if identities
            .iter()
            .any(|gate| Arc::ptr_eq(gate, &self.root_turn_gate))
        {
            return Err(AgentError::Other("reentrant group resume".into()));
        }
        let _gate = self.root_turn_gate.clone().lock_owned().await;
        input.owner.check()?;
        let mut ancestry = identities.to_vec();
        ancestry.push(self.root_turn_gate.clone());
        let ancestry: RootTurnGateIdentityStack = ancestry.into();
        let definition = self
            .state_machine
            .as_ref()
            .and_then(|machine| machine.current_definition());
        let run = scope_runtime_gate_identity_stack(
            &ancestry,
            crate::autonomy::scope_turn(
                input,
                Box::pin(async {
                    self.begin_root_turn();
                    let _cleanup = RootTurnCleanup::new(self);
                    self.root_user_message_committed
                        .store(frame.user_message_committed, Ordering::SeqCst);
                    self.update_active_turn_context(&frame.input, frame.input_context.clone());
                    *self.active_native_exchanges.write() = frame
                        .native_exchanges
                        .iter()
                        .map(|exchange| ActiveNativeExchange {
                            exchange_id: exchange.exchange_id.clone(),
                            call_ids: exchange.call_ids.clone(),
                        })
                        .collect();
                    self.validate_active_native_history(
                        &self.memory.get_messages(None).await?,
                        false,
                    )?;
                    crate::autonomy::composition::scope_resuming_delegate(
                        self.info.id.clone(),
                        Box::pin(async {
                            use crate::autonomy::composition::CompositionDispatch;
                            if frame.dispatch == CompositionDispatch::ToolBatch {
                                return Box::pin(self.resume_message_batch(frame.clone())).await;
                            }
                            let definition = definition
                                .ok_or(crate::autonomy::TaskRunStorageError::InvalidCheckpoint)?;
                            match frame.dispatch {
                                CompositionDispatch::ToolMessage
                                | CompositionDispatch::ToolBatch => {
                                    unreachable!("message frames resume separately")
                                }
                                CompositionDispatch::GroupChat => {
                                    Box::pin(self.handle_group_chat_state(
                                        &frame.input,
                                        definition.group_chat.as_ref().ok_or(
                                            crate::autonomy::TaskRunStorageError::InvalidCheckpoint,
                                        )?,
                                    ))
                                    .await
                                }
                                CompositionDispatch::Delegate => {
                                    Box::pin(self.handle_delegated_state(
                                        &frame.input,
                                        &frame.delegate_id,
                                        &definition,
                                    ))
                                    .await
                                }
                                CompositionDispatch::Concurrent => {
                                    Box::pin(self.handle_concurrent_state(
                                        &frame.input,
                                        definition.concurrent.as_ref().ok_or(
                                            crate::autonomy::TaskRunStorageError::InvalidCheckpoint,
                                        )?,
                                    ))
                                    .await
                                }
                                CompositionDispatch::Handoff => {
                                    Box::pin(self.handle_handoff_state(
                                        &frame.input,
                                        definition.handoff.as_ref().ok_or(
                                            crate::autonomy::TaskRunStorageError::InvalidCheckpoint,
                                        )?,
                                    ))
                                    .await
                                }
                                CompositionDispatch::Pipeline => {
                                    Box::pin(self.handle_pipeline_state(
                                        &frame.input,
                                        definition.pipeline.as_ref().ok_or(
                                            crate::autonomy::TaskRunStorageError::InvalidCheckpoint,
                                        )?,
                                    ))
                                    .await
                                }
                            }
                        }),
                    )
                    .await
                }),
            ),
        );
        let run = crate::autonomy::scope_child_requirement(frame.required, run);
        if let Some(actor) = frame.parent_actor.clone() {
            scope_actor_context(actor, run).await
        } else {
            run.await
        }
    }

    /// Cancels parked child native history without invoking tools; parent acknowledgement still owns final release.
    pub(crate) async fn cancel_task_group(
        &self,
        owner: &Arc<crate::autonomy::RunOwner>,
        group: &crate::autonomy::TaskGroupState,
        participants: &crate::autonomy::Participants,
        targets: &crate::autonomy::CompositionTargets,
    ) -> Result<Vec<(String, TaskRuntimeCheckpoint)>> {
        owner.check()?;
        if self
            .autonomy_owner
            .read()
            .as_ref()
            .is_none_or(|active| !Arc::ptr_eq(active, owner))
        {
            return Err(AgentError::Other(
                "group cancellation owner mismatch".into(),
            ));
        }
        let leaves = if group.parked.is_empty() {
            vec![crate::autonomy::composition::ParkedCompositionChild {
                operation: group.child_operation.clone(),
                runtime_id: group.child_runtime_id.clone(),
                request: group.child_request.clone(),
                batch: group.batch.clone(),
            }]
        } else {
            group.parked.clone()
        };
        let mut retired = Vec::new();
        for leaf in &leaves {
            if crate::autonomy::current_execution().is_some_and(|execution| {
                execution.acknowledged_snapshot().payload["children"]
                    .as_array()
                    .is_some_and(|children| {
                        children.iter().any(|child| {
                            child["child_id"] == leaf.operation && child["pending"].is_null()
                        })
                    })
            }) {
                continue;
            }
            let child = targets.resolve(&leaf.operation)?;
            if child.info.id != leaf.runtime_id {
                return Err(crate::autonomy::TaskRunStorageError::InvalidCheckpoint.into());
            }
            let child_owner = participants
                .owner_for(&child.root_turn_gate)
                .ok_or(crate::autonomy::TaskRunStorageError::InvalidCheckpoint)?;
            let runtime =
                Box::pin(child.cancel_task_batch(&child_owner, leaf.batch.clone())).await?;
            retired.push((leaf.operation.clone(), runtime));
        }
        for frame in group.frames.values().filter(|frame| {
            frame.runtime_id != self.info.id
                && frame.dispatch != crate::autonomy::composition::CompositionDispatch::ToolMessage
        }) {
            let dependency_parent = frame.parent_operation.as_ref().is_some_and(|operation| {
                group
                    .frame
                    .contains_operation(operation, &group.frames, &mut Vec::new())
            });
            if !dependency_parent
                && !leaves.iter().any(|leaf| {
                    frame.contains_operation(&leaf.operation, &group.frames, &mut Vec::new())
                })
            {
                continue;
            }
            let edge = (
                frame
                    .parent_operation
                    .clone()
                    .ok_or(crate::autonomy::TaskRunStorageError::InvalidCheckpoint)?,
                frame.runtime_id.clone(),
            );

            let parent = targets.resolve(&edge.0)?;
            if parent.info.id != edge.1 {
                return Err(crate::autonomy::TaskRunStorageError::InvalidCheckpoint.into());
            }
            let owner = participants
                .owner_for(&parent.root_turn_gate)
                .ok_or(crate::autonomy::TaskRunStorageError::InvalidCheckpoint)?;
            owner.check()?;
            let _gate = parent.root_turn_gate.lock().await;
            if parent
                .autonomy_owner
                .read()
                .as_ref()
                .is_none_or(|active| !Arc::ptr_eq(active, &owner))
            {
                return Err(AgentError::Other(
                    "nested cancellation owner changed".into(),
                ));
            }
            drop(_gate);
            let runtime =
                if frame.dispatch == crate::autonomy::composition::CompositionDispatch::ToolBatch {
                    Box::pin(parent.close_message_batch(&owner, frame, &group.frames)).await?
                } else {
                    TaskRuntimeCheckpoint::between_turns(parent.save_state_full().await?)?
                };
            retired.push((edge.0, runtime));
        }
        if group.frame.dispatch == crate::autonomy::composition::CompositionDispatch::ToolBatch {
            Box::pin(self.close_message_batch(owner, &group.frame, &group.frames)).await?;
        }
        Ok(retired)
    }

    /// Resumes a parked participant's committed batch rather than running its original input pipeline again.
    /// Enrollment and the retained owner protect child-local gates; unacknowledged outcomes retain recovery custody.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn resume_parked_task_child(
        &self,
        input: &str,
        actor: Option<crate::TurnActorContext>,
        execution: Arc<crate::autonomy::RunExecution>,
        operation: String,
        pending: crate::autonomy::TaskPendingRequest,
        batch: TaskBatchState,
        response: crate::autonomy::suspension::BatchResponse,
    ) -> Result<AgentResponse> {
        let owner = execution
            .participants
            .owner_for(&self.root_turn_gate)
            .ok_or_else(|| AgentError::Config("parked child has no retained owner".into()))?;
        owner.check()?;
        let actor_bound = Box::pin(execution.verify_child_actor(&operation, &actor)).await?;
        if actor
            .as_ref()
            .and_then(|actor| actor.effective_actor_id())
            .is_some_and(|actor| owner.actor_id.as_deref() != Some(actor))
            && !actor_bound
        {
            return Err(AgentError::Other(
                "parked child actor binding changed".into(),
            ));
        }
        if self
            .autonomy_owner
            .read()
            .as_ref()
            .is_none_or(|current| !Arc::ptr_eq(current, &owner))
        {
            return Err(AgentError::Other("parked child owner changed".into()));
        }
        let guard = execution
            .acquire_runtime_gate(self.root_turn_gate.clone())
            .await?;
        let mut lease = execution
            .enroll_child(owner.clone(), self.autonomy_owner.clone(), Some(&operation))
            .await?;
        drop(guard);
        let mut cleanup = crate::autonomy::OwnedTurnCleanup::new(owner.clone());
        let turn = crate::autonomy::AutonomyTurnInput {
            owner,
            objective: input.into(),
            controller_message: json!({"delegated_objective":input,"operation":operation})
                .to_string(),
            source: crate::autonomy::AutonomyTurnSource::ResumeAfterApproval,
        };
        let run = crate::autonomy::scope_child_operation(
            operation.clone(),
            Box::pin(self.resume_task_batch(turn, batch, &pending.id, response)),
        );
        let outcome = if let Some(actor) = actor {
            scope_actor_context(actor, run).await
        } else {
            run.await
        };
        if matches!(&outcome, Err(AgentError::TaskSuspended(_))) {
            let batch = execution
                .parked_batches
                .lock()
                .get(&self.info.id)
                .cloned()
                .ok_or(crate::autonomy::TaskRunStorageError::InvalidCheckpoint)?;
            let message_parent = execution
                .delegate_frames
                .lock()
                .get(&self.info.id)
                .is_some_and(|frame| {
                    frame.dispatch == crate::autonomy::composition::CompositionDispatch::ToolBatch
                });
            if message_parent {
                Box::pin(execution.checkpoint_child_composition_park(
                    &operation,
                    self.task_suspension_snapshot().await?,
                ))
                .await?;
            } else {
                execution
                    .checkpoint_child_park(
                        &operation,
                        self.task_suspension_snapshot().await?,
                        batch,
                    )
                    .await?;
            }
            lease.acknowledge_park();
        } else {
            let runtime = TaskRuntimeCheckpoint::between_turns(self.save_state_full().await?)?;
            execution
                .checkpoint_child(&operation, runtime, input, Some(&outcome))
                .await?;
            lease.acknowledge();
        }
        cleanup.finish();
        outcome
    }

    /// Reconciled cleanup retires the old owner's private continuations only after actual maintenance quiescence.
    pub(crate) async fn release_reconciled_autonomy_owner(
        &self,
        owner: &Arc<crate::autonomy::RunOwner>,
    ) -> Result<()> {
        owner.work.close();
        if owner.work.unsettled() {
            return Err(AgentError::Other(
                "recovery maintenance is not acknowledged quiescent".into(),
            ));
        }
        let _gate = self.root_turn_gate.lock().await;
        let mut current = self.autonomy_owner.write();
        if current
            .as_ref()
            .is_some_and(|active| !Arc::ptr_eq(active, owner))
        {
            return Err(AgentError::Other("recovery runtime owner mismatch".into()));
        }
        self.retire_personal_run(owner);
        self.retire_private_output(owner);
        *current = None;
        Ok(())
    }

    /// Checks an implementation-owned answer shape without invoking a host or admitting tool work.
    pub(crate) fn validate_task_question_answer(
        &self,
        call: &ToolCall,
        question: &Option<Value>,
        answer: &Value,
    ) -> Result<()> {
        let tool = self
            .tools
            .get(&call.name)
            .ok_or(crate::autonomy::TaskRunStorageError::InvalidCheckpoint)?;
        if tool.task_question(&call.arguments)? != *question {
            return Err(crate::autonomy::TaskRunStorageError::InvalidCheckpoint.into());
        }
        tool.task_question_result(&call.arguments, answer)?;
        Ok(())
    }

    /// Appends only the completed ordered prefix; later parallel results remain in the exact batch checkpoint.
    // Bound each newly committed slot once; native checkpoint comparisons must see the exact committed bytes.
    pub(super) async fn append_task_batch_prefix(
        &self,
        state: &mut TaskBatchState,
        all_calls: &mut Vec<ToolCall>,
    ) -> Result<()> {
        if state.location.is_some() || state.interaction.is_some() {
            while state.appended < state.calls.len() && state.results[state.appended].is_some() {
                state.appended += 1;
            }
            return Ok(());
        }
        let native = Self::is_native_tool_call_content(&state.content)?;
        while state.appended < state.calls.len() {
            let Some(result) = &state.results[state.appended] else {
                break;
            };
            let output = match result {
                Ok(output) => output.clone(),
                Err(error) => format!("Error: {error}"),
            };
            let call = &state.calls[state.appended];
            let bounded = self.bound_slot(state.calls.len(), call, &output)?;
            if bounded != output {
                state.results[state.appended] = Some(Ok(bounded.clone()));
            }
            let output = bounded;
            self.memory
                .add_message(Self::tool_result_message(call, &output, native)?)
                .await?;
            all_calls.push(call.clone());
            state.appended += 1;
        }
        Ok(())
    }

    /// Captures turn-local values before the caller unwinds its ordinary root bookkeeping.
    pub(super) async fn retain_task_loop(&self, mut state: TaskLoopState) -> Result<()> {
        state.native_exchanges = self.task_native_expectations();
        if let Some(finalization) = &mut state.deferred_final {
            finalization.finalize_on_resume = true;
        }
        let execution = crate::autonomy::current_execution()
            .ok_or_else(|| AgentError::Config("task loop has no owner".into()))?;
        let batch = {
            let mut batches = execution.parked_batches.lock();
            let batch = batches
                .get_mut(&self.info.id)
                .ok_or_else(|| AgentError::Config("task batch continuation missing".into()))?;
            if batch.interaction.is_none() {
                batch.loop_state = Some(state);
            }
            batch.validate()?;
            batch.clone()
        };
        Box::pin(execution.retain_message_batch(&self.info.id, batch)).await
    }

    /// Captures all current-root signed exchange expectations, including earlier completed batches in this turn.
    pub(super) fn task_native_expectations(&self) -> Vec<crate::autonomy::TaskNativeExchange> {
        self.active_native_exchanges
            .read()
            .iter()
            .map(|exchange| crate::autonomy::TaskNativeExchange {
                exchange_id: exchange.exchange_id.clone(),
                call_ids: exchange.call_ids.clone(),
            })
            .collect()
    }

    /// Recheck the original human-response clock across claim, consumption and final application waits.
    pub(super) fn task_response_expired(&self, batch: &TaskBatchState) -> bool {
        batch.approvals.first().is_some_and(|approval| {
            approval
                .expires_at
                .is_some_and(|expiry| crate::autonomy::approval_clock::utc_now() >= expiry)
                || crate::autonomy::current_execution().is_some_and(|execution| {
                    execution
                        .approval_deadlines
                        .lock()
                        .get(&approval.request_id)
                        .is_some_and(|expiry| crate::autonomy::approval_clock::now() >= *expiry)
                })
        })
    }

    /// Frozen controller review proposals retain control/reset identity independently of their run and state generation.
    pub(crate) fn task_review_binding(&self) -> (u64, u64) {
        (
            self.runtime_control.version.load(Ordering::SeqCst),
            self.disambiguation_epoch.load(Ordering::SeqCst),
        )
    }

    /// Controller reviews use the configured human-decision timeout without inventing a deadline when HITL is absent.
    pub(crate) fn task_review_timeout(&self) -> Option<std::time::Duration> {
        self.hitl_engine
            .as_ref()
            .map(|hitl| std::time::Duration::from_secs(hitl.config().default_timeout_seconds))
    }

    /// Only configured gates can grant timeout consent. A mandatory check can fail or reject, never auto-approve.
    pub(crate) fn task_approval_timeout_result(
        &self,
        gate: Option<crate::autonomy::suspension::ToolGate>,
    ) -> Result<ApprovalResult> {
        match self
            .hitl_engine
            .as_ref()
            .map(|engine| &engine.config().on_timeout)
        {
            Some(TimeoutAction::Approve)
                if gate != Some(crate::autonomy::suspension::ToolGate::Mandatory) =>
            {
                Ok(ApprovalResult::Approved)
            }
            Some(TimeoutAction::Error) => Err(AgentError::HITLTimeout),
            _ => Ok(ApprovalResult::Rejected {
                reason: Some("Timeout".into()),
            }),
        }
    }

    /// An incomplete native exchange is legal only with an exact suspended cursor, never BetweenTurns.
    pub(crate) async fn task_suspension_snapshot(&self) -> Result<TaskRuntimeCheckpoint> {
        let snapshot = self.save_state_full().await?;
        let inspection = inspect_native_history(&snapshot.memory.messages)
            .map_err(|error| AgentError::LLM(error.to_string()))?;
        Ok(TaskRuntimeCheckpoint {
            native_exchanges: inspection
                .exchanges()
                .iter()
                .map(|exchange| crate::autonomy::TaskNativeExchange {
                    exchange_id: exchange.state().exchange_id().into(),
                    call_ids: exchange.call_ids().to_vec(),
                })
                .collect(),
            snapshot,
            continuation: TaskContinuation::BetweenTurns,
        })
    }

    /// Completes cancelled native result history without polling any pending implementation or provider.
    pub(crate) async fn cancel_task_batch(
        &self,
        owner: &Arc<crate::autonomy::RunOwner>,
        mut batch: TaskBatchState,
    ) -> Result<TaskRuntimeCheckpoint> {
        let _gate = self.root_turn_gate.lock().await;
        if self
            .autonomy_owner
            .read()
            .as_ref()
            .is_none_or(|active| !Arc::ptr_eq(active, owner))
        {
            return Err(AgentError::Other("task cancellation owner mismatch".into()));
        }
        owner.check()?;
        let input = crate::autonomy::AutonomyTurnInput {
            owner: owner.clone(),
            objective: String::new(),
            controller_message: String::new(),
            source: crate::autonomy::AutonomyTurnSource::ResumeAfterApproval,
        };
        crate::autonomy::scope_turn(input, async {
            if let Some(interaction) = &batch.interaction {
                self.clear_task_interaction(interaction).await?;
            }
            if let Some(location) = &mut batch.location {
                self.retire_location_observations(location);
            }
            for result in &mut batch.results {
                if result.is_none() {
                    *result = Some(Err("task cancelled before invocation".into()));
                }
            }
            let mut calls = Vec::new();
            self.append_task_batch_prefix(&mut batch, &mut calls)
                .await?;
            self.end_root_turn();
            TaskRuntimeCheckpoint::between_turns(self.save_state_full().await?)
        })
        .await
    }

    /// Resumes one bound interaction under a fresh gate; timeout closes history without polling pending work.
    /// Persisted call IDs and answers never bypass current shared authorization.
    /// A resumed reader inherits the original batch size and live authorization, never the journal's masked arguments.
    pub(crate) async fn resume_task_batch(
        &self,
        input: crate::autonomy::AutonomyTurnInput,
        mut batch: TaskBatchState,
        request_id: &str,
        result: crate::autonomy::suspension::BatchResponse,
    ) -> Result<AgentResponse> {
        batch.validate()?;
        if let Some(state) = &batch.loop_state {
            self.checked_task_loop_policy(state)?;
        }
        if let Some(location) = &batch.location {
            let actions = match location {
                crate::autonomy::location::TaskLocation::Actions(actions) => Some(actions.as_ref()),
                crate::autonomy::location::TaskLocation::Skill(skill) => skill.actions.as_deref(),
                crate::autonomy::location::TaskLocation::Observation(_) => None,
            };
            if let Some(actions) = actions {
                self.validate_task_return_policy(&actions.return_to)?;
            }
        }
        if batch.interaction.is_some() {
            return self
                .resume_task_interaction_batch(input, batch, result)
                .await;
        }
        if batch.location.is_some() {
            return self
                .resume_task_location_batch(input, batch, request_id, result)
                .await;
        }
        let mut approval = batch
            .approvals
            .iter()
            .find(|approval| approval.request_id == request_id)
            .cloned()
            .ok_or(crate::autonomy::TaskRunStorageError::InvalidCheckpoint)?;
        let active = self.autonomy_owner.read().clone();
        if active
            .as_ref()
            .is_none_or(|owner| !Arc::ptr_eq(owner, &input.owner))
        {
            return Err(AgentError::Other("task resume owner mismatch".into()));
        }
        let _gate = self.root_turn_gate.clone().lock_owned().await;
        input.owner.check()?;
        let mut identities = current_runtime_gate_identity_stack().to_vec();
        if identities
            .iter()
            .any(|gate| Arc::ptr_eq(gate, &self.root_turn_gate))
        {
            return Err(AgentError::Other("reentrant task resume".into()));
        }
        identities.push(self.root_turn_gate.clone());
        let identities: RootTurnGateIdentityStack = identities.into();
        scope_runtime_gate_identity_stack(
            &identities,
            crate::autonomy::scope_turn(
                input,
                Box::pin(async {
                    self.begin_root_turn();
                    let _cleanup = RootTurnCleanup::new(self);
                    self.root_user_message_committed
                        .store(true, Ordering::SeqCst);
                    self.remember_active_native_exchange(&batch.content)?;
                    let mut state = batch
                        .loop_state
                        .take()
                        .ok_or(crate::autonomy::TaskRunStorageError::InvalidCheckpoint)?;
                    *self.active_native_exchanges.write() = state
                        .native_exchanges
                        .iter()
                        .map(|exchange| ActiveNativeExchange {
                            exchange_id: exchange.exchange_id.clone(),
                            call_ids: exchange.call_ids.clone(),
                        })
                        .collect();
                    self.remember_active_native_exchange(&batch.content)?;
                    let history = self.memory.get_messages(None).await?;
                    self.check_output_replay(&history)?;
                    self.validate_active_native_history(&history, false)?;
                    let index = batch
                        .calls
                        .iter()
                        .position(|call| call.id == approval.call_id)
                        .ok_or(crate::autonomy::TaskRunStorageError::InvalidCheckpoint)?;
                    let private = self.reopen_output_slot(&mut batch, index, &mut approval)?;
                    let call = private.as_ref().unwrap_or(&batch.calls[index]);
                    // A configured timeout disposition cannot consent to private disclosure.
                    let result = if private.is_some()
                        && crate::autonomy::suspension::timeout_approved(request_id)
                    {
                        crate::autonomy::suspension::BatchResponse::Approval(
                            ApprovalResult::Rejected { reason: None },
                        )
                    } else {
                        result
                    };
                    let question_timed_out = matches!(
                        result,
                        crate::autonomy::suspension::BatchResponse::QuestionTimeout
                    );
                    batch.rejected |= question_timed_out;
                    if let crate::autonomy::suspension::BatchResponse::Approval(result) = &result {
                        batch.rejected |= matches!(result, ApprovalResult::Rejected { .. });
                        batch
                            .authorized
                            .push(crate::autonomy::suspension::BatchAuthorization {
                                gate: approval.gate,
                                request_id: approval.request_id.clone(),
                                call_id: approval.call_id.clone(),
                                trigger: approval.trigger,
                                context: approval.context.clone(),
                                result: result.clone(),
                            });
                    }
                    let invocation = crate::autonomy::suspension::scope_resumed_executor(
                        batch
                            .executor_cursors
                            .iter()
                            .filter(|cursor| cursor.request.call_id == approval.call_id)
                            .cloned()
                            .collect(),
                        crate::autonomy::suspension::scope_resumed_approval(
                            batch
                                .authorized
                                .iter()
                                .filter(|receipt| receipt.call_id == approval.call_id)
                                .cloned()
                                .collect(),
                            crate::autonomy::scope_task_batch(self.in_output_slot(
                                batch.calls.len(),
                                index,
                                call,
                                self.execute_tool_smart(call),
                            )),
                        ),
                    );
                    let output = match result {
                        crate::autonomy::suspension::BatchResponse::QuestionTimeout => {
                            drop(invocation);
                            Err(AgentError::HITLTimeout)
                        }
                        crate::autonomy::suspension::BatchResponse::Approval(_)
                        | crate::autonomy::suspension::BatchResponse::Capacity => invocation.await,
                        crate::autonomy::suspension::BatchResponse::UserAnswer(answer) => {
                            crate::autonomy::suspension::scope_resumed_question(
                                approval.request_id.clone(),
                                approval.call_id.clone(),
                                approval.context.clone(),
                                answer,
                                invocation,
                            )
                            .await
                        }
                    };
                    match output {
                        Err(AgentError::TaskSuspended(id)) => {
                            batch
                                .approvals
                                .retain(|pending| pending.call_id != approval.call_id);
                            let mut replacements = crate::autonomy::current_execution()
                                .unwrap()
                                .take_parked_approvals(&self.info.id);
                            replacements.append(&mut batch.approvals);
                            batch.approvals = replacements;
                            let execution = crate::autonomy::current_execution().unwrap();
                            if let Some(cursor) = execution
                                .parked_executor_cursors
                                .lock()
                                .remove(&(self.info.id.clone(), approval.call_id.clone()))
                            {
                                batch
                                    .executor_cursors
                                    .retain(|old| old.request.call_id != cursor.request.call_id);
                                batch.executor_cursors.push(cursor);
                            }
                            if let Some(call) = &private {
                                self.park_output_slot(&mut batch, call)?;
                            }
                            batch.loop_state = Some(state);
                            let execution = crate::autonomy::current_execution().unwrap();
                            Box::pin(execution.retain_message_batch(&self.info.id, batch.clone()))
                                .await?;
                            execution.retain_batch(&self.info.id, batch);
                            return Err(AgentError::TaskSuspended(id));
                        }
                        output => {
                            if private.is_some() {
                                batch.authorized.retain(|a| a.call_id != approval.call_id);
                            }
                            if matches!(&output, Err(AgentError::HITLRejected(_))) {
                                batch.rejected = true;
                            }
                            batch
                                .executor_cursors
                                .retain(|cursor| cursor.request.call_id != approval.call_id);
                            batch.results[index] = Some(output.map_err(|error| error.to_string()))
                        }
                    }
                    batch
                        .approvals
                        .retain(|approval| approval.request_id != request_id);
                    if batch.rejected {
                        for result in &mut batch.results {
                            if result.is_none() {
                                *result = Some(Err("cancelled after approval rejection".into()));
                            }
                        }
                        batch.executor_cursors.clear();
                        let retired: Vec<_> = batch
                            .approvals
                            .drain(..)
                            .map(|pending| pending.request_id)
                            .collect();
                        crate::autonomy::current_execution()
                            .unwrap()
                            .update(|payload| {
                                for id in retired {
                                    if !payload.consumed_request_ids.contains(&id) {
                                        payload.consumed_request_ids.push(id);
                                    }
                                }
                                Ok(())
                            })
                            .await?;
                    }
                    self.append_task_batch_prefix(&mut batch, &mut state.all_tool_calls)
                        .await?;
                    if let Some(next) = batch.approvals.first() {
                        let id = next.request_id.clone();
                        batch.loop_state = Some(state);
                        let execution = crate::autonomy::current_execution().unwrap();
                        Box::pin(execution.retain_message_batch(&self.info.id, batch.clone()))
                            .await?;
                        execution.retain_batch(&self.info.id, batch);
                        return Err(AgentError::TaskSuspended(id));
                    }
                    if batch.appended != batch.calls.len() {
                        return Err(AgentError::Config(
                            "task batch has unbound pending work".into(),
                        ));
                    }
                    // Complete native history and retire this batch before another provider call can create a new batch.
                    self.acknowledge_completed_task_batch().await?;
                    if batch.rejected {
                        crate::autonomy::current_execution()
                            .unwrap()
                            .stop(if question_timed_out {
                                "question_timeout"
                            } else {
                                "approval_rejected"
                            });
                        let response = AgentResponse {
                            content: if question_timed_out {
                                "Question expired without an answer"
                            } else {
                                "Operation cancelled by the approver"
                            }
                            .into(),
                            metadata: None,
                            tool_calls: Some(state.all_tool_calls),
                        };
                        self.memory
                            .add_message(ChatMessage::assistant(&response.content))
                            .await?;
                        self.finish_turn_if_root(&response).await?;
                        return Ok(response);
                    }
                    self.run_committed_task_loop(state).await
                }),
            ),
        )
        .await
    }

    /// A completed batch is acknowledged before model continuation so a later pause cannot replace an active cursor.
    pub(super) async fn acknowledge_completed_task_batch(&self) -> Result<()> {
        let execution = crate::autonomy::current_execution()
            .ok_or_else(|| AgentError::Config("completed batch has no owner".into()))?;
        let runtime = TaskRuntimeCheckpoint::between_turns(self.save_state_full().await?)?;
        let child_operation = crate::autonomy::current_child_operation();
        execution
            .update(|payload| {
                if let Some(operation) = &child_operation {
                    let child = payload
                        .children
                        .iter_mut()
                        .find(|child| child.child_id == *operation)
                        .ok_or(crate::autonomy::TaskRunStorageError::InvalidCheckpoint)?;
                    if let Some(pending) = child.pending.take() {
                        payload.consumed_request_ids.push(pending.id);
                    }
                    child.runtime = runtime;
                } else {
                    if let Some(pending) = payload.pending.take() {
                        payload.consumed_request_ids.push(pending.id);
                    }
                    payload.runtime = runtime;
                    payload.pause_reason = None;
                }
                Ok(())
            })
            .await?;
        Ok(())
    }

    /// A provider-capacity wait resumes the existing model loop instead of rerouting input or resetting its iteration and call history.
    pub(crate) fn resume_capacity_model(
        &self,
        state: Box<TaskLoopState>,
    ) -> Pin<Box<dyn Future<Output = Result<AgentResponse>> + Send + '_>> {
        Box::pin(async move {
            self.begin_root_turn();
            let _cleanup = RootTurnCleanup::new(self);
            self.root_user_message_committed
                .store(true, Ordering::SeqCst);
            *self.active_native_exchanges.write() = state
                .native_exchanges
                .iter()
                .map(|exchange| ActiveNativeExchange {
                    exchange_id: exchange.exchange_id.clone(),
                    call_ids: exchange.call_ids.clone(),
                })
                .collect();
            self.validate_active_native_history(&self.memory.get_messages(None).await?, false)?;
            Box::pin(self.run_committed_task_loop(*state)).await
        })
    }

    // A retained cursor must match the live prepared policy and feedback-hook position before any pending work can execute.
    pub(crate) fn checked_task_loop_policy(
        &self,
        state: &TaskLoopState,
    ) -> Result<crate::spec::TaskIterationPolicy> {
        state.validate_policy_shape()?;
        if (state.prepared_prefix.is_some() && self.request_compaction.is_none())
            || (state.prepared_instructions.is_some()
                && !self.context_manager.has_instruction_sources())
        {
            return Err(crate::autonomy::TaskRunStorageError::InvalidCheckpoint.into());
        }
        match (state.version, state.task_iteration_policy.as_ref()) {
            (1, None)
                if self.task_iteration_policy == crate::spec::TaskIterationPolicy::configured() =>
            {
                Ok(crate::spec::TaskIterationPolicy::configured())
            }
            (2, Some(policy)) if policy == &self.task_iteration_policy => Ok(policy.clone()),
            _ => Err(AgentError::Config(
                "task model loop policy or version changed".into(),
            )),
        }
    }

    // Nested state/skill locations retain the same loop binding as direct model batches.
    pub(super) fn validate_task_return_policy(
        &self,
        position: &crate::autonomy::location::TaskStateReturn,
    ) -> Result<()> {
        use crate::autonomy::location::TaskStateReturn;
        match position {
            TaskStateReturn::BeforeCalls { saved } => {
                if saved.state.feedback_hook_completed
                    || saved.state.prepared_prefix.is_some()
                    || saved.state.prepared_instructions.is_some()
                {
                    return Err(crate::autonomy::TaskRunStorageError::InvalidCheckpoint.into());
                }
                self.checked_task_loop_policy(&saved.state)?;
            }
            TaskStateReturn::ModelContinue { state } => {
                if state.feedback_hook_completed
                    || state.prepared_prefix.is_some()
                    || state.prepared_instructions.is_some()
                {
                    return Err(crate::autonomy::TaskRunStorageError::InvalidCheckpoint.into());
                }
                self.checked_task_loop_policy(state)?;
            }
            TaskStateReturn::ModelFinish { state } => {
                let expected = state
                    .task_iteration_policy
                    .as_ref()
                    .cloned()
                    .unwrap_or_else(crate::spec::TaskIterationPolicy::configured);
                if expected != self.task_iteration_policy {
                    return Err(AgentError::Config(
                        "task finalization policy changed".into(),
                    ));
                }
            }
            _ => {}
        }
        Ok(())
    }

    // Finish prompt preparation and provider polling before entering a nested tool or child runtime.
    // Return the successful protocol with the response so recovery cannot change the effective tool grant.
    async fn complete_task_iteration(
        &self,
        state: &mut TaskLoopState,
        llm: &Arc<dyn LLMProvider>,
    ) -> Result<(LLMResponse, MainToolProtocol)> {
        let mut protocol = self.main_tool_protocol(llm.as_ref(), false).await?;
        let instructions = match state.prepared_instructions.take() {
            Some(snapshot) => Some(snapshot),
            None => self.load_work_instructions().await?,
        };
        let mut messages = self
            .build_messages_with_instructions(
                true,
                None,
                protocol.uses_legacy_tool_prompt(),
                state.iterations == 1,
                instructions.as_deref(),
                Some((llm, &protocol)),
            )
            .await?;
        if let Some(execution) = crate::autonomy::current_execution()
            && execution.is_coordinator(&self.info.id)
            && crate::autonomy::current_child_operation().is_none()
        {
            // A capacity pause must retain the prepared projection, including an empty one, before any completed hook.
            let mut pending = state.clone();
            pending.iterations = pending
                .iterations
                .checked_sub(1)
                .ok_or_else(|| AgentError::Config("model iteration underflow".into()))?;
            pending.prepared_instructions = instructions.clone();
            *execution.capacity_model.lock() = Some(Box::new(pending));
        }
        // Compaction is admitted only after the start hook for this exact position. Resume its preparation,
        // not the callback. The provider boundary still checks the selected history and current limit.
        let resumed_compaction = state.prepared_prefix.is_some();
        if let Some(prefix) = state.prepared_prefix.take() {
            *messages.prepared.get_mut() = Some(*prefix);
        }
        self.inject_reasoning_prompt(&mut messages, &state.reasoning_mode, state.iterations == 1);
        let feedback_guard = if state.iterations == 1 {
            self.task_validation_feedback_guard(messages.working.as_ref())?
        } else {
            None
        };
        let hook_completed = std::mem::take(&mut state.feedback_hook_completed);
        if hook_completed && feedback_guard.is_none() {
            return Err(AgentError::Config(
                "feedback hook cursor lacks its live feedback".into(),
            ));
        }
        let start = Instant::now();
        let response = if let Some(guard) = feedback_guard {
            // Preserve the live freshness witness through hooks and the managed first poll; never retry or fall back with this disclosure.
            ai_agents_llm::scope_invocation_evidence(vec![guard.clone()], async {
                if !hook_completed {
                    self.hooks.on_llm_start(&messages).await;
                    if let Some(execution) = crate::autonomy::current_execution()
                        && execution.is_coordinator(&self.info.id)
                        && crate::autonomy::current_child_operation().is_none()
                    {
                        // Retain the completed callback before rechecking proof; a simultaneous capacity stop must not replay its effects.
                        let mut pending = state.clone();
                        pending.iterations =
                            pending.iterations.checked_sub(1).ok_or_else(|| {
                                AgentError::Config("feedback hook iteration underflow".into())
                            })?;
                        pending.feedback_hook_completed = true;
                        pending.prepared_instructions = instructions.clone();
                        *execution.capacity_model.lock() = Some(Box::new(pending));
                    }
                    guard.validate()?;
                }
                self.complete_main_llm_once(llm.clone(), &messages, &protocol)
                    .await
            })
            .await?
        } else {
            if !resumed_compaction {
                self.hooks.on_llm_start(&messages).await;
            }
            self.complete_main_llm_with_recovery(llm.clone(), &messages, &mut protocol)
                .await?
        };
        self.publish_model_completion(&response, start.elapsed().as_millis() as u64, &protocol)
            .await;
        Ok((response, protocol))
    }

    /// Runs initial or resumed committed model work from exact iteration, reasoning and native history state.
    /// The caller owns user commit; reflection retains this loop's provider and suspension never resets accumulated calls.
    /// Ordinary chat retains numeric defaults, while task loops enforce only source-proven or explicitly configured limits.
    /// Legacy cursors without provenance remain finite, and a new cursor cannot resume under a different prepared policy.
    /// A completed feedback hook survives provider-capacity pauses without replaying its effects or advancing the provider iteration.
    /// Keep the model preparation frame off the stack while child tools run under the selected protocol.
    pub(super) async fn run_committed_task_loop(
        &self,
        mut state: TaskLoopState,
    ) -> Result<AgentResponse> {
        let task_policy = if crate::autonomy::current_execution().is_some() {
            Some(self.checked_task_loop_policy(&state)?)
        } else {
            None
        };
        let llm = self.get_state_llm()?;
        loop {
            let max = if let Some(policy) = &task_policy {
                let root = policy.root_configured().then_some(self.max_iterations);
                let state_reasoning = self.state_machine.as_ref().and_then(|machine| {
                    machine
                        .current_definition()
                        .and_then(|definition| definition.reasoning.map(|_| machine.current()))
                });
                let reasoning = (state.reasoning_mode != ReasoningMode::None
                    && policy
                        .limit_for_state(state_reasoning.as_deref(), state_reasoning.is_some()))
                .then(|| self.get_effective_reasoning_config().max_iterations);
                match (root, reasoning) {
                    (Some(root), Some(reasoning)) => Some(root.min(reasoning)),
                    (root, reasoning) => root.or(reasoning),
                }
            } else {
                Some(if state.reasoning_mode != ReasoningMode::None {
                    self.max_iterations
                        .min(self.get_effective_reasoning_config().max_iterations)
                } else {
                    self.max_iterations
                })
            };
            if let Some(max) = max
                && state.iterations >= max
            {
                let error = AgentError::Other(format!("Max iterations ({max}) exceeded"));
                self.hooks.on_error(&error).await;
                error!(iterations = state.iterations, "Max iterations exceeded");
                return Err(error);
            }
            if let Some(execution) = crate::autonomy::current_execution()
                && execution.is_coordinator(&self.info.id)
                && crate::autonomy::current_child_operation().is_none()
            {
                // Save the next provider position before its attempt; a resource wait cannot reset the per-turn iteration allowance.
                state.native_exchanges = self.task_native_expectations();
                *execution.capacity_model.lock() = Some(Box::new(state.clone()));
            }
            state.iterations = state.iterations.checked_add(1).ok_or_else(|| {
                AgentError::Config("model loop iteration counter overflow".into())
            })?;
            *self.iteration_count.write() = state.iterations;
            let (response, protocol) =
                Box::pin(self.complete_task_iteration(&mut state, &llm)).await?;
            let content = response.content.trim();
            if let Some(calls) = self.parse_main_tool_calls(content, &protocol)? {
                let position = crate::autonomy::location::TaskStateReturn::BeforeCalls {
                    saved: Box::new(crate::autonomy::interaction::TaskModelCalls {
                        state: Box::new(state.clone()),
                        content: content.into(),
                        calls: calls.clone(),
                    }),
                };
                match crate::autonomy::location::scope_state_return(
                    position,
                    Box::pin(self.handle_tool_calls(
                        &state.processed_input,
                        content,
                        calls,
                        &mut state.all_tool_calls,
                        None,
                    )),
                )
                .await
                {
                    Err(AgentError::TaskSuspended(id)) => {
                        Box::pin(self.retain_task_loop(state)).await?;
                        return Err(AgentError::TaskSuspended(id));
                    }
                    Err(error) => return Err(error),
                    Ok(ToolCallOutcome::Continue | ToolCallOutcome::TransitionFired) => continue,
                    Ok(ToolCallOutcome::Rejected(response)) => {
                        if state
                            .deferred_final
                            .as_ref()
                            .is_none_or(|finalization| finalization.finalize_on_resume)
                        {
                            self.finish_turn_if_root(&response).await?;
                        }
                        return Ok(response);
                    }
                }
            }
            if let Some(finalization) = state.deferred_final.take() {
                self.memory
                    .add_message(ChatMessage::assistant(content))
                    .await?;
                self.check_memory_compression().await?;
                let mut response = self.build_agent_response(AgentResponseParts {
                    content: content.into(),
                    all_tool_calls: state.all_tool_calls,
                    reasoning_mode: finalization.reasoning_mode,
                    auto_detected: finalization.auto_detected,
                    iterations: finalization.iterations,
                    thinking: finalization.thinking,
                    reflection_metadata: finalization.reflection_metadata,
                });
                if let Some(metadata) = finalization.response_metadata {
                    response
                        .metadata
                        .get_or_insert_with(HashMap::new)
                        .extend(metadata);
                }
                if finalization.finalize_on_resume {
                    self.finish_turn_if_root(&response).await?;
                }
                return Ok(response);
            }
            let (thinking, answer) = self.extract_thinking(content);
            if thinking.is_some() {
                state.thinking_content = thinking;
            }
            return Box::pin(self.finish_text_response_from_model(
                CommittedTextResponse {
                    processed_input: &state.processed_input,
                    input_context: &state.input_context,
                    answer,
                    reasoning_mode: state.reasoning_mode,
                    auto_detected: state.auto_detected,
                    iterations: state.iterations,
                    thinking_content: state.thinking_content,
                    all_tool_calls: state.all_tool_calls,
                },
                llm.clone(),
            ))
            .await;
        }
    }
}
