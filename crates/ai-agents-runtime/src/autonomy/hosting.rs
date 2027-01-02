//! Host-facing projections and cancellation reuse conditional ownership; display values never become execution permits.

use super::*;
use crate::autonomy::controller::{ControllerProposal, ControllerReview};
use crate::autonomy::events::{safe_text, safe_value};
use crate::autonomy::suspension::BatchApproval;
use serde::Serialize;
use serde_json::Value;

#[cfg(test)]
#[path = "hosting_control_tests.rs"]
mod tests;

/// Maximum serialized read-only display snapshot, independent of exact checkpoint and event-envelope limits.
pub const MAX_TASK_DISPLAY_BYTES: usize = 16_384;

/// Cancellation acknowledgement means actual retained cleanup returned successfully, not just that a flag was stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CancellationDisposition {
    Requested,
    Acknowledged,
    AlreadyTerminal,
}

/// A scoped cancellation receipt; terminal metadata alone never certifies live cleanup, rollback or exactly-once effects.
#[derive(Debug, Clone, Serialize)]
pub struct CancellationOutcome {
    pub disposition: CancellationDisposition,
    pub run: TaskRunSummary,
    /// None means a store-only caller cannot observe the live owner's process.
    pub locally_retained: Option<bool>,
}

impl CancellationOutcome {
    /// Records an exact-revision request without constructing providers, adopting owners or executing a pending continuation.
    /// A remote request always remains Requested; errors can be ambiguous and callers must inspect rather than blindly retry.
    pub async fn request(store: &dyn TaskRunStore, run_id: &str, revision: u64) -> Result<Self> {
        let snapshot = store
            .load(run_id)
            .await?
            .ok_or(TaskRunStorageError::NotFound)?;
        if snapshot.revision != revision {
            return Err(TaskRunStorageError::Conflict.into());
        }
        if snapshot.status.is_terminal() {
            return Ok(Self {
                disposition: CancellationDisposition::AlreadyTerminal,
                run: snapshot.summary(),
                locally_retained: None,
            });
        }
        if snapshot.cancel_requested {
            return Ok(Self {
                disposition: CancellationDisposition::Requested,
                run: snapshot.summary(),
                locally_retained: None,
            });
        }
        let mutation = TaskRunMutation::RequestCancel {
            expected_revision: revision,
        };
        let saved = store.mutate(run_id, &mutation).await?;
        super::super::store::verify_checkpoint_receipt(&snapshot, &mutation, &saved)?;
        Ok(Self {
            disposition: CancellationDisposition::Requested,
            run: saved.summary(),
            locally_retained: None,
        })
    }
}

/// Bounded default-redacted snapshot of acknowledged facts, not an event replay, fresh completion proof or control authority.
/// Optional observations remain unavailable when no acknowledged source exists; clocks are stored facts rather than a UI timer.
#[derive(Debug, Clone, Serialize)]
pub struct TaskRunDisplay {
    pub summary: TaskRunSummary,
    /// Local runtime custody is separate from the stored owner token and is not global quiescence evidence.
    /// Store-only reads have no attached runtime and report false without certifying the remote owner's cleanup.
    pub locally_retained: bool,
    pub objective: Value,
    pub profile: Option<Value>,
    pub stage: Option<Value>,
    pub pause_reason: Option<Value>,
    pub stop_reason: Option<Value>,
    pub pending_kind: Option<TaskPendingKind>,
    pub counters: TaskCounters,
    pub limits: TaskRunLimits,
    pub clocks: TaskClocks,
    pub todos: Value,
    pub progress: Value,
    pub last_gate: Option<GateOutcome>,
    pub last_gate_cycle: Option<u64>,
    pub last_gate_objective_revision: Option<u64>,
    pub artifacts: Option<Value>,
    /// None means there is no local retained review from which to establish this fact.
    pub restoration_review_required: Option<bool>,
}

impl TaskRunDisplay {
    /// Reads a safe snapshot using only an authorized scoped store, without constructing providers, claiming owners or consuming responses.
    /// False local retention means this store-only view has no attached runtime; remote custody and nonterminal restoration review remain unknown.
    pub async fn read(store: &dyn TaskRunStore, run_id: &str) -> Result<Self> {
        let snapshot = store
            .load(run_id)
            .await?
            .ok_or(TaskRunStorageError::NotFound)?;
        let payload: TaskCheckpointPayload = serde_json::from_value(snapshot.payload.clone())?;
        // The store owns agent/actor/configuration admission; the shared projector additionally requires structurally valid checkpoint data.
        payload.validate(&snapshot, &payload.config_identity)?;
        let review = snapshot.status.is_terminal().then_some(false);
        Self::project(&snapshot, &payload, false, review)
    }

    // Both local and store-only observation use the same bounded redaction; only a retained controller may supply local custody/review facts.
    fn project(
        snapshot: &TaskRunSnapshot,
        payload: &TaskCheckpointPayload,
        locally_retained: bool,
        restoration_review_required: Option<bool>,
    ) -> Result<Self> {
        let latest = payload
            .evidence
            .records
            .iter()
            .rev()
            .find(|r| r.origin == "controller");
        let last_gate = latest
            .and_then(|r| r.data.get("gate"))
            .map(|v| serde_json::from_value(v.clone()))
            .transpose()?;
        // Historical controller evidence is display data, not an executable cursor or a fresh completion permit.
        let evidence: Option<EvaluationEvidence> = payload
            .adapters
            .iter()
            .find(|adapter| adapter.id == "runtime.controller")
            .and_then(|adapter| adapter.state.get("evidence"))
            .map(|value| serde_json::from_value(value.clone()))
            .transpose()?;
        let artifacts = evidence
            .as_ref()
            .filter(|state| !state.artifacts.is_empty())
            .map(|state| {
                let observations: Vec<_> = state
                    .artifacts
                    .iter()
                    .map(|a| json!({"path":a.value.path,"exists":a.value.exists}))
                    .collect();
                safe_value(&json!(observations))
            });
        let view = Self {
            summary: snapshot.summary(),
            locally_retained,
            objective: safe_text(&payload.objective),
            profile: payload.profile.as_deref().map(safe_text),
            stage: payload.stage.as_deref().map(safe_text),
            pause_reason: payload.pause_reason.as_deref().map(safe_text),
            stop_reason: payload.stop_reason.as_deref().map(safe_text),
            pending_kind: payload.pending.as_ref().map(|p| p.kind),
            counters: payload.counters.clone(),
            limits: payload.limits.clone(),
            clocks: payload.clocks.clone(),
            todos: safe_value(&serde_json::to_value(
                payload.todos.as_ref().map(|t| &t.items),
            )?),
            progress: safe_value(
                &json!({"observations":payload.progress.observation_sequence,
                "cycles_without_progress":payload.progress.cycles_without_progress,"replans":payload.progress.replans,
                "high_water_marks":payload.progress.high_water_marks}),
            ),
            last_gate,
            last_gate_cycle: latest.and_then(|r| r.data["scope"]["cycle"].as_u64()),
            last_gate_objective_revision: latest
                .and_then(|r| r.data["scope"]["objective_revision"].as_u64()),
            artifacts,
            restoration_review_required,
        };
        if serde_json::to_vec(&view)?.len() > MAX_TASK_DISPLAY_BYTES {
            return Err(AgentError::Config(
                "task display exceeds the bounded snapshot limit".into(),
            ));
        }
        Ok(view)
    }
}

/// Exact assertion-time observations from one acknowledged revision, not a fresh completion permit or a recovery cursor.
/// This trusted-host type is deliberately not serializable; consumers must export a separate redacted projection.
#[derive(Clone)]
pub struct TaskRunInspection {
    pub run: TaskRun,
    pub scope: Option<EvaluationScope>,
    pub evidence: EvaluationEvidence,
    pub locally_retained: bool,
}

impl std::fmt::Debug for TaskRunInspection {
    // Domain keys, metrics and responses are assertion-only data, including in error diagnostics.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TaskRunInspection")
            .field("revision", &self.run.revision)
            .field("status", &self.run.status)
            .finish_non_exhaustive()
    }
}

/// Bounded human-readable facts for an authenticated local UI, never an export or execution permit.
/// Lines are informational and must not be parsed back into controls; exact checkpoints and results remain unchanged.
#[derive(Clone)]
pub struct TaskHostDetails {
    pub revision: u64,
    pub lines: Vec<String>,
    pub truncated: bool,
}

impl std::fmt::Debug for TaskHostDetails {
    // Local labels may contain sensitive objectives or domain identifiers, so diagnostics expose only revision and bounds.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TaskHostDetails")
            .field("revision", &self.revision)
            .field("truncated", &self.truncated)
            .finish_non_exhaustive()
    }
}

/// Exact allowlisted prompt data for an authenticated host, deliberately not serializable or content-bearing Debug output.
/// Approval context and question defaults may be sensitive; they must not be logged or substituted for fresh controller admission.
pub enum TaskHostPrompt {
    Approval {
        message: String,
        context: Value,
        /// The exact retained trigger is trusted-host review data, not an execution permit.
        trigger: Value,
    },
    Question(ai_agents_tools::QuestionRequest),
    ObjectiveReview {
        objective: String,
    },
    Continue,
    Capacity {
        reason: String,
        original_limits: TaskRunLimits,
    },
    /// Completing required stages still needs review and does not itself establish task success.
    StageReview {
        next_stage: Option<String>,
        instruction: Option<String>,
        finishes_lifecycle: bool,
    },
    PlanReview {
        instruction: String,
    },
    ExternalCondition {
        binding: String,
    },
    ValidationObservation,
}

impl std::fmt::Debug for TaskHostPrompt {
    // Diagnostic formatting exposes only the kind, never exact reviewed context, question text or domain bindings.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Approval { .. } => "Approval",
            Self::ObjectiveReview { .. } => "ObjectiveReview",
            Self::Question(_) => "Question",
            Self::Continue => "Continue",
            Self::Capacity { .. } => "Capacity",
            Self::StageReview { .. } => "StageReview",
            Self::PlanReview { .. } => "PlanReview",
            Self::ExternalCondition { .. } => "ExternalCondition",
            Self::ValidationObservation => "ValidationObservation",
        })
    }
}

/// One exact pending exchange; nested prompts retain the coordinating request ID for the existing response driver.
/// A view can become stale immediately, so the host must return its original revision and request ID without auto-refresh/replay.
pub struct TaskHostInteraction {
    /// Goal generation in the acknowledged snapshot that presented this request.
    pub objective_revision: u64,
    /// Original wall-clock expiry of a root controller review, when configured.
    pub controller_expires_at: Option<chrono::DateTime<chrono::Utc>>,
    pub key: TaskRunKey,
    pub revision: u64,
    pub request_id: String,
    pub issued_revision: u64,
    pub locally_retained: bool,
    pub prompt: TaskHostPrompt,
    pub restoration_review: Option<TaskRestorationReview>,
}

impl std::fmt::Debug for TaskHostInteraction {
    // Even opaque request/actor identifiers stay out of diagnostics; displaying a prompt never authenticates its recipient.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TaskHostInteraction")
            .field("revision", &self.revision)
            .field("prompt", &self.prompt)
            .finish_non_exhaustive()
    }
}

impl AutonomyRunner {
    /// Applies cancellation under the retained execution's serial boundary, or records a store-only remote request.
    /// Only an awaited known-safe pause cleanup yields Acknowledged; running callers must keep polling their original operation.
    pub async fn cancel_task(&self, run_id: &str, revision: u64) -> Result<CancellationOutcome> {
        let snapshot = self
            .store
            .load(run_id)
            .await?
            .ok_or(TaskRunStorageError::NotFound)?;
        if snapshot.revision != revision {
            return Err(TaskRunStorageError::Conflict.into());
        }
        if snapshot.status.is_terminal() {
            return Ok(CancellationOutcome {
                disposition: CancellationDisposition::AlreadyTerminal,
                run: snapshot.summary(),
                locally_retained: Some(
                    self.agent
                        .captured_task_owner()
                        .is_some_and(|o| o.run_id == run_id),
                ),
            });
        }
        let paused = self.paused.lock().contains_key(run_id);
        if paused {
            let result = self.cancel_paused(run_id, revision).await?;
            return Ok(CancellationOutcome {
                disposition: CancellationDisposition::Acknowledged,
                locally_retained: Some(false),
                run: TaskRunSummary {
                    key: result.run.key,
                    actor_id: result.run.actor_id,
                    revision: result.run.revision,
                    status: result.run.status,
                    owned: false,
                    cancel_requested: true,
                    created_at: result.run.created_at,
                    updated_at: result.run.updated_at,
                },
            });
        }
        let execution = self
            .active
            .lock()
            .as_ref()
            .filter(|e| e.run_id == run_id)
            .cloned();
        if let Some(execution) = execution {
            let run = execution.request_cancel_at_revision(Some(revision)).await?;
            return Ok(CancellationOutcome {
                disposition: CancellationDisposition::Requested,
                run,
                locally_retained: Some(
                    self.agent
                        .captured_task_owner()
                        .is_some_and(|o| o.run_id == run_id),
                ),
            });
        }
        CancellationOutcome::request(self.store.as_ref(), run_id, revision).await
    }

    /// Reads one validated acknowledged revision without claiming, restoring, calling a provider or consuming a pending decision.
    /// This fixed projection excludes recovery adapters and exact responses; historical gate facts never establish current eligibility.
    pub async fn task_display(&self, run_id: &str) -> Result<TaskRunDisplay> {
        let snapshot = self
            .store
            .load(run_id)
            .await?
            .ok_or(TaskRunStorageError::NotFound)?;
        let payload: TaskCheckpointPayload = serde_json::from_value(snapshot.payload.clone())?;
        payload.validate(&snapshot, &self.config_identity)?;

        self.project_display(run_id, &snapshot, &payload)
    }

    // Both panel and standalone reads use the same local custody and restoration checks.
    fn project_display(
        &self,
        run_id: &str,
        snapshot: &TaskRunSnapshot,
        payload: &TaskCheckpointPayload,
    ) -> Result<TaskRunDisplay> {
        // Inspection also supports terminal or recovery data, where no executable paused cursor may exist.
        let restoration_review_required = if snapshot.status.is_terminal() {
            Some(false)
        } else {
            self.paused.lock().get(run_id).map(|paused| {
                paused
                    .restoration
                    .as_ref()
                    .is_some_and(|review| !review.view.approved)
            })
        };
        TaskRunDisplay::project(
            snapshot,
            payload,
            self.agent
                .captured_task_owner()
                .is_some_and(|o| o.run_id == run_id),
            restoration_review_required,
        )
    }

    /// Reads exact typed evaluation observations at the caller's acknowledged revision without claiming or invoking work.
    /// Scope and evidence are historical facts; missing observations remain absent and callers cannot infer current external freshness.
    pub async fn task_inspection(&self, run_id: &str, revision: u64) -> Result<TaskRunInspection> {
        let snapshot = self
            .store
            .load(run_id)
            .await?
            .ok_or(TaskRunStorageError::NotFound)?;
        if snapshot.revision != revision {
            return Err(TaskRunStorageError::Conflict.into());
        }
        let payload: TaskCheckpointPayload = serde_json::from_value(snapshot.payload.clone())?;
        payload.validate(&snapshot, &self.config_identity)?;
        let controller = payload
            .adapters
            .iter()
            .find(|a| a.id == "runtime.controller");
        let scope = controller
            .map(|a| serde_json::from_value(a.state["scope"].clone()))
            .transpose()?;
        let evidence = controller
            .map(|a| serde_json::from_value::<EvaluationEvidence>(a.state["evidence"].clone()))
            .transpose()?
            .unwrap_or_default()
            .normalized()?;
        let locally_retained = self
            .agent
            .captured_task_owner()
            .is_some_and(|o| o.run_id == run_id);
        Ok(TaskRunInspection {
            run: TaskRun::from_checkpoint(&snapshot, &self.config_identity)?,
            scope,
            evidence,
            locally_retained,
        })
    }

    /// Reads allowlisted local presentation facts without exposing executable adapters, native history or owner tokens.
    /// Validation and progress are historical observations, not fresh gate eligibility; truncation affects presentation only.
    pub async fn task_host_details(&self, run_id: &str) -> Result<TaskHostDetails> {
        let snapshot = self
            .store
            .load(run_id)
            .await?
            .ok_or(TaskRunStorageError::NotFound)?;
        let payload: TaskCheckpointPayload = serde_json::from_value(snapshot.payload.clone())?;
        payload.validate(&snapshot, &self.config_identity)?;
        Self::panel_details(&snapshot, &payload, true)
    }

    /// Read one acknowledged checkpoint for a live terminal. No second store read may delay prompt routing.
    /// Only trusted local operators may request labels. Optional projection failure cannot cancel a task.
    pub async fn task_panel(
        &self,
        run_id: &str,
        local_labels: bool,
    ) -> Result<Option<(TaskRunDisplay, Option<(u64, TaskHostDetails)>)>> {
        let Some(snapshot) = self.store.load(run_id).await? else {
            return Ok(None);
        };
        let payload: TaskCheckpointPayload = serde_json::from_value(snapshot.payload.clone())?;
        payload.validate(&snapshot, &self.config_identity)?;
        let display = self.project_display(run_id, &snapshot, &payload)?;
        let details = Self::panel_details(&snapshot, &payload, local_labels)
            .ok()
            .map(|d| (payload.objective_revision, d));
        Ok(Some((display, details)))
    }

    // Restrict summaries to structural controller facts. Domain labels stay in the authenticated local view.
    fn panel_details(
        snapshot: &TaskRunSnapshot,
        payload: &TaskCheckpointPayload,
        local_labels: bool,
    ) -> Result<TaskHostDetails> {
        let mut lines = vec![format!(
            "Objective revision {} | stage {} | replans {} | stagnant cycles {}",
            payload.objective_revision,
            if payload.stage.is_some() {
                "assigned"
            } else {
                "none"
            },
            payload.progress.replans,
            payload.progress.cycles_without_progress
        )];
        let records = &payload.evidence.records;
        let mut repairs = 0;
        let mut last = None;
        for record in records.iter().filter(|r| {
            r.origin == "controller"
                && r.data["scope"]["objective_revision"] == payload.objective_revision
        }) {
            last = match record.data["rework"]["work"].as_str() {
                Some("repair") => {
                    repairs += 1;
                    Some("repair")
                }
                Some("response") => Some("response only"),
                Some("clarify") => Some("clarify"),
                Some("stop") => Some("stop"),
                _ if record.data["rework"]["work"].get("evidence").is_some() => Some("evidence"),
                _ => None,
            };
        }
        lines.push(format!(
            "Last recorded rework: {} | repair decisions: {repairs}",
            last.unwrap_or("none recorded")
        ));
        if let Some(controller) = payload
            .adapters
            .iter()
            .find(|a| a.id == "runtime.controller")
            && let (Ok(scope), Ok(evidence)) = (
                serde_json::from_value::<EvaluationScope>(controller.state["scope"].clone()),
                serde_json::from_value::<EvaluationEvidence>(controller.state["evidence"].clone()),
            )
            && scope.key == snapshot.key
            && scope.objective_revision == payload.objective_revision
        {
            let mut counts = [0usize; 4];
            for check in &evidence.required_checks {
                let index = match latest_validation(&evidence.validations, check, &scope)
                    .map(|v| v.outcome)
                {
                    Some(GateOutcome::Pass) => 0,
                    Some(GateOutcome::Fail) => 1,
                    None if evidence.validations.iter().any(|v| v.check_id == *check) => 2,
                    _ => 3,
                };
                counts[index] += 1;
            }
            lines.push(format!("Required checks at checkpoint (not live proof): {} passed, {} failed, {} invalidated, {} unknown | mutation generation {}",counts[0],counts[1],counts[2],counts[3],scope.mutation_generation));
        }
        if local_labels {
            lines.extend([
                format!("Objective: {}", payload.objective),
                format!(
                    "Profile: {}",
                    payload.profile.as_deref().unwrap_or("default")
                ),
                format!("Stage: {}", payload.stage.as_deref().unwrap_or("none")),
                format!(
                    "Progress observations: {}; stagnant cycles: {}; replans: {}",
                    payload.progress.observation_sequence,
                    payload.progress.cycles_without_progress,
                    payload.progress.replans
                ),
            ]);
            if let Some(todos) = &payload.todos {
                lines.extend(
                    todos
                        .items
                        .iter()
                        .map(|item| format!("Todo {:?}: {}", item.status, item.content)),
                );
            } else {
                lines.push("Todos: not configured".into());
            }
            let evidence: Option<EvaluationEvidence> = payload
                .adapters
                .iter()
                .find(|a| a.id == "runtime.controller")
                .and_then(|a| a.state.get("evidence"))
                .map(|v| serde_json::from_value(v.clone()))
                .transpose()?;
            if let Some(evidence) = evidence {
                for result in evidence.validations.iter().rev().take(32) {
                    lines.push(format!(
                    "Validation {}: {:?} (observed cycle {}, objective revision {}; historical)",
                    result.check_id,
                    result.outcome,
                    result.identity.cycle,
                    result.identity.objective_revision
                ));
                }
                for check in &evidence.required_checks {
                    if !evidence.validations.iter().any(|r| &r.check_id == check) {
                        lines.push(format!("Validation {check}: Unknown (not observed)"));
                    }
                }
                for artifact in evidence.artifacts.iter().rev().take(32) {
                    lines.push(format!(
                        "Artifact reference: {}; exists: {} (observed cycle {}; historical)",
                        artifact.value.path, artifact.value.exists, artifact.identity.cycle
                    ));
                }
            }
            // Domain keys are local presentation only; no raw adapter state or executable cursor crosses this boundary.
            if let Ok(state) =
                serde_json::from_value::<ProgressState>(payload.progress.high_water_marks.clone())
            {
                lines.push(format!(
                    "Progress delta: {:?} (historical observation {:?})",
                    state.last_delta, state.last_cycle
                ));
            }
            if let Some(values) = payload
                .progress
                .high_water_marks
                .get("signals")
                .and_then(Value::as_object)
            {
                for (name, value) in values.iter().take(32) {
                    lines.push(format!(
                        "Progress {name}: high={}; previous={} (historical)",
                        value.get("high").unwrap_or(&Value::Null),
                        value.get("previous").unwrap_or(&Value::Null)
                    ));
                }
            }
            for record in payload
                .evidence
                .records
                .iter()
                .rev()
                .filter(|r| r.origin == "controller")
                .take(16)
            {
                lines.push(format!(
                    "Decision at cycle {}: progress={}; intervention={} (historical)",
                    record.sequence,
                    record.data.get("progress").unwrap_or(&Value::Null),
                    record
                        .data
                        .get("decision")
                        .and_then(|d| d.get("action"))
                        .unwrap_or(&Value::Null)
                ));
            }
        }
        let mut remaining = MAX_TASK_DISPLAY_BYTES;
        let mut truncated = lines.len() > 128;
        lines = lines
            .into_iter()
            .take(128)
            .filter_map(|line| {
                if remaining == 0 {
                    truncated = true;
                    return None;
                }
                let end = line
                    .char_indices()
                    .map(|(i, c)| i + c.len_utf8())
                    .take_while(|end| *end <= remaining.min(2048))
                    .last()
                    .unwrap_or(0);
                truncated |= end < line.len();
                remaining -= end;
                Some(line[..end].to_owned())
            })
            .collect();
        Ok(TaskHostDetails {
            revision: snapshot.revision,
            lines,
            truncated,
        })
    }

    /// Projects only a validated pending prompt for the exact requested revision; it grants no response or restoration authority.
    /// The host authenticates its recipient and keeps sensitive prompt data separate from display/export snapshots.
    /// Only the exact locally retained pause can supply private reader operands to this review channel.
    pub async fn task_interaction(
        &self,
        run_id: &str,
        revision: u64,
    ) -> Result<Option<TaskHostInteraction>> {
        let snapshot = self
            .store
            .load(run_id)
            .await?
            .ok_or(TaskRunStorageError::NotFound)?;
        if snapshot.revision != revision {
            return Err(TaskRunStorageError::Conflict.into());
        }
        let payload: TaskCheckpointPayload = serde_json::from_value(snapshot.payload.clone())?;
        payload.validate(&snapshot, &self.config_identity)?;
        if snapshot.status != TaskRunStatus::Paused || snapshot.cancel_requested {
            return Ok(None);
        }
        let Some(pending) = payload.pending.as_ref() else {
            return Ok(None);
        };
        let mut prompt = prompt(pending, &payload.settings, payload.last_response.as_deref())?;
        if let Some(paused) = self.paused.lock().get(run_id)
            && let Some(review) = paused
                .owner
                .output_pauses
                .lock()
                .review(pending, payload.objective_revision)?
        {
            paused.owner.check()?;
            prompt = review;
        }
        // Project the original root review clock; nested leaf deadlines never authorize an outer response.
        let controller_expires_at = if pending.reviewed_action.get("proposal").is_some() {
            serde_json::from_value(pending.reviewed_action["expires_at"].clone())?
        } else {
            None
        };
        Ok(Some(TaskHostInteraction {
            objective_revision: payload.objective_revision,
            controller_expires_at,
            key: snapshot.key,
            revision,
            request_id: pending.id.clone(),
            issued_revision: pending.issued_revision,
            locally_retained: self
                .agent
                .captured_task_owner()
                .is_some_and(|o| o.run_id == run_id),
            prompt,
            restoration_review: self.paused.lock().get(run_id).and_then(|paused| {
                paused
                    .restoration
                    .as_ref()
                    .map(|review| review.view.clone())
            }),
        }))
    }
}

// Only known framework prompt schemas are projected; traversal preserves the outer response identity and never copies executable cursor state.
// The retained trigger lets a trusted host review the exact request without turning it into new authority.
fn prompt(
    pending: &TaskPendingRequest,
    settings: &AutonomyProfile,
    last_response: Option<&str>,
) -> Result<TaskHostPrompt> {
    let mut leaf = pending.clone();
    for _ in 0..32 {
        let value = &leaf.reviewed_action;
        if value.get("child_operation").is_some() && value.get("request").is_some() {
            leaf = serde_json::from_value(value["request"].clone())?;
            continue;
        }
        if value.get("call_id").is_some() {
            let approval: BatchApproval = serde_json::from_value(value.clone())?;
            if let Some(limit) = approval.capacity()? {
                return Ok(TaskHostPrompt::Capacity {
                    reason: limit.reason,
                    original_limits: limit.original,
                });
            }
            if let Some(question) = approval.question {
                return Ok(TaskHostPrompt::Question(serde_json::from_value(question)?));
            }
            return Ok(TaskHostPrompt::Approval {
                message: approval.message,
                context: approval.context,
                trigger: approval.trigger,
            });
        }
        if value.get("proposal").is_some() {
            let review: ControllerReview = serde_json::from_value(value.clone())?;
            return Ok(match review.proposal {
                ControllerProposal::Continue => TaskHostPrompt::Continue,
                ControllerProposal::Question {
                    replacement: Some(objective),
                    ..
                } if leaf.id == pending.id => TaskHostPrompt::ObjectiveReview { objective },
                ControllerProposal::Question {
                    mut prompt,
                    limit: None,
                    ..
                } if leaf.id == pending.id && settings.conversation_context.is_some() => {
                    // Give the authenticated operator the actual clarification alongside the failed completion gate.
                    if let Some(reply) = last_response.filter(|text| !text.is_empty()) {
                        prompt.push_str(&format!("\nAgent reply (unverified): {reply:?}"));
                    }
                    TaskHostPrompt::Question(ai_agents_tools::QuestionRequest {
                        question: prompt,
                        allow_other: true,
                        ..Default::default()
                    })
                }
                ControllerProposal::Question { prompt, .. } => {
                    TaskHostPrompt::Question(ai_agents_tools::QuestionRequest {
                        question: prompt,
                        allow_other: true,
                        ..Default::default()
                    })
                }
                ControllerProposal::Capacity { limit } => TaskHostPrompt::Capacity {
                    reason: limit.reason,
                    original_limits: limit.original,
                },
                ControllerProposal::Stage { lifecycle } => {
                    lifecycle.validate(settings)?;
                    let stages = settings.lifecycle.as_deref().unwrap_or_default();
                    let stage = stages.get(lifecycle.current_stage);
                    TaskHostPrompt::StageReview {
                        next_stage: stage.map(|stage| stage.id.clone()),
                        instruction: stage.and_then(|stage| stage.instruction.clone()),
                        finishes_lifecycle: lifecycle.current_stage == stages.len(),
                    }
                }
                ControllerProposal::Plan { instruction } => {
                    TaskHostPrompt::PlanReview { instruction }
                }
            });
        }
        return match leaf.kind {
            TaskPendingKind::ExternalCondition => {
                let wait: ExternalWait = serde_json::from_value(value.clone())?;
                Ok(TaskHostPrompt::ExternalCondition {
                    binding: wait.binding.id,
                })
            }
            TaskPendingKind::ValidationObservation => Ok(TaskHostPrompt::ValidationObservation),
            _ => Err(TaskRunStorageError::InvalidCheckpoint.into()),
        };
    }
    Err(TaskRunStorageError::InvalidCheckpoint.into())
}
