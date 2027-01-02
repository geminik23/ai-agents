//! Live observation restrictions and mutation clocks cross existing execution boundaries without minting task owners.

use ai_agents_core::ToolExecutionRecord;
use ai_agents_llm::{InvocationBounds, current_invocation_bounds, scope_invocation_bounds};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

tokio::task_local! { static OBSERVATION_MUTATIONS: Arc<AtomicU64>; }
tokio::task_local! { static OBSERVATION_WITNESS: Arc<ObservationWitness>; }

/// Only the managed call and the decoder inside the same observation can establish a failed response.
#[derive(Default)]
pub(crate) struct ObservationWitness {
    state: parking_lot::Mutex<ObservationState>,
}

#[derive(Default)]
enum ObservationState {
    #[default]
    Pending,
    Denied(String),
    Admitted(String),
    Acknowledged(String),
    Invalid(String),
    Multiple,
}

impl ObservationWitness {
    // A nested or retried invocation needs independent evidence; never infer its outcome from the last response.
    pub(crate) fn invalid_response(&self) -> Option<String> {
        match &*self.state.lock() {
            ObservationState::Invalid(id) => Some(id.clone()),
            _ => None,
        }
    }
    /// Certification is restriction-only and requires zero acknowledged admissions in this observation; any admitted parent also excludes nested effects.
    pub(crate) fn noninvocation(&self) -> Option<String> {
        match &*self.state.lock() {
            ObservationState::Denied(reason) => Some(reason.clone()),
            _ => None,
        }
    }
}

// A returned provider error may settle its cost too, but cannot attest to a model response.
pub(super) fn response_acknowledged(id: &str) {
    let _ = OBSERVATION_WITNESS.try_with(|witness| {
        let mut state = witness.state.lock();
        if matches!(&*state, ObservationState::Admitted(admitted) if admitted == id) {
            *state = ObservationState::Acknowledged(id.to_owned());
        }
    });
}

// Only local decoding after a successful provider return can mark this observation invalid.
pub(super) fn invalid_model_response(message: &str) -> ai_agents_core::AgentError {
    let _ = OBSERVATION_WITNESS.try_with(|witness| {
        let mut state = witness.state.lock();
        if let ObservationState::Acknowledged(id) = &*state {
            *state = ObservationState::Invalid(id.clone());
        }
    });
    ai_agents_core::AgentError::Config(message.into())
}

/// Only the shared ledger records a capacity refusal, before dispatch and without a reservation write.
pub(crate) fn capacity_denied(reason: &str) {
    let _ = OBSERVATION_WITNESS.try_with(|witness| {
        let mut state = witness.state.lock();
        if matches!(
            *state,
            ObservationState::Pending | ObservationState::Denied(_)
        ) {
            *state = ObservationState::Denied(reason.into());
        }
    });
}

/// Any acknowledged admission poisons non-invocation certification, even when later settled or refunded.
pub(crate) fn capacity_admitted(id: &str) {
    let _ = OBSERVATION_WITNESS.try_with(|witness| {
        let mut state = witness.state.lock();
        *state = match *state {
            ObservationState::Pending | ObservationState::Denied(_) => {
                ObservationState::Admitted(id.to_owned())
            }
            _ => ObservationState::Multiple,
        };
    });
}

/// The witness is live request-local state; it cannot be decoded from a journal or supplied as execution authority.
pub(crate) async fn scope_observation_witness<F: std::future::Future>(
    witness: Arc<ObservationWitness>,
    future: F,
) -> F::Output {
    OBSERVATION_WITNESS.scope(witness, future).await
}

// A receipt for a different call or a second admission cannot discharge the enclosing observation.
#[cfg(test)]
#[tokio::test]
async fn validation_settlement_witness_requires_one_matching_receipt() {
    let witness = Arc::new(ObservationWitness::default());
    scope_observation_witness(witness.clone(), async {
        capacity_admitted("first");
        response_acknowledged("other");
        let _ = invalid_model_response("bad reply");
        assert!(witness.invalid_response().is_none());
        response_acknowledged("first");
        assert!(witness.invalid_response().is_none());
        capacity_admitted("second");
        response_acknowledged("second");
        let _ = invalid_model_response("bad reply");
        capacity_denied("llm_capacity");
        assert!(witness.invalid_response().is_none());
        assert!(witness.noninvocation().is_none());
    })
    .await;
}

/// Rechecks continuing restrictions after dispatch without reopening admission-only gates or undoing acknowledged effects.
/// Host proof is sampled before both shared and per-run clocks so a late result cannot earn completion credit.
pub(crate) fn check_dispatched_invocation() -> ai_agents_core::Result<()> {
    for guard in ai_agents_llm::current_invocation_evidence() {
        guard.validate_dispatched()?;
    }
    if super::current_execution().is_some_and(|execution| {
        ai_agents_core::autonomy::InvocationAdmission::execution_stopped(execution.as_ref())
    }) || current_invocation_bounds().is_some_and(|bounds| bounds.remaining().is_zero())
        || ai_agents_llm::BudgetScope::capture()
            .remaining()
            .is_some_and(|time| time.is_zero())
    {
        return Err(ai_agents_core::AgentError::Other(
            "invocation result exceeded its original authority".into(),
        ));
    }
    Ok(())
}

/// Captured live context is propagated explicitly across framework-spawned tasks, never serialized.
#[derive(Clone, Default)]
pub(crate) struct InvocationScope {
    budgets: ai_agents_llm::BudgetScope,
    host_admission: Option<ai_agents_llm::CapturedInvocationAdmission>,
    bounds: Option<InvocationBounds>,
    #[cfg(test)]
    clock: Option<Arc<super::invocation_clock::ManualClock>>,
    mutations: Option<Arc<AtomicU64>>,
    evidence: Vec<Arc<dyn ai_agents_core::autonomy::TaskFinalAdmission>>,
    child_operation: Option<String>,
    child_required: Option<bool>,
    host_session: Option<super::TaskHostSession>,
    independent: Option<std::sync::Weak<super::independent::Job>>,
}

impl InvocationScope {
    /// Captures the restriction tree and composition cut before a spawn without replacing ledger or fixed-operation authority.
    /// Managed runs reinstall their own ledger. Ordinary workers retain the initiating host and its live scope.
    /// Test captures retain the original clock along with its absolute composition deadline.
    /// A spawned participant inherits its job's read-only restriction, not another execution slot.
    pub(crate) fn capture() -> Self {
        #[cfg(test)]
        let clock = super::invocation_clock::MANUAL.try_with(Arc::clone).ok();
        let bounds = super::composition::current_composition_deadline().map(|deadline| {
            #[cfg(test)]
            if clock.is_some() {
                return InvocationBounds::for_test_clock(deadline);
            }
            let now = std::time::SystemTime::now();
            InvocationBounds::new(
                now.checked_add(deadline.saturating_duration_since(std::time::Instant::now()))
                    .unwrap_or(now),
                deadline,
            )
        });
        let bounds = match (current_invocation_bounds(), bounds) {
            (Some(parent), Some(child)) => Some(parent.intersect(child)),
            (parent, child) => parent.or(child),
        };
        Self {
            budgets: ai_agents_llm::BudgetScope::capture(),
            host_admission: if super::current_execution().is_none() {
                ai_agents_llm::CapturedInvocationAdmission::capture()
            } else {
                None
            },
            bounds,
            #[cfg(test)]
            clock,
            mutations: current_mutation_clock(),
            evidence: ai_agents_llm::current_invocation_evidence(),
            child_operation: super::current_child_operation(),
            child_required: Some(super::child_required()),
            host_session: super::host_session::current_session(),
            independent: super::independent::capture(),
        }
    }

    // A new host operation inherits restrictions, never the submitting turn's participant catalogue or authority.
    pub(super) fn independent() -> Self {
        Self {
            host_session: None,
            child_operation: None,
            child_required: None,
            mutations: None,
            ..Self::capture()
        }
    }

    /// Independent production observations use their runtime's persistent clock, or their enclosing observation tree's shared clock.
    pub(crate) fn observation(clock: Arc<AtomicU64>) -> Self {
        let mut scope = Self::capture();
        scope.mutations = scope.mutations.or(Some(clock));
        scope
    }

    /// Nested restrictions intersect; child attribution, host delivery and failure policy survive spawned callbacks without minting another operation.
    /// Inherited mutation tracking observes actual child/fallback hops rather than only the outer record.
    /// A spawned task must install the original host, independent read restrictions and clock before dispatch.
    pub(crate) async fn scope<F: std::future::Future>(self, future: F) -> F::Output {
        let future = Box::pin(future);
        let attributed = Box::pin(async {
            if let Some(operation) = super::current_child_operation().or(self.child_operation) {
                Box::pin(super::scope_child_operation(operation, future)).await
            } else {
                future.await
            }
        });
        let future = Box::pin(super::scope_child_requirement(
            super::participants::current_child_requirement()
                .or(self.child_required)
                .unwrap_or(true),
            attributed,
        ));
        let work = async {
            if let Some(clock) = self.mutations {
                OBSERVATION_MUTATIONS.scope(clock, future).await
            } else {
                future.await
            }
        };
        let scoped = Box::pin(ai_agents_llm::scope_invocation_evidence(
            self.evidence,
            scope_invocation_bounds(
                self.bounds,
                Box::pin(super::independent::scoped(
                    self.independent,
                    super::host_session::scope_session(self.host_session, work),
                )),
            ),
        ));
        // Shared ceilings restrict both ordinary and task-owned workers, independently of local admission.
        let scoped = Box::pin(self.budgets.scope(scoped));
        let scoped = Box::pin(async move {
            match self.host_admission {
                Some(admission) => admission.scope(scoped).await,
                None => scoped.await,
            }
        });
        #[cfg(test)]
        if let Some(clock) = self.clock {
            return clock.scope(scoped).await;
        }
        scoped.await
    }
}

/// Looks up the independent observation tree's clock; live runners retain their existing authoritative run generation.
pub(crate) fn current_mutation_clock() -> Option<Arc<AtomicU64>> {
    OBSERVATION_MUTATIONS.try_with(Arc::clone).ok()
}

/// Every executed non-read-only hop invalidates earlier reads before publication hooks can reenter validation.
pub(crate) fn capture_observation_mutation(
    record: &ToolExecutionRecord,
    runtime_clock: &Arc<AtomicU64>,
) {
    if record.executed
        && record
            .metadata
            .get("classification")
            .and_then(|value| value.get("read_only"))
            .and_then(serde_json::Value::as_bool)
            != Some(true)
    {
        start_observation_mutation(runtime_clock);
    }
}

/// Actual mutation admission invalidates prior reads even if the caller drops before record finalization.
pub(crate) fn start_observation_mutation(runtime_clock: &Arc<AtomicU64>) {
    let advance = |clock: &AtomicU64| {
        // Saturation poisons later freshness capture instead of wrapping an old generation into eligibility.
        let _ = clock.fetch_update(Ordering::AcqRel, Ordering::Acquire, |value| {
            Some(value.saturating_add(1))
        });
    };
    advance(runtime_clock);
    if let Some(clock) = current_mutation_clock()
        && !Arc::ptr_eq(&clock, runtime_clock)
    {
        advance(&clock);
    }
}
