//! Private run ownership and controller input classification, separate from public root-turn admission.

use ai_agents_core::{AgentError, Result};
use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// An internal capability is minted only while the runtime's root gate excludes competing admission.
pub(crate) struct RunOwner {
    // A paused task retains the original account, never a numeric balance from its snapshot.
    pub(crate) budgets: ai_agents_llm::BudgetScope,
    pub(crate) previous_exchange: Option<Box<super::CompletedExchange>>,
    // Published only on successful release of this owner, after a verified terminal ACK.
    pub(crate) returned_exchange: parking_lot::Mutex<Option<Box<super::CompletedExchange>>>,
    pub(crate) events: parking_lot::RwLock<Option<Arc<super::events::EventSink>>>,
    pub(crate) run_id: String,
    pub(crate) actor_id: Option<String>,
    pub(crate) gate: crate::runtime::RootTurnGate,
    pub(crate) targets: Arc<super::CompositionTargets>,
    // Missing-evidence decisions retain live host bindings across pauses. The journal contains no backend permit.
    pub(crate) evidence_backends:
        parking_lot::RwLock<std::collections::BTreeMap<String, ai_agents_core::HostToolBinding>>,
    pub(crate) work: Arc<super::work::OwnedWork>,
    // Live collector cursors advance only with a task journal ACK; serialized telemetry is never admission authority.
    pub(crate) telemetry: super::telemetry::TaskTelemetry,
    // Observation receipts survive same-process pauses and cleanup retries but authorize no execution.
    pub(crate) observed_branches: parking_lot::Mutex<std::collections::BTreeSet<String>>,
    // Only explicit admission installs this actual definition; serialized entry data cannot mint a skill scope.
    pub(crate) skill: parking_lot::RwLock<Option<ai_agents_skills::SkillDefinition>>,
    // The original declaring subtree survives transitions; current state alone cannot reconstruct entry ownership.
    pub(crate) state_scope: parking_lot::RwLock<Option<String>>,
    // Initial prepared work is consumed once after root-gate handoff, never by public redispatch.
    pub(crate) prepared: parking_lot::Mutex<Option<Box<super::automatic::AutomaticBinding>>>,
    // Actual reviewed implementations and request clocks remain owned across same-process pauses, not reconstructed from checkpoint labels.
    pub(crate) responses: parking_lot::Mutex<
        std::collections::BTreeMap<String, Arc<super::response::RetainedResponse>>,
    >,
    // Private continuations have no serialized counterpart capable of authorizing execution after restart.
    pub(crate) output_pauses: parking_lot::Mutex<crate::runtime::tool_output::PrivatePauses>,
    // Finishing reflection/output still belongs to the original script until deliberate state-transition evaluation begins.
    pub(crate) skill_finishing: parking_lot::Mutex<
        std::collections::BTreeMap<String, Arc<dyn ai_agents_core::autonomy::TaskFinalAdmission>>,
    >,
    // Monotone display fence only. A goal revision supplied by a terminal cannot revive an older output inventory.
    pub(crate) observed_goal: std::sync::atomic::AtomicU64,
    pub(crate) interaction_delivery: AtomicBool,
    abandoned: AtomicBool,
    retained_effect_guards: parking_lot::Mutex<Vec<Box<dyn Send>>>,
}

impl RunOwner {
    /// Identifies a run without treating a serialized run ID as execution authority.
    pub(crate) fn new(
        run_id: String,
        gate: crate::runtime::RootTurnGate,
        actor_id: Option<String>,
    ) -> Result<Arc<Self>> {
        Self::with_previous_exchange(run_id, gate, actor_id, None)
    }

    /// A new run never inherits pending lookups or approval bindings from its preceding exchange.
    pub(crate) fn with_previous_exchange(
        run_id: String,
        gate: crate::runtime::RootTurnGate,
        actor_id: Option<String>,
        previous_exchange: Option<Box<super::CompletedExchange>>,
    ) -> Result<Arc<Self>> {
        if run_id.trim().is_empty() {
            return Err(AgentError::Config("empty autonomy run identity".into()));
        }
        let owner = Arc::new(Self {
            budgets: ai_agents_llm::BudgetScope::capture(),
            previous_exchange,
            returned_exchange: Default::default(),
            events: parking_lot::RwLock::new(super::events::current_sink()),
            run_id,
            actor_id,
            gate,
            targets: Arc::new(super::CompositionTargets::default()),
            evidence_backends: Default::default(),
            work: Arc::new(super::work::OwnedWork::default()),
            telemetry: Default::default(),
            observed_branches: Default::default(),
            skill: parking_lot::RwLock::new(None),
            state_scope: Default::default(),
            prepared: Default::default(),
            responses: Default::default(),
            output_pauses: Default::default(),
            skill_finishing: Default::default(),
            observed_goal: Default::default(),
            interaction_delivery: AtomicBool::new(true),
            abandoned: AtomicBool::new(false),
            retained_effect_guards: parking_lot::Mutex::new(Vec::new()),
        });
        if let Some(sink) = owner.events.read().as_ref() {
            sink.owner(&owner);
        }
        Ok(owner)
    }

    /// Observation disposition is single-use across pause, drop and cleanup retries; it settles no external effect or accounting reservation.
    pub(crate) fn finalize_branch_observation(
        &self,
        manager: Option<&Arc<ai_agents_observability::ObservabilityManager>>,
        receipt: &super::location::TaskSpeculativeBranch,
        status: &str,
        winner: bool,
    ) {
        if self.observed_branches.lock().insert(receipt.id.clone()) {
            crate::optimization::observability::finalize_branch(
                manager,
                &receipt.id,
                status,
                winner,
                receipt.optimization,
                receipt.behavior,
            );
        }
    }

    /// Dropped foreground work prevents later execution until its owner acknowledges cleanup.
    pub(crate) fn abandon(&self) {
        self.abandoned.store(true, Ordering::Release);
    }

    /// Recovery release is restricted to abandoned owners, never a cancellation receipt for live work.
    pub(crate) fn is_abandoned(&self) -> bool {
        self.abandoned.load(Ordering::Acquire)
    }

    /// Unknown host effects retain their framework locks until explicit recovery, not merely future drop.
    pub(crate) fn retain_effect_guard(&self, guard: impl Send + 'static) {
        self.retained_effect_guards.lock().push(Box::new(guard));
    }

    /// Pointer identity authorizes entry; abandonment never becomes an implicit ownership transfer.
    pub(crate) fn check(&self) -> Result<()> {
        if self.abandoned.load(Ordering::Acquire) {
            return Err(AgentError::Other("autonomy owner requires recovery".into()));
        }
        Ok(())
    }
}

pub(crate) type RunOwnerSlot = Arc<parking_lot::RwLock<Option<Arc<RunOwner>>>>;

/// Controller instructions are not conversational input and must never be committed as user facts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) enum AutonomyTurnSource {
    InitialObjective,
    Continuation,
    StageInstruction,
    ValidationFix,
    ChildObjective,
    ResumeAfterApproval,
}

/// Carries a private admitted owner rather than accepting a run ID as a permit.
#[derive(Clone)]
pub(crate) struct AutonomyTurnInput {
    pub(crate) owner: Arc<RunOwner>,
    pub(crate) objective: String,
    pub(crate) controller_message: String,
    pub(crate) source: AutonomyTurnSource,
}

impl AutonomyTurnInput {
    /// Only the first coordinating input is a new user objective; later instructions are ephemeral.
    pub(crate) fn controller_only(&self) -> bool {
        self.source != AutonomyTurnSource::InitialObjective
    }

    /// A delegated objective may run its own pipeline/script once without becoming an actor conversation.
    pub(crate) fn initial_work(&self) -> bool {
        matches!(
            self.source,
            AutonomyTurnSource::InitialObjective | AutonomyTurnSource::ChildObjective
        )
    }
}

tokio::task_local! {
    static AUTONOMY_INPUT: AutonomyTurnInput;
}

/// Captures immutable input classification for redispatch without changing the runtime's global actor.
pub(crate) fn current_turn_input(gate: &crate::runtime::RootTurnGate) -> Option<AutonomyTurnInput> {
    AUTONOMY_INPUT
        .try_with(Clone::clone)
        .ok()
        .filter(|input| Arc::ptr_eq(&input.owner.gate, gate))
}

/// Installs input classification only for this admitted turn and all same-task nested polling.
pub(crate) async fn scope_turn<F: Future>(input: AutonomyTurnInput, future: F) -> F::Output {
    AUTONOMY_INPUT.scope(input, future).await
}

/// A dropped turn retains the runtime reservation and marks it unusable instead of silently detaching.
pub(crate) struct OwnedTurnCleanup {
    owner: Arc<RunOwner>,
    finished: bool,
}

impl OwnedTurnCleanup {
    /// Arms cancellation cleanup before any turn work can be polled.
    pub(crate) fn new(owner: Arc<RunOwner>) -> Self {
        Self {
            owner,
            finished: false,
        }
    }

    /// A returned result still belongs to the run controller, which must settle effects before release.
    pub(crate) fn finish(&mut self) {
        self.finished = true;
    }
}

impl Drop for OwnedTurnCleanup {
    /// Drop cannot await a checkpoint; the retained owner therefore requires explicit recovery.
    fn drop(&mut self) {
        if !self.finished {
            self.owner.abandon();
        }
    }
}
