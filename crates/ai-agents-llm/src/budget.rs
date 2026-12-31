//! Host-owned limits shared by explicitly scoped, same-process invocations.
//! The shared reservation is additional to the task journal, never a replacement for its authority.

use crate::{InvocationBounds, LLMError};
use ai_agents_core::autonomy::{ProviderCostBound, ProviderCostSettlement};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::future::Future;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

/// Optional host policy. Omission means unlimited; zero denies consumption of that resource.
/// The active clock measures the union of live scope intervals, not summed CPU or worker time.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SharedBudgetLimits {
    pub max_llm_calls: Option<u64>,
    pub max_tool_calls: Option<u64>,
    /// Commands also consume a tool call.
    pub max_command_calls: Option<u64>,
    /// Strict provider cost in millionths of a US dollar. Requires a verified quote even for free calls.
    pub max_micro_usd: Option<u64>,
    pub max_active_seconds: Option<u64>,
    /// Runs from budget construction, including human waits and gaps between requests.
    pub max_wall_seconds: Option<u64>,
}

/// Aggregate only. Counts include outstanding admissions. Unknown charges are protected, not reported as bills.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct BudgetSnapshot {
    pub llm_calls: u64,
    pub tool_calls: u64,
    pub command_calls: u64,
    pub reserved_micro_usd: u64,
    pub settled_micro_usd: u64,
    pub uncertain_micro_usd: u64,
    pub uncertain_calls: u64,
    pub remaining_micro_usd: Option<u64>,
    pub remaining_active: Option<Duration>,
    pub remaining_wall: Option<Duration>,
}

#[derive(Default)]
struct State {
    totals: BudgetSnapshot,
    prices: BTreeMap<String, String>,
    active: usize,
    since: Option<Instant>,
    elapsed: Duration,
}

struct Account {
    limits: SharedBudgetLimits,
    wall: Option<InvocationBounds>,
    state: Mutex<State>,
}

/// Clone the live handle to share a budget. Names, actors, snapshots and resets do not create balances.
#[derive(Clone)]
pub struct SharedBudget(Arc<Account>);

impl SharedBudget {
    /// Start one independent host account. Reject deadlines that cannot be represented on this host.
    pub fn new(limits: SharedBudgetLimits) -> Result<Self, LLMError> {
        let wall = limits
            .max_wall_seconds
            .map(|seconds| {
                let duration = Duration::from_secs(seconds);
                let overflow = || LLMError::Config("shared budget deadline overflow".into());
                Ok::<_, LLMError>(InvocationBounds::new(
                    SystemTime::now()
                        .checked_add(duration)
                        .ok_or_else(overflow)?,
                    Instant::now().checked_add(duration).ok_or_else(overflow)?,
                ))
            })
            .transpose()?;
        Ok(Self(Arc::new(Account {
            limits,
            wall,
            state: Mutex::default(),
        })))
    }

    /// Poll the complete operation here, including stream consumption. Nested scopes can only narrow limits.
    pub async fn scope<F: Future>(&self, future: F) -> F::Output {
        BudgetScope(Arc::from([self.clone()])).scope(future).await
    }

    /// Read current commitments without depending on retained observability events.
    pub fn snapshot(&self) -> BudgetSnapshot {
        let state = self.0.state.lock();
        let mut totals = state.totals;
        totals.remaining_micro_usd = self.0.limits.max_micro_usd.map(|limit| {
            limit
                - totals.settled_micro_usd
                - totals.reserved_micro_usd
                - totals.uncertain_micro_usd
        });
        totals.remaining_wall = self.0.wall.map(|wall| wall.remaining());
        totals.remaining_active = self.0.limits.max_active_seconds.map(|seconds| {
            Duration::from_secs(seconds)
                .saturating_sub(state.elapsed)
                .saturating_sub(state.since.map_or(Duration::ZERO, |at| at.elapsed()))
        });
        totals
    }

    // Lock only for the compare-and-reserve. No provider, journal or host callback runs under this lock.
    fn reserve(&self, request: Resource<'_>) -> Result<Hold, LLMError> {
        let mut state = self.0.state.lock();
        let limits = self.0.limits;
        let mut next = state.totals;
        let increment = |used: u64, max: Option<u64>, resource: &str| {
            used.checked_add(1)
                .filter(|n| max.is_none_or(|m| *n <= m))
                .ok_or_else(|| LLMError::Config(format!("shared budget exhausted: {resource}")))
        };
        let kind = match request {
            Resource::Tool(command) => {
                next.tool_calls = increment(next.tool_calls, limits.max_tool_calls, "tool calls")?;
                if command {
                    next.command_calls =
                        increment(next.command_calls, limits.max_command_calls, "commands")?;
                }
                Kind::Tool(command)
            }
            Resource::Model(quote) => {
                next.llm_calls = increment(next.llm_calls, limits.max_llm_calls, "model calls")?;
                let mut maximum = 0;
                if let Some(limit) = limits.max_micro_usd {
                    let bound = quote.ok_or_else(|| {
                        LLMError::Config("shared budget requires a provider quote".into())
                    })?;
                    maximum = bound.max_micro_usd;
                    let free = limit
                        - next.settled_micro_usd
                        - next.uncertain_micro_usd
                        - next.reserved_micro_usd;
                    if maximum > free {
                        return Err(LLMError::Config(
                            "shared budget exhausted: provider cost".into(),
                        ));
                    }
                    let price = state
                        .prices
                        .entry(bound.provider_identity.clone())
                        .or_insert_with(|| bound.pricing_identity.clone());
                    if price != &bound.pricing_identity {
                        return Err(LLMError::Config(
                            "shared budget pricing identity changed".into(),
                        ));
                    }
                    next.reserved_micro_usd += maximum;
                }
                Kind::Model(maximum)
            }
        };
        state.totals = next;
        Ok(Hold {
            budget: self.clone(),
            kind,
            outcome: Outcome::Unused,
        })
    }
}

#[derive(Clone, Copy)]
enum Resource<'a> {
    Model(Option<&'a ProviderCostBound>),
    Tool(bool),
}
enum Kind {
    Model(u64),
    Tool(bool),
}
enum Outcome {
    Unused,
    Dispatched,
    Settled(u64),
}
struct Hold {
    budget: SharedBudget,
    kind: Kind,
    outcome: Outcome,
}

impl Drop for Hold {
    // A move-only hold has exactly one resolution, including on cancellation and failed acknowledgement.
    fn drop(&mut self) {
        let mut state = self.budget.0.state.lock();
        let totals = &mut state.totals;
        match self.kind {
            Kind::Tool(command) if matches!(self.outcome, Outcome::Unused) => {
                totals.tool_calls -= 1;
                totals.command_calls -= u64::from(command);
            }
            Kind::Tool(_) => (),
            Kind::Model(maximum) => {
                totals.reserved_micro_usd -= maximum;
                match self.outcome {
                    Outcome::Unused => totals.llm_calls -= 1,
                    Outcome::Dispatched => {
                        totals.uncertain_calls += 1;
                        totals.uncertain_micro_usd += maximum;
                    }
                    Outcome::Settled(cost) => totals.settled_micro_usd += cost,
                }
            }
        }
    }
}

/// Internal execution binding retained by workers and paused runs. It grants no operation.
#[doc(hidden)]
#[derive(Default, Clone)]
pub struct BudgetScope(Arc<[SharedBudget]>);

tokio::task_local! { static CURRENT: BudgetScope; }

struct Active(BudgetScope);
impl Drop for Active {
    fn drop(&mut self) {
        for budget in self.0.0.iter() {
            let mut state = budget.0.state.lock();
            state.active -= 1;
            if state.active == 0
                && let Some(at) = state.since.take()
            {
                state.elapsed = state.elapsed.saturating_add(at.elapsed());
            }
        }
    }
}

impl BudgetScope {
    /// Retain only live handles, never an exported balance or provider grant.
    pub fn capture() -> Self {
        CURRENT.try_with(Clone::clone).unwrap_or_default()
    }

    /// True for an ordinary operation without an installed shared ceiling.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Bring inherited accounts back into scope without replacing a narrower caller's budget.
    pub async fn scope<F: Future>(&self, future: F) -> F::Output {
        if self.is_empty() {
            return future.await;
        }
        let mut all = Self::capture().0.to_vec();
        let before = all.len();
        for budget in self.0.iter() {
            if !all.iter().any(|old| Arc::ptr_eq(&old.0, &budget.0)) {
                all.push(budget.clone());
            }
        }
        if all.len() == before {
            return future.await;
        }
        let mut wall: Option<InvocationBounds> = None;
        for budget in &all[before..] {
            let mut state = budget.0.state.lock();
            if state.active == 0 {
                state.since = Some(Instant::now());
            }
            state.active += 1;
            if let Some(bound) = budget.0.wall {
                wall = Some(wall.map_or(bound, |old| old.intersect(bound)));
            }
        }
        let _active = Active(Self(Arc::from(&all[before..])));
        CURRENT
            .scope(
                Self(all.into()),
                crate::scope_invocation_bounds(wall, future),
            )
            .await
    }

    /// The strictest live time limit wins. Paused time consumes wall but not active time.
    pub fn remaining(&self) -> Option<Duration> {
        self.0
            .iter()
            .flat_map(|budget| {
                let view = budget.snapshot();
                [view.remaining_wall, view.remaining_active]
                    .into_iter()
                    .flatten()
            })
            .min()
    }

    /// A priced shared limit must also be visible to provider adapters and child admission.
    pub fn priced(&self) -> bool {
        self.0.iter().any(|b| b.0.limits.max_micro_usd.is_some())
    }

    fn reserve(&self, resource: Resource<'_>) -> Result<Reservation, LLMError> {
        if self.remaining().is_some_and(|time| time.is_zero()) {
            return Err(LLMError::Config("shared budget deadline exceeded".into()));
        }
        // A failed inner reservation drops every earlier, still unused hold before returning.
        self.0
            .iter()
            .map(|b| b.reserve(resource))
            .collect::<Result<Vec<_>, _>>()
            .map(Reservation)
    }

    pub(crate) fn model(&self, bound: Option<&ProviderCostBound>) -> Result<Reservation, LLMError> {
        self.reserve(Resource::Model(bound))
    }

    /// Reserve both counters together before the local task journal can admit an effect.
    pub fn tool(&self, command: bool) -> Result<ToolReservation, LLMError> {
        self.reserve(Resource::Tool(command)).map(ToolReservation)
    }
}

/// Private, single-use debit for an actual tool body, including retries but not resumed messages.
#[doc(hidden)]
pub struct ToolReservation(Reservation);
impl ToolReservation {
    /// Consume only after all synchronous checks, immediately before polling the implementation.
    pub fn dispatch(mut self) {
        self.0.dispatch();
    }
}

pub(crate) struct Reservation(Vec<Hold>);
impl Reservation {
    pub(crate) fn dispatch(&mut self) {
        for hold in &mut self.0 {
            hold.outcome = Outcome::Dispatched;
        }
    }

    // Called only after request-bound validation and success of the original admission's settlement.
    pub(crate) fn settle(mut self, receipt: Option<&ProviderCostSettlement>) {
        for hold in &mut self.0 {
            if hold.budget.0.limits.max_micro_usd.is_none() {
                hold.outcome = Outcome::Settled(0);
            } else if let Some(receipt) = receipt {
                hold.outcome = Outcome::Settled(receipt.charged_micro_usd);
            }
        }
    }
}
