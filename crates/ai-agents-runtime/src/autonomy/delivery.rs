//! Selection belongs to the foreground. Only the original live worker can establish an outcome.
use super::*;
use std::{collections::HashSet, time::Instant};

/// An opaque compare-and-replace token for one logical request, not a worker or access grant.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeliveryGoal {
    slot: Uuid,
    revision: u64,
}

struct Selection {
    goal: DeliveryGoal,
    first_new_job: usize,
    expires: Instant,
    job: Option<Arc<Job>>,
}

#[derive(Default)]
pub(super) struct Book {
    slots: BTreeMap<Uuid, Selection>,
    // Jobs are never evicted from the bounded host. A superseded job cannot be adopted again.
    claimed: HashSet<WorkId>,
}

impl Book {
    // Compare both the logical request and its exact revision before using any retained state.
    fn selection(&self, goal: DeliveryGoal) -> Result<&Selection> {
        self.slots
            .get(&goal.slot)
            .filter(|s| s.goal == goal && Instant::now() < s.expires)
            .ok_or_else(denied)
    }
}

impl IndependentWorkHost {
    /// Confirm a new logical request or supersede the exact previous goal before submitting its replacement.
    /// A refused submission leaves the new goal unbound. Never fall back to an earlier success.
    pub fn delivery_goal(
        &self,
        previous: Option<DeliveryGoal>,
        expires: Instant,
    ) -> Result<DeliveryGoal> {
        self.check()?;
        let mut book = self.delivery.lock();
        let registry = self.registry.lock();
        if registry.closed || expires <= Instant::now() {
            return Err(denied());
        }
        let goal = match previous {
            Some(old) if book.slots.get(&old.slot).is_some_and(|s| s.goal == old) => DeliveryGoal {
                slot: old.slot,
                revision: old.revision.checked_add(1).ok_or_else(denied)?,
            },
            None if book.slots.len() < self.capacity => DeliveryGoal {
                slot: Uuid::new_v4(),
                revision: 0,
            },
            _ => return Err(denied()),
        };
        book.slots.insert(
            goal.slot,
            Selection {
                goal,
                first_new_job: registry.jobs.len(),
                expires,
                job: None,
            },
        );
        self.changes.send_replace(());
        Ok(goal)
    }

    /// Select a fresh accepted job once. Managed corrections stay on that job and require its normal Continue.
    /// Only a trusted submitter may associate an execution with the intent it actually implements.
    pub fn bind_delivery(&self, goal: DeliveryGoal, id: WorkId) -> Result<()> {
        let job = self.job(id)?;
        job.current()?;
        let mut book = self.delivery.lock();
        let selection = book.selection(goal)?;
        if let Some(old) = &selection.job {
            return if Arc::ptr_eq(old, &job) {
                Ok(())
            } else {
                Err(denied())
            };
        }
        if job.ordinal < selection.first_new_job || !book.claimed.insert(id) {
            return Err(denied());
        }
        book.slots.get_mut(&goal.slot).ok_or_else(denied)?.job = Some(job);
        self.changes.send_replace(());
        Ok(())
    }

    /// Read a trusted host snapshot, never an authorization to render it. None means no accepted replacement.
    pub fn delivery_status(&self, goal: DeliveryGoal) -> Result<Option<WorkStatus>> {
        self.check()?;
        let job = self.delivery.lock().selection(goal)?.job.clone();
        let Some(job) = job else { return Ok(None) };
        job.current()?;
        let book = self.delivery.lock();
        book.selection(goal)?;
        Ok(Some(job.state.lock().status))
    }

    /// Subscribe before reading snapshots. Every wakeup invalidates the scan, never just one job.
    /// Only the trusted host may observe this signal; it is neither an event log nor a receipt.
    pub fn delivery_changes(&self) -> watch::Receiver<()> {
        self.changes.subscribe()
    }
}
