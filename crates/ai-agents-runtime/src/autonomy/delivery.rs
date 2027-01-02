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
    progress: DeliveryProgress,
    projection: Option<(WorkStatus, [u8; 32])>,
    conflict: bool,
}

#[derive(Default)]
pub(super) struct Book {
    slots: BTreeMap<Uuid, Selection>,
    // Jobs are never evicted from the bounded host. A superseded job cannot be adopted again.
    claimed: HashSet<WorkId>,
    recipient: Option<Arc<dyn DeliveryRecipient>>,
    connection: Option<Uuid>,
    max_attempts: u32,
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
    /// Supply the exact observed worker status (None for an unbound goal) to avoid racing a managed correction.
    /// A refused submission leaves the new goal unbound. Never fall back to an earlier success.
    pub fn delivery_goal(
        &self,
        previous: Option<(DeliveryGoal, Option<WorkStatus>)>,
        expires: Instant,
    ) -> Result<DeliveryGoal> {
        self.check()?;
        let mut book = self.delivery.lock();
        let registry = self.registry.lock();
        if registry.closed || expires <= Instant::now() {
            return Err(denied());
        }
        let old_job = previous
            .map(|(old, _)| book.selection(old).map(|s| s.job.clone()))
            .transpose()?
            .flatten();
        let guard = old_job.as_ref().map(|j| j.state.lock());
        let goal = match previous {
            Some((old, seen)) if guard.as_ref().map(|s| s.status) == seen => DeliveryGoal {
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
                progress: DeliveryProgress::Pending,
                projection: None,
                conflict: false,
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
    pub(in crate::autonomy) fn delivery_changes(&self) -> watch::Receiver<()> {
        self.changes.subscribe()
    }

    /// Attach one authenticated recipient. Reconnect with the original live authority and unchanged limit.
    /// The caller must authenticate each endpoint before calling this method and disconnect it on loss.
    pub fn connect_delivery(
        self: &Arc<Self>,
        recipient: Arc<dyn DeliveryRecipient>,
        max_attempts: u32,
    ) -> Result<DeliverySession> {
        self.chat.admit_idle_delivery(|| {
            self.check()?;
            let mut book = self.delivery.lock();
            if max_attempts == 0
                || self.registry.lock().closed
                || book.recipient.as_ref().is_some_and(|r| {
                    !Arc::ptr_eq(r, &recipient) || book.max_attempts != max_attempts
                })
                || !recipient.authorize(self.conversation, self.actor.as_deref(), None)
            {
                return Err(denied());
            }
            let connection = Uuid::new_v4();
            book.recipient = Some(recipient.clone());
            book.connection = Some(connection);
            book.max_attempts = max_attempts;
            self.changes.send_replace(());
            Ok(DeliverySession {
                host: self.clone(),
                recipient,
                connection,
            })
        })
    }
}

/// A trusted host binding, not a user-supplied identifier. Do not retain the work host strongly here.
/// Authorization must be bounded, nonblocking, non-reentrant and synchronized with external revocation.
pub trait DeliveryRecipient: Send + Sync {
    /// Opt in only if the terminal operator can see account-wide commitments, including non-visible jobs.
    fn allow_budget_inspection(&self) -> bool {
        false
    }

    /// Opt in to listing this exact status outside idle delivery, including while another prompt owns input.
    /// This additional restriction never replaces authorize. Do not block or reenter the host here.
    fn allow_inspection(&self, _work: WorkStatus) -> bool {
        false
    }
    /// Check the authenticated endpoint and conversation, plus disclosure of this exact work when supplied.
    fn authorize(
        &self,
        conversation: crate::ConversationInfo,
        actor: Option<&str>,
        work: Option<WorkStatus>,
    ) -> bool;

    /// Non-reused generation of the authorized representation. Advance before narrowing any report permission.
    /// A constant is appropriate only for immutable disclosures with all-or-nothing authorization.
    fn disclosure_revision(&self, work: WorkStatus) -> u64;

    /// Return only independently verified, permitted facts. Never forward a model claim, arguments or raw output.
    /// This pure projection runs outside locks and may be discarded after a concurrent change.
    fn report(&self, _work: WorkStatus, _outcome: &WorkOutcome) -> Option<String> {
        None
    }
}

/// A queued reference without content. The exact host status includes the worker revision and attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeliveryNotice {
    connection: Uuid,
    goal: DeliveryGoal,
    work: WorkStatus,
}

impl DeliveryNotice {
    /// Associate a notification with the host's selected goal without exporting the raw execution.
    pub fn goal(self) -> DeliveryGoal {
        self.goal
    }

    /// The observed source revision and attempt are for correlation, not disclosure authority.
    pub fn work(self) -> WorkStatus {
        self.work
    }
}

/// A single output admission, not evidence of rendering, receipt, success or approval.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeliveryAttempt {
    notice: DeliveryNotice,
    number: u32,
    report: bool,
    disclosure: u64,
}

impl DeliveryAttempt {
    /// Correlate a receipt with the exact selected work, not the next available notification.
    pub fn notice(self) -> DeliveryNotice {
        self.notice
    }

    /// Only a host-confirmed explanation counts as a report, even when the worker completed.
    pub fn includes_report(self) -> bool {
        self.report
    }
}

/// Per-result status. Display and explicit receipt are separate even on a successful terminal flush.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeliveryProgress {
    Pending,
    Attempted(DeliveryAttempt),
    Displayed(DeliveryAttempt),
    Acknowledged(DeliveryAttempt),
}

impl DeliveryProgress {
    // Each connection gets at most one attempt per result. A cleanup transition is a different disposition.
    fn next(self, notice: DeliveryNotice, limit: u32) -> Option<u32> {
        match self {
            Self::Pending => Some(1),
            Self::Attempted(a) | Self::Displayed(a) | Self::Acknowledged(a)
                if a.notice.work != notice.work =>
            {
                Some(1)
            }
            Self::Attempted(a) | Self::Displayed(a)
                if a.notice.connection != notice.connection && a.number < limit =>
            {
                Some(a.number + 1)
            }
            _ => None,
        }
    }
}

/// Non-consuming local observation. No prompt, report, delivery attempt or control token is exported.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct WorkObservation {
    pub work: WorkStatus,
    pub goal_revision: u64,
    /// Rotates when an independent attempt is replaced; never authorize another attempt by work ID alone.
    pub usage_scope: Uuid,
    disclosure: u64,
    pub receipt: ReceiptState,
    /// Only acknowledged managed pauses have a typed input request. No payload is included.
    pub pending: Option<crate::autonomy::TaskPendingKind>,
    pub active_millis: Option<u64>,
    pub expires_at: Option<chrono::DateTime<chrono::Utc>>,
    pub includes_report: Option<bool>,
    pub remaining: std::time::Duration,
}

impl WorkObservation {
    /// Compare independently authorized samples without treating decreasing time remaining as a new goal.
    pub fn same_projection(&self, other: &Self) -> bool {
        self.work == other.work
            && self.goal_revision == other.goal_revision
            && self.disclosure == other.disclosure
            && self.receipt == other.receipt
            && self.includes_report == other.includes_report
            && self.usage_scope == other.usage_scope
    }
}

/// Waiting for a worker is distinct from an unpresented terminal notice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReceiptState {
    NotReady,
    Pending,
    Attempted,
    Displayed,
    Acknowledged,
}

/// The sole live output connection to this host. Dropping it revokes pending notices, not execution.
pub struct DeliverySession {
    host: Arc<IndependentWorkHost>,
    recipient: Arc<dyn DeliveryRecipient>,
    connection: Uuid,
}

impl Drop for DeliverySession {
    // An old endpoint must not disconnect its successor.
    fn drop(&mut self) {
        self.disconnect();
    }
}

impl DeliverySession {
    /// Invalidate queued references on endpoint loss, even when the output queue retains handles.
    pub fn disconnect(&self) {
        let mut book = self.host.delivery.lock();
        if book.connection == Some(self.connection) {
            book.connection = None;
            self.host.changes.send_replace(());
        }
    }

    /// Reject installation on a different live runtime even when the agent and actor names match.
    pub fn belongs_to(&self, agent: &RuntimeAgent) -> bool {
        self.host.chat.same_runtime(agent)
    }

    /// Scope the embedding host's existing foreground driver without exporting a budget handle.
    pub async fn foreground<F: std::future::Future>(&self, work: F) -> F::Output {
        self.host.budget().scope(work).await
    }

    // Caller holds the book. Check the live endpoint on every read, including receipt processing.
    fn check(&self, book: &Book, work: Option<WorkStatus>) -> Result<()> {
        self.host.check()?;
        if book.connection != Some(self.connection)
            || self.host.registry.lock().closed
            || !self
                .recipient
                .authorize(self.host.conversation, self.host.actor.as_deref(), work)
        {
            return Err(denied());
        }
        Ok(())
    }

    // Check the exact source against authoritative state. A conflicting or stale reference cannot advance a cursor.
    fn resolve(&self, book: &Book, notice: DeliveryNotice) -> Result<Arc<Job>> {
        if notice.connection != self.connection {
            return Err(denied());
        }
        self.check(book, Some(notice.work))?;
        let selection = book.selection(notice.goal)?;
        if selection.conflict {
            return Err(denied());
        }
        let job = selection.job.clone().ok_or_else(denied)?;
        job.current()?;
        let state = job.state.lock();
        if state.status != notice.work
            || !state.stopped
            || !matches!(
                notice.work.phase,
                WorkPhase::Finished(_) | WorkPhase::RecoveryRequired
            )
        {
            return Err(denied());
        }
        drop(state);
        Ok(job)
    }

    /// Read aggregate commitments only under a separate account grant. Never expose the admission handle.
    pub fn observed_budget(&self) -> Option<crate::BudgetSnapshot> {
        self.host.chat.inspection_session().ok()?;
        let book = self.host.delivery.lock();
        self.check(&book, None).ok()?;
        self.recipient
            .allow_budget_inspection()
            .then(|| self.host.budget().snapshot())
    }

    /// Sample selected, individually authorized work for immediate local display only.
    /// Reinspect at each output boundary. The embedding host must serialize external revocation with output admission.
    /// A busy foreground may inspect status, but only idle presentation may disclose a report or consume an attempt.
    pub fn observations(&self) -> Result<Vec<WorkObservation>> {
        self.host.chat.inspection_session()?;
        let book = self.host.delivery.lock();
        self.check(&book, None)?;
        let mut rows = Vec::new();
        for slot in book.slots.values() {
            let Some(job) = &slot.job else { continue };
            if slot.conflict || Instant::now() >= slot.expires {
                continue;
            }
            let work = job.state.lock().status;
            if self.check(&book, Some(work)).is_err()
                || !self.recipient.allow_inspection(work)
                || job.current().is_err()
            {
                continue;
            }
            let disclosure = self.recipient.disclosure_revision(work);
            let state = job.state.lock();
            let Some(remaining) = slot.expires.checked_duration_since(Instant::now()) else {
                continue;
            };
            if state.status != work || remaining.is_zero() {
                continue;
            }
            let (receipt, includes_report) = if state.stopped
                && matches!(
                    work.phase,
                    WorkPhase::Finished(_) | WorkPhase::RecoveryRequired
                ) {
                let (receipt, attempt) = match slot.progress {
                    DeliveryProgress::Pending => (ReceiptState::Pending, None),
                    DeliveryProgress::Attempted(a) => (ReceiptState::Attempted, Some(a)),
                    DeliveryProgress::Displayed(a) => (ReceiptState::Displayed, Some(a)),
                    DeliveryProgress::Acknowledged(a) => (ReceiptState::Acknowledged, Some(a)),
                };
                match attempt {
                    Some(a) if a.notice.work == work && a.disclosure == disclosure => {
                        (receipt, Some(a.report))
                    }
                    Some(a) if a.notice.work == work => continue,
                    _ => (ReceiptState::Pending, None),
                }
            } else {
                (ReceiptState::NotReady, None)
            };
            let acknowledged = match &state.outcome {
                Some(WorkOutcome::Task(result))
                    if matches!(work.phase, WorkPhase::Paused | WorkPhase::Finished(_))
                        && result.run.objective_revision == work.objective_revision =>
                {
                    Some(&result.run)
                }
                _ => None,
            };
            rows.push(WorkObservation {
                pending: acknowledged
                    .filter(|_| work.phase == WorkPhase::Paused)
                    .and_then(|r| r.pending.as_ref().map(|p| p.kind)),
                active_millis: acknowledged.map(|r| r.clocks.active_millis),
                expires_at: acknowledged.and_then(|r| r.clocks.expires_at),
                work,
                goal_revision: slot.goal.revision,
                usage_scope: state.usage_scope,
                disclosure,
                receipt,
                includes_report,
                remaining,
            });
        }
        self.check(&book, None)?;
        self.host.chat.inspection_session()?;
        Ok(rows)
    }

    /// Return a current reference only at an idle boundary. Rescan all slots after coalescing or a gap.
    pub fn pending(&self) -> Result<Option<DeliveryNotice>> {
        self.host.chat.admit_idle_delivery(|| self.scan())
    }

    // The caller holds foreground admission, so one scan sees no interleaved conversation mutation.
    fn scan(&self) -> Result<Option<DeliveryNotice>> {
        let book = self.host.delivery.lock();
        self.check(&book, None)?;
        for selection in book.slots.values() {
            let Some(job) = &selection.job else { continue };
            let notice = DeliveryNotice {
                goal: selection.goal,
                connection: self.connection,
                work: job.state.lock().status,
            };
            if selection.progress.next(notice, book.max_attempts).is_some()
                && self.resolve(&book, notice).is_ok()
            {
                return Ok(Some(notice));
            }
        }
        Ok(None)
    }

    /// Poll outside foreground callbacks. Drop this wait on input, then subscribe again after the turn.
    pub async fn wait(&self) -> Result<DeliveryNotice> {
        let mut changes = self.host.delivery_changes();
        loop {
            match self.host.chat.try_idle_delivery(|| self.scan()) {
                Some(Ok(None)) => changes.changed().await.map_err(|_| denied())?,
                Some(Ok(Some(notice))) => return Ok(notice),
                Some(Err(error)) => return Err(error),
                None => {
                    self.check(&self.host.delivery.lock(), None)?;
                    tokio::select! {
                        _ = self.host.chat.delivery_boundary() => (),
                        change = changes.changed() => change.map_err(|_| denied())?,
                    }
                }
            }
        }
    }

    /// Resolve at the actual output boundary, not before queueing. Consume the returned text immediately.
    /// Output failure leaves an attempt unconfirmed. Neither the projection nor a retry drives a worker.
    pub fn present(&self, notice: DeliveryNotice) -> Result<(DeliveryAttempt, String)> {
        let job = self.host.chat.admit_idle_delivery(|| {
            let book = self.host.delivery.lock();
            let job = self.resolve(&book, notice)?;
            book.selection(notice.goal)?
                .progress
                .next(notice, book.max_attempts)
                .ok_or_else(denied)?;
            Ok((job, self.recipient.disclosure_revision(notice.work)))
        })?;
        let (job, disclosure) = job;
        let work = notice.work;
        let outcome = job.state.lock().outcome.clone();
        let report = match (work.phase, outcome.as_ref()) {
            (WorkPhase::Finished(_), Some(outcome)) if !work.correction_missed => {
                self.recipient.report(work, outcome).filter(|s| {
                    !s.trim().is_empty() && s.len() <= 1024 && !s.chars().any(char::is_control)
                })
            }
            _ => None,
        };
        let label = match work.phase {
            _ if work.correction_missed => "Goal change not applied".to_owned(),
            WorkPhase::Finished(status) => format!("Execution: {status:?}"),
            WorkPhase::RecoveryRequired => "Recovery required".to_owned(),
            _ => return Err(denied()),
        };
        let text = match &report {
            Some(detail) => format!("{label} - {detail}"),
            None => format!("{label} - no verified report"),
        };
        self.host.chat.admit_idle_delivery(|| {
            let mut book = self.host.delivery.lock();
            let job = self.resolve(&book, notice)?;
            let limit = book.max_attempts;
            let slot = book.slots.get_mut(&notice.goal.slot).ok_or_else(denied)?;
            let state = job.state.lock();
            if state.status != work
                || Instant::now() >= slot.expires
                || disclosure != self.recipient.disclosure_revision(work)
            {
                return Err(denied());
            }
            let number = slot.progress.next(notice, limit).ok_or_else(denied)?;
            // Preserve report identity across reconnect without retaining a second copy of private text.
            use sha2::{Digest, Sha256};
            let digest: [u8; 32] = Sha256::digest(text.as_bytes()).into();
            if slot
                .projection
                .is_some_and(|(old, hash)| old == work && hash != digest)
            {
                slot.conflict = true;
                return Err(denied());
            }
            slot.projection = Some((work, digest));
            let attempt = DeliveryAttempt {
                notice,
                number,
                report: report.is_some(),
                disclosure,
            };
            slot.progress = DeliveryProgress::Attempted(attempt);
            Ok((attempt, text))
        })
    }

    /// Revalidate even an admitted but not yet fully drawn notice before resizing or repainting.
    pub fn visible(&self, attempt: DeliveryAttempt) -> bool {
        if attempt.notice.connection != self.connection
            || attempt.disclosure != self.recipient.disclosure_revision(attempt.notice.work)
        {
            return false;
        }
        matches!(self.progress(attempt.notice.goal), Ok(DeliveryProgress::Attempted(old) | DeliveryProgress::Displayed(old) | DeliveryProgress::Acknowledged(old)) if old == attempt && attempt.disclosure == self.recipient.disclosure_revision(attempt.notice.work))
    }

    /// Return only still-authorized receipt state. This read never consumes a notice.
    pub fn progress(&self, goal: DeliveryGoal) -> Result<DeliveryProgress> {
        self.host.chat.admit_idle_delivery(|| {
            let book = self.host.delivery.lock();
            let slot = book.selection(goal)?;
            let job = slot.job.as_ref().ok_or_else(denied)?;
            let work = job.state.lock().status;
            self.resolve(
                &book,
                DeliveryNotice {
                    connection: self.connection,
                    goal,
                    work,
                },
            )?;
            Ok(if slot.projection.is_some_and(|(old, _)| old != work) {
                DeliveryProgress::Pending
            } else {
                slot.progress
            })
        })
    }

    /// Record confirmed presentation of this exact attempt. This is not a recipient ACK.
    pub fn displayed(&self, attempt: DeliveryAttempt) -> Result<()> {
        self.advance(attempt, false)
    }

    /// Accept only an explicit authenticated receipt after presentation, never a stream cursor or flush.
    pub fn acknowledge(&self, attempt: DeliveryAttempt) -> Result<()> {
        self.advance(attempt, true)
    }

    // Serialize concurrent receipts and reject reordered, stale or unrelated attempts.
    fn advance(&self, attempt: DeliveryAttempt, ack: bool) -> Result<()> {
        self.host.chat.admit_idle_delivery(|| {
            let mut book = self.host.delivery.lock();
            self.resolve(&book, attempt.notice)?;
            if attempt.disclosure != self.recipient.disclosure_revision(attempt.notice.work) {
                return Err(denied());
            }
            let slot = book
                .slots
                .get_mut(&attempt.notice.goal.slot)
                .ok_or_else(denied)?;
            let expected = if ack {
                DeliveryProgress::Displayed(attempt)
            } else {
                DeliveryProgress::Attempted(attempt)
            };
            let next = if ack {
                DeliveryProgress::Acknowledged(attempt)
            } else {
                DeliveryProgress::Displayed(attempt)
            };
            if slot.progress != expected && slot.progress != next {
                return Err(denied());
            }
            slot.progress = next;
            Ok(())
        })
    }
}
