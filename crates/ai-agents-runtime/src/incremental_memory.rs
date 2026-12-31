//! Personal maintenance consumes committed operator turns, not positions in the compacted transcript.
use super::*;
use ai_agents_core::KeyFact;
use ai_agents_relationships::RelationshipUpdate;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

pub(crate) const MAX_TURNS: usize = 256;
const MAX_BYTES: usize = 1024 * 1024;

// Only a successful root write opens a draft. It is not eligible for extraction until root finalization.
#[derive(Default)]
pub(crate) struct Capture(RwLock<Option<Draft>>);

#[derive(Default, Serialize, Deserialize, Clone)]
struct Draft {
    messages: Vec<ChatMessage>,
    bytes: usize,
    overflow: bool,
    actor: String,
    run: Option<String>,
}

impl Capture {
    // A new admission discards any unsealed input from a failed or dropped stream.
    pub(super) fn begin(&self, actor: Option<String>, run: Option<String>) {
        *self.0.write() = actor.map(|actor| Draft {
            actor,
            run,
            ..Default::default()
        });
    }

    // Automatic entry transfers only the original committed operator input, never a tool or assistant reply.
    pub(super) fn promote(&self, owner: &crate::autonomy::RunOwner) {
        let mut draft = self.0.write();
        if let Some(d) = draft.as_mut() {
            if Some(&d.actor) != owner.actor_id.as_ref() {
                *draft = None;
                return;
            }
            d.run = Some(owner.run_id.clone());
            d.messages.truncate(1);
        }
    }

    // A suspended task still owns its draft after its stack frame unwinds. Ordinary cancellation has no such owner.
    pub(super) fn end_dispatch(&self) {
        let mut draft = self.0.write();
        if draft.as_ref().is_some_and(|d| d.run.is_none()) {
            *draft = None;
        }
    }

    // Only an existing unsealed objective may cross a controller-only finalization boundary.
    pub(super) fn owned_by(&self, owner: &crate::autonomy::RunOwner) -> bool {
        self.0.read().as_ref().is_some_and(|d| {
            !d.messages.is_empty()
                && d.run.as_ref() == Some(&owner.run_id)
                && owner.actor_id.as_ref() == Some(&d.actor)
        })
    }

    // Do not clone tool replay blobs or controller-generated questions into private memory.
    pub(crate) fn project(&self, message: &ChatMessage, root: bool) -> Option<ChatMessage> {
        let capture = self.0.read();
        let draft = capture.as_ref()?;
        if draft.overflow
            || (!root
                && (draft.run.is_some()
                    || draft.messages.is_empty()
                    || message.provenance.is_some()
                    || matches!(
                        message.role,
                        ai_agents_core::Role::User | ai_agents_core::Role::System
                    )))
        {
            return None;
        }
        let mut readable = message.clone();
        if !root {
            match native_readable_projection(&message.content) {
                Ok(content) => readable.content = content,
                Err(_) => {
                    drop(capture);
                    if let Some(draft) = self.0.write().as_mut() {
                        draft.overflow = true;
                    }
                    return None;
                }
            }
        }
        Some(readable)
    }

    // Publish only after the backing memory acknowledged this write, even if it evicted an earlier message.
    pub(crate) fn committed(&self, message: ChatMessage) {
        if let Some(draft) = self.0.write().as_mut() {
            draft.bytes = draft.bytes.saturating_add(message.content.len() + 128);
            if draft.bytes > MAX_BYTES {
                draft.overflow = true;
            } else {
                draft.messages.push(message);
            }
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
struct Turn {
    id: Uuid,
    actor: String,
    span: Uuid,
    run: Option<String>,
    messages: Vec<ChatMessage>,
    facts: bool,
    relationship: bool,
    #[serde(default)]
    saved: bool,
    #[serde(skip)]
    proposal: Option<(Vec<Uuid>, Vec<KeyFact>)>,
    #[serde(skip)]
    applied: Option<RelationshipUpdate>,
}

#[derive(Default)]
pub(super) struct Pending {
    turns: Vec<Turn>,
    // Reference material is never an outstanding target and is not exported into the next span.
    reference: Option<(Uuid, Vec<ChatMessage>)>,
}

type Inbox = Arc<RwLock<Pending>>;

// A scheduled job owns the original inbox even if reset or restoration installs a replacement.
#[derive(Clone)]
struct Range {
    inbox: Inbox,
    actor: String,
    ids: Vec<Uuid>,
    storage: Option<Arc<dyn AgentStorage>>,
    agent: String,
}

// Errors must not include personal message contents or proposed facts.
fn invalid(reason: &str) -> AgentError {
    AgentError::MemoryError(reason.to_owned())
}

impl Pending {
    // Raw snapshot paths have no receipt store; only drained work can cross that boundary.
    pub(super) fn is_empty(&self) -> bool {
        self.turns.is_empty()
    }

    // An acknowledged actor deletion also removes retries from earlier spans of the same actor.
    pub(super) fn forget(&mut self, actor: &str) {
        self.turns.retain(|t| t.actor != actor);
        self.reference = None;
    }

    // Keep bounded state without truncating an admitted input to make the next one fit.
    fn push(&mut self, turn: Turn) -> Result<()> {
        let bytes = self
            .turns
            .iter()
            .chain(std::iter::once(&turn))
            .flat_map(|t| &t.messages)
            .fold(0usize, |n, m| n.saturating_add(m.content.len() + 128));
        if self.turns.len() >= MAX_TURNS || bytes > MAX_BYTES {
            return Err(invalid(
                "pending actor memory capacity exceeded; input not admitted",
            ));
        }
        self.turns.push(turn);
        Ok(())
    }
}

impl Range {
    // Selection happens after same-key predecessors settle. Never widen to a later input or another actor.
    fn selected(&self, facts: bool) -> Vec<Turn> {
        self.inbox
            .read()
            .turns
            .iter()
            .filter(|t| {
                t.actor == self.actor
                    && self.ids.contains(&t.id)
                    && if facts { t.facts } else { t.relationship }
            })
            .cloned()
            .collect()
    }

    // Fence a saved batch before a possibly ambiguous write. A failed receipt must not enable blind replay.
    async fn receipt(&self, turns: &[Turn], facts: bool, done: bool) -> Result<()> {
        let ids: Vec<_> = turns
            .iter()
            .filter(|t| t.saved)
            .map(|t| t.id.to_string())
            .collect();
        if !ids.is_empty() {
            crate::autonomy::work::maintenance_effect();
            self.storage
                .as_ref()
                .ok_or_else(|| invalid("pending session storage is missing"))?
                .settle_memory_inputs(&self.agent, &self.actor, &ids, facts, done)
                .await?;
        }
        Ok(())
    }

    // Remove only the exact target after the consumer's required acknowledgements, before asynchronous hooks.
    async fn finish(&self, turns: &[Turn], facts: bool) -> Result<()> {
        self.receipt(turns, facts, true).await?;
        let mut pending = self.inbox.write();
        for t in &mut pending.turns {
            if turns.iter().any(|v| v.id == t.id) {
                if facts {
                    t.facts = false;
                    t.proposal = None;
                } else {
                    t.relationship = false;
                    t.applied = None;
                }
            }
        }
        pending.turns.retain(|t| t.facts || t.relationship);
        Ok(())
    }
}

impl RuntimeAgent {
    // Once an acknowledged owner is retired its inputs cannot be charged to an unrelated later task.
    pub(super) fn retire_personal_run(&self, owner: &crate::autonomy::RunOwner) {
        let mut draft = self.capture.0.write();
        if draft
            .as_ref()
            .is_some_and(|d| d.run.as_ref() == Some(&owner.run_id))
        {
            *draft = None;
        }
        self.pending
            .read()
            .write()
            .turns
            .retain(|turn| turn.run.as_ref() != Some(&owner.run_id));
    }

    // Background completions retain their old generation, never a pointer to the replacement inbox.
    pub(super) fn detach_pending(&self) {
        self.capture.begin(None, None);
        *self.pending.write() = Default::default();
    }

    // A prepared task pause may occur after the operator write but before a final response.
    pub(super) fn checkpoint_personal_input(&self, session: &mut Value) -> Result<()> {
        if let Some(draft) = self
            .capture
            .0
            .read()
            .as_ref()
            .filter(|d| d.run.is_some() && !d.messages.is_empty())
        {
            session["personal_draft"] = serde_json::to_value(draft)?;
        }
        // Ordinary pending batches stay with their conversation, not a task journal or another run's budget.
        let owner = self.autonomy_owner.read().clone();
        let turns: Vec<_> = self
            .pending
            .read()
            .read()
            .turns
            .iter()
            .filter(|t| {
                owner.as_ref().is_some_and(|o| {
                    t.run.as_ref() == Some(&o.run_id) && Some(&t.actor) == o.actor_id.as_ref()
                })
            })
            .cloned()
            .collect();
        if !turns.is_empty() {
            if turns
                .iter()
                .any(|t| t.proposal.is_some() || t.applied.is_some())
            {
                return Err(invalid("cannot checkpoint unsettled actor writes"));
            }
            session["personal_turns"] = serde_json::to_value(turns)?;
        }
        Ok(())
    }

    // Checkpoint data is usable only inside the separately admitted reconstruction path.
    pub(super) fn restore_personal_input(
        &self,
        session: &Value,
        run: &str,
        actor: Option<&str>,
    ) -> Result<()> {
        let mut pending = Pending::default();
        if let Some(value) = session.get("personal_turns") {
            for turn in serde_json::from_value::<Vec<Turn>>(value.clone())? {
                if turn.run.as_deref() != Some(run)
                    || Some(turn.actor.as_str()) != actor
                    || turn.saved
                {
                    return Err(invalid("wrong pending task owner"));
                }
                pending.push(turn)?;
            }
        }
        let draft: Option<Draft> = session
            .get("personal_draft")
            .cloned()
            .map(serde_json::from_value)
            .transpose()?;
        if draft.as_ref().is_some_and(|d| {
            d.run.as_deref() != Some(run)
                || Some(d.actor.as_str()) != actor
                || d.overflow
                || d.messages.iter().any(|m| {
                    m.provenance
                        .as_ref()
                        .is_some_and(|p| !p.operator_input || p.run_id != run)
                })
                || d.messages.len() != 1
                || d.messages[0].role != ai_agents_core::Role::User
                || d.messages[0].content.len() > MAX_BYTES
        }) {
            return Err(invalid("invalid pending task input"));
        }
        *self.capture.0.write() = draft;
        *self.pending.write() = Arc::new(RwLock::new(pending));
        Ok(())
    }

    // Named snapshots may include only settled, single-actor work; no callbacks run during save.
    pub(super) fn pending_session_inputs(&self, actor: Option<&str>) -> Result<Vec<Value>> {
        if self.background_maintenance.unfinished_count() != 0 {
            return Err(invalid("settle background maintenance before saving"));
        }
        let inbox = self.pending.read().clone();
        let mut pending = inbox.write();
        if !pending.turns.is_empty() && !self.storage().is_some_and(|s| s.supports_session_inputs())
        {
            return Err(invalid(
                "flush pending memory before saving on this backend",
            ));
        }
        if pending.turns.iter().any(|t| {
            t.run.is_some()
                || Some(t.actor.as_str()) != actor
                || t.applied.is_some()
                || t.proposal.is_some()
        }) {
            return Err(invalid(
                "settle pending actor inputs before saving this session",
            ));
        }
        pending
            .turns
            .iter_mut()
            .map(|t| {
                // Even a cancelled save might have committed, so include this ID in subsequent settlement.
                t.saved = true;
                Ok(serde_json::to_value(t)?)
            })
            .collect()
    }

    // Never infer a private author from the visible transcript, a legacy count or the storage name.
    pub(super) fn decode_session_inputs(
        &self,
        values: Vec<Value>,
        actor: Option<&str>,
    ) -> Result<Inbox> {
        let mut pending = Pending::default();
        for value in values {
            let mut turn: Turn = serde_json::from_value(value)?;
            if Some(turn.actor.as_str()) != actor
                || turn.run.is_some()
                || turn
                    .messages
                    .first()
                    .is_none_or(|m| m.role != ai_agents_core::Role::User)
                || turn.messages.iter().any(|m| m.provenance.is_some())
                || (turn.facts && !self.automatic_facts())
                || (turn.relationship
                    && !self
                        .relationship_manager
                        .as_ref()
                        .is_some_and(|m| m.config().auto_update.enabled))
            {
                return Err(invalid(
                    "saved actor input cannot be bound to this consumer",
                ));
            }
            turn.saved = true;
            pending.push(turn)?;
        }
        Ok(Arc::new(RwLock::new(pending)))
    }

    // Construction binds the prepared declaration without changing stable FactsConfig literals.
    pub(crate) fn set_fact_interval(&mut self, turns: usize) {
        self.fact_interval = turns;
    }

    /// Number of committed ordinary actor turns per automatic facts batch.
    pub fn fact_interval(&self) -> usize {
        self.fact_interval
    }

    // Enable temporary write capture only when at least one automatic consumer is installed.
    pub(super) fn begin_personal_turn(&self) {
        let input = crate::autonomy::current_turn_input(&self.root_turn_gate);
        let enabled = self.effective_actor_id().is_some()
            && !input.as_ref().is_some_and(|i| i.controller_only())
            && (self.automatic_facts()
                || self
                    .relationship_manager
                    .as_ref()
                    .is_some_and(|m| m.config().auto_update.enabled));
        self.capture.begin(
            self.effective_actor_id().filter(|_| enabled),
            input.map(|i| i.owner.run_id.clone()),
        );
    }

    // Loading an existing actor store without an extractor must not accumulate raw input.
    fn automatic_facts(&self) -> bool {
        self.facts_config
            .as_ref()
            .is_some_and(|c| c.enabled && c.auto_extract)
            && self.fact_extractor.read().is_some()
    }

    // Redispatch and controller-only work never seal a second copy of an operator turn.
    pub(super) fn seal_personal_turn(&self) -> Result<()> {
        let Some(draft) = self.capture.0.write().take() else {
            return Ok(());
        };
        if draft.overflow {
            return Err(invalid("actor input exceeds the pending memory limit"));
        }
        if draft.messages.is_empty() {
            return Ok(());
        }
        let actor = self
            .effective_actor_id()
            .ok_or_else(|| invalid("actor unavailable at commit"))?;
        let window = self.actor_window.read();
        if window.owner.as_ref() != Some(&actor) {
            return Err(invalid("actor changed before commit"));
        }
        let run = crate::autonomy::current_turn_input(&self.root_turn_gate)
            .map(|i| i.owner.run_id.clone());
        if draft.run != run || draft.actor != actor {
            return Err(invalid("actor input owner changed"));
        }
        let turn = Turn {
            id: Uuid::new_v4(),
            actor,
            span: window.span,
            run,
            messages: draft.messages,
            facts: self.automatic_facts(),
            relationship: self
                .relationship_manager
                .as_ref()
                .is_some_and(|m| m.config().auto_update.enabled),
            proposal: None,
            applied: None,
            saved: false,
        };
        self.pending.read().write().push(turn)
    }

    // Capturing eligible IDs freezes both the upper bound and the actual inbox generation, not a message count.
    fn personal_range(&self, actor: String) -> Range {
        let run = crate::autonomy::current_turn_input(&self.root_turn_gate)
            .map(|i| i.owner.run_id.clone());
        let inbox = self.pending.read().clone();
        let ids = inbox
            .read()
            .turns
            .iter()
            .filter(|t| t.actor == actor && t.run == run)
            .map(|t| t.id)
            .collect();
        Range {
            inbox,
            actor,
            ids,
            storage: self.storage.read().clone(),
            agent: self.info.id.clone(),
        }
    }

    /// Drain outstanding automatic input for the current actor without re-extracting recent history.
    /// A new drain checks the current host's shared budget bindings; it does not enter a managed run.
    pub async fn flush_pending_memory(&self) -> Result<()> {
        let _gate = self
            .root_turn_gate
            .try_lock()
            .map_err(|_| invalid("session busy"))?;
        let _lease = self
            .autonomy_mutations
            .try_read()
            .map_err(|_| invalid("runtime busy"))?;
        self.check_autonomy_operation()?;
        self.check_shared_maintenance()?;
        let actor = self
            .effective_actor_id()
            .ok_or_else(|| invalid("actor required"))?;
        if self.background_maintenance.has_pending_scope(&actor) {
            return Err(invalid("settle background maintenance first"));
        }
        let facts = self.process_facts(false, true).await;
        let relationships = if self
            .relationship_manager
            .as_ref()
            .is_some_and(|m| m.config().auto_update.enabled)
        {
            self.process_relationships(false).await
        } else {
            Ok(())
        };
        facts.and(relationships)
    }

    // Both inline and queued modes execute the same consumer, with only the scheduling boundary differing.
    pub(super) async fn process_facts(&self, background: bool, force: bool) -> Result<()> {
        if !self.automatic_facts() {
            return Ok(());
        }
        let Some(actor) = self.effective_actor_id() else {
            return Ok(());
        };
        let purpose = RuntimeTaskPurpose::PostTurnFacts;
        let managed = crate::autonomy::current_execution().is_some();
        if managed && background {
            self.flush_background_tasks_for_actor_purpose(&actor, purpose)
                .await?;
        }
        let range = self.personal_range(actor.clone());
        if range.ids.is_empty() {
            return Ok(());
        }
        let key = MaintenanceSequenceKey::actor(self.info.id.clone(), actor, purpose);
        let interval = if force || managed {
            1
        } else {
            self.fact_interval
        };
        let extractor = self
            .fact_extractor
            .read()
            .clone()
            .ok_or_else(|| invalid("fact extractor unavailable"))?;
        let categories = self
            .facts_config
            .as_ref()
            .unwrap()
            .custom_categories
            .clone();
        let store = self.fact_store.read().clone();
        let cache = self.actor_facts_cache.clone();
        let hooks = self.hooks.clone();
        let retention = self.fact_retention_days();
        let run = async move {
            let mut batch_started = false;
            loop {
                let mut turns = range.selected(true);
                let Some(first) = turns.first() else {
                    return Ok(());
                };
                let span = first.span;
                let retry = first.proposal.clone();
                let retrying = retry.is_some();
                if !batch_started && retry.is_none() && turns.len() < interval {
                    return Ok(());
                }
                // A prior span can drain on return but must never share a prompt with the new span.
                let length = turns.iter().take_while(|t| t.span == span).count();
                turns.truncate(length);
                let mut facts = if let Some((ids, proposed)) = retry {
                    turns.retain(|t| ids.contains(&t.id));
                    if turns.len() != ids.len() {
                        return Err(invalid("incomplete pending facts batch"));
                    }
                    proposed
                } else {
                    batch_started = true;
                    let mut messages = turns
                        .iter()
                        .flat_map(|t| t.messages.iter().cloned())
                        .collect::<Vec<_>>();
                    let mut existing = cache.read().get(&range.actor).cloned().unwrap_or_default();
                    Self::filter_facts(&mut existing, retention);
                    // Split only at original turn boundaries. Never acknowledge a truncated operator input.
                    while !extractor.accepts_input(&messages, &existing, &categories) {
                        if turns.len() <= 1 {
                            return Err(invalid("one facts turn exceeds the model input limit"));
                        }
                        turns.truncate(turns.len() / 2);
                        messages.truncate(turns.iter().map(|t| t.messages.len()).sum());
                    }
                    let mut proposed = extractor
                        .extract(&messages, &existing, Some(&range.actor), &categories)
                        .await?;
                    if proposed.iter().any(|f| {
                        f.id.trim().is_empty()
                            || f.content.trim().is_empty()
                            || !(0.0..=1.0).contains(&f.confidence)
                            || f.actor_id.as_deref().is_some_and(|a| a != range.actor)
                    }) {
                        return Err(invalid("invalid actor fact proposal"));
                    }
                    Self::filter_facts(&mut proposed, retention);
                    if !proposed.is_empty() {
                        range.receipt(&turns, true, false).await?;
                        let mut inbox = range.inbox.write();
                        let slot = inbox
                            .turns
                            .iter_mut()
                            .find(|t| t.id == turns[0].id)
                            .ok_or_else(|| invalid("expired fact batch"))?;
                        slot.proposal =
                            Some((turns.iter().map(|t| t.id).collect(), proposed.clone()));
                    }
                    proposed
                };
                Self::filter_facts(&mut facts, retention);
                if !facts.is_empty() {
                    crate::autonomy::work::maintenance_effect();
                    if let Some(store) = &store {
                        // A lost ACK or failed read-back can leave some or all IDs already present.
                        let rows = if retrying {
                            let rows = store.get_facts(&range.actor).await?;
                            let mut missing = Vec::new();
                            for fact in &facts {
                                match rows.iter().find(|r| r.id == fact.id) {
                                    Some(row)
                                        if row.category != fact.category
                                            || row.content != fact.content =>
                                    {
                                        return Err(invalid("fact identity changed during retry"));
                                    }
                                    Some(_) => {}
                                    None => missing.push(fact.clone()),
                                }
                            }
                            if missing.is_empty() {
                                rows
                            } else {
                                store.add_facts(&range.actor, missing).await?
                            }
                        } else {
                            store.add_facts(&range.actor, facts.clone()).await?
                        };
                        cache.write().insert(range.actor.clone(), rows);
                    } else {
                        let mut cache = cache.write();
                        let rows = cache.entry(range.actor.clone()).or_default();
                        for fact in &facts {
                            if !rows.iter().any(|row| row.id == fact.id) {
                                rows.push(fact.clone());
                            }
                        }
                    }
                }
                range.finish(&turns, true).await?;
                if !facts.is_empty() {
                    hooks.on_facts_extracted(&range.actor, &facts).await;
                }
            }
        };
        self.run_consumer(
            background,
            key,
            "facts",
            ObservationPurpose::FactsExtraction,
            run,
            &self.runtime_config.optimization.post_turn.facts,
        )
        .await
    }

    // Evaluate one logical interaction at a time; a failed save retries publication, not the model or its delta.
    pub(super) async fn process_relationships(&self, background: bool) -> Result<()> {
        let Some(manager) = self.relationship_manager.clone() else {
            return Ok(());
        };
        let Some(actor) = self.effective_actor_id() else {
            return Ok(());
        };
        let purpose = RuntimeTaskPurpose::PostTurnRelationship;
        if background && crate::autonomy::current_execution().is_some() {
            self.flush_background_tasks_for_actor_purpose(&actor, purpose)
                .await?;
        }
        let range = self.personal_range(actor.clone());
        let key = MaintenanceSequenceKey::actor(self.info.id.clone(), actor, purpose);
        let hooks = self.hooks.clone();
        let run = async move {
            let persist = || async {
                if manager.config().persistence.enabled {
                    let storage = range
                        .storage
                        .as_ref()
                        .ok_or_else(|| invalid("relationship persistence requires storage"))?;
                    if let Some(value) = manager.relationship_as_value(&range.actor)? {
                        crate::autonomy::work::maintenance_effect();
                        storage
                            .save_relationship(&range.agent, &range.actor, &value)
                            .await?;
                    }
                }
                Ok::<_, AgentError>(())
            };
            if !manager.config().auto_update.enabled {
                return persist().await;
            }
            let limit = manager.config().auto_update.recent_messages;
            if limit == 0 {
                return Err(invalid(
                    "relationship evaluation requires a positive message limit",
                ));
            }
            for turn in range.selected(false) {
                let target = std::slice::from_ref(&turn);
                let update = if let Some(update) = turn.applied.clone() {
                    update
                } else {
                    let mut messages = turn.messages.clone();
                    if messages.len() > limit {
                        messages.drain(1..messages.len() - limit + 1);
                    }
                    let reference = range
                        .inbox
                        .read()
                        .reference
                        .as_ref()
                        .filter(|(span, _)| *span == turn.span && turn.run.is_none())
                        .map(|(_, m)| m[m.len().saturating_sub(limit - messages.len())..].to_vec())
                        .unwrap_or_default();
                    let proposal = manager
                        .propose_target(&range.actor, &reference, &messages)
                        .await?;
                    range.receipt(target, false, false).await?;
                    crate::autonomy::work::maintenance_effect();
                    let update = manager.apply_evaluation(&range.actor, proposal)?;
                    let mut inbox = range.inbox.write();
                    let slot = inbox
                        .turns
                        .iter_mut()
                        .find(|t| t.id == turn.id)
                        .ok_or_else(|| invalid("expired relationship target"))?;
                    slot.applied = Some(update.clone());
                    update
                };
                persist().await?;
                range.finish(target, false).await?;
                if turn.run.is_none() {
                    let mut reference = turn.messages;
                    reference.drain(..reference.len().saturating_sub(limit));
                    range.inbox.write().reference = Some((turn.span, reference));
                }
                if !update.changes.is_empty() {
                    hooks
                        .on_relationship_change(&range.actor, &update.changes)
                        .await;
                }
                if let Some(event) = update.event {
                    hooks.on_notable_event(&range.actor, &event).await;
                }
            }
            Ok(())
        };
        self.run_consumer(
            background,
            key,
            "relationships",
            ObservationPurpose::RelationshipUpdate,
            run,
            &self.runtime_config.optimization.post_turn.relationships,
        )
        .await
    }

    // Preserve observation identity and existing managed admission, overflow and settlement semantics.
    async fn run_consumer(
        &self,
        background: bool,
        key: MaintenanceSequenceKey,
        label: &'static str,
        purpose: ObservationPurpose,
        work: impl Future<Output = Result<()>> + Send + 'static,
        policy: &crate::optimization::config::MaintenanceTaskPolicy,
    ) -> Result<()> {
        let observation = current_observation_context();
        let task = async move {
            if let Some(ctx) = observation {
                with_observation_context(ctx.with_purpose(purpose), work).await
            } else {
                work.await
            }
        };
        if background {
            self.spawn_or_handle_background(Some(key), task, label, policy)
                .await
        } else {
            task.await
        }
    }
}
