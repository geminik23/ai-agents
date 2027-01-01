//! Request-local history selection. A discarded draft never edits conversation storage.

use super::*;
use ai_agents_core::Role;
use ai_agents_memory::{
    LLMSummarizer, Summarizer, estimate_message_tokens, estimate_tokens, request_summary_prefix,
};
use sha2::{Digest, Sha256};
use std::{borrow::Cow, ops::Range};

/// Frozen model bindings and explicit retention settings, separate from legacy rolling compression.
pub(crate) struct RequestCompaction {
    percent: u8,
    threshold: Option<usize>,
    pub(super) recent: usize,
    batch: usize,
    // One verified, bounded optimization for committed chat only. Never a conversation or task snapshot.
    chat: parking_lot::Mutex<Option<ChatPrefix>>,
    summarizer: Arc<LLMSummarizer>,
    last: parking_lot::Mutex<Option<(u64, Option<String>, RequestPressure)>>,
}

/// Last successfully prepared main input, not provider usage or a prediction for an unassembled turn.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct RequestPressure {
    pub configured_limit: u32,
    pub provider_limit: Option<u32>,
    pub effective_limit: u32,
    pub before: u64,
    pub after: u64,
    pub summarized_messages: usize,
    pub trigger_percent: u8,
    pub pressure: bool,
    pub count_due: bool,
}

impl RequestCompaction {
    // The legacy implicit count and its derived protection floor do not trigger in percentage mode.
    pub(crate) fn new(
        percent: u8,
        config: &crate::spec::MemoryConfig,
        summarizer: Arc<LLMSummarizer>,
    ) -> Self {
        Self {
            percent,
            threshold: config.compress_threshold,
            recent: config.max_recent_messages.unwrap_or(0),
            batch: config.summarize_batch_size.unwrap_or(10),
            chat: Default::default(),
            last: Default::default(),
            summarizer,
        }
    }
}

// Compare exact integers before rounding for display, including at u32::MAX.
fn reached(used: u64, limit: u32, percent: u8) -> bool {
    used.saturating_mul(100) >= u64::from(limit) * u64::from(percent)
}

// Test large input limits independently from allocating million-token transcripts.
#[test]
fn percentage_boundaries_are_inclusive() {
    for (limit, percent, trigger) in [
        (1_000_000, 80, 800_000),
        (968_000, 80, 774_400),
        (128_000, 80, 102_400),
        (32_000, 80, 25_600),
        (1_000_000, 70, 700_000),
        (u32::MAX, 99, 4_252_017_623),
    ] {
        assert!(!reached(trigger - 1, limit, percent));
        assert!(reached(trigger, limit, percent));
    }
}

struct ChatPrefix {
    generation: u64,
    actor: Option<String>,
    prefix: PreparedPrefix,
}

/// A model position can finish compaction without producing a useful replacement.
/// The untagged reduced variant preserves the existing serialized prefix shape.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub(crate) enum PreparedCompaction {
    Reduced(PreparedPrefix),
    NoProgress {
        retained: Option<PreparedPrefix>,
        history_digest: [u8; 32],
    },
}

/// Only matching admitted history may reuse completed auxiliary work.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PreparedPrefix {
    count: usize,
    digest: [u8; 32],
    summary: String,
    // Only a capacity cursor can hold this intermediate result. It is not usable as a merged summary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    unmerged: Option<PendingBatch>,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct PendingBatch {
    count: usize,
    digest: [u8; 32],
    text: String,
}

// Recheck the selected content, roles and owners on resume; synthetic projection timestamps may differ.
fn prefix_digest(messages: &[ChatMessage]) -> Result<[u8; 32]> {
    let mut digest = Sha256::new();
    for message in messages {
        digest.update(serde_json::to_vec(&(
            message.role,
            &message.name,
            &message.provenance,
            &message.content,
        ))?);
    }
    Ok(digest.finalize().into())
}

// Keep selection metadata out of ChatMessage so neither text nor a synthetic role can move a protected boundary.
pub(super) struct MainPrompt {
    pub(super) messages: Vec<ChatMessage>,
    pub(super) history: Range<usize>,
    pub(super) live: usize,
    pub(super) committed_chat: bool,
    // Protected from history compaction. Visibility is resolved after fitting the actual primary request.
    pub(super) working: Option<std::sync::Arc<crate::autonomy::WorkingSet>>,
    pub(super) prepared: parking_lot::Mutex<Option<PreparedCompaction>>,
}

impl std::ops::Deref for MainPrompt {
    type Target = [ChatMessage];
    // Existing hooks observe the original preparation, not an extra preparation per retry.
    fn deref(&self) -> &Self::Target {
        &self.messages
    }
}

impl std::ops::DerefMut for MainPrompt {
    // Reasoning edits the existing system message without moving the history range.
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.messages
    }
}

// A model-specific count is not a billing receipt. Keep the existing byte-based lower bound as well.
fn message_cost(message: &ChatMessage) -> u64 {
    u64::from(estimate_message_tokens(message)).max(message.content.len().div_ceil(4) as u64)
}

// This is the representation actually sent, not the total of previous provider usage.
pub(super) fn input_cost(messages: &[ChatMessage]) -> u64 {
    messages.iter().map(message_cost).sum()
}

// Generated text is advisory and must not carry any tool replay state or operator provenance.
fn summary_message(summary: &str) -> ChatMessage {
    ChatMessage::system(format!("[Previous conversation summary]\n{summary}"))
}

impl RuntimeAgent {
    // Bind the prepared policy only while construction still owns the unique runtime.
    pub(crate) fn set_compaction(
        &mut self,
        policy: crate::spec::CompactionPolicy,
        request: Option<Box<RequestCompaction>>,
    ) {
        self.compaction = policy;
        self.request_compaction = request;
    }

    /// Return declared policy for source-preserving host reconstruction, never a provider grant.
    pub fn compaction_policy(&self) -> crate::spec::CompactionPolicy {
        self.compaction
    }

    /// Observe only the active actor and generation without reading memory or recomputing an input.
    pub fn last_request_pressure(&self) -> Option<RequestPressure> {
        let session = self.inspection_session().ok()?;
        let actor = self.effective_actor_id();
        let last = self.request_compaction.as_ref()?.last.lock();
        let (generation, owner, pressure) = last.as_ref()?;
        (*generation == session.generation && owner == &actor).then_some(*pressure)
    }

    // Release derived text on reset, replacement or restoration, even when the same source is later restored.
    pub(super) fn clear_chat_prefix(&self) {
        if let Some(policy) = &self.request_compaction {
            policy.chat.lock().take();
            policy.last.lock().take();
        }
    }

    // Preserve ephemeral input, image anchor and initial task objective before soft allocation.
    pub(super) fn protected_input_count(&self, messages: &[ChatMessage]) -> Result<usize> {
        if let Some(turn) = ImageTurn::current(self) {
            let anchor = turn
                .anchor
                .get()
                .and_then(|input| Self::unique_input_position(messages, input))
                .ok_or_else(|| {
                    AgentError::MemoryError("missing or ambiguous image input".into())
                })?;
            return Ok(messages.len() - anchor);
        }
        if let Some(input) = crate::autonomy::current_turn_input(&self.root_turn_gate) {
            if input.initial_work() {
                // Legacy task inputs were not tagged. Never search for the objective by its wording.
                let first = messages
                    .iter()
                    .rposition(|m| m.role == Role::User)
                    .unwrap_or(0);
                return Ok(messages.len() - first);
            }
            // During a controller continuation, the current objective is carried out of band.
            // Do not select the tool tail for a model still consuming its results.
            if messages
                .last()
                .is_some_and(|m| matches!(m.role, Role::Tool | Role::Function))
            {
                let first = messages
                    .iter()
                    .rposition(|m| m.role == Role::Assistant)
                    .unwrap_or(0);
                return Ok(messages.len() - first);
            }
        }
        Ok(0)
    }

    // A capacity pause resumes this exact model position. Never replace a different child's cursor.
    fn retain_for_capacity(&self, prepared: &PreparedCompaction) {
        if let Some(execution) = crate::autonomy::current_execution()
            && execution.is_coordinator(&self.info.id)
            && crate::autonomy::current_child_operation().is_none()
            && let Some(pending) = execution.capacity_model.lock().as_mut()
        {
            pending.prepared_prefix = Some(Box::new(prepared.clone()));
        }
    }

    // Only retain a fully reduced projection in the chat cache; a pending merge belongs to its model cursor.
    fn remember_prefix(&self, prompt: &MainPrompt, prefix: PreparedPrefix) {
        if prompt.committed_chat
            && let Some(policy) = &self.request_compaction
        {
            let generation = self.conversation.read().generation;
            let actor = self.effective_actor_id();
            *policy.chat.lock() = Some(ChatPrefix {
                generation,
                actor,
                prefix: prefix.clone(),
            });
        }
        let prepared = PreparedCompaction::Reduced(prefix);
        self.retain_for_capacity(&prepared);
        *prompt.prepared.lock() = Some(prepared);
    }

    // The request is fully rendered here. Reuse this decision for transport retries, not for another model's limit.
    // Protect live replay before handing a prefix to a summarizer, even when an excerpt adds a synthetic user message.
    // Only actual summary and merge dispatches get an observation purpose; reusing a prepared prefix adds no charge.
    pub(super) async fn fit_main_request<'a>(
        &self,
        provider: &dyn LLMProvider,
        prompt: &MainPrompt,
        mut rendered: Cow<'a, [ChatMessage]>,
        tools: Option<&LLMToolRequest>,
    ) -> Result<Cow<'a, [ChatMessage]>> {
        let Some(policy) = &self.request_compaction else {
            return Ok(rendered);
        };
        let generation = self.conversation.read().generation;
        let actor = self.effective_actor_id();
        let bound = provider.input_token_limit();
        let limit = self.max_context_tokens.min(bound.unwrap_or(u32::MAX));
        let ceiling = u64::from(limit);
        let tool_cost = tools
            .map(serde_json::to_string)
            .transpose()?
            .as_deref()
            .map_or(0, estimate_tokens);
        let image_cost = ImageTurn::current(self).map_or(0, |turn| turn.estimated_tokens);
        let fixed = u64::from(tool_cost) + u64::from(image_cost);
        let original = fixed + input_cost(&rendered);
        let mut range = prompt.history.clone();
        range.end = self
            .output_history_end(&rendered, range.end)?
            .max(range.start);
        let history = &rendered[range.clone()];
        let maximum = history.len().saturating_sub(policy.recent);
        let available = request_summary_prefix(history, maximum, maximum)?;
        let pressure = reached(original, limit, policy.percent);
        let count_due = policy.threshold.is_some_and(|n| history.len() >= n);
        let target = ceiling * u64::from(policy.percent) * 3 / 400;
        let mut used = original;
        let mut consumed = 0;
        let mut summary = None::<String>;
        if limit == 0 || original - input_cost(&history[..available]) > ceiling {
            return Err(self.work_request_budget_error(
                "Context overflow: protected input exceeds context limit",
            ));
        }
        if pressure || count_due {
            // A stop is local to one preparation, never cached as a decision for future chat turns.
            let (mut cached, stopped) = match prompt.prepared.lock().clone() {
                Some(PreparedCompaction::Reduced(prefix)) => (Some(prefix), false),
                Some(PreparedCompaction::NoProgress {
                    retained,
                    history_digest,
                }) => {
                    if history_digest != prefix_digest(history)?
                        || retained.as_ref().is_some_and(|p| p.unmerged.is_some())
                    {
                        return Err(AgentError::MemoryError(
                            "completed compaction no longer matches admitted history".into(),
                        ));
                    }
                    (retained, true)
                }
                None => (None, false),
            };
            if !stopped && cached.is_none() && prompt.committed_chat {
                let generation = self.conversation.read().generation;
                let actor = self.effective_actor_id();
                let chat = policy.chat.lock();
                if let Some(prior) = chat.as_ref()
                    && prior.generation == generation
                    && prior.actor == actor
                    && prior.prefix.count <= available
                    && prefix_digest(&history[..prior.prefix.count])? == prior.prefix.digest
                    && request_summary_prefix(history, prior.prefix.count, prior.prefix.count)?
                        == prior.prefix.count
                {
                    cached = Some(prior.prefix.clone());
                }
            }
            let mut unmerged = None;
            if let Some(cached) = cached {
                if cached.count == 0
                    || cached.count > available
                    || cached.summary.trim().is_empty()
                    || request_summary_prefix(history, cached.count, cached.count)? != cached.count
                    || prefix_digest(&history[..cached.count])? != cached.digest
                {
                    return Err(AgentError::MemoryError(
                        "prepared summary no longer matches admitted history".into(),
                    ));
                }
                consumed = cached.count;
                used = original - input_cost(&history[..consumed])
                    + message_cost(&summary_message(&cached.summary));
                unmerged = cached.unmerged;
                summary = Some(cached.summary);
            }
            // Each successful step consumes a nonempty safe batch and must strictly reduce input.
            while !stopped
                && consumed < available
                && (consumed == 0
                    || (pressure && used > target)
                    || policy
                        .threshold
                        .is_some_and(|n| history.len() - consumed >= n))
            {
                let rest = &history[consumed..];
                let mut end = available - consumed;
                let batch = loop {
                    let n = request_summary_prefix(rest, end, policy.batch)?;
                    if n == 0 || policy.summarizer.batch_fits(&rest[..n])? {
                        break n;
                    }
                    // Shrink geometrically instead of repeatedly rendering an oversized prefix one message shorter.
                    end = n / 2;
                };
                if batch == 0 {
                    break;
                }
                let part = if let Some(saved) = unmerged.take() {
                    if saved.count != batch
                        || saved.digest != prefix_digest(&rest[..batch])?
                        || saved.text.trim().is_empty()
                    {
                        return Err(AgentError::MemoryError(
                            "pending merge no longer matches admitted history".into(),
                        ));
                    }
                    saved.text
                } else {
                    let text = self
                        .observe_purpose(
                            ObservationPurpose::Summarization,
                            policy.summarizer.summarize(&rest[..batch]),
                        )
                        .await?;
                    // The merge is separately admitted. Losing its slot must not replay the completed batch.
                    if summary.is_some()
                        && crate::autonomy::current_execution().is_some()
                        && let Some(PreparedCompaction::Reduced(mut pending)) =
                            prompt.prepared.lock().clone()
                    {
                        pending.unmerged = Some(PendingBatch {
                            count: batch,
                            digest: prefix_digest(&rest[..batch])?,
                            text: text.clone(),
                        });
                        self.retain_for_capacity(&PreparedCompaction::Reduced(pending));
                    }
                    text
                };
                let mut next = if let Some(previous) = &summary {
                    self.observe_purpose(
                        ObservationPurpose::Other("summary_merge".into()),
                        policy.summarizer.merge_summaries(&[previous.clone(), part]),
                    )
                    .await?
                } else {
                    part
                };
                // The retained projection is bounded independently of the provider's output settings.
                let length = self.compaction.max_summary_length.unwrap_or(2000);
                if let Some((end, _)) = next.char_indices().nth(length) {
                    next.truncate(end);
                }
                let cut = consumed + batch;
                let old_summary = summary
                    .as_deref()
                    .map_or(0, |s| message_cost(&summary_message(s)));
                let cost = used - input_cost(&rest[..batch]) - old_summary
                    + message_cost(&summary_message(&next));
                if cost >= used {
                    // Retire a completed merge even if it was not cheaper. Preserve only the last beneficial prefix.
                    // A capacity denial at main dispatch must not spend the next allowance on this batch again.
                    let retained = if let Some(text) = &summary {
                        Some(PreparedPrefix {
                            count: consumed,
                            digest: prefix_digest(&history[..consumed])?,
                            summary: text.clone(),
                            unmerged: None,
                        })
                    } else {
                        None
                    };
                    let decision = PreparedCompaction::NoProgress {
                        retained,
                        history_digest: prefix_digest(history)?,
                    };
                    self.retain_for_capacity(&decision);
                    *prompt.prepared.lock() = Some(decision);
                    break;
                }
                used = cost;
                consumed = cut;
                self.remember_prefix(
                    prompt,
                    PreparedPrefix {
                        count: cut,
                        digest: prefix_digest(&history[..cut])?,
                        summary: next.clone(),
                        unmerged: None,
                    },
                );
                summary = Some(next);
            }
        }
        let mut remaining = available - consumed;
        let mut start = range.start;
        if let Some(text) = summary {
            rendered
                .to_mut()
                .splice(start..start + consumed, [summary_message(&text)]);
            start += 1;
        }
        if used > ceiling {
            // The recovery tail counts the live question once and must also respect explicit protection.
            let action = &self.recovery_manager.config().llm.on_context_overflow;
            let keep = match action {
                ContextOverflowAction::Error => {
                    return Err(
                        self.work_request_budget_error("Context overflow before main dispatch")
                    );
                }
                ContextOverflowAction::Truncate { keep_recent }
                | ContextOverflowAction::Summarize { keep_recent, .. } => {
                    keep_recent.saturating_sub(prompt.live)
                }
            };
            let past = &rendered[start..start + range.len() - consumed];
            remaining = remaining.min(past.len().saturating_sub(keep));
            let n = request_summary_prefix(past, remaining, remaining)?;
            if n > 0 {
                let mut recovery = vec![rendered[0].clone()];
                recovery.extend_from_slice(&past[..n]);
                if let ContextOverflowAction::Summarize {
                    summarizer_llm,
                    max_summary_tokens,
                    custom_prompt,
                    filter,
                    ..
                } = action
                {
                    self.summarize_context(
                        &mut recovery,
                        summarizer_llm.as_deref(),
                        *max_summary_tokens,
                        custom_prompt.as_deref(),
                        0,
                        filter.as_ref(),
                    )
                    .await?;
                } else {
                    recovery.truncate(1);
                }
                rendered
                    .to_mut()
                    .splice(start..start + n, recovery.into_iter().skip(1));
            }
        }
        let final_cost = fixed + input_cost(&rendered);
        debug!(
            model = provider.configured_model(),
            provider_limit = bound,
            limit,
            original,
            final_cost,
            percent = policy.percent,
            count_due,
            pressure,
            consumed,
            "Estimated main input after history selection"
        );
        if final_cost > ceiling {
            return Err(self.work_request_budget_error("Context overflow after request compaction"));
        }
        self.validate_active_native_history(&rendered, true)?;
        // Capture the exact final estimate, including fixed overhead and any overflow recovery.
        *policy.last.lock() = Some((
            generation,
            actor,
            RequestPressure {
                configured_limit: self.max_context_tokens,
                provider_limit: bound,
                effective_limit: limit,
                before: original,
                after: final_cost,
                summarized_messages: consumed,
                trigger_percent: policy.percent,
                pressure,
                count_due,
            },
        ));
        Ok(rendered)
    }
}
