//! Memory implementations for AI Agents framework

mod compacting;
mod context;
mod events;
mod in_memory;
mod native;
mod summarizer;
mod token_budget;

use async_trait::async_trait;

pub use ai_agents_core::MemorySnapshot;
pub use compacting::{CompactingMemory, CompactingMemoryConfig, CompressionEvent};
pub use context::{CompressResult, ConversationContext, estimate_message_tokens, estimate_tokens};
pub use events::{
    EvictionReason, FactExtractedEvent, MemoryBudgetEvent, MemoryCompressEvent, MemoryEvictEvent,
};
pub use in_memory::InMemoryStore;
pub use native::has_legacy_incomplete_summary;
pub use summarizer::{LLMSummarizer, NoopSummarizer, Summarizer, completed_summary};
pub use token_budget::{MemoryBudgetState, MemoryTokenBudget, OverflowStrategy, TokenAllocation};

// The store holds its mutation lock across inspection, feasibility, removal and verification.
// A projected task view must never provide the index for this operation.
fn trim_stored_prefix(
    messages: &mut Vec<ai_agents_core::ChatMessage>,
    fixed: u32,
    budget: u32,
) -> ai_agents_core::Result<usize> {
    let total = |items: &[ai_agents_core::ChatMessage]| {
        items
            .iter()
            .map(|m| u64::from(estimate_message_tokens(m)))
            .sum::<u64>()
            + u64::from(fixed)
    };
    let used = total(messages);
    let mut excess = used.saturating_sub(u64::from(budget));
    if excess == 0 {
        return Ok(0);
    }
    let overflow = || ai_agents_core::AgentError::MemoryBudgetExceeded {
        used: u32::try_from(used).unwrap_or(u32::MAX),
        budget,
    };
    let inspection = native::NativeRetentionInspection::inspect(messages)?;
    let maximum = inspection
        .incomplete_suffix_start()
        .into_iter()
        .chain(inspection.protected_suffix_start())
        .min()
        .unwrap_or(messages.len());
    let last = messages[..maximum]
        .iter()
        .position(|message| {
            excess = excess.saturating_sub(u64::from(estimate_message_tokens(message)));
            excess == 0
        })
        .ok_or_else(overflow)?;
    let cut = inspection
        .safe_prefix_len_between(last + 1, maximum)
        .ok_or_else(overflow)?;
    if total(&messages[cut..]) > u64::from(budget) {
        return Err(overflow());
    }
    messages.drain(..cut);
    Ok(cut)
}

/// Select an intact history batch without crossing a protected tail or an unresolved exchange.
/// Prefer finishing a native group at the batch boundary, then try an earlier safe cut.
pub fn request_summary_prefix(
    messages: &[ai_agents_core::ChatMessage],
    maximum: usize,
    batch: usize,
) -> ai_agents_core::Result<usize> {
    let inspection = native::NativeRetentionInspection::inspect(messages)?;
    let end = inspection
        .incomplete_suffix_start()
        .into_iter()
        .chain(inspection.protected_suffix_start())
        .fold(maximum.min(messages.len()), usize::min);
    let requested = batch.min(end);
    Ok(inspection
        .safe_prefix_len_between(requested, end)
        .unwrap_or_else(|| inspection.safe_prefix_len_at_most(requested)))
}

/// A prepared local memory replacement. Dropping the commit leaves the original history untouched.
pub type SessionRestoreCommit<'a> = Box<dyn FnOnce() + Send + 'a>;

/// Extended memory trait that preserves the original interface.
#[async_trait]
pub trait Memory: ai_agents_core::Memory {
    /// Validate without mutation and optionally return an infallible synchronous replacement.
    /// The commit must not perform I/O, invoke callbacks, or schedule work. Dropping it must be safe.
    /// The default uses the runtime's guarded asynchronous restore and compensation path.
    fn prepare_session_restore(
        &self,
        _snapshot: &MemorySnapshot,
    ) -> ai_agents_core::Result<Option<SessionRestoreCommit<'_>>> {
        Ok(None)
    }

    /// Commit an empty conversation synchronously, or return an error without changing the old one.
    /// Implement only for an exclusively owned conversation store. No I/O, callbacks or deferred writes.
    /// Ordinary async clear and snapshot/restore do not guarantee this failure or cancellation boundary.
    fn try_clear_for_new_session(&self) -> ai_agents_core::Result<()> {
        Err(ai_agents_core::AgentError::MemoryError(
            "memory does not support atomic session replacement; use a separate runtime and store"
                .into(),
        ))
    }

    /// Declares preserved message provenance and managed admission for every internal provider call.
    /// Custom implementations default to unsupported rather than letting a task silently bypass its ledger.
    fn supports_task_admission(&self) -> bool {
        false
    }

    /// Declares that restore and context projection retain structured incomplete native observations.
    /// The observations remain advisory and must never authorize execution or prove cleanup.
    fn supports_incomplete_native_restore(&self) -> bool {
        false
    }

    async fn get_context(&self) -> ai_agents_core::Result<ConversationContext> {
        let messages = self.get_messages(None).await?;
        Ok(ConversationContext::with_messages(messages))
    }

    /// Estimate the managed store rather than the history a caller is authorized to see.
    async fn stored_tokens(&self) -> ai_agents_core::Result<u32> {
        Ok(self.get_context().await?.estimated_tokens())
    }

    /// Remove the smallest safe prefix under the store's own lock and return the actual count.
    /// A custom backend without atomic budget enforcement must not guess from a stale projection.
    async fn trim_to_budget(&self, budget: u32) -> ai_agents_core::Result<usize> {
        let used = self.stored_tokens().await?;
        if used > budget {
            return Err(ai_agents_core::AgentError::MemoryBudgetExceeded { used, budget });
        }
        Ok(0)
    }

    async fn compress(
        &self,
        _summarizer: Option<&dyn Summarizer>,
    ) -> ai_agents_core::Result<CompressResult> {
        Ok(CompressResult::NotNeeded)
    }

    /// Return comparable estimates from the same compression operation when the backend can measure them.
    /// Custom implementations without these measurements still compress, but do not report invented token counts.
    async fn compress_observed(
        &self,
    ) -> ai_agents_core::Result<(CompressResult, Option<MemoryCompressEvent>)> {
        Ok((self.compress(None).await?, None))
    }

    fn needs_compression(&self) -> bool {
        false
    }
}
