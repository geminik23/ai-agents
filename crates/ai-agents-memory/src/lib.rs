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
pub use summarizer::{LLMSummarizer, NoopSummarizer, Summarizer};
pub use token_budget::{MemoryBudgetState, MemoryTokenBudget, OverflowStrategy, TokenAllocation};

/// Extended memory trait that preserves the original interface.
#[async_trait]
pub trait Memory: ai_agents_core::Memory {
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
