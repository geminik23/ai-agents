//! Runtime agent and builder for AI Agents framework

// Proving Send across observation resume and post-transition regeneration exceeds the default depth.
// At 256 rustc still reports a future-incompatible overflow when checking this crate as a dependency.
#![recursion_limit = "512"]

pub mod autonomy;
mod builder;
pub mod optimization;
mod runtime;
mod streaming;
mod turn_context;

pub mod orchestration;
pub mod spawner;
pub mod spec;

pub use ai_agents_llm::{BudgetSnapshot, SharedBudget, SharedBudgetLimits};
pub use builder::AgentBuilder;
pub use optimization::{
    AwaitBeforeNextTurn, BackgroundOverflowPolicy, MainResponseDraft, MaintenanceMode,
    MaintenanceTaskPolicy, PostTurnOptimizationConfig, RuntimeBranch, RuntimeBranchOutcome,
    RuntimeBranchResult, RuntimeBranchStatus, RuntimeCommitBehavior, RuntimeConfig,
    RuntimeOptimizationConfig, RuntimeOptimizationKind, RuntimeTaskPriority, RuntimeTaskPurpose,
    ScheduledBranchSet, SkillCandidate, StreamBranchBuffer, StreamingDraftResult,
    StreamingOptimizationPolicy, TurnBranchScheduler, TurnOptimizationContext,
};
pub use runtime::tool_output::{
    Mode as OutputMode, OutputHost, Preview as OutputPreview, Retrieval as OutputRetrieval,
    Storage as OutputStorage, ToolOutputPolicy,
};
pub use runtime::{
    ConversationInfo, ImagePolicy, ImageReference, ImageRetention, ImageSaveChoice,
    ImageSaveReview, ImageSessionLimits, ImageStore, PersistentLimits, RequestPressure,
    RuntimeAgent, RuntimeControlHandle, StoreName, TurnInput, ValidatedImage,
};
pub use streaming::{AgentStreamEvent, StreamChunk, StreamingConfig};
pub use turn_context::TurnActorContext;

pub use ai_agents_core::{AgentInfo, AgentResponse, Result, ToolCall};

// Retry only transient Windows SQLite sharing violations so test cleanup remains strict for every other error.
#[cfg(test)]
pub(crate) async fn remove_sqlite_test_directory(path: &std::path::Path) -> std::io::Result<()> {
    const MAX_ATTEMPTS: usize = 20;
    const RETRY_DELAY: std::time::Duration = std::time::Duration::from_millis(50);

    for attempt in 0..MAX_ATTEMPTS {
        match std::fs::remove_dir_all(path) {
            Ok(()) => return Ok(()),
            Err(error)
                if cfg!(windows)
                    && error.raw_os_error() == Some(32)
                    && attempt + 1 < MAX_ATTEMPTS =>
            {
                tokio::time::sleep(RETRY_DELAY).await;
            }
            Err(error) => return Err(error),
        }
    }

    unreachable!("the final cleanup attempt always returns")
}

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

/// Limits concurrent execution within one batch of model-requested tools.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParallelToolsConfig {
    /// Defaults to true. A batch containing any call unsafe for concurrency still runs serially.
    #[serde(default = "default_parallel_enabled")]
    pub enabled: bool,
    /// Defaults to 5. Must be positive when enabled; disabled configurations retain their value.
    #[serde(default = "default_max_parallel")]
    pub max_parallel: usize,
}

impl ParallelToolsConfig {
    // Validate independently of model output without rewriting disabled limits used in restore identity.
    pub(crate) fn validate(&self) -> Result<()> {
        if self.enabled && self.max_parallel == 0 {
            return Err(ai_agents_core::AgentError::InvalidSpec(
                "parallel_tools.max_parallel must be greater than 0 when parallel_tools.enabled is true".into(),
            ));
        }
        Ok(())
    }
}

fn default_parallel_enabled() -> bool {
    true
}

fn default_max_parallel() -> usize {
    5
}

impl Default for ParallelToolsConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_parallel: 5,
        }
    }
}

#[async_trait]
pub trait Agent: Send + Sync {
    async fn chat(&self, input: &str) -> Result<AgentResponse>;
    fn info(&self) -> AgentInfo;
    async fn reset(&self) -> Result<()>;
}
