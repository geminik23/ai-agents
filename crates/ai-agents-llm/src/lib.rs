//! LLM providers for AI Agents framework

use sdk::MAX_SSE_FRAME_BYTES;

mod budget;
pub use budget::{BudgetScope, BudgetSnapshot, SharedBudget, SharedBudgetLimits, ToolReservation};
pub mod capability;
mod invocation_bounds;
mod managed;
#[cfg(test)]
mod managed_bounds_tests;
pub use invocation_bounds::{
    InvocationBounds, current_invocation_bounds, current_invocation_evidence,
    scope_invocation_bounds, scope_invocation_evidence, validate_invocation_evidence,
};
pub use managed::{
    CapturedInvocationAdmission, current_invocation_admission, managed_choice, managed_completion,
    managed_provider, pricing_required, scope_invocation_admission,
};
pub mod mock;
pub mod multi;
pub mod prompts;
pub mod providers;
pub mod registry;
pub mod routing;
pub mod sdk;

pub use ai_agents_core::{
    ChatMessage, FinishReason, GenerationRequest, GenerationSupport, ImageRequest, ImageStream,
    InputPart, LLMCapability, LLMChunk, LLMConfig, LLMError, LLMFeature, LLMProvider, LLMResponse,
    LLMToolDefinition, LLMToolRequest, Role, TaskContext, TokenUsage, ToolChoice, ToolSelection,
};
pub use registry::LLMRegistry;
pub use routing::*;
