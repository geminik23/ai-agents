//! LLM provider traits

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use thiserror::Error;

use crate::message::ChatMessage;
use crate::types::{
    LLMChunk, LLMConfig, LLMFeature, LLMResponse, LLMToolRequest, TokenUsage, ToolChoice,
};

/// A caller-owned candidate label and its optional selection guidance.
pub struct ChoiceCandidate<'a> {
    pub id: &'a str,
    pub description: Option<&'a str>,
}

/// A single selection operation, independent of the provider's wire format.
pub struct ChoiceRequest<'a> {
    pub input: &'a str,
    pub question: &'a str,
    pub candidates: &'a [ChoiceCandidate<'a>],
}

/// One exact label or a refusal, with usage when the backend supplies it.
#[derive(Debug)]
pub struct ChoiceDecision {
    pub selected: Option<String>,
    pub usage: Option<TokenUsage>,
}

/// Borrowed generation inputs for a local compatibility check, not a dispatch or cost reservation.
/// A buffered tool decision uses `tools`, not a raw text stream. No attachment bytes are disclosed here.
#[derive(Clone, Copy)]
#[non_exhaustive]
pub struct GenerationRequest<'a> {
    pub messages: &'a [ChatMessage],
    pub config: Option<&'a LLMConfig>,
    pub tools: Option<&'a LLMToolRequest>,
    pub streaming: bool,
    pub required_images: usize,
}

impl<'a> GenerationRequest<'a> {
    /// Start with a blocking text request using the binding's default settings.
    pub fn new(messages: &'a [ChatMessage]) -> Self {
        Self {
            messages,
            config: None,
            tools: None,
            streaming: false,
            required_images: 0,
        }
    }

    /// Check the framework representation before consulting the selected implementation.
    /// Unverified text preserves legacy dispatch; this is never permission to disclose data.
    pub fn check(&self, provider: &dyn LLMProvider) -> Result<GenerationSupport, LLMError> {
        if self.required_images != 0 {
            return Err(LLMError::Config(
                "required images cannot be encoded by the text generation interface".into(),
            ));
        }
        if self.streaming && self.tools.is_some() {
            return Err(LLMError::Config(
                "native tool requests require buffered generation".into(),
            ));
        }
        // A custom provider can support both choice and generation. Only the binding knows if it is choice-only.
        provider.validate_generation(self)
    }
}

/// Ordered user content for a single dispatch. Originals never implement Debug or Serialize.
#[derive(Clone)]
#[non_exhaustive]
pub enum InputPart {
    Text(String),
    Image {
        mime_type: &'static str,
        bytes: std::sync::Arc<[u8]>,
    },
}

/// Replaces exactly one user message in the final, assembled history. Not persistent replay data.
#[derive(Clone, Copy)]
pub struct ImageRequest<'a> {
    generation: GenerationRequest<'a>,
    position: usize,
    parts: &'a [InputPart],
}

impl<'a> ImageRequest<'a> {
    /// Bind host-validated parts to their unchanged text projection. Preflight gets no bytes.
    pub fn new(
        mut generation: GenerationRequest<'a>,
        position: usize,
        parts: &'a [InputPart],
    ) -> Result<Self, LLMError> {
        let mut text = String::new();
        let mut count = 0;
        for part in parts {
            match part {
                InputPart::Text(value) => text.push_str(value),
                InputPart::Image { .. } => count += 1,
            }
        }
        if count == 0
            || (generation.streaming && generation.tools.is_some())
            || !generation
                .messages
                .get(position)
                .is_some_and(|message| message.role == crate::Role::User && message.content == text)
        {
            return Err(LLMError::Config(
                "invalid image request placement or mode".into(),
            ));
        }
        generation.required_images = count;
        Ok(Self {
            generation,
            position,
            parts,
        })
    }

    pub fn generation(self) -> GenerationRequest<'a> {
        self.generation
    }
    pub fn position(self) -> usize {
        self.position
    }
    pub fn parts(self) -> &'a [InputPart] {
        self.parts
    }

    /// Legacy text support, including an unverified or overridden Vision flag, is insufficient.
    pub fn check(self, provider: &dyn LLMProvider) -> Result<(), LLMError> {
        provider.validate_image_generation(&self.generation)
    }
}

/// Owned stream returned after image request admission and opening.
pub type ImageStream = Box<dyn futures::Stream<Item = Result<LLMChunk, LLMError>> + Unpin + Send>;

/// Local encoding evidence only. Neither outcome proves remote availability or execution authority.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum GenerationSupport {
    /// The implementation has not provided a local proof. Existing text calls remain available.
    Unverified,
    /// The adapter can construct this request locally, subject to normal admission and dispatch checks.
    Representable,
}

/// Core LLM provider trait.
///
/// Implement this to integrate a custom LLM backend. Most users can use
/// `UnifiedLLMProvider` which supports OpenAI, Anthropic, and other providers
/// out of the box.
#[async_trait]
pub trait LLMProvider: Send + Sync {
    /// Known usable input tokens for this binding, after any shared-window output reservation.
    /// Unknown limits must not be inferred from model names or prior usage. Transparent wrappers delegate.
    fn input_token_limit(&self) -> Option<u32> {
        None
    }

    /// Fixed request model of this binding, not a registry alias or a billing receipt.
    /// Dynamic providers can leave it unknown. Transparent wrappers should delegate.
    fn configured_model(&self) -> Option<&str> {
        None
    }

    /// Distinguishes simulated or replayed usage from a new provider request.
    fn usage_origin(&self) -> crate::usage::UsageOrigin {
        crate::usage::UsageOrigin::Provider
    }
    /// Reports that this handle is explicitly configured for structured routing.
    /// Transparent wrappers must preserve this selection even when they reject the call.
    fn uses_choice_for_routing(&self) -> bool {
        false
    }

    /// Checks any provider-specific choice limits before admission, without dispatching.
    fn validate_choice(&self, _request: &ChoiceRequest<'_>) -> Result<(), LLMError> {
        if self.uses_choice_for_routing() {
            Ok(())
        } else {
            Err(LLMError::Config(
                "provider is not configured for structured choice".into(),
            ))
        }
    }

    /// Returns a typed decision, with no fallback to text generation.
    async fn choose(&self, _request: &ChoiceRequest<'_>) -> Result<ChoiceDecision, LLMError> {
        Err(LLMError::Config(
            "provider does not implement structured choice".into(),
        ))
    }

    /// Reports an installed admission layer for this specific operation.
    fn manages_choice_admission(&self) -> bool {
        false
    }

    /// Supplies the request config for a bounded auxiliary text call on this provider.
    /// By default the caller requests only its output limit and leaves portable sampling unspecified.
    /// Transparent providers must forward this to the implementation that handles `complete`.
    fn auxiliary_config(&self, max_tokens: u32) -> LLMConfig {
        LLMConfig {
            temperature: None,
            top_p: None,
            max_tokens: Some(max_tokens),
            ..Default::default()
        }
    }

    /// Adapter portion of `GenerationRequest::check`. A local rejection must not trigger recovery.
    /// Do not read credentials, send requests, reserve resources or retain the input. Transparent wrappers delegate.
    fn validate_generation(
        &self,
        _request: &GenerationRequest<'_>,
    ) -> Result<GenerationSupport, LLMError> {
        Ok(GenerationSupport::Unverified)
    }

    /// Safe destination label for interactive disclosure. Absence disables interactive consent, not trusted Rust calls.
    fn image_destination(&self) -> Option<String> {
        None
    }

    /// Explicit opt-in for an ordered image request. Check the actual operation without reading originals.
    fn validate_image_generation(&self, _request: &GenerationRequest<'_>) -> Result<(), LLMError> {
        Err(LLMError::Config(
            "provider cannot encode required images".into(),
        ))
    }

    /// Send a validated image turn, including any native tool definitions, without a text fallback.
    async fn complete_images(&self, _request: ImageRequest<'_>) -> Result<LLMResponse, LLMError> {
        Err(LLMError::Config(
            "provider cannot encode required images".into(),
        ))
    }

    /// Open a raw image-input text stream. Native decisions use buffered completion instead.
    async fn stream_images(&self, _request: ImageRequest<'_>) -> Result<ImageStream, LLMError> {
        Err(LLMError::Config(
            "provider cannot stream required images".into(),
        ))
    }

    /// Send messages and get a complete response.
    async fn complete(
        &self,
        messages: &[ChatMessage],
        config: Option<&LLMConfig>,
    ) -> Result<LLMResponse, LLMError>;

    /// Send messages with provider-native tool definitions.
    async fn complete_with_tools(
        &self,
        _messages: &[ChatMessage],
        _config: Option<&LLMConfig>,
        _request: &LLMToolRequest,
    ) -> Result<LLMResponse, LLMError> {
        Err(LLMError::Other(format!(
            "provider '{}' does not support native tool completion",
            self.provider_name()
        )))
    }

    /// Whether the runtime may expose or parse the compatibility prompt tool protocol.
    fn allows_prompt_tools(&self) -> bool {
        true
    }

    /// Returns a provider-level tool choice override when configured.
    fn configured_tool_choice(&self) -> Option<ToolChoice> {
        None
    }

    /// Reports whether this provider can enforce a native tool choice.
    fn supports_tool_choice(&self, _choice: &ToolChoice) -> bool {
        false
    }

    /// Send messages and get a streaming response.
    async fn complete_stream(
        &self,
        messages: &[ChatMessage],
        config: Option<&LLMConfig>,
    ) -> Result<Box<dyn futures::Stream<Item = Result<LLMChunk, LLMError>> + Unpin + Send>, LLMError>;

    /// Provider identifier (e.g. `"openai"`, `"anthropic"`).
    fn provider_name(&self) -> &str;

    /// Check if this provider supports a given feature.
    fn supports(&self, feature: LLMFeature) -> bool;

    /// Checks whether this provider can accept `complete(messages, None)` as a failed stream's backup.
    /// This preflight must not dispatch or reserve an attempt. It does not replace normal request admission.
    /// Custom blocking providers retain their existing contract; transparent wrappers must forward this check.
    fn validate_blocking_stream_fallback(&self) -> Result<(), LLMError> {
        Ok(())
    }

    /// Reports an installed invocation layer so consumer preparation never double-wraps shared handles.
    fn manages_invocation_admission(&self) -> bool {
        false
    }

    /// Identifies a prepared priced capability; absent means hard priced execution is unsupported.
    /// A stable identity is not an execution permit and every actual request must still be bounded.
    fn priced_capability_identity(&self) -> Option<String> {
        None
    }

    /// Bounds the complete request that this implementation will dispatch under its pinned schedule.
    /// Implementations must preserve the quoted configuration through dispatch, including cached clients and internal retries.
    fn request_cost_bound(
        &self,
        _request: &crate::autonomy::ProviderRequest<'_>,
    ) -> Result<Option<crate::autonomy::ProviderCostBound>, LLMError> {
        Ok(None)
    }

    /// Returns trustworthy matching billable usage; unknown usage keeps the full admitted bound.
    fn settle_request_cost(
        &self,
        _bound: &crate::autonomy::ProviderCostBound,
        _response: &LLMResponse,
    ) -> Result<Option<crate::autonomy::ProviderCostSettlement>, LLMError> {
        Ok(None)
    }

    /// Settles only complete final stream usage from this implementation after normal EOF.
    /// The unsupported default retains the complete bound; errors, partial streams and drop never infer a refund.
    fn settle_stream_request_cost(
        &self,
        _bound: &crate::autonomy::ProviderCostBound,
        _usage: Option<&crate::TokenUsage>,
    ) -> Result<Option<crate::autonomy::ProviderCostSettlement>, LLMError> {
        Ok(None)
    }

    /// Reports whether a provider error is terminal for this exact attempt.
    ///
    /// Terminal errors represent local configuration, protocol, or history failures that retry,
    /// provider fallback, and static success responses must not hide. The default preserves the
    /// behavior of existing custom providers by classifying every error as recoverable.
    fn is_terminal_error(&self, _error: &LLMError) -> bool {
        false
    }
}

/// Higher-level LLM capabilities for agent operations
#[async_trait]
pub trait LLMCapability: Send + Sync {
    async fn select_tool(
        &self,
        context: &TaskContext,
        user_input: &str,
    ) -> Result<ToolSelection, LLMError>;

    async fn generate_tool_args(
        &self,
        tool_id: &str,
        user_input: &str,
        schema: &serde_json::Value,
    ) -> Result<serde_json::Value, LLMError>;

    async fn evaluate_yesno(
        &self,
        question: &str,
        context: &TaskContext,
    ) -> Result<(bool, String), LLMError>;

    async fn classify(&self, input: &str, categories: &[String])
    -> Result<(String, f32), LLMError>;

    async fn process_task(
        &self,
        context: &TaskContext,
        system_prompt: &str,
    ) -> Result<LLMResponse, LLMError>;
}

/// Task context for LLM operations
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskContext {
    pub current_state: Option<String>,
    pub available_tools: Vec<String>,
    pub memory_slots: HashMap<String, serde_json::Value>,
    pub recent_messages: Vec<ChatMessage>,
}

/// Tool selection result
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolSelection {
    pub tool_id: String,
    pub confidence: f32,
    pub reasoning: Option<String>,
}

/// LLM error types
#[derive(Debug, Error)]
pub enum LLMError {
    #[error("API error: {message}")]
    API {
        message: String,
        status: Option<u16>,
    },

    #[error("Network error: {0}")]
    Network(String),

    #[error("Rate limit exceeded: {retry_after:?}")]
    RateLimit {
        retry_after: Option<std::time::Duration>,
    },

    #[error("Configuration error: {0}")]
    Config(String),

    #[error("Model not found: {0}")]
    ModelNotFound(String),

    #[error("Content filtered: {0}")]
    ContentFiltered(String),

    #[error("Serialization error: {0}")]
    Serialization(String),

    #[error("Other error: {0}")]
    Other(String),
}

impl From<serde_json::Error> for LLMError {
    fn from(err: serde_json::Error) -> Self {
        LLMError::Serialization(err.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::FinishReason;

    struct LegacyProvider;

    struct TerminalProvider;

    #[async_trait]
    impl LLMProvider for LegacyProvider {
        async fn complete(
            &self,
            _messages: &[ChatMessage],
            _config: Option<&LLMConfig>,
        ) -> Result<LLMResponse, LLMError> {
            Ok(LLMResponse::new("legacy", FinishReason::Stop))
        }

        async fn complete_stream(
            &self,
            _messages: &[ChatMessage],
            _config: Option<&LLMConfig>,
        ) -> Result<
            Box<dyn futures::Stream<Item = Result<LLMChunk, LLMError>> + Unpin + Send>,
            LLMError,
        > {
            Ok(Box::new(futures::stream::empty()))
        }

        fn provider_name(&self) -> &str {
            "legacy"
        }

        fn supports(&self, _feature: LLMFeature) -> bool {
            false
        }
    }

    #[async_trait]
    impl LLMProvider for TerminalProvider {
        async fn complete(
            &self,
            messages: &[ChatMessage],
            config: Option<&LLMConfig>,
        ) -> Result<LLMResponse, LLMError> {
            LegacyProvider.complete(messages, config).await
        }

        async fn complete_stream(
            &self,
            messages: &[ChatMessage],
            config: Option<&LLMConfig>,
        ) -> Result<
            Box<dyn futures::Stream<Item = Result<LLMChunk, LLMError>> + Unpin + Send>,
            LLMError,
        > {
            LegacyProvider.complete_stream(messages, config).await
        }

        fn provider_name(&self) -> &str {
            "terminal"
        }

        fn supports(&self, _feature: LLMFeature) -> bool {
            false
        }

        fn is_terminal_error(&self, error: &LLMError) -> bool {
            matches!(error, LLMError::Config(_) | LLMError::Serialization(_))
        }
    }

    #[test]
    fn generation_preserves_legacy_text_but_cannot_drop_required_images() {
        let mut request = GenerationRequest::new(&[]);
        assert_eq!(
            request.check(&LegacyProvider).unwrap(),
            GenerationSupport::Unverified
        );
        request.required_images = 1;
        assert!(matches!(
            request.check(&LegacyProvider),
            Err(LLMError::Config(_))
        ));
    }

    #[test]
    fn additive_tool_methods_preserve_legacy_implementations() {
        let provider = LegacyProvider;
        let request = LLMToolRequest {
            tools: Vec::new(),
            choice: ToolChoice::Auto,
        };

        assert!(provider.configured_tool_choice().is_none());
        assert!(!provider.supports_tool_choice(&ToolChoice::Auto));
        assert!(!provider.is_terminal_error(&LLMError::Config("legacy".to_string())));
        let error = futures::executor::block_on(provider.complete_with_tools(&[], None, &request))
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("does not support native tool completion")
        );
    }

    #[test]
    fn terminal_error_classification_is_additive_and_provider_owned() {
        let provider = TerminalProvider;

        assert!(provider.is_terminal_error(&LLMError::Config("bad config".to_string())));
        assert!(provider.is_terminal_error(&LLMError::Serialization("bad history".to_string())));
        assert!(!provider.is_terminal_error(&LLMError::Network("temporary".to_string())));
    }
}
