use crate::event::{EventType, ObservationError, ObservationPurpose, TokenUsageSource};
use crate::manager::ObservabilityManager;
use crate::span::SpanGuard;
use ai_agents_core::usage::{UsageDetails, UsageOrigin};
use ai_agents_core::{
    ChatMessage, ChoiceDecision, ChoiceRequest, LLMChunk, LLMConfig, LLMError, LLMFeature,
    LLMProvider, LLMResponse, LLMToolRequest, Tool, ToolCallClassification, ToolChoice,
    ToolExecutionContext, ToolPolicyBindings, ToolResult, ToolSafetyMetadata,
    native_observation_projection,
};
use async_trait::async_trait;
use futures::Stream;
use serde_json::Value;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

tokio::task_local! { static PRIVATE_PAYLOAD: (); }

/// Keep transient tool excerpts out of first-party prompt, argument and error capture, without suppressing accounting.
pub async fn private_payload<F: std::future::Future>(future: F) -> F::Output {
    PRIVATE_PAYLOAD.scope((), future).await
}

fn private() -> bool {
    PRIVATE_PAYLOAD.try_with(|_| ()).is_ok()
}

/// LLMProvider wrapper that measures calls while preserving the inner provider API.
pub struct ObservedLLMProvider {
    inner: Arc<dyn LLMProvider>,
    manager: Arc<ObservabilityManager>,
    alias: Option<String>,
    provider: String,
    model: String,
}

impl ObservedLLMProvider {
    /// Creates a wrapper for one registry alias and model identity.
    pub fn new(
        inner: Arc<dyn LLMProvider>,
        manager: Arc<ObservabilityManager>,
        alias: Option<String>,
        provider: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        Self {
            inner,
            manager,
            alias,
            provider: provider.into(),
            model: model.into(),
        }
    }

    fn start_call(&self, streaming: bool) -> SpanGuard {
        let mut span = self
            .manager
            .start_span(self.event_type(streaming), current_purpose());
        let mut details = UsageDetails::default();
        details.origin = self.inner.usage_origin();
        if matches!(details.origin, UsageOrigin::Mock | UsageOrigin::Replay) {
            details.http_attempts = Some(0);
        }
        span.usage = Some(Box::new(details));
        // Cancellation before a provider future returns must not produce a successful span.
        span.set_status(crate::EventStatus::Cancelled);
        span
    }

    fn event_type(&self, streaming: bool) -> EventType {
        EventType::LlmCall {
            provider: self.provider.clone(),
            model: self.model.clone(),
            alias: self.alias.clone(),
            streaming,
        }
    }

    /// Projects replay-bearing assistant and tool markers before first-party payload capture or hashing while leaving provider input untouched.
    fn observation_messages(messages: &[ChatMessage]) -> Result<Vec<ChatMessage>, LLMError> {
        messages
            .iter()
            .cloned()
            .map(|mut message| {
                if matches!(
                    message.role,
                    ai_agents_core::Role::Assistant
                        | ai_agents_core::Role::Tool
                        | ai_agents_core::Role::Function
                ) {
                    message.content = native_observation_projection(&message.content)?;
                }
                Ok(message)
            })
            .collect()
    }

    fn record_prompt_payload(
        &self,
        span: &mut SpanGuard,
        messages: &[ChatMessage],
    ) -> Result<(), LLMError> {
        if private() {
            return Ok(());
        }
        let projected = Self::observation_messages(messages)?;
        if self.manager.config().privacy.include_prompts {
            span.set_payload(serde_json::json!({"messages": projected}));
        } else if self.manager.config().privacy.hash_inputs {
            let text = projected
                .iter()
                .map(|message| message.content.as_str())
                .collect::<Vec<_>>()
                .join("\n");
            span.set_payload(
                serde_json::json!({"input": self.manager.redactor().redact_text(&text)}),
            );
        }
        Ok(())
    }
}

#[async_trait]
impl LLMProvider for ObservedLLMProvider {
    fn image_destination(&self) -> Option<String> {
        self.inner.image_destination()
    }
    fn input_token_limit(&self) -> Option<u32> {
        self.inner.input_token_limit()
    }
    fn configured_model(&self) -> Option<&str> {
        self.inner.configured_model()
    }

    fn usage_origin(&self) -> ai_agents_core::usage::UsageOrigin {
        self.inner.usage_origin()
    }

    fn auxiliary_config(&self, max_tokens: u32) -> LLMConfig {
        self.inner.auxiliary_config(max_tokens)
    }

    fn uses_choice_for_routing(&self) -> bool {
        self.inner.uses_choice_for_routing()
    }

    fn validate_choice(&self, request: &ChoiceRequest<'_>) -> Result<(), LLMError> {
        self.inner.validate_choice(request)
    }

    fn manages_choice_admission(&self) -> bool {
        self.inner.manages_choice_admission()
    }

    async fn choose(&self, request: &ChoiceRequest<'_>) -> Result<ChoiceDecision, LLMError> {
        if !self.manager.config().latency.track_llm {
            return self.inner.choose(request).await;
        }
        // Choice payloads may contain application-specific labels and user input.
        let mut span = self.start_call(false);
        let result = span.capture(self.inner.choose(request)).await;
        match &result {
            Ok(decision) => {
                span.set_status(crate::EventStatus::Success);
                if let Some(tokens) = decision.usage {
                    span.set_reported_tokens(tokens, TokenUsageSource::Provider);
                }
            }
            Err(error) => span.set_error(ObservationError::new(
                llm_error_kind(error),
                error.to_string(),
            )),
        }
        result
    }

    async fn complete(
        &self,
        messages: &[ChatMessage],
        config: Option<&LLMConfig>,
    ) -> std::result::Result<LLMResponse, LLMError> {
        if !self.manager.config().latency.track_llm {
            return self.inner.complete(messages, config).await;
        }
        let mut span = self.start_call(false);
        self.record_prompt_payload(&mut span, messages)?;

        match span.capture(self.inner.complete(messages, config)).await {
            Ok(response) => {
                span.set_status(crate::EventStatus::Success);
                if let Some(tokens) = response.usage {
                    span.set_reported_tokens(tokens, TokenUsageSource::Provider);
                } else if self.manager.config().tokens.estimate_when_missing {
                    let policy = &self.manager.config().tokens;
                    span.estimate_text(
                        if policy.count_input {
                            estimate_messages(messages)
                        } else {
                            0
                        },
                        if policy.count_output {
                            estimate_chars(response.content.chars().count())
                        } else {
                            0
                        },
                    );
                }
                if !private() && self.manager.config().privacy.include_responses {
                    span.set_payload(serde_json::json!({"response": response.content}));
                }
                Ok(response)
            }
            Err(error) => {
                span.set_error(ObservationError::new(
                    llm_error_kind(&error),
                    if private() {
                        "private request failed".to_string()
                    } else {
                        error.to_string()
                    },
                ));
                Err(error)
            }
        }
    }

    async fn complete_with_tools(
        &self,
        messages: &[ChatMessage],
        config: Option<&LLMConfig>,
        request: &LLMToolRequest,
    ) -> std::result::Result<LLMResponse, LLMError> {
        if !self.manager.config().latency.track_llm {
            return self
                .inner
                .complete_with_tools(messages, config, request)
                .await;
        }
        let mut span = self.start_call(false);
        self.record_prompt_payload(&mut span, messages)?;

        match span
            .capture(self.inner.complete_with_tools(messages, config, request))
            .await
        {
            Ok(response) => {
                span.set_status(crate::EventStatus::Success);
                if let Some(tokens) = response.usage {
                    span.set_reported_tokens(tokens, TokenUsageSource::Provider);
                } else if self.manager.config().tokens.estimate_when_missing {
                    let policy = &self.manager.config().tokens;
                    span.estimate_text(
                        if policy.count_input {
                            estimate_messages(messages)
                        } else {
                            0
                        },
                        if policy.count_output {
                            estimate_chars(response.content.chars().count())
                        } else {
                            0
                        },
                    );
                }
                if !private() && self.manager.config().privacy.include_responses {
                    span.set_payload(serde_json::json!({"response": response.content}));
                }
                Ok(response)
            }
            Err(error) => {
                span.set_error(ObservationError::new(
                    llm_error_kind(&error),
                    if private() {
                        "private request failed".to_string()
                    } else {
                        error.to_string()
                    },
                ));
                Err(error)
            }
        }
    }

    fn manages_invocation_admission(&self) -> bool {
        self.inner.manages_invocation_admission()
    }

    fn priced_capability_identity(&self) -> Option<String> {
        self.inner.priced_capability_identity()
    }
    fn request_cost_bound(
        &self,
        request: &ai_agents_core::autonomy::ProviderRequest<'_>,
    ) -> std::result::Result<Option<ai_agents_core::autonomy::ProviderCostBound>, LLMError> {
        self.inner.request_cost_bound(request)
    }
    fn settle_request_cost(
        &self,
        bound: &ai_agents_core::autonomy::ProviderCostBound,
        response: &LLMResponse,
    ) -> std::result::Result<Option<ai_agents_core::autonomy::ProviderCostSettlement>, LLMError>
    {
        self.inner.settle_request_cost(bound, response)
    }

    fn settle_stream_request_cost(
        &self,
        bound: &ai_agents_core::autonomy::ProviderCostBound,
        usage: Option<&ai_agents_core::TokenUsage>,
    ) -> std::result::Result<Option<ai_agents_core::autonomy::ProviderCostSettlement>, LLMError>
    {
        self.inner.settle_stream_request_cost(bound, usage)
    }

    fn allows_prompt_tools(&self) -> bool {
        self.inner.allows_prompt_tools()
    }

    fn configured_tool_choice(&self) -> Option<ToolChoice> {
        self.inner.configured_tool_choice()
    }

    fn supports_tool_choice(&self, choice: &ToolChoice) -> bool {
        self.inner.supports_tool_choice(choice)
    }

    async fn complete_stream(
        &self,
        messages: &[ChatMessage],
        config: Option<&LLMConfig>,
    ) -> std::result::Result<
        Box<dyn Stream<Item = std::result::Result<LLMChunk, LLMError>> + Unpin + Send>,
        LLMError,
    > {
        if !self.manager.config().latency.track_llm {
            return self.inner.complete_stream(messages, config).await;
        }
        let mut span = self.start_call(true);
        self.record_prompt_payload(&mut span, messages)?;
        let estimated_input_tokens = if self.manager.config().tokens.estimate_when_missing
            && self.manager.config().tokens.count_input
        {
            estimate_messages(messages)
        } else {
            0
        };
        let inner = match span
            .capture(self.inner.complete_stream(messages, config))
            .await
        {
            Ok(stream) => stream,
            Err(error) => {
                span.set_error(ObservationError::new(
                    llm_error_kind(&error),
                    if private() {
                        "private request failed".to_string()
                    } else {
                        error.to_string()
                    },
                ));
                return Err(error);
            }
        };
        Ok(Box::new(ObservedLLMStream::new(
            inner,
            span,
            estimated_input_tokens,
            self.manager.config().tokens.estimate_when_missing,
        )))
    }

    fn provider_name(&self) -> &str {
        self.inner.provider_name()
    }

    fn supports(&self, feature: LLMFeature) -> bool {
        self.inner.supports(feature)
    }

    fn validate_image_generation(
        &self,
        request: &ai_agents_core::GenerationRequest<'_>,
    ) -> Result<(), LLMError> {
        self.inner.validate_image_generation(request)
    }

    // Image bytes and provider diagnostics are not observation payloads. Text alone cannot estimate this request.
    async fn complete_images(
        &self,
        request: ai_agents_core::ImageRequest<'_>,
    ) -> Result<LLMResponse, LLMError> {
        if !self.manager.config().latency.track_llm {
            return self.inner.complete_images(request).await;
        }
        let mut span = self.start_call(false);
        let result = span.capture(self.inner.complete_images(request)).await;
        match &result {
            Ok(response) => {
                span.set_status(crate::EventStatus::Success);
                if let Some(usage) = response.usage {
                    span.set_reported_tokens(usage, TokenUsageSource::Provider);
                }
            }
            Err(error) => span.set_error(ObservationError::new(
                llm_error_kind(error),
                "image generation failed".to_string(),
            )),
        }
        result
    }

    async fn stream_images(
        &self,
        request: ai_agents_core::ImageRequest<'_>,
    ) -> Result<ai_agents_core::ImageStream, LLMError> {
        if !self.manager.config().latency.track_llm {
            return self.inner.stream_images(request).await;
        }
        let mut span = self.start_call(true);
        let inner = span
            .capture(self.inner.stream_images(request))
            .await
            .inspect_err(|error| {
                span.set_error(ObservationError::new(
                    llm_error_kind(error),
                    "image stream failed".to_string(),
                ));
            })?;
        Ok(Box::new(ObservedLLMStream::new(inner, span, 0, false)))
    }

    fn validate_generation(
        &self,
        request: &ai_agents_core::GenerationRequest<'_>,
    ) -> Result<ai_agents_core::GenerationSupport, LLMError> {
        self.inner.validate_generation(request)
    }

    fn validate_blocking_stream_fallback(&self) -> Result<(), LLMError> {
        self.inner.validate_blocking_stream_fallback()
    }

    fn is_terminal_error(&self, error: &LLMError) -> bool {
        self.inner.is_terminal_error(error)
    }
}

/// Tool wrapper that measures execution without changing tool identity or schema.
pub struct ObservedTool {
    inner: Arc<dyn Tool>,
    manager: Arc<ObservabilityManager>,
}

impl ObservedTool {
    /// Creates a wrapper around an already registered tool.
    pub fn new(inner: Arc<dyn Tool>, manager: Arc<ObservabilityManager>) -> Self {
        Self { inner, manager }
    }

    // Apply output permission consistently before any error/payload reaches retention or export, without changing the actual result.
    fn record_result(&self, span: &mut crate::SpanGuard, result: &ToolResult) {
        if !result.success {
            span.set_error(ObservationError::new(
                "tool_error",
                crate::redaction::tool_error_text(&self.manager.config().privacy, &result.output),
            ));
        }
        if self.manager.config().privacy.include_tool_outputs {
            span.set_payload(serde_json::json!({"output": result.output.clone()}));
        }
    }
}

#[async_trait]
impl Tool for ObservedTool {
    fn bind_host_operation(&self) -> Option<ai_agents_core::HostToolBinding> {
        let mut binding = self.inner.bind_host_operation()?;
        binding.tool = Arc::new(Self::new(binding.tool, self.manager.clone()));
        Some(binding)
    }

    fn id(&self) -> &str {
        self.inner.id()
    }

    fn name(&self) -> &str {
        self.inner.name()
    }

    fn description(&self) -> &str {
        self.inner.description()
    }

    fn input_schema(&self) -> Value {
        self.inner.input_schema()
    }

    fn safety_metadata(&self) -> ToolSafetyMetadata {
        self.inner.safety_metadata()
    }

    fn classify_call(&self, args: &Value) -> ToolCallClassification {
        self.inner.classify_call(args)
    }

    fn task_question(&self, args: &Value) -> ai_agents_core::Result<Option<Value>> {
        self.inner.task_question(args)
    }

    fn task_question_result(
        &self,
        args: &Value,
        answer: &Value,
    ) -> ai_agents_core::Result<ToolResult> {
        self.inner.task_question_result(args, answer)
    }

    /// Resumed answers retain execution timing without creating observations during pure answer preflight.
    async fn execute_task_question(
        &self,
        args: Value,
        answer: Value,
        ctx: ToolExecutionContext,
    ) -> ToolResult {
        if !self.manager.config().latency.track_tools {
            return self.inner.execute_task_question(args, answer, ctx).await;
        }
        let mut span = self.manager.start_span(
            EventType::ToolCall {
                tool_id: self.inner.id().to_string(),
            },
            current_purpose(),
        );
        if !private() && self.manager.config().privacy.include_tool_args {
            span.set_payload(serde_json::json!({"args":args.clone()}));
        }
        let result = self.inner.execute_task_question(args, answer, ctx).await;
        self.record_result(&mut span, &result);
        result
    }

    fn manages_task_todos(&self) -> bool {
        self.inner.manages_task_todos()
    }

    fn prepare_write_footprint(
        &self,
        args: &Value,
        ctx: &ToolExecutionContext,
        max_targets: usize,
    ) -> ai_agents_core::Result<Option<ai_agents_core::autonomy::ToolWriteAdmission>> {
        self.inner.prepare_write_footprint(args, ctx, max_targets)
    }

    fn prepare_question_write_footprint(
        &self,
        args: &Value,
        ctx: &ToolExecutionContext,
        max_targets: usize,
    ) -> ai_agents_core::Result<Option<ai_agents_core::autonomy::ToolWriteAdmission>> {
        self.inner
            .prepare_question_write_footprint(args, ctx, max_targets)
    }

    fn declared_write_footprint(
        &self,
        args: &Value,
        ctx: &ToolExecutionContext,
        max_targets: usize,
    ) -> ai_agents_core::Result<Option<ai_agents_core::autonomy::ToolWriteFootprint>> {
        self.inner.declared_write_footprint(args, ctx, max_targets)
    }

    fn policy_bindings(&self) -> ToolPolicyBindings {
        self.inner.policy_bindings()
    }

    fn supports_task_messages(&self) -> bool {
        self.inner.supports_task_messages()
    }

    /// Task transfer retains instrumentation without turning a safe suspension into a tool error.
    async fn execute_task(
        &self,
        args: Value,
        ctx: ToolExecutionContext,
    ) -> ai_agents_core::Result<ToolResult> {
        if !self.manager.config().latency.track_tools {
            return self.inner.execute_task(args, ctx).await;
        }
        let mut span = self.manager.start_span(
            EventType::ToolCall {
                tool_id: self.inner.id().to_string(),
            },
            current_purpose(),
        );
        if !private() && self.manager.config().privacy.include_tool_args {
            span.set_payload(serde_json::json!({"args":args.clone()}));
        }
        let result = self.inner.execute_task(args, ctx).await;
        match &result {
            Ok(output) => self.record_result(&mut span, output),
            Err(ai_agents_core::AgentError::TaskSuspended(_)) => {}
            Err(error) => span.set_error(ObservationError::new(
                "tool_error",
                crate::redaction::tool_error_text(
                    &self.manager.config().privacy,
                    &error.to_string(),
                ),
            )),
        }
        result
    }

    async fn execute(&self, args: Value, ctx: ToolExecutionContext) -> ToolResult {
        if !self.manager.config().latency.track_tools {
            return self.inner.execute(args, ctx).await;
        }
        let mut span = self.manager.start_span(
            EventType::ToolCall {
                tool_id: self.inner.id().to_string(),
            },
            current_purpose(),
        );
        if !private() && self.manager.config().privacy.include_tool_args {
            span.set_payload(serde_json::json!({"args": args.clone()}));
        }
        let result = self.inner.execute(args, ctx).await;
        self.record_result(&mut span, &result);
        result
    }
}

/// Streaming wrapper that records a span when the stream ends or is dropped.
struct ObservedLLMStream {
    inner: Box<dyn Stream<Item = std::result::Result<LLMChunk, LLMError>> + Unpin + Send>,
    span: Option<SpanGuard>,
    estimated_input_tokens: u64,
    output_chars: usize,
    final_usage: Option<ai_agents_core::TokenUsage>,
    saw_final: bool,
    estimate_when_missing: bool,
}

impl ObservedLLMStream {
    fn new(
        inner: Box<dyn Stream<Item = std::result::Result<LLMChunk, LLMError>> + Unpin + Send>,
        span: SpanGuard,
        estimated_input_tokens: u64,
        estimate_when_missing: bool,
    ) -> Self {
        Self {
            inner,
            span: Some(span),
            estimated_input_tokens,
            output_chars: 0,
            final_usage: None,
            saw_final: false,
            estimate_when_missing,
        }
    }

    fn finish(&mut self, completed: bool) {
        let Some(mut span) = self.span.take() else {
            return;
        };
        if let Some(details) = &mut span.usage {
            details.stream_terminal = Some(self.saw_final);
            details.clean_eof = Some(completed);
            if !completed
                && let Some(usage) = self.final_usage
                && !details.fields.has_counts()
            {
                details.provisional = Some(ai_agents_core::usage::UsageFields::from_usage(usage));
            }
        }
        if completed {
            span.set_status(crate::EventStatus::Success);
            if !self.saw_final
                && let Some(details) = &mut span.usage
            {
                // Some legacy streams end on EOF. Never upgrade a cumulative frame to a receipt.
                details.partial_usage = true;
            }
            if let Some(usage) = self.final_usage {
                span.set_reported_tokens(usage, TokenUsageSource::StreamFinalChunk);
            } else if self.estimate_when_missing {
                span.estimate_text(
                    self.estimated_input_tokens,
                    estimate_chars(self.output_chars),
                );
            }
        } else if let Some(details) = &mut span.usage {
            details.partial_usage = true;
            details.cached_input = None;
            details.reasoning_output = None;
        }
        span.record_now();
    }
}

impl Stream for ObservedLLMStream {
    type Item = std::result::Result<LLMChunk, LLMError>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        let poll = || Pin::new(&mut this.inner).poll_next(cx);
        let next = match this.span.as_mut().and_then(|s| s.usage.as_mut()) {
            Some(details) => details.during(poll),
            None => return Pin::new(&mut this.inner).poll_next(cx),
        };
        match &next {
            Poll::Ready(Some(Ok(chunk))) => {
                if this.estimate_when_missing
                    && this.span.as_ref().is_some_and(SpanGuard::counts_output)
                {
                    this.output_chars = this
                        .output_chars
                        .saturating_add(chunk.delta.chars().count());
                }
                // The managed layer can still return an error after a final frame.
                if this.saw_final {
                    this.final_usage = None;
                    if let Some(details) = this.span.as_mut().and_then(|s| s.usage.as_mut()) {
                        details.invalid_usage = true;
                        details.partial_usage = true;
                        if details.fields.has_counts() {
                            details.provisional = Some(std::mem::take(&mut details.fields));
                        }
                        details.cached_input = None;
                        details.cache_creation_input = None;
                        details.reasoning_output = None;
                    }
                } else if chunk.is_final {
                    this.saw_final = true;
                    this.final_usage = chunk.usage;
                } else if let Some(usage) = chunk.usage
                    && let Some(details) = this.span.as_mut().and_then(|s| s.usage.as_mut())
                {
                    details.provisional =
                        Some(ai_agents_core::usage::UsageFields::from_usage(usage));
                }
            }
            Poll::Ready(Some(Err(error))) => {
                if let Some(span) = &mut this.span {
                    span.set_error(ObservationError::new(
                        llm_error_kind(error),
                        if private() {
                            "private request failed".to_string()
                        } else {
                            error.to_string()
                        },
                    ));
                }
                this.finish(false);
            }
            Poll::Ready(None) => this.finish(true),
            Poll::Pending => {}
        }
        next
    }
}

impl Unpin for ObservedLLMStream {}

impl Drop for ObservedLLMStream {
    fn drop(&mut self) {
        self.finish(false);
    }
}

fn current_purpose() -> ObservationPurpose {
    crate::context::current_observation_context()
        .map(|context| context.purpose)
        .unwrap_or_default()
}

fn estimate_messages(messages: &[ChatMessage]) -> u64 {
    messages
        .iter()
        .map(|message| {
            // Opaque replay state and private reasoning are never a proxy for text token counts.
            if matches!(
                message.role,
                ai_agents_core::Role::Assistant
                    | ai_agents_core::Role::Tool
                    | ai_agents_core::Role::Function
            ) {
                native_observation_projection(&message.content)
                    .map_or(0, |text| estimate_chars(text.chars().count()))
            } else {
                estimate_chars(message.content.chars().count())
            }
        })
        .fold(0, u64::saturating_add)
}

fn estimate_chars(chars: usize) -> u64 {
    chars.div_ceil(4) as u64
}

fn llm_error_kind(error: &LLMError) -> &'static str {
    match error {
        LLMError::API { .. } => "api",
        LLMError::Network(_) => "network",
        LLMError::RateLimit { .. } => "rate_limit",
        LLMError::Config(_) => "config",
        LLMError::ModelNotFound(_) => "model_not_found",
        LLMError::ContentFiltered(_) => "content_filtered",
        LLMError::Serialization(_) => "serialization",
        LLMError::Other(_) => "other",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ObservabilityConfig;
    use ai_agents_core::{FinishReason, LLMToolDefinition};
    use std::sync::atomic::{AtomicBool, Ordering};

    struct NativeProvider {
        called: AtomicBool,
    }

    #[async_trait]
    impl LLMProvider for NativeProvider {
        async fn complete(
            &self,
            _messages: &[ChatMessage],
            _config: Option<&LLMConfig>,
        ) -> Result<LLMResponse, LLMError> {
            Ok(LLMResponse::new("plain", FinishReason::Stop))
        }

        async fn complete_with_tools(
            &self,
            _messages: &[ChatMessage],
            _config: Option<&LLMConfig>,
            request: &LLMToolRequest,
        ) -> Result<LLMResponse, LLMError> {
            self.called.store(true, Ordering::SeqCst);
            if request.choice == ToolChoice::Required {
                let mut response = LLMResponse::new("", FinishReason::ToolCall);
                response.set_tool_calls(vec![ai_agents_core::ToolCall {
                    id: "lookup".into(),
                    name: "search".into(),
                    arguments: serde_json::json!({"text":"private-argument"}),
                }])?;
                return Ok(response);
            }
            Ok(LLMResponse::new("native", FinishReason::Stop))
        }

        async fn complete_stream(
            &self,
            _messages: &[ChatMessage],
            _config: Option<&LLMConfig>,
        ) -> Result<Box<dyn Stream<Item = Result<LLMChunk, LLMError>> + Unpin + Send>, LLMError>
        {
            Ok(Box::new(futures::stream::empty()))
        }

        fn provider_name(&self) -> &str {
            "native-test"
        }

        fn configured_tool_choice(&self) -> Option<ToolChoice> {
            Some(ToolChoice::Required)
        }

        fn supports_tool_choice(&self, choice: &ToolChoice) -> bool {
            matches!(choice, ToolChoice::Auto | ToolChoice::Required)
        }

        fn supports(&self, _feature: LLMFeature) -> bool {
            false
        }

        fn is_terminal_error(&self, error: &LLMError) -> bool {
            matches!(error, LLMError::Serialization(_))
        }
    }

    #[tokio::test]
    async fn provider_usage_stream_requires_a_terminal_receipt_and_clean_eof() {
        use futures::StreamExt;
        for mode in ["ok", "early", "drop", "error", "missing"] {
            let manager = ObservabilityManager::new(ObservabilityConfig {
                enabled: true,
                ..Default::default()
            });
            let provider = ObservedLLMProvider::new(
                Arc::new(NativeProvider {
                    called: AtomicBool::new(false),
                }),
                manager.clone(),
                None,
                "test",
                "m",
            );
            let mut early = LLMChunk::new("data", false);
            early.usage = Some(ai_agents_core::TokenUsage::new(2, 1));
            let mut chunks = vec![Ok(early)];
            if mode != "early" {
                chunks.push(Ok(LLMChunk::final_chunk(
                    "",
                    FinishReason::Stop,
                    (mode != "missing").then_some(ai_agents_core::TokenUsage::new(3, 4)),
                )));
            }
            if mode == "error" {
                chunks.push(Err(LLMError::Network("lost".into())));
            }
            let mut stream = ObservedLLMStream::new(
                Box::new(futures::stream::iter(chunks)),
                provider.start_call(true),
                1,
                true,
            );
            while let Some(item) = stream.next().await {
                if mode == "drop" && item.unwrap().is_final {
                    break;
                }
            }
            drop(stream);
            let usage = manager.provider_usage();
            assert_eq!(usage.total.calls, 1);
            let call = &usage.calls[0];
            assert_eq!(call.details.stream_terminal, Some(mode != "early"));
            assert_eq!(
                call.details.clean_eof,
                Some(!matches!(mode, "drop" | "error"))
            );
            let expected = if matches!(mode, "drop" | "error") {
                7
            } else {
                3
            };
            assert_eq!(
                call.details
                    .provisional
                    .as_ref()
                    .unwrap()
                    .total
                    .unwrap()
                    .value,
                expected
            );
            if mode != "ok" {
                assert_eq!(usage.total.reported_tokens, 0);
            }
            match mode {
                "ok" => assert_eq!(call.tokens.as_ref().unwrap().total_tokens, 7),
                "missing" | "early" => assert_eq!(
                    call.tokens.as_ref().unwrap().source,
                    TokenUsageSource::Estimated
                ),
                _ => assert!(call.details.partial_usage && call.tokens.is_none()),
            }
        }
    }

    #[tokio::test]
    async fn missing_usage_on_a_tool_only_response_never_creates_an_output_count() {
        for estimate in [true, false] {
            let mut cfg = ObservabilityConfig {
                enabled: true,
                ..Default::default()
            };
            cfg.tokens.estimate_when_missing = estimate;
            let manager = ObservabilityManager::new(cfg);
            let provider = ObservedLLMProvider::new(
                Arc::new(NativeProvider {
                    called: AtomicBool::new(false),
                }),
                manager.clone(),
                None,
                "host",
                "model",
            );
            let request = LLMToolRequest {
                tools: vec![LLMToolDefinition {
                    name: "search".into(),
                    description: "Find".into(),
                    input_schema: serde_json::json!({"type":"object"}),
                }],
                choice: ToolChoice::Required,
            };
            let response = provider
                .complete_with_tools(&[ChatMessage::user("text")], None, &request)
                .await
                .unwrap();
            assert!(response.content.is_empty() && response.tool_calls().unwrap().is_some());
            let report = manager.provider_usage();
            let fields = &report.calls[0].details.fields;
            assert_eq!(
                fields.input,
                estimate.then_some(crate::UsageCount::estimated(1))
            );
            assert!(fields.output.is_none() && fields.total.is_none());
            assert!(
                !serde_json::to_string(&report)
                    .unwrap()
                    .contains("private-argument")
            );
        }
    }

    #[tokio::test]
    async fn observed_provider_delegates_native_tool_methods() {
        let inner = Arc::new(NativeProvider {
            called: AtomicBool::new(false),
        });
        let observed = ObservedLLMProvider::new(
            inner.clone(),
            ObservabilityManager::new(ObservabilityConfig::default()),
            None,
            "native-test",
            "test-model",
        );
        let request = LLMToolRequest {
            tools: vec![LLMToolDefinition {
                name: "calculator".to_string(),
                description: "Calculate".to_string(),
                input_schema: serde_json::json!({"type": "object"}),
            }],
            choice: ToolChoice::Auto,
        };

        let response = observed
            .complete_with_tools(&[ChatMessage::user("calculate")], None, &request)
            .await
            .unwrap();

        assert_eq!(response.content, "native");
        assert!(inner.called.load(Ordering::SeqCst));
        assert_eq!(
            observed.configured_tool_choice(),
            Some(ToolChoice::Required)
        );
        assert!(observed.supports_tool_choice(&ToolChoice::Auto));
        assert!(observed.is_terminal_error(&LLMError::Serialization("native history".to_string())));
    }

    #[test]
    fn observation_projection_removes_provider_state_without_mutating_history() {
        let call = ai_agents_core::ToolCall {
            id: "call-1".to_string(),
            name: "lookup".to_string(),
            arguments: serde_json::json!({"query": "safe"}),
        };
        let state = ai_agents_core::NativeProviderState::new(
            "exchange-1",
            "google",
            "generateContent",
            ai_agents_core::NativeProviderTarget::new(
                "https://generativelanguage.googleapis.com/v1beta/",
                "gemini-3.7-flash",
            )
            .unwrap(),
            serde_json::json!({
                "role": "model",
                "parts": [{
                    "functionCall": {"name": "lookup", "args": {"query": "safe"}},
                    "thoughtSignature": "signature-must-not-be-observed"
                }]
            }),
            vec![ai_agents_core::NativeCallBinding::new("call-1", 0).unwrap()],
        )
        .unwrap();
        let stored =
            ai_agents_core::encode_native_tool_call_markers(&[call], Some(&state)).unwrap();
        let messages = vec![ChatMessage::assistant(&stored)];

        let projected = ObservedLLMProvider::observation_messages(&messages).unwrap();

        assert!(
            !projected[0]
                .content
                .contains("signature-must-not-be-observed")
        );
        assert!(
            messages[0]
                .content
                .contains("signature-must-not-be-observed")
        );
    }
}
