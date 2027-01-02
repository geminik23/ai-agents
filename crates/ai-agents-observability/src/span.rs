use crate::context::SpanContext;
use crate::event::{EventStatus, EventType, ObservationError, ObservationTokenUsage};
use crate::manager::ObservabilityManager;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

/// Stopwatch for one observed span that records on explicit finish or Drop.
pub struct SpanGuard {
    manager: Arc<ObservabilityManager>,
    context: SpanContext,
    event_type: EventType,
    start_time: Instant,
    tokens: Option<ObservationTokenUsage>,
    status: EventStatus,
    error: Option<ObservationError>,
    tags: HashMap<String, String>,
    payload: Option<Value>,
    recorded: bool,
    pub(crate) usage: Option<Box<ai_agents_core::usage::UsageDetails>>,
}

impl SpanGuard {
    /// Creates a span guard with success status and an immediate start time.
    pub fn new(
        manager: Arc<ObservabilityManager>,
        context: SpanContext,
        event_type: EventType,
    ) -> Self {
        Self {
            manager,
            context,
            event_type,
            start_time: Instant::now(),
            tokens: None,
            status: EventStatus::Success,
            error: None,
            tags: HashMap::new(),
            payload: None,
            recorded: false,
            usage: None,
        }
    }

    pub(crate) async fn capture<F: std::future::Future>(&mut self, call: F) -> F::Output {
        match &mut self.usage {
            Some(details) => details.capture(call).await,
            None => call.await,
        }
    }

    pub(crate) fn set_reported_tokens(
        &mut self,
        tokens: ai_agents_core::TokenUsage,
        source: crate::TokenUsageSource,
    ) {
        let source = if self
            .usage
            .as_ref()
            .is_some_and(|details| details.adapter_estimate)
        {
            crate::TokenUsageSource::Estimated
        } else {
            source
        };
        if let Some(details) = self.usage.as_mut() {
            use ai_agents_core::usage::{UsageCount, UsageFields};
            if details.adapter_estimate {
                if !self.manager.config().tokens.estimate_when_missing {
                    return;
                }
                details.fields.input = Some(UsageCount::estimated(tokens.prompt_tokens.into()));
                details.fields.output =
                    Some(UsageCount::estimated(tokens.completion_tokens.into()));
                details.fields.total = Some(UsageCount::estimated(tokens.total_tokens.into()));
            } else if !details.fields.has_counts() && details.fields.invalid.is_empty() {
                details.fields = UsageFields::from_usage(tokens);
            }
        }
        self.tokens = Some(ObservationTokenUsage {
            input_tokens: tokens.prompt_tokens.into(),
            output_tokens: tokens.completion_tokens.into(),
            total_tokens: tokens.total_tokens.into(),
            source,
        });
    }

    pub(crate) fn counts_output(&self) -> bool {
        self.manager.config().tokens.count_output
    }

    // Fill only genuinely missing text fields. A total-only receipt does not identify either side.
    pub(crate) fn estimate_text(&mut self, input: u64, output: u64) {
        use ai_agents_core::usage::UsageCount;
        let Some(details) = self.usage.as_mut() else {
            return;
        };
        let fields = &mut details.fields;
        if fields.total.is_some() || !fields.invalid.is_empty() || details.invalid_usage {
            return;
        }
        let empty = !fields.has_counts();
        if fields.input.is_none() && input > 0 {
            fields.input = Some(UsageCount::estimated(input));
        }
        if fields.output.is_none() && output > 0 {
            fields.output = Some(UsageCount::estimated(output));
        }
        if empty
            && input > 0
            && output > 0
            && let Some(total) = input.checked_add(output)
        {
            fields.total = Some(UsageCount::estimated(total));
            self.tokens = Some(ObservationTokenUsage::new(
                input,
                output,
                crate::TokenUsageSource::Estimated,
            ));
        }
    }

    /// Attaches token usage collected from provider output or estimation.
    pub fn set_tokens(&mut self, tokens: ObservationTokenUsage) {
        self.tokens = Some(tokens);
    }

    /// Overrides the final status before recording.
    pub fn set_status(&mut self, status: EventStatus) {
        self.status = status;
    }

    /// Marks the span as failed and attaches error metadata.
    pub fn set_error(&mut self, error: ObservationError) {
        self.status = EventStatus::Error;
        self.error = Some(error);
    }

    /// Attaches optional payload data that will be redacted by the manager.
    pub fn set_payload(&mut self, payload: Value) {
        self.payload = Some(payload);
    }

    /// Adds a safe tag to the event before recording.
    pub fn add_tag(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.tags.insert(key.into(), value.into());
    }

    /// Records the span immediately and prevents duplicate Drop recording.
    pub fn record_now(&mut self) {
        if self.recorded {
            return;
        }
        self.recorded = true;
        if let Some(mut details) = self.usage.take() {
            // A provider may fail after supplying a candidate receipt. Keep evidence without pricing it.
            if self.status != EventStatus::Success {
                details.partial_usage = true;
                if details.fields.has_counts() || !details.fields.invalid.is_empty() {
                    details.provisional = Some(std::mem::take(&mut details.fields));
                }
                details.cached_input = None;
                details.cache_creation_input = None;
                details.reasoning_output = None;
                self.tokens = None;
            }
            crate::usage::attach(&mut self.tags, &details);
        }
        let event = self.manager.build_event_from_span(
            self.context.clone(),
            self.event_type.clone(),
            self.start_time.elapsed(),
            self.status.clone(),
            self.tokens.clone(),
            self.error.clone(),
            self.tags.clone(),
            self.payload.clone(),
        );
        let deferred = self
            .context
            .tags
            .get("runtime.defer_observation")
            .map(|value| value == "true")
            .unwrap_or(false);
        if deferred && let Some(branch_id) = self.context.tags.get("runtime.branch_id") {
            self.manager.record_pending_event(branch_id.clone(), event);
            return;
        }
        self.manager.record_event(event);
    }
}

impl Drop for SpanGuard {
    fn drop(&mut self) {
        self.record_now();
    }
}
