//! Model-only accounting for a retained observation window, not a billing ledger.
use crate::{
    CostSource, EventStatus, EventType, ObservationEvent, ObservationPurpose,
    ObservationTokenUsage, TokenUsageSource, UsageDetails, UsageOrigin,
};
use serde::Serialize;
use std::collections::HashMap;

// Carry bounded protocol facts through the existing deferred-branch queue and snapshots
// without changing public event literals or requiring raw payload export.
const DETAILS: &str = "provider_usage";
const KEY: &str = "pricing_key";
const BASIS: &str = "pricing_basis";

pub(crate) fn attach(tags: &mut HashMap<String, String>, details: &UsageDetails) {
    if let Ok(json) = serde_json::to_string(details) {
        tags.insert(DETAILS.into(), json);
    }
}

fn details(event: &ObservationEvent) -> UsageDetails {
    event
        .tags
        .get(DETAILS)
        .and_then(|s| serde_json::from_str(s).ok())
        .unwrap_or_default()
}

/// Quote before redaction, then export only validated counters, model IDs and configured keys.
pub(crate) fn prepare(
    event: &mut ObservationEvent,
    config: &crate::ObservabilityConfig,
    estimator: &crate::CostEstimator,
) -> Option<(UsageDetails, Option<String>, &'static str)> {
    let EventType::LlmCall {
        provider, model, ..
    } = &event.event_type
    else {
        return None;
    };
    let mut facts = details(event);
    facts.reported_model = facts
        .reported_model
        .filter(|id| ai_agents_core::usage::is_model_id(id));
    let measured = event.tokens.as_ref().filter(|tokens| {
        matches!(
            tokens.source,
            TokenUsageSource::Provider | TokenUsageSource::StreamFinalChunk
        )
    });
    if measured.is_some_and(|t| t.input_tokens.checked_add(t.output_tokens) != Some(t.total_tokens))
        || !config.tokens.count_input
        || !config.tokens.count_output
    {
        facts.partial_usage = true;
    }
    if let Some(tokens) =
        measured.filter(|_| config.tokens.count_input && config.tokens.count_output)
    {
        if u64::from(facts.cached_input.unwrap_or_default())
            + u64::from(facts.cache_creation_input.unwrap_or_default())
            > tokens.input_tokens
        {
            facts.invalid_usage = true;
            facts.cached_input = None;
            facts.cache_creation_input = None;
        }
        if u64::from(facts.reasoning_output.unwrap_or_default()) > tokens.output_tokens {
            facts.invalid_usage = true;
            facts.reasoning_output = None;
        }
    }
    if !config.tokens.count_input || measured.is_none() {
        facts.cached_input = None;
        facts.cache_creation_input = None;
    }
    if !config.tokens.count_output || measured.is_none() {
        facts.reasoning_output = None;
    }
    let mut key = None;
    let basis = if event.cost.is_some() {
        "supplied"
    } else if !config.cost.enabled {
        "disabled"
    } else if event
        .tokens
        .as_ref()
        .is_none_or(|t| t.source == TokenUsageSource::Missing)
    {
        "missing_usage"
    } else if facts.partial_usage {
        "incomplete_usage"
    } else {
        let (cost, matched, cached) = estimator.quote(
            Some(provider),
            Some(model),
            event.tokens.as_ref(),
            facts.cached_input,
        );
        event.cost = cost;
        key = matched;
        if key.is_none() {
            if config.cost.unknown_price_policy == crate::UnknownPricePolicy::Error {
                event
                    .tags
                    .insert("cost_error".into(), "unknown_price".into());
            }
            if model.is_empty() {
                "unknown_model"
            } else {
                "unknown_price"
            }
        } else if cached {
            "cached_input"
        } else {
            "flat"
        }
    };
    Some((facts, key, basis))
}

pub(crate) fn finish(
    event: &mut ObservationEvent,
    (facts, key, basis): (UsageDetails, Option<String>, &'static str),
) {
    attach(&mut event.tags, &facts);
    event.tags.remove(KEY);
    if let Some(key) = key {
        event.tags.insert(KEY.into(), key);
    }
    event.tags.insert(BASIS.into(), basis.into());
}

/// One observed provider invocation. An absent model or price is not a zero.
#[derive(Debug, Clone, Serialize)]
#[non_exhaustive]
pub struct ProviderCall {
    pub provider: String,
    pub alias: Option<String>,
    pub purpose: String,
    pub requested_model: Option<String>,
    /// Absent if either identifier is unavailable. A version suffix is not evidence of equivalence.
    pub model_mismatch: Option<bool>,
    pub streaming: bool,
    pub status: EventStatus,
    pub tokens: Option<ObservationTokenUsage>,
    #[serde(flatten)]
    pub details: UsageDetails,
    pub pricing_key: Option<String>,
    pub pricing_basis: String,
    pub estimated_usd: Option<f64>,
}

/// Counts apply to observed LLM spans, never tool or lifecycle events.
#[derive(Debug, Clone, Default, Serialize)]
#[non_exhaustive]
pub struct UsageTotals {
    pub calls: u64,
    pub reported: u64,
    pub estimated: u64,
    pub missing: u64,
    pub simulated: u64,
    pub reported_tokens: u64,
    pub estimated_tokens: u64,
    pub priced: u64,
    pub unpriced: u64,
    pub known_http_attempts: u64,
    pub unknown_attempt_calls: u64,
    pub estimated_usd: Option<f64>,
    pub partial: bool,
}

impl UsageTotals {
    fn include(&mut self, call: &ProviderCall) {
        self.calls += 1;
        if matches!(call.details.origin, UsageOrigin::Mock | UsageOrigin::Replay) {
            self.simulated += 1;
        }
        match call.tokens.as_ref() {
            Some(tokens) if tokens.source == TokenUsageSource::Estimated => {
                self.estimated += 1;
                self.estimated_tokens = self.estimated_tokens.saturating_add(tokens.total_tokens);
            }
            Some(tokens) if tokens.source != TokenUsageSource::Missing => {
                self.reported += 1;
                self.reported_tokens = self.reported_tokens.saturating_add(tokens.total_tokens);
            }
            _ => self.missing += 1,
        }
        if let Some(n) = call.details.http_attempts {
            self.known_http_attempts = self.known_http_attempts.saturating_add(n);
        } else {
            self.unknown_attempt_calls += 1;
        }
        if let Some(cost) = call.estimated_usd {
            self.priced += 1;
            *self.estimated_usd.get_or_insert(0.0) += cost;
        } else {
            self.unpriced += 1;
        }
        self.partial |= call.estimated_usd.is_none()
            || call.details.partial_usage
            || call.details.invalid_usage
            || call.details.model_conflict
            || call.status != EventStatus::Success
            || call.details.http_attempts.is_some_and(|n| n > 1);
    }
}

/// Model usage for retained events only. A priced call is still an estimate, not an invoice.
#[derive(Debug, Clone, Default, Serialize)]
#[non_exhaustive]
pub struct ProviderUsage {
    pub total: UsageTotals,
    pub agent: UsageTotals,
    pub judge: UsageTotals,
    pub observations_incomplete: bool,
    pub calls: Vec<ProviderCall>,
}

impl ProviderUsage {
    /// Use the same deduplicated, redacted events as the owning report.
    pub fn from_events<'a>(
        events: impl IntoIterator<Item = &'a ObservationEvent>,
        incomplete: bool,
    ) -> Self {
        let mut result = Self {
            observations_incomplete: incomplete,
            ..Self::default()
        };
        result.total.partial = incomplete;
        for event in events {
            let EventType::LlmCall {
                provider,
                model,
                alias,
                streaming,
            } = &event.event_type
            else {
                continue;
            };
            let details = details(event);
            let requested_model = (!model.is_empty()).then(|| model.clone());
            let call = ProviderCall {
                provider: provider.clone(),
                alias: alias.clone(),
                model_mismatch: requested_model
                    .as_ref()
                    .zip(details.reported_model.as_ref())
                    .map(|(request, reported)| request != reported),
                requested_model,
                purpose: event.purpose.as_label(),
                streaming: *streaming,
                status: event.status.clone(),
                tokens: event.tokens.clone(),
                details,
                pricing_key: event.tags.get(KEY).cloned(),
                pricing_basis: event
                    .tags
                    .get(BASIS)
                    .cloned()
                    .unwrap_or_else(|| "unknown".into()),
                estimated_usd: event
                    .cost
                    .as_ref()
                    .filter(|c| c.source != CostSource::Unknown)
                    .map(|c| c.total_usd),
            };
            result.total.include(&call);
            if event.purpose == ObservationPurpose::EvaluationJudge {
                result.judge.include(&call);
            } else {
                result.agent.include(&call);
            }
            result.calls.push(call);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ModelPricing, ObservabilityConfig, ObservabilityManager, UnknownPricePolicy};
    use ai_agents_core::TokenUsage;

    fn call(
        manager: &std::sync::Arc<ObservabilityManager>,
        model: &str,
        tokens: TokenUsage,
        cached: Option<u32>,
    ) {
        let mut span = manager.start_span(
            EventType::LlmCall {
                provider: "test".into(),
                model: model.into(),
                alias: Some("primary".into()),
                streaming: false,
            },
            ObservationPurpose::MainResponse,
        );
        let mut usage = UsageDetails::default();
        usage.cached_input = cached;
        span.usage = Some(Box::new(usage));
        span.set_reported_tokens(tokens, TokenUsageSource::Provider);
    }

    #[test]
    fn provider_usage_excludes_tools_and_distinguishes_zero_from_unknown() {
        for policy in [
            UnknownPricePolicy::Zero,
            UnknownPricePolicy::Omit,
            UnknownPricePolicy::Error,
        ] {
            let mut config = ObservabilityConfig {
                enabled: true,
                ..Default::default()
            };
            config.cost.unknown_price_policy = policy;
            for (key, price) in [
                ("m", 5.),
                ("test/m", 1.),
                ("@cached-input/test/m", 0.5),
                ("free", 0.),
            ] {
                config.cost.pricing.insert(
                    key.into(),
                    ModelPricing {
                        input_per_1k: price,
                        output_per_1k: 0.,
                    },
                );
            }
            let manager = ObservabilityManager::new(config);
            for name in ["m", "free", "m", "m", "unknown"] {
                call(&manager, name, TokenUsage::new(1000, 10), Some(400));
            }
            drop(manager.start_span(
                EventType::ToolCall {
                    tool_id: "fixture".into(),
                },
                ObservationPurpose::MainResponse,
            ));
            let report = manager.provider_usage();
            assert_eq!(
                (
                    report.total.calls,
                    report.total.priced,
                    report.total.unpriced
                ),
                (5, 4, 1)
            );
            assert!(report.total.partial);
            assert!((report.total.estimated_usd.unwrap() - 2.4).abs() < 1e-10);
            assert_eq!(report.calls[0].pricing_basis, "cached_input");
            assert_eq!(report.calls[1].estimated_usd, Some(0.));
            assert_eq!(report.calls[4].estimated_usd, None);
            assert_eq!(manager.generate_report().cost_breakdown.priced_events, 4);
        }
    }

    #[test]
    fn provider_usage_retains_total_without_inventing_a_split_or_losing_window_status() {
        let mut config = ObservabilityConfig {
            enabled: true,
            ..Default::default()
        };
        config.aggregation.window_size = 1;
        config.cost.pricing.insert(
            "m".into(),
            ModelPricing {
                input_per_1k: 1.,
                output_per_1k: 1.,
            },
        );
        let manager = ObservabilityManager::new(config);
        let cursor = manager.event_cursor();
        call(&manager, "m", TokenUsage::new(0, 0), None);
        call(&manager, "m", TokenUsage::from_total(1000), None);
        let report = manager.provider_usage();
        assert!(report.observations_incomplete);
        assert_eq!(report.calls[0].tokens.as_ref().unwrap().total_tokens, 1000);
        assert_eq!(report.total.estimated_usd, None);
        assert_eq!(manager.snapshot_since(cursor).report.dropped_events, 1);
    }

    #[test]
    fn provider_usage_rejects_invalid_rates_and_masks_disabled_token_classes() {
        let mut config = ObservabilityConfig {
            enabled: true,
            ..Default::default()
        };
        for rate in [f64::NAN, -1., f64::INFINITY] {
            config.cost.pricing.insert(
                "m".into(),
                ModelPricing {
                    input_per_1k: rate,
                    output_per_1k: 1.,
                },
            );
            assert!(config.validate().is_err());
        }
        config.cost.pricing.clear();
        config.tokens.count_input = false;
        let manager = ObservabilityManager::new(config);
        call(&manager, "m", TokenUsage::new(100, 50), Some(20));
        let usage = manager.provider_usage();
        assert!(usage.total.partial);
        assert_eq!(usage.calls[0].details.cached_input, None);
        assert_eq!(usage.calls[0].tokens.as_ref().unwrap().total_tokens, 50);
    }
}
