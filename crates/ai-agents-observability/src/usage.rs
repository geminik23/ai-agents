//! Model-only accounting for a retained observation window, not a billing ledger.
use crate::{
    CostSource, EventStatus, EventType, ObservationEvent, ObservationPurpose,
    ObservationTokenUsage, TokenUsageSource, UsageDetails, UsageOrigin,
};
use ai_agents_core::usage::{CountSource, UsageCount, UsageField, UsageFields};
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

const COMPONENTS: &str = "usage_pricing";
const MISMATCH: &str = "usage_model_mismatch";

pub(crate) struct PreparedUsage {
    facts: UsageDetails,
    mismatch: Option<bool>,
    key: Option<String>,
    basis: &'static str,
    pricing: Option<crate::UsagePricing>,
}

fn visible(fields: &mut UsageFields, config: &crate::TokenConfig) {
    use UsageField::*;
    if !config.count_input {
        fields.input = None;
        fields.uncached_input = None;
        fields
            .invalid
            .retain(|k| !matches!(k, Input | CachedInput | CacheCreationInput));
    }
    if !config.count_output {
        fields.output = None;
        fields.candidate_output = None;
        fields
            .invalid
            .retain(|k| !matches!(k, Output | ReasoningOutput));
    }
    if !config.count_input || !config.count_output {
        fields.total = None;
        fields.conflicting_total = None;
        fields.invalid.remove(&Total);
    }
}

fn normalize(
    facts: &mut UsageDetails,
    tokens: Option<&ObservationTokenUsage>,
    config: &crate::TokenConfig,
) {
    use UsageField::*;
    let fields = &mut facts.fields;
    if !fields.has_counts()
        && fields.invalid.is_empty()
        && let Some(t) = tokens.filter(|t| t.source != TokenUsageSource::Missing)
    {
        // Public custom providers can still supply the original complete or total-only structure.
        let count = if t.source == TokenUsageSource::Estimated {
            UsageCount::estimated
        } else {
            UsageCount::reported
        };
        fields.total = Some(count(t.total_tokens));
        if t.input_tokens != 0 || t.output_tokens != 0 || t.total_tokens == 0 {
            fields.input = Some(count(t.input_tokens));
            fields.output = Some(count(t.output_tokens));
            if t.input_tokens.checked_add(t.output_tokens) != Some(t.total_tokens) {
                fields.total = None;
                fields.conflicting_total = Some(t.total_tokens);
                fields.invalid.insert(Total);
            }
        }
    }
    visible(fields, config);
    if let Some(early) = &mut facts.provisional {
        visible(early, config);
    }
    if !config.count_input {
        facts.cached_input = None;
        facts.cache_creation_input = None;
    }
    if !config.count_output {
        facts.reasoning_output = None;
    }
    if let Some(input) = fields.input.filter(|n| n.source != CountSource::Estimated)
        && u64::from(facts.cached_input.unwrap_or(0))
            + u64::from(facts.cache_creation_input.unwrap_or(0))
            > input.value
    {
        if facts.cached_input.take().is_some() {
            fields.invalid.insert(CachedInput);
        }
        if facts.cache_creation_input.take().is_some() {
            fields.invalid.insert(CacheCreationInput);
        }
    }
    if let (Some(output), Some(reasoning)) = (
        fields.output.filter(|n| n.source != CountSource::Estimated),
        facts.reasoning_output,
    ) && u64::from(reasoning) > output.value
    {
        fields.invalid.insert(ReasoningOutput);
        facts.reasoning_output = None;
    }
    facts.invalid_usage |= !fields.invalid.is_empty();
    facts.partial_usage |= tokens.is_none()
        || fields.input.is_none()
        || fields.output.is_none()
        || fields.total.is_none();
}

// Price the eligible fields of one invocation. An estimate of a missing side cannot complete a partial report.
pub(crate) fn prepare(
    event: &mut ObservationEvent,
    config: &crate::ObservabilityConfig,
    estimator: &crate::CostEstimator,
) -> Option<PreparedUsage> {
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
    // Compare actual binding identities before redaction. A hidden identifier must not erase disagreement.
    let mismatch = facts
        .reported_model
        .as_ref()
        .filter(|_| !model.is_empty())
        .map(|reported| reported != model);
    normalize(&mut facts, event.tokens.as_ref(), &config.tokens);
    let fields = &facts.fields;
    let conflict = fields.invalid.contains(&UsageField::Total);
    if conflict {
        event.tokens = None;
    }
    if !config.tokens.count_input || !config.tokens.count_output {
        event.cost = None;
    }
    let mut key = None;
    let mut pricing = None;
    let basis = if event.cost.is_some() {
        "supplied"
    } else if !config.cost.enabled {
        "disabled"
    } else if event.status != EventStatus::Success || facts.model_conflict || conflict {
        "unverified"
    } else if !fields.has_counts() {
        "missing_usage"
    } else {
        let estimates_only = event
            .tokens
            .as_ref()
            .is_some_and(|t| t.source == TokenUsageSource::Estimated);
        let eligible = |v: Option<UsageCount>| {
            v.filter(|n| estimates_only || n.source != CountSource::Estimated)
                .map(|n| n.value)
        };
        let input = eligible(fields.input);
        let output = eligible(fields.output);
        if input.is_none() && output.is_none() {
            "incomplete_usage"
        } else if let Some(quote) = estimator.quote(
            Some(provider),
            Some(model),
            input,
            output,
            facts.cached_input.filter(|_| !estimates_only),
            facts.cache_creation_input.filter(|_| !estimates_only),
        ) {
            let basis = quote.pricing.basis();
            if !facts.partial_usage && event.tokens.is_some() {
                event.cost = quote.complete();
            }
            key = Some(quote.key);
            pricing = Some(quote.pricing);
            basis
        } else {
            if config.cost.unknown_price_policy == crate::UnknownPricePolicy::Error {
                event
                    .tags
                    .insert("cost_error".into(), "unknown_price".into());
            }
            if !facts.partial_usage {
                event.cost = estimator.placeholder();
            }
            if model.is_empty() {
                "unknown_model"
            } else {
                "unknown_price"
            }
        }
    };
    Some(PreparedUsage {
        facts,
        mismatch,
        key,
        basis,
        pricing,
    })
}

// Reattach only normalized counters and verified price fields. Discard stale caller-supplied pricing tags.
pub(crate) fn finish(event: &mut ObservationEvent, prepared: PreparedUsage) {
    attach(&mut event.tags, &prepared.facts);
    event.tags.remove(KEY);
    event.tags.remove(COMPONENTS);
    event.tags.remove(MISMATCH);
    if let Some(mismatch) = prepared.mismatch {
        event.tags.insert(MISMATCH.into(), mismatch.to_string());
    }
    if let Some(key) = prepared
        .key
        .filter(|s| ai_agents_core::usage::is_model_id(s))
    {
        event.tags.insert(KEY.into(), key);
    }
    if let Some(pricing) = prepared.pricing
        && let Ok(value) = serde_json::to_string(&pricing)
    {
        event.tags.insert(COMPONENTS.into(), value);
    }
    event.tags.insert(BASIS.into(), prepared.basis.into());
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
    pub pricing: Option<crate::UsagePricing>,
    /// Cost of independently known components, excluding conflicting models, simulated calls and estimated tokens.
    pub subtotal_usd: Option<f64>,
    pub estimated_usd: Option<f64>,
}

/// Coverage for a non-additive token breakdown. Missing observations do not imply zero use.
#[derive(Debug, Clone, Default, Serialize)]
#[non_exhaustive]
pub struct KnownSubset {
    pub calls: u64,
    pub tokens: Option<u64>,
}
impl KnownSubset {
    fn include(&mut self, value: Option<u32>) {
        if let Some(n) = value {
            self.calls += 1;
            self.tokens = Some(self.tokens.unwrap_or_default().saturating_add(n.into()));
        }
    }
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
    /// Calls with both measured and estimated fields are counted once, under reported.
    pub mixed: u64,
    pub reported_input_tokens: Option<u64>,
    pub reported_output_tokens: Option<u64>,
    pub estimated_input_tokens: Option<u64>,
    pub estimated_output_tokens: Option<u64>,
    /// Known subsets of the input and output, with the number of calls actually reporting each subset.
    pub cached_input: KnownSubset,
    pub cache_creation_input: KnownSubset,
    pub reasoning_output: KnownSubset,
    pub subtotal_usd: Option<f64>,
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
        let fields = &call.details.fields;
        let observed = |n: UsageCount| n.source != CountSource::Estimated;
        let known = [fields.input, fields.output, fields.total]
            .into_iter()
            .flatten()
            .any(observed);
        let estimated = [fields.input, fields.output, fields.total]
            .into_iter()
            .flatten()
            .any(|v| !observed(v));
        if known {
            self.reported += 1;
            self.mixed += u64::from(estimated);
        } else if estimated {
            self.estimated += 1;
        } else {
            self.missing += 1;
        }
        if let Some(total) = fields.total {
            if observed(total) {
                self.reported_tokens = self.reported_tokens.saturating_add(total.value);
            } else {
                self.estimated_tokens = self.estimated_tokens.saturating_add(total.value);
            }
        }
        // The legacy event exposes only its enabled sum after masking. Do not recreate the hidden total.
        if fields.total.is_none()
            && let Some(t) = &call.tokens
        {
            if known {
                self.reported_tokens = self.reported_tokens.saturating_add(t.total_tokens);
            } else if estimated {
                self.estimated_tokens = self.estimated_tokens.saturating_add(t.total_tokens);
            }
        }
        for (count, measured, approximation) in [
            (
                fields.input,
                &mut self.reported_input_tokens,
                &mut self.estimated_input_tokens,
            ),
            (
                fields.output,
                &mut self.reported_output_tokens,
                &mut self.estimated_output_tokens,
            ),
        ] {
            if let Some(count) = count {
                let value = if observed(count) {
                    measured
                } else {
                    approximation
                };
                *value = Some(value.unwrap_or_default().saturating_add(count.value));
            }
        }
        self.cached_input.include(call.details.cached_input);
        self.cache_creation_input
            .include(call.details.cache_creation_input);
        self.reasoning_output.include(call.details.reasoning_output);
        if let Some(cost) = call.subtotal_usd {
            let sum = self.subtotal_usd.unwrap_or_default() + cost;
            if sum.is_finite() {
                self.subtotal_usd = Some(sum);
            } else {
                self.partial = true;
            }
        }
        if let Some(n) = call.details.http_attempts {
            self.known_http_attempts = self.known_http_attempts.saturating_add(n);
        } else {
            self.unknown_attempt_calls += 1;
        }
        if let Some(cost) = call.estimated_usd {
            self.priced += 1;
            let sum = self.estimated_usd.unwrap_or_default() + cost;
            if sum.is_finite() {
                self.estimated_usd = Some(sum);
            } else {
                self.partial = true;
            }
        } else {
            self.unpriced += 1;
        }
        self.partial |= call.estimated_usd.is_none()
            || call.details.partial_usage
            || call.details.invalid_usage
            || call.details.model_conflict
            || call.model_mismatch == Some(true)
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
    /// Real provider and recording invocations, including unsuccessful attempts.
    pub provider: UsageTotals,
    /// Mock and replay invocations stay visible without increasing the provider subtotal.
    pub simulation: UsageTotals,
    pub by_purpose: std::collections::BTreeMap<String, UsageTotals>,
    pub observations_incomplete: bool,
    pub calls: Vec<ProviderCall>,
}

/// Advisory threshold crossings for retained provider events, never an admission or billing receipt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct UsageWarnings {
    pub tokens: bool,
    pub cost: bool,
    /// A missing warning does not imply headroom when coverage is incomplete.
    pub incomplete: bool,
}

impl ProviderUsage {
    /// Compare visible provider totals with optional warning thresholds, excluding simulations.
    /// A known partial subtotal can warn but a missing price cannot establish zero cost.
    pub fn warnings(&self, tokens: Option<u64>, micro_usd: Option<u64>) -> UsageWarnings {
        let usage = &self.provider;
        // Sum each invocation once. A partial call can have a visible side but no legacy total.
        let mut observed = None::<u64>;
        let mut known_cost = None::<f64>;
        for call in &self.calls {
            if matches!(call.details.origin, UsageOrigin::Mock | UsageOrigin::Replay) {
                continue;
            }
            let fields = &call.details.fields;
            let count = fields.total.map(|v| v.value).or_else(|| {
                [fields.input, fields.output]
                    .into_iter()
                    .flatten()
                    .map(|v| v.value)
                    .reduce(u64::saturating_add)
            });
            if let Some(n) = count {
                observed = Some(observed.unwrap_or_default().saturating_add(n));
            }
            if let Some(cost) = call.estimated_usd.or(call.subtotal_usd) {
                known_cost = Some(known_cost.unwrap_or_default() + cost);
            }
        }
        UsageWarnings {
            tokens: tokens
                .zip(observed)
                .is_some_and(|(threshold, count)| count >= threshold),
            cost: micro_usd
                .zip(known_cost)
                .is_some_and(|(threshold, cost)| cost >= threshold as f64 / 1_000_000.0),
            incomplete: self.observations_incomplete
                || usage.partial
                || usage.missing > 0
                || usage.unpriced > 0,
        }
    }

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
            let mut details = details(event);
            // Older event snapshots predate field provenance. Preserve their actual totals without inferring a hidden split.
            if !details.fields.has_counts()
                && !details.partial_usage
                && details.fields.invalid.is_empty()
            {
                normalize(&mut details, event.tokens.as_ref(), &Default::default());
            }
            let safe = |s: &String| ai_agents_core::usage::is_model_id(s);
            let requested_model = safe(model).then(|| model.clone());
            let model_mismatch = event
                .tags
                .get(MISMATCH)
                .and_then(|v| v.parse::<bool>().ok())
                .or_else(|| {
                    requested_model
                        .as_ref()
                        .zip(details.reported_model.as_ref())
                        .map(|(request, reported)| request != reported)
                });
            let simulated = matches!(details.origin, UsageOrigin::Mock | UsageOrigin::Replay);
            let pricing: Option<crate::UsagePricing> = event
                .tags
                .get(COMPONENTS)
                .and_then(|s| serde_json::from_str(s).ok());
            let subtotal_usd = pricing
                .as_ref()
                .filter(|_| {
                    !simulated
                        && (!details.invalid_usage || !details.fields.invalid.is_empty())
                        && !details.model_conflict
                        && model_mismatch != Some(true)
                        && event.status == EventStatus::Success
                        && event
                            .tokens
                            .as_ref()
                            .is_none_or(|t| t.source != TokenUsageSource::Estimated)
                })
                .and_then(|price| price.verified_subtotal(&details.fields));
            let call = ProviderCall {
                provider: if safe(provider) {
                    provider.clone()
                } else {
                    "unknown".into()
                },
                alias: alias.clone().filter(safe),
                pricing,
                subtotal_usd,
                model_mismatch,
                requested_model,
                purpose: {
                    let name = event.purpose.as_label();
                    if safe(&name) { name } else { "other".into() }
                },
                streaming: *streaming,
                status: event.status.clone(),
                tokens: event.tokens.clone(),
                details,
                pricing_key: event.tags.get(KEY).cloned().filter(safe),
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
            result
                .by_purpose
                .entry(call.purpose.clone())
                .or_default()
                .include(&call);
            if simulated {
                result.simulation.include(&call);
            } else {
                result.provider.include(&call);
            }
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
mod field_tests;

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
            let warnings = report.warnings(Some(5050), Some(2_000_000));
            assert!(warnings.tokens && warnings.cost && warnings.incomplete);
            let higher = report.warnings(Some(5051), Some(3_000_000));
            assert!(!higher.tokens && !higher.cost && higher.incomplete);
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
        let warnings = report.warnings(Some(1000), Some(0));
        assert!(warnings.tokens && !warnings.cost && warnings.incomplete);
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
