use crate::config::{CACHED_INPUT_PREFIX, CostConfig, ModelPricing, UnknownPricePolicy};
use crate::event::{CostEstimate, CostSource, ObservationTokenUsage};

/// Converts token usage into USD estimates using configured model pricing.
#[derive(Debug, Clone)]
pub struct CostEstimator {
    config: CostConfig,
}

impl CostEstimator {
    /// Creates an estimator and normalizes pricing keys for lookup.
    pub fn new(mut config: CostConfig) -> Self {
        config.pricing = config
            .pricing
            .into_iter()
            .map(|(key, value)| (key.to_lowercase(), value))
            .collect();
        Self { config }
    }

    /// Estimates cost for one LLM event or returns None when pricing is omitted.
    pub fn estimate(
        &self,
        provider: Option<&str>,
        model: Option<&str>,
        usage: Option<&ObservationTokenUsage>,
    ) -> Option<CostEstimate> {
        self.quote(provider, model, usage, None).0
    }

    // Return the exact matched key alongside the estimate. A cache discount must belong
    // to the same rate, and must never make the flat reservation an underestimate.
    pub(crate) fn quote(
        &self,
        provider: Option<&str>,
        model: Option<&str>,
        usage: Option<&ObservationTokenUsage>,
        cached: Option<u32>,
    ) -> (Option<CostEstimate>, Option<String>, bool) {
        let Some(usage) = usage.filter(|_| self.config.enabled) else {
            return (None, None, false);
        };
        let Some((key, price)) = self.find_pricing(provider, model) else {
            let placeholder = (self.config.unknown_price_policy == UnknownPricePolicy::Zero)
                .then_some(CostEstimate {
                    input_usd: 0.0,
                    output_usd: 0.0,
                    total_usd: 0.0,
                    source: CostSource::Unknown,
                });
            return (placeholder, None, false);
        };
        if !price.valid() {
            return (None, None, false);
        }
        let discount = self
            .config
            .pricing
            .get(&format!("{CACHED_INPUT_PREFIX}{key}"));
        if discount.is_some_and(|rate| {
            !rate.valid() || rate.output_per_1k != 0.0 || rate.input_per_1k > price.input_per_1k
        }) {
            return (None, None, false);
        }
        let split = cached
            .map(u64::from)
            .filter(|n| *n <= usage.input_tokens)
            .zip(discount);
        let (reads, read_rate) = split.map_or((0, 0.0), |(count, rate)| (count, rate.input_per_1k));
        let input_usd = (usage.input_tokens - reads) as f64 / 1000.0 * price.input_per_1k
            + reads as f64 / 1000.0 * read_rate;
        let output_usd = usage.output_tokens as f64 / 1000.0 * price.output_per_1k;
        let total_usd = input_usd + output_usd;
        if !total_usd.is_finite() {
            return (None, None, false);
        }
        (
            Some(CostEstimate {
                input_usd,
                output_usd,
                total_usd,
                source: CostSource::Configured,
            }),
            Some(key.to_owned()),
            split.is_some(),
        )
    }

    fn find_pricing(
        &self,
        provider: Option<&str>,
        model: Option<&str>,
    ) -> Option<(&str, ModelPricing)> {
        let model = model.filter(|name| !name.trim().is_empty())?;
        let lookup = |key: String| {
            self.config
                .pricing
                .get_key_value(&key)
                .filter(|(k, _)| !k.starts_with(CACHED_INPUT_PREFIX))
                .map(|(k, v)| (k.as_str(), *v))
        };
        provider
            .and_then(|provider| lookup(format!("{provider}/{model}").to_lowercase()))
            .or_else(|| lookup(model.to_lowercase()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::event::TokenUsageSource;
    use std::collections::HashMap;

    #[test]
    fn unknown_price_is_omitted_by_default() {
        let estimator = CostEstimator::new(CostConfig::default());
        let usage = ObservationTokenUsage::new(1000, 1000, TokenUsageSource::Provider);
        assert!(
            estimator
                .estimate(Some("openai"), Some("unknown"), Some(&usage))
                .is_none()
        );
    }

    #[test]
    fn configured_price_is_used() {
        let mut pricing = HashMap::new();
        pricing.insert(
            "openai/test".to_string(),
            ModelPricing {
                input_per_1k: 0.1,
                output_per_1k: 0.2,
            },
        );
        let estimator = CostEstimator::new(CostConfig {
            pricing,
            ..CostConfig::default()
        });
        let usage = ObservationTokenUsage::new(1000, 2000, TokenUsageSource::Provider);
        let cost = estimator
            .estimate(Some("openai"), Some("test"), Some(&usage))
            .unwrap();
        assert!((cost.total_usd - 0.5).abs() < f64::EPSILON);
    }
}
