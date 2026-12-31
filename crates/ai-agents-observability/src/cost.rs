use crate::config::{
    CACHE_CREATION_PREFIX, CACHED_INPUT_PREFIX, CostConfig, ModelPricing, UnknownPricePolicy,
    reserved_price,
};
use crate::event::{CostEstimate, CostSource, ObservationTokenUsage};

/// The applicable rates and costs of independently observable components.
/// Cache reads and creation are included in input_usd and must not be added to it again.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct UsagePricing {
    pub input_per_1k: Option<f64>,
    pub output_per_1k: Option<f64>,
    pub cached_input_per_1k: Option<f64>,
    pub cache_creation_input_per_1k: Option<f64>,
    pub input_usd: Option<f64>,
    pub output_usd: Option<f64>,
}

impl UsagePricing {
    pub(crate) fn subtotal(&self) -> Option<f64> {
        match (self.input_usd, self.output_usd) {
            (Some(input), Some(output)) => (input + output).is_finite().then_some(input + output),
            (a, b) => a.or(b),
        }
    }

    // A conflict within one component must not remove independent evidence on the other side.
    pub(crate) fn verified_subtotal(&self, fields: &crate::UsageFields) -> Option<f64> {
        use crate::UsageField::*;
        if fields.invalid.contains(&Total) {
            return None;
        }
        let mut eligible = self.clone();
        if fields
            .invalid
            .iter()
            .any(|field| matches!(field, Input | CachedInput | CacheCreationInput))
        {
            eligible.input_usd = None;
        }
        if fields
            .invalid
            .iter()
            .any(|field| matches!(field, Output | ReasoningOutput))
        {
            eligible.output_usd = None;
        }
        eligible.subtotal()
    }

    pub(crate) fn basis(&self) -> &'static str {
        match (self.cached_input_per_1k, self.cache_creation_input_per_1k) {
            (Some(_), Some(_)) => "cached_and_created_input",
            (Some(_), None) => "cached_input",
            (None, Some(_)) => "cache_creation_input",
            _ => "flat",
        }
    }
}

pub(crate) struct Quote {
    pub key: String,
    pub pricing: UsagePricing,
}
impl Quote {
    pub fn complete(&self) -> Option<CostEstimate> {
        Some(CostEstimate {
            input_usd: self.pricing.input_usd?,
            output_usd: self.pricing.output_usd?,
            total_usd: self.pricing.subtotal()?,
            source: CostSource::Configured,
        })
    }
}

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
        let usage = usage.filter(|_| self.config.enabled)?;
        match self.quote(
            provider,
            model,
            Some(usage.input_tokens),
            Some(usage.output_tokens),
            None,
            None,
        ) {
            Some(quote) => quote.complete(),
            None if self.find_pricing(provider, model).is_none() => self.placeholder(),
            None => None,
        }
    }

    /// Estimate a scenario's cost when the cache split is unknown.
    /// Reserve every input at the higher applicable rate. Discounts and partial observations never grant capacity.
    pub fn estimate_unsplit(
        &self,
        provider: Option<&str>,
        model: Option<&str>,
        usage: &ObservationTokenUsage,
    ) -> Option<CostEstimate> {
        let mut cost = self.estimate(provider, model, Some(usage))?;
        if let Some((key, base)) = self.find_pricing(provider, model)
            && let Some(creation) = self
                .config
                .pricing
                .get(&format!("{CACHE_CREATION_PREFIX}{key}"))
            && creation.input_per_1k > base.input_per_1k
        {
            cost.input_usd = usage.input_tokens as f64 / 1000.0 * creation.input_per_1k;
            cost.total_usd = cost.input_usd + cost.output_usd;
        }
        cost.total_usd.is_finite().then_some(cost)
    }

    pub(crate) fn placeholder(&self) -> Option<CostEstimate> {
        (self.config.unknown_price_policy == UnknownPricePolicy::Zero).then_some(CostEstimate {
            input_usd: 0.0,
            output_usd: 0.0,
            total_usd: 0.0,
            source: CostSource::Unknown,
        })
    }

    // Select one exact rate card. A partial quote is never a two-sided estimate or an admission bound.
    pub(crate) fn quote(
        &self,
        provider: Option<&str>,
        model: Option<&str>,
        input: Option<u64>,
        output: Option<u64>,
        cached: Option<u32>,
        created: Option<u32>,
    ) -> Option<Quote> {
        if !self.config.enabled {
            return None;
        }
        let (key, base) = self.find_pricing(provider, model)?;
        if !base.valid() {
            return None;
        }
        let read = self
            .config
            .pricing
            .get(&format!("{CACHED_INPUT_PREFIX}{key}"));
        let write = self
            .config
            .pricing
            .get(&format!("{CACHE_CREATION_PREFIX}{key}"));
        if read.is_some_and(|r| r.input_per_1k > base.input_per_1k)
            || [read, write]
                .into_iter()
                .flatten()
                .any(|r| !r.valid() || r.output_per_1k != 0.0)
        {
            return None;
        }
        let mut pricing = UsagePricing::default();
        if let Some(count) = input {
            let split = cached.map(u64::from).zip(read);
            let creation = created.map(u64::from).zip(write);
            let reads = split.map_or(0, |(n, _)| n);
            let writes = creation.map_or(0, |(n, _)| n);
            let ordinary = count.checked_sub(reads + writes)?;
            pricing.input_per_1k = Some(base.input_per_1k);
            pricing.cached_input_per_1k = split.map(|(_, r)| r.input_per_1k);
            pricing.cache_creation_input_per_1k = creation.map(|(_, r)| r.input_per_1k);
            let cost = ordinary as f64 / 1000.0 * base.input_per_1k
                + reads as f64 / 1000.0 * pricing.cached_input_per_1k.unwrap_or_default()
                + writes as f64 / 1000.0 * pricing.cache_creation_input_per_1k.unwrap_or_default();
            pricing.input_usd = cost.is_finite().then_some(cost);
        }
        if let Some(count) = output {
            pricing.output_per_1k = Some(base.output_per_1k);
            let cost = count as f64 / 1000.0 * base.output_per_1k;
            pricing.output_usd = cost.is_finite().then_some(cost);
        }
        Some(Quote {
            key: key.to_owned(),
            pricing,
        })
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
                .filter(|(k, _)| !reserved_price(k))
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
