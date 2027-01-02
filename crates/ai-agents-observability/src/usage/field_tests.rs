use super::*;
use crate::{ModelPricing, ObservabilityConfig, ObservabilityManager};
use ai_agents_core::{TokenUsage, usage};
use std::sync::Arc;

fn config() -> ObservabilityConfig {
    let mut cfg = ObservabilityConfig {
        enabled: true,
        ..Default::default()
    };
    for (key, input, output) in [
        ("test/model", 0.001, 0.005),
        ("@cached-input/test/model", 0.0001, 0.),
        ("@cache-creation-input/test/model", 0.002, 0.),
        ("model", 0.1, 0.2),
        ("@cached-input/model", 0.01, 0.),
    ] {
        cfg.cost.pricing.insert(
            key.into(),
            ModelPricing {
                input_per_1k: input,
                output_per_1k: output,
            },
        );
    }
    cfg.validate().unwrap();
    cfg
}

fn span(
    m: &Arc<ObservabilityManager>,
    origin: UsageOrigin,
    purpose: ObservationPurpose,
) -> crate::SpanGuard {
    let mut s = m.start_span(
        EventType::LlmCall {
            provider: "test".into(),
            model: "model".into(),
            alias: Some("unused".into()),
            streaming: false,
        },
        purpose,
    );
    let mut d = UsageDetails::default();
    d.origin = origin;
    s.usage = Some(Box::new(d));
    s
}

fn close(value: Option<f64>, expected: f64) {
    assert!(
        (value.unwrap() - expected).abs() < 1e-12,
        "{value:?} expected {expected}"
    );
}

#[test]
fn separate_cache_rates_never_add_subsets_to_the_total() {
    for discount in [true, false] {
        let mut cfg = config();
        if !discount {
            cfg.cost.pricing.remove("@cached-input/test/model");
        }
        let m = ObservabilityManager::new(cfg);
        let mut s = span(&m, UsageOrigin::Provider, ObservationPurpose::MainResponse);
        s.usage
            .as_mut()
            .unwrap()
            .during(|| usage::token_details(Some(8000), Some(1500)));
        s.set_reported_tokens(TokenUsage::new(10000, 2000), TokenUsageSource::Provider);
        drop(s);
        let u = m.provider_usage();
        let call = &u.calls[0];
        assert_eq!(u.total.reported_tokens, 12000);
        assert_eq!(u.total.cached_input.tokens, Some(8000));
        assert_eq!(u.total.reasoning_output.tokens, Some(1500));
        assert_eq!(u.total.cache_creation_input.tokens, None);
        assert_eq!(u.total.reported_output_tokens, Some(2000));
        close(call.estimated_usd, if discount { 0.0128 } else { 0.0200 });
        assert_eq!(
            call.pricing.as_ref().unwrap().cached_input_per_1k,
            discount.then_some(0.0001)
        );
    }
    let m = ObservabilityManager::new(config());
    let mut s = span(&m, UsageOrigin::Provider, ObservationPurpose::Summarization);
    s.usage.as_mut().unwrap().during(|| {
        usage::observe(
            UsageFields::reported(Some(6000), Some(0), None),
            Some(2000),
            Some(1000),
            None,
        )
    });
    s.set_reported_tokens(TokenUsage::new(6000, 0), TokenUsageSource::Provider);
    drop(s);
    let u = m.provider_usage();
    close(u.total.estimated_usd, 0.0052);
    close(u.calls[0].pricing.as_ref().unwrap().input_usd, 0.0052);
    assert_eq!(u.calls[0].pricing_basis, "cached_and_created_input");
    assert_eq!(u.total.reported_tokens, 6000);
    assert_eq!(u.total.cache_creation_input.calls, 1);
    assert_eq!(u.total.cache_creation_input.tokens, Some(1000));
}

#[test]
fn partial_fields_keep_one_denominator_and_price_only_the_known_side() {
    for estimate in [false, true] {
        let m = ObservabilityManager::new(config());
        let mut s = span(&m, UsageOrigin::Provider, ObservationPurpose::MainResponse);
        s.usage.as_mut().unwrap().during(|| {
            usage::observe(
                UsageFields::reported(Some(10000), None, None),
                Some(8000),
                None,
                None,
            )
        });
        if estimate {
            s.estimate_text(99, 6);
        }
        drop(s);
        let u = m.provider_usage();
        assert_eq!(
            (
                u.total.calls,
                u.total.reported,
                u.total.estimated,
                u.total.missing
            ),
            (1, 1, 0, 0)
        );
        assert_eq!(u.total.mixed, u64::from(estimate));
        assert_eq!(u.total.estimated_output_tokens, estimate.then_some(6));
        assert_eq!(u.total.estimated_input_tokens, None);
        assert_eq!(u.total.reported_input_tokens, Some(10000));
        assert!(u.total.partial && u.calls[0].tokens.is_none() && u.total.estimated_usd.is_none());
        close(u.total.subtotal_usd, 0.0028);
        let warned = u.warnings(Some(10000), Some(2700));
        assert!(warned.incomplete && warned.cost && warned.tokens);
        assert_eq!(u.warnings(Some(10006), None).tokens, estimate);
        assert_eq!(u.calls[0].pricing.as_ref().unwrap().output_usd, None);
    }
}

#[test]
fn masking_applies_to_partial_fields_provisional_samples_and_prices() {
    let mut cfg = config();
    cfg.tokens.count_input = false;
    let m = ObservabilityManager::new(cfg);
    let mut s = span(&m, UsageOrigin::Record, ObservationPurpose::EvaluationJudge);
    s.usage.as_mut().unwrap().during(|| {
        usage::provisional(UsageFields::reported(Some(731234), Some(10), None));
        usage::observe(
            UsageFields::reported(Some(731234), Some(23), Some(731257)),
            Some(730002),
            Some(1231),
            Some(4),
        );
    });
    s.set_reported_tokens(TokenUsage::new(731234, 23), TokenUsageSource::Provider);
    drop(s);
    let u = m.provider_usage();
    let json = serde_json::to_string(&u).unwrap();
    for hidden in ["731234", "731244", "731257", "730002", "1231"] {
        assert!(!json.contains(hidden));
    }
    let call = &u.calls[0];
    assert!(call.details.fields.input.is_none() && call.details.fields.total.is_none());
    assert_eq!(call.details.reasoning_output, Some(4));
    assert_eq!(call.pricing.as_ref().unwrap().input_per_1k, None);
    assert_eq!(u.judge.reported_output_tokens, Some(23));
    assert_eq!(u.total.reported_tokens, 23);
    assert_eq!(u.judge.reported_input_tokens, None);
    close(u.provider.subtotal_usd, 23.0 * 0.005 / 1000.0);
}

#[test]
fn simulated_origins_and_conflicting_models_cannot_add_to_the_provider_subtotal() {
    let m = ObservabilityManager::new(config());
    for (origin, purpose, model) in [
        (
            UsageOrigin::Provider,
            ObservationPurpose::MainResponse,
            "model",
        ),
        (
            UsageOrigin::Record,
            ObservationPurpose::Summarization,
            "model",
        ),
        (
            UsageOrigin::Replay,
            ObservationPurpose::MainResponse,
            "model",
        ),
        (
            UsageOrigin::Mock,
            ObservationPurpose::EvaluationJudge,
            "model",
        ),
        (
            UsageOrigin::Provider,
            ObservationPurpose::EvaluationJudge,
            "different",
        ),
    ] {
        let mut s = span(&m, origin, purpose);
        s.usage
            .as_mut()
            .unwrap()
            .during(|| usage::reported_model(model));
        s.set_reported_tokens(TokenUsage::new(1000, 0), TokenUsageSource::Provider);
    }
    let u = m.provider_usage();
    assert_eq!(
        (
            u.total.calls,
            u.provider.calls,
            u.simulation.calls,
            u.total.simulated
        ),
        (5, 3, 2, 2)
    );
    assert_eq!((u.by_purpose["summarization"].calls, u.judge.calls), (1, 2));
    close(u.total.subtotal_usd, 0.002);
    close(u.provider.subtotal_usd, 0.002);
    assert!(u.simulation.subtotal_usd.is_none());
    assert!(!u.warnings(Some(4000), None).tokens);
    assert_eq!(u.calls[4].model_mismatch, Some(true));
    assert_eq!(u.calls[4].pricing_key.as_deref(), Some("test/model"));
}

#[test]
fn a_cache_creation_companion_requires_an_exact_base_and_zero_output_rate() {
    let mut cfg = config();
    let key = "@cache-creation-input/test/model";
    let rate = cfg.cost.pricing[key];
    cfg.cost
        .pricing
        .insert("@cache-creation-input/unknown".into(), rate);
    assert!(cfg.validate().is_err());
    cfg.cost.pricing.remove("@cache-creation-input/unknown");
    cfg.cost.pricing.get_mut(key).unwrap().output_per_1k = 0.005;
    assert!(cfg.validate().is_err());
}

#[test]
fn unsafe_identifiers_do_not_hide_mismatches_or_escape_to_aggregate_rows() {
    let mut cfg = config();
    cfg.export.write_raw_events = true;
    cfg.cost.pricing.insert(
        "test/internal name".into(),
        ModelPricing {
            input_per_1k: 0.001,
            output_per_1k: 0.005,
        },
    );
    let m = ObservabilityManager::new(cfg);
    let mut s = m.start_span(
        EventType::LlmCall {
            provider: "test".into(),
            model: "internal name".into(),
            alias: Some("https://private.invalid/token".into()),
            streaming: false,
        },
        ObservationPurpose::Summarization,
    );
    s.usage = Some(Box::default());
    s.usage
        .as_mut()
        .unwrap()
        .during(|| usage::reported_model("snapshot"));
    s.set_reported_tokens(TokenUsage::new(4, 2), TokenUsageSource::Provider);
    drop(s);
    let u = m.provider_usage();
    assert_eq!(u.calls[0].model_mismatch, Some(true));
    assert!(u.total.subtotal_usd.is_none());
    assert!(u.calls[0].requested_model.is_none() && u.calls[0].pricing_key.is_none());
    let all = serde_json::to_string(&(u, m.raw_events(), m.generate_report())).unwrap();
    assert!(!all.contains("internal name") && !all.contains("private.invalid"));
}

#[test]
fn inconsistent_cache_breakdown_never_discounts_input_or_invalidates_the_output_subtotal() {
    let m = ObservabilityManager::new(config());
    let mut s = span(&m, UsageOrigin::Provider, ObservationPurpose::MainResponse);
    s.usage
        .as_mut()
        .unwrap()
        .during(|| usage::token_details(Some(120), None));
    s.set_reported_tokens(TokenUsage::new(100, 23), TokenUsageSource::Provider);
    drop(s);
    let u = m.provider_usage();
    assert!(u.calls[0].details.invalid_usage);
    assert!(u.calls[0].details.cached_input.is_none());
    assert!(
        u.calls[0]
            .pricing
            .as_ref()
            .unwrap()
            .cached_input_per_1k
            .is_none()
    );
    close(u.total.subtotal_usd, 23.0 * 0.005 / 1000.0);
}
