//! Generation limits used by consumers that reserve a request before dispatch.

use std::num::NonZeroU32;

use ai_agents_core::{LLMConfig, LLMError};
use serde_json::{Value, json};

use super::{ProviderType, google, ollama_local, unified::is_choice_protocol};
use crate::sdk::ollama::OUTPUT_LIMIT_OPTION;

// A transport can have a typed limit, an explicitly populated wire option, or no provable limit.
enum OutputField<'a> {
    Typed,
    LocalOllamaOption,
    Extension(&'a Value, &'static str, &'static str),
    Unavailable,
}

impl ProviderType {
    fn output_field(self, config: &LLMConfig) -> OutputField<'_> {
        use OutputField::*;
        let body = config.extra.get("extra_body");
        let native = config
            .extra
            .get("provider_options")
            .and_then(|provider| provider.get("options")?.get(OUTPUT_LIMIT_OPTION));
        match self {
            Self::Ollama | Self::OllamaCloud if native.is_some() && config.max_tokens.is_some() => {
                Unavailable
            }
            // The local encoder preserves legacy omission and rejects overlapping native options.
            Self::Ollama
                if body
                    .and_then(|body| body.get("options")?.get(OUTPUT_LIMIT_OPTION))
                    .is_some_and(|value| !value.is_null()) =>
            {
                Unavailable
            }
            Self::Ollama if !matches!(ollama_local::uses_legacy(config), Ok(false)) => Unavailable,
            Self::Ollama => native.map_or(LocalOllamaOption, |v| {
                Extension(v, "provider_options", "/options/num_predict")
            }),
            Self::OllamaCloud if config.max_tokens.is_none() => native.map_or(Typed, |v| {
                Extension(v, "provider_options", "/options/num_predict")
            }),
            Self::Google if config.max_tokens.is_none() => body
                .and_then(|body| {
                    body.get("generationConfig")?
                        .get(google::OUTPUT_LIMIT_FIELD)
                })
                .map_or(Typed, |v| {
                    Extension(v, "extra_body", "/generationConfig/maxOutputTokens")
                }),
            Self::OpenAI
                if is_choice_protocol(config.extra.get("protocol").and_then(Value::as_str)) =>
            {
                Unavailable
            }
            Self::DeepSeek | Self::Phind => Unavailable,
            // Upstream flattens extra_body into its request. Ambiguous or competing token fields cannot prove a bound.
            Self::Cohere | Self::Mistral | Self::Groq => {
                if body.is_some_and(|body| body.get("max_completion_tokens").is_some()) {
                    return Unavailable;
                }
                match body.and_then(|body| body.get("max_tokens")) {
                    Some(_) if config.max_tokens.is_some() => Unavailable,
                    Some(value) => Extension(value, "extra_body", "/max_tokens"),
                    None => Typed,
                }
            }
            Self::OpenAI
            | Self::OpenAICompatible
            | Self::Anthropic
            | Self::AnthropicCompatible
            | Self::OpenRouter
            | Self::XAI
            | Self::Google
            | Self::OllamaCloud => Typed,
        }
    }

    /// Configured upper bound for internal Chat sends, not a count of observed attempts.
    /// A retrying upstream wrapper outside the SDK cannot prove its bound here.
    pub fn request_attempt_limit(self, config: &LLMConfig) -> Option<u64> {
        let Some(policy) = super::unified::legacy_resilience(config) else {
            return Some(1);
        };
        if !matches!(self, Self::OpenAI | Self::OpenAICompatible) || policy.max_attempts == 0 {
            return None;
        }
        Some(policy.max_attempts as u64)
    }

    /// Returns the positive bounded output the selected chat transport can request.
    pub fn request_output_limit(self, config: &LLMConfig) -> Option<NonZeroU32> {
        match self.output_field(config) {
            OutputField::Typed => NonZeroU32::new(config.max_tokens?),
            OutputField::Extension(value, ..) => {
                NonZeroU32::new(u32::try_from(value.as_u64()?).ok()?)
            }
            OutputField::LocalOllamaOption | OutputField::Unavailable => None,
        }
    }

    /// Derive an auxiliary request from the selected route, narrowing its output field without replacing model options.
    /// Invalid or conflicting explicit declarations remain visible to the adapter instead of being silently repaired.
    pub fn auxiliary_config(self, base: &LLMConfig, ceiling: u32) -> LLMConfig {
        let mut config = base.clone();
        match self.output_field(base) {
            OutputField::Extension(value, key, path) => {
                let exceeds = value
                    .as_u64()
                    .is_some_and(|limit| limit > u64::from(ceiling))
                    || (key == "provider_options" && value.as_i64().is_some_and(|v| v < 0));
                if exceeds
                    && let Some(field) = config.extra.get_mut(key).and_then(|v| v.pointer_mut(path))
                {
                    *field = json!(ceiling);
                }
            }
            OutputField::LocalOllamaOption => {
                // This route has no native output field yet. Malformed option objects still fail in the encoder.
                if let Some(options) = config
                    .extra
                    .entry("provider_options".into())
                    .or_insert_with(|| json!({}))
                    .as_object_mut()
                    .and_then(|p| {
                        p.entry("options")
                            .or_insert_with(|| json!({}))
                            .as_object_mut()
                    })
                {
                    let limit = config.max_tokens.take().map_or(ceiling, |n| n.min(ceiling));
                    options.insert(OUTPUT_LIMIT_OPTION.into(), json!(limit));
                }
            }
            OutputField::Typed | OutputField::Unavailable => {
                config.max_tokens = Some(base.max_tokens.map_or(ceiling, |n| n.min(ceiling)));
            }
        }
        config
    }

    /// Supplies a caller-selected default when the transport's output field is omitted.
    /// Existing declarations, including invalid ones, remain subject to adapter validation.
    pub fn apply_default_output_limit(
        self,
        config: &mut LLMConfig,
        limit: NonZeroU32,
    ) -> Result<(), LLMError> {
        if config.max_tokens.is_some() {
            return Ok(());
        }
        match self.output_field(config) {
            OutputField::Typed => config.max_tokens = Some(limit.get()),
            OutputField::LocalOllamaOption => {
                let native = config
                    .extra
                    .entry("provider_options".to_owned())
                    .or_insert_with(|| json!({}));
                let options = native
                    .as_object_mut()
                    .and_then(|map| {
                        map.entry("options")
                            .or_insert_with(|| json!({}))
                            .as_object_mut()
                    })
                    .ok_or_else(|| {
                        LLMError::Config(
                            "Ollama provider_options and options must be objects".into(),
                        )
                    })?;
                options.insert(OUTPUT_LIMIT_OPTION.into(), json!(limit));
            }
            OutputField::Extension(..) | OutputField::Unavailable => {}
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_settings_auxiliary_preserves_native_options_and_smaller_caps() {
        for (preset, key, body, path) in [
            (
                ProviderType::Ollama,
                "provider_options",
                json!({"options":{"num_predict":47,"seed":7}}),
                "/options/num_predict",
            ),
            (
                ProviderType::OllamaCloud,
                "provider_options",
                json!({"options":{"num_predict":47}}),
                "/options/num_predict",
            ),
            (
                ProviderType::Google,
                "extra_body",
                json!({"generationConfig":{"maxOutputTokens":47}}),
                "/generationConfig/maxOutputTokens",
            ),
            (
                ProviderType::Groq,
                "extra_body",
                json!({"max_tokens":47}),
                "/max_tokens",
            ),
        ] {
            let base = LLMConfig::default().with_extra(key, body);
            for (limit, expected) in [(30, 30), (800, 47)] {
                let cfg = preset.auxiliary_config(&base, limit);
                assert_eq!(cfg.extra[key].pointer(path), Some(&json!(expected)));
                assert!(cfg.max_tokens.is_none());
            }
            assert_eq!(base.extra[key].pointer(path), Some(&json!(47)));
        }
        let cfg =
            ProviderType::Ollama.auxiliary_config(&LLMConfig::default().with_max_tokens(41), 800);
        assert_eq!(
            cfg.extra["provider_options"]["options"][OUTPUT_LIMIT_OPTION],
            41
        );
        assert!(cfg.max_tokens.is_none());
    }

    #[test]
    fn defaults_preserve_explicit_and_unbounded_native_fields() {
        let default = NonZeroU32::new(97).unwrap();
        for preset in [ProviderType::Ollama, ProviderType::OllamaCloud] {
            for (value, expected) in [(23, Some(23)), (0, None), (-1, None)] {
                let mut config = LLMConfig::default().with_extra(
                    "provider_options",
                    json!({"options":{"num_predict":value, "seed":13}}),
                );
                let extra = config.extra.clone();
                preset
                    .apply_default_output_limit(&mut config, default)
                    .unwrap();
                assert_eq!(config.extra, extra);
                assert_eq!(config.max_tokens, None);
                assert_eq!(
                    preset.request_output_limit(&config).map(NonZeroU32::get),
                    expected
                );
            }
        }
        let mut config = LLMConfig::default().with_extra(
            "extra_body",
            json!({"generationConfig":{"maxOutputTokens":31}}),
        );
        ProviderType::Google
            .apply_default_output_limit(&mut config, default)
            .unwrap();
        assert_eq!(config.max_tokens, None);
        assert_eq!(
            ProviderType::Google
                .request_output_limit(&config)
                .unwrap()
                .get(),
            31
        );
        config.max_tokens = Some(0);
        assert_eq!(ProviderType::Google.request_output_limit(&config), None);
    }

    #[test]
    fn ignored_or_ambiguous_fields_cannot_back_a_reservation() {
        let typed = LLMConfig::default().with_max_tokens(55);
        for preset in [
            ProviderType::Ollama,
            ProviderType::DeepSeek,
            ProviderType::Phind,
        ] {
            assert_eq!(preset.request_output_limit(&typed), None);
        }
        let duplicated = typed.with_extra("extra_body", json!({"max_tokens": 8192}));
        assert_eq!(
            ProviderType::Mistral.request_output_limit(&duplicated),
            None
        );
        let mut choice = LLMConfig::default().with_extra("protocol", json!("decisions"));
        ProviderType::OpenAI
            .apply_default_output_limit(&mut choice, NonZeroU32::new(32).unwrap())
            .unwrap();
        assert!(choice.max_tokens.is_none());
    }
}
