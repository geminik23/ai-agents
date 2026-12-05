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
    Extension(&'a Value),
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
            Self::Ollama => native.map_or(LocalOllamaOption, Extension),
            Self::OllamaCloud if config.max_tokens.is_none() => native.map_or(Typed, Extension),
            Self::Google if config.max_tokens.is_none() => body
                .and_then(|body| {
                    body.get("generationConfig")?
                        .get(google::OUTPUT_LIMIT_FIELD)
                })
                .map_or(Typed, Extension),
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
                    Some(value) => Extension(value),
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

    /// Returns the positive bounded output the selected chat transport can request.
    pub fn request_output_limit(self, config: &LLMConfig) -> Option<NonZeroU32> {
        match self.output_field(config) {
            OutputField::Typed => NonZeroU32::new(config.max_tokens?),
            OutputField::Extension(value) => NonZeroU32::new(u32::try_from(value.as_u64()?).ok()?),
            OutputField::LocalOllamaOption | OutputField::Unavailable => None,
        }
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
            OutputField::Extension(_) | OutputField::Unavailable => {}
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
