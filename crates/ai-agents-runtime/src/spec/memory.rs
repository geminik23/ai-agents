//! Memory configuration types

use serde::{Deserialize, Serialize};

use ai_agents_facts::{ActorMemoryConfig, FactsConfig, SessionConfig};
use ai_agents_memory::{CompactingMemoryConfig, MemoryTokenBudget};
use ai_agents_relationships::RelationshipConfig;

/// Source-aware additions kept outside existing complete MemoryConfig literals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct CompactionPolicy {
    /// Maximum retained Unicode scalar values, including incomplete exchange notices.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_summary_length: Option<usize>,
    /// Start request-local summarization at this percentage of the available input limit.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compress_at_context_percent: Option<u8>,
}

impl CompactionPolicy {
    // Remove only these declared keys; the stable schema still rejects all other unknown fields.
    pub(super) fn take(raw: &mut serde_yaml::Value) -> ai_agents_core::Result<Self> {
        let Some(map) = raw
            .get_mut("memory")
            .and_then(serde_yaml::Value::as_mapping_mut)
        else {
            return Ok(Self::default());
        };
        // Explicit nulls and numeric strings must not be interpreted as omitted settings.
        fn positive<T: TryFrom<u64>>(
            map: &mut serde_yaml::Mapping,
            key: &str,
        ) -> ai_agents_core::Result<Option<T>> {
            map.remove(key)
                .map(|v| {
                    v.as_u64()
                        .filter(|v| *v > 0)
                        .and_then(|v| T::try_from(v).ok())
                        .ok_or_else(|| {
                            ai_agents_core::AgentError::InvalidSpec(format!(
                                "memory.{key} requires a positive integer in range"
                            ))
                        })
                })
                .transpose()
        }
        Ok(Self {
            max_summary_length: positive(map, "max_summary_length")?,
            compress_at_context_percent: positive(map, "compress_at_context_percent")?,
        })
    }

    /// Resolve storage settings without changing the legacy count-only defaults.
    pub fn storage_config(
        self,
        memory: &MemoryConfig,
    ) -> ai_agents_core::Result<CompactingMemoryConfig> {
        use ai_agents_core::AgentError;
        if !memory.is_compacting() {
            return Err(AgentError::InvalidSpec(
                "memory compaction settings require type: compacting".into(),
            ));
        }
        if self
            .compress_at_context_percent
            .is_some_and(|v| !(1..=99).contains(&v))
        {
            return Err(AgentError::InvalidSpec(
                "memory.compress_at_context_percent must be 1..99".into(),
            ));
        }
        if self.max_summary_length == Some(0) {
            return Err(AgentError::InvalidSpec(
                "memory.max_summary_length must be positive".into(),
            ));
        }
        if self.compress_at_context_percent.is_some()
            && (memory.compress_threshold == Some(0) || memory.summarize_batch_size == Some(0))
        {
            return Err(AgentError::InvalidSpec(
                "memory compression threshold and batch size must be positive".into(),
            ));
        }
        let mut config = memory.to_compacting_config();
        if let Some(length) = self.max_summary_length {
            config.max_summary_length = length;
        }
        Ok(config)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryConfig {
    #[serde(rename = "type", default = "default_memory_type")]
    pub memory_type: String,

    #[serde(default = "default_max_messages")]
    pub max_messages: usize,

    #[serde(default)]
    pub max_recent_messages: Option<usize>,

    #[serde(default)]
    pub compress_threshold: Option<usize>,

    #[serde(default)]
    pub summarize_batch_size: Option<usize>,

    #[serde(default)]
    pub token_budget: Option<MemoryTokenBudget>,

    #[serde(default)]
    pub summarizer_llm: Option<String>,

    /// Cross-session actor memory configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actor_memory: Option<ActorMemoryConfig>,

    /// Key facts extraction configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub facts: Option<FactsConfig>,

    /// Session-level metadata defaults.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session: Option<SessionConfig>,

    /// Actor-scoped relationship memory configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relationships: Option<RelationshipConfig>,
}

fn default_memory_type() -> String {
    "in-memory".to_string()
}

fn default_max_messages() -> usize {
    100
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            memory_type: default_memory_type(),
            max_messages: default_max_messages(),
            max_recent_messages: None,
            compress_threshold: None,
            summarize_batch_size: None,
            token_budget: None,
            summarizer_llm: None,
            actor_memory: None,
            facts: None,
            session: None,
            relationships: None,
        }
    }
}

impl MemoryConfig {
    pub fn is_compacting(&self) -> bool {
        self.memory_type == "compacting"
    }

    /// Check if actor memory is enabled.
    pub fn has_actor_memory(&self) -> bool {
        self.actor_memory
            .as_ref()
            .map(|am| am.enabled)
            .unwrap_or(false)
    }

    /// Check if facts extraction is enabled.
    pub fn has_facts(&self) -> bool {
        self.facts.as_ref().map(|f| f.enabled).unwrap_or(false)
    }

    /// Check if relationship memory is enabled.
    pub fn has_relationships(&self) -> bool {
        self.relationships
            .as_ref()
            .map(|r| r.enabled)
            .unwrap_or(false)
    }

    pub fn to_compacting_config(&self) -> CompactingMemoryConfig {
        CompactingMemoryConfig {
            max_recent_messages: self.max_recent_messages.unwrap_or(50),
            compress_threshold: self.compress_threshold.unwrap_or(30),
            summarize_batch_size: self.summarize_batch_size.unwrap_or(10),
            max_summary_length: 2000,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_memory_config_default() {
        let config = MemoryConfig::default();
        assert_eq!(config.memory_type, "in-memory");
        assert_eq!(config.max_messages, 100);
        assert!(!config.is_compacting());
    }

    #[test]
    fn test_memory_config_deserialize() {
        let yaml = r#"
type: in-memory
max_messages: 50
"#;
        let config: MemoryConfig = serde_yaml::from_str(yaml).unwrap();
        assert_eq!(config.memory_type, "in-memory");
        assert_eq!(config.max_messages, 50);
    }

    #[test]
    fn test_memory_config_with_defaults() {
        let yaml = r#"
type: sqlite
"#;
        let config: MemoryConfig = serde_yaml::from_str(yaml).unwrap();
        assert_eq!(config.memory_type, "sqlite");
        assert_eq!(config.max_messages, 100);
    }

    #[test]
    fn test_memory_config_with_actor_memory() {
        let yaml = r#"
type: compacting
max_messages: 100
actor_memory:
  enabled: true
  identification:
    method: from_context
    context_path: user.id
  injection:
    mode: all
    max_tokens: 800
  privacy:
    retention_days: 365
    allow_deletion: true
facts:
  enabled: true
  extractor_llm: router
  auto_extract: true
  categories:
    - user_preference
    - user_context
  max_facts: 30
session:
  tags: [support]
  ttl_seconds: 86400
relationships:
  enabled: true
  dimensions:
    - trust
    - sentiment
  auto_update:
    enabled: true
    llm: router
"#;
        let config: MemoryConfig = serde_yaml::from_str(yaml).unwrap();
        assert!(config.has_actor_memory());
        assert!(config.has_facts());
        assert!(config.has_relationships());
        let am = config.actor_memory.unwrap();
        assert!(am.enabled);
        assert_eq!(
            am.identification.method,
            ai_agents_facts::IdentificationMethod::FromContext
        );
        assert_eq!(am.identification.context_path.as_deref(), Some("user.id"));
        let facts = config.facts.unwrap();
        assert!(facts.enabled);
        assert_eq!(facts.extractor_llm.as_deref(), Some("router"));
        assert_eq!(facts.max_facts, 30);
        let session = config.session.unwrap();
        assert_eq!(session.tags, vec!["support"]);
        assert_eq!(session.ttl_seconds, Some(86400));
    }

    #[test]
    fn test_compacting_memory_config() {
        let yaml = r#"
type: compacting
max_messages: 100
max_recent_messages: 20
compress_threshold: 30
summarize_batch_size: 10
summarizer_llm: router
"#;
        let config: MemoryConfig = serde_yaml::from_str(yaml).unwrap();
        assert!(config.is_compacting());
        assert_eq!(config.max_recent_messages, Some(20));
        assert_eq!(config.compress_threshold, Some(30));
        assert_eq!(config.summarize_batch_size, Some(10));
        assert_eq!(config.summarizer_llm, Some("router".to_string()));

        let compacting_config = config.to_compacting_config();
        assert_eq!(compacting_config.max_recent_messages, 20);
        assert_eq!(compacting_config.compress_threshold, 30);
    }

    #[test]
    fn test_memory_config_with_token_budget() {
        let yaml = r#"
type: compacting
max_messages: 100
token_budget:
  total: 8192
  allocation:
    summary: 2048
    recent_messages: 4096
    facts: 1024
    relationships: 512
  overflow_strategy: summarize_more
  warn_at_percent: 75
"#;
        let config: MemoryConfig = serde_yaml::from_str(yaml).unwrap();
        assert!(config.token_budget.is_some());
        let budget = config.token_budget.unwrap();
        assert_eq!(budget.total, 8192);
        assert_eq!(budget.allocation.summary, 2048);
        assert_eq!(budget.allocation.relationships, 512);
        assert_eq!(budget.warn_at_percent, 75);
    }

    #[test]
    fn test_to_compacting_config_defaults() {
        let config = MemoryConfig {
            memory_type: "compacting".to_string(),
            ..Default::default()
        };
        let compacting = config.to_compacting_config();
        assert_eq!(compacting.max_recent_messages, 50);
        assert_eq!(compacting.compress_threshold, 30);
        assert_eq!(compacting.summarize_batch_size, 10);
    }
}
