//! Source-aware task iteration policy alongside the stable, materialized agent schema.

use super::AgentSpec;
use ai_agents_core::{AgentError, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Controls which already-configured iteration limits apply to autonomous model loops.
/// Ordinary chat always uses its existing numeric limits, regardless of this policy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskIterationPolicy {
    root_configured: bool,
    reasoning_configured: bool,
    state_reasoning: BTreeMap<String, bool>,
}

impl TaskIterationPolicy {
    /// Conservatively treats every numeric value from a typed or legacy specification as configured.
    pub fn configured() -> Self {
        Self {
            root_configured: true,
            reasoning_configured: true,
            state_reasoning: BTreeMap::new(),
        }
    }

    /// Removes implicit task-loop caps without changing ordinary chat or other task budgets.
    pub fn unbounded() -> Self {
        Self {
            root_configured: false,
            reasoning_configured: false,
            state_reasoning: BTreeMap::new(),
        }
    }

    /// Selects whether the current root numeric value limits task model loops.
    pub fn with_root_limit(mut self, configured: bool) -> Self {
        self.root_configured = configured;
        self
    }

    /// Selects whether the current agent-level reasoning numeric value limits task model loops.
    pub fn with_reasoning_limit(mut self, configured: bool) -> Self {
        self.reasoning_configured = configured;
        self
    }

    /// Selects whether one full state path's replacement reasoning configuration limits task model loops.
    pub fn with_state_reasoning_limit(mut self, path: impl Into<String>, configured: bool) -> Self {
        self.state_reasoning.insert(path.into(), configured);
        self
    }

    // Raw presence is captured before serde materializes defaults; missing state entries remain conservative for typed replacements.
    fn from_source(value: &serde_yaml::Value) -> Result<Self> {
        let fields = value
            .as_mapping()
            .ok_or_else(|| AgentError::InvalidSpec("agent must be a mapping".into()))?;
        let key = |name: &str| serde_yaml::Value::String(name.to_string());
        let present = |value: Option<&serde_yaml::Value>| {
            value
                .and_then(serde_yaml::Value::as_mapping)
                .is_some_and(|map| map.contains_key(key("max_iterations")))
        };
        let mut policy = Self::unbounded();
        policy.root_configured = fields.contains_key(key("max_iterations"));
        policy.reasoning_configured = present(fields.get(key("reasoning")));
        fn states(
            value: &serde_yaml::Value,
            prefix: &str,
            out: &mut BTreeMap<String, bool>,
        ) -> Result<()> {
            let Some(entries) = value.as_mapping() else {
                return Ok(());
            };
            for (name, definition) in entries {
                let name = name
                    .as_str()
                    .ok_or_else(|| AgentError::InvalidSpec("state name must be a string".into()))?;
                let path = if prefix.is_empty() {
                    name.to_string()
                } else {
                    format!("{prefix}.{name}")
                };
                let Some(fields) = definition.as_mapping() else {
                    continue;
                };
                if let Some(reasoning) = fields.get(serde_yaml::Value::String("reasoning".into()))
                    && let Some(reasoning) = reasoning.as_mapping()
                {
                    out.insert(
                        path.clone(),
                        reasoning.contains_key(serde_yaml::Value::String("max_iterations".into())),
                    );
                }
                if let Some(children) = fields.get(serde_yaml::Value::String("states".into())) {
                    states(children, &path, out)?;
                }
            }
            Ok(())
        }
        if let Some(root_states) = fields
            .get(key("states"))
            .and_then(serde_yaml::Value::as_mapping)
            && let Some(entries) = root_states.get(key("states"))
        {
            states(entries, "", &mut policy.state_reasoning)?;
        }
        Ok(policy)
    }

    // Typed state replacements have no source witness and must retain their numeric restriction.
    pub(crate) fn limit_for_state(&self, state: Option<&str>, has_state_reasoning: bool) -> bool {
        if has_state_reasoning {
            state
                .and_then(|path| self.state_reasoning.get(path))
                .copied()
                .unwrap_or(true)
        } else {
            self.reasoning_configured
        }
    }

    pub(crate) fn root_configured(&self) -> bool {
        self.root_configured
    }

    pub(crate) fn forget_state_sources(&mut self) {
        self.state_reasoning.clear();
    }
}

/// A stable text specification with source-aware iteration, image and memory policies.
#[derive(Debug, Clone)]
pub struct PreparedAgentSpec {
    spec: AgentSpec,
    policy: TaskIterationPolicy,
    images: Option<crate::ImagePolicy>,
    compaction: super::CompactionPolicy,
    fact_interval: usize,
    output: crate::ToolOutputPolicy,
}

impl PreparedAgentSpec {
    /// Resolve a declared child against its parent without opening a device, directory or named pipe for validation.
    /// Live construction still performs its own admission; this metadata check is not a sandbox.
    pub fn read_child_yaml(parent: &std::path::Path, child: &str) -> std::io::Result<String> {
        let path = parent.join(child);
        if !path.metadata()?.is_file() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "expected a regular child file",
            ));
        }
        std::fs::read_to_string(path)
    }

    /// Strictly parses source without guessing whether a materialized default was explicit.
    pub fn from_yaml_strict(source: &str) -> Result<Self> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Attachments {
            images: crate::ImagePolicy,
        }
        let mut raw: serde_yaml::Value = serde_yaml::from_str(source)?;
        let declaration = raw.as_mapping_mut().and_then(|m| m.remove("tool_output"));
        let output: crate::ToolOutputPolicy = match declaration.as_ref() {
            Some(v) if v.is_mapping() => serde_yaml::from_value(v.clone())
                .map_err(|e| AgentError::InvalidSpec(format!("tool_output: {e}")))?,
            Some(_) => {
                return Err(AgentError::InvalidSpec(
                    "tool_output must be a mapping".into(),
                ));
            }
            None => Default::default(),
        };
        output.validate()?;
        let compaction = super::CompactionPolicy::take(&mut raw)?;
        // Preserve complete FactsConfig literals while keeping the new source policy strict.
        let extraction = raw
            .get_mut("memory")
            .and_then(|v| v.get_mut("facts"))
            .and_then(serde_yaml::Value::as_mapping_mut)
            .and_then(|m| m.remove("extraction"));
        let interval = match &extraction {
            None => 1,
            Some(section) => section
                .as_mapping()
                .filter(|m| m.len() == 1)
                .and_then(|m| m.get("interval_turns"))
                .and_then(serde_yaml::Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| {
                    AgentError::InvalidSpec(
                        "memory.facts.extraction requires integer interval_turns".into(),
                    )
                })?,
        };
        let Some(section) = raw
            .as_mapping_mut()
            .and_then(|map| map.remove("attachments"))
        else {
            let spec = if declaration.is_none()
                && extraction.is_none()
                && compaction == super::CompactionPolicy::default()
            {
                AgentSpec::from_yaml_strict(source)?
            } else {
                AgentSpec::from_yaml_strict(&serde_yaml::to_string(&raw)?)?
            };
            return Self::new(spec, TaskIterationPolicy::from_source(&raw)?)
                .with_output_policy(output)?
                .with_fact_interval(interval)?
                .with_compaction_policy(compaction);
        };
        if !section.is_mapping()
            || !section["images"].is_mapping()
            || !ai_agents_core::strict_yaml::unsupported_yaml_keys(&section).is_empty()
        {
            return Err(AgentError::InvalidSpec(
                "unsupported attachments key".into(),
            ));
        }
        let attachments: Attachments = serde_yaml::from_value(section)
            .map_err(|e| AgentError::InvalidSpec(format!("attachments.images: {e}")))?;
        attachments.images.validate()?;
        let spec = AgentSpec::from_yaml_strict(&serde_yaml::to_string(&raw)?)?;
        Self::new(spec, TaskIterationPolicy::from_source(&raw)?)
            .with_image_policy(Some(attachments.images))
            .with_output_policy(output)?
            .with_fact_interval(interval)?
            .with_compaction_policy(compaction)
    }

    /// Explicitly pairs a typed specification with a host-selected policy.
    pub fn new(spec: AgentSpec, policy: TaskIterationPolicy) -> Self {
        Self {
            spec,
            policy,
            images: None,
            compaction: Default::default(),
            fact_interval: 1,
            output: Default::default(),
        }
    }

    /// Keep storage restrictions separate from the live grant and stable AgentSpec literals.
    pub fn with_output_policy(mut self, policy: crate::ToolOutputPolicy) -> Result<Self> {
        policy.validate()?;
        self.output = if policy.enabled {
            policy
        } else {
            Default::default()
        };
        Ok(self)
    }
    /// Preserve this restriction when rebuilding a prepared declaration.
    pub fn output_policy(&self) -> crate::ToolOutputPolicy {
        self.output
    }

    /// Count completed actor turns, not messages. A batch must fit the pending turn limit.
    pub fn with_fact_interval(mut self, turns: usize) -> Result<Self> {
        if !(1..=crate::runtime::incremental_memory::MAX_TURNS).contains(&turns)
            || (turns != 1 && self.spec.memory.facts.is_none())
        {
            return Err(AgentError::InvalidSpec(
                "memory.facts.extraction.interval_turns requires 1..256 and a facts block".into(),
            ));
        }
        self.fact_interval = turns;
        Ok(self)
    }

    /// Preserve this value separately across projections into the legacy schema.
    pub fn fact_interval(&self) -> usize {
        self.fact_interval
    }

    /// Apply the same validation to typed hosts and strict YAML before constructing providers.
    pub fn with_compaction_policy(mut self, policy: super::CompactionPolicy) -> Result<Self> {
        if policy != super::CompactionPolicy::default() {
            policy.storage_config(&self.spec.memory)?;
            if policy.compress_at_context_percent.is_some() && self.spec.max_context_tokens == 0 {
                return Err(AgentError::InvalidSpec(
                    "request compaction requires a positive max_context_tokens".into(),
                ));
            }
        }
        self.compaction = policy;
        Ok(self)
    }

    /// Inspect the policy before projecting into legacy parts.
    pub fn compaction_policy(&self) -> super::CompactionPolicy {
        self.compaction
    }

    /// Retain restrictions when rebuilding a declaration; this method never authorizes a provider.
    pub fn with_image_policy(mut self, policy: Option<crate::ImagePolicy>) -> Self {
        self.images = policy;
        self
    }

    /// Returns the declared limits independently of host grants.
    pub fn image_policy(&self) -> Option<crate::ImagePolicy> {
        self.images
    }

    /// Legacy triple. Preserve compaction_policy, fact_interval and output_policy separately when rebuilding a declaration.
    pub fn into_complete_parts(
        self,
    ) -> (AgentSpec, TaskIterationPolicy, Option<crate::ImagePolicy>) {
        (self.spec, self.policy, self.images)
    }

    /// Reject a projection that would lose a policy when only the legacy schema can be returned.
    pub fn try_into_spec(self) -> Result<AgentSpec> {
        if self.output.enabled {
            return Err(AgentError::InvalidSpec(
                "tool_output requires PreparedAgentSpec".into(),
            ));
        }
        if self.fact_interval != 1 {
            return Err(AgentError::InvalidSpec(
                "fact interval requires PreparedAgentSpec".into(),
            ));
        }
        if self.compaction != super::CompactionPolicy::default() {
            return Err(AgentError::InvalidSpec(
                "memory compaction policy requires PreparedAgentSpec".into(),
            ));
        }
        if self.images.is_some() {
            return Err(AgentError::InvalidSpec(
                "attachments require PreparedAgentSpec".into(),
            ));
        }
        Ok(self.spec)
    }

    // Keep legacy task identities byte-for-byte stable when no image policy was declared.
    pub(crate) fn identity_value(&self) -> Result<serde_json::Value> {
        self.spec.identity_with_policies(
            self.images,
            self.compaction,
            self.fact_interval,
            self.output,
        )
    }

    /// Returns the typed schema without discarding the prepared source information.
    pub fn spec(&self) -> &AgentSpec {
        &self.spec
    }

    /// Returns the task-loop policy for explicit construction and durable identity checks.
    pub fn task_iteration_policy(&self) -> &TaskIterationPolicy {
        &self.policy
    }

    /// Legacy projection of the typed schema and iteration settings only. Use `into_complete_parts` to retain image policy.
    pub fn into_parts(self) -> (AgentSpec, TaskIterationPolicy) {
        (self.spec, self.policy)
    }

    // Store only restrictions. A legacy reader must reject unknown attachments instead of granting unrestricted access.
    pub(crate) fn to_persistence_yaml(&self) -> Result<String> {
        let mut spec = if self.fact_interval == 1
            && self.compaction == super::CompactionPolicy::default()
        {
            serde_yaml::to_string(&self.spec)?
        } else {
            let mut raw = serde_yaml::to_value(&self.spec)?;
            if self.fact_interval != 1 {
                raw["memory"]["facts"]["extraction"] =
                    serde_yaml::to_value(serde_json::json!({"interval_turns":self.fact_interval}))?;
            }
            if let Some(length) = self.compaction.max_summary_length {
                raw["memory"]["max_summary_length"] = serde_yaml::to_value(length)?;
            }
            if let Some(percent) = self.compaction.compress_at_context_percent {
                raw["memory"]["compress_at_context_percent"] = serde_yaml::to_value(percent)?;
            }
            serde_yaml::to_string(&raw)?
        };
        if self.output.enabled {
            spec.push_str(&serde_yaml::to_string(
                &serde_json::json!({"tool_output": self.output}),
            )?);
        }
        if let Some(images) = self.images {
            spec.push_str(&serde_yaml::to_string(
                &serde_json::json!({"attachments":{"images": images}}),
            )?);
        }
        if self.policy == TaskIterationPolicy::configured() {
            return Ok(spec);
        }
        let policy = serde_json::to_string(&self.policy)?;
        Ok(format!(
            "# ai-agents-task-iteration-policy-v1: {policy}\n{spec}"
        ))
    }

    // A legacy persisted declaration has lost source presence; never infer unbounded semantics from its materialized YAML.
    pub(crate) fn from_persistence_yaml(source: &str) -> Result<Self> {
        const PREFIX: &str = "# ai-agents-task-iteration-policy-v1: ";
        let mut prepared = Self::from_yaml_strict(source)?;
        let policy = match source
            .lines()
            .next()
            .and_then(|line| line.strip_prefix(PREFIX))
        {
            Some(encoded) => serde_json::from_str(encoded)
                .map_err(|_| AgentError::Config("invalid saved task iteration policy".into()))?,
            None => TaskIterationPolicy::configured(),
        };
        prepared.policy = policy;
        Ok(prepared)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Persistence must not turn a delayed batch into a per-turn model call.
    // A serialized declaration carries limits, never the original store or its live model binding.
    #[test]
    fn output_policy_round_trip_preserves_identity_without_grants() {
        let plain = "name: sample\nsystem_prompt: test\n";
        let base = PreparedAgentSpec::from_yaml_strict(plain).unwrap();
        let disabled = PreparedAgentSpec::from_yaml_strict(&format!(
            "{plain}tool_output: {{enabled: false}}\n"
        ))
        .unwrap();
        assert_eq!(
            base.identity_value().unwrap(),
            disabled.identity_value().unwrap()
        );
        let selected = PreparedAgentSpec::from_yaml_strict(&format!(
            "{plain}tool_output: {{enabled: true, preview: {{max_batch_chars: 900}}}}\n"
        ))
        .unwrap();
        let restored =
            PreparedAgentSpec::from_persistence_yaml(&selected.to_persistence_yaml().unwrap())
                .unwrap();
        assert_ne!(
            base.identity_value().unwrap(),
            restored.identity_value().unwrap()
        );
        assert_eq!(
            selected.identity_value().unwrap(),
            restored.identity_value().unwrap()
        );
        assert_eq!(restored.output_policy().preview.max_batch_chars, 900);
    }

    #[test]
    fn incremental_policy_round_trip() {
        let source = "name: Room\nsystem_prompt: room\nmemory:\n  facts: {enabled: true, extraction: {interval_turns: 5}}\n";
        let prepared = PreparedAgentSpec::from_yaml_strict(source).unwrap();
        let restored =
            PreparedAgentSpec::from_persistence_yaml(&prepared.to_persistence_yaml().unwrap())
                .unwrap();
        assert_eq!(restored.fact_interval(), 5);
        assert!(restored.try_into_spec().is_err());
        for invalid in ["0", "257", "null", "false", "1, typo: true"] {
            assert!(
                PreparedAgentSpec::from_yaml_strict(
                    &source.replace(": 5", &format!(": {invalid}"))
                )
                .is_err()
            );
        }
    }

    // Both auxiliary policies must survive the same child reconstruction and host identity path.
    #[test]
    fn compaction_policy_survives_child_persistence() {
        let source = "name: A\nsystem_prompt: test\nattachments: {images: {max_total_bytes: 3456}}\nmemory: {type: compacting, max_summary_length: 25000, compress_at_context_percent: 70}\n";
        let prepared = PreparedAgentSpec::from_yaml_strict(source).unwrap();
        let restored =
            PreparedAgentSpec::from_persistence_yaml(&prepared.to_persistence_yaml().unwrap())
                .unwrap();
        assert_eq!(
            prepared.identity_value().unwrap(),
            restored.identity_value().unwrap()
        );
        assert_eq!(prepared.compaction_policy(), restored.compaction_policy());
        assert_eq!(restored.spec().memory.compress_threshold, None);
    }

    // Restored child YAML must not lose a stricter byte limit or turn implicit loop defaults into explicit ones.
    #[test]
    fn image_policy_survives_child_persistence_without_authority() {
        let source =
            "name: A\nsystem_prompt: test\nattachments: {images: {max_total_bytes: 3456}}\n";
        assert!(AgentSpec::from_yaml_strict(source).is_err());
        let prepared = PreparedAgentSpec::from_yaml_strict(source).unwrap();
        let restored =
            PreparedAgentSpec::from_persistence_yaml(&prepared.to_persistence_yaml().unwrap())
                .unwrap();
        assert_eq!(prepared.image_policy(), restored.image_policy());
        assert_eq!(restored.image_policy().unwrap().max_total_bytes, 3456);
        assert_eq!(
            prepared.task_iteration_policy(),
            restored.task_iteration_policy()
        );
        assert!(restored.try_into_spec().is_err());
    }

    // Store restrictions must survive child reconstruction without granting access or changing the tuple API.
    #[test]
    fn persistent_store_round_trip_and_strict_combinations() {
        let parse = |fields: &str| {
            PreparedAgentSpec::from_yaml_strict(&format!(
                "name: host\nsystem_prompt: test\nattachments: {{images: {{{fields}}}}}\n"
            ))
        };
        let p=parse("retention: persistent, store: {kind: external, name: media}, persistent: {max_images: 1, ttl_seconds: 120}").unwrap();
        let restored =
            PreparedAgentSpec::from_persistence_yaml(&p.to_persistence_yaml().unwrap()).unwrap();
        assert_eq!(
            p.identity_value().unwrap(),
            restored.identity_value().unwrap()
        );
        let (_, _, policy) = restored.into_complete_parts();
        assert_eq!(policy, p.image_policy());
        assert_ne!(p.identity_value().unwrap(),parse("retention: persistent, store: {kind: external, name: other}, persistent: {max_images: 1, ttl_seconds: 120}").unwrap().identity_value().unwrap());
        for invalid in [
            "retention: persistent",
            "retention: turn, store: {kind: session}",
            "retention: persistent, store: {kind: session, name: x}",
            "retention: persistent, store: {kind: external}",
            "retention: persistent, store: {kind: external, name: ../tmp}",
            "retention: persistent, store: {kind: session}, session: {}",
            "retention: persistent, store: {kind: session}, persistent: {ttl_seconds: 0}",
            "retention: persistent, store: {kind: session}, persistent: {max_images: 33}",
            "retention: persistent, store: {kind: session}, persistent: {max_total_bytes: 67108865}",
        ] {
            assert!(parse(invalid).is_err(), "{invalid}");
        }
    }

    // Materialized old declarations must not acquire unbounded loop semantics.
    #[test]
    fn persisted_policy_round_trips_and_legacy_declarations_remain_conservative() {
        let prepared = PreparedAgentSpec::from_yaml_strict(
            "name: Agent\nsystem_prompt: test\nreasoning: {mode: cot}\n",
        )
        .unwrap();
        let encoded = prepared.to_persistence_yaml().unwrap();
        assert!(encoded.starts_with("# ai-agents-task-iteration-policy-v1: "));
        let restored = PreparedAgentSpec::from_persistence_yaml(&encoded).unwrap();
        assert_eq!(
            restored.task_iteration_policy(),
            prepared.task_iteration_policy()
        );
        assert_eq!(
            serde_json::to_value(restored.spec()).unwrap(),
            serde_json::to_value(prepared.spec()).unwrap()
        );
        let legacy = serde_yaml::to_string(prepared.spec()).unwrap();
        let legacy = PreparedAgentSpec::from_persistence_yaml(&legacy).unwrap();
        assert_eq!(
            legacy.task_iteration_policy(),
            &TaskIterationPolicy::configured()
        );
        let invalid = format!(
            "# ai-agents-task-iteration-policy-v1: broken\n{}",
            serde_yaml::to_string(prepared.spec()).unwrap()
        );
        assert!(PreparedAgentSpec::from_persistence_yaml(&invalid).is_err());
    }

    #[test]
    fn prepared_source_distinguishes_explicit_defaults_and_nested_replacements() {
        let source = "name: Agent\nsystem_prompt: test\nreasoning: {mode: cot}\nstates:\n  initial: parent\n  states:\n    parent:\n      reasoning: {mode: cot, max_iterations: 5}\n      states:\n        child: {reasoning: {mode: cot}}\n";
        let prepared = PreparedAgentSpec::from_yaml_strict(source).unwrap();
        assert_eq!(prepared.spec.max_iterations, 10);
        assert!(!prepared.policy.root_configured());
        assert!(!prepared.policy.limit_for_state(None, false));
        assert!(prepared.policy.limit_for_state(Some("parent"), true));
        assert!(!prepared.policy.limit_for_state(Some("parent.child"), true));
        assert!(prepared.policy.limit_for_state(Some("unknown"), true));
        let explicit = PreparedAgentSpec::from_yaml_strict("name: Agent\nsystem_prompt: test\nmax_iterations: 10\nreasoning: {mode: cot, max_iterations: 5}\n").unwrap();
        assert!(explicit.policy.root_configured());
        assert!(explicit.policy.limit_for_state(None, false));
    }
}
