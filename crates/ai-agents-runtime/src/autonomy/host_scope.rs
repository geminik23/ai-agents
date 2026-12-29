//! Declarative host namespaces are resolved without constructing providers or executable restoration graphs.

use super::{AutomaticTaskOptions, ScopedTaskRunStore};
use crate::spec::{AgentSpec, PreparedAgentSpec, StorageConfig, TaskIterationPolicy};
use ai_agents_core::{AgentError, Result};
use ai_agents_skills::{SkillDefinition, SkillLoader};
use sha2::{Digest, Sha256};
use std::{path::Path, sync::Arc};

/// An explicit YAML-host namespace shared by execution and store-only management.
/// This opt-in identity covers the normalized declaration and loaded skills, not opaque implementation binding or caller authentication.
/// Hosts must prepare it from their authorized configuration, never from an untrusted checkpoint; existing default runtime identities are unchanged.
#[derive(Clone)]
pub struct TaskHostScope {
    agent_id: String,
    actor_id: Option<String>,
    identity: String,
    storage: StorageConfig,
}

impl TaskHostScope {
    /// Typed specifications have no source-presence witness, so their numeric task-loop limits remain configured.
    pub fn from_spec(spec: &AgentSpec, base_dir: &Path, actor_id: Option<String>) -> Result<Self> {
        Self::from_parts(
            spec,
            &TaskIterationPolicy::configured(),
            None,
            Default::default(),
            1,
            Default::default(),
            base_dir,
            actor_id,
        )
    }

    /// Resolves a source-aware declaration and loaded skills without constructing providers or granting task authority.
    pub fn from_prepared_spec(
        prepared: &PreparedAgentSpec,
        base_dir: &Path,
        actor_id: Option<String>,
    ) -> Result<Self> {
        Self::from_parts(
            prepared.spec(),
            prepared.task_iteration_policy(),
            prepared.image_policy(),
            prepared.compaction_policy(),
            prepared.fact_interval(),
            prepared.output_policy(),
            base_dir,
            actor_id,
        )
    }

    // Source policy is part of the namespace because equal materialized defaults may have different task-loop semantics.
    #[allow(clippy::too_many_arguments)]
    fn from_parts(
        spec: &AgentSpec,
        policy: &TaskIterationPolicy,
        images: Option<crate::ImagePolicy>,
        compaction: crate::spec::CompactionPolicy,
        fact_interval: usize,
        output: crate::ToolOutputPolicy,
        base_dir: &Path,
        actor_id: Option<String>,
    ) -> Result<Self> {
        spec.validate()?;
        if actor_id.as_ref().is_some_and(|id| id.trim().is_empty()) {
            return Err(AgentError::Config("task actor must not be empty".into()));
        }
        let skills = SkillLoader::default()
            .with_base_dir(base_dir)
            .load_refs(&spec.skills)?;
        super::validate_loaded_skills(&spec.autonomy, &skills)?;
        Ok(Self {
            agent_id: spec.name.clone(),
            actor_id,
            identity: declaration_identity(
                spec,
                &skills,
                policy,
                images,
                compaction,
                fact_interval,
                output,
            )?,
            storage: spec.storage.clone(),
        })
    }

    // The execution builder compares its once-loaded definitions, not a second filesystem sample which could hide a preparation race.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn validate_prepared(
        &self,
        spec: &AgentSpec,
        skills: &[SkillDefinition],
        policy: &TaskIterationPolicy,
        images: Option<crate::ImagePolicy>,
        compaction: crate::spec::CompactionPolicy,
        fact_interval: usize,
        output: crate::ToolOutputPolicy,
    ) -> Result<String> {
        let identity = declaration_identity(
            spec,
            skills,
            policy,
            images,
            compaction,
            fact_interval,
            output,
        )?;
        if identity != self.identity || spec.name != self.agent_id {
            return Err(AgentError::Config(
                "task host declaration changed during preparation".into(),
            ));
        }
        Ok(identity)
    }

    /// Returns the declarative namespace identity for exact store-only scope selection, not execution authority.
    pub fn identity(&self) -> &str {
        &self.identity
    }

    /// Returns the actor selected by the trusted host for this fixed namespace.
    pub fn actor_id(&self) -> Option<&str> {
        self.actor_id.as_deref()
    }

    /// Supplies only the explicit namespace; hosts with external definitions should prefer the builder's checked task_host_scope binding.
    pub fn task_options(&self) -> AutomaticTaskOptions {
        AutomaticTaskOptions {
            config_identity: Some(self.identity.clone()),
            ..Default::default()
        }
    }

    /// Opens only an existing configured SQLite task journal; snapshot-only stores do not gain task capability.
    /// This does not construct providers, claim owners, reconstruct a runtime or consume pending decisions.
    pub async fn open_store(&self) -> Result<Arc<ScopedTaskRunStore>> {
        let StorageConfig::Sqlite(config) = &self.storage else {
            return Err(AgentError::Config("task management requires an existing SQLite task journal; volatile tasks remain in their original process".into()));
        };
        if !Path::new(&config.path).is_file() {
            return Err(AgentError::Config(
                "configured task journal does not exist".into(),
            ));
        }
        let storage = ai_agents_storage::create_storage(&crate::spec::storage::to_storage_config(
            &self.storage,
        ))
        .await?
        .ok_or_else(|| AgentError::Config("task storage is unavailable".into()))?;
        Ok(Arc::new(ScopedTaskRunStore::new(
            storage,
            self.agent_id.clone(),
            self.actor_id.clone(),
            self.identity.clone(),
        )?))
    }
}

// Value uses deterministic object ordering; raw YAML formatting and HashMap iteration do not change the declared namespace.
fn declaration_identity(
    spec: &AgentSpec,
    skills: &[SkillDefinition],
    policy: &TaskIterationPolicy,
    images: Option<crate::ImagePolicy>,
    compaction: crate::spec::CompactionPolicy,
    fact_interval: usize,
    output: crate::ToolOutputPolicy,
) -> Result<String> {
    let spec = spec.identity_with_policies(images, compaction, fact_interval, output)?;
    if *policy == TaskIterationPolicy::configured() {
        let value = serde_json::json!({"contract":1,"spec":spec,"loaded_skills":skills});
        return Ok(format!(
            "yaml-host.v1:{:x}",
            Sha256::digest(serde_json::to_vec(&value)?)
        ));
    }
    let value = serde_json::json!({"contract":2,"spec":spec,"loaded_skills":skills,"task_iteration_policy":policy});
    Ok(format!(
        "yaml-host.v2:{:x}",
        Sha256::digest(serde_json::to_vec(&value)?)
    ))
}
