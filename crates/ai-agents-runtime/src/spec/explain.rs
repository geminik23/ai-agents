//! Static model selection for a standalone declaration, never a prediction of execution.
use super::*;
use ai_agents_llm::{LLMSelectionSource, providers::ProviderType};
use std::fmt::Write;

struct Explanation<'a> {
    spec: &'a AgentSpec,
    main: &'a str,
    output: String,
}

impl AgentSpec {
    /// Explain standalone YAML bindings without opening external resources or resolving credentials.
    /// Host overrides, external skills, inherited registries and actual execution remain runtime facts.
    pub fn explain_llms(&self) -> Result<String> {
        let mut report = Explanation {
            spec: self,
            main: self
                .llm
                .as_selector()
                .map_or("default", |selector| selector.default.as_str()),
            output: String::from("LLMs (declarations only; no provider or account checks)\n"),
        };
        report.direct("main", None)?;
        if let Some(tree) = self.llm.router_roles() {
            tree.validate()
                .map_err(|e| AgentError::InvalidSpec(e.to_string()))?;
            report
                .output
                .push_str("Router mapping (declarations do not enable calls):\n");
            for (path, alias) in tree.configured_aliases() {
                report.binding(path, alias, path, false)?;
            }
        } else {
            report
                .output
                .push_str("Legacy routing (subsystem defaults, not a role mapping)\n");
            if let Some(alias) = self.llm.get_router_alias() {
                report.binding("router", &alias, "llm.router", true)?;
            }
        }
        report
            .output
            .push_str("Conditional call sites (not an execution trace):\n");
        report.process("process", &self.process)?;
        report.behavior("", Some(&self.reasoning), Some(&self.reflection))?;
        if let Some(states) = &self.states {
            report.states("states.states", &states.states)?;
            report.transitions("states.global_transitions", &states.global_transitions)?;
        }
        if !self.skills.is_empty() {
            report.role("skills", LLMRole::SkillsSelection, None, "")?;
        }
        for (i, skill) in self.skills.iter().enumerate() {
            let path = format!("skills[{i}]");
            let SkillRef::Inline(skill) = skill else {
                writeln!(report.output, "  {path}: unresolved (external skill)").unwrap();
                continue;
            };
            report.behavior(
                &format!("{path}."),
                skill.reasoning.as_ref(),
                skill.reflection.as_ref(),
            )?;
            for (j, step) in skill.steps.iter().enumerate() {
                if let SkillStep::Prompt { llm, .. } = step {
                    report.direct(&format!("{path}.steps[{j}]"), llm.as_deref())?;
                }
            }
        }
        if let Some(spawner) = &self.spawner {
            for tool in spawner.orchestration_tools.granted_orchestration_tool_ids() {
                let roles: &[LLMRole] = match tool.as_str() {
                    "route_to_agent" => &[LLMRole::OrchestrationRouting],
                    "handoff_conversation" => &[LLMRole::OrchestrationHandoff],
                    "group_discussion" => &[
                        LLMRole::OrchestrationSpeaker,
                        LLMRole::OrchestrationConsensus,
                    ],
                    "concurrent_ask" => &[
                        LLMRole::OrchestrationSynthesis,
                        LLMRole::OrchestrationVote,
                        LLMRole::OrchestrationTiebreak,
                    ],
                    _ => continue,
                };
                for &role in roles {
                    report.role(
                        &format!("spawner.orchestration_tools.{tool}"),
                        role,
                        None,
                        "",
                    )?;
                }
            }
        }
        if let Some(hitl) = &self.hitl {
            for (site, language) in super::message_languages(hitl) {
                report.role(
                    &site,
                    LLMRole::HitlMessage,
                    language
                        .llm_generate
                        .as_ref()
                        .and_then(|g| g.llm.as_deref()),
                    "llm_generate.llm",
                )?;
            }
        }
        if self.memory.memory_type == "compacting" {
            for role in [LLMRole::MemorySummarize, LLMRole::MemoryMerge] {
                report.role(
                    "memory",
                    role,
                    self.memory.summarizer_llm.as_deref(),
                    "summarizer_llm",
                )?;
            }
        }
        if let Some(facts) = &self.memory.facts
            && facts.enabled
        {
            report.role(
                "memory.facts",
                LLMRole::MemoryFacts,
                facts.extractor_llm.as_deref(),
                "extractor_llm",
            )?;
        }
        if let Some(rel) = &self.memory.relationships
            && rel.enabled
            && rel.auto_update.enabled
        {
            report.role(
                "memory.relationships.auto_update",
                LLMRole::MemoryRelationships,
                rel.auto_update.llm.as_deref(),
                "llm",
            )?;
        }
        if self.disambiguation.is_enabled() {
            for role in [
                LLMRole::DisambiguationDetection,
                LLMRole::DisambiguationSkip,
            ] {
                report.role(
                    "disambiguation.detection",
                    role,
                    self.disambiguation.detection.llm.as_deref(),
                    "llm",
                )?;
            }
            for role in [
                LLMRole::DisambiguationClarification,
                LLMRole::DisambiguationParse,
                LLMRole::DisambiguationConfirmation,
                LLMRole::DisambiguationConfirmationParse,
            ] {
                report.role(
                    "disambiguation.clarification",
                    role,
                    self.disambiguation.clarification.llm.as_deref(),
                    "llm",
                )?;
            }
        }
        if let ContextOverflowAction::Summarize { summarizer_llm, .. } =
            &self.error_recovery.llm.on_context_overflow
        {
            report.role(
                "error_recovery.llm.on_context_overflow",
                LLMRole::ContextSummarize,
                summarizer_llm.as_deref(),
                "summarizer_llm",
            )?;
        }
        if let LLMFailureAction::FallbackLlm { fallback_llm } = &self.error_recovery.llm.on_failure
        {
            report.binding(
                "recovery (not inheritance)",
                fallback_llm,
                "error_recovery.llm.on_failure.fallback_llm",
                false,
            )?;
        }
        if let RateLimitAction::SwitchModel { fallback_llm } =
            &self.error_recovery.llm.on_rate_limit
        {
            report.binding(
                "rate limit declaration",
                fallback_llm,
                "error_recovery.llm.on_rate_limit.fallback_llm",
                false,
            )?;
        }
        if self.llm.router_roles().is_some() {
            for alias in self.referenced_llm_aliases() {
                report.lookup(&alias, "local LLM reference")?;
            }
        }
        report.output.push_str("Unresolved: active state, host overrides, child bindings and effective request support.\n");
        Ok(report.output)
    }
}

// Render the source chosen by the shared selector, not a second implementation of precedence.
fn source_path(role: LLMRole, source: LLMSelectionSource, site: &str, field: &str) -> String {
    match source {
        LLMSelectionSource::Local => format!("{site}.{field}"),
        LLMSelectionSource::Role => format!("llm.router.{}", role.as_path()),
        LLMSelectionSource::Group => format!("llm.router.{}.default", role.group()),
        LLMSelectionSource::Router => "llm.router.default".into(),
        LLMSelectionSource::Default => "llm.default".into(),
    }
}

impl<'a> Explanation<'a> {
    // Named entries replace the inline configuration, including its implicit model default.
    fn lookup(&self, alias: &str, source: &str) -> Result<&'a LLMConfig> {
        let config = if self.spec.llms.is_empty() && alias == "default" {
            self.spec.llm.as_config()
        } else {
            self.spec.llms.get(alias)
        };
        config.ok_or_else(|| {
            AgentError::InvalidSpec(format!(
                "Invalid {source}: alias '{}' is not registered in this standalone configuration",
                alias.escape_debug()
            ))
        })
    }

    // Never dump the configuration, endpoint, credentials, user prompts or arbitrary provider options.
    fn binding(&mut self, site: &str, alias: &str, source: &str, legacy: bool) -> Result<()> {
        let config = match self.lookup(alias, source) {
            Ok(config) => config,
            Err(_) if legacy => {
                writeln!(
                    self.output,
                    "  {site}: unresolved legacy alias {alias:?} (from {source})"
                )
                .unwrap();
                return Ok(());
            }
            Err(err) => return Err(err),
        };
        let preset = config.provider.parse::<ProviderType>().ok();
        let protocol = config
            .extra
            .get("protocol")
            .and_then(serde_json::Value::as_str)
            .unwrap_or(if preset == Some(ProviderType::OpenAI) {
                "chat-completions"
            } else {
                "preset default"
            });
        let notice = if matches!(preset, Some(ProviderType::Cohere | ProviderType::Phind)) {
            " [legacy preset]"
        } else if ai_agents_llm::providers::unified::is_choice_protocol(Some(protocol)) {
            " [choice only; not text generation]"
        } else {
            ""
        };
        writeln!(
            self.output,
            "  {site} -> {} (from {source}) | {}/{} | {}{notice}",
            alias.escape_debug(),
            config.provider.escape_debug(),
            config.model.escape_debug(),
            protocol.escape_debug()
        )
        .unwrap();
        Ok(())
    }

    // Main, state and prompt steps do not inherit from the auxiliary role tree.
    fn direct(&mut self, site: &str, local: Option<&str>) -> Result<()> {
        if let Some(alias) = local {
            return self.binding(site, alias, &format!("{site}.llm"), false);
        }
        let source = if self.spec.llms.is_empty() {
            "llm"
        } else if self.spec.llm.as_selector().is_some() {
            "llm.default"
        } else {
            "llms.default"
        };
        self.binding(site, self.main, source, false)
    }

    // A missing hierarchy leaves selection to the subsystem. Do not synthesize an empty mapping.
    fn role(&mut self, site: &str, role: LLMRole, local: Option<&str>, field: &str) -> Result<()> {
        let label = format!("{site} [{}]", role.as_path());
        if let Some(tree) = self.spec.llm.router_roles() {
            let (alias, source) = tree.select(role, local, self.main);
            return self.binding(
                &label,
                alias,
                &source_path(role, source, site, field),
                false,
            );
        }
        if let Some(alias) = local {
            return self.binding(
                &label,
                alias,
                &format!("{site}.{field}"),
                role.group() != "process",
            );
        }
        if role == LLMRole::StateTransition && self.spec.llms.contains_key("evaluator") {
            return self.binding(
                &label,
                "evaluator",
                "llms.evaluator (legacy transition evaluator)",
                true,
            );
        }
        if role.group() == "process"
            || matches!(
                role,
                LLMRole::SkillsSelection
                    | LLMRole::StateTransition
                    | LLMRole::ReasoningSelection
                    | LLMRole::ReasoningPlanning
                    | LLMRole::ReasoningReflectionDecision
                    | LLMRole::ReasoningReflectionEvaluation
                    | LLMRole::ContextSummarize
            )
        {
            if let Some(alias) = self.spec.llm.get_router_alias()
                && (role == LLMRole::SkillsSelection || self.spec.llms.contains_key(&alias))
            {
                return self.binding(&label, &alias, "llm.router", true);
            }
            return self.direct(&label, None);
        }
        writeln!(self.output, "  {label}: legacy subsystem selection").unwrap();
        Ok(())
    }

    // Each conditional arm has independent local overrides even if both use the same role.
    fn process(&mut self, path: &str, process: &ProcessConfig) -> Result<()> {
        self.stages(&format!("{path}.input"), &process.input)?;
        self.stages(&format!("{path}.output"), &process.output)
    }

    // Preserve the original array index rather than numbering model calls only.
    fn stages(&mut self, path: &str, stages: &[ProcessStage]) -> Result<()> {
        for (i, stage) in stages.iter().enumerate() {
            let site = format!("{path}[{i}]");
            if let Some((role, local)) = stage_role(stage, false) {
                self.role(&site, role, local.map(String::as_str), "config.llm")?;
            } else if let ProcessStage::Conditional(stage) = stage {
                self.stages(&format!("{site}.config.then"), &stage.config.then_stages)?;
                self.stages(&format!("{site}.config.else"), &stage.config.else_stages)?;
            }
        }
        Ok(())
    }

    // Auto reasoning can plan; a single evaluator override can cover both reflection operations.
    fn behavior(
        &mut self,
        prefix: &str,
        reasoning: Option<&ReasoningConfig>,
        reflection: Option<&ReflectionConfig>,
    ) -> Result<()> {
        if let Some(r) = reasoning {
            let auto = matches!(r.mode, ai_agents_reasoning::ReasoningMode::Auto);
            if auto {
                self.role(
                    &format!("{prefix}reasoning"),
                    LLMRole::ReasoningSelection,
                    r.judge_llm.as_deref(),
                    "judge_llm",
                )?;
            }
            if auto || r.needs_planning() {
                self.role(
                    &format!("{prefix}reasoning"),
                    LLMRole::ReasoningPlanning,
                    r.planning.as_ref().and_then(|p| p.planner_llm.as_deref()),
                    "planning.planner_llm",
                )?;
            }
        }
        if let Some(r) = reflection
            && r.requires_evaluation()
        {
            let site = format!("{prefix}reflection");
            if r.is_auto() {
                self.role(
                    &site,
                    LLMRole::ReasoningReflectionDecision,
                    r.evaluator_llm.as_deref(),
                    "evaluator_llm",
                )?;
            }
            self.role(
                &site,
                LLMRole::ReasoningReflectionEvaluation,
                r.evaluator_llm.as_deref(),
                "evaluator_llm",
            )?;
        }
        Ok(())
    }

    // Only semantic leaves select an LLM, and each leaf can have its own override.
    fn condition(&mut self, path: &str, condition: &ToolCondition) -> Result<()> {
        match condition {
            ToolCondition::Semantic { llm, .. } => self.role(
                &format!("{path}.semantic"),
                LLMRole::ToolsCondition,
                llm.as_deref(),
                "llm",
            )?,
            ToolCondition::All(items) | ToolCondition::Any(items) => {
                let op = if matches!(condition, ToolCondition::All(_)) {
                    "all"
                } else {
                    "any"
                };
                for (i, item) in items.iter().enumerate() {
                    self.condition(&format!("{path}.{op}[{i}]"), item)?;
                }
            }
            ToolCondition::Not(item) => self.condition(&format!("{path}.not"), item)?,
            _ => {}
        }
        Ok(())
    }

    // Guard-only routes do not imply model execution.
    fn transitions(&mut self, path: &str, transitions: &[Transition]) -> Result<()> {
        for (i, t) in transitions.iter().enumerate() {
            if !t.when.trim().is_empty() {
                self.role(&format!("{path}[{i}]"), LLMRole::StateTransition, None, "")?;
            }
        }
        Ok(())
    }

    // Traverse declarations in stable order without entering a state or running an action.
    fn states(&mut self, path: &str, states: &HashMap<String, StateDefinition>) -> Result<()> {
        let mut names: Vec<_> = states.keys().collect();
        names.sort();
        for name in names {
            let state = &states[name];
            let site = format!("{path}.{}", name.escape_debug());
            self.direct(&site, state.llm.as_deref())?;
            self.transitions(&format!("{site}.transitions"), &state.transitions)?;
            for (i, e) in state.extract.iter().enumerate() {
                if e.description.is_some() || e.llm_extract.is_some() {
                    self.role(
                        &format!("{site}.extract[{i}]"),
                        LLMRole::StateExtract,
                        e.llm.as_deref(),
                        "llm",
                    )?;
                }
            }
            for (i, tool) in state.tools.iter().flatten().enumerate() {
                if let Some(condition) = tool.condition() {
                    self.condition(&format!("{site}.tools[{i}].condition"), condition)?;
                }
            }
            if let Some(concurrent) = &state.concurrent {
                for role in [
                    LLMRole::OrchestrationSynthesis,
                    LLMRole::OrchestrationVote,
                    LLMRole::OrchestrationTiebreak,
                ] {
                    self.role(
                        &format!("{site}.concurrent.aggregation"),
                        role,
                        concurrent.aggregation.synthesizer_llm.as_deref(),
                        "synthesizer_llm",
                    )?;
                }
            }
            for (event, actions) in [
                ("on_enter", &state.on_enter),
                ("on_reenter", &state.on_reenter),
                ("on_exit", &state.on_exit),
            ] {
                for (i, action) in actions.iter().enumerate() {
                    if let StateAction::Prompt { llm, .. } = action {
                        self.direct(&format!("{site}.{event}[{i}]"), llm.as_deref())?;
                    }
                }
            }
            self.behavior(
                &format!("{site}."),
                state.reasoning.as_ref(),
                state.reflection.as_ref(),
            )?;
            if let Some(process) = &state.process {
                self.process(&format!("{site}.process"), process)?;
            }
            if let Some(nested) = &state.states {
                self.states(&format!("{site}.states"), nested)?;
            }
        }
        Ok(())
    }
}
