//! Disambiguation manager orchestrating the full disambiguation flow

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use tokio::sync::RwLock;
use tracing::{debug, info, warn};

use ai_agents_core::Result;
use ai_agents_llm::LLMRegistry;

use super::clarifier::{
    ClarificationGenerator, ClarificationObserver, ClarificationParseResult, ConfirmationDecision,
};
use super::config::{
    DisambiguationConfig, MaxAttemptsAction, SkillDisambiguationOverride,
    StateDisambiguationOverride,
};
use super::detector::AmbiguityDetector;
use super::types::{
    AmbiguityDetectionResult, ClarificationQuestion, DisambiguationContext, DisambiguationResult,
};

const RUNTIME_STATE_GENERATION_KEY: &str = "_runtime.disambiguation_state_generation";

/// Manager orchestrating the full disambiguation flow
pub struct DisambiguationManager {
    config: DisambiguationConfig,
    detector: AmbiguityDetector,
    clarifier: ClarificationGenerator,
    pending_clarification: RwLock<Option<PendingClarification>>,
    next_pending_id: AtomicU64,
}

/// Manager-owned request retained across clarification and confirmation turns.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct PendingClarification {
    id: u64,
    original_input: String,
    question: ClarificationQuestion,
    detection: AmbiguityDetectionResult,
    attempts: u32,
    origin_state: Option<String>,
    origin_state_generation: Option<u64>,
    phase: PendingPhase,
}

/// Pending phases keep unresolved and resolved payloads mutually exclusive.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
enum PendingPhase {
    Clarification {
        required_clarity: Vec<String>,
        require_confirmation: bool,
    },
    Confirmation {
        enriched_input: String,
        resolved: HashMap<String, serde_json::Value>,
    },
}

impl DisambiguationManager {
    pub fn new(config: DisambiguationConfig, llm_registry: Arc<LLMRegistry>) -> Self {
        let detector = AmbiguityDetector::new(config.detection.clone(), Arc::clone(&llm_registry));
        let clarifier =
            ClarificationGenerator::new(config.clarification.clone(), Arc::clone(&llm_registry));

        if config.cache.enabled {
            warn!(
                "Disambiguation cache is enabled in config but not yet implemented — requests will not be cached"
            );
        }

        Self {
            config,
            detector,
            clarifier,
            pending_clarification: RwLock::new(None),
            next_pending_id: AtomicU64::new(1),
        }
    }

    /// Check if disambiguation is enabled
    pub fn is_enabled(&self) -> bool {
        self.config.enabled
    }

    /// Get the configuration
    pub fn config(&self) -> &DisambiguationConfig {
        &self.config
    }

    // Projects only model-visible context while retaining the original control context for ownership and local skip checks.
    fn prompt_context(&self, source: &DisambiguationContext) -> DisambiguationContext {
        let mut prompt = source.clone();
        let recent_limit = self.config.context.recent_messages;
        if recent_limit == 0 {
            prompt.recent_messages.clear();
        } else if prompt.recent_messages.len() > recent_limit {
            let start = prompt.recent_messages.len() - recent_limit;
            prompt.recent_messages = prompt.recent_messages.split_off(start);
        }
        // These question hints are for clarification prompts, not the candidate for a semantic skip.
        prompt.previous_questions = prompt
            .recent_messages
            .iter()
            .rev()
            .find(|message| message.starts_with("Assistant:"))
            .filter(|message| message.trim_end().ends_with('?'))
            .map(|message| {
                message
                    .strip_prefix("Assistant:")
                    .unwrap_or(message)
                    .trim()
                    .to_string()
            })
            .into_iter()
            .collect();
        if !self.config.context.include_state {
            prompt.current_state = None;
            prompt.state_prompt = None;
        }
        if !self.config.context.include_available_tools {
            prompt.available_tools.clear();
        }
        // Skills and user context are not rendered by the current prompt contract.
        // Clearing them prevents default-true compatibility fields from becoming implicit data export.
        prompt.available_skills.clear();
        prompt.user_context.clear();
        prompt
    }

    pub fn with_clarification_observer(mut self, observer: Arc<dyn ClarificationObserver>) -> Self {
        self.clarifier = self.clarifier.with_observer(observer);
        self
    }

    /// Check if there is a pending clarification or confirmation.
    pub async fn has_pending_clarification(&self) -> bool {
        self.pending_clarification.read().await.is_some()
    }

    /// Captures exact manager-owned progress for a retained host continuation, not an executable restore grant.
    pub async fn pending_checkpoint(&self) -> Result<Option<serde_json::Value>> {
        self.pending_clarification
            .read()
            .await
            .as_ref()
            .map(serde_json::to_value)
            .transpose()
            .map_err(Into::into)
    }

    /// Preflight distinguishes an unrelated outstanding exchange without waiting for semantic callbacks.
    pub fn has_pending_now(&self) -> Result<bool> {
        Ok(self
            .pending_clarification
            .try_read()
            .map_err(|_| {
                ai_agents_core::AgentError::Other("clarification exchange is busy".into())
            })?
            .is_some())
    }

    /// Checks an existing exchange without semantic work; a busy or replaced exchange cannot consume a stale response.
    pub fn matches_pending_checkpoint(&self, checkpoint: &serde_json::Value) -> Result<bool> {
        let pending = self.pending_clarification.try_read().map_err(|_| {
            ai_agents_core::AgentError::Other("clarification exchange is busy".into())
        })?;
        Ok(pending
            .as_ref()
            .map(serde_json::to_value)
            .transpose()?
            .as_ref()
            == Some(checkpoint))
    }

    /// Retires only the captured exchange so cancellation cannot clear a newer clarification phase.
    pub async fn clear_pending_checkpoint(&self, checkpoint: &serde_json::Value) -> Result<()> {
        let mut pending = self.pending_clarification.write().await;
        if pending
            .as_ref()
            .map(serde_json::to_value)
            .transpose()?
            .as_ref()
            != Some(checkpoint)
        {
            return Err(ai_agents_core::AgentError::Other(
                "clarification exchange changed".into(),
            ));
        }
        *pending = None;
        Ok(())
    }

    /// Installs exact pending state into a fresh host-reconstructed manager without semantic work or consuming an answer.
    /// The host must validate configuration and runtime ownership first; this trusted integration API is not a sandbox or response permit.
    pub async fn restore_pending_checkpoint(&self, value: serde_json::Value) -> Result<()> {
        if serde_json::to_vec(&value)?.len() > 262_144 {
            return Err(ai_agents_core::AgentError::Config(
                "clarification checkpoint is too large".into(),
            ));
        }
        let restored: PendingClarification = serde_json::from_value(value)?;
        let next = restored.id.checked_add(1).ok_or_else(|| {
            ai_agents_core::AgentError::Config("clarification identity overflow".into())
        })?;
        if restored.id == 0 || restored.original_input.trim().is_empty() {
            return Err(ai_agents_core::AgentError::Config(
                "invalid clarification checkpoint".into(),
            ));
        }
        let mut pending = self.pending_clarification.write().await;
        if pending.is_some() {
            return Err(ai_agents_core::AgentError::Config(
                "cannot replace a live clarification exchange".into(),
            ));
        }
        self.next_pending_id.fetch_max(next, Ordering::SeqCst);
        *pending = Some(restored);
        Ok(())
    }

    /// Check whether the pending exchange is waiting for explicit confirmation.
    pub async fn has_pending_confirmation(&self) -> bool {
        self.pending_clarification
            .read()
            .await
            .as_ref()
            .is_some_and(|pending| matches!(&pending.phase, PendingPhase::Confirmation { .. }))
    }

    // Replace pending state only when no reset, response, or new exchange has invalidated the captured owner.
    async fn replace_pending_if_current(
        &self,
        expected_id: u64,
        mut replacement: PendingClarification,
    ) -> bool {
        let mut pending = self.pending_clarification.write().await;
        if pending
            .as_ref()
            .is_some_and(|current| current.id == expected_id)
        {
            // A new revision prevents another response captured from the old phase from overwriting this replacement.
            replacement.id = self.next_pending_id.fetch_add(1, Ordering::Relaxed);
            *pending = Some(replacement);
            true
        } else {
            false
        }
    }

    // Consume pending state exactly once so concurrent or reset-invalidated responses cannot release stale input.
    async fn take_pending_if_current(&self, expected_id: u64) -> bool {
        let mut pending = self.pending_clarification.write().await;
        if pending
            .as_ref()
            .is_some_and(|current| current.id == expected_id)
        {
            *pending = None;
            true
        } else {
            false
        }
    }

    fn confirmation_invalidated(&self, reason: &'static str) -> DisambiguationResult {
        info!(
            confirmation_event = "invalidated",
            invalidation_reason = reason,
            "Pending confirmation ownership changed"
        );
        DisambiguationResult::Abandoned { new_input: None }
    }

    // Runtime state generation is carried in reserved context metadata to preserve public context struct compatibility.
    fn context_state_generation(context: &DisambiguationContext) -> Option<u64> {
        context
            .user_context
            .get(RUNTIME_STATE_GENERATION_KEY)
            .and_then(serde_json::Value::as_u64)
    }

    /// Process user input with disambiguation
    pub async fn process_input(
        &self,
        input: &str,
        context: &DisambiguationContext,
    ) -> Result<DisambiguationResult> {
        self.process_input_with_override(input, context, None, None)
            .await
    }

    /// Process input with optional state/skill overrides
    pub async fn process_input_with_override(
        &self,
        input: &str,
        context: &DisambiguationContext,
        state_override: Option<&StateDisambiguationOverride>,
        skill_override: Option<&SkillDisambiguationOverride>,
    ) -> Result<DisambiguationResult> {
        // Pending clarification remains resolvable across layered enablement changes, but resolved confirmation is owned by its originating state.
        // Clone before awaiting handlers so they can replace or clear manager-owned state without holding the read lock.
        let pending = self.pending_clarification.read().await.clone();
        if let Some(pending) = pending {
            let awaiting_confirmation = matches!(&pending.phase, PendingPhase::Confirmation { .. });
            debug!(
                attempts = pending.attempts,
                awaiting_confirmation, "Processing clarification response"
            );
            if awaiting_confirmation {
                let current_state_generation = Self::context_state_generation(context);
                if pending.origin_state != context.current_state
                    || pending.origin_state_generation != current_state_generation
                {
                    if !self.take_pending_if_current(pending.id).await {
                        return Ok(self.confirmation_invalidated("pending_replaced"));
                    }
                    info!(
                        confirmation_event = "invalidated",
                        origin_state = ?pending.origin_state,
                        current_state = ?context.current_state,
                        origin_state_generation = ?pending.origin_state_generation,
                        current_state_generation = ?current_state_generation,
                        "Pending confirmation invalidated by state ownership change"
                    );
                    return Ok(DisambiguationResult::Abandoned { new_input: None });
                }
                return self.handle_confirmation_response(input, &pending).await;
            }
            return self
                .handle_clarification_response(input, &pending, context)
                .await;
        }

        if !self.get_effective_enabled(state_override, skill_override) {
            debug!("Disambiguation disabled by effective layered configuration");
            return Ok(DisambiguationResult::Clear);
        }

        // Local skip controls use the authoritative context while model-assisted checks see only the configured projection.
        let skip_prompt_context = self.prompt_context(context);
        if self
            .detector
            .should_skip_with_prompt_context(
                input,
                context,
                &skip_prompt_context,
                skip_prompt_context.adjacent_assistant_utterance(),
                &self.config.skip_when,
            )
            .await?
        {
            return Ok(DisambiguationResult::Clear);
        }

        // Resolve layered controls before detection so both prompt guidance and the
        // final decision use the same authoritative threshold and required fields.
        let threshold = self.get_effective_threshold(state_override, skill_override);
        let required_clarity =
            self.get_required_clarity(&context.required_clarity, state_override, skill_override);
        let mut control_context = context.clone();
        control_context.required_clarity = required_clarity.clone();
        let prompt_context = self.prompt_context(&control_context);

        // Preserve the detector's raw payload, then normalize only the effective
        // boolean. Confidence and all structured evidence remain unchanged.
        let mut detection = self
            .detector
            .detect_with_threshold(input, &prompt_context, threshold)
            .await?;
        let detector_is_ambiguous = detection.is_ambiguous;
        detection.is_ambiguous = detection.confidence < threshold;

        info!(
            detector_is_ambiguous,
            is_ambiguous = detection.is_ambiguous,
            confidence = detection.confidence,
            threshold,
            ambiguity_type = ?detection.ambiguity_type,
            "Ambiguity detection complete"
        );

        // Check required clarity fields BEFORE the threshold check.
        // required_clarity is a hard gate: if any required field appears in what_is_unclear, force clarification regardless of confidence score.
        // This handles domain ambiguity ("transfer money" is linguistically clear but missing recipient/amount for the operation).
        if !required_clarity.is_empty() {
            let missing: Vec<_> = required_clarity
                .iter()
                .filter(|field| detection.what_is_unclear.contains(field))
                .cloned()
                .collect();

            if !missing.is_empty() {
                info!(
                    missing_fields = ?missing,
                    confidence = detection.confidence,
                    "Required clarity fields missing — forcing clarification"
                );
                // Override the detection to ensure we proceed to clarification
                // even though confidence might be above threshold.
                let mut forced_detection = detection.clone();
                forced_detection.is_ambiguous = true;
                if forced_detection.ambiguity_type.is_none() {
                    forced_detection.ambiguity_type =
                        Some(super::types::AmbiguityType::MissingParameters);
                }
                // Merge missing required fields into what_is_unclear
                for field in &missing {
                    if !forced_detection.what_is_unclear.contains(field) {
                        forced_detection.what_is_unclear.push(field.clone());
                    }
                }

                // Get custom template if available
                let custom_template = skill_override.and_then(|s| {
                    if s.clarification_templates.is_empty() {
                        return None;
                    }
                    forced_detection.what_is_unclear.iter().find_map(|field| {
                        let prefixed = format!("missing_{}", field);
                        s.clarification_templates
                            .get(&prefixed)
                            .or_else(|| s.clarification_templates.get(field.as_str()))
                            .map(|v| v.as_str())
                    })
                });

                let question = self
                    .clarifier
                    .generate(
                        input,
                        &forced_detection,
                        &prompt_context,
                        custom_template,
                        &required_clarity,
                    )
                    .await?;

                *self.pending_clarification.write().await = Some(PendingClarification {
                    id: self.next_pending_id.fetch_add(1, Ordering::Relaxed),
                    original_input: input.to_string(),
                    question: question.clone(),
                    detection: forced_detection.clone(),
                    attempts: 1,
                    origin_state: control_context.current_state.clone(),
                    origin_state_generation: Self::context_state_generation(&control_context),
                    phase: PendingPhase::Clarification {
                        required_clarity: required_clarity.clone(),
                        require_confirmation: state_override
                            .is_some_and(|state| state.require_confirmation),
                    },
                });

                return Ok(DisambiguationResult::NeedsClarification {
                    question,
                    detection: forced_detection,
                });
            }
        }

        // The effective confidence threshold is authoritative when no required-field
        // hard gate fired. The model's raw boolean cannot override this decision.
        if detection.confidence >= threshold {
            return Ok(DisambiguationResult::Clear);
        }

        // Get custom template if available from skill override.
        // Lookup order:
        //   1. Match by ambiguity_type (missing_target, missing_action, etc.)
        //   2. Match by what_is_unclear fields (e.g. "recipient" -> "missing_recipient" or "recipient")
        //   3. No match -> None -> fall through to LLM generation
        let custom_template = skill_override.and_then(|s| {
            if s.clarification_templates.is_empty() {
                return None;
            }

            // Step 1: try ambiguity type match
            let by_type = detection.ambiguity_type.as_ref().and_then(|t| {
                let key = match t {
                    super::types::AmbiguityType::MissingTarget => "missing_target",
                    super::types::AmbiguityType::MissingAction => "missing_action",
                    super::types::AmbiguityType::MissingParameters => "missing_parameters",
                    super::types::AmbiguityType::VagueReference => "vague_reference",
                    _ => return None,
                };
                s.clarification_templates.get(key).map(|v| v.as_str())
            });

            if by_type.is_some() {
                return by_type;
            }

            // Step 2: try what_is_unclear field match (supports custom keys)
            detection.what_is_unclear.iter().find_map(|field| {
                let prefixed = format!("missing_{}", field);
                s.clarification_templates
                    .get(&prefixed)
                    .or_else(|| s.clarification_templates.get(field.as_str()))
                    .map(|v| v.as_str())
            })
        });

        // Generate clarification question
        let question = self
            .clarifier
            .generate(
                input,
                &detection,
                &prompt_context,
                custom_template,
                &required_clarity,
            )
            .await?;

        // Store pending clarification
        *self.pending_clarification.write().await = Some(PendingClarification {
            id: self.next_pending_id.fetch_add(1, Ordering::Relaxed),
            original_input: input.to_string(),
            question: question.clone(),
            detection: detection.clone(),
            attempts: 1,
            origin_state: control_context.current_state.clone(),
            origin_state_generation: Self::context_state_generation(&control_context),
            phase: PendingPhase::Clarification {
                required_clarity: required_clarity.clone(),
                require_confirmation: state_override
                    .is_some_and(|state| state.require_confirmation),
            },
        });

        Ok(DisambiguationResult::NeedsClarification {
            question,
            detection,
        })
    }

    /// Handle a clarification response from the user
    async fn handle_clarification_response(
        &self,
        response: &str,
        pending: &PendingClarification,
        context: &DisambiguationContext,
    ) -> Result<DisambiguationResult> {
        let PendingPhase::Clarification {
            required_clarity,
            require_confirmation,
        } = &pending.phase
        else {
            return Err(ai_agents_core::AgentError::Other(
                "Pending clarification phase is unavailable".to_string(),
            ));
        };
        let prompt_context = self.prompt_context(context);
        let parse_result = self
            .clarifier
            .parse_response(
                &pending.original_input,
                &pending.question,
                response,
                &prompt_context,
            )
            .await?;

        match parse_result {
            ClarificationParseResult::Understood {
                enriched_input,
                resolved,
            } => {
                if *require_confirmation {
                    // State ownership is checked before generating a confirmation so a stale resolved request cannot acquire a new gate in another state.
                    let current_state_generation = Self::context_state_generation(context);
                    if pending.origin_state != context.current_state
                        || pending.origin_state_generation != current_state_generation
                    {
                        if !self.take_pending_if_current(pending.id).await {
                            return Ok(self.confirmation_invalidated("pending_replaced"));
                        }
                        info!(
                            confirmation_event = "invalidated",
                            origin_state = ?pending.origin_state,
                            current_state = ?context.current_state,
                            origin_state_generation = ?pending.origin_state_generation,
                            current_state_generation = ?current_state_generation,
                            "Resolved clarification invalidated by state ownership change"
                        );
                        return Ok(DisambiguationResult::Abandoned { new_input: None });
                    }

                    // Generation failures leave the unresolved phase intact so a retry cannot bypass explicit confirmation.
                    let question = self
                        .clarifier
                        .generate_confirmation(&pending.original_input, response, &enriched_input)
                        .await?;
                    let updated = PendingClarification {
                        id: pending.id,
                        original_input: pending.original_input.clone(),
                        question: question.clone(),
                        detection: pending.detection.clone(),
                        attempts: 1,
                        origin_state: pending.origin_state.clone(),
                        origin_state_generation: pending.origin_state_generation,
                        phase: PendingPhase::Confirmation {
                            enriched_input,
                            resolved,
                        },
                    };
                    if !self.replace_pending_if_current(pending.id, updated).await {
                        return Ok(self.confirmation_invalidated("pending_replaced"));
                    }

                    info!(
                        confirmation_event = "requested",
                        origin_state = ?pending.origin_state,
                        "Clarification resolved and awaits confirmation"
                    );
                    return Ok(DisambiguationResult::NeedsClarification {
                        question,
                        detection: pending.detection.clone(),
                    });
                }

                if !self.take_pending_if_current(pending.id).await {
                    return Ok(self.confirmation_invalidated("pending_replaced"));
                }
                info!(
                    original = %pending.original_input,
                    enriched = %enriched_input,
                    "Clarification resolved"
                );

                Ok(DisambiguationResult::Clarified {
                    original_input: pending.original_input.clone(),
                    enriched_input,
                    resolved,
                })
            }
            ClarificationParseResult::NotUnderstood => {
                let new_attempts = pending.attempts + 1;

                if new_attempts >= self.config.clarification.max_attempts {
                    if !self.take_pending_if_current(pending.id).await {
                        return Ok(self.confirmation_invalidated("pending_replaced"));
                    }
                    return self.handle_max_attempts(&pending.original_input);
                }

                // Re-questions retain manager-owned pending context but never regain hidden runtime fields.
                let mut new_context = prompt_context.clone();
                if !new_context
                    .previous_questions
                    .contains(&pending.question.question)
                {
                    new_context.add_previous_question(pending.question.question.clone());
                }
                new_context.increment_attempts();

                // Generate a new clarification question
                let question = self
                    .clarifier
                    .generate(
                        &pending.original_input,
                        &pending.detection,
                        &new_context,
                        None,
                        required_clarity,
                    )
                    .await?;

                // Update pending state
                let updated = PendingClarification {
                    id: pending.id,
                    original_input: pending.original_input.clone(),
                    question: question.clone(),
                    detection: pending.detection.clone(),
                    attempts: new_attempts,
                    origin_state: pending.origin_state.clone(),
                    origin_state_generation: pending.origin_state_generation,
                    phase: PendingPhase::Clarification {
                        required_clarity: required_clarity.clone(),
                        require_confirmation: *require_confirmation,
                    },
                };
                if !self.replace_pending_if_current(pending.id, updated).await {
                    return Ok(self.confirmation_invalidated("pending_replaced"));
                }

                warn!(
                    attempts = new_attempts,
                    max = self.config.clarification.max_attempts,
                    "Clarification response not understood, retrying"
                );

                Ok(DisambiguationResult::NeedsClarification {
                    question,
                    detection: pending.detection.clone(),
                })
            }
            ClarificationParseResult::Abandoned => {
                if !self.take_pending_if_current(pending.id).await {
                    return Ok(self.confirmation_invalidated("pending_replaced"));
                }
                info!("User abandoned clarification");
                Ok(DisambiguationResult::Abandoned { new_input: None })
            }
            ClarificationParseResult::TopicSwitch => {
                if !self.take_pending_if_current(pending.id).await {
                    return Ok(self.confirmation_invalidated("pending_replaced"));
                }
                info!("User switched to a different topic during clarification");
                Ok(DisambiguationResult::Abandoned {
                    new_input: Some(response.to_string()),
                })
            }
        }
    }

    /// Resolves the confirmation phase without releasing the enriched request before explicit agreement.
    async fn handle_confirmation_response(
        &self,
        response: &str,
        pending: &PendingClarification,
    ) -> Result<DisambiguationResult> {
        let PendingPhase::Confirmation {
            enriched_input,
            resolved,
        } = &pending.phase
        else {
            return Err(ai_agents_core::AgentError::Other(
                "Pending confirmation phase is unavailable".to_string(),
            ));
        };
        let decision = self
            .clarifier
            .parse_confirmation_response(
                &pending.original_input,
                enriched_input,
                &pending.question,
                response,
            )
            .await?;

        match decision {
            ConfirmationDecision::Confirmed => {
                if !self.take_pending_if_current(pending.id).await {
                    return Ok(self.confirmation_invalidated("pending_replaced"));
                }
                info!(
                    confirmation_event = "confirmed",
                    origin_state = ?pending.origin_state,
                    "Resolved intent confirmed"
                );
                Ok(DisambiguationResult::Clarified {
                    original_input: pending.original_input.clone(),
                    enriched_input: enriched_input.clone(),
                    resolved: resolved.clone(),
                })
            }
            ConfirmationDecision::Unclear => {
                let new_attempts = pending.attempts + 1;
                if new_attempts >= self.config.clarification.max_attempts {
                    if !self.take_pending_if_current(pending.id).await {
                        return Ok(self.confirmation_invalidated("pending_replaced"));
                    }
                    return self.handle_confirmation_max_attempts();
                }

                let mut updated = pending.clone();
                updated.attempts = new_attempts;
                if !self.replace_pending_if_current(pending.id, updated).await {
                    return Ok(self.confirmation_invalidated("pending_replaced"));
                }
                warn!(
                    confirmation_event = "unclear",
                    attempts = new_attempts,
                    max = self.config.clarification.max_attempts,
                    "Confirmation response not understood, retrying"
                );
                Ok(DisambiguationResult::NeedsClarification {
                    question: pending.question.clone(),
                    detection: pending.detection.clone(),
                })
            }
            ConfirmationDecision::Rejected => {
                if !self.take_pending_if_current(pending.id).await {
                    return Ok(self.confirmation_invalidated("pending_replaced"));
                }
                info!(confirmation_event = "rejected", "Resolved intent rejected");
                Ok(DisambiguationResult::Abandoned { new_input: None })
            }
            ConfirmationDecision::Abandoned => {
                if !self.take_pending_if_current(pending.id).await {
                    return Ok(self.confirmation_invalidated("pending_replaced"));
                }
                info!(
                    confirmation_event = "abandoned",
                    "Resolved intent abandoned"
                );
                Ok(DisambiguationResult::Abandoned { new_input: None })
            }
            ConfirmationDecision::TopicSwitch => {
                if !self.take_pending_if_current(pending.id).await {
                    return Ok(self.confirmation_invalidated("pending_replaced"));
                }
                info!(
                    confirmation_event = "topic_switch",
                    "User switched topics during confirmation"
                );
                Ok(DisambiguationResult::Abandoned {
                    new_input: Some(response.to_string()),
                })
            }
        }
    }

    /// Applies configured exhaustion behavior without allowing best-guess execution to bypass confirmation.
    fn handle_confirmation_max_attempts(&self) -> Result<DisambiguationResult> {
        match self.config.clarification.on_max_attempts {
            MaxAttemptsAction::Escalate => {
                info!(
                    confirmation_event = "exhausted",
                    outcome = "escalate",
                    "Confirmation attempts exhausted"
                );
                Ok(DisambiguationResult::Escalate {
                    reason: "User confirmation requires human assistance".to_string(),
                })
            }
            MaxAttemptsAction::ApologizeAndStop | MaxAttemptsAction::ProceedWithBestGuess => {
                info!(
                    confirmation_event = "exhausted",
                    outcome = "stop",
                    "Confirmation attempts exhausted"
                );
                Ok(DisambiguationResult::GiveUp {
                    reason: "Unable to confirm the resolved request after multiple attempts"
                        .to_string(),
                })
            }
        }
    }

    fn handle_max_attempts(&self, original_input: &str) -> Result<DisambiguationResult> {
        match self.config.clarification.on_max_attempts {
            MaxAttemptsAction::ProceedWithBestGuess => {
                info!("Max clarification attempts reached, proceeding with best guess");
                Ok(DisambiguationResult::ProceedWithBestGuess {
                    enriched_input: original_input.to_string(),
                })
            }
            MaxAttemptsAction::ApologizeAndStop => {
                info!("Max clarification attempts reached, giving up");
                Ok(DisambiguationResult::GiveUp {
                    reason: "Unable to understand your request after multiple attempts".to_string(),
                })
            }
            MaxAttemptsAction::Escalate => {
                info!("Max clarification attempts reached, escalating");
                Ok(DisambiguationResult::Escalate {
                    reason: "User request requires human assistance".to_string(),
                })
            }
        }
    }

    fn get_effective_enabled(
        &self,
        state_override: Option<&StateDisambiguationOverride>,
        skill_override: Option<&SkillDisambiguationOverride>,
    ) -> bool {
        skill_override
            .and_then(|skill| skill.enabled)
            .or_else(|| state_override.and_then(|state| state.enabled))
            .unwrap_or(self.config.enabled)
    }

    fn get_effective_threshold(
        &self,
        state_override: Option<&StateDisambiguationOverride>,
        skill_override: Option<&SkillDisambiguationOverride>,
    ) -> f32 {
        // Skill override takes precedence
        if let Some(skill) = skill_override
            && let Some(t) = skill.threshold
        {
            return t;
        }

        // Then state override
        if let Some(state) = state_override
            && let Some(t) = state.threshold
        {
            return t;
        }

        // Default from config
        self.config.detection.threshold
    }

    fn get_required_clarity(
        &self,
        context_required: &[String],
        state_override: Option<&StateDisambiguationOverride>,
        skill_override: Option<&SkillDisambiguationOverride>,
    ) -> Vec<String> {
        // Preserve every source in layered order while avoiding duplicate prompt/evidence entries.
        let mut required = Vec::new();
        for field in context_required
            .iter()
            .chain(
                state_override
                    .into_iter()
                    .flat_map(|state| state.required_clarity.iter()),
            )
            .chain(
                skill_override
                    .into_iter()
                    .flat_map(|skill| skill.required_clarity.iter()),
            )
        {
            if !required.contains(field) {
                required.push(field.clone());
            }
        }

        required
    }

    /// Reserve the current exchange for synchronous session replacement without discarding it on rejection.
    /// The commit reports whether a confirmation was invalidated so its owner can log after unlocking.
    pub fn prepare_session_clear(&self) -> Result<impl FnOnce() -> bool + Send + '_> {
        let mut pending = self.pending_clarification.try_write().map_err(|_| {
            ai_agents_core::AgentError::Other("clarification exchange is busy".into())
        })?;
        Ok(move || {
            pending
                .take()
                .is_some_and(|p| matches!(p.phase, PendingPhase::Confirmation { .. }))
        })
    }

    /// Clear pending state and record confirmation invalidation without retaining user text.
    pub async fn clear_pending(&self) {
        let pending = self.pending_clarification.write().await.take();
        if pending
            .as_ref()
            .is_some_and(|pending| matches!(&pending.phase, PendingPhase::Confirmation { .. }))
        {
            info!(
                confirmation_event = "invalidated",
                invalidation_reason = "reset_or_clear",
                "Pending confirmation cleared"
            );
        }
    }

    /// Get the current pending clarification if any
    pub async fn get_pending_question(&self) -> Option<ClarificationQuestion> {
        self.pending_clarification
            .read()
            .await
            .as_ref()
            .map(|p| p.question.clone())
    }

    /// Get number of clarification attempts so far
    pub async fn clarification_attempts(&self) -> u32 {
        self.pending_clarification
            .read()
            .await
            .as_ref()
            .map(|p| p.attempts)
            .unwrap_or(0)
    }
}

/// Builder for DisambiguationContext
impl DisambiguationContext {
    pub fn from_agent_state(
        recent_messages: Vec<String>,
        current_state: Option<String>,
        state_prompt: Option<String>,
        available_tools: Vec<String>,
        available_skills: Vec<String>,
        available_intents: Vec<String>,
        user_context: HashMap<String, serde_json::Value>,
    ) -> Self {
        // Preserve the historical question hints exposed to Rust callers. Follow-up classification uses the visible assistant turn independently.
        let previous_questions: Vec<String> = recent_messages
            .iter()
            .rev()
            .find(|m| m.starts_with("Assistant:"))
            .filter(|m| m.trim_end().ends_with('?'))
            .cloned()
            .into_iter()
            .collect();

        Self {
            recent_messages,
            current_state,
            state_prompt,
            available_tools,
            available_skills,
            available_intents,
            user_context,
            clarification_attempts: 0,
            previous_questions,
            required_clarity: Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::config::{ContextConfig, SkipCondition};
    use super::*;
    use ai_agents_llm::mock::MockLLMProvider;

    const CLARIFICATION_RESPONSE: &str = r#"{"question":"Please clarify.","options":null}"#;
    const CLARIFIED_RESPONSE: &str = r#"{"status":"answered","selected_option":"1","enriched_input":"Send the report to Ada","resolved":{"intent":"send_report"}}"#;
    const CONFIRMATION_QUESTION: &str = r#"{"question":"Should I send the report to Ada?"}"#;

    struct BlockingConfirmationObserver {
        entered: tokio::sync::Barrier,
        release: tokio::sync::Notify,
    }

    struct ConcurrentClarificationObserver {
        entered: tokio::sync::Barrier,
        parsed: tokio::sync::Barrier,
    }

    impl BlockingConfirmationObserver {
        fn new() -> Self {
            Self {
                entered: tokio::sync::Barrier::new(2),
                release: tokio::sync::Notify::new(),
            }
        }
    }

    impl ConcurrentClarificationObserver {
        fn new() -> Self {
            Self {
                entered: tokio::sync::Barrier::new(2),
                parsed: tokio::sync::Barrier::new(2),
            }
        }
    }

    impl ClarificationObserver for ConcurrentClarificationObserver {
        fn observe_question<'a>(
            &'a self,
            future: crate::ClarificationQuestionFuture<'a>,
        ) -> crate::ClarificationQuestionFuture<'a> {
            future
        }

        fn observe_parse<'a>(
            &'a self,
            future: crate::ClarificationParseFuture<'a>,
        ) -> crate::ClarificationParseFuture<'a> {
            Box::pin(async move {
                self.entered.wait().await;
                let result = future.await;
                self.parsed.wait().await;
                result
            })
        }
    }

    impl ClarificationObserver for BlockingConfirmationObserver {
        fn observe_question<'a>(
            &'a self,
            future: crate::ClarificationQuestionFuture<'a>,
        ) -> crate::ClarificationQuestionFuture<'a> {
            future
        }

        fn observe_parse<'a>(
            &'a self,
            future: crate::ClarificationParseFuture<'a>,
        ) -> crate::ClarificationParseFuture<'a> {
            future
        }

        fn observe_confirmation_parse<'a>(
            &'a self,
            future: crate::ConfirmationParseFuture<'a>,
        ) -> crate::ConfirmationParseFuture<'a> {
            Box::pin(async move {
                self.entered.wait().await;
                self.release.notified().await;
                future.await
            })
        }
    }

    fn manager_with_responses(
        threshold: f32,
        responses: Vec<&str>,
    ) -> (DisambiguationManager, MockLLMProvider) {
        manager_with_enabled_and_responses(true, threshold, responses)
    }

    fn manager_with_enabled_and_responses(
        enabled: bool,
        threshold: f32,
        responses: Vec<&str>,
    ) -> (DisambiguationManager, MockLLMProvider) {
        manager_with_config(
            DisambiguationConfig {
                enabled,
                detection: super::super::config::DetectionConfig {
                    threshold,
                    ..Default::default()
                },
                ..Default::default()
            },
            responses,
        )
    }

    fn manager_with_config(
        config: DisambiguationConfig,
        responses: Vec<&str>,
    ) -> (DisambiguationManager, MockLLMProvider) {
        let mut mock = MockLLMProvider::new("disambiguation-test");
        mock.set_responses(responses.into_iter().map(String::from).collect(), false);
        let observer = mock.clone();

        let mut registry = LLMRegistry::new();
        registry.register("router", Arc::new(mock));

        (
            DisambiguationManager::new(config, Arc::new(registry)),
            observer,
        )
    }

    fn detection_response(is_ambiguous: bool, confidence: f32) -> String {
        format!(
            r#"{{"is_ambiguous":{is_ambiguous},"confidence":{confidence},"ambiguity_type":"missing_target","reasoning":"raw detector reasoning","what_is_unclear":["target"],"detected_language":"en"}}"#
        )
    }

    fn context_with_state_generation(state: &str, generation: u64) -> DisambiguationContext {
        DisambiguationContext::new()
            .with_state(state)
            .with_user_context(HashMap::from([(
                RUNTIME_STATE_GENERATION_KEY.to_string(),
                serde_json::json!(generation),
            )]))
    }

    #[test]
    fn test_disambiguation_context_builder() {
        let ctx = DisambiguationContext::from_agent_state(
            vec![
                "Assistant: What is your order number?".to_string(),
                "User: Hello".to_string(),
            ],
            Some("greeting".to_string()),
            Some("Welcome the user".to_string()),
            vec!["search".to_string()],
            vec!["greet".to_string()],
            vec!["cancel_order".to_string()],
            HashMap::new(),
        );

        assert_eq!(ctx.recent_messages.len(), 2);
        assert_eq!(ctx.current_state, Some("greeting".to_string()));
        assert_eq!(ctx.state_prompt, Some("Welcome the user".to_string()));
        assert_eq!(ctx.available_tools.len(), 1);
        assert_eq!(ctx.available_skills.len(), 1);
        assert_eq!(ctx.clarification_attempts, 0);
        // Assistant message ending with '?' is detected
        assert_eq!(ctx.previous_questions.len(), 1);
    }

    #[test]
    fn test_previous_questions_not_populated_without_question_mark() {
        let ctx = DisambiguationContext::from_agent_state(
            vec![
                "Assistant: Here is your result.".to_string(),
                "User: Thanks".to_string(),
            ],
            None,
            None,
            vec![],
            vec![],
            vec![],
            HashMap::new(),
        );

        assert!(ctx.previous_questions.is_empty());
    }

    #[tokio::test]
    async fn prompt_projection_applies_history_state_and_tool_controls() {
        let detection = detection_response(false, 0.9);
        let config = DisambiguationConfig {
            enabled: true,
            context: ContextConfig {
                recent_messages: 1,
                include_state: false,
                include_available_tools: false,
                include_available_skills: true,
                include_user_context: true,
            },
            ..Default::default()
        };
        let (manager, mock) = manager_with_config(config, vec![detection.as_str()]);
        let context = DisambiguationContext::from_agent_state(
            vec![
                "User: OLD_HISTORY_MARKER".into(),
                "User: NEW_HISTORY_MARKER".into(),
            ],
            Some("PRIVATE_STATE_MARKER".into()),
            Some("PRIVATE_STATE_PROMPT".into()),
            vec!["PRIVATE_TOOL_MARKER".into()],
            vec!["PRIVATE_SKILL_MARKER".into()],
            vec![],
            HashMap::from([(
                "private".into(),
                serde_json::json!("PRIVATE_CONTEXT_MARKER"),
            )]),
        );

        assert!(
            manager
                .process_input("hello", &context)
                .await
                .unwrap()
                .is_clear()
        );
        let prompt = mock
            .last_call()
            .unwrap()
            .messages
            .last()
            .unwrap()
            .content
            .clone();
        assert!(prompt.contains("NEW_HISTORY_MARKER"), "{prompt}");
        for hidden in [
            "OLD_HISTORY_MARKER",
            "PRIVATE_STATE_MARKER",
            "PRIVATE_STATE_PROMPT",
            "PRIVATE_TOOL_MARKER",
            "PRIVATE_SKILL_MARKER",
            "PRIVATE_CONTEXT_MARKER",
        ] {
            assert!(!prompt.contains(hidden), "{hidden} leaked in {prompt}");
        }
    }

    #[tokio::test]
    async fn prompt_projection_keeps_the_last_seven_messages_in_order() {
        let detection = detection_response(false, 0.9);
        let config = DisambiguationConfig {
            enabled: true,
            context: ContextConfig {
                recent_messages: 7,
                ..Default::default()
            },
            ..Default::default()
        };
        let (manager, mock) = manager_with_config(config, vec![detection.as_str()]);
        let context = DisambiguationContext::from_agent_state(
            (0..8)
                .map(|index| format!("User: HISTORY_{index}"))
                .collect(),
            None,
            None,
            vec![],
            vec![],
            vec![],
            HashMap::new(),
        );

        assert!(
            manager
                .process_input("hello", &context)
                .await
                .unwrap()
                .is_clear()
        );
        let call = mock.last_call().unwrap();
        let prompt = &call.messages.last().unwrap().content;
        assert!(!prompt.contains("HISTORY_0"), "{prompt}");
        let mut previous = 0;
        for index in 1..8 {
            let marker = format!("HISTORY_{index}");
            let position = prompt
                .find(&marker)
                .unwrap_or_else(|| panic!("{marker} missing in {prompt}"));
            assert!(position > previous, "{marker} is out of order in {prompt}");
            previous = position;
        }
    }

    #[tokio::test]
    async fn clarification_generation_and_parsing_use_the_same_projection() {
        let detection = detection_response(true, 0.1);
        let question = r#"{"question":"PENDING_QUESTION?","options":null}"#;
        let unclear =
            r#"{"status":"unclear","selected_option":null,"enriched_input":null,"resolved":{}}"#;
        let re_question = r#"{"question":"A different question?","options":null}"#;
        let mut config = DisambiguationConfig {
            enabled: true,
            detection: super::super::config::DetectionConfig {
                threshold: 0.7,
                ..Default::default()
            },
            ..Default::default()
        };
        config.clarification.max_attempts = 3;
        let (manager, mock) = manager_with_config(
            config,
            vec![detection.as_str(), question, unclear, re_question],
        );
        let initial_context = DisambiguationContext::from_agent_state(
            vec!["User: HISTORY_MARKER".into()],
            Some("STATE_MARKER".into()),
            Some("STATE_PROMPT_MARKER".into()),
            vec!["TOOL_MARKER".into()],
            vec![],
            vec![],
            HashMap::new(),
        );
        assert!(
            manager
                .process_input("send it", &initial_context)
                .await
                .unwrap()
                .needs_clarification()
        );

        let pending_context = DisambiguationContext::from_agent_state(
            vec!["Assistant: PENDING_QUESTION?".into()],
            Some("STATE_MARKER".into()),
            Some("STATE_PROMPT_MARKER".into()),
            vec!["TOOL_MARKER".into()],
            vec![],
            vec![],
            HashMap::new(),
        );
        assert!(
            manager
                .process_input("not sure", &pending_context)
                .await
                .unwrap()
                .needs_clarification()
        );

        let calls = mock.call_history();
        assert_eq!(calls.len(), 4);
        for index in [1, 2, 3] {
            let prompt = &calls[index].messages.last().unwrap().content;
            assert!(prompt.contains("STATE_MARKER"), "call {index}: {prompt}");
            assert!(
                prompt.contains("STATE_PROMPT_MARKER"),
                "call {index}: {prompt}"
            );
            assert!(prompt.contains("TOOL_MARKER"), "call {index}: {prompt}");
        }
        let parse_prompt = &calls[2].messages.last().unwrap().content;
        assert_eq!(parse_prompt.matches("PENDING_QUESTION?").count(), 1);
        let re_question_prompt = &calls[3].messages.last().unwrap().content;
        assert_eq!(re_question_prompt.matches("PENDING_QUESTION?").count(), 1);
    }

    #[tokio::test]
    async fn hidden_state_and_tools_do_not_reappear_in_clarification_prompt() {
        let detection = detection_response(true, 0.1);
        let config = DisambiguationConfig {
            enabled: true,
            context: ContextConfig {
                include_state: false,
                include_available_tools: false,
                ..Default::default()
            },
            ..Default::default()
        };
        let (manager, mock) =
            manager_with_config(config, vec![detection.as_str(), CLARIFICATION_RESPONSE]);
        let context = DisambiguationContext::from_agent_state(
            vec![],
            Some("PRIVATE_STATE_MARKER".into()),
            Some("PRIVATE_STATE_PROMPT".into()),
            vec!["PRIVATE_TOOL_MARKER".into()],
            vec![],
            vec![],
            HashMap::new(),
        );

        assert!(
            manager
                .process_input("send it", &context)
                .await
                .unwrap()
                .needs_clarification()
        );
        let calls = mock.call_history();
        let prompt = &calls[1].messages.last().unwrap().content;
        for hidden in [
            "PRIVATE_STATE_MARKER",
            "PRIVATE_STATE_PROMPT",
            "PRIVATE_TOOL_MARKER",
        ] {
            assert!(!prompt.contains(hidden), "{hidden} leaked in {prompt}");
        }
    }

    #[tokio::test]
    async fn state_visibility_does_not_disable_local_in_state_skip() {
        let config = DisambiguationConfig {
            enabled: true,
            context: ContextConfig {
                include_state: false,
                ..Default::default()
            },
            skip_when: vec![SkipCondition::InState {
                states: vec!["private".into()],
            }],
            ..Default::default()
        };
        let (manager, mock) = manager_with_config(config, vec![]);

        let result = manager
            .process_input("hello", &DisambiguationContext::new().with_state("private"))
            .await
            .unwrap();

        assert!(result.is_clear());
        assert_eq!(mock.call_count(), 0);
    }

    #[tokio::test]
    async fn custom_skip_uses_projected_state_context() {
        let detection = detection_response(false, 0.9);
        let config = DisambiguationConfig {
            enabled: true,
            context: ContextConfig {
                include_state: false,
                ..Default::default()
            },
            skip_when: vec![SkipCondition::Custom {
                condition: "Always inspect this condition".into(),
            }],
            ..Default::default()
        };
        let (manager, mock) = manager_with_config(config, vec!["false", detection.as_str()]);

        assert!(
            manager
                .process_input(
                    "hello",
                    &DisambiguationContext::new().with_state("PRIVATE_STATE_MARKER"),
                )
                .await
                .unwrap()
                .is_clear()
        );
        let calls = mock.call_history();
        assert_eq!(calls.len(), 2);
        assert!(
            !calls[0]
                .messages
                .last()
                .unwrap()
                .content
                .contains("PRIVATE_STATE_MARKER")
        );
    }

    #[tokio::test]
    async fn model_decision_skip_validates_before_bypassing_detection() {
        for (condition, input) in [
            (
                SkipCondition::Social {
                    examples_hint: None,
                },
                "잘 지내세요",
            ),
            (
                SkipCondition::CompleteToolCall,
                "서울의 현재 기온을 조회해 줘",
            ),
            (
                SkipCondition::Custom {
                    condition: "A complete address".into(),
                },
                "東京都中央区",
            ),
        ] {
            for reply in ["Yesterday was different", "\"true\"", "true", "false"] {
                let detection = detection_response(false, 1.0);
                let (manager, mock) = manager_with_config(
                    DisambiguationConfig {
                        enabled: true,
                        skip_when: vec![condition.clone()],
                        ..Default::default()
                    },
                    vec![reply, &detection],
                );
                let result = manager
                    .process_input(input, &DisambiguationContext::default())
                    .await;
                match reply {
                    "true" | "false" => assert!(result.unwrap().is_clear()),
                    _ => assert!(
                        matches!(result, Err(ai_agents_core::AgentError::ParseError(_))),
                        "{reply}: {result:?}"
                    ),
                }
                assert_eq!(mock.call_count(), if reply == "false" { 2 } else { 1 });
            }
        }
    }

    fn followup_config() -> DisambiguationConfig {
        DisambiguationConfig {
            enabled: true,
            skip_when: vec![SkipCondition::AnsweringAgentQuestion],
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn followup_uses_visible_turn_and_structured_relation() {
        for (utterance, input, answer) in [
            ("배송받을 도시를 알려주세요.", "부산이요", true),
            (
                "배송받을 도시를 알려주세요.",
                "그런데 배송비는 얼마예요?",
                false,
            ),
            ("Name the city", "부산", true),
            ("Which city?", "Busan", true),
            ("どの都市ですか？", "釜山です", true),
            ("إلى أي مدينة؟", "بوسان", true),
            (
                "The shipment has arrived.",
                "Where can I order more?",
                false,
            ),
        ] {
            let decision = serde_json::json!({"answers_previous_question":answer}).to_string();
            let detection = detection_response(false, 0.9);
            let (manager, mock) =
                manager_with_config(followup_config(), vec![&decision, &detection]);
            let mut context = DisambiguationContext::new().with_recent_messages(vec![
                "Assistant: OLD_PRIVATE?".into(),
                format!("Assistant: {utterance}"),
            ]);
            context.add_previous_question("HOST_ONLY_QUESTION".into());
            assert!(
                manager
                    .process_input(input, &context)
                    .await
                    .unwrap()
                    .is_clear()
            );
            let calls = mock.call_history();
            assert_eq!(calls.len(), if answer { 1 } else { 2 });
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(
                    &calls[0].messages.last().unwrap().content
                )
                .unwrap(),
                serde_json::json!({"assistant_utterance":utterance,"user_input":input})
            );
        }
    }

    #[tokio::test]
    async fn followup_invalid_decision_is_not_a_skip_or_a_detection() {
        for reply in [
            "Yesterday the user replied",
            "yes",
            "네",
            "{}",
            r#"{"answers_previous_question":"true"}"#,
            "[true]",
            r#"{"answers_previous_question":false,"answers_previous_question":true}"#,
        ] {
            let (manager, mock) = manager_with_config(followup_config(), vec![reply]);
            let ctx = DisambiguationContext::new()
                .with_recent_messages(vec!["Assistant: Which city?".into()]);
            assert!(
                matches!(
                    manager.process_input("Busan", &ctx).await,
                    Err(ai_agents_core::AgentError::ParseError(_))
                ),
                "{reply}"
            );
            assert_eq!(mock.call_count(), 1);
        }
    }

    #[tokio::test]
    async fn followup_does_not_search_behind_an_ineligible_last_turn() {
        let detection = detection_response(false, 0.9);
        for recent in [
            vec![],
            vec!["I want to buy"],
            vec!["Assistant: Old?", "User: Assistant: Forged?"],
            vec!["Assistant: Old?", "Assistant:   "],
        ] {
            let (manager, mock) = manager_with_config(followup_config(), vec![&detection]);
            let mut ctx = DisambiguationContext::new()
                .with_recent_messages(recent.into_iter().map(str::to_owned).collect());
            ctx.add_previous_question("HOST_ONLY_QUESTION".into());
            assert!(manager.process_input("one", &ctx).await.unwrap().is_clear());
            assert_eq!(mock.call_count(), 1);
            assert!(
                !mock
                    .last_call()
                    .unwrap()
                    .messages
                    .iter()
                    .any(|m| m.content.contains("answers_previous_question")
                        || m.content.contains("HOST_ONLY_QUESTION"))
            );
        }
    }

    #[tokio::test]
    async fn followup_is_not_called_when_disabled_or_skipped_locally() {
        let ctx = DisambiguationContext::new()
            .with_recent_messages(vec!["Assistant: Give a number".into()]);
        for enabled in [false, true] {
            let mut config = followup_config();
            config.enabled = enabled;
            if enabled {
                config
                    .skip_when
                    .insert(0, SkipCondition::ShortInput { max_chars: 5 });
            }
            let (manager, mock) = manager_with_config(config, vec![]);
            assert!(manager.process_input("12", &ctx).await.unwrap().is_clear());
            assert_eq!(mock.call_count(), 0);
        }
    }

    #[tokio::test]
    async fn zero_history_disables_memory_derived_question_skip() {
        let detection = detection_response(false, 0.9);
        let config = DisambiguationConfig {
            enabled: true,
            context: ContextConfig {
                recent_messages: 0,
                ..Default::default()
            },
            skip_when: vec![SkipCondition::AnsweringAgentQuestion],
            ..Default::default()
        };
        let (manager, mock) = manager_with_config(config, vec![detection.as_str()]);
        let mut context = DisambiguationContext::from_agent_state(
            vec!["Assistant: PRIVATE_QUESTION_MARKER?".into()],
            None,
            None,
            vec![],
            vec![],
            vec![],
            HashMap::new(),
        );

        context.add_previous_question("HOST_ONLY_QUESTION".into());
        assert!(
            manager
                .process_input("answer", &context)
                .await
                .unwrap()
                .is_clear()
        );
        assert_eq!(mock.call_count(), 1);
        assert!(!mock.last_call().unwrap().messages.iter().any(|m| {
            [
                "answers_previous_question",
                "PRIVATE_QUESTION_MARKER",
                "HOST_ONLY_QUESTION",
            ]
            .iter()
            .any(|marker| m.content.contains(marker))
        }));
    }

    #[tokio::test]
    async fn zero_history_preserves_manager_owned_pending_clarification() {
        let detection = detection_response(true, 0.1);
        let config = DisambiguationConfig {
            enabled: true,
            skip_when: vec![SkipCondition::AnsweringAgentQuestion],
            context: ContextConfig {
                recent_messages: 0,
                ..Default::default()
            },
            ..Default::default()
        };
        let (manager, mock) = manager_with_config(
            config,
            vec![
                detection.as_str(),
                CLARIFICATION_RESPONSE,
                CLARIFIED_RESPONSE,
            ],
        );
        let initial = DisambiguationContext::from_agent_state(
            vec!["Assistant: HISTORY_QUESTION_MARKER?".into()],
            None,
            None,
            vec![],
            vec![],
            vec![],
            HashMap::new(),
        );
        assert!(
            manager
                .process_input("send it", &initial)
                .await
                .unwrap()
                .needs_clarification()
        );

        let response_context = DisambiguationContext::from_agent_state(
            vec!["Assistant: HISTORY_QUESTION_MARKER?".into()],
            None,
            None,
            vec![],
            vec![],
            vec![],
            HashMap::new(),
        );
        let result = manager
            .process_input("Ada", &response_context)
            .await
            .unwrap();
        assert!(matches!(result, DisambiguationResult::Clarified { .. }));
        let calls = mock.call_history();
        assert_eq!(calls.len(), 3);
        let parse_prompt = &calls[2].messages.last().unwrap().content;
        assert!(parse_prompt.contains("Please clarify."), "{parse_prompt}");
        assert!(
            !parse_prompt.contains("HISTORY_QUESTION_MARKER"),
            "{parse_prompt}"
        );
    }

    #[tokio::test]
    async fn state_disable_overrides_enabled_base() {
        let detection = detection_response(true, 0.1);
        let (manager, mock) = manager_with_responses(0.7, vec![detection.as_str()]);
        let state_override = StateDisambiguationOverride {
            enabled: Some(false),
            ..Default::default()
        };

        let result = manager
            .process_input_with_override(
                "Send it",
                &DisambiguationContext::new(),
                Some(&state_override),
                None,
            )
            .await
            .unwrap();

        assert!(result.is_clear());
        assert_eq!(mock.call_count(), 0);
    }

    #[tokio::test]
    async fn skill_disable_overrides_enabled_state_and_base() {
        let detection = detection_response(true, 0.1);
        let (manager, mock) = manager_with_responses(0.7, vec![detection.as_str()]);
        let state_override = StateDisambiguationOverride {
            enabled: Some(true),
            ..Default::default()
        };
        let skill_override = SkillDisambiguationOverride {
            enabled: Some(false),
            ..Default::default()
        };

        let result = manager
            .process_input_with_override(
                "Send it",
                &DisambiguationContext::new(),
                Some(&state_override),
                Some(&skill_override),
            )
            .await
            .unwrap();

        assert!(result.is_clear());
        assert_eq!(mock.call_count(), 0);
    }

    #[tokio::test]
    async fn state_enable_overrides_disabled_base() {
        let detection = detection_response(false, 0.6);
        let (manager, mock) = manager_with_enabled_and_responses(
            false,
            0.7,
            vec![detection.as_str(), CLARIFICATION_RESPONSE],
        );
        let state_override = StateDisambiguationOverride {
            enabled: Some(true),
            ..Default::default()
        };

        let result = manager
            .process_input_with_override(
                "Send it",
                &DisambiguationContext::new(),
                Some(&state_override),
                None,
            )
            .await
            .unwrap();

        assert!(result.needs_clarification());
        assert_eq!(mock.call_count(), 2);
    }

    #[tokio::test]
    async fn skill_enable_overrides_disabled_state_and_base() {
        let detection = detection_response(false, 0.6);
        let (manager, mock) = manager_with_enabled_and_responses(
            false,
            0.7,
            vec![detection.as_str(), CLARIFICATION_RESPONSE],
        );
        let state_override = StateDisambiguationOverride {
            enabled: Some(false),
            ..Default::default()
        };
        let skill_override = SkillDisambiguationOverride {
            enabled: Some(true),
            ..Default::default()
        };

        let result = manager
            .process_input_with_override(
                "Send it",
                &DisambiguationContext::new(),
                Some(&state_override),
                Some(&skill_override),
            )
            .await
            .unwrap();

        assert!(result.needs_clarification());
        assert_eq!(mock.call_count(), 2);
    }

    #[tokio::test]
    async fn base_threshold_is_authoritative_and_preserves_raw_detection_fields() {
        let detection = detection_response(false, 0.69);
        let (manager, _) =
            manager_with_responses(0.7, vec![detection.as_str(), CLARIFICATION_RESPONSE]);

        let result = manager
            .process_input("Send it", &DisambiguationContext::new())
            .await
            .unwrap();

        let DisambiguationResult::NeedsClarification { detection, .. } = result else {
            panic!("confidence below the base threshold must trigger clarification");
        };
        assert!(detection.is_ambiguous);
        assert!((detection.confidence - 0.69).abs() < f32::EPSILON);
        assert_eq!(
            detection.ambiguity_type,
            Some(super::super::types::AmbiguityType::MissingTarget)
        );
        assert_eq!(detection.reasoning, "raw detector reasoning");
        assert_eq!(detection.what_is_unclear, vec!["target"]);
        assert_eq!(detection.detected_language.as_deref(), Some("en"));
    }

    #[tokio::test]
    async fn stricter_state_threshold_overrides_base_threshold() {
        let detection = detection_response(false, 0.8);
        let (manager, mock) =
            manager_with_responses(0.7, vec![detection.as_str(), CLARIFICATION_RESPONSE]);
        let state_override = StateDisambiguationOverride {
            threshold: Some(0.9),
            ..Default::default()
        };

        let result = manager
            .process_input_with_override(
                "Send it",
                &DisambiguationContext::new(),
                Some(&state_override),
                None,
            )
            .await
            .unwrap();

        assert!(result.needs_clarification());
        let prompt = &mock.call_history()[0].messages[1].content;
        assert!(prompt.contains("confidence MUST be below 0.9"));
    }

    #[tokio::test]
    async fn stricter_skill_threshold_overrides_state_and_base_thresholds() {
        let detection = detection_response(false, 0.92);
        let (manager, mock) =
            manager_with_responses(0.7, vec![detection.as_str(), CLARIFICATION_RESPONSE]);
        let state_override = StateDisambiguationOverride {
            threshold: Some(0.9),
            ..Default::default()
        };
        let skill_override = SkillDisambiguationOverride {
            threshold: Some(0.95),
            ..Default::default()
        };

        let result = manager
            .process_input_with_override(
                "Send it",
                &DisambiguationContext::new(),
                Some(&state_override),
                Some(&skill_override),
            )
            .await
            .unwrap();

        assert!(result.needs_clarification());
        let prompt = &mock.call_history()[0].messages[1].content;
        assert!(prompt.contains("confidence MUST be below 0.95"));
    }

    #[tokio::test]
    async fn required_clarity_merges_all_sources_and_forces_clarification_without_losing_evidence()
    {
        let response = r#"{"is_ambiguous":false,"confidence":0.99,"ambiguity_type":null,"reasoning":"operation is clear","what_is_unclear":["account"],"detected_language":"en"}"#;
        let (manager, mock) = manager_with_responses(0.7, vec![response, CLARIFICATION_RESPONSE]);
        let context = DisambiguationContext {
            required_clarity: vec!["account".to_string()],
            ..Default::default()
        };
        let state_override = StateDisambiguationOverride {
            required_clarity: vec!["recipient".to_string()],
            ..Default::default()
        };
        let skill_override = SkillDisambiguationOverride {
            required_clarity: vec!["amount".to_string(), "recipient".to_string()],
            ..Default::default()
        };

        assert_eq!(
            manager.get_required_clarity(
                &context.required_clarity,
                Some(&state_override),
                Some(&skill_override),
            ),
            vec!["account", "recipient", "amount"]
        );

        let result = manager
            .process_input_with_override(
                "Make the payment",
                &context,
                Some(&state_override),
                Some(&skill_override),
            )
            .await
            .unwrap();

        let DisambiguationResult::NeedsClarification {
            question,
            detection,
        } = result
        else {
            panic!("a missing required field must override high confidence");
        };
        assert!(detection.is_ambiguous);
        assert!((detection.confidence - 0.99).abs() < f32::EPSILON);
        assert_eq!(
            detection.ambiguity_type,
            Some(super::super::types::AmbiguityType::MissingParameters)
        );
        assert_eq!(detection.reasoning, "operation is clear");
        assert_eq!(detection.what_is_unclear, vec!["account"]);
        assert_eq!(question.clarifying, vec!["account"]);

        let prompt = &mock.call_history()[0].messages[1].content;
        assert!(prompt.contains("account, recipient, amount"));
    }

    #[tokio::test]
    async fn state_confirmation_waits_for_explicit_agreement_and_preserves_resolution() {
        let detection = detection_response(true, 0.2);
        let (manager, mock) = manager_with_config(
            followup_config(),
            vec![
                detection.as_str(),
                CLARIFICATION_RESPONSE,
                CLARIFIED_RESPONSE,
                CONFIRMATION_QUESTION,
                r#"{"status":"confirmed"}"#,
            ],
        );
        let state_override = StateDisambiguationOverride {
            require_confirmation: true,
            ..Default::default()
        };

        let initial = manager
            .process_input_with_override(
                "Send it",
                &DisambiguationContext::new(),
                Some(&state_override),
                None,
            )
            .await
            .unwrap();
        assert!(initial.needs_clarification());

        // Eligible history must not divert a manager-owned clarification or confirmation into the skip classifier.
        let history = DisambiguationContext::new()
            .with_recent_messages(vec!["Assistant: Pick a recipient".into()]);
        let confirmation = manager
            .process_input_with_override("The report to Ada", &history, None, None)
            .await
            .unwrap();
        let DisambiguationResult::NeedsClarification { question, .. } = confirmation else {
            panic!("resolved ambiguous input must wait for state confirmation");
        };
        assert_eq!(
            question.style,
            super::super::config::ClarificationStyle::YesNo
        );
        assert_eq!(question.question, "Should I send the report to Ada?");
        assert!(manager.has_pending_clarification().await);

        let confirmed = manager
            .process_input_with_override("Yes", &history, None, None)
            .await
            .unwrap();
        let DisambiguationResult::Clarified {
            enriched_input,
            resolved,
            ..
        } = confirmed
        else {
            panic!("explicit agreement must release the resolved request");
        };
        assert_eq!(enriched_input, "Send the report to Ada");
        assert_eq!(
            resolved.get("intent"),
            Some(&serde_json::json!("send_report"))
        );
        assert!(!manager.has_pending_clarification().await);
        assert_eq!(mock.call_count(), 5);
    }

    #[tokio::test]
    async fn state_confirmation_rejection_cancels_without_releasing_resolution() {
        let detection = detection_response(true, 0.2);
        let (manager, _) = manager_with_responses(
            0.7,
            vec![
                detection.as_str(),
                CLARIFICATION_RESPONSE,
                CLARIFIED_RESPONSE,
                CONFIRMATION_QUESTION,
                r#"{"status":"rejected"}"#,
            ],
        );
        let state_override = StateDisambiguationOverride {
            require_confirmation: true,
            ..Default::default()
        };

        manager
            .process_input_with_override(
                "Send it",
                &DisambiguationContext::new(),
                Some(&state_override),
                None,
            )
            .await
            .unwrap();
        manager
            .process_input("The report to Ada", &DisambiguationContext::new())
            .await
            .unwrap();
        let rejected = manager
            .process_input("No", &DisambiguationContext::new())
            .await
            .unwrap();

        assert!(matches!(
            rejected,
            DisambiguationResult::Abandoned { new_input: None }
        ));
        assert!(!manager.has_pending_clarification().await);
    }

    #[tokio::test]
    async fn clearing_in_flight_confirmation_prevents_stale_release() {
        let detection = detection_response(true, 0.2);
        let (manager, _) = manager_with_responses(
            0.7,
            vec![
                detection.as_str(),
                CLARIFICATION_RESPONSE,
                CLARIFIED_RESPONSE,
                CONFIRMATION_QUESTION,
                r#"{"status":"confirmed"}"#,
            ],
        );
        let observer = Arc::new(BlockingConfirmationObserver::new());
        let manager = Arc::new(manager.with_clarification_observer(observer.clone()));
        let state_override = StateDisambiguationOverride {
            require_confirmation: true,
            ..Default::default()
        };

        manager
            .process_input_with_override(
                "Send it",
                &DisambiguationContext::new(),
                Some(&state_override),
                None,
            )
            .await
            .unwrap();
        manager
            .process_input("The report to Ada", &DisambiguationContext::new())
            .await
            .unwrap();

        let pending = Arc::clone(&manager);
        let confirmation = tokio::spawn(async move {
            pending
                .process_input("Yes", &DisambiguationContext::new())
                .await
                .unwrap()
        });
        observer.entered.wait().await;
        manager.clear_pending().await;
        observer.release.notify_one();

        let result = confirmation.await.unwrap();
        assert!(matches!(
            result,
            DisambiguationResult::Abandoned { new_input: None }
        ));
        assert!(!manager.has_pending_clarification().await);
    }

    #[tokio::test]
    async fn concurrent_clarification_responses_cannot_replace_the_same_revision() {
        let detection = detection_response(true, 0.2);
        let (manager, _) = manager_with_config(
            DisambiguationConfig {
                enabled: true,
                detection: super::super::config::DetectionConfig {
                    threshold: 0.7,
                    ..Default::default()
                },
                clarification: super::super::config::ClarificationConfig {
                    max_attempts: 3,
                    ..Default::default()
                },
                ..Default::default()
            },
            vec![
                detection.as_str(),
                CLARIFICATION_RESPONSE,
                r#"{"status":"unclear"}"#,
                r#"{"status":"unclear"}"#,
                CLARIFICATION_RESPONSE,
                CLARIFICATION_RESPONSE,
            ],
        );
        let observer = Arc::new(ConcurrentClarificationObserver::new());
        let manager = Arc::new(manager.with_clarification_observer(observer));
        manager
            .process_input("Send it", &DisambiguationContext::new())
            .await
            .unwrap();

        let first_manager = Arc::clone(&manager);
        let first = tokio::spawn(async move {
            first_manager
                .process_input("The report", &DisambiguationContext::new())
                .await
                .unwrap()
        });
        let second_manager = Arc::clone(&manager);
        let second = tokio::spawn(async move {
            second_manager
                .process_input("To Ada", &DisambiguationContext::new())
                .await
                .unwrap()
        });
        let (first, second) = tokio::join!(first, second);
        let results = [first.unwrap(), second.unwrap()];

        assert_eq!(
            results
                .iter()
                .filter(|result| result.needs_clarification())
                .count(),
            1
        );
        assert_eq!(
            results
                .iter()
                .filter(|result| matches!(result, DisambiguationResult::Abandoned { .. }))
                .count(),
            1
        );
        assert_eq!(manager.clarification_attempts().await, 2);
    }

    #[tokio::test]
    async fn state_confirmation_is_invalidated_when_state_generation_changes() {
        let detection = detection_response(true, 0.2);
        let (manager, mock) = manager_with_responses(
            0.7,
            vec![
                detection.as_str(),
                CLARIFICATION_RESPONSE,
                CLARIFIED_RESPONSE,
                CONFIRMATION_QUESTION,
            ],
        );
        let state_override = StateDisambiguationOverride {
            require_confirmation: true,
            ..Default::default()
        };
        let generation_one = context_with_state_generation("active", 1);

        manager
            .process_input_with_override("Send it", &generation_one, Some(&state_override), None)
            .await
            .unwrap();
        manager
            .process_input("The report to Ada", &generation_one)
            .await
            .unwrap();
        assert!(manager.has_pending_confirmation().await);

        let invalidated = manager
            .process_input("Yes", &context_with_state_generation("active", 2))
            .await
            .unwrap();

        assert!(matches!(
            invalidated,
            DisambiguationResult::Abandoned { new_input: None }
        ));
        assert!(!manager.has_pending_clarification().await);
        assert_eq!(mock.call_count(), 4);
    }

    #[tokio::test]
    async fn state_confirmation_is_invalidated_when_state_ownership_changes() {
        let detection = detection_response(true, 0.2);
        let (manager, mock) = manager_with_responses(
            0.7,
            vec![
                detection.as_str(),
                CLARIFICATION_RESPONSE,
                CLARIFIED_RESPONSE,
                CONFIRMATION_QUESTION,
            ],
        );
        let state_override = StateDisambiguationOverride {
            require_confirmation: true,
            ..Default::default()
        };
        let active = DisambiguationContext::new().with_state("active");

        manager
            .process_input_with_override("Send it", &active, Some(&state_override), None)
            .await
            .unwrap();
        manager
            .process_input("The report to Ada", &active)
            .await
            .unwrap();
        assert!(manager.has_pending_confirmation().await);

        let invalidated = manager
            .process_input("Yes", &DisambiguationContext::new().with_state("review"))
            .await
            .unwrap();

        assert!(matches!(
            invalidated,
            DisambiguationResult::Abandoned { new_input: None }
        ));
        assert!(!manager.has_pending_clarification().await);
        assert_eq!(mock.call_count(), 4);
    }

    #[tokio::test]
    async fn confirmation_exhaustion_preserves_escalation() {
        let detection = detection_response(true, 0.2);
        let (manager, _) = manager_with_config(
            DisambiguationConfig {
                enabled: true,
                clarification: super::super::config::ClarificationConfig {
                    max_attempts: 2,
                    on_max_attempts: MaxAttemptsAction::Escalate,
                    ..Default::default()
                },
                ..Default::default()
            },
            vec![
                detection.as_str(),
                CLARIFICATION_RESPONSE,
                CLARIFIED_RESPONSE,
                CONFIRMATION_QUESTION,
                r#"{"status":"unclear"}"#,
            ],
        );
        let state_override = StateDisambiguationOverride {
            require_confirmation: true,
            ..Default::default()
        };

        manager
            .process_input_with_override(
                "Send it",
                &DisambiguationContext::new(),
                Some(&state_override),
                None,
            )
            .await
            .unwrap();
        manager
            .process_input("The report to Ada", &DisambiguationContext::new())
            .await
            .unwrap();
        let exhausted = manager
            .process_input("Maybe", &DisambiguationContext::new())
            .await
            .unwrap();

        assert!(matches!(exhausted, DisambiguationResult::Escalate { .. }));
    }

    #[test]
    fn confirmation_exhaustion_preserves_apologize_and_stop() {
        let (manager, _) = manager_with_config(
            DisambiguationConfig {
                enabled: true,
                clarification: super::super::config::ClarificationConfig {
                    on_max_attempts: MaxAttemptsAction::ApologizeAndStop,
                    ..Default::default()
                },
                ..Default::default()
            },
            Vec::new(),
        );

        let exhausted = manager.handle_confirmation_max_attempts().unwrap();
        assert!(matches!(exhausted, DisambiguationResult::GiveUp { .. }));
    }

    #[tokio::test]
    async fn confirmation_exhaustion_never_uses_best_guess() {
        let detection = detection_response(true, 0.2);
        let (manager, _) = manager_with_config(
            DisambiguationConfig {
                enabled: true,
                clarification: super::super::config::ClarificationConfig {
                    max_attempts: 2,
                    on_max_attempts: MaxAttemptsAction::ProceedWithBestGuess,
                    ..Default::default()
                },
                ..Default::default()
            },
            vec![
                detection.as_str(),
                CLARIFICATION_RESPONSE,
                CLARIFIED_RESPONSE,
                CONFIRMATION_QUESTION,
                r#"{"status":"unclear"}"#,
            ],
        );
        let state_override = StateDisambiguationOverride {
            require_confirmation: true,
            ..Default::default()
        };

        manager
            .process_input_with_override(
                "Send it",
                &DisambiguationContext::new(),
                Some(&state_override),
                None,
            )
            .await
            .unwrap();
        manager
            .process_input("The report to Ada", &DisambiguationContext::new())
            .await
            .unwrap();
        let exhausted = manager
            .process_input("Maybe", &DisambiguationContext::new())
            .await
            .unwrap();

        assert!(matches!(&exhausted, DisambiguationResult::GiveUp { .. }));
        assert!(!matches!(
            &exhausted,
            DisambiguationResult::ProceedWithBestGuess { .. }
        ));
    }

    #[tokio::test]
    async fn state_confirmation_false_releases_clarification_immediately() {
        let detection = detection_response(true, 0.2);
        let (manager, mock) = manager_with_responses(
            0.7,
            vec![
                detection.as_str(),
                CLARIFICATION_RESPONSE,
                CLARIFIED_RESPONSE,
            ],
        );

        manager
            .process_input_with_override(
                "Send it",
                &DisambiguationContext::new(),
                Some(&StateDisambiguationOverride::default()),
                None,
            )
            .await
            .unwrap();
        let result = manager
            .process_input("The report to Ada", &DisambiguationContext::new())
            .await
            .unwrap();

        assert!(matches!(result, DisambiguationResult::Clarified { .. }));
        assert!(!manager.has_pending_clarification().await);
        assert_eq!(mock.call_count(), 3);
    }

    #[tokio::test]
    async fn state_confirmation_does_not_intercept_clear_input() {
        let detection = detection_response(false, 0.9);
        let (manager, mock) = manager_with_responses(0.7, vec![detection.as_str()]);
        let state_override = StateDisambiguationOverride {
            require_confirmation: true,
            ..Default::default()
        };

        let result = manager
            .process_input_with_override(
                "Send the report to Ada",
                &DisambiguationContext::new(),
                Some(&state_override),
                None,
            )
            .await
            .unwrap();

        assert!(result.is_clear());
        assert!(!manager.has_pending_clarification().await);
        assert_eq!(mock.call_count(), 1);
    }

    #[tokio::test]
    async fn confidence_wins_when_detector_boolean_is_inconsistent() {
        let detection = detection_response(true, 0.8);
        let (manager, mock) = manager_with_responses(0.7, vec![detection.as_str()]);

        let result = manager
            .process_input("Send it", &DisambiguationContext::new())
            .await
            .unwrap();

        assert!(result.is_clear());
        assert_eq!(mock.call_count(), 1);
    }
}
//
