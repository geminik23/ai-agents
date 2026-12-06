use ai_agents_core::{AgentError, AgentResponse, Result};
use ai_agents_hooks::AgentHooks;
use ai_agents_llm::{ChatMessage, LLMProvider};
use ai_agents_observability::{ObservationPurpose, with_observation_purpose};
use serde_json::Value;
use tracing::{debug, info};

use super::types::{HandoffEvent, HandoffResult};
use crate::Agent;
use crate::spawner::AgentRegistry;
use crate::turn_context::current_turn_actor_context;

/// Structured decision from the handoff evaluator LLM.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct HandoffDecision {
    action: String,
    confidence: f32,
    reason: String,
}

/// Runs a handoff chain with an acknowledged task cursor for the exact child input, response and routing decision.
/// A parked child resumes its saved operation without repeating earlier turns, decisions or acknowledged hooks.
pub async fn handoff(
    registry: &AgentRegistry,
    input: &str,
    initial_agent: &str,
    available_agents: &[String],
    max_handoffs: u32,
    llm: &dyn LLMProvider,
    hooks: Option<&dyn AgentHooks>,
) -> Result<HandoffResult> {
    let authorized = crate::autonomy::composition::enter_composition_dispatch();
    crate::autonomy::composition::scope_dispatch_authority(
        authorized,
        Box::pin(handoff_dispatch(
            registry,
            input,
            initial_agent,
            available_agents,
            max_handoffs,
            llm,
            hooks,
        )),
    )
    .await
}

/// A nested public handoff cannot consume its caller's already selected cursor or routing decision.
/// Task-scoped SDK callers also pin available registrations before hooks and routing decisions can yield.
async fn handoff_dispatch(
    registry: &AgentRegistry,
    input: &str,
    initial_agent: &str,
    available_agents: &[String],
    max_handoffs: u32,
    llm: &dyn LLMProvider,
    hooks: Option<&dyn AgentHooks>,
) -> Result<HandoffResult> {
    use crate::autonomy::composition;
    let execution = crate::autonomy::current_execution();
    let frame = execution
        .as_ref()
        .map(|execution| execution.composition_frame())
        .transpose()?
        .flatten();
    let _catalogue = registry.capture_task_catalogue(
        std::iter::once(initial_agent).chain(available_agents.iter().map(String::as_str)),
    )?;
    let saved = frame.as_ref().and_then(|frame| frame.cursor.get("handoff"));
    let mut cursor = saved
        .map(|value| serde_json::from_value::<TaskHandoffCursor>(value.clone()))
        .transpose()?
        .unwrap_or_else(|| TaskHandoffCursor {
            step: 0,
            current_agent: initial_agent.into(),
            current_input: input.into(),
            chain: Vec::new(),
            final_response: AgentResponse::new(""),
            actor: current_turn_actor_context(),
            response: None,
            decision: None,
            finished: false,
        });
    // Do not certify or replay a cursor that already advanced past its transfer allowance.
    if cursor.step > max_handoffs {
        return Err(crate::autonomy::TaskRunStorageError::InvalidCheckpoint.into());
    }
    let mut current_agent = cursor.current_agent.clone();
    let mut current_input = cursor.current_input.clone();
    let mut chain = cursor.chain.clone();
    let mut final_response = cursor.final_response.clone();
    let mut actor_context = cursor.actor.clone();
    if saved.is_none() {
        if let Some(h) = hooks {
            h.on_handoff_start(initial_agent).await;
        }
        checkpoint_handoff_cursor(execution.as_deref(), frame.as_ref(), &cursor).await?;
    }

    for step in cursor.step..=max_handoffs {
        if cursor.finished {
            break;
        }
        if frame.as_ref().is_some_and(|frame| {
            frame
                .expires_at
                .is_some_and(|expiry| chrono::Utc::now() >= expiry)
        }) {
            if let Some(execution) = &execution {
                execution.stop("composition_timeout");
            }
            return Err(AgentError::HITLTimeout);
        }
        let agent = registry.get(&current_agent).ok_or_else(|| {
            AgentError::Other(format!("Handoff agent not found: {}", current_agent))
        })?;

        let _target_pin = registry.capture_task_target(&current_agent, &agent)?;
        debug!(agent = %current_agent, "Handoff chain executing agent");

        let response = if let Some(response) = &cursor.response {
            response.clone()
        } else {
            let slot = if let Some(frame) = &frame {
                let targets: Vec<String> = serde_json::from_value(frame.cursor["targets"].clone())?;
                let target = targets
                    .iter()
                    .position(|id| id == &current_agent)
                    .ok_or(crate::autonomy::TaskRunStorageError::InvalidCheckpoint)?;
                Some(
                    frame
                        .children
                        .get(step as usize * targets.len() + target)
                        .cloned()
                        .ok_or(crate::autonomy::TaskRunStorageError::InvalidCheckpoint)?,
                )
            } else {
                None
            };
            let response = composition::run_composition_child(
                composition::current_composition(),
                slot,
                composition::group_response_custody(),
                async {
                    if let Some(context) = actor_context.clone() {
                        agent.chat_with_actor_context(&current_input, context).await
                    } else {
                        agent.chat(&current_input).await
                    }
                },
            )
            .await?;
            cursor.response = Some(response.clone());
            cursor.final_response = response.clone();
            checkpoint_handoff_cursor(execution.as_deref(), frame.as_ref(), &cursor).await?;
            response
        };
        final_response = response.clone();
        if let Some(execution) = &execution
            && let Some(reason) = execution.stop_reason()
        {
            return Err(AgentError::Other(reason));
        }

        // Step counts transfers, not answers. The last recipient may suspend and must finish before this check.
        if step == max_handoffs {
            break;
        }

        // Build the list of agents we could hand off to (excluding current).
        let candidates: Vec<&str> = available_agents
            .iter()
            .filter(|a| a.as_str() != current_agent.as_str())
            .map(|a| a.as_str())
            .collect();

        if candidates.is_empty() {
            debug!("No other agents available for handoff, ending chain");
            break;
        }

        let decision = if let Some(decision) = &cursor.decision {
            decision.clone()
        } else {
            let decision = evaluate_handoff(
                llm,
                &current_agent,
                &candidates,
                &current_input,
                &response.content,
            )
            .await?;
            cursor.decision = Some(decision.clone());
            checkpoint_handoff_cursor(execution.as_deref(), frame.as_ref(), &cursor).await?;
            decision
        };

        if decision.action != "stay" {
            let next_agent = decision.action.clone();

            if candidates.contains(&next_agent.as_str()) && registry.contains(&next_agent) {
                info!(
                    from = %current_agent,
                    to = %next_agent,
                    confidence = %decision.confidence,
                    reason = %decision.reason,
                    "Handoff"
                );

                chain.push(HandoffEvent {
                    from_agent: current_agent.clone(),
                    to_agent: next_agent.clone(),
                    reason: decision.reason,
                });

                if let Some(h) = hooks {
                    let last = chain.last().unwrap();
                    h.on_handoff(&last.from_agent, &last.to_agent, &last.reason)
                        .await;
                }

                current_input = format!(
                    "Continuing conversation from another agent. Previous context: {}",
                    response.content
                );
                if let Some(context) = actor_context.as_mut() {
                    *context = context.for_sender(current_agent.clone());
                }
                current_agent = next_agent;
                cursor.step = step + 1;
                cursor.current_agent = current_agent.clone();
                cursor.current_input = current_input.clone();
                cursor.chain = chain.clone();
                cursor.actor = actor_context.clone();
                cursor.response = None;
                cursor.decision = None;
                checkpoint_handoff_cursor(execution.as_deref(), frame.as_ref(), &cursor).await?;
                continue;
            }

            return Err(AgentError::Other(
                "Selected handoff recipient is unavailable".into(),
            ));
        }

        // Only an acknowledged stay decision takes this path.
        break;
    }

    cursor.finished = true;
    cursor.final_response = final_response.clone();
    cursor.current_agent = current_agent.clone();
    cursor.chain = chain.clone();
    checkpoint_handoff_cursor(execution.as_deref(), frame.as_ref(), &cursor).await?;
    info!(
        initial = %initial_agent,
        final_agent = %current_agent,
        handoffs = chain.len(),
        "Handoff chain completed"
    );

    Ok(HandoffResult {
        response: final_response,
        handoff_chain: chain,
        final_agent: current_agent,
    })
}

/// Exact handoff coordinates preserve settled child responses and model decisions separately.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct TaskHandoffCursor {
    step: u32,
    current_agent: String,
    current_input: String,
    chain: Vec<HandoffEvent>,
    final_response: AgentResponse,
    actor: Option<crate::TurnActorContext>,
    response: Option<AgentResponse>,
    decision: Option<HandoffDecision>,
    finished: bool,
}

/// Cursor acknowledgement shares the run ledger; failure cannot publish a new routing location or release its owner.
async fn checkpoint_handoff_cursor(
    execution: Option<&crate::autonomy::RunExecution>,
    frame: Option<&crate::autonomy::DelegateFrame>,
    cursor: &TaskHandoffCursor,
) -> Result<()> {
    if let (Some(execution), Some(frame)) = (execution, frame) {
        let mut saved = frame.cursor.clone();
        saved["handoff"] = serde_json::to_value(cursor)?;
        Box::pin(execution.checkpoint_composition_cursor(&frame.runtime_id, saved)).await?;
    }
    Ok(())
}

/// Evaluate the route once; invalid output cannot publish a decision, emit a transfer hook or start the recipient.
async fn evaluate_handoff(
    llm: &dyn LLMProvider,
    current_agent: &str,
    candidates: &[&str],
    user_input: &str,
    agent_response: &str,
) -> Result<HandoffDecision> {
    let agent_list = candidates.join(", ");

    let messages = vec![
        ChatMessage::system(format!(
            "You are evaluating whether a conversation should be handed off to a different specialist.\n\
             Current agent: {current_agent}\n\
             Available agents: {agent_list}\n\n\
             Return one JSON object. Set action to exactly \"stay\" to keep the current agent, \
             or copy one available agent ID exactly to transfer. You may include a confidence \
             from 0 to 1 and a brief reason; neither selects a destination."
        )),
        ChatMessage::user(format!(
            "User message: {user_input}\n\nAgent response: {agent_response}"
        )),
    ];

    let response = with_observation_purpose(
        ObservationPurpose::OrchestrationRouting,
        ai_agents_llm::managed_completion(llm, &messages, None),
    )
    .await
    .map_err(|e| AgentError::LLM(format!("Handoff decision failed: {}", e)))?;

    parse_handoff_decision(&response.content, candidates)
}

// Unwrap only a complete payload, never a brace or agent name found inside commentary.
// A preamble must be separated by an explicit Decision: line and cannot itself contain objects or fences.
fn decision_payload(raw: &str) -> Option<&str> {
    let mut payload = raw.trim();
    if !payload.starts_with('{') && !payload.starts_with("```") {
        let (first, rest) = payload.split_once('\n')?;
        payload = if first.trim() == "Decision:" {
            rest
        } else {
            if first.contains(['{', '}']) || first.contains("```") {
                return None;
            }
            let (marker, body) = rest.trim_start().split_once('\n')?;
            if marker.trim() != "Decision:" {
                return None;
            }
            body
        }
        .trim();
    }
    if payload.starts_with("```") {
        let (opening, remainder) = payload.split_once('\n')?;
        if !matches!(opening.trim_end(), "```" | "```json") {
            return None;
        }
        let (body, closing) = remainder.rsplit_once('\n')?;
        if closing.trim() != "```" {
            return None;
        }
        payload = body.trim();
    }
    payload.starts_with('{').then_some(payload)
}

// Decode directly into named fields so duplicate actions cannot be collapsed by a JSON map.
// Wire metadata keeps its historical defaults without weakening the separate persisted cursor format.
fn parse_handoff_decision(raw: &str, candidates: &[&str]) -> Result<HandoffDecision> {
    #[derive(serde::Deserialize)]
    struct Reply {
        action: String,
        #[serde(default)]
        confidence: Value,
        #[serde(default)]
        reason: Value,
    }
    let reply: Reply = decision_payload(raw)
        .and_then(|s| serde_json::from_str(s).ok())
        .ok_or_else(|| {
            AgentError::ParseError(
                "Invalid handoff decision: expected one JSON object with a single action".into(),
            )
        })?;
    if reply.action != "stay" && !candidates.contains(&reply.action.as_str()) {
        return Err(AgentError::ParseError(
            "Invalid handoff action: expected 'stay' or an exact available agent ID".into(),
        ));
    }
    Ok(HandoffDecision {
        action: reply.action,
        confidence: reply.confidence.as_f64().unwrap_or(0.5) as f32,
        reason: reply
            .reason
            .as_str()
            .unwrap_or("no reason provided")
            .to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // Wrapper syntax cannot turn a quoted example or a second decision into the chosen action.
    #[test]
    fn handoff_contract_envelopes_and_metadata() {
        let candidates = &["agent", "super_agent", "Agent"];
        for raw in [
            r#"{"action":"super_agent","reason":"not agent; } {","confidence":0.1}"#,
            "Decision:\r\n```\r\n{\"action\":\"super_agent\",\"reason\":\"not agent; } {\",\"confidence\":0.1}\r\n```",
            "판단 결과\nDecision:\n```json\n{\"action\":\"super_agent\",\"reason\":\"not agent; } {\",\"confidence\":0.1}\n```",
        ] {
            let decision = parse_handoff_decision(raw, candidates).unwrap();
            assert_eq!(decision.action, "super_agent");
            assert_eq!(decision.reason, "not agent; } {");
            assert_eq!(decision.confidence, 0.1);
        }
        assert_eq!(
            parse_handoff_decision(r#"{"action":"Agent"}"#, candidates)
                .unwrap()
                .action,
            "Agent"
        );
        for raw in [
            "stay",
            "No handoff is needed",
            "Route to super_agent please",
            "```json\n{\"action\":\"agent\"}\n```\n```json\n{\"action\":\"stay\"}\n```",
            r#"{"action":"agent"} {"action":"stay"}"#,
            "{\"action\":\"agent\"}\nDecision:\n{\"action\":\"stay\"}",
            r#"["agent"]"#,
            r#"{"action":" agent "}"#,
            r#"{"action":"STAY"}"#,
            r#"{"action":null}"#,
            r#""{\"action\":\"agent\"}""#,
            "Example:\n```json\n{\"action\":\"agent\"}\n```",
            r#"{"action":"agent"} is an example"#,
            "```json\n{\"action\":\"agent\"}",
        ] {
            assert!(
                matches!(
                    parse_handoff_decision(raw, candidates),
                    Err(AgentError::ParseError(_))
                ),
                "{raw}"
            );
        }
    }

    #[derive(Default)]
    struct Transfers(std::sync::Mutex<Vec<(String, String)>>);

    #[async_trait::async_trait]
    impl AgentHooks for Transfers {
        // Record actual transfer notifications, independently of any final result or evaluator text.
        async fn on_handoff(&self, from: &str, to: &str, _: &str) {
            self.0.lock().unwrap().push((from.into(), to.into()));
        }
    }

    // Give each registered agent an identifiable answer and an independent invocation counter.
    async fn recipient(
        registry: &AgentRegistry,
        id: &str,
    ) -> std::sync::Arc<ai_agents_llm::mock::MockLLMProvider> {
        let yaml = format!("name: {id}\nsystem_prompt: participant\n");
        let mut provider = ai_agents_llm::mock::MockLLMProvider::new(id);
        provider.set_response(format!("reply from {id}"));
        let provider = std::sync::Arc::new(provider);
        let agent = crate::AgentBuilder::from_yaml(&yaml)
            .unwrap()
            .llm(provider.clone())
            .build()
            .unwrap();
        registry
            .register(crate::spawner::SpawnedAgent::from_runtime(
                id.into(),
                agent,
                crate::spec::AgentSpec::from_yaml_strict(&yaml).unwrap(),
            ))
            .await
            .unwrap();
        provider
    }

    // The last allowed recipient still answers; an extra decision cannot fail it or invent another transfer.
    #[tokio::test]
    async fn handoff_limit_matches_dispatch_and_final_response() {
        let ids: Vec<String> = ["intake", "billing", "review"].map(str::to_owned).into();
        for (limit, extra) in [
            (1, r#"{"action":"review"}"#),
            (0, "invalid"),
            (1, "invalid"),
            (2, "invalid"),
        ] {
            let registry = AgentRegistry::new();
            let mut agents = Vec::new();
            for id in &ids {
                agents.push(recipient(&registry, id).await);
            }
            let mut router = ai_agents_llm::mock::MockLLMProvider::new("router");
            let mut decisions: Vec<_> = ids
                .iter()
                .skip(1)
                .take(limit)
                .map(|id| serde_json::json!({"action":id}).to_string())
                .collect();
            decisions.push(extra.into());
            router.set_responses(decisions, false);
            let hooks = Transfers::default();
            let result = Box::pin(handoff(
                &registry,
                "question",
                &ids[0],
                &ids,
                limit as u32,
                &router,
                Some(&hooks),
            ))
            .await
            .unwrap();
            let expected: Vec<_> = ids
                .windows(2)
                .take(limit)
                .map(|pair| (pair[0].clone(), pair[1].clone()))
                .collect();
            assert_eq!(*hooks.0.lock().unwrap(), expected);
            assert_eq!(
                result
                    .handoff_chain
                    .into_iter()
                    .map(|e| (e.from_agent, e.to_agent))
                    .collect::<Vec<_>>(),
                expected
            );
            assert_eq!(router.call_count(), limit);
            for (index, agent) in agents.iter().enumerate() {
                assert_eq!(agent.call_count(), usize::from(index <= limit));
            }
            assert_eq!(result.final_agent, ids[limit]);
            assert_eq!(
                result.response.content,
                format!("reply from {}", ids[limit])
            );
        }
    }

    // Use real registered runtimes so a misrouted reply cannot pass by only returning the right error later.
    #[tokio::test]
    async fn handoff_contract_dispatch() {
        use ai_agents_llm::mock::MockLLMProvider;
        for (reply, destination) in [
            (
                r#"{"action":"unknown","reason":"Do not transfer to billing"}"#,
                None,
            ),
            ("Do not transfer to billing", None),
            (r#"{"action":"Billing"}"#, None),
            (r#"{"action":"outsider"}"#, None),
            (r#"{"action":"unregistered"}"#, None),
            (r#"{"action":"stay","action":"billing"}"#, None),
            (r#"{"reason":"billing"}"#, None),
            (r#"An example: {"action":"billing"}"#, None),
            (r#"{"action":"stay","reason":"billing"}"#, Some("intake")),
            (r#"{"action":"billing"}"#, Some("billing")),
            (
                "```json\n{\"action\":\"billing\",\"reason\":\"결제 확인\"}\n```",
                Some("billing"),
            ),
            (
                "검토 결과입니다.\nDecision:\n{\"action\":\"billing\"}",
                Some("billing"),
            ),
        ] {
            let registry = AgentRegistry::new();
            let mut providers = Vec::new();
            for id in ["intake", "billing", "outsider"] {
                providers.push(recipient(&registry, id).await);
            }
            let mut router = MockLLMProvider::new("router");
            router.set_responses(vec![reply.into(), r#"{"action":"stay"}"#.into()], false);
            let events = Transfers::default();
            let result = Box::pin(handoff(
                &registry,
                "질문",
                "intake",
                &["intake".into(), "billing".into(), "unregistered".into()],
                2,
                &router,
                Some(&events),
            ))
            .await;
            let transferred = usize::from(destination == Some("billing"));
            assert_eq!(
                (
                    providers[0].call_count(),
                    providers[1].call_count(),
                    providers[2].call_count(),
                    events.0.lock().unwrap().len(),
                    router.call_count()
                ),
                (1, transferred, 0, transferred, 1 + transferred),
                "{reply}"
            );
            match destination {
                None if reply == r#"{"action":"unregistered"}"# => {
                    assert!(matches!(result, Err(AgentError::Other(_))))
                }
                None => assert!(matches!(result, Err(AgentError::ParseError(_))), "{reply}"),
                Some(id) => {
                    let result = result.unwrap();
                    assert_eq!(result.final_agent, id);
                    assert_eq!(result.handoff_chain.len(), transferred);
                    assert_eq!(result.response.content, format!("reply from {id}"));
                    if transferred == 1 {
                        assert_eq!(
                            *events.0.lock().unwrap(),
                            [("intake".to_owned(), id.to_owned())]
                        );
                    }
                }
            }
        }
    }
}
