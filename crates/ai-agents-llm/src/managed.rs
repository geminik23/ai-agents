//! Invocation-scoped admission shared by frozen provider handles without a runtime dependency.

use crate::{
    ChatMessage, LLMChunk, LLMConfig, LLMError, LLMFeature, LLMProvider, LLMResponse,
    LLMToolRequest, ToolChoice,
};
use ai_agents_core::{ChoiceDecision, ChoiceRequest};
use async_trait::async_trait;
use std::future::Future;
use std::sync::Arc;

use ai_agents_core::autonomy::{
    InvocationAdmission, ProviderCostBound, ProviderCostSettlement, ProviderRequest,
    validate_cost_settlement,
};

tokio::task_local! {
    static INVOCATION_ADMISSION: CapturedInvocationAdmission;
}

/// A transferable reference to the same host admission, bounded by the original scope.
/// Capturing or installing it never creates a new budget or extends that scope.
#[derive(Clone)]
pub struct CapturedInvocationAdmission {
    host: Arc<dyn InvocationAdmission>,
    lifetime: Arc<AdmissionLifetime>,
}

#[derive(Debug)]
struct AdmissionLifetime(std::sync::Weak<()>);

impl AdmissionLifetime {
    // Only the initiating future owns a strong reference. Workers cannot prolong each other's lifetime.
    fn closed(&self) -> bool {
        self.0.strong_count() == 0
    }
}

impl ai_agents_core::autonomy::TaskFinalAdmission for AdmissionLifetime {
    // A queued worker must not enter a provider after its initiating scope returned or was dropped.
    fn validate(&self) -> ai_agents_core::Result<()> {
        if self.closed() {
            return Err(ai_agents_core::AgentError::Other(
                "host invocation scope ended".into(),
            ));
        }
        Ok(())
    }

    // Closing admission cannot erase an already dispatched attempt or prevent its original settlement.
    fn validate_dispatched(&self) -> ai_agents_core::Result<()> {
        Ok(())
    }
}

impl CapturedInvocationAdmission {
    /// Capture before spawning. An expired capture must never fall back to unscoped execution.
    pub fn capture() -> Option<Self> {
        INVOCATION_ADMISSION.try_with(Clone::clone).ok()
    }

    /// Reinstall the original host and its admission-only guard, including in nested workers.
    pub async fn scope<F: Future>(self, future: F) -> F::Output {
        let guard = self.lifetime.clone();
        INVOCATION_ADMISSION
            .scope(self, crate::scope_invocation_evidence(vec![guard], future))
            .await
    }
}

/// Return the actual host for an existing invocation. Use `CapturedInvocationAdmission` to transfer its lifetime.
pub fn current_invocation_admission() -> Option<Arc<dyn InvocationAdmission>> {
    INVOCATION_ADMISSION
        .try_with(|scope| scope.host.clone())
        .ok()
}

/// Install host admission for one invocation tree. Keep this future alive through background work that needs to dispatch.
/// Returning or dropping the future closes new inherited admissions without refunding an in-flight provider attempt.
pub async fn scope_invocation_admission<F: Future>(
    admission: Arc<dyn InvocationAdmission>,
    future: F,
) -> F::Output {
    let owner = Arc::new(());
    let scope = CapturedInvocationAdmission {
        host: admission,
        lifetime: Arc::new(AdmissionLifetime(Arc::downgrade(&owner))),
    };
    let result = INVOCATION_ADMISSION.scope(scope, future).await;
    drop(owner);
    result
}

/// Adapters that distinguish billing evidence from display usage must honor both ceilings.
pub fn pricing_required() -> bool {
    crate::BudgetScope::capture().priced()
        || current_invocation_admission().is_some_and(|host| host.requires_priced_llm())
}

struct LocalAttempt {
    admission: Arc<dyn InvocationAdmission>,
    id: String,
    priced: bool,
}

struct Attempt {
    local: Option<LocalAttempt>,
    shared: Option<crate::budget::Reservation>,
    settled: bool,
    dispatched: bool,
    bound: Option<ProviderCostBound>,
}

impl Attempt {
    // Acknowledgement precedes execution, including auxiliary consumers with frozen provider handles.
    async fn admit(
        provider: &dyn LLMProvider,
        messages: &[ChatMessage],
        config: Option<&LLMConfig>,
        tools: Option<&LLMToolRequest>,
        streaming: bool,
    ) -> Result<Option<Self>, LLMError> {
        Self::admit_with_quote(|request_id| {
            provider.request_cost_bound(&ProviderRequest {
                request_id,
                messages,
                config,
                tools,
                streaming,
            })
        })
        .await
    }

    // Share the admission lifecycle while each operation owns its actual request quote.
    async fn admit_with_quote(
        quote: impl FnOnce(&str) -> Result<Option<ProviderCostBound>, LLMError>,
    ) -> Result<Option<Self>, LLMError> {
        if crate::validate_invocation_evidence().is_err()
            || crate::current_invocation_bounds().is_some_and(|bounds| bounds.remaining().is_zero())
        {
            return Err(LLMError::Other(
                "validation invocation deadline exceeded before provider admission".into(),
            ));
        }
        let admission = current_invocation_admission();
        let budgets = crate::BudgetScope::capture();
        if admission.is_none() && budgets.is_empty() {
            return Ok(None);
        }
        let local_price = admission.as_ref().is_some_and(|a| a.requires_priced_llm());
        let priced = local_price || budgets.priced();
        let reject_price = || {
            if let Some(host) = &admission {
                host.reject_priced_request();
            }
        };
        let bound = if priced {
            let request_id = uuid::Uuid::new_v4().to_string();
            let bound = quote(&request_id).inspect_err(|_| reject_price())?;
            if let Some(bound) = &bound {
                bound
                    .validate(&request_id)
                    .inspect_err(|_| reject_price())?;
            }
            bound
        } else {
            None
        };
        // A rejected local admission drops the unused shared hold without locking across the journal await.
        if budgets.priced() && bound.is_none() {
            reject_price();
            return Err(LLMError::Config("missing shared budget price proof".into()));
        }
        let shared = if budgets.is_empty() {
            None
        } else {
            Some(budgets.model(bound.as_ref()).inspect_err(|_| {
                if let Some(host) = &admission {
                    host.reject_shared_budget();
                }
            })?)
        };
        let local = if let Some(admission) = admission {
            let id = admission
                .admit_priced_llm(if local_price { bound.clone() } else { None })
                .await?;
            Some(LocalAttempt {
                admission,
                id,
                priced: local_price,
            })
        } else {
            None
        };
        let mut attempt = Self {
            local,
            shared,
            settled: false,
            dispatched: false,
            bound,
        };
        // A host may reject a missing quote itself. An attempt-only acknowledgement cannot price it at zero.
        if priced && attempt.bound.is_none() {
            if let Some(local) = &attempt.local {
                local.admission.reject_priced_request();
            }
            attempt
                .settle(serde_json::json!({"not_invoked": true}))
                .await?;
            return Err(LLMError::Config(
                "missing required provider cost bound".into(),
            ));
        }
        Ok(Some(attempt))
    }

    fn admission(&self) -> Option<&Arc<dyn InvocationAdmission>> {
        self.local.as_ref().map(|local| &local.admission)
    }

    async fn settle(&mut self, result: serde_json::Value) -> Result<(), LLMError> {
        self.acknowledge(result, None).await
    }

    // The shared balance cannot release a difference before the original journal acknowledges it.
    // A shared-only quote is never injected into an unpriced task checkpoint.
    async fn acknowledge(
        &mut self,
        result: serde_json::Value,
        receipt: Option<ProviderCostSettlement>,
    ) -> Result<(), LLMError> {
        if let Some(local) = &self.local {
            local
                .admission
                .settle_priced_llm(
                    &local.id,
                    result,
                    if local.priced { receipt.clone() } else { None },
                )
                .await?;
        }
        if let Some(shared) = self.shared.take()
            && self.dispatched
        {
            shared.settle(receipt.as_ref());
        }
        self.settled = true;
        Ok(())
    }

    // Billing comes only from the conforming implementation and must match the exact admitted request.
    async fn settle_response(
        &mut self,
        provider: &dyn LLMProvider,
        result: &Result<LLMResponse, LLMError>,
    ) -> Result<(), LLMError> {
        let settlement: Option<ProviderCostSettlement> = match (&self.bound, result) {
            (Some(bound), Ok(response)) => provider.settle_request_cost(bound, response)?,
            _ => None,
        };
        if let (Some(bound), Some(settlement)) = (&self.bound, &settlement) {
            validate_cost_settlement(bound, settlement)?;
        }
        let data = match result {
            Ok(response) => serde_json::json!({"response":response}),
            Err(error) => serde_json::json!({"error":error.to_string()}),
        };
        self.acknowledge(data, settlement).await
    }

    // Final stream billing uses a distinct capability; unary hooks must never receive a fabricated ordinary response.
    async fn settle_stream(
        &mut self,
        provider: &dyn LLMProvider,
        usage: Option<&ai_agents_core::TokenUsage>,
    ) -> Result<(), LLMError> {
        let settlement = self
            .bound
            .as_ref()
            .map(|bound| provider.settle_stream_request_cost(bound, usage))
            .transpose()?
            .flatten();
        if let (Some(bound), Some(settlement)) = (&self.bound, &settlement) {
            validate_cost_settlement(bound, settlement)?;
        }
        self.acknowledge(serde_json::json!({"stream_finished":true}), settlement)
            .await
    }
}

impl Drop for Attempt {
    // Dispatch may have occurred, so abandoned work remains charged even when its speculative branch loses.
    fn drop(&mut self) {
        if !self.settled
            && let Some(local) = &self.local
        {
            local.admission.abandon_llm(&local.id);
        }
    }
}

// Result eligibility is separate from settlement: an acknowledged late result stays charged but cannot be exposed as successful work.
// Sample clocks after synchronous proof and host checks so neither may consume the allowance and admit a late body.
fn check_provider_result(admission: Option<&Arc<dyn InvocationAdmission>>) -> Result<(), LLMError> {
    let proof = crate::invocation_bounds::validate_dispatched_evidence();
    let stopped = admission.is_some_and(|admission| admission.execution_stopped());
    let remaining = admission.and_then(|admission| admission.remaining_duration());
    if proof.is_err()
        || crate::BudgetScope::capture()
            .remaining()
            .is_some_and(|time| time.is_zero())
        || stopped
        || remaining.is_some_and(|duration| duration.is_zero())
        || crate::current_invocation_bounds().is_some_and(|bounds| bounds.remaining().is_zero())
    {
        Err(LLMError::Other(
            "provider result exceeded its original authority".into(),
        ))
    } else {
        Ok(())
    }
}

// Final admission rechecks the shrinking run allowance after synchronous host proof sampling.
// A known pre-dispatch stop refunds only its own acknowledged attempt; stream/body drops after dispatch retain uncertainty.
async fn bounded_provider<F: Future>(
    mut attempt: Option<&mut Attempt>,
    future: F,
) -> Result<F::Output, LLMError> {
    let bounds = crate::current_invocation_bounds();
    let budgets = crate::BudgetScope::capture();
    let admission = attempt.as_deref().and_then(Attempt::admission).cloned();
    if admission
        .as_ref()
        .is_some_and(|admission| admission.execution_stopped())
    {
        if let Some(attempt) = attempt.as_mut()
            && !attempt.dispatched
        {
            attempt
                .settle(serde_json::json!({"not_invoked":true}))
                .await?;
        }
        return Err(LLMError::Other("task execution stopped".into()));
    }
    let remaining = match (
        admission
            .as_ref()
            .and_then(|admission| admission.remaining_duration()),
        bounds.map(|b| b.remaining()),
    ) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    let remaining = remaining.into_iter().chain(budgets.remaining()).min();
    let work = async {
        let mut dispatched = attempt.as_ref().is_some_and(|attempt| attempt.dispatched);
        let mut future = std::pin::pin!(future);
        let result = std::future::poll_fn(|cx| {
            let proof = if dispatched {
                crate::invocation_bounds::validate_dispatched_evidence()
            } else {
                crate::validate_invocation_evidence()
            };
            let stopped = admission
                .as_ref()
                .is_some_and(|admission| admission.execution_stopped());
            let remaining = admission
                .as_ref()
                .and_then(|admission| admission.remaining_duration());
            if proof.is_err()
                || stopped
                || remaining.is_some_and(|duration| duration.is_zero())
                || bounds.is_some_and(|bounds| bounds.remaining().is_zero())
                || budgets.remaining().is_some_and(|time| time.is_zero())
                // The synchronous host checks above can close the initiating scope after evidence was sampled.
                // Check its lifetime last, without rerunning callbacks or revoking settlement for a dispatched body.
                || (!dispatched && INVOCATION_ADMISSION.try_with(|scope| scope.lifetime.closed()).unwrap_or(false))
            {
                return std::task::Poll::Ready(Err(LLMError::Other(
                    "validation proof or original deadline changed before provider poll".into(),
                )));
            }
            // Only this final non-awaiting boundary proves dispatch; a rejected first poll remains an acknowledged non-invocation.
            if let Some(attempt) = attempt.as_mut() {
                if let Some(shared) = attempt.shared.as_mut() { shared.dispatch(); }
                attempt.dispatched = true;
            }
            dispatched = true;
            future.as_mut().poll(cx).map(Ok)
        })
        .await;
        if result.is_err()
            && !dispatched
            && let Some(attempt) = attempt.as_mut()
        {
            attempt
                .settle(serde_json::json!({"not_invoked":true}))
                .await?;
        }
        let result = result?;
        // Cooperative timeouts cannot preempt a synchronous poll; reject its late result without inventing non-invocation or cleanup.
        check_provider_result(admission.as_ref())?;
        Ok(result)
    };
    let monitored = async {
        let mut work = Box::pin(work);
        if let Some(admission) = admission.clone() {
            let mut tick = tokio::time::interval(std::time::Duration::from_millis(10));
            loop {
                tokio::select! {
                    biased;
                    result = &mut work => return result,
                    _ = tick.tick() => if check_provider_result(Some(&admission)).is_err() {
                        return Err(LLMError::Other("task execution stopped".into()));
                    }
                }
            }
        } else {
            work.await
        }
    };
    if let Some(duration) = remaining {
        tokio::time::timeout(duration, monitored)
            .await
            .map_err(|_| LLMError::Other("task provider deadline exceeded".into()))?
    } else {
        monitored.await
    }
}

/// Accounts direct borrowed auxiliary providers without replacing captured handles or charging an already managed layer twice.
pub async fn managed_completion(
    provider: &dyn LLMProvider,
    messages: &[ChatMessage],
    config: Option<&LLMConfig>,
) -> Result<LLMResponse, LLMError> {
    if provider.manages_invocation_admission() {
        return provider.complete(messages, config).await;
    }
    let mut attempt = Attempt::admit(provider, messages, config, None, false).await?;
    let result = bounded_provider(attempt.as_mut(), provider.complete(messages, config)).await?;
    if let Some(attempt) = &mut attempt {
        attempt.settle_response(provider, &result).await?;
    }
    check_provider_result(attempt.as_ref().and_then(Attempt::admission))?;
    result
}

/// Executes one structured choice under the current authority without a completion-shaped quote.
pub async fn managed_choice(
    provider: &dyn LLMProvider,
    request: &ChoiceRequest<'_>,
) -> Result<ChoiceDecision, LLMError> {
    if provider.manages_choice_admission() {
        return provider.choose(request).await;
    }
    provider.validate_choice(request)?;
    let mut attempt = Attempt::admit_with_quote(|_| {
        Err(LLMError::Config(
            "structured choice has no hard cost bound".into(),
        ))
    })
    .await?;
    let result = bounded_provider(attempt.as_mut(), provider.choose(request)).await?;
    if let Some(attempt) = &mut attempt {
        let evidence = match &result {
            Ok(decision) => serde_json::json!({
                "choice_completed": true,
                "refused": decision.selected.is_none(),
                "usage": decision.usage,
            }),
            Err(_) => serde_json::json!({"choice_failed":true}),
        };
        attempt.settle(evidence).await?;
    }
    check_provider_result(attempt.as_ref().and_then(Attempt::admission))?;
    result
}

struct ManagedProvider {
    inner: Arc<dyn LLMProvider>,
}

impl ManagedProvider {
    // ProviderRequest quotes only text. Never admit image bytes on that evidence.
    async fn admit_images() -> Result<Option<Attempt>, LLMError> {
        Attempt::admit_with_quote(|_| Err(LLMError::Config("no audited image cost bound".into())))
            .await
    }

    async fn open_stream(
        &self,
        messages: &[ChatMessage],
        config: Option<&LLMConfig>,
        images: Option<ai_agents_core::ImageRequest<'_>>,
    ) -> Result<ai_agents_core::ImageStream, LLMError> {
        let bounds = crate::current_invocation_bounds();
        let evidence = crate::current_invocation_evidence();
        let budgets = crate::BudgetScope::capture();
        let mut attempt = if images.is_some() {
            Self::admit_images().await?
        } else {
            Attempt::admit(self.inner.as_ref(), messages, config, None, true).await?
        };
        let opening = match images {
            Some(request) => self.inner.stream_images(request),
            None => self.inner.complete_stream(messages, config),
        };
        let source = match bounded_provider(attempt.as_mut(), opening).await? {
            Ok(source) => source,
            Err(error) => {
                if let Some(attempt) = &mut attempt {
                    attempt
                        .settle(serde_json::json!({"error":error.to_string()}))
                        .await?;
                }
                return Err(error);
            }
        };
        if attempt.is_none() && bounds.is_none() && evidence.is_empty() {
            return Ok(source);
        }
        use futures::StreamExt;
        let provider = self.inner.clone();
        let stream = futures::stream::unfold(
            (source, attempt, false, bounds, None),
            move |(mut source, mut attempt, done, bounds, mut final_usage)| {
                let evidence = evidence.clone();
                let provider = provider.clone();
                let budgets = budgets.clone();
                async move {
                    budgets
                        .scope(crate::scope_invocation_evidence(
                            evidence,
                            crate::scope_invocation_bounds(bounds, async move {
                                if done {
                                    return None;
                                }
                                // EOF/error acknowledgement belongs to the same captured restriction scope as the returned stream body.
                                let next =
                                    match bounded_provider(attempt.as_mut(), source.next()).await {
                                        Ok(next) => next,
                                        Err(error) => {
                                            return Some((
                                                Err(error),
                                                (source, attempt, true, bounds, final_usage),
                                            ));
                                        }
                                    };
                                match next {
                                    Some(Ok(chunk)) => {
                                        // Only an explicit final receipt may become billing evidence; partial frames never release a bound.
                                        if chunk.is_final {
                                            final_usage = chunk.usage;
                                        }
                                        Some((
                                            Ok(chunk),
                                            (source, attempt, false, bounds, final_usage),
                                        ))
                                    }
                                    Some(Err(error)) => {
                                        let settlement =
                                            if let Some(attempt) = &mut attempt {
                                                attempt
                                            .settle(serde_json::json!({"error":error.to_string()}))
                                            .await
                                            } else {
                                                Ok(())
                                            };
                                        Some((
                                            Err(settlement.err().unwrap_or(error)),
                                            (source, attempt, true, bounds, final_usage),
                                        ))
                                    }
                                    None => {
                                        if let Some(admitted) = &mut attempt
                                            && let Err(error) = admitted
                                                .settle_stream(
                                                    provider.as_ref(),
                                                    final_usage.as_ref(),
                                                )
                                                .await
                                        {
                                            return Some((
                                                Err(error),
                                                (source, attempt, true, bounds, final_usage),
                                            ));
                                        }
                                        if let Err(error) = check_provider_result(
                                            attempt.as_ref().and_then(Attempt::admission),
                                        ) {
                                            return Some((
                                                Err(error),
                                                (source, attempt, true, bounds, final_usage),
                                            ));
                                        }
                                        None
                                    }
                                }
                            }),
                        ))
                        .await
                }
            },
        );
        Ok(Box::new(Box::pin(stream)))
    }
}

/// Installs one transparent admission layer before consumers freeze handles; ordinary calls remain unchanged.
pub fn managed_provider(provider: Arc<dyn LLMProvider>) -> Arc<dyn LLMProvider> {
    if provider.manages_invocation_admission() {
        provider
    } else {
        Arc::new(ManagedProvider { inner: provider })
    }
}

#[async_trait]
impl LLMProvider for ManagedProvider {
    fn image_destination(&self) -> Option<String> {
        self.inner.image_destination()
    }
    fn input_token_limit(&self) -> Option<u32> {
        self.inner.input_token_limit()
    }
    fn configured_model(&self) -> Option<&str> {
        self.inner.configured_model()
    }

    fn usage_origin(&self) -> ai_agents_core::usage::UsageOrigin {
        self.inner.usage_origin()
    }

    fn auxiliary_config(&self, max_tokens: u32) -> LLMConfig {
        self.inner.auxiliary_config(max_tokens)
    }

    fn uses_choice_for_routing(&self) -> bool {
        self.inner.uses_choice_for_routing()
    }

    fn validate_choice(&self, request: &ChoiceRequest<'_>) -> Result<(), LLMError> {
        self.inner.validate_choice(request)
    }

    fn manages_choice_admission(&self) -> bool {
        true
    }

    async fn choose(&self, request: &ChoiceRequest<'_>) -> Result<ChoiceDecision, LLMError> {
        managed_choice(self.inner.as_ref(), request).await
    }

    /// Each retry/fallback call enters separately; cached provider configuration stays owned by the inner adapter.
    async fn complete(
        &self,
        messages: &[ChatMessage],
        config: Option<&LLMConfig>,
    ) -> Result<LLMResponse, LLMError> {
        let mut attempt =
            Attempt::admit(self.inner.as_ref(), messages, config, None, false).await?;
        let result =
            bounded_provider(attempt.as_mut(), self.inner.complete(messages, config)).await?;
        if let Some(attempt) = &mut attempt {
            attempt
                .settle_response(self.inner.as_ref(), &result)
                .await?;
        }
        check_provider_result(attempt.as_ref().and_then(Attempt::admission))?;
        result
    }

    /// Native definitions are passed unchanged through the same attempt boundary as normal completion.
    async fn complete_with_tools(
        &self,
        messages: &[ChatMessage],
        config: Option<&LLMConfig>,
        request: &LLMToolRequest,
    ) -> Result<LLMResponse, LLMError> {
        let mut attempt =
            Attempt::admit(self.inner.as_ref(), messages, config, Some(request), false).await?;
        let result = bounded_provider(
            attempt.as_mut(),
            self.inner.complete_with_tools(messages, config, request),
        )
        .await?;
        if let Some(attempt) = &mut attempt {
            attempt
                .settle_response(self.inner.as_ref(), &result)
                .await?;
        }
        check_provider_result(attempt.as_ref().and_then(Attempt::admission))?;
        result
    }

    /// The attempt survives stream opening and settles only on EOF/error; dropping it retains uncertainty.
    async fn complete_stream(
        &self,
        messages: &[ChatMessage],
        config: Option<&LLMConfig>,
    ) -> Result<Box<dyn futures::Stream<Item = Result<LLMChunk, LLMError>> + Unpin + Send>, LLMError>
    {
        self.open_stream(messages, config, None).await
    }

    fn validate_image_generation(
        &self,
        request: &ai_agents_core::GenerationRequest<'_>,
    ) -> Result<(), LLMError> {
        self.inner.validate_image_generation(request)
    }

    async fn complete_images(
        &self,
        request: ai_agents_core::ImageRequest<'_>,
    ) -> Result<LLMResponse, LLMError> {
        let mut attempt = Self::admit_images().await?;
        let result =
            bounded_provider(attempt.as_mut(), self.inner.complete_images(request)).await?;
        if let Some(attempt) = &mut attempt {
            attempt
                .settle_response(self.inner.as_ref(), &result)
                .await?;
        }
        check_provider_result(attempt.as_ref().and_then(Attempt::admission))?;
        result
    }

    async fn stream_images(
        &self,
        request: ai_agents_core::ImageRequest<'_>,
    ) -> Result<ai_agents_core::ImageStream, LLMError> {
        let req = request.generation();
        self.open_stream(req.messages, req.config, Some(request))
            .await
    }

    /// Wrapper identity does not replace the underlying provider's public identity.
    fn provider_name(&self) -> &str {
        self.inner.provider_name()
    }
    // A compatibility check never starts a metered attempt.
    fn validate_generation(
        &self,
        request: &ai_agents_core::GenerationRequest<'_>,
    ) -> Result<ai_agents_core::GenerationSupport, LLMError> {
        self.inner.validate_generation(request)
    }

    // Reject an incompatible destination before reserving a blocking attempt.
    fn validate_blocking_stream_fallback(&self) -> Result<(), LLMError> {
        self.inner.validate_blocking_stream_fallback()
    }
    /// Capability probing is unchanged by invocation accounting.
    fn supports(&self, feature: LLMFeature) -> bool {
        self.inner.supports(feature)
    }
    /// Consumer-side wrapping is idempotent, including inherited and observed registries.
    fn manages_invocation_admission(&self) -> bool {
        true
    }
    fn priced_capability_identity(&self) -> Option<String> {
        self.inner.priced_capability_identity()
    }
    fn request_cost_bound(
        &self,
        request: &ProviderRequest<'_>,
    ) -> Result<Option<ProviderCostBound>, LLMError> {
        self.inner.request_cost_bound(request)
    }
    fn settle_request_cost(
        &self,
        bound: &ProviderCostBound,
        response: &LLMResponse,
    ) -> Result<Option<ProviderCostSettlement>, LLMError> {
        self.inner.settle_request_cost(bound, response)
    }

    fn settle_stream_request_cost(
        &self,
        bound: &ProviderCostBound,
        usage: Option<&ai_agents_core::TokenUsage>,
    ) -> Result<Option<ProviderCostSettlement>, LLMError> {
        self.inner.settle_stream_request_cost(bound, usage)
    }

    /// Tool choice remains a provider selection contract, never an execution grant.
    fn allows_prompt_tools(&self) -> bool {
        self.inner.allows_prompt_tools()
    }

    fn configured_tool_choice(&self) -> Option<ToolChoice> {
        self.inner.configured_tool_choice()
    }
    /// Native-choice readiness remains owned by the actual provider implementation.
    fn supports_tool_choice(&self, choice: &ToolChoice) -> bool {
        self.inner.supports_tool_choice(choice)
    }
    /// Run stops and closed branch-local restrictions prohibit new retry/backoff/fallback without stopping unrelated winning work.
    fn is_terminal_error(&self, error: &LLMError) -> bool {
        current_invocation_admission().is_some_and(|scope| scope.execution_stopped())
            || crate::validate_invocation_evidence().is_err()
            || crate::current_invocation_bounds().is_some_and(|bounds| bounds.remaining().is_zero())
            || self.inner.is_terminal_error(error)
    }
}
