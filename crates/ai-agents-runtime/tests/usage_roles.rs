//! Compare actual provider entries with retained role-specific observations.
use ai_agents_core::{
    ChatMessage, FinishReason, LLMChunk, LLMConfig, LLMError, LLMFeature, LLMProvider, LLMResponse,
    TokenUsage,
    usage::{self, UsageFields, UsageOrigin},
};
use ai_agents_observability::{ModelPricing, ObservabilityConfig, ObservabilityManager};
use ai_agents_runtime::{Agent, AgentBuilder, autonomy::*};
use async_trait::async_trait;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

struct Meter {
    model: &'static str,
    entries: AtomicUsize,
    limit: AtomicUsize,
}
impl Meter {
    fn new(model: &'static str) -> Arc<Self> {
        Arc::new(Self {
            model,
            entries: 0.into(),
            limit: 10000.into(),
        })
    }
}

#[async_trait]
impl LLMProvider for Meter {
    fn provider_name(&self) -> &str {
        "meter"
    }
    fn configured_model(&self) -> Option<&str> {
        Some(self.model)
    }
    fn usage_origin(&self) -> UsageOrigin {
        UsageOrigin::Mock
    }
    fn input_token_limit(&self) -> Option<u32> {
        Some(self.limit.load(Ordering::SeqCst) as u32)
    }
    fn supports(&self, _: LLMFeature) -> bool {
        false
    }
    async fn complete(
        &self,
        _: &[ChatMessage],
        _: Option<&LLMConfig>,
    ) -> Result<LLMResponse, LLMError> {
        self.entries.fetch_add(1, Ordering::SeqCst);
        usage::reported_model(self.model);
        let reply = match self.model {
            "summary-model" => {
                usage::observe(
                    UsageFields::reported(Some(120), None, None),
                    None,
                    None,
                    None,
                );
                return Ok(LLMResponse::new("Short batch", FinishReason::Stop));
            }
            "merge-model" => "Merged facts",
            "judge-model" => r#"{"overall_score":1.0}"#,
            _ => "answer",
        };
        Ok(LLMResponse::new(reply, FinishReason::Stop).with_usage(TokenUsage::new(50, 5)))
    }
    async fn complete_stream(
        &self,
        _: &[ChatMessage],
        _: Option<&LLMConfig>,
    ) -> Result<Box<dyn futures::Stream<Item = Result<LLMChunk, LLMError>> + Unpin + Send>, LLMError>
    {
        Err(LLMError::Other("unexpected stream".into()))
    }
}

#[tokio::test]
async fn compaction_main_and_validation_share_one_observation_per_model_entry() {
    let mut cfg = ObservabilityConfig {
        enabled: true,
        ..Default::default()
    };
    for model in ["main-model", "summary-model", "judge-model"] {
        cfg.cost.pricing.insert(
            format!("meter/{model}"),
            ModelPricing {
                input_per_1k: 0.001,
                output_per_1k: 0.002,
            },
        );
    }
    let manager = ObservabilityManager::new(cfg);
    let main = Meter::new("main-model");
    let summary = Meter::new("summary-model");
    let merge = Meter::new("merge-model");
    let judge = Meter::new("judge-model");
    let agent = Arc::new(
        AgentBuilder::from_yaml(
            r#"
name: Roles
system_prompt: Help.
llm:
  default: default
  router:
    memory: {summarize: short, merge: combine}
max_context_tokens: 10000
memory:
  type: compacting
  compress_at_context_percent: 80
  summarize_batch_size: 2
  max_recent_messages: 2
"#,
        )
        .unwrap()
        .llm_alias("default", main.clone())
        .llm_alias("short", summary.clone())
        .llm_alias("combine", merge.clone())
        .llm_alias("quality", judge.clone())
        .observability(manager.clone())
        .build()
        .unwrap(),
    );
    let budget = ai_agents_runtime::SharedBudget::new(ai_agents_runtime::SharedBudgetLimits {
        max_llm_calls: Some(100),
        ..Default::default()
    })
    .unwrap();
    for n in 0..4 {
        budget
            .scope(agent.chat(&format!("{n} {}", "한".repeat(200))))
            .await
            .unwrap();
    }
    main.limit.store(900, Ordering::SeqCst);
    budget
        .scope(agent.chat("Summarize the decision"))
        .await
        .unwrap();
    main.limit.store(10000, Ordering::SeqCst);
    let config = serde_yaml::from_str(
        r#"
enabled: true
max_turns: 1
max_llm_calls: 3
completion: {judge: {llm: quality, criteria: [Correctness]}}
"#,
    )
    .unwrap();
    let store =
        Arc::new(ScopedTaskRunStore::in_memory(agent.info().id, None, "roles".into()).unwrap());
    let runner =
        AutonomyRunner::try_new(agent, config, Default::default(), store, "roles".into()).unwrap();
    let run = budget
        .scope(runner.run("Answer and verify.", None))
        .await
        .unwrap()
        .run;
    assert_eq!(run.status, TaskRunStatus::Completed);
    let report = manager.provider_usage();
    let mut total = 0;
    for (provider, label) in [
        (&main, "main_response"),
        (&summary, "summarization"),
        (&merge, "summary_merge"),
        (&judge, "validation_judge"),
    ] {
        let n = provider.entries.load(Ordering::SeqCst);
        assert!(n > 0, "{}", provider.model);
        total += n;
        assert_eq!(report.by_purpose[label].calls, n as u64);
        let calls: Vec<_> = report.calls.iter().filter(|r| r.purpose == label).collect();
        assert_eq!(calls.len(), n);
        for call in calls {
            assert_eq!(call.requested_model.as_deref(), Some(provider.model));
            if label == "summary_merge" {
                assert!(call.pricing_key.is_none());
            }
            if label == "summarization" {
                assert_eq!(call.details.fields.input.unwrap().value, 120);
                assert!(call.details.partial_usage);
            }
        }
    }
    assert_eq!(budget.snapshot().llm_calls, total as u64);
    assert_eq!(report.total.calls, total as u64);
    assert_eq!(report.simulation.calls, total as u64);
    assert_eq!(report.provider.calls, 0);
    assert_eq!(report.judge.calls, 0);
    assert_eq!(report.agent.calls, total as u64);
}
