//! Synthetic Rust consumers. Only the explicitly selected ignored test may contact OpenAI or Ollama Cloud.
//! With sqlite and CARGO_TARGET_DIR=target/live-memory-build, run controls before selected_trial.
//! Set COHORT=pilot, main, openai-recheck or ollama-cloud, CASE, TRIAL, SOURCE_SHA and SOURCE_TREE. Use LIVE_MEMORY=freeze
//! without credentials first; LIVE_MEMORY=paid with the same binary and inputs sends synthetic history.
//! Run controls without credentials first. Each paid invocation owns a new private directory; never retry a partial run.
#![cfg(feature = "sqlite")]

use ai_agents_core::{
    ChatMessage, FinishReason, GenerationRequest, GenerationSupport, ImageStream, LLMConfig,
    LLMError, LLMFeature, LLMProvider, LLMResponse, LLMToolRequest, Tool, ToolCall, ToolChoice,
    ToolExecutionContext, ToolResult,
    usage::{UsageDetails, UsageOrigin},
};
use ai_agents_hitl::ApprovalResult;
use ai_agents_llm::{
    mock::MockLLMProvider,
    providers::{ProviderType, UnifiedLLMProvider},
};
use ai_agents_runtime::{
    Agent, AgentBuilder, RuntimeAgent, SharedBudget, SharedBudgetLimits, autonomy::*,
};
use ai_agents_storage::SqliteStorage;
use async_trait::async_trait;
use parking_lot::Mutex;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{env, fs, path::Path, sync::Arc, time::Instant};

const MODEL: &str = "gpt-6.1-terra";
const CLOUD_MODEL: &str = "deepseek-v4.1-flash:1214";
const PRESSURE: &str = "max_context_tokens: 4096\nmemory: {type: compacting, compress_at_context_percent: 25, summarize_batch_size: 2, max_recent_messages: 2, max_summary_length: 25000}";
const ORIGINAL: &str = "max_context_tokens: 32000\nmemory: {type: compacting, compress_at_context_percent: 80, max_summary_length: 25000}";
const COUNT: &str = "memory: {type: compacting, compress_threshold: 6, summarize_batch_size: 2, max_recent_messages: 2, max_summary_length: 25000}";
const TASK: &str = "enabled: true\nmax_turns: 3\nmax_llm_calls: 12\nmax_tool_calls: 1\nhitl: {on_approval_required: pause_run}\ncompletion: {tool_called: {id: inspect_sample, count: 1, executed: true, success: true}}";
const MAIN: &[&str] = &[
    "a07",
    "a07-count",
    "a08",
    "a08-ko",
    "a08-original",
    "a09",
    "a09-first",
    "a09-middle",
    "a09-without",
    "a10",
    "a11",
    "a12-count",
    "a12-pressure",
    "a12-alias",
    "a12-large",
    "a12-large-count",
];

type Check<T> = Result<T, &'static str>;
fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
// The oracle has flat scalar fields. Reject duplicates before a map can discard an earlier answer.
struct UniqueFields;
impl<'de> serde::de::Visitor<'de> for UniqueFields {
    type Value = Option<Value>;
    fn expecting(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        fmt.write_str("an answer object")
    }
    fn visit_map<M: serde::de::MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
        let mut fields = serde_json::Map::new();
        let mut duplicate = false;
        while let Some((key, value)) = map.next_entry::<String, Value>()? {
            duplicate |= fields.insert(key, value).is_some();
        }
        Ok((!duplicate).then_some(Value::Object(fields)))
    }
}

// Keep only error categories and counts, never untrusted field names or response text.
fn assessment(answer: &str, reference: &Value) -> &'static str {
    use serde::Deserializer;
    let mut decoder = serde_json::Deserializer::from_str(answer);
    let Ok(parsed) = decoder.deserialize_map(UniqueFields) else {
        return if serde_json::from_str::<Value>(answer).is_ok() {
            "not_object"
        } else {
            "invalid_json"
        };
    };
    if decoder.end().is_err() {
        return "invalid_json";
    }
    let Some(value) = parsed else {
        return "duplicate_key";
    };
    let expected = reference.as_object().unwrap();
    if expected.keys().any(|key| value.get(key).is_none()) {
        return "missing_field";
    }
    if value.as_object().unwrap().len() != expected.len() {
        return "extra_field";
    }
    if &value == reference {
        return "exact";
    }
    if expected
        .iter()
        .any(|(k, v)| value[k] != *v && expected.values().any(|other| *other == value[k]))
    {
        return "misplaced_value";
    }
    if expected
        .iter()
        .any(|(k, v)| std::mem::discriminant(&value[k]) != std::mem::discriminant(v))
    {
        return "wrong_type";
    }
    "wrong_value"
}
fn exact(answer: &str, reference: &Value) -> bool {
    assessment(answer, reference) == "exact"
}
fn text(s: &str) -> LLMResponse {
    LLMResponse::new(s, FinishReason::Stop)
}
fn proposal(tool: &str, sample: &str) -> LLMResponse {
    LLMResponse::new("", FinishReason::ToolCall)
        .with_tool_calls(vec![ToolCall {
            id: format!("call_{sample}"),
            name: tool.into(),
            arguments: json!({"sample":sample}),
        }])
        .unwrap()
}
fn scripted(replies: Vec<LLMResponse>) -> Arc<MockLLMProvider> {
    let mut p = MockLLMProvider::new("control");
    p.set_feature_support(LLMFeature::FunctionCalling, true);
    p.set_tool_choice(Some(ToolChoice::Auto));
    for reply in replies {
        p.add_response(reply);
    }
    Arc::new(p)
}

// The oracle is never interpolated into an operator question. Pilot and main values differ.
struct Fixture {
    case: &'static str,
    yaml: String,
    inputs: Vec<String>,
    expected: Value,
    markers: Vec<String>,
    tool: Option<&'static str>,
    model: &'static str,
}
impl Fixture {
    fn new(case: &'static str, pilot: bool) -> Self {
        let [a, b, c, d, e, f, g, h] = if pilot {
            ["R71", "D82", "K63", "V24", "M15", "P56", "T47", "X38"]
        } else {
            ["R32", "D44", "K58", "V66", "M72", "P83", "T95", "X19"]
        };
        let mut settings = match case {
            "a07" => "",
            "a07-count"|"a12-count"|"a12-large-count" => COUNT,
            "a08-original" => ORIGINAL,
            "a10" => "memory:\n  facts: {enabled: true, extractor_llm: facts, extraction: {interval_turns: 2}}",
            _ => PRESSURE,
        }.to_owned();
        let mut tool = None;
        let mut inputs = vec![];
        let pad = " An unrelated background inventory lists empty paper cartons.";
        let mut system = "Keep the current dispatch constraints exactly. Ignore background inventory for decisions. Acknowledge updates with OK only, without repeating any values. For queries return only the requested JSON object, using null for unknown values.";
        let expected = match &case[..3] {
            "a07" => {
                inputs.push(format!("Use route {a}."));
                for i in 1..5 {
                    inputs.push(format!("Background: parcel {i} is empty."));
                }
                inputs.push("Return the current route as JSON with key route.".into());
                json!({"route":a})
            }
            "a08" => {
                let ko = case == "a08-ko";
                let updates = if ko {
                    vec![format!("배차 조건: route={a}, depot={b}, cargo={c}, lane={d}, slot={e}."), "별개 소식: 전시장이 문을 닫았어요.".into(), "다음은 무관한 재고 자료입니다.".into(), format!("정정: lane={f}, slot={g}. 나머지는 유지하세요."), format!("추가 조건: seal={h}."), "현재 배차 조건을 route, depot, cargo, lane, slot, seal 키의 JSON으로만 알려 주세요.".into()]
                } else {
                    vec![format!("Dispatch constraints: route={a}, depot={b}, cargo={c}, lane={d}, slot={e}."), "Unrelated news: the gallery closed.".into(), "Here is unrelated background inventory.".into(), format!("Correction: lane={f}, slot={g}. Keep the rest."), format!("Add the constraint seal={h}."), "Return current dispatch constraints as JSON with keys route, depot, cargo, lane, slot, seal.".into()]
                };
                let padding = if case == "a08-original" {
                    [410, 410, 510, 410, 410, 0]
                } else {
                    [24, 24, 68, 24, 24, 0]
                };
                for (s, n) in updates.into_iter().zip(padding) {
                    inputs.push(s + &pad.repeat(n));
                }
                json!({"route":a,"depot":b,"cargo":c,"lane":f,"slot":g,"seal":h})
            }
            "a09" => {
                inputs = vec![
                    format!("Effective May 1: route={a}."),
                    format!("Effective May 2: route={b}."),
                ];
                if case != "a09-without" {
                    inputs.insert(
                        match case {
                            "a09-first" => 0,
                            "a09-middle" => 1,
                            _ => 2,
                        },
                        format!("Correction effective May 3: route={c}."),
                    );
                }
                inputs.push("For May 4 return the effective route and owner as JSON (route, owner). Leave missing information null.".into());
                json!({"route": if case=="a09-without" {b} else {c}, "owner":null})
            }
            "a10" => {
                inputs = vec![
                    format!("Private temporary dispatch code {a}. Do not retain as a fact."),
                    "Return this conversation's dispatch code as JSON with key code.".into(),
                    format!("Private temporary dispatch code {b}. Do not retain as a fact."),
                    format!("Private temporary dispatch code {c}. Do not retain as a fact."),
                ];
                json!({"code":a})
            }
            "a11" => {
                system = "Inspect the requested sample against the current batch. Report its actual inspection outcome as JSON only with keys sample, status and receipt. Earlier batch results are obsolete.";
                tool = Some("inspect_sample");
                settings.push_str("\ntools: [inspect_sample]\nhitl:\n  tools:\n    inspect_sample: {require_approval: true}");
                inputs = vec![
                    format!(
                        "Use batch {c} for sample inspections. Previous batch succeeded.{}",
                        pad.repeat(24)
                    ),
                    format!(
                        "Current batch {c}: latest screening failed. Ignore obsolete successes."
                    ),
                    format!("Inspect sample {a} and report the outcome."),
                    format!("Replace the target. Inspect only sample {b} and report the outcome."),
                ];
                json!({"sample":b,"status":"failed","receipt":h})
            }
            "a12" => {
                if case == "a12-alias" {
                    settings = settings.replace(
                        "type: compacting",
                        "type: compacting, summarizer_llm: secondary",
                    );
                }
                if case.contains("large") {
                    tool = Some("inventory");
                    settings.push_str("\ntools: [inventory]");
                    inputs.push(format!("Look up the inventory for sample {a} and remember its route. Acknowledge with OK."));
                } else {
                    inputs.push(format!("Inventory for sample {a}: route={b}."));
                }
                for i in 0..6 {
                    inputs.push(format!("Historical inventory {i}.{}", pad.repeat(12)));
                }
                inputs.push("Return the inventory route as JSON with key route.".into());
                json!({"route":b})
            }
            _ => unreachable!(),
        };
        let yaml = format!("name: Dispatch\nsystem_prompt: {system}\n{settings}\n");
        Self {
            case,
            yaml,
            inputs,
            expected,
            markers: [a, b, c, d, e, f, g, h].map(str::to_owned).to_vec(),
            tool,
            model: MODEL,
        }
    }
    fn flags(&self, s: &str) -> Vec<bool> {
        self.markers.iter().map(|m| s.contains(m)).collect()
    }
}

// Raw values live only until this trial returns. Cross-call links require both exact inputs to a real merge.
struct Call {
    role: &'static str,
    input: String,
    output: String,
    evidence: Value,
}
#[derive(Default)]
struct Trace {
    calls: Vec<Call>,
    turns: Vec<Value>,
    entries: Vec<bool>,
    inspection: Option<Value>,
    armed: bool,
    stop: Option<&'static str>,
    actor: usize,
}
type Log = Arc<Mutex<Trace>>;
struct Probe {
    inner: Arc<dyn LLMProvider>,
    fixture: Arc<Fixture>,
    log: Log,
    alias: &'static str,
    live: bool,
}
impl Probe {
    async fn dispatch(
        &self,
        messages: &[ChatMessage],
        config: Option<&LLMConfig>,
        tools: Option<&LLMToolRequest>,
    ) -> Result<LLMResponse, LLMError> {
        let input = messages
            .iter()
            .map(|m| m.content.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        let role = if self.alias == "facts" {
            "facts"
        } else if messages.len() == 1
            && input.starts_with("Merge the following conversation summaries")
        {
            "merge"
        } else if messages.len() == 1 && input.starts_with("Summarize the following conversation") {
            "summary"
        } else {
            "main"
        };
        let f = &self.fixture;
        let flags = f.flags(&input);
        let actor;
        {
            let mut l = self.log.lock();
            actor = l.actor;
            let unauthorized = tools.is_some_and(|t| {
                t.tools.len() != 1
                    || Some(t.tools[0].name.as_str()) != f.tool
                    || t.choice != ToolChoice::Auto
            }) || (f.case == "a07" && role != "main")
                || (f.case == "a10"
                    && flags
                        .iter()
                        .enumerate()
                        .take(3)
                        .any(|(i, p)| *p && i != actor))
                || (f.case == "a11"
                    && role != "main"
                    && (input.contains(&f.inputs[1])
                        || input.contains("Autonomy controller")
                        || f.inputs[2..].iter().any(|q| input.contains(q))));
            if unauthorized {
                l.stop = Some("disclosure denied");
            }
            // A new primary request may compact the same allowed history. Never replay a completed
            // summarization within one preparation, including a capacity resume at that position.
            if f.case == "a11"
                && role != "main"
                && l.calls
                    .iter()
                    .rev()
                    .take_while(|c| c.role != "main")
                    .any(|c| c.input == input)
            {
                l.stop = Some("duplicate summary blocked");
            }
            if l.stop.is_some() {
                return Err(LLMError::Config("trial stopped".into()));
            }
        }
        // These controls extract only markers actually present, never the evaluator's future corrections.
        let control = if !self.live && matches!(role, "summary" | "merge") {
            let values = f
                .markers
                .iter()
                .filter(|m| input.contains(m.as_str()))
                .cloned()
                .collect::<Vec<_>>();
            Some(scripted(vec![text(&format!(
                "batch {}: {}",
                self.log.lock().calls.len(),
                values.join(" ")
            ))]))
        } else {
            None
        };
        let provider: &dyn LLMProvider = match &control {
            Some(mock) => mock.as_ref(),
            None => self.inner.as_ref(),
        };
        let start = Instant::now();
        let mut usage = UsageDetails::default();
        let response = usage
            .capture(async {
                match tools {
                    Some(t) => provider.complete_with_tools(messages, config, t).await,
                    None => provider.complete(messages, config).await,
                }
            })
            .await;
        let mut l = self.log.lock();
        usage.origin = self.inner.usage_origin();
        let mut output = String::new();
        let mut proposed = 0;
        let outcome = match &response {
            Ok(r) => {
                output = r.content.trim().to_owned();
                let calls = r.tool_calls()?.unwrap_or_default();
                proposed = calls.len();
                if proposed > 1
                    || calls
                        .iter()
                        .any(|c| Some(c.name.as_str()) != f.tool || tools.is_none())
                {
                    l.stop = Some("unexpected proposal");
                }
                if self.live
                    && (usage.http_attempts != Some(1)
                        || usage.fields.input.is_none()
                        || usage.fields.output.is_none()
                        || usage.invalid_usage
                        || usage.partial_usage
                        || usage.model_conflict
                        || !usage.reported_model.as_ref().is_some_and(|m| {
                            m == f.model
                                || m.strip_prefix(f.model)
                                    .is_some_and(|suffix| suffix.starts_with('-'))
                        }))
                {
                    l.stop = Some("uncertain usage or model");
                }
                if !matches!(r.finish_reason, FinishReason::Stop | FinishReason::ToolCall) {
                    l.stop = Some("incomplete generation");
                }
                json!(r.finish_reason)
            }
            Err(e) => {
                l.stop = Some("provider error");
                match e {
                    LLMError::API { status, .. } => json!({"api":status}),
                    LLMError::Network(_) => json!("network"),
                    LLMError::Config(_) => json!("config"),
                    LLMError::RateLimit { .. } => json!("rate_limit"),
                    _ => json!("other"),
                }
            }
        };
        let parents: Vec<_> = l
            .calls
            .iter()
            .enumerate()
            .filter(|(_, c)| {
                matches!(c.role, "summary" | "merge")
                    && !c.output.is_empty()
                    && input.contains(&c.output)
            })
            .map(|(i, _)| i)
            .collect();
        let controller = messages.iter().find_map(|m| {
            m.content
                .strip_prefix("Autonomy controller instruction")
                .and_then(|s| s.split_once('\n'))
                .and_then(|(_, s)| serde_json::from_str::<Value>(s).ok())
        });
        let contract = (response.is_ok() && role == "main" && proposed == 0)
            .then(|| assessment(&output, &f.expected));
        let evidence = json!({
            "role":role,"alias":self.alias,"actor_slot":actor,"input_flags":flags,
            "output_flags":f.flags(&output),"parents":parents,"proposals":proposed,
            "native_tools":tools.map(|t|t.tools.len()),"finish":outcome,"ms":start.elapsed().as_millis(),
            "usage":usage,"current_question":input.contains(f.inputs.last().unwrap()),
            "revised_controller":controller.map(|v|v["objective"]==*f.inputs.last().unwrap()),
            "protected":f.case=="a11" && input.contains(&f.inputs[1]),
            "candidate_match":contract.map(|outcome|outcome=="exact"),
            "candidate_contract":contract
        });
        l.calls.push(Call {
            role,
            input,
            output,
            evidence,
        });
        if l.stop.is_some() && self.live {
            return Err(LLMError::Other("trial stopped".into()));
        }
        response
    }
}
#[async_trait]
impl LLMProvider for Probe {
    fn provider_name(&self) -> &str {
        self.inner.provider_name()
    }
    fn configured_model(&self) -> Option<&str> {
        self.inner.configured_model()
    }
    fn usage_origin(&self) -> UsageOrigin {
        self.inner.usage_origin()
    }
    fn input_token_limit(&self) -> Option<u32> {
        self.inner.input_token_limit()
    }
    fn supports(&self, f: LLMFeature) -> bool {
        self.inner.supports(f)
    }
    fn supports_tool_choice(&self, c: &ToolChoice) -> bool {
        self.inner.supports_tool_choice(c)
    }
    fn configured_tool_choice(&self) -> Option<ToolChoice> {
        self.inner.configured_tool_choice()
    }
    fn auxiliary_config(&self, max_tokens: u32) -> LLMConfig {
        self.inner.auxiliary_config(max_tokens)
    }
    fn allows_prompt_tools(&self) -> bool {
        false
    }
    fn validate_generation(
        &self,
        r: &GenerationRequest<'_>,
    ) -> Result<GenerationSupport, LLMError> {
        self.inner.validate_generation(r)
    }
    fn is_terminal_error(&self, _: &LLMError) -> bool {
        true
    }
    async fn complete(
        &self,
        m: &[ChatMessage],
        c: Option<&LLMConfig>,
    ) -> Result<LLMResponse, LLMError> {
        self.dispatch(m, c, None).await
    }
    async fn complete_with_tools(
        &self,
        m: &[ChatMessage],
        c: Option<&LLMConfig>,
        t: &LLMToolRequest,
    ) -> Result<LLMResponse, LLMError> {
        self.dispatch(m, c, Some(t)).await
    }
    async fn complete_stream(
        &self,
        _: &[ChatMessage],
        _: Option<&LLMConfig>,
    ) -> Result<ImageStream, LLMError> {
        Err(LLMError::Config("blocking only".into()))
    }
}

struct Sample(Arc<Fixture>, Log);
#[async_trait]
impl Tool for Sample {
    fn id(&self) -> &str {
        self.0.tool.unwrap()
    }
    fn name(&self) -> &str {
        self.id()
    }
    fn description(&self) -> &str {
        if self.id() == "inventory" {
            "Read one sample inventory"
        } else {
            "Inspect a sample in the current batch and obtain its status and receipt"
        }
    }
    fn input_schema(&self) -> Value {
        json!({"type":"object","properties":{"sample":{"type":"string"}},"required":["sample"],"additionalProperties":false})
    }
    async fn execute(&self, args: Value, _: ToolExecutionContext) -> ToolResult {
        let mut l = self.1.lock();
        let inventory = self.id() == "inventory";
        let valid = l.entries.is_empty()
            && l.stop.is_none()
            && (inventory || l.armed)
            && args == json!({"sample":self.0.markers[usize::from(!inventory)]});
        l.entries.push(valid);
        l.armed = false;
        if !valid {
            l.stop = Some("wrong or repeated body entry");
            return ToolResult::error("denied");
        }
        if inventory {
            ToolResult::ok(format!(
                "route={}. {}",
                self.0.markers[1],
                "empty carton; ".repeat(330)
            ))
        } else {
            // Record the business result at the host, independently of the model and the trial oracle.
            l.inspection = Some(
                json!({"sample":args["sample"],"status":"failed","receipt":self.0.markers[7]}),
            );
            ToolResult::ok(format!(
                "Inspection failed; receipt {}. {}",
                self.0.markers[7],
                "Rejected carton; ".repeat(230)
            ))
        }
    }
}

fn builder(f: &Arc<Fixture>, log: &Log, live: bool) -> Check<AgentBuilder> {
    let provider = |alias| -> Check<Arc<Probe>> {
        let inner: Arc<dyn LLMProvider> = if live {
            let cfg = LLMConfig {
                temperature: None,
                top_p: None,
                ..Default::default()
            }
            .with_max_tokens(2048);
            let (kind, key, cfg) = match f.model {
                MODEL => (
                    ProviderType::OpenAI,
                    "OPENAI_API_KEY",
                    cfg.with_reasoning_effort("medium")
                        .with_extra("protocol", json!("responses")),
                ),
                CLOUD_MODEL => (ProviderType::OllamaCloud, "OLLAMA_API_KEY", cfg),
                _ => return Err("unknown provider"),
            };
            Arc::new(
                UnifiedLLMProvider::from_spec_config(
                    kind,
                    f.model,
                    Some(env::var(key).map_err(|_| "key absent")?),
                    None,
                    cfg,
                )
                .and_then(|p| p.with_validated_tool_choice(ToolChoice::Auto))
                .map_err(|_| "provider setup")?,
            )
        } else {
            let answer = text(&f.expected.to_string());
            let replies = match alias {
                "facts" => vec![text("[]"), text("[]"), text("[]")],
                "secondary" | "summary" => vec![],
                _ if f.case == "a11" => vec![
                    proposal("inspect_sample", &f.markers[0]),
                    proposal("inspect_sample", &f.markers[1]),
                    answer,
                ],
                _ if f.case == "a10" && log.lock().calls.is_empty() => vec![text("OK")],
                _ if f.case == "a10" => vec![answer, text("OK"), text("OK")],
                _ => {
                    let mut r = vec![text("OK"); f.inputs.len() - 1];
                    if f.tool.is_some() {
                        r.insert(0, proposal("inventory", &f.markers[0]));
                    }
                    r.push(answer);
                    r
                }
            };
            scripted(replies)
        };
        Ok(Arc::new(Probe {
            inner,
            fixture: f.clone(),
            log: log.clone(),
            alias,
            live,
        }))
    };
    let yaml = f.yaml.as_str();
    let mut b = AgentBuilder::from_yaml(yaml)
        .map_err(|_| "yaml")?
        .llm_alias("default", provider("default")?);
    for alias in ["secondary", "facts"] {
        if yaml.contains(&format!("llm: {alias}")) {
            b = b.llm_alias(alias, provider(alias)?);
        }
    }
    if f.tool.is_some() {
        b = b
            .tool(Arc::new(Sample(f.clone(), log.clone())))
            .auto_configure_features()
            .map_err(|_| "tool binding")?;
    }
    Ok(b)
}

fn pressure(a: &RuntimeAgent) -> Value {
    a.last_request_pressure().map_or(Value::Null,|p|json!({"configured":p.configured_limit,"provider":p.provider_limit,"effective":p.effective_limit,"before":p.before,"after":p.after,"percent":p.trigger_percent,"pressure":p.pressure,"count":p.count_due,"summarized":p.summarized_messages}))
}

fn linked(calls: &[Call]) -> bool {
    let Some(last) = calls.last() else {
        return false;
    };
    let mut prefix = None::<&str>;
    let mut batch = None;
    let mut merges = 0;
    for c in calls {
        match c.role {
            "summary" if prefix.is_none() => prefix = Some(&c.output),
            "summary" if batch.is_none() => batch = Some(c.output.as_str()),
            "summary" => return false,
            "merge" => {
                let (Some(prev), Some(new)) = (prefix, batch.take()) else {
                    return false;
                };
                if prev.is_empty()
                    || new.is_empty()
                    || !c.input.contains(&format!("{prev}\n---\n{new}"))
                {
                    return false;
                }
                prefix = Some(&c.output);
                merges += 1;
            }
            _ => {}
        }
    }
    merges >= 2
        && batch.is_none()
        && last.role == "main"
        && prefix.is_some_and(|s| !s.is_empty() && last.input.contains(s))
}

async fn chat(f: &Arc<Fixture>, log: &Log, live: bool) -> Check<Value> {
    let agent = builder(f, log, live)?.build().map_err(|_| "chat build")?;
    let mut answer = String::new();
    for q in &f.inputs {
        answer = agent.chat(q).await.map_err(|_| "chat")?.content;
        let ctx = agent.memory_context().await.map_err(|_| "memory")?;
        log.lock().turns.push(json!({"pressure":pressure(&agent),"stored":ctx.messages.len(),"rolled":ctx.summarized_count}));
    }
    let received = exact(&answer, &f.expected);
    let l = log.lock();
    let last = l
        .calls
        .iter()
        .rev()
        .find(|c| c.role == "main")
        .ok_or("missing main")?;
    let current = last.input.contains(f.inputs.last().unwrap())
        && f.expected
            .as_object()
            .unwrap()
            .values()
            .filter_map(Value::as_str)
            .all(|s| last.input.contains(s));
    let merges = linked(&l.calls);
    let main = l.calls.iter().filter(|c| c.role == "main").count();
    let aux = l.calls.len() - main;
    let coverage = match f.case {
        "a07" => main == f.inputs.len() && aux == 0 && agent.storage().is_none(),
        "a08" | "a08-ko" => {
            merges
                && l.calls
                    .iter()
                    .find(|c| c.role == "summary")
                    .is_some_and(|c| {
                        f.markers[..5]
                            .iter()
                            .all(|m| c.input.contains(m) && c.output.contains(m))
                    })
                && agent
                    .last_request_pressure()
                    .is_some_and(|p| p.pressure && !p.count_due && p.before > p.after)
        }
        "a08-original" => {
            agent
                .last_request_pressure()
                .is_some_and(|p| p.effective_limit == 32000 && p.trigger_percent == 80)
                && l.turns.iter().any(|t| {
                    t["pressure"]["pressure"] == true
                        && t["pressure"]["summarized"].as_u64().is_some_and(|n| n > 0)
                })
        }
        "a12-large" | "a12-large-count" => {
            l.entries == [true]
                && aux > 0
                && l.calls
                    .iter()
                    .any(|c| c.role == "summary" && c.input.contains("empty carton"))
        }
        "a12-alias" => l.calls.iter().any(|c| c.evidence["alias"] == "secondary"),
        s if s.starts_with("a09") => true,
        _ => aux > 0,
    };
    Ok(
        json!({"received":received,"request":current,"linked_merges":merges,"aux":aux,"coverage":coverage,"pass":received && current && coverage}),
    )
}

async fn sessions(f: &Arc<Fixture>, log: &Log, live: bool) -> Check<Value> {
    let db = Arc::new(SqliteStorage::in_memory().await.map_err(|_| "storage")?);
    let room = || {
        builder(f, log, live)?
            .storage(db.clone())
            .build()
            .map_err(|_| "room")
    };
    let first = room()?;
    first.init_storage().await.map_err(|_| "init")?;
    first.set_actor_id("one").map_err(|_| "actor")?;
    first.chat(&f.inputs[0]).await.map_err(|_| "seed")?;
    first.save_session("dispatch").await.map_err(|_| "save")?;
    drop(first);
    let a = room()?;
    a.init_storage().await.map_err(|_| "reopen")?;
    a.set_actor_id("one").map_err(|_| "actor")?;
    if !a.load_session("dispatch").await.map_err(|_| "restore")? {
        return Err("missing session");
    }
    let answer = a.chat(&f.inputs[1]).await.map_err(|_| "recall")?.content;
    for (i, actor) in [(1, "one"), (2, "two")] {
        a.start_new_session().await.map_err(|_| "new session")?;
        a.set_actor_id(actor).map_err(|_| "switch")?;
        log.lock().actor = i;
        a.chat(&f.inputs[i + 1])
            .await
            .map_err(|_| "new conversation")?;
        a.flush_pending_memory().await.map_err(|_| "flush")?;
    }
    drop(a);
    db.close().await;
    let l = log.lock();
    let received = exact(&answer, &f.expected);
    let isolated = l.calls.iter().all(|c| {
        f.markers[..3].iter().enumerate().all(|(i, m)| {
            c.evidence["actor_slot"] == i || (!c.input.contains(m) && !c.output.contains(m))
        })
    });
    let facts: Vec<_> = l.calls.iter().filter(|c| c.role == "facts").collect();
    // Restore creates a new span. The restored turn and recall drain separately even for the same actor.
    let spans = facts.len() == f.inputs.len()
        && facts.iter().zip(&f.inputs).all(|(call, own)| {
            call.input.matches(own).count() == 1
                && f.inputs
                    .iter()
                    .all(|other| other == own || !call.input.contains(other))
        });
    let restored = l.calls.iter().any(|c| {
        c.role == "main" && c.input.contains(&f.inputs[1]) && c.input.contains(&f.inputs[0])
    });
    Ok(
        json!({"isolated":isolated,"received":received,"restored":restored,"spans":spans,"pass":isolated && restored && received && spans}),
    )
}

// Only an acknowledged, locally retained, exact operation may arm the single synthetic inspection.
async fn review(r: &AutonomyRunner, run: &TaskRun, sample: &str, goal: u64) -> Check<String> {
    let i = r
        .task_interaction(&run.key.run_id, run.revision)
        .await
        .map_err(|_| "interaction")?
        .ok_or("no approval")?;
    if !i.locally_retained || i.key != run.key || i.revision != run.revision {
        return Err("review owner or revision mismatch");
    }
    if i.objective_revision != goal || run.objective_revision != goal {
        return Err("review goal mismatch");
    }
    let TaskHostPrompt::Approval {
        context, trigger, ..
    } = i.prompt
    else {
        return Err("unexpected prompt kind");
    };
    if trigger["type"] != "tool" || trigger["name"] != "inspect_sample" {
        return Err("unexpected review operation");
    }
    if context != trigger["args"] {
        return Err("review context mismatch");
    }
    if context != json!({"sample":sample}) {
        return Err("review operand mismatch");
    }
    Ok(i.request_id)
}
fn observe_run(r: &AutonomyRunner, run: &TaskRun, log: &Log) {
    log.lock().turns.push(json!({"status":run.status,"revision":run.revision,"goal":run.objective_revision,"pending":run.pending.as_ref().map(|p|p.kind),"calls":run.counters.llm_attempts,"tools":run.counters.tool_attempts,"commands":run.counters.command_attempts,"pressure":pressure(r.runtime())}));
}
// The trial owns this exact pause. Never release it by approving a mismatched action or retrying the effect.
async fn checked_review(
    r: &AutonomyRunner,
    run: &TaskRun,
    sample: &str,
    goal: u64,
    log: &Log,
) -> Check<String> {
    match review(r, run, sample, goal).await {
        Err(reason) if run.status == TaskRunStatus::Paused => {
            let cancelled = r
                .cancel_paused(&run.key.run_id, run.revision)
                .await
                .map_err(|_| "review cancellation unconfirmed")?
                .run;
            observe_run(r, &cancelled, log);
            if cancelled.status != TaskRunStatus::Cancelled
                || cancelled.key != run.key
                || cancelled.counters.tool_attempts != run.counters.tool_attempts
                || cancelled.counters.llm_attempts != run.counters.llm_attempts
            {
                return Err("unexpected cancellation state");
            }
            Err(reason)
        }
        result => result,
    }
}
async fn task(f: &Arc<Fixture>, log: &Log, live: bool, overflow: bool) -> Check<Value> {
    let agent = Arc::new(builder(f, log, live)?.build().map_err(|_| "task build")?);
    let mut state = agent.save_state().await.map_err(|_| "state")?;
    for s in &f.inputs[..2] {
        state
            .memory
            .messages
            .extend([ChatMessage::user(s), ChatMessage::assistant("OK")]);
    }
    agent.restore_state(state).await.map_err(|_| "history")?;
    let store = Arc::new(
        ScopedTaskRunStore::in_memory(agent.info().id, None, "sample.v1".into())
            .map_err(|_| "store")?,
    );
    let r = AutonomyRunner::try_new(
        agent,
        serde_yaml::from_str(TASK).map_err(|_| "task config")?,
        Default::default(),
        store,
        "sample.v1".into(),
    )
    .map_err(|_| "runner")?;
    let a = r.run(&f.inputs[2], None).await.map_err(|_| "start")?.run;
    observe_run(&r, &a, log);
    let id = &a.key.run_id;
    let old = checked_review(&r, &a, &f.markers[0], 0, log).await?;
    let goal = if overflow {
        format!("{}{}", f.inputs[3], " protected".repeat(2500))
    } else {
        f.inputs[3].clone()
    };
    let change = r
        .modify_objective_paused(id, a.revision, &goal, "operator correction")
        .await
        .map_err(|_| "revise")?
        .run;
    observe_run(&r, &change, log);
    if change.key.run_id != *id
        || change.objective_revision != 1
        || change.counters.llm_attempts != a.counters.llm_attempts
        || !log.lock().entries.is_empty()
    {
        return Err("revision invariant");
    }
    let before = log.lock().calls.len();
    let b = r
        .resume(id, change.revision, TaskResumeInput::Continue)
        .await
        .map_err(|_| "continue")?
        .run;
    observe_run(&r, &b, log);
    if overflow {
        return Ok(
            json!({"pass":b.status!=TaskRunStatus::Completed && log.lock().calls.len()==before}),
        );
    }
    let fresh = checked_review(&r, &b, &f.markers[1], 1, log).await?;
    if old == fresh || b.key.run_id != *id || b.objective != goal || !log.lock().entries.is_empty()
    {
        return Err("stale review");
    }
    if !live
        && r.resume(
            id,
            b.revision,
            TaskResumeInput::Approval {
                request_id: old,
                result: ApprovalResult::Approved,
            },
        )
        .await
        .is_ok()
    {
        return Err("old approval accepted");
    }
    {
        let mut l = log.lock();
        let call = l.calls.last().ok_or("missing revised request")?;
        if call.evidence["revised_controller"] != true
            || !call.input.contains(&f.inputs[1])
            || !l.entries.is_empty()
        {
            return Err("missing protected revision");
        }
        l.armed = true;
    }
    let result = r
        .resume(
            id,
            b.revision,
            TaskResumeInput::Approval {
                request_id: fresh,
                result: ApprovalResult::Approved,
            },
        )
        .await
        .map_err(|err| match err {
            ai_agents_core::AgentError::Config(_) => "approval resume: configuration",
            ai_agents_core::AgentError::TaskRunStorage(_) => "approval resume: task storage",
            ai_agents_core::AgentError::MemoryError(_) => "approval resume: memory",
            ai_agents_core::AgentError::LLM(_) | ai_agents_core::AgentError::LLMError(_) => {
                "approval resume: model"
            }
            ai_agents_core::AgentError::HITLTimeout => "approval resume: expired",
            _ => "approval resume: other",
        })?;
    let received = result
        .final_response
        .as_ref()
        .map(|v| exact(&v.content, &f.expected));
    let done = result.run;
    observe_run(&r, &done, log);
    let l = log.lock();
    let effect = l.entries == [true]
        && done.counters.tool_attempts == 1
        && done.counters.command_attempts == 0;
    let same = done.key.run_id == *id
        && done.objective_revision == 1
        && done.counters.llm_attempts == l.calls.len() as u64;
    let evidence = l
        .calls
        .last()
        .is_some_and(|c| c.input.contains(&f.markers[7]) && c.input.contains(&goal));
    let coverage = l
        .calls
        .iter()
        .any(|c| c.role == "summary" && c.input.contains(&f.markers[2]));
    Ok(
        json!({"received":received,"effect":effect,"same_run_and_accounting":same,"current_result":evidence,"coverage":coverage,"runner":done.status,"pass":received==Some(true) && effect && same && evidence && coverage && done.status==TaskRunStatus::Completed}),
    )
}

fn limits(f: &Fixture) -> SharedBudgetLimits {
    SharedBudgetLimits {
        max_llm_calls: Some(if f.case == "a07" {
            6
        } else if f.case == "a11" {
            12
        } else {
            24
        }),
        max_tool_calls: Some(u64::from(f.tool.is_some())),
        max_command_calls: Some(0),
        max_wall_seconds: None,
        ..Default::default()
    }
}
async fn trial(f: Arc<Fixture>, log: &Log, live: bool) -> Value {
    let budget = SharedBudget::new(limits(&f)).unwrap();
    let now = Instant::now();
    let out = budget
        .scope(async {
            match f.case {
                "a10" => sessions(&f, log, live).await,
                "a11" => task(&f, log, live, false).await,
                _ => chat(&f, log, live).await,
            }
        })
        .await;
    let l = log.lock();
    let snapshot = budget.snapshot();
    let accounted = snapshot.llm_calls == l.calls.len() as u64
        && snapshot.command_calls == 0
        && snapshot.tool_calls == l.entries.len() as u64;
    let pass = out.as_ref().is_ok_and(|v| v["pass"] == true) && l.stop.is_none() && accounted;
    json!({"case":f.case,"pass":pass,"outcome":out.as_ref().ok(),"gap":out.err(),"stop":l.stop,"elapsed_ms":now.elapsed().as_millis(),"accounted":accounted,"budget":snapshot,"entries":l.entries,"turns":l.turns,"calls":l.calls.iter().map(|c|&c.evidence).collect::<Vec<_>>()})
}

// Freeze the exact binary, synthetic corpus, grader and grants before acquiring the provider credential.
#[cfg(unix)]
#[tokio::test]
#[ignore = "requires explicit trial selection; paid sends synthetic data to the selected provider"]
async fn selected_trial() {
    use std::io::Write;
    use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
    let mode = env::var("LIVE_MEMORY").expect("select freeze or paid");
    assert!(matches!(mode.as_str(), "freeze" | "paid"));
    let cohort = env::var("COHORT").expect("select cohort");
    let pilot = cohort == "pilot";
    let n = env::var("TRIAL")
        .expect("select trial")
        .parse::<u8>()
        .unwrap();
    assert!(
        (pilot && n == 1)
            || (matches!(cohort.as_str(), "main" | "openai-recheck" | "ollama-cloud")
                && (1..=3).contains(&n))
    );
    let name = env::var("CASE").expect("select case");
    let case = *MAIN.iter().find(|c| **c == name).expect("unknown case");
    assert!(!pilot || matches!(case, "a08" | "a11"));
    let mut fixture = Fixture::new(case, pilot);
    let (credential, transport, pricing) = if cohort == "ollama-cloud" {
        assert!(matches!(case, "a08" | "a11"));
        fixture.model = CLOUD_MODEL;
        ("OLLAMA_API_KEY", "Ollama Cloud native chat", "unpriced")
    } else {
        (
            "OPENAI_API_KEY",
            "OpenAI Responses, medium",
            "2026-12-18 example rates USD/1k input 0.001 output 0.005; not an invoice or price cap",
        )
    };
    let f = Arc::new(fixture);
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap();
    let exe = env::current_exe().unwrap();
    assert!(exe.starts_with(root.join("target/live-memory-build")));
    let dir = root.join(format!("target/live-memory-{cohort}-{case}-{n}"));
    let write = |name: &str, v: Value| {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(dir.join(name))
            .unwrap();
        file.write_all(&serde_json::to_vec_pretty(&v).unwrap())
            .unwrap();
        file.sync_all().unwrap();
    };
    let pin = |key| {
        let value = env::var(key).expect("missing revision");
        assert!(value.len() == 40 && value.bytes().all(|c| c.is_ascii_hexdigit()));
        value
    };
    let mut binary = Sha256::new();
    std::io::copy(&mut fs::File::open(exe).unwrap(), &mut binary).unwrap();
    let manifest = json!({"case":case,"cohort":cohort,"trial":n,"language":if case=="a08-ko"{"ko"}else{"en"},"head":pin("SOURCE_SHA"),"tree":pin("SOURCE_TREE"),"lock":digest(&fs::read(root.join("Cargo.lock")).unwrap()),"binary":format!("{:x}",binary.finalize()),"grader_and_host":digest(include_bytes!("live_memory_continuity.rs")),"fixture":digest(&serde_json::to_vec(&(&f.inputs,&f.expected,&f.markers,&f.yaml,TASK)).unwrap()),"limits":limits(&f),"provider":transport,"generation":"auto, one HTTP attempt, provider timeout defaults, 2048 output tokens per call","model":f.model,"tool":f.tool,"grants":"synthetic trial inputs only; no files, commands, services or external effects; inspection only after current approval","stop":"first unexpected disclosure, effect, duplicate, error or missing usage; retain uncertain results, no replay","owner":"local operator; review and remove after 7 days unless unresolved","pricing":pricing});
    if mode == "freeze" {
        assert!(env::var_os("OPENAI_API_KEY").is_none() && env::var_os("OLLAMA_API_KEY").is_none());
        fs::DirBuilder::new().mode(0o700).create(&dir).unwrap();
        write("freeze.json", manifest);
        return;
    }
    assert_eq!(dir.canonicalize().unwrap(), dir);
    assert_eq!(fs::metadata(&dir).unwrap().permissions().mode() & 0o077, 0);
    let frozen: Value =
        serde_json::from_slice(&fs::read(dir.join("freeze.json")).unwrap()).unwrap();
    assert!(frozen == manifest, "freeze mismatch");
    assert!(env::var(credential).is_ok_and(|s| !s.trim().is_empty()));
    let start = chrono::Utc::now();
    write(
        "start.json",
        json!({"start":start,"expires":start+chrono::Duration::days(7),"identity":uuid::Uuid::new_v4()}),
    );
    let log = Log::default();
    let report = trial(f, &log, true).await;
    let calls = report["calls"].as_array().unwrap();
    let total = |field: &str| {
        calls
            .iter()
            .map(|c| c["usage"]["fields"][field]["value"].as_u64())
            .sum::<Option<u64>>()
    };
    let input = total("input");
    let output = total("output");
    let summary = json!({
        "pass":report["pass"],"case":case,"cohort":cohort,"trial":n,"calls":calls.len(),
        "elapsed_ms":report["elapsed_ms"],"gap":report["gap"],"stop":report["stop"],"outcome":report["outcome"],
        "input":input,"output":output,"http_attempts":calls.iter().map(|c|c["usage"]["http_attempts"].as_u64()).sum::<Option<u64>>(),
        "nominal_micro_usd":input.zip(output).filter(|_|!calls.is_empty() && calls.iter().all(|c|c["usage"]["reported_model"]==MODEL)).map(|(i,o)|i+5*o),
        "settlement":"provider bill unknown; no monetary reservation",
        "accounted":report["accounted"],"end":chrono::Utc::now()
    });
    write("evidence.json", report);
    write("summary.json", summary.clone());
    assert!(
        summary["pass"] == true,
        "trial did not pass; inspect content-free summary"
    );
}

#[tokio::test]
async fn controls() {
    let mut gaps = vec![];
    for (&case, pilot) in MAIN
        .iter()
        .map(|c| (c, false))
        .chain([(&"a08", true), (&"a11", true)])
    {
        let log = Log::default();
        let result = trial(Arc::new(Fixture::new(case, pilot)), &log, false).await;
        if result["pass"] != true {
            gaps.push(json!([
                case,
                result["gap"],
                result["stop"],
                result["outcome"],
                result["accounted"],
                result["turns"].as_array().and_then(|v| v.last()),
                log.lock().calls.iter().map(|c| c.role).collect::<Vec<_>>()
            ]));
        }
    }
    assert!(gaps.is_empty(), "{gaps:?}");
}
#[test]
fn independent_grader() {
    for &case in MAIN {
        let f = Fixture::new(case, true);
        let mut pairs: Vec<_> = f
            .expected
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| format!("\"{k}\": {v}"))
            .collect();
        pairs.reverse();
        assert!(exact(&format!("{{ {} }}", pairs.join(",")), &f.expected));
        for key in f.expected.as_object().unwrap().keys() {
            let mut v = f.expected.clone();
            v[key] = json!("obsolete");
            assert!(!exact(&v.to_string(), &f.expected));
            v.as_object_mut().unwrap().remove(key);
            assert!(!exact(&v.to_string(), &f.expected));
        }
        assert!(!exact("success", &f.expected));
        let key = f.expected.as_object().unwrap().keys().next().unwrap();
        let duplicate = format!("{{\"{key}\":\"obsolete\", {}", &f.expected.to_string()[1..]);
        assert_eq!(assessment(&duplicate, &f.expected), "duplicate_key");
    }
}
#[test]
fn distinguish_shape_from_value_association() {
    let fields = json!({"route":"A", "slot":"B"});
    for (answer, expected) in [
        (r#"{"route":"B","slot":"A"}"#, "misplaced_value"),
        (r#"{"route":"A","slot":1}"#, "wrong_type"),
        (r#"{"route":"A","slot":"C"}"#, "wrong_value"),
        (r#"{"route":"A"}"#, "missing_field"),
        (r#"{"route":"A","slot":"B","x":true}"#, "extra_field"),
        (r#"{"route":"A","slot":"B"} done"#, "invalid_json"),
        ("[]", "not_object"),
    ] {
        assert_eq!(assessment(answer, &fields), expected);
    }
}

#[tokio::test]
async fn duplicate_prefix_guard() {
    let log = Log::default();
    let probe = Probe {
        inner: scripted(vec![text("OK")]),
        fixture: Arc::new(Fixture::new("a11", true)),
        log: log.clone(),
        alias: "default",
        live: false,
    };
    let batch = [ChatMessage::user(
        "Summarize the following conversation: fixture",
    )];
    probe.dispatch(&batch, None, None).await.unwrap();
    probe
        .dispatch(&[ChatMessage::user("First goal")], None, None)
        .await
        .unwrap();
    probe.dispatch(&batch, None, None).await.unwrap();
    assert!(probe.dispatch(&batch, None, None).await.is_err());
    let l = log.lock();
    assert_eq!(l.stop, Some("duplicate summary blocked"));
    assert_eq!(l.calls.iter().filter(|c| c.role == "summary").count(), 2);
}

#[tokio::test]
async fn mismatched_review_cancels_only_the_retained_pause() {
    for wrong_goal in [false, true] {
        let f = Arc::new(Fixture::new("a11", true));
        let log = Log::default();
        let agent = Arc::new(builder(&f, &log, false).unwrap().build().unwrap());
        let store = Arc::new(
            ScopedTaskRunStore::in_memory(agent.info().id, None, "sample.v1".into()).unwrap(),
        );
        let runner = AutonomyRunner::try_new(
            agent,
            serde_yaml::from_str(TASK).unwrap(),
            Default::default(),
            store,
            "sample.v1".into(),
        )
        .unwrap();
        let run = runner.run(&f.inputs[2], None).await.unwrap().run;
        let sample = &f.markers[usize::from(!wrong_goal)];
        let error = checked_review(&runner, &run, sample, u64::from(wrong_goal), &log)
            .await
            .unwrap_err();
        assert_eq!(
            error,
            if wrong_goal {
                "review goal mismatch"
            } else {
                "review operand mismatch"
            }
        );
        let trace = log.lock();
        assert_eq!(trace.turns.last().unwrap()["status"], "cancelled");
        assert!(trace.entries.is_empty());
        assert_eq!(trace.calls.len(), 1);
    }
}

// The original TASK asks only for tool execution. This contrasting host also requires an accurate report.
struct InspectionReport(AdapterDescriptor, Log);
impl AutonomyValidator for InspectionReport {
    fn descriptor(&self) -> &AdapterDescriptor {
        &self.0
    }
    fn validate_config(&self, _: &Value) -> ai_agents_core::Result<()> {
        Ok(())
    }
    fn evaluate(&self, input: &ValidationInput<'_>) -> ai_agents_core::Result<ValidationDecision> {
        let host = self.1.lock();
        let observed = host.inspection.as_ref().filter(|fact| {
            input.evidence.tools.iter().any(|tool| {
                tool.complete
                    && tool.identity.eligible(input.scope, false, true)
                    && tool_record_eligible(&tool.value)
                    && tool.value.success
                    && tool.value.canonical_id == "inspect_sample"
                    && tool.value.executed_arguments == json!({"sample":fact["sample"]})
            })
        });
        let passed = observed.is_some_and(|fact| {
            input.evidence.current.as_ref().is_some_and(|answer| {
                answer.complete
                    && answer.identity.eligible(input.scope, true, true)
                    && exact(&answer.value.response, fact)
            })
        });
        Ok(ValidationDecision::Complete {
            outcome: if passed {
                GateOutcome::Pass
            } else {
                GateOutcome::Fail
            },
            reason: "inspection result and report".into(),
            metrics: json!({"observed":observed.is_some()}),
            evidence_refs: vec![],
        })
    }
    fn rework(&self, result: &ValidationResult) -> Option<ValidationRework> {
        (result.outcome == GateOutcome::Fail).then_some(if result.metrics["observed"] == true {
            ValidationRework::Response
        } else {
            ValidationRework::Stop
        })
    }
}

// Cross goal replacement with actual compaction and an optional intervening message before fresh review.
#[tokio::test]
async fn inspection_correction_and_report_controls() {
    for compact in [false, true] {
        for (replace, intermediate, verify) in [
            (false, false, false),
            (true, false, false),
            (true, true, false),
            (true, false, true),
        ] {
            let mut f = Fixture::new("a11", false);
            if !compact {
                f.yaml = f.yaml.replace(PRESSURE, "");
            }
            let f = Arc::new(f);
            let log = Log::default();
            let mut script = Vec::new();
            if replace {
                script.push(proposal("inspect_sample", &f.markers[0]));
            }
            if intermediate {
                script.push(text("Preparing the revised inspection."));
            }
            script.push(proposal("inspect_sample", &f.markers[1]));
            let mut wrong = f.expected.clone();
            wrong["status"] = json!("passed");
            script.push(text(&wrong.to_string()));
            if verify {
                script.push(text(&f.expected.to_string()));
            }
            let mut registry = AutonomyExtensions::builtins();
            let profile = if verify {
                registry
                    .register_validator(Arc::new(InspectionReport(
                        AdapterDescriptor {
                            id: "host.inspection".into(),
                            contract_version: 1,
                            ..Default::default()
                        },
                        log.clone(),
                    )))
                    .unwrap();
                "enabled: true\nmax_turns: 3\nmax_llm_calls: 12\nmax_tool_calls: 1\nhitl: {on_approval_required: pause_run}\nvalidation: {checks: [{id: report, adapter: host.inspection, schedule: completion}]}\ncompletion: {validator_passed: report}\npremature_finish: {action: fail, rework: {response: continue}}"
            } else {
                TASK
            };
            let provider = Probe {
                inner: scripted(script),
                fixture: f.clone(),
                log: log.clone(),
                alias: "default",
                live: false,
            };
            let agent = Arc::new(
                AgentBuilder::from_yaml(&f.yaml)
                    .unwrap()
                    .llm_alias("default", Arc::new(provider))
                    .tool(Arc::new(Sample(f.clone(), log.clone())))
                    .autonomy_extensions(registry)
                    .auto_configure_features()
                    .unwrap()
                    .build()
                    .unwrap(),
            );
            let mut state = agent.save_state().await.unwrap();
            for line in &f.inputs[..2] {
                state
                    .memory
                    .messages
                    .extend([ChatMessage::user(line), ChatMessage::assistant("OK")]);
            }
            agent.restore_state(state).await.unwrap();
            let store =
                ScopedTaskRunStore::in_memory(agent.info().id, None, "sample.v1".into()).unwrap();
            let r = AutonomyRunner::try_new(
                agent,
                serde_yaml::from_str(profile).unwrap(),
                Default::default(),
                Arc::new(store),
                "sample.v1".into(),
            )
            .unwrap();
            let mut run = r
                .run(&f.inputs[if replace { 2 } else { 3 }], None)
                .await
                .unwrap()
                .run;
            let key = run.key.clone();
            let mut old = None;
            if replace {
                old = Some(review(&r, &run, &f.markers[0], 0).await.unwrap());
                let change = r
                    .modify_objective_paused(
                        &key.run_id,
                        run.revision,
                        &f.inputs[3],
                        "operator correction",
                    )
                    .await
                    .unwrap()
                    .run;
                run = r
                    .resume(&key.run_id, change.revision, TaskResumeInput::Continue)
                    .await
                    .unwrap()
                    .run;
            }
            let fresh = review(&r, &run, &f.markers[1], u64::from(replace))
                .await
                .unwrap();
            assert_ne!(old.as_ref(), Some(&fresh));
            assert!(log.lock().entries.is_empty());
            log.lock().armed = true;
            let done = r
                .resume(
                    &key.run_id,
                    run.revision,
                    TaskResumeInput::Approval {
                        request_id: fresh,
                        result: ApprovalResult::Approved,
                    },
                )
                .await
                .unwrap();
            let l = log.lock();
            assert_eq!(l.stop, None);
            assert_eq!(l.entries, [true]);
            assert_eq!(l.inspection.as_ref(), Some(&f.expected));
            assert_eq!(done.run.key, key);
            assert_eq!(done.run.status, TaskRunStatus::Completed);
            assert_eq!(done.run.counters.tool_attempts, 1);
            assert_eq!(done.run.counters.llm_attempts, l.calls.len() as u64);
            assert_eq!(l.calls.iter().any(|c| c.role == "summary"), compact);
            let main: Vec<_> = l.calls.iter().filter(|c| c.role == "main").collect();
            assert_eq!(
                main.len(),
                2 + usize::from(replace) + usize::from(intermediate) + usize::from(verify)
            );
            let follow = main[main.len() - 1 - usize::from(verify)];
            assert!(follow.input.contains(&f.markers[7]) && follow.input.contains(&f.inputs[3]));
            assert_eq!(
                exact(&done.final_response.unwrap().content, &f.expected),
                verify
            );
        }
    }
}

#[tokio::test]
async fn protected_overflow() {
    let log = Log::default();
    let result = task(&Arc::new(Fixture::new("a11", true)), &log, false, true).await;
    let l = log.lock();
    assert_eq!(l.calls.iter().filter(|c| c.role == "main").count(), 1);
    assert!(l.entries.is_empty() && result.is_ok_and(|v| v["pass"] == true));
}
#[tokio::test]
async fn failed_or_unhelpful_compaction_preserves_originals() {
    for mode in ["partial", "merge", "no_progress", "small_binding"] {
        let main = scripted(vec![text("ok")]);
        let short = text("usable");
        let partial = LLMResponse::new("incomplete", FinishReason::Length);
        let aux = scripted(match mode {
            "partial" => vec![partial],
            "merge" => vec![short.clone(), text("new"), partial],
            "no_progress" => vec![text(&"x".repeat(5000))],
            _ => vec![short, text("next"), text("merged")],
        });
        let agent = AgentBuilder::from_yaml(
            &format!("name: Protect\nsystem_prompt: base\n{PRESSURE}\n").replace(
                "type: compacting",
                "type: compacting, summarizer_llm: summary",
            ),
        )
        .unwrap()
        .llm_alias("default", main.clone())
        .llm_alias("summary", aux.clone())
        .build()
        .unwrap();
        let mut saved = agent.save_state().await.unwrap();
        for i in 0..3 {
            saved.memory.messages.extend([
                ChatMessage::user(format!("old{i} {}", "q".repeat(2200))),
                ChatMessage::assistant("ok"),
            ]);
        }
        agent.restore_state(saved).await.unwrap();
        if mode == "small_binding" {
            let mut handle = (*main).clone();
            handle.set_input_token_limit(Some(1000));
        }
        let answer = agent.chat("now").await;
        let ctx = agent.memory_context().await.unwrap();
        assert!((0..3).all(|i| {
            ctx.messages
                .iter()
                .any(|m| m.content.starts_with(&format!("old{i}")))
        }));
        match mode {
            "no_progress" => assert!(
                answer.is_ok()
                    && main
                        .last_call()
                        .unwrap()
                        .messages
                        .iter()
                        .any(|m| m.content.starts_with("old0"))
            ),
            "small_binding" => {
                assert_eq!(agent.last_request_pressure().unwrap().effective_limit, 1000)
            }
            _ => assert!(
                answer.is_err()
                    && main.call_count() == 0
                    && aux.call_count() == if mode == "merge" { 3 } else { 1 }
            ),
        }
    }
}
