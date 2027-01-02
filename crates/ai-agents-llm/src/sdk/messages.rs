//! Anthropic Messages requests and ordered content blocks, independent of framework execution.
use super::{Error, ExpectedCalls, Function, FunctionChoice, ToolCall, transport};
use futures::Stream;
use reqwest::header::{HeaderMap, HeaderValue};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::HashSet, pin::Pin, time::Duration};

/// The supported Anthropic API revision and its official base URL.
pub const API_VERSION: &str = "2023-06-01";
pub(crate) const OFFICIAL_BASE: &str = "https://api.anthropic.com/v1";
pub(crate) const OFFICIAL_ORIGIN: &str = "https://api.anthropic.com";

/// Credentials explicitly selected for this client and its endpoint.
pub enum MessagesAuth {
    None,
    ApiKey(String),
    Bearer(String),
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum Thinking {
    Adaptive,
    Enabled { budget_tokens: u32 },
    Disabled,
}

pub struct MessagesRequest {
    pub model: String,
    /// Ordered Messages objects, including original assistant blocks for tool continuation.
    pub messages: Vec<Value>,
    pub system: Option<String>,
    pub max_tokens: u32,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub thinking: Option<Thinking>,
    pub effort: Option<String>,
    pub functions: Vec<Function>,
    pub tool_choice: Option<FunctionChoice>,
    pub timeout: Option<Duration>,
}

impl MessagesRequest {
    pub fn new(model: impl Into<String>, messages: Vec<Value>, max_tokens: u32) -> Self {
        Self {
            model: model.into(),
            messages,
            system: None,
            max_tokens,
            temperature: None,
            top_p: None,
            top_k: None,
            thinking: None,
            effort: None,
            functions: Vec::new(),
            tool_choice: None,
            timeout: None,
        }
    }

    fn expected(&self) -> ExpectedCalls {
        ExpectedCalls {
            names: self
                .functions
                .iter()
                .map(|tool| tool.name.clone())
                .collect(),
            choice: self.tool_choice.clone(),
        }
    }

    fn body(&self, stream: bool) -> Result<Value, Error> {
        if self.max_tokens == 0 {
            return Err(Error::Config(
                "Messages generation requires max_tokens greater than zero".into(),
            ));
        }
        let mut body = json!({
            "model": self.model, "messages": self.messages, "max_tokens": self.max_tokens, "stream": stream,
        });
        if let Some(system) = &self.system {
            body["system"] = json!(system);
        }
        for (field, value) in [("temperature", self.temperature), ("top_p", self.top_p)] {
            if let Some(value) = value {
                body[field] = super::decimal(value)?;
            }
        }
        if let Some(top_k) = self.top_k {
            body["top_k"] = json!(top_k);
        }
        if let Some(thinking) = &self.thinking {
            body["thinking"] = json!(thinking);
        }
        if let Some(effort) = &self.effort {
            if effort.trim().is_empty() {
                return Err(Error::Config("empty Messages effort".into()));
            }
            body["output_config"] = json!({"effort": effort});
        }
        if !self.functions.is_empty() {
            body["tools"] = Value::Array(self.functions.iter().map(|tool| {
                json!({"name": tool.name, "description": tool.description, "input_schema": tool.parameters})
            }).collect());
        }
        if let Some(choice) = &self.tool_choice {
            body["tool_choice"] = match choice {
                FunctionChoice::Auto => json!({"type": "auto"}),
                FunctionChoice::None => json!({"type": "none"}),
                FunctionChoice::Required if !self.functions.is_empty() => json!({"type": "any"}),
                FunctionChoice::Named(name)
                    if self.functions.iter().any(|tool| &tool.name == name) =>
                {
                    json!({"type": "tool", "name": name})
                }
                _ => {
                    return Err(Error::Config(
                        "Messages tool choice has no matching definition".into(),
                    ));
                }
            };
        }
        Ok(body)
    }
}

// Exact official IDs from Anthropic's "Forcing tool use" table. Compatible endpoints own their rules.
const AUTO_OR_NONE_ONLY: &str = include_str!("anthropic_auto_or_none_only.txt");

pub(crate) fn allows_choice(
    official: bool,
    model: &str,
    thinking: Option<&Thinking>,
    choice: &FunctionChoice,
) -> bool {
    !official
        || !matches!(choice, FunctionChoice::Required | FunctionChoice::Named(_))
        || (!matches!(thinking, Some(Thinking::Enabled { .. }))
            && !AUTO_OR_NONE_ONLY.lines().any(|id| id == model))
}

// Validate the effective request before any official Messages transport gets a chance to send it.
pub(crate) fn validate_generation(
    official: bool,
    model: &str,
    thinking: Option<&Thinking>,
    max_tokens: u32,
    choice: Option<&FunctionChoice>,
) -> Result<(), Error> {
    if max_tokens == 0 {
        return Err(Error::Config(
            "Messages generation requires max_tokens greater than zero".into(),
        ));
    }
    if choice.is_some_and(|choice| !allows_choice(official, model, thinking, choice)) {
        return Err(Error::Config(
            "the selected Anthropic model and thinking mode do not support forced tool choice"
                .into(),
        ));
    }
    if official
        && let Some(Thinking::Enabled { budget_tokens }) = thinking
        && !(1024..max_tokens).contains(budget_tokens)
    {
        return Err(Error::Config(format!(
            "manual thinking budget {budget_tokens} must be at least 1024 and below max_tokens {max_tokens}"
        )));
    }
    Ok(())
}

#[derive(Clone)]
pub struct MessagesClient {
    transport: transport::Transport,
    official: bool,
    version: String,
}

impl MessagesClient {
    /// Creates a client for the official Anthropic origin.
    pub fn new(key: String) -> Result<Self, Error> {
        Self::at_endpoint(OFFICIAL_BASE, MessagesAuth::ApiKey(key), API_VERSION, true)
    }

    /// The base URL includes the API prefix. Credentials come from the caller's endpoint configuration.
    pub fn compatible(base_url: &str, auth: MessagesAuth, version: &str) -> Result<Self, Error> {
        Self::at_endpoint(base_url, auth, version, false)
    }

    pub(crate) fn at_endpoint(
        base_url: &str,
        auth: MessagesAuth,
        version: &str,
        official: bool,
    ) -> Result<Self, Error> {
        let mut headers = HeaderMap::new();
        if version.trim().is_empty() {
            return Err(Error::Config("missing anthropic-version".into()));
        }
        headers.insert(
            "anthropic-version",
            HeaderValue::from_str(version)
                .map_err(|_| Error::Config("invalid anthropic-version".into()))?,
        );
        match auth {
            MessagesAuth::None => {}
            MessagesAuth::ApiKey(key) if !key.is_empty() => {
                headers.insert("x-api-key", transport::secret(&key)?);
            }
            MessagesAuth::Bearer(key) if !key.is_empty() => {
                headers.extend(transport::bearer_headers(Some(key))?);
            }
            _ => return Err(Error::Config("empty Messages credential".into())),
        }
        Ok(Self {
            transport: transport::Transport::new(base_url, "messages", headers)?,
            official,
            version: version.into(),
        })
    }

    pub(crate) fn endpoint(&self) -> &str {
        self.transport.endpoint.as_str()
    }
    pub(crate) fn version(&self) -> &str {
        &self.version
    }
    pub(crate) fn official(&self) -> bool {
        self.official
    }

    async fn send(
        &self,
        request: &MessagesRequest,
        stream: bool,
    ) -> Result<reqwest::Response, Error> {
        validate_generation(
            self.official,
            &request.model,
            request.thinking.as_ref(),
            request.max_tokens,
            request.tool_choice.as_ref(),
        )?;
        self.transport
            .send(&request.body(stream)?, request.timeout)
            .await
    }

    pub async fn complete(&self, request: &MessagesRequest) -> Result<MessageOutput, Error> {
        let mut response: Value = self
            .send(request, false)
            .await?
            .json()
            .await
            .map_err(|_| Error::Protocol("invalid Messages response"))?;
        if response["role"] != "assistant" {
            return Err(Error::Protocol("expected an assistant message"));
        }
        let Value::Array(blocks) = response["content"].take() else {
            return Err(Error::Protocol("missing Messages content"));
        };
        if let Some(model) = response["model"].as_str() {
            ai_agents_core::usage::reported_model(model);
        }
        let usage = UsageUpdate::complete_value(response["usage"].take());
        finish(
            string(&response, "id")?.to_owned(),
            blocks,
            string(&response, "stop_reason")?,
            usage,
            &request.expected(),
        )
    }

    pub async fn stream(&self, request: &MessagesRequest) -> Result<MessagesStream, Error> {
        Ok(stream::decode(
            transport::frames(self.send(request, true).await?.bytes_stream()),
            request.expected(),
        ))
    }
}

/// Preserve private blocks for trusted replay. Display only `text` in ordinary interfaces.
pub struct MessageOutput {
    pub id: String,
    pub blocks: Vec<Value>,
    pub text: String,
    pub tool_calls: Vec<ToolCall>,
    pub usage: Option<MessagesUsage>,
}

#[derive(Clone, Copy, Debug)]
pub struct MessagesUsage {
    pub uncached_input_tokens: u32,
    pub cache_read_input_tokens: u32,
    pub cache_creation_input_tokens: u32,
    pub output_tokens: u32,
}

impl MessagesUsage {
    /// Returns the full input and output counts after checked addition.
    pub fn totals(self) -> Option<(u32, u32, u32)> {
        let input = self
            .uncached_input_tokens
            .checked_add(self.cache_read_input_tokens)?
            .checked_add(self.cache_creation_input_tokens)?;
        Some((
            input,
            self.output_tokens,
            input.checked_add(self.output_tokens)?,
        ))
    }
}

#[derive(Default, Deserialize)]
struct UsageUpdate {
    #[serde(skip)]
    invalid: std::collections::BTreeSet<ai_agents_core::usage::UsageField>,
    input_tokens: Option<u32>,
    cache_read_input_tokens: Option<u32>,
    cache_creation_input_tokens: Option<u32>,
    output_tokens: Option<u32>,
}

impl UsageUpdate {
    // Parse a cumulative starting frame or a unary report before any missing component defaults to zero.
    fn snapshot(value: &Value) -> Self {
        use ai_agents_core::usage::UsageField::*;
        let mut invalid = std::collections::BTreeSet::new();
        if !value.is_null() && !value.is_object() {
            invalid.extend([Input, Output]);
        }
        let mut get = |key: &str, field| super::wire::counter(value.get(key), field, &mut invalid);
        Self {
            input_tokens: get("input_tokens", Input),
            output_tokens: get("output_tokens", Output),
            cache_read_input_tokens: get("cache_read_input_tokens", CachedInput),
            cache_creation_input_tokens: get("cache_creation_input_tokens", CacheCreationInput),
            invalid,
        }
    }

    fn complete_value(value: Value) -> Option<MessagesUsage> {
        Self::snapshot(&value).finish()
    }

    fn fields(&self) -> ai_agents_core::usage::UsageFields {
        use ai_agents_core::usage::{UsageCount, UsageField, UsageFields};
        let total_input = self.input_tokens.and_then(|uncached| {
            uncached
                .checked_add(self.cache_read_input_tokens.unwrap_or(0))?
                .checked_add(self.cache_creation_input_tokens.unwrap_or(0))
        });
        let mut fields = UsageFields::reported(total_input, self.output_tokens, None);
        fields.uncached_input = self.input_tokens;
        fields.invalid.extend(self.invalid.iter().copied());
        // A corrupt cache class invalidates the combined input, never the ordinary input or output evidence.
        if self.invalid.contains(&UsageField::CachedInput)
            || self.invalid.contains(&UsageField::CacheCreationInput)
        {
            fields.input = None;
            fields.total = None;
            return fields;
        }
        if let Some(input) = total_input {
            if self.cache_read_input_tokens.is_some() || self.cache_creation_input_tokens.is_some()
            {
                fields.input = Some(UsageCount::derived(input.into()));
            }
        } else if self.input_tokens.is_some() {
            fields.invalid.insert(UsageField::Input);
        }
        fields
    }
    fn finish(self) -> Option<MessagesUsage> {
        ai_agents_core::usage::observe(
            self.fields(),
            self.cache_read_input_tokens,
            self.cache_creation_input_tokens,
            None,
        );
        if !self.invalid.is_empty() {
            return None;
        }
        let result = MessagesUsage {
            uncached_input_tokens: self.input_tokens?,
            cache_read_input_tokens: self.cache_read_input_tokens.unwrap_or(0),
            cache_creation_input_tokens: self.cache_creation_input_tokens.unwrap_or(0),
            output_tokens: self.output_tokens?,
        };
        result.totals()?;
        Some(result)
    }
}

#[cfg(test)]
mod usage_tests {
    use super::*;
    use ai_agents_core::usage::{UsageCount, UsageDetails, UsageField};
    #[test]
    fn malformed_message_counts_preserve_independent_evidence_only() {
        let mut details = UsageDetails::default();
        assert!(
            details
                .during(|| UsageUpdate::complete_value(
                    json!({"input_tokens":45,"cache_read_input_tokens":8,"output_tokens":-1})
                ))
                .is_none()
        );
        assert_eq!(details.fields.input, Some(UsageCount::derived(53)));
        assert!(details.fields.invalid.contains(&UsageField::Output));
        assert!(
            details
                .during(|| UsageUpdate::complete_value(
                    json!({"input_tokens":45,"cache_read_input_tokens":-1,"output_tokens":15})
                ))
                .is_none()
        );
        assert_eq!(details.fields.output, Some(UsageCount::reported(15)));
        assert!(details.fields.input.is_none() && details.fields.total.is_none());
    }

    #[test]
    fn message_input_includes_each_cache_class_once_and_never_requires_an_output_estimate() {
        let mut details = UsageDetails::default();
        for output in [None, Some(0), Some(15)] {
            let value = UsageUpdate {
                input_tokens: Some(3000),
                cache_read_input_tokens: Some(2000),
                cache_creation_input_tokens: Some(1000),
                output_tokens: output,
                ..Default::default()
            };
            let receipt = details.during(|| value.finish());
            assert_eq!(receipt.is_some(), output.is_some());
            assert_eq!(details.fields.input, Some(UsageCount::derived(6000)));
            assert_eq!(
                details.fields.total,
                output.map(|n| UsageCount::derived(u64::from(n) + 6000))
            );
            assert_eq!(details.cache_creation_input, Some(1000));
        }
        let value = UsageUpdate {
            input_tokens: Some(u32::MAX),
            cache_read_input_tokens: Some(1),
            output_tokens: Some(10),
            ..Default::default()
        };
        assert!(details.during(|| value.finish()).is_none());
        assert!(details.fields.invalid.contains(&UsageField::Input));
        assert_eq!(details.fields.output, Some(UsageCount::reported(10)));
        assert_eq!(details.cache_creation_input, None);
    }
}

pub enum MessageEvent {
    Text(String),
    Finished(MessageOutput),
}

pub type MessagesStream = Pin<Box<dyn Stream<Item = Result<MessageEvent, Error>> + Send>>;

fn string<'a>(value: &'a Value, key: &str) -> Result<&'a str, Error> {
    value[key]
        .as_str()
        .ok_or(Error::Protocol("missing Messages string field"))
}

pub(crate) fn validate_block(block: &Value) -> Result<Option<ToolCall>, Error> {
    match string(block, "type")? {
        "text" => {
            string(block, "text")?;
        }
        "thinking" => {
            string(block, "thinking")?;
            if string(block, "signature")?.is_empty() {
                return Err(Error::Protocol("missing thinking signature"));
            }
        }
        "redacted_thinking" if !string(block, "data")?.is_empty() => {}
        "tool_use" => {
            let id = string(block, "id")?;
            let name = string(block, "name")?;
            if id.is_empty() || name.is_empty() || !block["input"].is_object() {
                return Err(Error::Protocol("invalid Messages tool block"));
            }
            return Ok(Some(ToolCall {
                id: id.into(),
                name: name.into(),
                arguments: block["input"].clone(),
            }));
        }
        _ => return Err(Error::Protocol("unsupported Messages content block")),
    }
    Ok(None)
}

fn finish(
    id: String,
    blocks: Vec<Value>,
    stop: &str,
    usage: Option<MessagesUsage>,
    expected: &ExpectedCalls,
) -> Result<MessageOutput, Error> {
    match stop {
        "end_turn" | "stop_sequence" | "tool_use" => {}
        "refusal" => return Err(Error::Refused),
        "max_tokens" | "model_context_window_exceeded" => {
            return Err(Error::Protocol("Messages output limit reached"));
        }
        _ => return Err(Error::Protocol("unsupported Messages stop reason")),
    }
    let mut text = String::new();
    let mut calls = Vec::new();
    let mut ids = HashSet::new();
    if id.is_empty() {
        return Err(Error::Protocol("missing message id"));
    }
    for block in &blocks {
        if let Some(call) = validate_block(block)? {
            if !ids.insert(call.id.clone()) {
                return Err(Error::Protocol("duplicate Messages tool id"));
            }
            calls.push(call);
        } else if block["type"] == "text" {
            text.push_str(string(block, "text")?);
        }
    }
    if calls.is_empty() == (stop == "tool_use") {
        return Err(Error::Protocol(
            "Messages stop reason disagrees with tool blocks",
        ));
    }
    expected.check(&calls)?;
    Ok(MessageOutput {
        id,
        blocks,
        text,
        tool_calls: calls,
        usage,
    })
}

#[path = "messages_stream.rs"]
mod stream;
