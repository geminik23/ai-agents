use super::{Completion, Error, ToolCall, Usage};
use serde::Deserialize;
use serde_json::Value;
use std::collections::HashSet;

/// The model reported alongside a Chat response or usage frame. A request model is never receipt evidence.
#[derive(Deserialize)]
pub(super) struct Reported<T> {
    pub model: Option<String>,
    #[serde(flatten)]
    pub envelope: Envelope<T>,
}

#[derive(Deserialize)]
pub(super) struct Envelope<T> {
    pub error: Option<Value>,
    pub choices: Vec<T>,
    pub usage: Option<UsageReceipt>,
}

#[derive(Deserialize)]
#[serde(try_from = "RawUsage")]
pub(super) struct UsageReceipt {
    pub cost: Option<Value>,
    prompt_tokens: Option<u32>,
    completion_tokens: Option<u32>,
    total_tokens: Option<u32>,
    prompt_tokens_details: Option<std::collections::BTreeMap<String, Option<u32>>>,
    completion_tokens_details: Option<std::collections::BTreeMap<String, Option<u32>>>,
}

// Numeric fields share the same bounds across protocols. Presence, normalization and errors remain adapter decisions.
pub(super) fn counter(
    value: Option<&Value>,
    field: ai_agents_core::usage::UsageField,
    invalid: &mut std::collections::BTreeSet<ai_agents_core::usage::UsageField>,
) -> Option<u32> {
    let v = value.filter(|v| !v.is_null())?;
    let count = v.as_u64().and_then(|n| u32::try_from(n).ok());
    if count.is_none() {
        invalid.insert(field);
    }
    count
}

// Keep field-level observations independent of the strict SDK receipt.
#[derive(Deserialize)]
struct RawUsage {
    cost: Option<Value>,
    prompt_tokens: Option<Value>,
    completion_tokens: Option<Value>,
    total_tokens: Option<Value>,
    prompt_tokens_details: Option<Value>,
    completion_tokens_details: Option<Value>,
}

impl TryFrom<RawUsage> for UsageReceipt {
    type Error = &'static str;

    fn try_from(raw: RawUsage) -> Result<Self, Self::Error> {
        use ai_agents_core::usage::{self, UsageField::*, UsageFields};
        let mut invalid = std::collections::BTreeSet::new();
        let prompt_tokens = counter(raw.prompt_tokens.as_ref(), Input, &mut invalid);
        let completion_tokens = counter(raw.completion_tokens.as_ref(), Output, &mut invalid);
        let total_tokens = counter(raw.total_tokens.as_ref(), Total, &mut invalid);
        let prompt_tokens_details = raw
            .prompt_tokens_details
            .map(serde_json::from_value)
            .transpose();
        let completion_tokens_details = raw
            .completion_tokens_details
            .map(serde_json::from_value)
            .transpose();
        if prompt_tokens_details.is_err() {
            invalid.insert(CachedInput);
        }
        if completion_tokens_details.is_err() {
            invalid.insert(ReasoningOutput);
        }
        if !invalid.is_empty() {
            let mut fields = UsageFields::reported(prompt_tokens, completion_tokens, total_tokens);
            if invalid.contains(&Total) {
                fields.total = None;
            }
            fields.invalid.extend(invalid);
            usage::provisional(fields);
            usage::invalid_usage();
            return Err("invalid chat usage field");
        }
        Ok(Self {
            cost: raw.cost,
            prompt_tokens,
            completion_tokens,
            total_tokens,
            prompt_tokens_details: prompt_tokens_details.map_err(|_| "invalid prompt details")?,
            completion_tokens_details: completion_tokens_details
                .map_err(|_| "invalid completion details")?,
        })
    }
}

impl UsageReceipt {
    pub fn fields(&self) -> ai_agents_core::usage::UsageFields {
        ai_agents_core::usage::UsageFields::reported(
            self.prompt_tokens,
            self.completion_tokens,
            self.total_tokens,
        )
    }
    pub fn complete(self) -> Option<Usage> {
        ai_agents_core::usage::observe(
            self.fields(),
            self.prompt_tokens_details
                .as_ref()
                .and_then(|m| m.get("cached_tokens").copied().flatten()),
            None,
            self.completion_tokens_details
                .as_ref()
                .and_then(|m| m.get("reasoning_tokens").copied().flatten()),
        );
        let (prompt_tokens, completion_tokens, total_tokens) = (
            self.prompt_tokens?,
            self.completion_tokens?,
            self.total_tokens?,
        );
        (prompt_tokens.checked_add(completion_tokens) == Some(total_tokens)).then_some(Usage {
            prompt_tokens,
            completion_tokens,
            total_tokens,
            prompt_tokens_details: self.prompt_tokens_details,
            completion_tokens_details: self.completion_tokens_details,
        })
    }
}

#[derive(Default, Deserialize)]
pub(super) struct FunctionData {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub arguments: String,
}

#[derive(Default, Deserialize)]
pub(super) struct CallData {
    #[serde(default)]
    pub id: String,
    #[serde(rename = "type")]
    pub kind: Option<String>,
    #[serde(default)]
    pub function: FunctionData,
}

pub(super) fn finish_calls(
    calls: impl IntoIterator<Item = CallData>,
    reason: &str,
) -> Result<Vec<ToolCall>, Error> {
    let mut ids = HashSet::new();
    let mut result = Vec::new();
    for call in calls {
        if !matches!(reason, "stop" | "tool_calls")
            || call.id.is_empty()
            || call.function.name.is_empty()
            || call.kind.as_deref().is_some_and(|v| v != "function")
            || !ids.insert(call.id.clone())
        {
            return Err(Error::Protocol(
                "unexpected, ambiguous or incomplete function call",
            ));
        }
        let arguments: Value = serde_json::from_str(&call.function.arguments)
            .map_err(|_| Error::Protocol("invalid function arguments"))?;
        if !arguments.is_object() {
            return Err(Error::Protocol("function arguments must be an object"));
        }
        result.push(ToolCall {
            id: call.id,
            name: call.function.name,
            arguments,
        });
    }
    if result.is_empty() && reason == "tool_calls" {
        return Err(Error::Protocol("missing function calls"));
    }
    Ok(result)
}

#[derive(Deserialize)]
pub(super) struct Choice {
    message: Assistant,
    finish_reason: String,
}

#[derive(Deserialize)]
struct Assistant {
    function_call: Option<Value>,
    role: String,
    content: Option<String>,
    tool_calls: Option<Vec<CallData>>,
    refusal: Option<String>,
}

pub(super) fn complete(response: Envelope<Choice>) -> Result<Completion, Error> {
    if response.error.is_some() {
        return Err(Error::Protocol("provider returned an error"));
    }
    let [choice]: [Choice; 1] = response
        .choices
        .try_into()
        .map_err(|_| Error::Protocol("expected one choice"))?;
    if choice.message.role != "assistant"
        || choice.message.function_call.is_some()
        || matches!(choice.finish_reason.as_str(), "" | "error")
    {
        return Err(Error::Protocol("invalid assistant choice"));
    }
    if choice.message.refusal.is_some() {
        return Err(Error::Refused);
    }
    let calls = finish_calls(
        choice.message.tool_calls.unwrap_or_default(),
        &choice.finish_reason,
    )?;
    Ok(Completion {
        text: choice.message.content.unwrap_or_default(),
        finish_reason: choice.finish_reason,
        tool_calls: calls,
        usage: response.usage.and_then(UsageReceipt::complete),
    })
}
