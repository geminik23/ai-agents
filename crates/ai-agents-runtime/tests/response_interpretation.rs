//! Provider output, proposal interpretation, an executor decision and actual execution are separate facts.
use ai_agents_core::{
    Tool, ToolExecutionContext, ToolExecutionRecord, ToolResult, ToolSafetyMetadata,
};
use ai_agents_hooks::AgentHooks;
use ai_agents_llm::{ToolChoice, mock::MockLLMProvider};
use ai_agents_runtime::{Agent, AgentBuilder, spec::PreparedAgentSpec};
use async_trait::async_trait;
use parking_lot::Mutex;
use serde_json::{Value, json};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

const REQUEST: &str = r#"{"tool":"echo","arguments":{"message":"probe"}}"#;
const SUGGESTION: &str = r#"{"action":"suggest","choice":"blue"}"#;

#[derive(Default)]
struct Observed {
    entries: AtomicUsize,
    records: Mutex<Vec<(String, bool, bool)>>,
}

#[async_trait]
impl AgentHooks for Observed {
    async fn on_tool_execution_record(&self, record: &ToolExecutionRecord) {
        self.records
            .lock()
            .push((record.canonical_id.clone(), record.executed, record.success));
    }
}

// Register the same implementation in every case. A missing YAML grant must keep its body unreachable.
#[async_trait]
impl Tool for Observed {
    fn id(&self) -> &str {
        "echo"
    }
    fn name(&self) -> &str {
        self.id()
    }
    fn description(&self) -> &str {
        "Return the supplied message."
    }
    fn safety_metadata(&self) -> ToolSafetyMetadata {
        ToolSafetyMetadata::compute()
    }
    fn input_schema(&self) -> Value {
        json!({"type":"object","properties":{"message":{"type":"string"}},"required":["message"]})
    }
    async fn execute(&self, args: Value, _: ToolExecutionContext) -> ToolResult {
        self.entries.fetch_add(1, Ordering::SeqCst);
        ToolResult::ok(args["message"].as_str().unwrap())
    }
}

fn declaration(granted: bool, field: &str) -> PreparedAgentSpec {
    let tools = if granted { "[echo]" } else { "[]" };
    let yaml = format!(
        "name: Reply\nsystem_prompt: Suggest an option.\ntools: {tools}\nllm:\n  provider: ollama\n  model: local\n  {field}\n"
    );
    PreparedAgentSpec::from_yaml_strict(&yaml).unwrap()
}

#[tokio::test]
async fn tool_choice_and_grants_are_independent_for_prompt_json() {
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Outcome {
        Denied,
        Executed,
        Text,
        OutsideGrant,
    }
    use Outcome::*;
    for (body, grant, field, outcome) in [
        (REQUEST, false, "", Denied),
        (REQUEST, true, "", Executed),
        (REQUEST, false, "tool_choice: none", Text),
        (REQUEST, true, "tool_choice: none", Text),
        (SUGGESTION, false, "", Text),
        (REQUEST, false, "tool_choice: null", Denied),
        (REQUEST, true, "tool_choice: null", Executed),
        (REQUEST, false, "tool_choice: auto", OutsideGrant),
        (REQUEST, true, "tool_choice: auto", Executed),
    ] {
        let prepared = declaration(grant, field);
        let choice = prepared.spec().llm.as_config().unwrap().tool_choice.clone();
        let expected_choice = match field {
            "tool_choice: none" => Some(ToolChoice::None),
            "tool_choice: auto" => Some(ToolChoice::Auto),
            _ => None,
        };
        assert_eq!(choice, expected_choice);
        // Injected providers own their tool configuration. Exercise the parsed choice on the real mock handle.
        let mut provider = MockLLMProvider::new("prompt");
        provider.set_native_tool_support(false);
        provider.set_tool_choice(choice);
        provider.set_responses(vec![body.into(), "follow-up".into()], false);
        let provider = Arc::new(provider);
        let audit = Arc::new(Observed::default());
        let agent = AgentBuilder::from_prepared_spec(prepared)
            .llm(provider.clone())
            .tool(audit.clone())
            .hooks(audit.clone())
            .build()
            .unwrap();
        let response = agent.chat("suggest").await;
        let executed = outcome == Executed;
        assert_eq!(
            audit.entries.load(Ordering::SeqCst),
            usize::from(executed),
            "{field} grant={grant}"
        );
        let reached_executor = matches!(outcome, Denied | Executed);
        let records = if reached_executor {
            vec![("echo".to_string(), executed, executed)]
        } else {
            vec![]
        };
        assert_eq!(*audit.records.lock(), records, "{field} grant={grant}");
        assert_eq!(
            provider.call_count(),
            1 + usize::from(reached_executor),
            "{field} grant={grant}"
        );
        // Explicit choice validates proposals before the executor. An out-of-grant proposal has no executor receipt.
        if outcome == OutsideGrant {
            let error = response.unwrap_err();
            assert!(
                error.to_string().contains("outside the effective grant"),
                "{error}"
            );
        } else {
            assert_eq!(
                response.unwrap().content,
                if outcome == Text { body } else { "follow-up" }
            );
        }
        let calls = provider.call_history();
        assert!(calls.iter().all(|call| call.request.is_none()));
        if reached_executor {
            assert!(calls[1].messages.iter().any(|m| m.content == body));
        }
    }
}

#[tokio::test]
async fn native_only_bindings_never_treat_plain_json_as_an_execution_request() {
    for (field, native) in [
        ("", true),
        ("tool_choice: null", true),
        ("tool_choice: none", true),
        ("tool_choice: auto", true),
        ("tool_choice: auto", false),
    ] {
        let prepared = declaration(true, field);
        let mut provider = MockLLMProvider::new("native-only");
        provider.set_prompt_tool_support(false);
        provider.set_native_tool_support(native);
        provider.set_tool_choice(prepared.spec().llm.as_config().unwrap().tool_choice.clone());
        provider.set_response(REQUEST);
        let provider = Arc::new(provider);
        let audit = Arc::new(Observed::default());
        let agent = AgentBuilder::from_prepared_spec(prepared)
            .llm(provider.clone())
            .tool(audit.clone())
            .hooks(audit.clone())
            .build()
            .unwrap();
        let result = agent.chat("suggest").await;
        if native {
            assert_eq!(result.unwrap().content, REQUEST);
            assert_eq!(provider.call_count(), 1);
            assert_eq!(
                provider.last_call().unwrap().request.is_some(),
                field == "tool_choice: auto"
            );
        } else {
            assert!(result.is_err());
            assert_eq!(provider.call_count(), 0);
        }
        assert_eq!(audit.entries.load(Ordering::SeqCst), 0);
        assert!(audit.records.lock().is_empty());
    }
}
