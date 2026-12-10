//! Tool trait for external capabilities

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;

use crate::Result;
use crate::types::{
    ToolCallClassification, ToolExecutionContext, ToolExecutionRecord, ToolExecutionRequest,
    ToolPolicyBindings, ToolSafetyMetadata,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolResult {
    pub success: bool,
    pub output: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<HashMap<String, Value>>,
}

impl ToolResult {
    pub fn ok(output: impl Into<String>) -> Self {
        Self {
            success: true,
            output: output.into(),
            metadata: None,
        }
    }

    pub fn ok_with_metadata(output: impl Into<String>, metadata: HashMap<String, Value>) -> Self {
        Self {
            success: true,
            output: output.into(),
            metadata: Some(metadata),
        }
    }

    pub fn error(error: impl Into<String>) -> Self {
        Self {
            success: false,
            output: error.into(),
            metadata: None,
        }
    }

    /// Reports an actual or possible side effect whose cleanup or settlement has not been established.
    /// Managed task execution retains uncertainty rather than treating this as a harmless tool failure.
    pub fn error_with_uncertain_effect(error: impl Into<String>) -> Self {
        Self {
            success: false,
            output: error.into(),
            metadata: Some(HashMap::from([(
                "task_effect_uncertain".into(),
                Value::Bool(true),
            )])),
        }
    }

    /// A tool can only make settlement more conservative; false or missing metadata is not proof of cleanup.
    pub fn has_uncertain_effect(&self) -> bool {
        self.metadata
            .as_ref()
            .and_then(|metadata| metadata.get("task_effect_uncertain"))
            == Some(&Value::Bool(true))
    }
}

/// Public descriptor for a registered tool.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolInfo {
    /// Canonical tool ID used by YAML, policy, HITL, and eval.
    pub id: String,
    /// Display name shown to the model.
    pub name: String,
    /// Description shown to the model for tool selection.
    pub description: String,
    /// JSON schema for tool arguments.
    pub input_schema: Value,
    /// Safety metadata used by the runtime executor.
    #[serde(default)]
    pub safety: ToolSafetyMetadata,
    /// Policy bindings declared by the tool.
    #[serde(default)]
    pub policy_bindings: ToolPolicyBindings,
}

/// Process-local executable snapshot supplied by a trusted host adapter, never by serialized tool metadata.
/// The guard validates that the backend captured by `tool` is still installed and ready.
#[derive(Clone)]
pub struct HostToolBinding {
    pub operation: &'static str,
    pub tool: std::sync::Arc<dyn Tool>,
    pub guard: std::sync::Arc<dyn crate::autonomy::TaskFinalAdmission>,
    pub unavailable: &'static str,
}

/// Core tool trait for external capabilities.
///
/// Implement this to add custom tools that the agent can invoke during conversation.
/// Built-in tools use `generate_schema::<T>()` from `ai-agents-tools` with
/// `schemars::JsonSchema` to derive input schemas automatically.
#[async_trait]
pub trait Tool: Send + Sync {
    /// Capture a live host operation for admission and dispatch. Independent tools need no host backend.
    /// Transparent wrappers must wrap the pinned executable as well as forward its guard.
    fn bind_host_operation(&self) -> Option<HostToolBinding> {
        None
    }

    /// Unique identifier for this tool (e.g. `"calculator"`).
    fn id(&self) -> &str;
    /// Human-readable display name.
    fn name(&self) -> &str;
    /// Description shown to the LLM for tool selection.
    fn description(&self) -> &str;
    /// JSON Schema describing expected input arguments.
    fn input_schema(&self) -> Value;

    /// Execute the tool with arguments and executor context.
    async fn execute(&self, args: Value, ctx: ToolExecutionContext) -> ToolResult;

    /// Executes a managed task call without converting internal control transfer into model-visible failure text.
    /// Implementations opting into suspension still need a framework-owned exact continuation before returning TaskSuspended.
    async fn execute_task(&self, args: Value, ctx: ToolExecutionContext) -> Result<ToolResult> {
        Ok(self.execute(args, ctx).await)
    }

    /// Declares the exact framework message/routing result protocol, without extra post-dispatch implementation work or result transformation.
    /// This capability is not a tool grant, an arbitrary workflow continuation, or an execution permit.
    fn supports_task_messages(&self) -> bool {
        false
    }

    /// Policy bindings used by the shared executor to apply configured policy.
    fn policy_bindings(&self) -> ToolPolicyBindings {
        ToolPolicyBindings::default()
    }

    /// Safety metadata used by runtime policy, scheduling, and observability.
    fn safety_metadata(&self) -> ToolSafetyMetadata {
        ToolSafetyMetadata::conservative_unknown()
    }

    /// Classify a specific call when risk depends on arguments.
    fn classify_call(&self, _args: &Value) -> ToolCallClassification {
        ToolCallClassification::from_metadata(&self.safety_metadata())
    }

    /// Describes a validated host question that can be parked before invoking this implementation.
    /// None keeps ordinary execution; a tool ID or interaction metadata alone does not confer this capability.
    fn task_question(&self, _args: &Value) -> Result<Option<Value>> {
        Ok(None)
    }

    /// Validates a task answer against the exact arguments and prepares the implementation's normal result.
    /// The executor must still reauthorize and admit the invocation before publishing this result.
    fn task_question_result(&self, _args: &Value, _answer: &Value) -> Result<ToolResult> {
        Err(crate::AgentError::Tool(
            "task question answers are unsupported".into(),
        ))
    }

    /// Executes a previously validated answer at the shared final invocation boundary without polling a host handler.
    /// Wrappers should forward this method and retain their normal execution instrumentation.
    async fn execute_task_question(
        &self,
        args: Value,
        answer: Value,
        _ctx: ToolExecutionContext,
    ) -> ToolResult {
        self.task_question_result(&args, &answer)
            .unwrap_or_else(|error| ToolResult::error(error.to_string()))
    }

    /// Declares use of the coordinating task's canonical todo authority instead of a captured participant-local list.
    fn manages_task_todos(&self) -> bool {
        false
    }

    /// Computes an implementation-bound footprint from final approved arguments under executor resource protection.
    /// None is unsupported even when call metadata claims read-only; enumeration must stop at max_targets.
    fn declared_write_footprint(
        &self,
        _args: &Value,
        _ctx: &ToolExecutionContext,
        _max_targets: usize,
    ) -> Result<Option<crate::autonomy::ToolWriteFootprint>> {
        Ok(None)
    }

    /// Prepares the footprint and retained implementation from the same selection, preventing mutable host-slot ABA.
    /// Fixed implementations inherit their existing footprint; mutable host adapters must override this method.
    fn prepare_write_footprint(
        &self,
        args: &Value,
        ctx: &ToolExecutionContext,
        max_targets: usize,
    ) -> Result<Option<crate::autonomy::ToolWriteAdmission>> {
        Ok(self
            .declared_write_footprint(args, ctx, max_targets)?
            .map(|footprint| crate::autonomy::ToolWriteAdmission {
                footprint,
                binding: None,
            }))
    }

    /// Covers only the validated response executor, not the ordinary interactive handler.
    /// Unsupported defaults prevent a custom response override from inheriting an unproven empty footprint.
    fn prepare_question_write_footprint(
        &self,
        _args: &Value,
        _ctx: &ToolExecutionContext,
        _max_targets: usize,
    ) -> Result<Option<crate::autonomy::ToolWriteAdmission>> {
        Ok(None)
    }

    /// Returns a [`ToolInfo`] struct from the above methods.
    fn info(&self) -> ToolInfo {
        ToolInfo {
            id: self.id().to_string(),
            name: self.name().to_string(),
            description: self.description().to_string(),
            input_schema: self.input_schema(),
            safety: self.safety_metadata(),
            policy_bindings: self.policy_bindings(),
        }
    }
}

/// Runtime boundary for invoking tools through shared policy and evidence handling.
#[async_trait]
pub trait ToolInvoker: Send + Sync {
    /// Invokes a tool request and returns a structured execution record.
    async fn invoke_tool(&self, request: ToolExecutionRequest) -> Result<ToolExecutionRecord>;
}
