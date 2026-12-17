//! Synthetic order host. Each installation serves one objective on one existing ledger.
//! Only the operator CLI has the inventory mutation capability; tools cannot reset the fixture.
pub mod ledger;
use ai_agents::{
    AgentBuilder, AgentError,
    autonomy::*,
    tools::{
        Tool, ToolApprovalStatus, ToolExecutionContext, ToolOperationKind, ToolResult,
        ToolSafetyMetadata,
    },
};
use async_trait::async_trait;
use ledger::{Ledger, Offer};
use serde_json::{Value, json};

pub const SUBSTITUTE: &str = include_str!("../substitute.yaml");
pub const HANDOFF: &str = include_str!("../handoff.yaml");
pub const SAMPLE: &str =
    "I need both cups in one shipment by Friday for an event. Any color is fine.";

struct OrderTool(&'static str, Ledger);
#[async_trait]
impl Tool for OrderTool {
    fn id(&self) -> &str {
        self.0
    }
    fn name(&self) -> &str {
        self.0
    }
    fn description(&self) -> &str {
        match self.0 {
            "order_read" => {
                "Read the current order, single-shipment delivery dates, stock and durable outcomes."
            }
            "order_propose" => {
                "Prepare a candidate for the whole order by SKU and latest delivery date. No reservation. Supersedes earlier proposals in this task."
            }
            "order_reserve" => {
                "Submit the exact order_propose result for human review. Changes the order and reserves its units only if still current."
            }
            _ => "Create a human handoff for this order. Does not resolve it or reserve stock.",
        }
    }
    fn input_schema(&self) -> Value {
        match self.0 {
            "order_reserve" => serde_json::to_value(schemars::schema_for!(Offer)).unwrap(),
            "order_propose" => {
                json!({"type":"object","properties":{"sku":{"type":"string"},"latest":{"type":"string","description":"YYYY-MM-DD"}},"required":["sku","latest"],"additionalProperties":false})
            }
            _ => json!({"type":"object","properties":{},"additionalProperties":false}),
        }
    }
    fn safety_metadata(&self) -> ToolSafetyMetadata {
        if self.0 == "order_read" {
            ToolSafetyMetadata::read_only(ToolOperationKind::Compute)
        } else {
            ToolSafetyMetadata {
                default_requires_approval: self.0 == "order_reserve",
                ..Default::default()
            }
        }
    }
    async fn execute(&self, args: Value, ctx: ToolExecutionContext) -> ToolResult {
        let result: anyhow::Result<Value> = async {
            match self.0 {
                "order_read" if args == json!({}) => self.1.inspect().await,
                "order_handoff" if args == json!({}) => {
                    Ok(json!({"handoff":self.1.handoff().await?,"order_resolved":false}))
                }
                "order_propose" if args.as_object().is_some_and(|o| o.len() == 2) => {
                    Ok(serde_json::to_value(
                        self.1
                            .propose(
                                args["sku"]
                                    .as_str()
                                    .ok_or_else(|| anyhow::anyhow!("missing sku"))?,
                                args["latest"]
                                    .as_str()
                                    .ok_or_else(|| anyhow::anyhow!("missing latest"))?,
                            )
                            .await?,
                    )?)
                }
                "order_reserve" => {
                    anyhow::ensure!(
                        ctx.approval
                            .as_ref()
                            .is_some_and(|a| matches!(a.status, ToolApprovalStatus::Approved)
                                && a.modified_arguments.is_none()),
                        "the unchanged proposal requires explicit review"
                    );
                    let offer = serde_json::from_value(args)?;
                    self.1.reserve(&offer).await?;
                    Ok(json!({"reserved_proposal":offer.proposal}))
                }
                _ => anyhow::bail!("unexpected order arguments"),
            }
        }
        .await;
        match result {
            Ok(v) => ToolResult::ok(v.to_string()),
            Err(e) => ToolResult::error(e.to_string()),
        }
    }
}

struct Outcome(AdapterDescriptor);
impl AutonomyValidator for Outcome {
    fn descriptor(&self) -> &AdapterDescriptor {
        &self.0
    }
    fn validate_config(&self, c: &Value) -> ai_agents::Result<()> {
        if [
            json!({"outcome":"reservation"}),
            json!({"outcome":"handoff"}),
        ]
        .contains(c)
        {
            Ok(())
        } else {
            Err(AgentError::Config("select reservation or handoff".into()))
        }
    }
    fn evaluate(&self, input: &ValidationInput<'_>) -> ai_agents::Result<ValidationDecision> {
        let Some(obs) = input.observations.get("ledger") else {
            return Ok(ValidationDecision::NeedObservations {
                requests: vec![ValidationObservationRequest::Tool {
                    id: "ledger".into(),
                    tool: "order_read".into(),
                    arguments: json!({}),
                    host_binding: None,
                }],
                checkpoint: Value::Null,
            });
        };
        let observed = match &obs.result {
            ObservationResult::Tool { record }
                if record.canonical_id == "order_read"
                    && tool_record_eligible(record)
                    && record.success
                    && !record.output_truncated
                    && record.executed_arguments == json!({}) =>
            {
                serde_json::from_str::<Value>(&record.output).ok()
            }
            _ => None,
        };
        let outcome = match observed {
            None => GateOutcome::Unknown,
            Some(v) => {
                let r = &v["reservation"];
                let h = &v["handoff"];
                let valid = if input.config["outcome"] == "reservation" {
                    v["status"] == "reserved"
                        && r["id"].as_i64().is_some()
                        && r["this_task"] == true
                        && r["sku"] == v["sku"]
                        && r["quantity"] == v["quantity"]
                        && h.is_null()
                } else {
                    v["status"] == "referred"
                        && h["id"].as_i64().is_some()
                        && h["this_task"] == true
                        && r.is_null()
                };
                let acknowledged = input.evidence.tools.iter().any(|entry| {
                    let record = &entry.value;
                    if !entry.complete
                        || !entry.identity.eligible(input.scope, false, false)
                        || !tool_record_eligible(record)
                        || !record.success
                        || record.output_truncated
                    {
                        return false;
                    }
                    let Ok(receipt) = serde_json::from_str::<Value>(&record.output) else {
                        return false;
                    };
                    if input.config["outcome"] == "reservation" {
                        record.canonical_id == "order_reserve"
                            && receipt["reserved_proposal"] == r["proposal"]
                            && record.executed_arguments["order"] == v["order"]
                            && record.executed_arguments["sku"] == r["sku"]
                            && record.executed_arguments["quantity"] == r["quantity"]
                    } else {
                        record.canonical_id == "order_handoff" && receipt["handoff"] == h["id"]
                    }
                });
                if valid && acknowledged {
                    GateOutcome::Pass
                } else {
                    GateOutcome::Fail
                }
            }
        };
        Ok(ValidationDecision::Complete {
            outcome,
            reason: "checked the current task's durable order outcome".into(),
            metrics: json!({}),
            evidence_refs: vec!["ledger".into()],
        })
    }
}
/// The app and its evaluations install identical tools and a pure, managed-read completion validator.
pub fn install(mut builder: AgentBuilder, db: Ledger) -> ai_agents::Result<AgentBuilder> {
    let mut ex = AutonomyExtensions::builtins();
    ex.register_validator(std::sync::Arc::new(Outcome(AdapterDescriptor {
        id: "order.outcome".into(),
        contract_version: 1,
        tools: vec!["order_read".into()],
        ..Default::default()
    })))?;
    for id in [
        "order_read",
        "order_propose",
        "order_reserve",
        "order_handoff",
    ] {
        builder = builder.tool(std::sync::Arc::new(OrderTool(id, db.clone())));
    }
    Ok(builder.autonomy_extensions(ex))
}
