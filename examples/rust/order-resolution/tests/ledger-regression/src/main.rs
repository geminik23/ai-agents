//! Operator commands and a one-objective foreground host. No inventory editor is registered as a tool.
use ai_agents::{
    AgentBuilder, ApprovalResult, PreparedAgentSpec, TaskHostPrompt, TaskRunStatus,
    autonomy::TaskResumeInput, llm::*,
};
use anyhow::{Result, bail, ensure};
use async_trait::async_trait;
use example_order_resolution::{SAMPLE, install, ledger::Ledger};
use serde_json::json;
use std::{
    collections::VecDeque,
    io::{self, Write},
    path::Path,
    sync::{Arc, Mutex},
};

// Replays one published synthetic conversation only. Free-form input is left to the explicitly selected live provider.
struct Script(Mutex<VecDeque<&'static str>>);
#[async_trait]
impl LLMProvider for Script {
    async fn complete(
        &self,
        _: &[ChatMessage],
        _: Option<&LLMConfig>,
    ) -> Result<LLMResponse, LLMError> {
        let s = self.0.lock().unwrap().pop_front().ok_or_else(|| {
            LLMError::Config("offline sample exhausted; inspect the ledger".into())
        })?;
        Ok(LLMResponse::new(s, FinishReason::Stop))
    }
    async fn complete_stream(
        &self,
        _: &[ChatMessage],
        _: Option<&LLMConfig>,
    ) -> Result<Box<dyn futures::Stream<Item = Result<LLMChunk, LLMError>> + Send + Unpin>, LLMError>
    {
        Err(LLMError::Config("offline script does not stream".into()))
    }
    fn provider_name(&self) -> &str {
        "offline-order"
    }
    fn supports(&self, _: LLMFeature) -> bool {
        false
    }
}
const READ: &str = r#"{"tool":"order_read","arguments":{}}"#;
const PROPOSE: &str =
    r#"{"tool":"order_propose","arguments":{"sku":"white-cup","latest":"2026-12-11"}}"#;
const RESERVE: &str = r#"{"tool":"order_reserve","arguments":{"proposal":1,"order":"order-1","sku":"white-cup","quantity":2,"arrival":"2026-12-11","latest":"2026-12-11"}}"#;
const REFER: &str = r#"{"tool":"order_handoff","arguments":{}}"#;
const GUIDE: &str = r#"{"tool":"ask_user","arguments":{"question":"The reviewed offer did not resolve the order. What would you like to change?"}}"#;
fn input() -> Result<String> {
    io::stdout().flush()?;
    let mut s = String::new();
    io::stdin().read_line(&mut s)?;
    Ok(s.trim().into())
}
async fn session(path: &Path, db: Ledger, objective: Option<&str>) -> Result<()> {
    let spec = PreparedAgentSpec::from_yaml_strict(&std::fs::read_to_string(path)?)?;
    // Only the replay fixture needs to pick a finite script; live policy selection stays in YAML.
    let sample_reserves = objective.is_none()
        && spec
            .spec()
            .tools
            .as_ref()
            .is_some_and(|t| t.iter().any(|id| id.name() == "order_reserve"));
    let builder = AgentBuilder::from_prepared_spec_with_base_dir(
        spec,
        path.parent().unwrap_or(Path::new(".")),
    );
    let builder = if objective.is_some() {
        eprintln!(
            "Live: sends the objective and synthetic tool results to the configured provider and may incur charges."
        );
        builder.auto_configure_llms()?
    } else {
        let responses = if sample_reserves {
            vec![
                READ,
                PROPOSE,
                RESERVE,
                "Inspect the recorded outcome.",
                GUIDE,
            ]
        } else {
            vec![READ, REFER, "Handed off; the order is unresolved."]
        };
        builder.llm(Arc::new(Script(Mutex::new(responses.into()))))
    };
    let agent = install(builder.auto_configure_features()?, db.clone())?
        .task_interaction_delivery(true)
        .build_task_host()
        .await?;
    let runner = agent.task_runner()?;
    let objective = objective.unwrap_or(SAMPLE);
    println!("Order request: {objective}");
    let mut result = runner.run(objective, None).await?;
    while result.run.status == TaskRunStatus::Paused {
        let p = runner
            .task_interaction(&result.run.key.run_id, result.run.revision)
            .await?
            .ok_or_else(|| anyhow::anyhow!("missing interaction"))?;
        if result
            .run
            .evidence
            .tool_calls
            .iter()
            .any(|e| e.record.canonical_id == "order_reserve" && !e.record.success)
        {
            println!(
                "Reservation was not acknowledged. Current ledger: {}",
                db.inspect().await?
            );
        }
        let response = match p.prompt {
            TaskHostPrompt::Approval {
                message, trigger, ..
            } => {
                println!(
                    "{}\n{trigger}\nType approve, reject, or cancel:",
                    json!(message)
                );
                let s = input()?;
                if s == "cancel" || s.is_empty() {
                    None
                } else {
                    Some(TaskResumeInput::Approval {
                        request_id: p.request_id,
                        result: if s == "approve" {
                            ApprovalResult::Approved
                        } else {
                            ApprovalResult::Rejected { reason: None }
                        },
                    })
                }
            }
            TaskHostPrompt::Question(q) => {
                println!("{} {:?} (blank to cancel)", q.question, q.options);
                let s = input()?;
                if s.is_empty() {
                    None
                } else {
                    Some(TaskResumeInput::UserAnswer {
                        request_id: p.request_id,
                        answer: if q.options.contains(&s) {
                            json!({"answered":true,"selected":[s]})
                        } else {
                            ensure!(q.allow_other, "choose one of the displayed options");
                            json!({"answered":true,"other_text":s})
                        },
                    })
                }
            }
            _ => {
                println!("Task needs further guidance; no additional execution.");
                None
            }
        };
        let Some(response) = response else {
            runner
                .cancel_task(&result.run.key.run_id, result.run.revision)
                .await?;
            println!("Session stopped; inspect the ledger for actual effects.");
            return Ok(());
        };
        result = runner
            .resume(&result.run.key.run_id, result.run.revision, response)
            .await?;
    }
    let state = db.inspect().await?;
    println!("task={:?} ledger={state}", result.run.status);
    ensure!(
        result.run.status == TaskRunStatus::Completed,
        "task did not complete"
    );
    if let Some(answer) = result.final_response {
        println!("Agent: {}", answer.content);
    }
    if state["reservation"]["this_task"] == true {
        println!("Reservation committed; order items changed (not shipped).")
    } else if state["handoff"]["this_task"] == true {
        println!("Handoff complete; order unresolved.")
    } else {
        bail!("no durable outcome for this session")
    };
    Ok(())
}
#[tokio::main]
async fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    match a.as_slice() {
        [cmd, path] if cmd == "init" => {
            Ledger::init(Path::new(path)).await?;
        }
        [cmd, path] if cmd == "inspect" => {
            let mut view = Ledger::open(Path::new(path)).await?.inspect().await?;
            // A new inspector connection has no foreground-task identity.
            for key in ["reservation", "handoff"] {
                if let Some(row) = view[key].as_object_mut() {
                    row.remove("this_task");
                }
            }
            println!("{view}");
        }
        [cmd, path, sku, n] if cmd == "stock" => {
            Ledger::open(Path::new(path))
                .await?
                .set_stock(sku, n.parse()?)
                .await?
        }
        [cmd, path, yaml] if cmd == "sample" => {
            session(Path::new(yaml), Ledger::open(Path::new(path)).await?, None).await?
        }
        [cmd, path, yaml, objective] if cmd == "--real-llm" => {
            session(
                Path::new(yaml),
                Ledger::open(Path::new(path)).await?,
                Some(objective),
            )
            .await?
        }
        _ => bail!(
            "usage: init DB | inspect DB | stock DB SKU COUNT | sample DB YAML | --real-llm DB YAML 'objective'"
        ),
    };
    Ok(())
}

#[cfg(test)]
mod runner_tests;
