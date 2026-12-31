//! TUI transport for the shared foreground driver; it never invents task execution or cleanup policy.

#[cfg(test)]
#[path = "host_tests.rs"]
mod tests;

use crate::{
    repl::CliReplConfig,
    session::{FrontendSession, Output},
};
use ai_agents::{RuntimeAgent, TaskStreamOperation};
use anyhow::{Context, Result, bail};
use std::sync::Arc;
use tokio::sync::mpsc;

/// Polls original work and its controls through the same foreground session used by the plain REPL.
/// The caller polls this future until return, including after display/input loss; dropping it is not cleanup acknowledgement.
pub(crate) async fn run(
    io: FrontendSession,
    agent: Arc<RuntimeAgent>,
    config: CliReplConfig,
) -> Result<()> {
    run_with_startup(io, agent, config, None).await
}

// A saved startup pause is serviced through the same loop before any new user input can start another root operation.
pub(crate) async fn run_with_startup(
    mut io: FrontendSession,
    agent: Arc<RuntimeAgent>,
    config: CliReplConfig,
    restored: Option<crate::session::RestoredTask>,
) -> Result<()> {
    if let Some(restored) = restored {
        let result = io.drive_restored(restored).await?;
        let quit = result.quit;
        if !io.output_suppressed() {
            io.send_ui(Output::Result {
                generation: io.generation(),
                result: Box::new(result),
            })
            .await?;
        }
        if quit {
            return Ok(());
        }
    }
    while let Some(submission) = io.next_line().await? {
        #[cfg(target_os = "linux")]
        if let Some(control) = &io.permissions {
            control.sync(&agent)?;
        }
        let line = submission.text.trim();
        let literal = submission.literal || submission.input.is_some();
        if !literal && line.is_empty() {
            continue;
        }
        #[cfg(target_os = "linux")]
        if !literal && crate::repository::investigations::reserved(line) && io.repository_host {
            let message = io.explore_control(line).await;
            io.send_ui(Output::Control {
                generation: io.generation(),
                message,
            })
            .await?;
            continue;
        }
        if !literal && matches!(line, "/quit" | "/exit") {
            return Ok(());
        }
        let (tx, rx) = mpsc::channel(32);
        let result = if !literal && let Some(rest) = line.strip_prefix("/task run ") {
            if let Some(observer) = &io.task_observer
                && let Err(message) = observer.before_task().await
            {
                io.send_ui(Output::Rejected {
                    generation: io.generation(),
                    message,
                })
                .await?;
                continue;
            }
            let parsed = if let Some(rest) = rest.strip_prefix("--profile ") {
                rest.split_once(' ')
                    .map(|(p, o)| (Some(p.to_owned()), o.to_owned()))
                    .context("expected /task run --profile ID OBJECTIVE")
            } else {
                Ok((None, rest.to_owned()))
            };
            match parsed {
                Ok((profile, objective)) => {
                    io.drive(
                        crate::session::task_work(
                            agent.clone(),
                            TaskStreamOperation::Run { objective, profile },
                            tx,
                            false,
                        ),
                        rx,
                    )
                    .await
                }
                Err(error) => {
                    io.send_ui(Output::Rejected {
                        generation: io.generation(),
                        message: format!("[input error] {error}"),
                    })
                    .await?;
                    continue;
                }
            }
        } else if !literal && line.starts_with("/task ") {
            io.send_ui(Output::Rejected {
                generation: io.generation(),
                message: "No foreground task owns this control; use /task run OBJECTIVE.".into(),
            })
            .await?;
            continue;
        } else {
            if let Err(error) = submission.check(&agent) {
                io.send_ui(Output::Rejected {
                    generation: io.generation(),
                    message: error.to_string(),
                })
                .await?;
                continue;
            }
            if let Some(observer) = &io.task_observer
                && let Err(message) = observer.starting_input(line)
            {
                io.send_ui(Output::Rejected {
                    generation: io.generation(),
                    message,
                })
                .await?;
                continue;
            }
            // Queue delivery is not admission. Publish ownership before polling any model work.
            if literal {
                io.send_ui(Output::Accepted(io.generation())).await?;
            }
            io.drive(
                crate::session::chat_work(agent.clone(), submission, config.clone(), tx),
                rx,
            )
            .await
        };
        match result {
            Ok(result) => {
                if let crate::session::OperationResult::Chat(response) = &result.primary
                    && let Some(observer) = &io.task_observer
                {
                    let task = response
                        .metadata
                        .as_ref()
                        .and_then(|m| m.get("task_run")?.get("run_id")?.as_str())
                        .and_then(|id| result.results.get(id));
                    observer.answered_input(response, task);
                }
                let quit = result.quit;
                if !io.output_suppressed() {
                    io.send_ui(Output::Result {
                        generation: io.generation(),
                        result: Box::new(result),
                    })
                    .await?;
                }
                if quit {
                    return Ok(());
                }
            }
            Err(error) => {
                if error.is::<crate::session::ProtectedSession>() || io.output_closed() {
                    return Err(error);
                }
                io.send_ui(Output::Rejected {
                    generation: io.generation(),
                    message: format!("[Error] {error}"),
                })
                .await?;
            }
        }
    }
    Ok(())
}

/// Queue admission never waits on the renderer's thread and never silently discards a user decision.
pub(crate) fn send(
    input: &mpsc::Sender<crate::session::Input>,
    value: crate::session::Input,
) -> Result<()> {
    if input.try_send(value).is_err() {
        bail!("input queue full or closed; decision was not submitted");
    }
    Ok(())
}
