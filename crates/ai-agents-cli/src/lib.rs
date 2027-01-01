// Checking the session driver future for configured task restoration exceeds the default trait recursion depth.
#![recursion_limit = "256"]

pub mod approval;
mod attachments;
pub mod cli;
mod dashboard;
pub mod eval;
mod image_save;
pub mod metadata;
pub mod question;
pub mod repl;
pub mod run;
pub(crate) mod session;
pub(crate) mod stream_reconcile;
pub(crate) mod stream_terminal;
pub mod task;
pub mod tui;

pub use approval::CliApprovalHandler;
pub use cli::{
    Cli, Command, EvalArgs, RunArgs, TaskAgentArgs, TaskArgs, TaskCommand, TaskIdArgs,
    TaskRevisionArgs, TaskRunArgs, ValidateArgs,
};
pub use metadata::{CliOverrides, ResolvedCliMetadata};
pub use question::{CliQuestionHandler, TuiQuestionHandler};
pub use repl::{CliRepl, CliReplConfig, CliTaskObserver, CommandResult, PromptStyle, ReplMode};
pub use run::{
    RunOptions, build_agent, load_spec, resolve_cli_config, run, run_agent, validate_agent,
};

pub fn init_tracing() {
    init_tracing_with_default("ai_agents=info,ai_agents_facts=warn");
}

pub fn init_tracing_with_default(default_filter: &str) {
    let builder = tracing_subscriber::fmt()
        .with_env_filter(std::env::var("RUST_LOG").unwrap_or_else(|_| default_filter.to_string()));

    let _ = builder.try_init();
}

#[cfg(target_os = "linux")]
pub mod repository;
