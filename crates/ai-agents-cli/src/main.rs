use clap::{Arg, ArgAction, CommandFactory, FromArgMatches};

use ai_agents_cli::{cli::Cli, run};

#[tokio::main]
async fn main() {
    if let Err(err) = async_main().await {
        if let Some(exit) = err.downcast_ref::<ai_agents_cli::task::TaskExit>() {
            std::process::exit(i32::from(exit.0));
        }
        eprintln!("Error: {err}");
        std::process::exit(1);
    }
}

async fn async_main() -> anyhow::Result<()> {
    // Keep existing embedded Cli, Command and ValidateArgs literals and exhaustive matches valid.
    let matches = Cli::command()
        .mut_subcommand("run", |cmd| {
            cmd.arg(Arg::new("attachment-store")
                .long("attachment-store")
                .value_name("NAME=DIR")
                .conflicts_with("allow-session-cleanup")
                .help("Bind an external image store to an existing private directory"))
            .arg(Arg::new("allow-session-cleanup")
                .long("allow-session-cleanup")
                .requires("actor")
                .action(ArgAction::SetTrue)
                .help("Authorize /cleanup for this trusted local SQLite agent and startup --actor only"))
        })
        .mut_subcommand("validate", |cmd| {
            let explain = Arg::new("explain-llms")
                .long("explain-llms")
                .action(ArgAction::SetTrue)
                .help("Explain declared model selections without loading providers or credentials");
            cmd.arg(explain)
        })
        .get_matches();
    let explain = matches
        .subcommand_matches("validate")
        .is_some_and(|m| m.get_flag("explain-llms"));
    let args = Cli::from_arg_matches(&matches).unwrap_or_else(|error| error.exit());
    if let Some(host) = matches.subcommand_matches("run") {
        if let Some(binding) = host.get_one::<String>("attachment-store")
            && let ai_agents_cli::Command::Run(options) = args.command
        {
            return ai_agents_cli::run::run_with_attachment_store(options, binding.clone()).await;
        }
        if host.get_flag("allow-session-cleanup")
            && let ai_agents_cli::Command::Run(options) = args.command
        {
            return ai_agents_cli::run::run_with_session_cleanup(options).await;
        }
    }
    if explain && let ai_agents_cli::Command::Validate(validate) = args.command {
        ai_agents_cli::init_tracing();
        return ai_agents_cli::run::validate_and_explain_llms(
            &validate.agent,
            validate.trusted_workspace,
        )
        .await;
    }
    run(args).await
}
