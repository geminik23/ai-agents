//! Keep this consumer buildable against the 1.2.1 CLI without defaulting new fields.
use ai_agents_cli::{Cli, Command, RunArgs, run};

#[test]
fn legacy_run_literal() {
    let args = RunArgs {
        trusted_workspace: None,
        share_workspace: false,
        results: None,
        agent: "text.yaml".into(),
        stream: false,
        show_tools: false,
        show_state: false,
        show_timing: false,
        no_builtins: false,
        welcome: None,
        hints: vec![],
        contexts: vec![],
        context_file: None,
        actor: None,
        plain: true,
        theme: None,
    };
    drop(run(Cli {
        command: Command::Run(args),
    }));
}
