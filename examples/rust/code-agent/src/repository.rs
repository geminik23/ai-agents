// Compatibility entry point for the original example invocation.
use super::*;
use clap::Parser;
const DEFAULT: &str = include_str!("../../../yaml/code-agent/repository.yaml");

#[derive(Parser)]
#[command(name = "code-agent-setup repository")]
struct Options {
    /// Trusted local repository; visible files and test output may be sent to the chosen model.
    workspace: PathBuf,
    #[arg(long)]
    agent: Option<PathBuf>,
    #[arg(long)]
    check: bool,
    #[arg(long)]
    share_workspace: bool,
    /// New private result directory outside the workspace. Raw approved arguments and file changes are sensitive.
    #[arg(long)]
    results: Option<PathBuf>,
}

pub fn start(args: &[String]) -> Result<()> {
    let options =
        Options::parse_from(std::iter::once("repository").chain(args.iter().map(String::as_str)));
    let yaml = match options.agent {
        Some(path) => fs::read_to_string(path)?,
        None => DEFAULT.to_owned(),
    };
    if !options.check && !options.share_workspace {
        return Err("confirm source and test output sharing with --share-workspace".into());
    }
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?
        .block_on(ai_agents_cli::repository::run(
            &yaml,
            &options.workspace,
            ai_agents_cli::repository::RepositoryOptions {
                results: options.results,
                check_only: options.check,
                plain: true,
                share: options.share_workspace,
                ..Default::default()
            },
        ))
}
