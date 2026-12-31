use async_trait::async_trait;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;

mod selected;
pub use selected::{GitFile, GitFileVersions};

use ai_agents_core::{
    PathPolicyBinding, ResultLimitBinding, ResultLimitKind, Tool, ToolExecutionContext,
    ToolOperationKind, ToolPolicyBindings, ToolResult, ToolSafetyMetadata, ToolSideEffectLevel,
};

use crate::generate_schema;

const DEFAULT_MAX_RESULTS: usize = 200;
const DEFAULT_MAX_OUTPUT_CHARS: usize = 20_000;

/// Inspects repository status through a fixed read-only git command.
pub struct GitStatusTool;

impl GitStatusTool {
    /// Create a read-only repository status tool.
    pub fn new() -> Self {
        Self
    }
}

impl Default for GitStatusTool {
    fn default() -> Self {
        Self::new()
    }
}

/// Inspects bounded repository diffs through fixed read-only git commands.
pub struct GitDiffTool;

impl GitDiffTool {
    /// Create a read-only repository diff tool.
    pub fn new() -> Self {
        Self
    }
}

impl Default for GitDiffTool {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Deserialize, JsonSchema)]
struct GitStatusInput {
    /// Repository root or subdirectory. Defaults to current directory.
    #[serde(default)]
    path: Option<String>,
    /// Include untracked files. Defaults to true.
    #[serde(default = "default_true")]
    include_untracked: bool,
    /// Maximum changed paths. Defaults to 200.
    #[serde(
        default,
        deserialize_with = "crate::deserialize_optional_positive_usize"
    )]
    #[schemars(range(min = 1))]
    max_results: Option<usize>,
}

#[derive(Debug, Serialize)]
struct GitStatusOutput {
    branch: Option<String>,
    staged: Vec<GitStatusEntry>,
    unstaged: Vec<GitStatusEntry>,
    untracked: Vec<GitStatusEntry>,
    count: usize,
    truncated: bool,
}

#[derive(Debug, Serialize, Clone)]
struct GitStatusEntry {
    path: String,
    status: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct GitDiffInput {
    /// Repository root or subdirectory. Defaults to current directory.
    #[serde(default)]
    path: Option<String>,
    /// Show staged diff instead of working tree diff. Defaults to false.
    #[serde(default)]
    staged: bool,
    /// Optional path filters.
    #[serde(default)]
    paths: Vec<String>,
    /// Maximum output characters. Defaults to 20000.
    #[serde(default)]
    max_output_chars: Option<usize>,
}

#[derive(Debug, Serialize)]
struct GitDiffOutput {
    staged: bool,
    paths: Vec<String>,
    summary: Vec<String>,
    diff: String,
    truncated: bool,
}

#[async_trait]
impl Tool for GitStatusTool {
    fn declared_write_footprint(
        &self,
        _: &Value,
        _: &ToolExecutionContext,
        _: usize,
    ) -> ai_agents_core::Result<Option<ai_agents_core::autonomy::ToolWriteFootprint>> {
        Ok(Some(ai_agents_core::autonomy::ToolWriteFootprint::empty(
            "builtin.git_status.inspect.v1",
        )))
    }
    fn id(&self) -> &str {
        "git_status"
    }

    fn name(&self) -> &str {
        "Git Status"
    }

    fn description(&self) -> &str {
        "Inspect repository status using bounded read-only git status output."
    }

    fn input_schema(&self) -> Value {
        generate_schema::<GitStatusInput>()
    }

    fn safety_metadata(&self) -> ToolSafetyMetadata {
        vcs_metadata()
    }

    fn policy_bindings(&self) -> ToolPolicyBindings {
        ToolPolicyBindings {
            path_fields: vec![PathPolicyBinding::read("path").with_default_path(".")],
            result_limit_fields: vec![ResultLimitBinding::new(
                "max_results",
                ResultLimitKind::MaxResults,
            )],
            ..Default::default()
        }
    }

    async fn execute(&self, args: Value, ctx: ToolExecutionContext) -> ToolResult {
        let input: GitStatusInput = match serde_json::from_value(args) {
            Ok(input) => input,
            Err(error) => return ToolResult::error(format!("Invalid input: {}", error)),
        };
        if let Err(error) = crate::validate_positive_max_results(ctx.limits.max_results) {
            return ToolResult::error(format!("Invalid result limit: {error}"));
        }
        let cwd = PathBuf::from(input.path.unwrap_or_else(|| ".".to_string()));
        if let Err(reason) = validate_path(&cwd) {
            return ToolResult::error(reason);
        }
        let branch = run_git(&cwd, &["branch", "--show-current"])
            .await
            .ok()
            .map(|output| output.trim().to_string())
            .filter(|output| !output.is_empty());
        let mut args = vec!["status", "--porcelain=v1", "--branch"];
        if !input.include_untracked {
            args.push("--untracked-files=no");
        }
        let raw = match run_git(&cwd, &args).await {
            Ok(raw) => raw,
            Err(error) => return ToolResult::error(error),
        };
        let max_results = input
            .max_results
            .unwrap_or(DEFAULT_MAX_RESULTS)
            .min(ctx.limits.max_results.unwrap_or(DEFAULT_MAX_RESULTS));
        let mut staged = Vec::new();
        let mut unstaged = Vec::new();
        let mut untracked = Vec::new();
        for line in raw.lines() {
            if line.starts_with("##") || line.len() < 3 {
                continue;
            }
            let bytes = line.as_bytes();
            let x = bytes[0] as char;
            let y = bytes[1] as char;
            let path = line[3..].to_string();
            if path_contains_git(&path) {
                continue;
            }
            if x == '?' && y == '?' {
                untracked.push(GitStatusEntry {
                    path,
                    status: "untracked".to_string(),
                });
                continue;
            }
            if x != ' ' {
                staged.push(GitStatusEntry {
                    path: path.clone(),
                    status: x.to_string(),
                });
            }
            if y != ' ' {
                unstaged.push(GitStatusEntry {
                    path,
                    status: y.to_string(),
                });
            }
        }
        let total = staged.len() + unstaged.len() + untracked.len();
        truncate_status_entries(&mut staged, max_results);
        let remaining = max_results.saturating_sub(staged.len());
        truncate_status_entries(&mut unstaged, remaining);
        let remaining = max_results.saturating_sub(staged.len() + unstaged.len());
        truncate_status_entries(&mut untracked, remaining);
        let count = staged.len() + unstaged.len() + untracked.len();
        let output = GitStatusOutput {
            branch,
            staged,
            unstaged,
            untracked,
            count,
            truncated: count < total,
        };
        json_result(&output, output.truncated, None)
    }
}

#[async_trait]
impl Tool for GitDiffTool {
    fn declared_write_footprint(
        &self,
        _: &Value,
        _: &ToolExecutionContext,
        _: usize,
    ) -> ai_agents_core::Result<Option<ai_agents_core::autonomy::ToolWriteFootprint>> {
        Ok(Some(ai_agents_core::autonomy::ToolWriteFootprint::empty(
            "builtin.git_diff.inspect.v1",
        )))
    }
    fn id(&self) -> &str {
        "git_diff"
    }

    fn name(&self) -> &str {
        "Git Diff"
    }

    fn description(&self) -> &str {
        "Inspect bounded repository diffs using fixed read-only git diff commands."
    }

    fn input_schema(&self) -> Value {
        generate_schema::<GitDiffInput>()
    }

    fn safety_metadata(&self) -> ToolSafetyMetadata {
        vcs_metadata()
    }

    fn policy_bindings(&self) -> ToolPolicyBindings {
        ToolPolicyBindings {
            path_fields: vec![PathPolicyBinding::read("path").with_default_path(".")],
            result_limit_fields: vec![ResultLimitBinding::new(
                "max_output_chars",
                ResultLimitKind::MaxOutputChars,
            )],
            ..Default::default()
        }
    }

    async fn execute(&self, args: Value, ctx: ToolExecutionContext) -> ToolResult {
        let input: GitDiffInput = match serde_json::from_value(args) {
            Ok(input) => input,
            Err(error) => return ToolResult::error(format!("Invalid input: {}", error)),
        };
        let cwd = PathBuf::from(input.path.clone().unwrap_or_else(|| ".".to_string()));
        if let Err(reason) = validate_path(&cwd) {
            return ToolResult::error(reason);
        }
        for path in &input.paths {
            if path_contains_git(path) {
                return ToolResult::error("Path filters cannot reference raw .git contents");
            }
        }
        let max_output_chars = input
            .max_output_chars
            .unwrap_or(DEFAULT_MAX_OUTPUT_CHARS)
            .min(
                ctx.limits
                    .max_output_chars
                    .unwrap_or(DEFAULT_MAX_OUTPUT_CHARS),
            );
        let mut diff_args = vec![
            "diff",
            "--no-ext-diff",
            "--no-textconv",
            "--src-prefix=a/",
            "--dst-prefix=b/",
        ];
        if input.staged {
            diff_args.push("--cached");
        }
        let mut summary_args = vec!["diff", "--no-ext-diff", "--no-textconv", "--name-status"];
        if input.staged {
            summary_args.push("--cached");
        }
        if !input.paths.is_empty() {
            diff_args.push("--");
            summary_args.push("--");
            for path in &input.paths {
                diff_args.push(path);
                summary_args.push(path);
            }
        }
        let summary_raw = match run_git(&cwd, &summary_args).await {
            Ok(data) => data,
            Err(error) => return ToolResult::error(error),
        };
        let diff_raw = match run_git(&cwd, &diff_args).await {
            Ok(diff) => diff,
            Err(error) => return ToolResult::error(error),
        };
        let (diff, truncated) = truncate_chars(diff_raw, max_output_chars);
        let output = GitDiffOutput {
            staged: input.staged,
            paths: input.paths,
            summary: summary_raw.lines().map(str::to_string).collect(),
            diff,
            truncated,
        };
        json_result(&output, truncated, Some(max_output_chars))
    }
}

fn vcs_metadata() -> ToolSafetyMetadata {
    ToolSafetyMetadata {
        read_only: true,
        concurrency_safe: true,
        operation: ToolOperationKind::VcsInspect,
        side_effect_level: ToolSideEffectLevel::None,
        requires_network: false,
        destructive: false,
        open_world: false,
        host_dependent: true,
        requires_user_interaction: false,
        supports_cancellation: false,
        default_requires_approval: false,
        should_defer_schema: false,
        max_output_chars: Some(DEFAULT_MAX_OUTPUT_CHARS),
        max_result_size_chars: Some(DEFAULT_MAX_OUTPUT_CHARS),
    }
}

// Bound collection before parsing, including status summaries and data that will later be shortened.
const MAX_GIT_BYTES: usize = 4 * 1024 * 1024;

fn inspection(cwd: &Path) -> tokio::process::Command {
    let mut cmd = tokio::process::Command::new("git");
    cmd.args([
        "--no-pager",
        "--no-optional-locks",
        "-c",
        "core.fsmonitor=false",
        "-c",
        "core.untrackedCache=false",
    ])
    .current_dir(cwd)
    .stdin(Stdio::null())
    .stdout(Stdio::piped())
    .stderr(Stdio::null())
    .kill_on_drop(true);
    cmd
}

async fn bounded_output(
    mut command: tokio::process::Command,
    limit: usize,
) -> Result<Vec<u8>, String> {
    use tokio::io::AsyncReadExt;
    let mut child = command
        .spawn()
        .map_err(|_| "Git inspection could not start")?;
    let mut output = Vec::new();
    let result = tokio::time::timeout(std::time::Duration::from_secs(30), async {
        let mut stdout = child
            .stdout
            .take()
            .ok_or("Git output is unavailable")?
            .take(limit as u64 + 1);
        stdout
            .read_to_end(&mut output)
            .await
            .map_err(|_| "Git output is unavailable")?;
        if output.len() > limit {
            return Err("Git inspection exceeded the byte limit");
        }
        let exit = child
            .wait()
            .await
            .map_err(|_| "Git exit status is unavailable")?;
        if !exit.success() {
            return Err("Git inspection did not succeed");
        }
        Ok(())
    })
    .await
    .unwrap_or(Err("Git inspection timed out"));
    if let Err(reason) = result {
        let _ = child.start_kill();
        let _ = child.wait().await;
        return Err(reason.into());
    }
    Ok(output)
}

async fn run_git(cwd: &Path, args: &[&str]) -> Result<String, String> {
    let mut cmd = inspection(cwd);
    cmd.args(args);
    let bytes = bounded_output(cmd, MAX_GIT_BYTES).await?;
    String::from_utf8(bytes).map_err(|_| "Git output is not UTF-8".into())
}

fn validate_path(path: &Path) -> Result<(), String> {
    for component in path.components() {
        let Component::Normal(value) = component else {
            continue;
        };
        if value.to_string_lossy() == ".git" {
            return Err(
                "VCS tools inspect repository metadata but do not expose raw .git paths"
                    .to_string(),
            );
        }
    }
    Ok(())
}

fn path_contains_git(path: &str) -> bool {
    Path::new(path).components().any(|component| {
        matches!(component, Component::Normal(value) if value.to_string_lossy() == ".git")
    })
}

fn truncate_status_entries(entries: &mut Vec<GitStatusEntry>, max_len: usize) {
    entries.truncate(max_len);
}

fn truncate_chars(text: String, max_chars: usize) -> (String, bool) {
    let mut chars = text.chars();
    let truncated: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        (truncated, true)
    } else {
        (text, false)
    }
}

fn json_result<T: Serialize>(
    output: &T,
    truncated: bool,
    max_output_chars: Option<usize>,
) -> ToolResult {
    let json = match serde_json::to_string(output) {
        Ok(json) => json,
        Err(error) => return ToolResult::error(format!("Serialization error: {}", error)),
    };
    let mut metadata = HashMap::new();
    metadata.insert("truncated".to_string(), Value::Bool(truncated));
    if let Some(max) = max_output_chars {
        metadata.insert("max_output_chars".to_string(), Value::from(max));
    }
    ToolResult::ok_with_metadata(json, metadata)
}

fn default_true() -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;
    use tempfile::tempdir;
    fn setup(cwd: &Path, args: &[&str]) {
        let status = Command::new("git")
            .current_dir(cwd)
            .args(args)
            .stdout(Stdio::null())
            .status()
            .unwrap();
        assert!(status.success());
    }

    fn git_available() -> bool {
        Command::new("git")
            .arg("--version")
            .output()
            .map(|output| output.status.success())
            .unwrap_or(false)
    }

    fn init_repo() -> tempfile::TempDir {
        let dir = tempdir().unwrap();
        setup(dir.path(), &["init"]);
        setup(dir.path(), &["config", "user.email", "test@example.com"]);
        setup(dir.path(), &["config", "user.name", "Test User"]);
        dir
    }

    #[tokio::test]
    async fn selected_git_queries_are_literal_and_bounded_at_collection() {
        if !git_available() {
            return;
        }
        let dir = init_repo();
        let root = dir.path();
        let target = Path::new("readme[1].txt");
        std::fs::write(root.join(target), "v1").unwrap();
        std::fs::write(root.join("readme1.txt"), "unselected").unwrap();
        setup(root, &["add", "--all"]);
        setup(root, &["commit", "-m", "baseline"]);
        std::fs::write(root.join(target), "v2").unwrap();
        setup(root, &["add", "--all"]);
        let snapshots = GitStatusTool::new()
            .read_file_versions(root, target, 2)
            .await
            .unwrap();
        assert_eq!(snapshots.head.unwrap().bytes, b"v1");
        assert_eq!(snapshots.index.unwrap().bytes, b"v2");
        for path in ["..", ".git/index", "sub/../readme1.txt"] {
            assert!(
                GitStatusTool::new()
                    .read_file_versions(root, Path::new(path), 1024)
                    .await
                    .is_err()
            );
        }
        std::fs::write(root.join(target), "private-content".repeat(50_000)).unwrap();
        setup(root, &["add", "--all"]);
        let error = GitStatusTool::new()
            .read_file_versions(root, target, 4096)
            .await
            .err()
            .unwrap();
        assert!(!error.contains("private-content"));
        assert!(!error.contains("readme"));
        assert!(run_git(root, &["status", "--porcelain"]).await.is_ok());
    }

    #[tokio::test]
    async fn git_reader_omits_errors_from_an_unavailable_repository() {
        if !git_available() {
            return;
        }
        let root = tempdir().unwrap();
        let error = GitStatusTool::new()
            .read_file_versions(root.path(), Path::new("private-path"), 512)
            .await
            .err()
            .unwrap();
        assert!(!error.contains("private-path"));
    }

    #[tokio::test]
    async fn git_status_rejects_zero_max_results_before_running_git() {
        let result = GitStatusTool::new()
            .execute(
                serde_json::json!({"path": "missing", "max_results": 0}),
                ai_agents_core::ToolExecutionContext::test("test"),
            )
            .await;
        assert!(!result.success);
        assert!(result.output.contains("max_results must be greater than 0"));
    }

    #[tokio::test]
    async fn git_status_rejects_zero_execution_context_limit_before_running_git() {
        let mut context = ai_agents_core::ToolExecutionContext::test("test");
        context.limits.max_results = Some(0);
        let result = GitStatusTool::new()
            .execute(serde_json::json!({"path": "missing"}), context)
            .await;
        assert!(!result.success);
        assert!(result.output.contains("max_results must be greater than 0"));
    }

    #[tokio::test]
    async fn git_status_reports_untracked_files() {
        if !git_available() {
            return;
        }
        let dir = init_repo();
        std::fs::write(dir.path().join("a.txt"), "hello").unwrap();
        let result = GitStatusTool::new()
            .execute(
                serde_json::json!({"path": dir.path()}),
                ai_agents_core::ToolExecutionContext::test("test"),
            )
            .await;
        assert!(result.success);
        assert!(result.output.contains("untracked"));
    }

    #[tokio::test]
    async fn git_diff_returns_bounded_diff() {
        if !git_available() {
            return;
        }
        let dir = init_repo();
        std::fs::write(dir.path().join("a.txt"), "hello\n").unwrap();
        setup(dir.path(), &["add", "a.txt"]);
        setup(dir.path(), &["commit", "-m", "initial"]);
        std::fs::write(dir.path().join("a.txt"), "hello\nworld\n").unwrap();
        let result = GitDiffTool::new()
            .execute(
                serde_json::json!({"path": dir.path(), "max_output_chars": 20}),
                ai_agents_core::ToolExecutionContext::test("test"),
            )
            .await;
        assert!(result.success);
        assert!(result.output.contains("truncated"));
    }
}
