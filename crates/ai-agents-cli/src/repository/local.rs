// Operator-supplied checks describe what proves an outcome, not which commands may be proposed.
use super::*;
use serde::Deserialize;
use std::collections::HashMap;
use std::io::Read;

use std::os::unix::fs::{MetadataExt, OpenOptionsExt};

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub(super) struct Policy {
    #[serde(skip)]
    pub description: String,
    #[serde(skip)]
    source: PathBuf,
    #[serde(skip)]
    guard: Option<Watch>,
    #[serde(skip)]
    identity: (u64, u64, i64, i64),
    #[serde(default)]
    env: HashMap<String, String>,
    #[serde(default)]
    pub deny_programs: Vec<String>,
    #[serde(default)]
    pub(super) checks: Vec<Check>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Check {
    pub id: String,
    pub(super) argv: Vec<String>,
    evidence: Proof,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum Proof {
    StdoutLine { line: String },
    FreshFile { path: PathBuf, text: String },
}

impl Policy {
    pub fn load(path: &Path, root: &Path) -> Result<Self> {
        let selected = std::path::absolute(path)?;
        let path = path.canonicalize()?;
        if selected != path {
            return Err("use the canonical operator policy path without symbolic links".into());
        }
        if selected.starts_with(root) || path.starts_with(root) || !path.is_file() {
            return Err("choose a trusted operator policy file outside the workspace".into());
        }
        let mut file = fs::File::open(&path)?;
        let meta = file.metadata()?;
        if meta.nlink() != 1 || meta.len() > 1_048_576 {
            return Err("expected a bounded operator policy with one file link".into());
        }
        let mut text = String::new();
        file.read_to_string(&mut text)?;
        let mut policy: Self = serde_yaml::from_str(&text)?;
        policy.guard = Some(Watch::external(&path)?);
        policy.source = selected;
        policy.identity = (meta.dev(), meta.ino(), meta.ctime(), meta.ctime_nsec());
        if !policy.is_current() {
            return Err("operator policy changed during preparation".into());
        }
        let mut ids = std::collections::HashSet::new();
        let mut commands = std::collections::HashSet::new();
        for check in &policy.checks {
            if check.id.trim().is_empty()
                || !ids.insert(&check.id)
                || check.argv.first().is_none_or(String::is_empty)
                || !commands.insert(&check.argv)
            {
                return Err(
                    "each workspace check needs a unique id and exact nonempty argv".into(),
                );
            }
            match &check.evidence {
                Proof::StdoutLine { line }
                    if line.trim().is_empty() || line.contains(['\r', '\n']) =>
                {
                    return Err("expected one nonempty stdout line".into());
                }
                Proof::FreshFile { path, text } => {
                    let parent = path.parent().ok_or("missing output directory")?;
                    if !path.is_absolute()
                        || parent.canonicalize()? != parent
                        || parent.starts_with(root)
                        || path.file_name().is_none()
                        || text.is_empty()
                        || text.len() > 65536
                    {
                        return Err("use a bounded nonempty artifact in a canonical output directory outside the workspace".into());
                    }
                }
                _ => (),
            }
        }
        policy.description = policy.describe();
        Ok(policy)
    }

    pub(super) fn same_source(&self, other: &Self) -> bool {
        self.source == other.source && self.identity == other.identity && self.is_current()
    }

    pub fn observed(&self) -> bool {
        self.guard.as_ref().is_some_and(|w| w.current().is_some())
    }

    pub fn is_current(&self) -> bool {
        fs::metadata(&self.source).is_ok_and(|m| {
            m.is_file()
                && m.nlink() == 1
                && (m.dev(), m.ino(), m.ctime(), m.ctime_nsec()) == self.identity
        })
    }

    fn describe(&self) -> String {
        let checks = self
            .checks
            .iter()
            .map(|c| json!({"id":c.id,"argv":c.argv}))
            .collect::<Vec<_>>();
        format!(
            "Propose non-interactive argv with the absolute workspace cwd under the current operator policy. Runs with local OS privileges. No shell command string or model environment. Registered checks (exact argv at root): {}. Other argv can be reviewed but exit zero alone does not prove a test or artifact.",
            json!(checks)
        )
    }

    pub fn check(&self, args: &Value, root: &Path) -> Option<&Check> {
        if args.get("cwd")?.as_str()? != root.to_str()? {
            return None;
        }
        let argv = args.get("argv")?.as_array()?;
        self.checks.iter().find(|c| {
            c.argv.len() == argv.len()
                && c.argv
                    .iter()
                    .zip(argv)
                    .all(|(word, arg)| arg.as_str() == Some(word))
        })
    }
}

impl Check {
    // Whether the result is an external file is a property of the policy, not its current existence.
    pub(super) fn checks_artifact(&self) -> bool {
        matches!(self.evidence, Proof::FreshFile { .. })
    }

    // External artifacts are not watched workspace inputs. Track replacement even with identical content.
    pub fn artifact_watch(&self) -> Option<Watch> {
        let Proof::FreshFile { path, .. } = &self.evidence else {
            return None;
        };
        Watch::external(path).ok()
    }
    pub fn artifact_version(&self) -> Option<(u64, u64, i64, i64)> {
        let Proof::FreshFile { path, .. } = &self.evidence else {
            return None;
        };
        let meta = fs::symlink_metadata(path).ok()?;
        (meta.is_file()
            && meta.nlink() == 1
            && path.parent()?.canonicalize().ok()? == path.parent()?)
        .then(|| (meta.dev(), meta.ino(), meta.ctime(), meta.ctime_nsec()))
    }
    // Only a new or changed operator-owned output can prove that this invocation built the artifact.
    pub fn ready(&self) -> bool {
        match &self.evidence {
            Proof::StdoutLine { .. } => true,
            Proof::FreshFile { path, text } => matches!(artifact_matches(path, text), Ok(false)),
        }
    }
    pub(super) fn stdout_target(&self) -> Option<&str> {
        match &self.evidence {
            Proof::StdoutLine { line } => Some(line),
            Proof::FreshFile { .. } => None,
        }
    }

    // I/O failure is not a negative observation. A pre-existing matching file proves no fresh effect.
    pub(super) fn verified(&self, fresh: bool, line: Option<bool>) -> Option<bool> {
        match &self.evidence {
            Proof::StdoutLine { .. } => line,
            Proof::FreshFile { path, text } if fresh => artifact_matches(path, text).ok(),
            _ => None,
        }
    }
}

fn artifact_matches(path: &Path, expected: &str) -> std::io::Result<bool> {
    let parent = path
        .parent()
        .ok_or_else(|| std::io::Error::other("invalid artifact path"))?;
    if parent.canonicalize()? != parent {
        return Err(std::io::Error::other("artifact parent changed"));
    }
    let file = match fs::OpenOptions::new()
        .read(true)
        .custom_flags((rustix::fs::OFlags::NOFOLLOW | rustix::fs::OFlags::NONBLOCK).bits() as i32)
        .open(path)
    {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e),
    };
    let meta = file.metadata()?;
    if !meta.is_file() || meta.nlink() != 1 {
        return Err(std::io::Error::other(
            "expected a regular artifact with one link",
        ));
    }
    if meta.len() != expected.len() as u64 {
        return Ok(false);
    }
    let mut bytes = Vec::new();
    file.take(expected.len() as u64 + 1)
        .read_to_end(&mut bytes)?;
    Ok(bytes == expected.as_bytes())
}

pub(super) struct LocalRunner(pub Arc<State>);
#[async_trait]
impl CommandRunner for LocalRunner {
    async fn run_command(
        &self,
        mut req: CommandRequest,
        ctx: ToolExecutionContext,
    ) -> CommandResponse {
        let state = &self.0;
        let Some(policy) = state.local.as_ref() else {
            return command::unavailable("local execution binding expired");
        };
        let cwd = req.cwd.as_deref().map(Path::new);
        if !cwd
            .is_some_and(|p| p.starts_with(&state.root) && p.canonicalize().is_ok_and(|v| v == p))
            || !req.env.is_empty()
            || state.current().is_none()
        {
            return command::unavailable(
                "reviewed workspace inputs changed or invalid local cwd/environment",
            );
        }
        req.env.clone_from(&policy.env);
        state.spawn_checked(req, ctx).await
    }
}
