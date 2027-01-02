//! File-scoped comparisons. Reading a comparison neither records a read-before-write grant nor renews test evidence.
use super::*;
use ai_agents::tools::{
    FileVersionEvidence, FileVersionStore, GitFile, GitStatusTool, PathPolicyBinding,
    ToolOperationKind, file_version_evidence,
};
use std::io::Read;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::sync::OnceLock;

pub(super) const TOOLS: [&str; 3] = ["workspace_changes", "git_status", "git_diff"];
const MAX_BYTES: usize = 256 * 1024;
const EXCERPT: usize = 1000;

#[derive(Default)]
pub(super) struct Comparisons {
    initial: Mutex<BTreeMap<PathBuf, Snapshot>>,
    reads: Mutex<BTreeMap<PathBuf, (Snapshot, Watch)>>,
    versions: OnceLock<FileVersionStore>,
}

struct Snapshot {
    file: Option<GitFile>,
    version: Option<FileVersionEvidence>,
}

impl Comparisons {
    // Keep the actual guard store. A comparison cannot satisfy a future edit's read requirement.
    pub fn bind(&self, versions: FileVersionStore) -> Result<()> {
        self.versions
            .set(versions)
            .map_err(|_| "workspace read store already bound".into())
    }

    // The task starts with the user's existing changes. Missing observations are never empty files.
    pub fn begin(&self, root: &Path, targets: &[PathBuf]) {
        let initial = targets
            .iter()
            .filter_map(|p| Some((p.clone(), sample(root, p).ok()?)))
            .collect();
        *self.initial.lock().unwrap() = initial;
        self.reads.lock().unwrap().clear();
    }

    pub fn record_read(&self, root: &Path, path: &Path, watch: Option<Watch>) {
        let sample = sample(root, path).ok().filter(|s| {
            s.version.as_ref().is_some_and(|version| {
                self.versions
                    .get()
                    .is_some_and(|store| store.matches(version))
            })
        });
        let mut reads = self.reads.lock().unwrap();
        reads.remove(path);
        if let (Some(read), Some(watch)) = (sample, watch)
            && watch.current().is_some()
        {
            reads.insert(path.into(), (read, watch));
        }
    }
}

fn sample(root: &Path, path: &Path) -> std::io::Result<Snapshot> {
    let invalid = || std::io::Error::other("selected file unavailable");
    if !tree::discoverable(root, path) {
        return Err(invalid());
    }
    let file = match fs::OpenOptions::new()
        .read(true)
        .custom_flags((rustix::fs::OFlags::NOFOLLOW | rustix::fs::OFlags::NONBLOCK).bits() as i32)
        .open(path)
    {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok(Snapshot {
                file: None,
                version: None,
            });
        }
        Err(_) => return Err(invalid()),
    };
    let meta = file.metadata()?;
    if !meta.is_file() || meta.nlink() != 1 || meta.len() > MAX_BYTES as u64 {
        return Err(invalid());
    }
    let mut bytes = Vec::new();
    file.take(MAX_BYTES as u64 + 1).read_to_end(&mut bytes)?;
    let after = fs::symlink_metadata(path)?;
    if meta.dev() != after.dev()
        || meta.ino() != after.ino()
        || meta.ctime() != after.ctime()
        || meta.ctime_nsec() != after.ctime_nsec()
        || bytes.len() as u64 != meta.len()
    {
        return Err(invalid());
    }
    let version = file_version_evidence(path, &bytes)?;
    Ok(Snapshot {
        file: Some(GitFile {
            bytes,
            executable: meta.mode() & 0o100 != 0,
        }),
        version: Some(version),
    })
}

fn relation(before: Option<&GitFile>, after: Option<&GitFile>) -> &'static str {
    match (before, after) {
        (None, Some(_)) => "added",
        (Some(_), None) => "deleted",
        (Some(a), Some(b)) if a != b => "modified",
        _ => "unchanged",
    }
}

fn text(file: Option<&GitFile>) -> Option<&str> {
    let Some(file) = file else {
        return Some("");
    };
    if file.bytes.contains(&0) {
        return None;
    }
    std::str::from_utf8(&file.bytes).ok()
}

fn span(lines: &[&str], first: usize, last: usize) -> Value {
    let mut chars = lines[first..last].iter().flat_map(|s| s.chars());
    let excerpt: String = chars.by_ref().take(EXCERPT).collect();
    json!({"start_line":first+1,"line_count":last-first,"text":excerpt,"truncated":chars.next().is_some()})
}

// A single enclosing range avoids quadratic patch construction and preserves line endings.
// It is an observation, not a patch, attribution, or evidence of successful verification.
fn difference(before: Option<&GitFile>, after: Option<&GitFile>) -> Value {
    let mut out = json!({"change":relation(before,after),"before_executable":before.map(|v|v.executable),
        "after_executable":after.map(|v|v.executable)});
    let (Some(old), Some(new)) = (text(before), text(after)) else {
        out["ranges"] = json!("unavailable");
        return out;
    };
    if old == new {
        return out;
    }
    let lines: Vec<_> = old.split_inclusive('\n').collect();
    let next: Vec<_> = new.split_inclusive('\n').collect();
    let prefix = lines.iter().zip(&next).take_while(|(a, b)| a == b).count();
    let suffix = lines[prefix..]
        .iter()
        .rev()
        .zip(next[prefix..].iter().rev())
        .take_while(|(a, b)| a == b)
        .count();
    out["before"] = span(&lines, prefix, lines.len() - suffix);
    out["after"] = span(&next, prefix, next.len() - suffix);
    out
}

pub(super) struct Inspection {
    pub id: &'static str,
    pub state: Arc<State>,
}

impl Inspection {
    async fn inspect(&self, args: &Value) -> Result<Value> {
        let selected = self.state.selection.as_ref().ok_or("missing selection")?;
        let snapshots = selected.comparisons.as_ref().ok_or("missing comparison")?;
        let root = &self.state.root;
        let path = Path::new(args["path"].as_str().ok_or("path required")?);
        if !selected.targets.iter().any(|target| target == path) || !tree::discoverable(root, path)
        {
            return Err("select an authorized file".into());
        }
        let relative = path.strip_prefix(root)?;
        if self.state.local.as_ref().is_some_and(|p| !p.is_current()) {
            return Err("policy unavailable".into());
        }
        // An independent watch can describe a change without replacing a stale approval or validation watch.
        let version = self.state.current();
        let temporary = if version.is_none() {
            Some(Watch::for_file(root, path)?)
        } else {
            None
        };
        selected.check_file(root, path).await?;
        let current = sample(root, path)?;
        let now = current.file.as_ref();
        let mut out = json!({"path":relative,"attribution":"unknown"});
        {
            let initial = snapshots.initial.lock().unwrap();
            out["working_copy_since_start"] =
                json!(initial.get(path).map(|s| relation(s.file.as_ref(), now)));
            if self.id == "workspace_changes" {
                out["from_task_start"] = initial
                    .get(path)
                    .map(|s| difference(s.file.as_ref(), now))
                    .unwrap_or_else(|| json!({"change":"unknown"}));
            }
        }
        if self.id == "workspace_changes" {
            let reads = snapshots.reads.lock().unwrap();
            if let Some((old, seen)) = reads.get(path) {
                out["from_last_read"] = difference(old.file.as_ref(), now);
                out["read_current"] =
                    json!(seen.current().is_some() && old.version == current.version);
            } else {
                out["read_current"] = Value::Null;
            }
            out["fresh_read_required"] = json!(out["read_current"] != true);
            out["earlier_checks_invalidated"] = json!(
                self.state
                    .tested
                    .lock()
                    .unwrap()
                    .commands
                    .values()
                    .any(|proof| {
                        let check = self
                            .state
                            .local
                            .as_ref()
                            .and_then(|p| p.check(&proof.operands, root));
                        proof.invalidation(version.as_deref(), check).is_some()
                    })
            );
        } else {
            let git = GitStatusTool::new()
                .read_file_versions(root, relative, MAX_BYTES)
                .await?;
            let (head, index) = (git.head.as_ref(), git.index.as_ref());
            if self.id == "git_status" {
                out["staged"] = json!(relation(head, index));
                out["unstaged"] = json!(if index.is_none() && now.is_some() {
                    if git.untracked {
                        "untracked"
                    } else {
                        "ignored"
                    }
                } else {
                    relation(index, now)
                });
            } else if args["staged"] == true {
                out["basis"] = json!("head_to_index");
                out["diff"] = difference(head, index);
            } else {
                out["basis"] = json!("index_to_working_copy");
                out["diff"] = difference(index, now);
            }
        }
        if version != self.state.current()
            || temporary.is_some_and(|w| w.current().is_none())
            || self.state.local.as_ref().is_some_and(|p| !p.is_current())
            || !tree::discoverable(root, path)
        {
            return Err("workspace changed during inspection".into());
        }
        Ok(out)
    }
}

#[async_trait]
impl Tool for Inspection {
    fn id(&self) -> &str {
        self.id
    }
    fn name(&self) -> &str {
        self.id
    }
    fn description(&self) -> &str {
        match self.id {
            "git_status" => {
                "Compare HEAD, index and working bytes of one operator-selected file. No rename detection."
            }
            "git_diff" => {
                "Inspect one selected file's enclosing changed range. Set staged for HEAD to index."
            }
            _ => {
                "Show changes since task start and the last read. This does not authorize editing or validate tests."
            }
        }
    }
    fn input_schema(&self) -> Value {
        let mut schema = json!({"type":"object","required":["path"],"additionalProperties":false,
            "properties":{"path":{"type":"string","description":"Absolute path of one operator-selected file."}}});
        if self.id == "git_diff" {
            schema["properties"]["staged"] = json!({"type":"boolean","default":false});
        }
        schema
    }
    fn policy_bindings(&self) -> ToolPolicyBindings {
        ToolPolicyBindings {
            path_fields: vec![PathPolicyBinding::read("path")],
            ..Default::default()
        }
    }
    fn safety_metadata(&self) -> ToolSafetyMetadata {
        let op = if self.id == "workspace_changes" {
            ToolOperationKind::Read
        } else {
            ToolOperationKind::VcsInspect
        };
        ToolSafetyMetadata {
            host_dependent: true,
            ..ToolSafetyMetadata::read_only(op)
        }
    }
    fn declared_write_footprint(
        &self,
        _: &Value,
        _: &ToolExecutionContext,
        _: usize,
    ) -> ai_agents::Result<Option<ai_agents::autonomy::ToolWriteFootprint>> {
        Ok(Some(ai_agents::autonomy::ToolWriteFootprint::empty(
            "repository.inspect.v1",
        )))
    }
    async fn execute(&self, args: Value, ctx: ToolExecutionContext) -> ToolResult {
        if args.as_object().is_none_or(|o| {
            o.iter().any(|(k, v)| {
                k != "path" && !(self.id == "git_diff" && k == "staged" && v.is_boolean())
            })
        }) {
            return ToolResult::error("Expected one selected file");
        }
        let Ok(data) = self.inspect(&args).await else {
            return ToolResult::error(
                "Selected file comparison unavailable. Check scope, size and current versions.",
            );
        };
        let encoded = data.to_string();
        let limit = ctx
            .limits
            .max_output_chars
            .unwrap_or(20_000)
            .min(ctx.limits.max_result_chars.unwrap_or(20_000));
        if encoded.chars().count() > limit {
            return ToolResult::error("Output limit cannot fit the selected comparison");
        }
        ToolResult::ok(encoded)
    }
}
