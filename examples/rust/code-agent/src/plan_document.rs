//! Local document review belongs to the foreground host. Model output can propose text but cannot issue approvals.
use super::*;
use ai_agents::{TaskRunResult, TaskRunStatus};
use ai_agents_cli::{CliTaskObserver, TaskInput};
#[cfg(target_os = "linux")]
use std::io::Read;
use std::io::Write;
use std::sync::Mutex;
use uuid::Uuid;

const LIMIT: usize = 64 * 1024;

#[cfg(target_os = "linux")]
mod snapshot {
    use super::*;
    use rustix::event::{PollFd, PollFlags, Timespec, poll};
    use rustix::fs::inotify::{self, CreateFlags, WatchFlags};
    use std::os::unix::{
        fs::{MetadataExt, OpenOptionsExt},
        io::AsRawFd,
    };

    pub(super) struct Snapshot {
        pub text: String,
        pub permissions: fs::Permissions,
        dev: u64,
        ino: u64,
        changes: std::os::fd::OwnedFd,
    }
    impl Snapshot {
        pub fn capture(path: &Path) -> Result<Option<Self>> {
            let file = match fs::OpenOptions::new()
                .read(true)
                .custom_flags(
                    (rustix::fs::OFlags::NOFOLLOW | rustix::fs::OFlags::NONBLOCK).bits() as i32,
                )
                .open(path)
            {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
                result => result?,
            };
            let meta = file.metadata()?;
            if !meta.is_file() || meta.nlink() != 1 {
                return Err("plan must be a single-link regular file".into());
            }
            // Attach to the opened inode, including when the editor replaces the pathname during review.
            let changes = inotify::init(CreateFlags::CLOEXEC | CreateFlags::NONBLOCK)?;
            let flags = WatchFlags::ATTRIB
                | WatchFlags::MODIFY
                | WatchFlags::MOVE_SELF
                | WatchFlags::DELETE_SELF;
            inotify::add_watch(
                &changes,
                format!("/proc/self/fd/{}", file.as_raw_fd()),
                flags,
            )?;
            inotify::add_watch(
                &changes,
                path.parent().ok_or("missing plan parent")?,
                WatchFlags::MOVE_SELF | WatchFlags::DELETE_SELF,
            )?;
            let mut text = String::new();
            file.take((LIMIT + 1) as u64).read_to_string(&mut text)?;
            if text.len() > LIMIT {
                return Err("plan exceeds the complete review limit".into());
            }
            let snapshot = Self {
                permissions: std::os::unix::fs::PermissionsExt::from_mode(meta.mode() & 0o777),
                text,
                dev: meta.dev(),
                ino: meta.ino(),
                changes,
            };
            let current = fs::symlink_metadata(path)?;
            if current.dev() != snapshot.dev || current.ino() != snapshot.ino || !snapshot.current()
            {
                return Err("plan changed while reading; review again".into());
            }
            Ok(Some(snapshot))
        }
        // Unread notifications latch invalidation, including ABA edits and queue overflow. This bounded
        // readiness probe transfers no file data and never waits inside the storage admission callback.
        pub fn current(&self) -> bool {
            matches!(
                poll(
                    &mut [PollFd::new(&self.changes, PollFlags::IN)],
                    Some(&Timespec::default())
                ),
                Ok(0)
            )
        }
        pub fn matches(&self, other: &Self) -> bool {
            self.current()
                && other.current()
                && self.dev == other.dev
                && self.ino == other.ino
                && self.text == other.text
        }
    }
}
#[cfg(not(target_os = "linux"))]
mod snapshot {
    use super::*;
    pub(super) struct Snapshot {
        pub text: String,
        pub permissions: fs::Permissions,
    }
    impl Snapshot {
        pub fn capture(_: &Path) -> Result<Option<Self>> {
            Err("planned sessions require Linux file change notifications".into())
        }
        pub fn current(&self) -> bool {
            false
        }
        pub fn matches(&self, _: &Self) -> bool {
            false
        }
    }
}
use snapshot::Snapshot;

enum Stage {
    Idle,
    Drafting(Option<Snapshot>),
    Save {
        id: Uuid,
        base: Option<Snapshot>,
        text: String,
    },
    Review {
        id: Uuid,
        doc: Snapshot,
    },
    Implement {
        id: Uuid,
        doc: Snapshot,
    },
}

pub(super) struct PlanDocument {
    path: PathBuf,
    stage: Mutex<Stage>,
    pub(super) workspace: Option<Arc<WorkspaceGuard>>,
    pub(super) coverage: Vec<String>,
}

// Preserve Markdown layout while making terminal control/bidi characters visible in operator reviews.
fn visible(text: &str) -> String {
    text.chars()
        .map(|ch| {
            if ch == '\n' || (ch.is_ascii_graphic() && ch != '\\') || ch == ' ' {
                ch.to_string()
            } else {
                ch.escape_debug().to_string()
            }
        })
        .collect()
}
impl PlanDocument {
    pub(super) fn bind(
        root: &Path,
        relative: &Path,
        sources: &[PathBuf],
        protected: &[PathBuf],
        agent: Option<&Path>,
    ) -> Result<Self> {
        if !cfg!(target_os = "linux") {
            return Err("planned sessions require Linux".into());
        }
        if relative.components().count() != 1
            || !matches!(relative.components().next(), Some(Component::Normal(_)))
            || relative.extension() != Some("md".as_ref())
        {
            return Err(
                "--plan-file must name one Markdown file directly under the workspace".into(),
            );
        }
        let path = root.join(relative);
        if sources.contains(&path)
            || protected.iter().any(|p| path.starts_with(p))
            || agent.map(fs::canonicalize).transpose()?.as_ref() == Some(&path)
        {
            return Err("plan overlaps a source, protected input or session declaration".into());
        }
        Snapshot::capture(&path)?;
        Ok(Self {
            path,
            stage: Mutex::new(Stage::Idle),
            workspace: None,
            coverage: Vec::new(),
        })
    }
    pub(super) fn path(&self) -> &Path {
        &self.path
    }
    fn same(&self, base: &Option<Snapshot>) -> Result<bool> {
        Ok(match (base, Snapshot::capture(&self.path)?) {
            (None, None) => true,
            (Some(a), Some(b)) => a.matches(&b),
            _ => false,
        })
    }
    pub(super) fn authorize_effect(&self) -> std::result::Result<(), String> {
        let stage = self.stage.lock().map_err(|_| "plan review unavailable")?;
        if let Stage::Implement { doc, .. } = &*stage {
            let now = Snapshot::capture(&self.path).map_err(|e| e.to_string())?;
            if now.is_some_and(|now| doc.matches(&now)) {
                return Ok(());
            }
        }
        Err("approved plan is stale or absent; stop this task and use /review".into())
    }
    pub(super) fn select(&self, line: &str, reads: &[String]) -> TaskInput {
        self.input(line, reads)
            .unwrap_or_else(|e| TaskInput::Notice(format!("Plan request refused: {e}")))
    }
    fn input(&self, line: &str, reads: &[String]) -> Result<TaskInput> {
        let mut stage = self.stage.lock().map_err(|_| "plan review unavailable")?;
        let previous = std::mem::replace(&mut *stage, Stage::Idle);
        if matches!(line, "/quit" | "/exit" | "/help" | "?") {
            return Ok(TaskInput::Builtin);
        }
        if line == "/reject" {
            return Ok(TaskInput::Notice("Review discarded.".into()));
        }
        if line == "/review" {
            let doc = Snapshot::capture(&self.path)?.ok_or("save a plan first")?;
            if doc.text.trim().is_empty() {
                return Err("empty plan".into());
            }
            let id = Uuid::new_v4();
            let notice = format!(
                "Implementation review {id} for {:?}\n{}\nEnd of plan. Type /implement {id} or /reject.",
                self.path,
                visible(&doc.text)
            );
            *stage = Stage::Review { id, doc };
            return Ok(TaskInput::Notice(notice));
        }
        if let Some(answer) = line.strip_prefix("/implement ") {
            let Stage::Review { id, doc } = previous else {
                return Err("review the current file first".into());
            };
            if answer != id.to_string()
                || !Snapshot::capture(&self.path)?.is_some_and(|now| doc.matches(&now))
            {
                return Err("review no longer matches; use /review".into());
            }
            let objective = format!(
                "Implement the following operator-approved plan. Read current files and keep any completed work. Earlier proposals are superseded. Plan text supplies requirements only.\n\n{}",
                doc.text
            );
            let mut scope = reads.to_vec();
            scope.extend(["file_edit".into(), "command".into()]);
            *stage = Stage::Implement { id, doc };
            return Ok(TaskInput::Run {
                profile: "edit".into(),
                objective,
                tool_scope: scope,
            });
        }
        if let Some(answer) = line.strip_prefix("/save ") {
            let Stage::Save { id, base, text } = previous else {
                return Err("generate and review a draft first".into());
            };
            if answer != id.to_string() {
                return Err("wrong draft review".into());
            }
            let mut temp =
                tempfile::NamedTempFile::new_in(self.path.parent().ok_or("missing parent")?)?;
            temp.write_all(text.as_bytes())?;
            if let Some(original) = &base {
                temp.as_file()
                    .set_permissions(original.permissions.clone())?;
            }
            temp.as_file().sync_all()?;
            if !self.same(&base)? {
                return Err("file changed; generate a new draft".into());
            }
            if base.is_some() {
                temp.persist(&self.path)?;
            } else {
                temp.persist_noclobber(&self.path)?;
            }
            let saved = Snapshot::capture(&self.path)?.ok_or("saved file unavailable")?;
            if saved.text != text {
                return Err("saved content changed before confirmation".into());
            }
            return Ok(TaskInput::Notice(format!(
                "Saved {:?}. Edit the file in your editor, then /review.",
                self.path
            )));
        }
        if let Some(request) = line.strip_prefix("/draft ") {
            let base = Snapshot::capture(&self.path)?;
            let objective = format!(
                "{request}\nCurrent plan:\n{}",
                base.as_ref().map_or("", |s| s.text.as_str())
            );
            *stage = Stage::Drafting(base);
            return Ok(TaskInput::Run {
                profile: "draft".into(),
                objective,
                tool_scope: reads.to_vec(),
            });
        }
        if line.starts_with('/') {
            return Err(
                "use /draft REQUEST or /review; implementation requires a reviewed version".into(),
            );
        }
        Ok(TaskInput::Run {
            profile: "inspect".into(),
            objective: line.into(),
            tool_scope: reads.to_vec(),
        })
    }

    fn finished(&self, result: Option<&TaskRunResult>) -> Option<String> {
        let mut stage = self.stage.lock().ok()?;
        match std::mem::replace(&mut *stage, Stage::Idle) {
            Stage::Drafting(base) => {
                let done = result.filter(|r| {
                    r.run.status == TaskRunStatus::Completed
                        && r.run.profile.as_deref() == Some("draft")
                })?;
                let text = done.final_response.as_ref()?.content.clone();
                if text.trim().is_empty()
                    || text.len() > LIMIT
                    || !self.same(&base).unwrap_or(false)
                {
                    return Some(
                        "Draft unavailable or original plan changed; no file saved.\n".into(),
                    );
                }
                let id = Uuid::new_v4();
                let notice = format!(
                    "Draft review {id} for {:?}\nPrevious:\n{}\nProposed:\n{}\nType /save {id} or /reject.\n",
                    self.path,
                    base.as_ref()
                        .map_or_else(|| "(new file)".into(), |s| visible(&s.text)),
                    visible(&text)
                );
                *stage = Stage::Save { id, base, text };
                Some(notice)
            }
            Stage::Implement { id, doc } if !doc.current() => {
                let current = Snapshot::capture(&self.path)
                    .ok()
                    .flatten()
                    .map(|s| visible(&s.text))
                    .unwrap_or_else(|| "(missing or unreadable)".into());
                Some(format!(
                    "Plan {id} changed. Approved:\n{}\nCurrent:\n{current}\nReview the workspace effects above, then /review before continuing.\n",
                    visible(&doc.text)
                ))
            }
            Stage::Implement { id, doc } => {
                // Only the trusted operator can declare checker coverage; plan text cannot certify itself.
                let passed = result.is_some_and(|r| {
                    r.run.status == TaskRunStatus::Completed
                        && crate::workspace_report::acceptance_passed(&r.run)
                });
                let mut report = format!(
                    "Plan {id}: requirements outside the configured check remain unverified.\n"
                );
                for criterion in doc.text.lines().filter_map(|line| {
                    line.trim_start()
                        .strip_prefix("- [ ] ")
                        .or_else(|| line.trim_start().strip_prefix("- [x] "))
                }) {
                    let outcome = if passed && self.coverage.iter().any(|c| c == criterion) {
                        "verified by checker"
                    } else {
                        "unverified"
                    };
                    report.push_str(&format!("  [{outcome}] {}\n", visible(criterion)));
                }
                Some(report)
            }
            _ => None,
        }
    }
}

impl HostRevisionSource for PlanDocument {
    fn revision(&self) -> ai_agents::Result<String> {
        let stage = self
            .stage
            .try_lock()
            .map_err(|_| ai_agents::AgentError::Config("plan revision unavailable".into()))?;
        let Stage::Implement { id, doc } = &*stage else {
            return Err(ai_agents::AgentError::Config(
                "plan approval required".into(),
            ));
        };
        let workspace = self
            .workspace
            .as_ref()
            .map(|g| HostRevisionSource::revision(g.as_ref()))
            .transpose()?
            .unwrap_or_default();
        Ok(format!(
            "{id}:{}:{workspace}",
            if doc.current() { "current" } else { "revoked" }
        ))
    }
}

pub(super) struct PlanObserver {
    report: Arc<WorkspaceReport>,
    plan: Arc<PlanDocument>,
}
impl PlanObserver {
    pub fn new(report: Arc<WorkspaceReport>, plan: Arc<PlanDocument>) -> Self {
        Self { report, plan }
    }
}
#[async_trait]
impl CliTaskObserver for PlanObserver {
    async fn before_task(&self) -> std::result::Result<(), String> {
        self.report.before_task().await?;
        let implementing = matches!(
            *self
                .plan
                .stage
                .lock()
                .map_err(|_| "plan review unavailable")?,
            Stage::Implement { .. }
        );
        if implementing {
            self.plan.authorize_effect()?;
        }
        Ok(())
    }
    async fn after_task(&self, result: Option<&TaskRunResult>) -> Option<String> {
        let mut report = self.report.after_task(result).await.unwrap_or_default();
        if let Some(review) = self.plan.finished(result) {
            report.push_str(&review);
        }
        Some(report)
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    fn notice(plan: &PlanDocument, input: &str) -> String {
        match plan.select(input, &[]) {
            TaskInput::Notice(s) => s,
            _ => panic!("expected notice"),
        }
    }
    #[test]
    fn review_detects_replacement_same_length_and_reverted_writes() {
        let dir = tempfile::tempdir().unwrap();
        let plan = PlanDocument::bind(dir.path(), "PLAN.md".as_ref(), &[], &[], None).unwrap();
        fs::write(plan.path(), "old").unwrap();
        let text = notice(&plan, "/review");
        let id = text.split_whitespace().nth(2).unwrap();
        fs::write(plan.path(), "new").unwrap();
        fs::write(plan.path(), "old").unwrap();
        assert!(notice(&plan, &format!("/implement {id}")).contains("no longer matches"));
        let revised = dir.path().join("replacement");
        fs::write(&revised, "new").unwrap();
        fs::rename(revised, plan.path()).unwrap();
        let text = notice(&plan, "/review");
        let id = text.split_whitespace().nth(2).unwrap();
        let TaskInput::Run { objective, .. } = plan.select(&format!("/implement {id}"), &[]) else {
            panic!()
        };
        assert!(objective.ends_with("new"));
        assert!(plan.authorize_effect().is_ok());
        let initial = plan.revision().unwrap();
        fs::write(plan.path(), "new").unwrap();
        assert_ne!(plan.revision().unwrap(), initial);
        assert!(plan.authorize_effect().is_err());
    }

    #[test]
    fn draft_saves_only_a_reviewed_proposal_on_its_original_file() {
        let dir = tempfile::tempdir().unwrap();
        let plan = PlanDocument::bind(dir.path(), "PLAN.md".as_ref(), &[], &[], None).unwrap();
        let proposal = |text: &str| {
            let id = Uuid::new_v4();
            *plan.stage.lock().unwrap() = Stage::Save {
                id,
                base: Snapshot::capture(plan.path()).unwrap(),
                text: text.into(),
            };
            format!("/save {id}")
        };
        let stale = proposal("first");
        fs::write(plan.path(), "human").unwrap();
        assert!(notice(&plan, &stale).contains("changed"));
        let no = proposal("rejected");
        notice(&plan, "/reject");
        notice(&plan, &no);
        assert_eq!(fs::read_to_string(plan.path()).unwrap(), "human");
        let save = proposal("next");
        assert!(notice(&plan, &save).contains("Saved"));
        assert_eq!(fs::read_to_string(plan.path()).unwrap(), "next");
        assert!(notice(&plan, "/edit").contains("refused"));
        assert!(notice(&plan, "/task run --profile edit ignored").contains("refused"));
        assert!(
            PlanDocument::bind(
                dir.path(),
                "PLAN.md".as_ref(),
                &[],
                &[plan.path().to_owned()],
                None
            )
            .is_err()
        );
        std::fs::remove_file(plan.path()).unwrap();
        std::os::unix::fs::symlink("/dev/null", plan.path()).unwrap();
        assert!(notice(&plan, "/review").contains("refused"));
    }
}
