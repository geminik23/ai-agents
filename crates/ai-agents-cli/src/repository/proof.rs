//! Per-input facts from the installed tools. No comparison command, model output or log can create a receipt.
use super::*;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::io::Read;

// Bound the number of distinct observed inputs independently of preview size. Losing a baseline is unknown.
const MAX_FILES: usize = 1024;

#[derive(Default)]
pub(super) struct Ledger {
    pub commands: BTreeMap<String, CommandProof>,
    start: BTreeMap<PathBuf, Option<String>>,
    latest: BTreeMap<PathBuf, (String, Verified)>,
    after_interruption: BTreeMap<PathBuf, String>,
    prior_inputs: BTreeMap<PathBuf, BTreeSet<String>>,
    pub check_content: bool,
    pub origin: Option<Arc<tree::Inputs>>,
    wrote: bool,
    pub assessment: Option<(
        String,
        u64,
        Option<ai_agents::autonomy::ValidationReason>,
        usize,
    )>,
    interrupted: bool,
    pub diagnostics: Vec<Value>,
}

impl Ledger {
    pub fn begin(&mut self) {
        self.origin = None;
        self.wrote = false;
        self.assessment = None;
        self.commands.clear();
        self.start.clear();
        self.after_interruption.clear();
        self.prior_inputs.clear();
        self.latest.clear();
        self.interrupted = false;
    }

    // An external change breaks the chain for previously unseen paths. Never rebase the objective on it.
    pub fn interrupt(&mut self) {
        self.interrupted = true;
        self.assessment = None;
        // An interruption on B must not make a later restoration of an external version of A count as our edit.
        for (path, digest) in std::mem::take(&mut self.after_interruption) {
            let earlier = self.prior_inputs.entry(path.clone()).or_default();
            if earlier.len() >= 16 && !earlier.contains(&digest) {
                // Lose proof rather than forgetting a possible external baseline.
                self.start.remove(&path);
            } else {
                earlier.insert(digest);
            }
        }
        self.latest.clear();
    }

    pub fn read(&mut self, path: &Path, digest: String) {
        if self.interrupted {
            if self.start.contains_key(path) {
                self.after_interruption.entry(path.into()).or_insert(digest);
            }
        } else if self.start.len() < MAX_FILES
            && !self.start.contains_key(path)
            && (!self.wrote
                || !self.check_content
                || self.origin.as_ref().is_some_and(|o| o.unchanged(path)))
        {
            self.start.insert(path.into(), Some(digest));
        }
    }

    pub fn applied(&mut self, path: &Path, call: &str, created: bool, digest: Option<Verified>) {
        self.latest.remove(path);
        self.assessment = None;
        if created
            && !self.interrupted
            && self.start.len() < MAX_FILES
            && (!self.wrote
                || !self.check_content
                || self.origin.as_ref().is_some_and(|o| o.absent(path)))
        {
            self.start.entry(path.into()).or_insert(None);
        }
        self.wrote = true;
        if let Some(mut digest) = digest
            && self.start.contains_key(path)
            && (!self.interrupted || self.after_interruption.contains_key(path))
        {
            // Limit the optional, non-exported text independently of digest coverage and tool previews.
            let retained: usize = self
                .latest
                .values()
                .filter_map(|(_, v)| v.content.as_ref().map(String::len))
                .sum();
            if retained + digest.content.as_ref().map_or(0, String::len) > 4 * 1024 * 1024 {
                digest.content = None;
            }
            self.latest.insert(path.into(), (call.into(), digest));
        }
    }

    // None is missing proof, not a negative comparison. Only the last confirmed call can own the retained change.
    pub fn retained(&self, path: &Path, call: &str) -> Option<bool> {
        let (last, digest) = self.latest.get(path)?;
        let start = self.start.get(path)?;
        digest.guard.current()?;
        Some(
            last == call
                && start.as_ref() != Some(&digest.hash)
                && self.after_interruption.get(path) != Some(&digest.hash)
                && !self
                    .prior_inputs
                    .get(path)
                    .is_some_and(|set| set.contains(&digest.hash)),
        )
    }

    // Only compare prepared witnesses. Missing coverage cannot be presented as no changes.
    pub fn changes(&self) -> (bool, usize) {
        (
            self.wrote,
            self.latest
                .iter()
                .filter(|(path, (call, _))| self.retained(path, call) == Some(true))
                .count(),
        )
    }

    pub fn current(&self) -> bool {
        self.latest
            .values()
            .all(|(_, v)| v.guard.current().is_some())
    }

    pub fn content_matches(&self, root: &Path, goal: &Objective) -> Option<bool> {
        for (name, required) in &goal.lines {
            let (_, v) = self.latest.get(&root.join(name))?;
            v.guard.current()?;
            let text = v.content.as_deref()?;
            if !required
                .iter()
                .all(|expected| text.lines().any(|line| line == expected))
            {
                return Some(false);
            }
        }
        for (name, required) in &goal.contains {
            let (_, v) = self.latest.get(&root.join(name))?;
            v.guard.current()?;
            let text = v.content.as_deref()?;
            if !required.iter().all(|s| text.contains(s.as_str())) {
                return Some(false);
            }
        }
        Some(true)
    }
}

pub(super) struct Verified {
    guard: Watch,
    hash: String,
    content: Option<String>,
}

// Guard each retained change across replacement of the workspace-wide watch on later writes.
pub(super) fn verified_digest(path: &Path, output: &Value, content: bool) -> Option<Verified> {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    let expected = output["version"]["sha256"].as_str()?;
    let len = output["version"]["size_bytes"].as_u64()?;
    let guard = Watch::external(path).ok()?;
    let file = fs::OpenOptions::new()
        .read(true)
        .custom_flags((rustix::fs::OFlags::NOFOLLOW | rustix::fs::OFlags::NONBLOCK).bits() as i32)
        .open(path)
        .ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() || meta.nlink() != 1 || meta.len() != len {
        return None;
    }
    let mut hash = Sha256::new();
    let mut reader = file.take(len.checked_add(1)?);
    let (n, content) = if content && len <= 256 * 1024 {
        let mut bytes = Vec::new();
        let n = reader.read_to_end(&mut bytes).ok()?;
        hash.update(&bytes);
        (n as u64, String::from_utf8(bytes).ok())
    } else {
        (std::io::copy(&mut reader, &mut hash).ok()?, None)
    };
    guard.current()?;
    (n == len && format!("{:x}", hash.finalize()) == expected).then(|| Verified {
        guard,
        hash: expected.to_owned(),
        content,
    })
}

// These are predicates over receipts, never file names to open or grants to execute an operation.
#[derive(serde::Deserialize, serde::Serialize, Clone, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(super) struct Objective {
    pub change: bool,
    pub repair: bool,
    pub paths: BTreeSet<String>,
    pub contains: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub lines: BTreeMap<String, Vec<String>>,
}
impl Objective {
    pub fn parse(value: &str) -> Option<Self> {
        let v: Self = serde_json::from_str(value).ok()?;
        if (!v.change && !v.paths.is_empty())
            || v.contains.iter().chain(&v.lines).any(|(path, values)| {
                !v.paths.contains(path)
                    || values.is_empty()
                    || values.iter().any(|s| s.trim().is_empty())
            })
            || v.lines.values().flatten().any(|s| s.contains(['\r', '\n']))
            || v.paths.len() > MAX_FILES
            || v.paths.iter().any(|p| {
                p.is_empty()
                    || p.len() > 4096
                    || !tree::visible(Path::new(p))
                    || p.split('/').any(|s| s.is_empty() || s == ".")
            })
        {
            return None;
        }
        Some(v)
    }
    pub fn missing(&self, retained: &BTreeSet<String>) -> bool {
        self.change && (retained.is_empty() || !self.paths.is_subset(retained))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn retained_change_needs_the_latest_call_and_all_requested_targets() {
        let mut ledger = Ledger::default();
        let dir = tempfile::tempdir().unwrap();
        let file_a = dir.path().join("A");
        let file_b = dir.path().join("B");
        let a = file_a.as_path();
        let b = file_b.as_path();
        let sample = |path: &Path, value: &str| {
            fs::write(path, value).unwrap();
            Some(Verified {
                guard: Watch::external(path).unwrap(),
                hash: value.into(),
                content: Some(value.into()),
            })
        };
        ledger.read(a, "user".into());
        ledger.read(a, "later".into());
        ledger.applied(a, "one", false, sample(a, "solution"));
        ledger.applied(b, "two", true, sample(b, "new"));
        assert_eq!(ledger.retained(a, "one"), Some(true));
        assert_eq!(ledger.retained(b, "two"), Some(true));
        fs::write(a, "external").unwrap();
        assert!(!ledger.current());
        assert_eq!(ledger.retained(a, "one"), None);
        ledger.applied(a, "three", false, sample(a, "user"));
        assert_eq!(ledger.retained(a, "one"), Some(false));
        assert_eq!(ledger.retained(a, "three"), Some(false));
        let objective =
            Objective::parse(r#"{"change":true,"repair":true,"paths":["A","B"],"contains":{"B":["required section"]}}"#).unwrap();
        assert_eq!(ledger.content_matches(dir.path(), &objective), Some(false));
        ledger.applied(b, "update", false, sample(b, "required section"));
        assert_eq!(ledger.content_matches(dir.path(), &objective), Some(true));
        assert!(objective.missing(&BTreeSet::from(["B".into()])));
        assert!(!objective.missing(&BTreeSet::from(["A".into(), "B".into()])));
        ledger.interrupt();
        assert_eq!(ledger.retained(b, "two"), None);
        ledger.read(Path::new("late"), "unknown".into());
        ledger.read(a, "external".into());
        ledger.applied(a, "edit", false, sample(a, "solution"));
        assert_eq!(ledger.retained(a, "edit"), Some(true));
        // A second interruption on another path cannot erase the pre-edit external baseline.
        ledger.interrupt();
        ledger.read(a, "solution".into());
        ledger.applied(a, "undo", false, sample(a, "external"));
        assert_eq!(ledger.retained(a, "undo"), Some(false));
        ledger.applied(Path::new("late"), "four", false, sample(b, "new"));
        assert_eq!(ledger.retained(Path::new("late"), "four"), None);
        assert!(
            Objective::parse(r#"{"change":true,"repair":true,"paths":["../other"],"contains":{}}"#)
                .is_none()
        );
    }
}
