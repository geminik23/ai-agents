//! Inspect one literal file without loading a repository-wide status, running content filters or following renames.
use super::*;
use std::path::Component;

/// Raw, bounded data for one regular Git blob. The host decides which ranges may be disclosed.
#[derive(Eq, PartialEq)]
pub struct GitFile {
    pub bytes: Vec<u8>,
    pub executable: bool,
}

/// Committed and staged versions of the same path. These are independent of any task's initial working copy.
pub struct GitFileVersions {
    pub head: Option<GitFile>,
    pub index: Option<GitFile>,
    pub untracked: bool,
}

const UNAVAILABLE: &str = "Selected Git file is unavailable";

impl GitStatusTool {
    /// Read the HEAD and index blobs for an authorized relative file in a host-selected, ordinary checkout.
    /// The caller must restrict the root and file and verify freshness before disclosing results.
    /// Unborn HEADs, unmerged entries, links, submodules and file-to-tree changes are unsupported.
    pub async fn read_file_versions(
        &self,
        root: &Path,
        relative: &Path,
        max_bytes: usize,
    ) -> Result<GitFileVersions, String> {
        if !root.is_absolute()
            || relative.as_os_str().is_empty()
            || relative
                .components()
                .any(|c| !matches!(c,Component::Normal(name) if name!=".git"))
            || !std::fs::symlink_metadata(root.join(".git")).is_ok_and(|m| m.is_dir())
            || max_bytes == 0
            || max_bytes > MAX_GIT_BYTES
        {
            return Err(UNAVAILABLE.into());
        }
        let name = relative.to_str().ok_or(UNAVAILABLE)?;
        let first = entries(root, name).await?;
        let head = blob(root, first.0.as_ref(), max_bytes).await?;
        let index = blob(root, first.1.as_ref(), max_bytes).await?;
        if first != entries(root, name).await? {
            return Err("Git entries changed during inspection".into());
        }
        Ok(GitFileVersions {
            head,
            index,
            untracked: first.2,
        })
    }
}

#[derive(PartialEq, Eq)]
struct Entry {
    executable: bool,
    object: String,
}

// Only one exact path and one regular stage-zero entry may cross this boundary.
fn parse(data: &[u8], name: &str, index: bool) -> Result<Option<Entry>, String> {
    if data.is_empty() {
        return Ok(None);
    }
    let entry = data.strip_suffix(b"\0").ok_or(UNAVAILABLE)?;
    let split = entry.iter().position(|b| *b == b'\t').ok_or(UNAVAILABLE)?;
    if &entry[split + 1..] != name.as_bytes() {
        return Err(UNAVAILABLE.into());
    }
    let fields: Vec<_> = std::str::from_utf8(&entry[..split])
        .map_err(|_| UNAVAILABLE)?
        .split(' ')
        .collect();
    let [mode, second, third] = fields.as_slice() else {
        return Err(UNAVAILABLE.into());
    };
    let object = match index {
        true if *third == "0" => *second,
        false if *second == "blob" => *third,
        _ => return Err(UNAVAILABLE.into()),
    };
    if !matches!(object.len(), 40 | 64) || !object.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err(UNAVAILABLE.into());
    }
    Ok(Some(Entry {
        executable: match *mode {
            "100644" => false,
            "100755" => true,
            _ => return Err(UNAVAILABLE.into()),
        },
        object: object.into(),
    }))
}

async fn entries(root: &Path, name: &str) -> Result<(Option<Entry>, Option<Entry>, bool), String> {
    let head = selected(root, &["ls-tree", "-z", "HEAD", "--", name], 8192).await?;
    let index = selected(root, &["ls-files", "--stage", "-z", "--", name], 8192).await?;
    let others = selected(
        root,
        &[
            "ls-files",
            "--others",
            "--exclude-standard",
            "-z",
            "--",
            name,
        ],
        8192,
    )
    .await?;
    if !others.is_empty() && others.strip_suffix(b"\0") != Some(name.as_bytes()) {
        return Err(UNAVAILABLE.into());
    }
    Ok((
        parse(&head, name, false)?,
        parse(&index, name, true)?,
        !others.is_empty(),
    ))
}

async fn blob(root: &Path, entry: Option<&Entry>, max: usize) -> Result<Option<GitFile>, String> {
    let Some(entry) = entry else {
        return Ok(None);
    };
    let bytes = selected(root, &["cat-file", "blob", &entry.object], max).await?;
    Ok(Some(GitFile {
        bytes,
        executable: entry.executable,
    }))
}

// No inherited Git directory, alternate index, pager, helper, hook or credential settings.
// Address objects directly. Never run working-tree conversions, even for a repository with custom attributes.
async fn selected(root: &Path, args: &[&str], max: usize) -> Result<Vec<u8>, String> {
    let mut command = inspection(root);
    command
        .env_clear()
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env(
            "GIT_CONFIG_GLOBAL",
            if cfg!(windows) { "NUL" } else { "/dev/null" },
        )
        .env("GIT_ALLOW_PROTOCOL", "")
        .env("GIT_NO_LAZY_FETCH", "1")
        .env("GIT_NO_REPLACE_OBJECTS", "1")
        .args(["--literal-pathspecs", "--git-dir=.git", "--work-tree=."])
        .args(args);
    #[cfg(target_os = "linux")]
    command.env("PATH", "/usr/bin:/bin");
    bounded_output(command, max)
        .await
        .map_err(|_| UNAVAILABLE.into())
}
