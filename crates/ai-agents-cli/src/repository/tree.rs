// A review watches the visible source tree. Unread notifications latch invalidation, including ABA edits.
use super::*;
use rustix::event::{PollFd, PollFlags, Timespec, poll};
use rustix::fs::inotify::{self, CreateFlags, WatchFlags};
use std::os::fd::OwnedFd;
use std::os::unix::fs::MetadataExt;

pub(super) fn visible(path: &Path) -> bool {
    path.components().all(|part| match part {
        Component::Normal(name) => name
            .to_str()
            .is_some_and(|s| !s.starts_with('.') && s != "target"),
        _ => false,
    })
}

pub(super) fn accessible(root: &Path, path: &Path) -> bool {
    let Ok(relative) = path.strip_prefix(root) else {
        return false;
    };
    if !visible(relative) {
        return false;
    }
    let mut current = root.to_owned();
    for part in relative.components() {
        current.push(part);
        match fs::symlink_metadata(&current) {
            Ok(m) if m.is_dir() || (m.is_file() && m.nlink() == 1) => (),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
            _ => return false,
        }
    }
    true
}

// A nested repository is another workspace, including when its Git metadata is a file or link.
// Check every ancestor even for directly named files. Only a confirmed absence permits descent.
pub(super) fn discoverable(root: &Path, path: &Path) -> bool {
    if !accessible(root, path) || !fs::symlink_metadata(root).is_ok_and(|m| m.is_dir()) {
        return false;
    }
    for p in path.ancestors().take_while(|p| *p != root) {
        if p.is_dir() && separate_repository(p) {
            return false;
        }
    }
    true
}

fn separate_repository(dir: &Path) -> bool {
    !matches!(fs::symlink_metadata(dir.join(".git")),Err(e) if e.kind()==std::io::ErrorKind::NotFound)
}

// Visit plain visible files only. Watches are installed before enumerating each directory.
pub(super) fn walk(
    root: &Path,
    mut directory: impl FnMut(&Path) -> std::io::Result<()>,
    mut file: impl FnMut(&Path) -> std::io::Result<()>,
) -> std::io::Result<()> {
    walk_inner(root, &mut directory, &mut file, None)
}

fn walk_inner(
    root: &Path,
    directory: &mut impl FnMut(&Path) -> std::io::Result<()>,
    file: &mut impl FnMut(&Path) -> std::io::Result<()>,
    observer: Option<(&Watch, bool)>,
) -> std::io::Result<()> {
    let watch_all = observer.is_some_and(|(_, all)| all);
    let mut dirs = vec![root.to_owned()];
    while let Some(dir) = dirs.pop() {
        // Even an excluded root must signal removal of its metadata before it can become visible.
        if let Some((watch, _)) = observer {
            watch.observe(&dir)?;
        }
        if !watch_all && dir != root && separate_repository(&dir) {
            continue;
        }
        directory(&dir)?;
        for entry in fs::read_dir(&dir)? {
            let path = entry?.path();
            if !watch_all && !visible(path.strip_prefix(root).unwrap()) {
                continue;
            }
            let m = fs::symlink_metadata(&path)?;
            if m.is_dir() {
                dirs.push(path);
            } else if m.is_file() && m.nlink() == 1 {
                file(&path)?;
            }
        }
    }
    Ok(())
}

pub(super) struct Watch {
    fd: OwnedFd,
    id: String,
}
impl Watch {
    fn new() -> std::io::Result<Self> {
        Ok(Self {
            fd: inotify::init(CreateFlags::NONBLOCK | CreateFlags::CLOEXEC)?,
            id: uuid::Uuid::new_v4().to_string(),
        })
    }
    fn observe(&self, dir: &Path) -> std::io::Result<()> {
        let flags = WatchFlags::CREATE
            | WatchFlags::DELETE
            | WatchFlags::MODIFY
            | WatchFlags::ATTRIB
            | WatchFlags::MOVED_FROM
            | WatchFlags::MOVED_TO
            | WatchFlags::MOVE_SELF
            | WatchFlags::DELETE_SELF
            | WatchFlags::DONT_FOLLOW;
        inotify::add_watch(&self.fd, dir, flags)?;
        Ok(())
    }
    fn ready(self) -> std::io::Result<Self> {
        if self.current().is_none() {
            return Err(std::io::Error::other("repository changed during review"));
        }
        Ok(self)
    }
    // An ancestor rename replaces the path even when the file inode is unchanged. Ignore sibling activity.
    fn pin_ancestors(&self, path: &Path) -> std::io::Result<()> {
        for parent in path.ancestors().skip(1) {
            inotify::add_watch(
                &self.fd,
                parent,
                WatchFlags::MOVE_SELF
                    | WatchFlags::DELETE_SELF
                    | WatchFlags::DONT_FOLLOW
                    | WatchFlags::ONLYDIR,
            )?;
        }
        Ok(())
    }
    // Pin existing operator inputs, or the parent that would publish a missing artifact.
    pub(super) fn external(path: &Path) -> std::io::Result<Self> {
        let watch = Self::new()?;
        watch.pin_ancestors(path)?;
        match fs::symlink_metadata(path) {
            Ok(m) if m.is_file() && m.nlink() == 1 => watch.observe(path)?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                watch.observe(path.parent().ok_or(e)?)?
            }
            _ => return Err(std::io::Error::other("unavailable external target")),
        }
        watch.ready()
    }
    pub fn for_workspace(root: &Path, watch_all: bool) -> std::io::Result<Self> {
        let watch = Self::new()?;
        watch.pin_ancestors(root)?;
        walk_inner(
            root,
            &mut |_| Ok(()),
            &mut |_| Ok(()),
            Some((&watch, watch_all)),
        )?;
        watch.ready()
    }

    // The visible tree excludes Git metadata. Watch index, HEAD, packed refs and loose refs without reading objects.
    pub(super) fn for_comparison(root: &Path) -> std::io::Result<Self> {
        let watch = Self::for_workspace(root, false)?;
        let git = root.join(".git");
        if !fs::symlink_metadata(&git)?.is_dir() {
            return Err(std::io::Error::other("ordinary Git directory required"));
        }
        watch.observe(&git)?;
        let mut dirs = vec![git.join("refs")];
        while let Some(dir) = dirs.pop() {
            if !fs::symlink_metadata(&dir)?.is_dir() {
                return Err(std::io::Error::other("unsupported Git refs"));
            }
            watch.observe(&dir)?;
            for entry in fs::read_dir(&dir)? {
                let entry = entry?;
                let kind = entry.file_type()?;
                if kind.is_symlink() {
                    return Err(std::io::Error::other("unsupported Git ref link"));
                }
                if kind.is_dir() {
                    dirs.push(entry.path());
                }
            }
        }
        watch.ready()
    }

    // Watch each existing ancestor before descent. This independent observation cannot renew an approval.
    pub fn for_file(root: &Path, path: &Path) -> std::io::Result<Self> {
        let invalid = || std::io::Error::other("selected path unavailable");
        let parent = path.parent().ok_or_else(invalid)?;
        let relative = parent.strip_prefix(root).map_err(|_| invalid())?;
        if !discoverable(root, path) || !visible(relative) {
            return Err(invalid());
        }
        let watch = Self::new()?;
        watch.observe(root)?;
        let mut dir = root.to_owned();
        for part in relative.components() {
            dir.push(part.as_os_str());
            match fs::symlink_metadata(&dir) {
                Ok(m) if m.is_dir() => watch.observe(&dir)?,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => break,
                _ => return Err(invalid()),
            }
        }
        watch.ready()
    }
    pub fn current(&self) -> Option<&str> {
        matches!(
            poll(
                &mut [PollFd::new(&self.fd, PollFlags::IN)],
                Some(&Timespec::default())
            ),
            Ok(0)
        )
        .then_some(self.id.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ancestor_replacement_invalidates_existing_and_missing_outputs() {
        let dir = tempfile::tempdir().unwrap();
        let parent = dir.path().join("results");
        fs::create_dir(&parent).unwrap();
        let file = parent.join("artifact");
        fs::write(&file, "done").unwrap();
        let present = Watch::external(&file).unwrap();
        let missing = Watch::external(&parent.join("other")).unwrap();
        fs::rename(&parent, dir.path().join("old")).unwrap();
        fs::create_dir(&parent).unwrap();
        fs::write(file, "done").unwrap();
        assert!(present.current().is_none() && missing.current().is_none());
    }

    #[test]
    fn nested_workspace_is_not_copied_and_removing_its_boundary_expires_the_watch() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let nested = root.join("other");
        fs::create_dir(&nested).unwrap();
        fs::write(nested.join(".git"), "gitdir: elsewhere").unwrap();
        fs::write(nested.join("data"), "excluded").unwrap();
        fs::write(root.join("guide"), "visible").unwrap();
        let watch = Watch::for_workspace(root, false).unwrap();
        let mut directories = Vec::new();
        let mut files = Vec::new();
        walk(
            root,
            |d| {
                directories.push(d.to_owned());
                Ok(())
            },
            |f| {
                files.push(f.to_owned());
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(directories, [root]);
        assert_eq!(files, [root.join("guide")]);
        assert!(watch.current().is_some());
        fs::remove_file(nested.join(".git")).unwrap();
        assert!(watch.current().is_none());
        assert!(discoverable(root, &nested.join("data")));
    }
}
