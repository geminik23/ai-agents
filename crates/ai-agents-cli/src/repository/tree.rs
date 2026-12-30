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
        if p.is_dir()
            && !matches!(fs::symlink_metadata(p.join(".git")),Err(e) if e.kind()==std::io::ErrorKind::NotFound)
        {
            return false;
        }
    }
    true
}

// Visit plain visible files only. Watches are installed before enumerating each directory.
pub(super) fn walk(
    root: &Path,
    mut directory: impl FnMut(&Path) -> std::io::Result<()>,
    mut file: impl FnMut(&Path) -> std::io::Result<()>,
) -> std::io::Result<()> {
    walk_inner(root, &mut directory, &mut file, false)
}

fn walk_inner(
    root: &Path,
    directory: &mut impl FnMut(&Path) -> std::io::Result<()>,
    file: &mut impl FnMut(&Path) -> std::io::Result<()>,
    watch_all: bool,
) -> std::io::Result<()> {
    let mut dirs = vec![root.to_owned()];
    while let Some(dir) = dirs.pop() {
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
    pub fn for_workspace(root: &Path, watch_all: bool) -> std::io::Result<Self> {
        let fd = inotify::init(CreateFlags::NONBLOCK | CreateFlags::CLOEXEC)?;
        let flags = WatchFlags::CREATE
            | WatchFlags::DELETE
            | WatchFlags::MODIFY
            | WatchFlags::ATTRIB
            | WatchFlags::MOVED_FROM
            | WatchFlags::MOVED_TO
            | WatchFlags::MOVE_SELF
            | WatchFlags::DELETE_SELF
            | WatchFlags::DONT_FOLLOW;
        walk_inner(
            root,
            &mut |dir| {
                inotify::add_watch(&fd, dir, flags)?;
                Ok(())
            },
            &mut |_| Ok(()),
            watch_all,
        )?;
        let watch = Self {
            fd,
            id: uuid::Uuid::new_v4().to_string(),
        };
        if watch.current().is_none() {
            return Err(std::io::Error::other("repository changed during review"));
        }
        Ok(watch)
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
