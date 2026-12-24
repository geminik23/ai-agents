//! The operator owns a private directory, including protection against concurrent directory replacement.
use ai_agents_core::{AgentError, Result, attachments::*};
use async_trait::async_trait;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
};
use uuid::Uuid;

/// Immutable objects in an operator-controlled directory. Never resolves a path from a message.
pub struct FileAttachmentStore {
    root: PathBuf,
    id: Uuid,
}
fn failed<T>(_: T) -> AgentError {
    AgentError::Persistence("attachment file unavailable".into())
}
impl FileAttachmentStore {
    /// Open a dedicated trusted directory. Preserve its identity file when moving a backup.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let root = path.as_ref().canonicalize().map_err(failed)?;
        if !root.is_dir() {
            return Err(failed(()));
        }
        let marker = root.join(".ai-agents-store-v1");
        if !marker.try_exists().map_err(failed)? {
            if fs::read_dir(&root).map_err(failed)?.next().is_some() {
                return Err(failed(()));
            }
            let mut file = Self::create(&marker)?;
            file.write_all(Uuid::new_v4().as_bytes()).map_err(failed)?;
            file.sync_all().map_err(failed)?;
            sync(&root)?;
        }
        let id = Self::identity(&root)?;
        Ok(Self { root, id })
    }
    fn identity(root: &Path) -> Result<Uuid> {
        let path = root.join(".ai-agents-store-v1");
        let meta = path.symlink_metadata().map_err(failed)?;
        if !meta.is_file() || meta.len() != 16 {
            return Err(failed(()));
        }
        let mut id = [0; 16];
        File::open(path)
            .and_then(|mut f| f.read_exact(&mut id))
            .map_err(failed)?;
        Ok(Uuid::from_bytes(id))
    }
    fn create(path: &Path) -> Result<File> {
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        options.open(path).map_err(failed)
    }
    fn path(&self, scope: &Partition, version: Uuid) -> Result<PathBuf> {
        if Self::identity(&self.root)? != self.id {
            return Err(failed(()));
        }
        let hash = Sha256::digest(serde_json::to_vec(&(scope, version)).map_err(failed)?);
        Ok(self.root.join(format!("{hash:x}.image")))
    }
}
fn sync(_root: &Path) -> Result<()> {
    #[cfg(unix)]
    File::open(_root)
        .and_then(|d| d.sync_all())
        .map_err(failed)?;
    Ok(())
}
#[async_trait]
impl AttachmentStore for FileAttachmentStore {
    fn binding(&self) -> Uuid {
        self.id
    }
    async fn put(&self, scope: &Partition, v: Uuid, bytes: OriginalBytes) -> Result<()> {
        let mut file = Self::create(&self.path(scope, v)?)?;
        file.write_all(&bytes.0)
            .and_then(|()| file.sync_all())
            .map_err(failed)?;
        sync(&self.root)
    }
    async fn get(&self, scope: &Partition, v: Uuid, limit: usize) -> Result<OriginalBytes> {
        let p = self.path(scope, v)?;
        let meta = p.symlink_metadata().map_err(failed)?;
        if !meta.is_file() || meta.len() > limit as u64 || limit > 10 * 1024 * 1024 {
            return Err(failed(()));
        }
        let mut data = Vec::new();
        File::open(p)
            .map_err(failed)?
            .take(limit as u64 + 1)
            .read_to_end(&mut data)
            .map_err(failed)?;
        if data.len() > limit {
            return Err(failed(()));
        }
        Ok(OriginalBytes(data.into()))
    }
    async fn remove(&self, scope: &Partition, v: Uuid) -> Result<()> {
        match fs::remove_file(self.path(scope, v)?) {
            Ok(()) => sync(&self.root),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(failed(e)),
        }
    }
}
