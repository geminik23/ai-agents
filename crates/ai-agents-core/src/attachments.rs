//! Optional session transaction contract. Neither serialized keys nor digests grant access.
use crate::{AgentSnapshot, Result, SessionMetadata, SessionSummary};
use async_trait::async_trait;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, sync::Arc};
use uuid::Uuid;

/// Host-authenticated partition, independent of a mutable conversation actor.
#[derive(Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Partition {
    pub owner: String,
    pub agent: String,
    pub namespace: Vec<String>,
}

impl Partition {
    /// Preserve each parent and registry edge independently of the child's agent name.
    pub fn child(&self, id: &str, agent: &str) -> Self {
        let mut namespace = self.namespace.clone();
        namespace.extend([self.agent.clone(), id.into()]);
        Self {
            owner: self.owner.clone(),
            agent: agent.into(),
            namespace,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Generation {
    pub instance: Uuid,
    pub revision: u64,
}

/// The bytes are deliberately neither printable nor serializable.
#[derive(Clone)]
pub struct OriginalBytes(pub Arc<[u8]>);

#[derive(Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Original {
    pub id: Uuid,
    pub version: Uuid,
    pub digest: [u8; 32],
    pub mime: String,
    pub dimensions: (u32, u32),
    pub len: usize,
    pub first_saved: DateTime<Utc>,
    pub expires: DateTime<Utc>,
    pub turn: u64,
    pub position: usize,
}

/// A correlation witness, not a copy of a message that memory may have discarded.
#[derive(Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Placement {
    pub message: DateTime<Utc>,
    pub text_digest: [u8; 32],
    pub part: usize,
    pub offset: usize,
    pub original: Uuid,
    pub version: Uuid,
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub struct Manifest {
    pub originals: Vec<Original>,
    pub placements: Vec<Placement>,
    pub children: BTreeMap<String, Generation>,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct ImageRecord {
    pub snapshot: AgentSnapshot,
    pub metadata: SessionMetadata,
    pub manifest: Manifest,
    pub generation: Generation,
    pub database: Uuid,
    pub external: Option<Uuid>,
}

/// Keep this exact request for a retry. A new snapshot is a new attempt.
#[derive(Clone)]
pub struct ImageCommit {
    pub partition: Partition,
    pub name: String,
    pub expected: Option<Generation>,
    pub attempt: Uuid,
    pub record: ImageRecord,
    pub originals: BTreeMap<Uuid, OriginalBytes>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Committed(Generation),
    Conflict,
    NotCommitted,
    Unknown,
}

/// Host-installed immutable object store. Successful writes must survive restart.
/// The store must fence late writes against removal even when a put future is dropped.
/// Use a dedicated binding per installation and reject reads over the supplied byte limit.
#[async_trait]
pub trait AttachmentStore: Send + Sync {
    fn binding(&self) -> Uuid;
    async fn put(&self, scope: &Partition, version: Uuid, bytes: OriginalBytes) -> Result<()>;
    async fn get(&self, scope: &Partition, version: Uuid, limit: usize) -> Result<OriginalBytes>;
    /// Missing objects are already removed. Never delete a different version.
    async fn remove(&self, scope: &Partition, version: Uuid) -> Result<()>;
}

/// A backend read pin must exclude deletion or replacement until the caller releases it.
pub struct ImageRead {
    pub bytes: OriginalBytes,
    pub pin: Arc<dyn Send + Sync>,
}

/// A local adapter's exact text deletion target and the competing key which must remain absent.
/// This snapshot is compared inside the backend transaction; neither key grants authority.
pub struct LocalTextChild {
    pub key: String,
    pub alternate: String,
    pub expected: AgentSnapshot,
}

/// Optional extension, obtained only from the installed session backend.
/// Implementations must isolate partitions, check expected generations and never fetch bytes on load.
#[async_trait]
pub trait ImageSessions: Send + Sync {
    fn binding(&self) -> Uuid;
    fn supports_inline(&self) -> bool;
    fn supports_external(&self) -> bool {
        false
    }
    async fn load(&self, scope: &Partition, name: &str) -> Result<Option<ImageRecord>>;
    async fn list(&self, scope: &Partition) -> Result<Vec<SessionSummary>>;
    async fn commit(
        &self,
        request: &ImageCommit,
        external: Option<Arc<dyn AttachmentStore>>,
    ) -> Result<Outcome>;
    async fn resolve(&self, request: &ImageCommit) -> Result<Outcome>;
    async fn read(
        &self,
        scope: &Partition,
        name: &str,
        generation: Generation,
        original: &Original,
        external: Option<Arc<dyn AttachmentStore>>,
    ) -> Result<ImageRead>;
    async fn delete(&self, scope: &Partition, name: &str, expected: Generation) -> Result<()>;
    /// A missing child is not proof of deletion. Only acknowledge the exact committed unlink.
    async fn was_unlinked(
        &self,
        _scope: &Partition,
        _name: &str,
        _expected: Generation,
    ) -> Result<bool> {
        Ok(false)
    }
    /// Delete only a verified local text snapshot and its selected child keys in one transaction.
    /// The caller must resolve child identities through its installed namespace adapter.
    async fn delete_local_text(
        &self,
        _scope: &Partition,
        _name: &str,
        _snapshot: &AgentSnapshot,
        _children: &BTreeMap<String, LocalTextChild>,
    ) -> Result<usize> {
        Err(crate::AgentError::Persistence(
            "conditional legacy deletion unsupported".into(),
        ))
    }
    /// Unlink only this child generation and collect unreferenced external objects without running expiry.
    /// Retry collection on an exact durable unlink receipt. Return true only for a new unlink.
    async fn delete_external_child(
        &self,
        _scope: &Partition,
        _name: &str,
        _expected: Generation,
        _store: Arc<dyn AttachmentStore>,
    ) -> Result<bool> {
        Err(crate::AgentError::Persistence(
            "scoped external child deletion unsupported".into(),
        ))
    }
    /// Return expired session count, not the number of objects reclaimed.
    async fn cleanup(
        &self,
        scope: &Partition,
        external: Option<Arc<dyn AttachmentStore>>,
    ) -> Result<usize>;
}
