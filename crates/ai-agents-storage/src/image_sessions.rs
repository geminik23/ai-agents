//! SQLite owns versioned sessions and the intent log. External bytes never enter a SQL transaction.
#[cfg(test)]
#[path = "image_session_tests.rs"]
mod tests;
use ai_agents_core::{AgentError, Result, SessionSummary, attachments::*};
use async_trait::async_trait;
use chrono::Utc;
use sha2::{Digest, Sha256};
use sqlx::{SqliteConnection, SqlitePool};
use std::{
    fs::{File, OpenOptions, TryLockError},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};
use uuid::Uuid;

// A fork can keep a duplicate descriptor alive past the last logical pin, even with close-on-exec.
// Only the acquiring process may unlock the shared file description, never a forked copy of the guard.
pub(super) struct ImagePin {
    file: File,
    owner: u32,
}

impl Drop for ImagePin {
    fn drop(&mut self) {
        if self.owner == std::process::id()
            && let Err(err) = self.file.unlock()
        {
            // Closing the handle remains the fallback; a release failure cannot undo a committed write.
            tracing::warn!(kind = ?err.kind(), os_code = ?err.raw_os_error(), "image session unlock failed");
        }
    }
}

pub(super) struct SqliteImages {
    pool: SqlitePool,
    id: Uuid,
    lock: String,
    external: AtomicBool,
}
fn error<T>(_: T) -> AgentError {
    AgentError::Persistence(
        "image session operation failed; check storage, generation and binding".into(),
    )
}
// Only contention means the session is busy. Do not disclose the database path in diagnostics.
fn pin_error(error: TryLockError) -> AgentError {
    match error {
        TryLockError::WouldBlock => {
            AgentError::Persistence("image session busy; retry after active use".into())
        }
        TryLockError::Error(err) => AgentError::Persistence(format!(
            "image session lock failed: {:?} (OS code {:?})",
            err.kind(),
            err.raw_os_error()
        )),
    }
}
fn json(value: &impl serde::Serialize) -> Result<String> {
    serde_json::to_string(value).map_err(error)
}
fn fingerprint(r: &ImageCommit) -> Result<Vec<u8>> {
    let mut hash = Sha256::new();
    let mut value =
        serde_json::to_value((&r.partition, &r.name, r.expected, &r.record)).map_err(error)?;
    value.sort_all_objects();
    hash.update(json(&value)?);
    for (v, b) in &r.originals {
        hash.update(v.as_bytes());
        hash.update(Sha256::digest(&b.0));
    }
    Ok(hash.finalize().to_vec())
}
// A child unlink receipt contains no session text or object data and survives process restart.
fn unlink_key(p: &Partition, name: &str, generation: Generation) -> Result<Vec<u8>> {
    Ok(Sha256::digest(serde_json::to_vec(&(p, name, generation)).map_err(error)?).to_vec())
}
const ORPHANS: &str = "DELETE FROM img1_objects AS o WHERE external IS NULL AND NOT EXISTS (SELECT 1 FROM img1_links l WHERE l.scope=o.scope AND l.version=o.version)";
impl SqliteImages {
    pub(super) async fn open(pool: SqlitePool, path: &str) -> Result<Self> {
        for ddl in [
            "CREATE TABLE IF NOT EXISTS img1_binding (singleton INTEGER PRIMARY KEY CHECK(singleton=1), id TEXT NOT NULL)",
            "CREATE TABLE IF NOT EXISTS img1_sessions(scope TEXT,name TEXT,agent TEXT,actor TEXT,body TEXT NOT NULL,PRIMARY KEY(scope,name))",
            "CREATE TABLE IF NOT EXISTS img1_links(scope TEXT,name TEXT,version TEXT,PRIMARY KEY(scope,name,version),FOREIGN KEY(scope,name) REFERENCES img1_sessions(scope,name) ON DELETE CASCADE)",
            "CREATE TABLE IF NOT EXISTS img1_objects(scope TEXT,version TEXT,external TEXT,info TEXT NOT NULL,bytes BLOB,attempt TEXT,PRIMARY KEY(scope,version))",
            "CREATE TABLE IF NOT EXISTS img1_unlinks(receipt BLOB PRIMARY KEY NOT NULL)",
            "CREATE TABLE IF NOT EXISTS img1_attempts(scope TEXT,id TEXT,hash BLOB NOT NULL,receipt TEXT,PRIMARY KEY(scope,id))",
        ] {
            sqlx::query(ddl).execute(&pool).await.map_err(error)?;
        }
        sqlx::query("INSERT OR IGNORE INTO img1_binding VALUES(1,?)")
            .bind(Uuid::new_v4().to_string())
            .execute(&pool)
            .await
            .map_err(error)?;
        let id: String = sqlx::query_scalar("SELECT id FROM img1_binding WHERE singleton=1")
            .fetch_one(&pool)
            .await
            .map_err(error)?;
        let external: bool = sqlx::query_scalar(
            "SELECT EXISTS(SELECT 1 FROM img1_objects WHERE external IS NOT NULL)",
        )
        .fetch_one(&pool)
        .await
        .map_err(error)?;
        Ok(Self {
            pool,
            id: id.parse().map_err(error)?,
            lock: format!("{path}.images.lock"),
            external: AtomicBool::new(external),
        })
    }
    pub(super) fn has_external(&self) -> bool {
        self.external.load(Ordering::Acquire)
    }
    // Nonblocking OS pins also exclude another process's recovery while an external write is in progress.
    fn pin(&self, write: bool) -> Result<ImagePin> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&self.lock)
            .map_err(error)?;
        let lock = if write {
            file.try_lock()
        } else {
            file.try_lock_shared()
        };
        lock.map_err(pin_error)?;
        Ok(ImagePin {
            file,
            owner: std::process::id(),
        })
    }
    pub(super) async fn delete_actor(
        &self,
        tx: &mut SqliteConnection,
        agent: &str,
        actor: &str,
    ) -> Result<ImagePin> {
        let pin = self.pin(true)?;
        // Legacy actor calls have no tenant or namespace evidence. Never partially erase another partition.
        let blocked: bool = sqlx::query_scalar(
            "SELECT EXISTS(SELECT 1 FROM img1_objects WHERE external IS NOT NULL)
             OR EXISTS(SELECT 1 FROM img1_sessions WHERE agent=? AND actor=?
             AND (json_extract(scope,'$.owner')!='local' OR json_array_length(scope,'$.namespace')>0))"
        ).bind(agent).bind(actor).fetch_one(&mut *tx).await.map_err(error)?;
        if blocked {
            return Err(AgentError::UnsupportedStorageCapability(
                crate::StorageCapability::ActorDataDeletion,
            ));
        }
        sqlx::query("DELETE FROM img1_sessions WHERE agent=? AND actor=?")
            .bind(agent)
            .bind(actor)
            .execute(&mut *tx)
            .await
            .map_err(error)?;
        sqlx::query(ORPHANS).execute(tx).await.map_err(error)?;
        Ok(pin)
    }
    async fn current(
        tx: &mut SqliteConnection,
        scope: &str,
        name: &str,
    ) -> Result<Option<ImageRecord>> {
        let body: Option<String> =
            sqlx::query_scalar("SELECT body FROM img1_sessions WHERE scope=? AND name=?")
                .bind(scope)
                .bind(name)
                .fetch_optional(tx)
                .await
                .map_err(error)?;
        body.map(|s| serde_json::from_str(&s).map_err(error))
            .transpose()
    }
    async fn lookup(
        tx: &mut SqliteConnection,
        scope: &str,
        id: &str,
        hash: &[u8],
    ) -> Result<Option<Outcome>> {
        let row: Option<(Vec<u8>, Option<String>)> =
            sqlx::query_as("SELECT hash,receipt FROM img1_attempts WHERE scope=? AND id=?")
                .bind(scope)
                .bind(id)
                .fetch_optional(tx)
                .await
                .map_err(error)?;
        Ok(match row {
            None => None,
            Some((h, _)) if h != hash => Some(Outcome::Conflict),
            Some((_, Some(s))) => {
                Some(Outcome::Committed(serde_json::from_str(&s).map_err(error)?))
            }
            Some((_, None)) => Some(Outcome::NotCommitted),
        })
    }
    // The writer transaction protects the generation checked by the caller through receipt publication.
    async fn unlink(
        tx: &mut SqliteConnection,
        p: &Partition,
        scope: &str,
        name: &str,
        generation: Generation,
    ) -> Result<()> {
        let removed = sqlx::query("DELETE FROM img1_sessions WHERE scope=? AND name=?")
            .bind(scope)
            .bind(name)
            .execute(&mut *tx)
            .await
            .map_err(error)?;
        if removed.rows_affected() != 1 {
            return Err(error(()));
        }
        if !p.namespace.is_empty() {
            sqlx::query("INSERT INTO img1_unlinks(receipt) VALUES(?)")
                .bind(unlink_key(p, name, generation)?)
                .execute(&mut *tx)
                .await
                .map_err(error)?;
        }
        Ok(())
    }

    // Read only cleanup metadata, not every snapshot or original. Invalid legacy rows confer no expiry authority.
    async fn expire_sessions(
        &self,
        tx: &mut SqliteConnection,
        p: &Partition,
        scope: &str,
        now: chrono::DateTime<Utc>,
    ) -> Result<usize> {
        let rows: Vec<(String, String, String)> = sqlx::query_as(
            "SELECT name,json_extract(body,'$.metadata'),json_extract(body,'$.generation')
             FROM img1_sessions WHERE scope=? AND agent=? AND CASE WHEN json_valid(body) THEN
             json_extract(body,'$.database')=? AND json_type(body,'$.metadata.ttl_seconds')='integer'
             AND json_type(body,'$.generation')='object' ELSE 0 END"
        ).bind(scope).bind(&p.agent).bind(self.id.to_string()).fetch_all(&mut *tx).await.map_err(error)?;
        let mut count = 0;
        for (name, raw, generation) in rows {
            let (Ok(meta), Ok(generation)) = (
                serde_json::from_str::<crate::SessionMetadata>(&raw),
                serde_json::from_str::<Generation>(&generation),
            ) else {
                continue;
            };
            if crate::sqlite::session_expired(meta.last_active, meta.ttl_seconds, now) {
                Self::unlink(tx, p, scope, &name, generation).await?;
                count += 1;
            }
        }
        Ok(count)
    }

    async fn reclaim(&self, p: &Partition, store: &dyn AttachmentStore) -> Result<()> {
        let scope = json(p)?;
        // The exclusive pin and preceding writer barrier exclude live prepares and delayed commits.
        let rows: Vec<String> = sqlx::query_scalar(
            "SELECT version FROM img1_objects o WHERE scope=? AND external=?
             AND NOT EXISTS(SELECT 1 FROM img1_links l WHERE l.scope=o.scope AND l.version=o.version)"
        ).bind(&scope).bind(store.binding().to_string()).fetch_all(&self.pool).await.map_err(error)?;
        for v in rows {
            store.remove(p, v.parse().map_err(error)?).await?;
            sqlx::query("DELETE FROM img1_objects WHERE scope=? AND version=? AND external=?")
                .bind(&scope)
                .bind(v)
                .bind(store.binding().to_string())
                .execute(&self.pool)
                .await
                .map_err(error)?;
        }
        Ok(())
    }
}
#[async_trait]
impl ImageSessions for SqliteImages {
    fn binding(&self) -> Uuid {
        self.id
    }
    fn supports_inline(&self) -> bool {
        true
    }
    fn supports_external(&self) -> bool {
        true
    }
    async fn load(&self, p: &Partition, name: &str) -> Result<Option<ImageRecord>> {
        let mut conn = self.pool.acquire().await.map_err(error)?;
        Self::current(&mut conn, &json(p)?, name).await
    }
    async fn list(&self, p: &Partition) -> Result<Vec<SessionSummary>> {
        let rows: Vec<(String, String)> = sqlx::query_as(
            "SELECT name,json_extract(body,'$.metadata') FROM img1_sessions
             WHERE scope=? ORDER BY json_extract(body,'$.metadata.last_active') DESC",
        )
        .bind(json(p)?)
        .fetch_all(&self.pool)
        .await
        .map_err(error)?;
        rows.into_iter()
            .map(|(session_id, s)| {
                let m: crate::SessionMetadata = serde_json::from_str(&s).map_err(error)?;
                Ok(SessionSummary {
                    session_id,
                    agent_id: p.agent.clone(),
                    actor_id: m.actor_id,
                    tags: m.tags,
                    created_at: m.created_at,
                    last_active: m.last_active,
                    message_count: m.message_count,
                })
            })
            .collect()
    }
    async fn resolve(&self, r: &ImageCommit) -> Result<Outcome> {
        let Ok(_pin) = self.pin(true) else {
            return Ok(Outcome::Unknown);
        };
        let mut tx = self
            .pool
            .begin_with("BEGIN IMMEDIATE")
            .await
            .map_err(error)?;
        Ok(Self::lookup(
            &mut tx,
            &json(&r.partition)?,
            &r.attempt.to_string(),
            &fingerprint(r)?,
        )
        .await?
        .unwrap_or(Outcome::NotCommitted))
    }
    async fn commit(
        &self,
        r: &ImageCommit,
        external: Option<Arc<dyn AttachmentStore>>,
    ) -> Result<Outcome> {
        let _pin = self.pin(true)?;
        let p = &r.partition;
        let scope = json(p)?;
        let id = r.attempt.to_string();
        let hash = fingerprint(r)?;
        let rec = &r.record;
        let generation = rec.generation;
        let ext = external.as_ref().map(|s| s.binding());
        if rec.database != self.id
            || rec.external != ext
            || p.agent != rec.snapshot.agent_id
            || p.owner.is_empty()
            || r.name.is_empty()
            || rec.manifest.originals.len() > 32
            || rec.manifest.placements.len() > 4096
            || json(&rec.manifest)?.len() > 2 * 1024 * 1024
        {
            return Err(error(()));
        }
        let mut tx = self
            .pool
            .begin_with("BEGIN IMMEDIATE")
            .await
            .map_err(error)?;
        if let Some(outcome) = Self::lookup(&mut tx, &scope, &id, &hash).await? {
            return Ok(outcome);
        }
        // Receipts outlive deletion, so even a caller-supplied instance cannot resurrect stale writers.
        if r.expected.is_none() {
            let reused:bool=sqlx::query_scalar(
                "SELECT EXISTS(SELECT 1 FROM img1_attempts WHERE scope=? AND json_extract(receipt,'$.instance')=?)"
            ).bind(&scope).bind(generation.instance.to_string()).fetch_one(&mut *tx).await.map_err(error)?;
            if reused {
                return Ok(Outcome::Conflict);
            }
        }
        // No other session writer can enter while this pin is held, including during object preparation.
        for child in rec.snapshot.spawned_agents.as_deref().unwrap_or_default() {
            let partition = p.child(&child.id, &child.name);
            let child_record = Self::current(&mut tx, &json(&partition)?, &r.name).await?;
            if child_record
                .is_none_or(|row| Some(&row.generation) != rec.manifest.children.get(&child.id))
            {
                return Ok(Outcome::Conflict);
            }
        }
        let current = Self::current(&mut tx, &scope, &r.name).await?;
        if current.as_ref().map(|c| c.generation) != r.expected
            || current.is_some_and(|c| c.external != ext)
            || !match r.expected {
                Some(old) => {
                    old.instance == generation.instance
                        && old.revision.checked_add(1) == Some(generation.revision)
                }
                None => generation.revision == 1,
            }
        {
            return Ok(Outcome::Conflict);
        }
        sqlx::query("INSERT INTO img1_attempts VALUES(?,?,?,NULL)")
            .bind(&scope)
            .bind(&id)
            .bind(hash)
            .execute(&mut *tx)
            .await
            .map_err(error)?;
        let mut total = 0usize;
        let mut fresh = 0;
        for o in &rec.manifest.originals {
            let version = o.version.to_string();
            total = total.saturating_add(o.len);
            if o.len > 10 * 1024 * 1024
                || total > 64 * 1024 * 1024
                || o.expires <= Utc::now()
                || o.first_saved > Utc::now()
            {
                return Err(error(()));
            }
            if let Some(bytes) = r.originals.get(&o.version) {
                if o.len != bytes.0.len() || Sha256::digest(&bytes.0)[..] != o.digest {
                    return Err(error(()));
                }
                fresh += 1;
                sqlx::query("INSERT INTO img1_objects VALUES(?,?,?,?,?,?)")
                    .bind(&scope)
                    .bind(version)
                    .bind(ext.map(|v| v.to_string()))
                    .bind(json(o)?)
                    .bind(if ext.is_none() {
                        Some(bytes.0.as_ref())
                    } else {
                        None
                    })
                    .bind(&id)
                    .execute(&mut *tx)
                    .await
                    .map_err(error)?;
            } else {
                let exists: bool=sqlx::query_scalar(
                    "SELECT EXISTS(SELECT 1 FROM img1_objects o JOIN img1_links l USING(scope,version)
                     WHERE o.scope=? AND o.version=? AND o.info=? AND o.external IS ?)"
                ).bind(&scope).bind(version).bind(json(o)?).bind(ext.map(|v|v.to_string())).fetch_one(&mut *tx).await.map_err(error)?;
                if !exists {
                    return Err(error(()));
                }
            }
        }
        if fresh != r.originals.len() {
            return Err(error(()));
        }
        if let Some(store) = external.as_ref() {
            self.external.store(true, Ordering::Release);
            tx.commit().await.map_err(error)?;
            for (&version, bytes) in &r.originals {
                store.put(p, version, bytes.clone()).await?;
            }
            tx = self
                .pool
                .begin_with("BEGIN IMMEDIATE")
                .await
                .map_err(error)?;
            if Self::current(&mut tx, &scope, &r.name)
                .await?
                .map(|c| c.generation)
                != r.expected
            {
                return Ok(Outcome::Conflict);
            }
        }
        if rec
            .manifest
            .originals
            .iter()
            .any(|o| o.expires <= Utc::now())
        {
            return Err(error(()));
        }
        sqlx::query("DELETE FROM img1_links WHERE scope=? AND name=?")
            .bind(&scope)
            .bind(&r.name)
            .execute(&mut *tx)
            .await
            .map_err(error)?;
        sqlx::query("INSERT OR REPLACE INTO img1_sessions VALUES(?,?,?,?,?)")
            .bind(&scope)
            .bind(&r.name)
            .bind(&p.agent)
            .bind(&rec.metadata.actor_id)
            .bind(json(rec)?)
            .execute(&mut *tx)
            .await
            .map_err(error)?;
        for o in &rec.manifest.originals {
            sqlx::query("INSERT INTO img1_links VALUES(?,?,?)")
                .bind(&scope)
                .bind(&r.name)
                .bind(o.version.to_string())
                .execute(&mut *tx)
                .await
                .map_err(error)?;
        }
        sqlx::query("UPDATE img1_attempts SET receipt=? WHERE scope=? AND id=?")
            .bind(json(&generation)?)
            .bind(&scope)
            .bind(id)
            .execute(&mut *tx)
            .await
            .map_err(error)?;
        sqlx::query(ORPHANS)
            .execute(&mut *tx)
            .await
            .map_err(error)?;
        if tx.commit().await.is_err() {
            return Ok(Outcome::Unknown);
        }
        Ok(Outcome::Committed(generation))
    }
    async fn read(
        &self,
        p: &Partition,
        name: &str,
        generation: Generation,
        o: &Original,
        external: Option<Arc<dyn AttachmentStore>>,
    ) -> Result<ImageRead> {
        let pin = Arc::new(self.pin(false)?);
        let rec = self.load(p, name).await?.ok_or_else(|| error(()))?;
        if rec.generation != generation
            || rec.database != self.id
            || rec.external != external.as_ref().map(|e| e.binding())
            || !rec.manifest.originals.contains(o)
            || o.expires <= Utc::now()
            || o.len > 10 * 1024 * 1024
        {
            return Err(error(()));
        }
        let linked: bool = sqlx::query_scalar(
            "SELECT EXISTS(SELECT 1 FROM img1_objects o JOIN img1_links l USING(scope,version)
             WHERE l.scope=? AND l.name=? AND o.version=? AND o.info=? AND o.external IS ?)",
        )
        .bind(json(p)?)
        .bind(name)
        .bind(o.version.to_string())
        .bind(json(o)?)
        .bind(rec.external.map(|v| v.to_string()))
        .fetch_one(&self.pool)
        .await
        .map_err(error)?;
        if !linked {
            return Err(error(()));
        }
        let bytes = if let Some(store) = external {
            store.get(p, o.version, o.len).await?
        } else {
            let data:Vec<u8>=sqlx::query_scalar(
                "SELECT bytes FROM img1_objects WHERE scope=? AND version=? AND length(bytes)=? AND external IS NULL"
            ).bind(json(p)?).bind(o.version.to_string()).bind(o.len as i64).fetch_one(&self.pool).await.map_err(error)?;
            OriginalBytes(data.into())
        };
        Ok(ImageRead { bytes, pin })
    }
    // Legacy keys carry no generation. Compare the complete parent snapshot and inspect both child encodings
    // under one writer transaction so a conflicting child or failed delete rolls back the entire operation.
    async fn delete_local_text(
        &self,
        p: &Partition,
        name: &str,
        snapshot: &ai_agents_core::AgentSnapshot,
        children: &std::collections::BTreeMap<String, LocalTextChild>,
    ) -> Result<usize> {
        if p.owner != "local" || !p.namespace.is_empty() || snapshot.agent_id != p.agent {
            return Err(error(()));
        }
        let _pin = self.pin(true)?;
        let mut tx = self
            .pool
            .begin_with("BEGIN IMMEDIATE")
            .await
            .map_err(error)?;
        let (agent, data): (String, String) =
            sqlx::query_as("SELECT agent_id,data FROM sessions WHERE session_id=?")
                .bind(name)
                .fetch_one(&mut *tx)
                .await
                .map_err(error)?;
        let current: ai_agents_core::AgentSnapshot = serde_json::from_str(&data).map_err(error)?;
        if agent != p.agent
            || serde_json::to_value(current)? != serde_json::to_value(snapshot)?
            || Self::current(&mut tx, &json(p)?, name).await?.is_some()
        {
            return Err(error(()));
        }
        let mut targets = Vec::new();
        for child in snapshot.spawned_agents.as_deref().unwrap_or_default() {
            let Some(target) = children.get(&child.id) else {
                continue;
            };
            if Self::current(&mut tx, &json(&p.child(&child.id, &child.name))?, name)
                .await?
                .is_some()
            {
                return Err(error(()));
            }
            let rows: Vec<(String, String, String)> = sqlx::query_as(
                "SELECT session_id,agent_id,data FROM sessions WHERE session_id IN (?,?)",
            )
            .bind(&target.key)
            .bind(&target.alternate)
            .fetch_all(&mut *tx)
            .await
            .map_err(error)?;
            let [(actual, owner, body)] = rows.as_slice() else {
                return Err(error(()));
            };
            let saved: ai_agents_core::AgentSnapshot = serde_json::from_str(body).map_err(error)?;
            if actual != &target.key
                || saved.agent_id != *owner
                || serde_json::to_value(saved)? != serde_json::to_value(&target.expected)?
            {
                return Err(error(()));
            }
            targets.push(actual.clone());
        }
        if targets.len() != children.len() {
            return Err(error(()));
        }
        for key in targets
            .iter()
            .map(String::as_str)
            .chain(std::iter::once(name))
        {
            if sqlx::query("DELETE FROM sessions WHERE session_id=?")
                .bind(key)
                .execute(&mut *tx)
                .await
                .map_err(error)?
                .rows_affected()
                != 1
            {
                return Err(error(()));
            }
        }
        tx.commit().await.map_err(error)?;
        Ok(targets.len())
    }
    async fn was_unlinked(&self, p: &Partition, name: &str, expected: Generation) -> Result<bool> {
        sqlx::query_scalar("SELECT EXISTS(SELECT 1 FROM img1_unlinks WHERE receipt=?) AND NOT EXISTS(SELECT 1 FROM img1_sessions WHERE scope=? AND name=?)")
            .bind(unlink_key(p, name, expected)?)
            .bind(json(p)?)
            .bind(name)
            .fetch_one(&self.pool).await.map_err(error)
    }
    async fn delete(&self, p: &Partition, name: &str, expected: Generation) -> Result<()> {
        let _pin = self.pin(true)?;
        let scope = json(p)?;
        let mut tx = self
            .pool
            .begin_with("BEGIN IMMEDIATE")
            .await
            .map_err(error)?;
        // A legacy writer may have created a conflicting root after the runtime's lookup.
        if p.owner == "local"
            && p.namespace.is_empty()
            && sqlx::query_scalar::<_, bool>(
                "SELECT EXISTS(SELECT 1 FROM sessions WHERE session_id=?)",
            )
            .bind(name)
            .fetch_one(&mut *tx)
            .await
            .map_err(error)?
        {
            return Err(error(()));
        }
        if Self::current(&mut tx, &scope, name)
            .await?
            .map(|c| c.generation)
            != Some(expected)
        {
            return Err(AgentError::Persistence(
                "image session generation conflict".into(),
            ));
        }
        Self::unlink(&mut tx, p, &scope, name, expected).await?;
        sqlx::query(ORPHANS)
            .execute(&mut *tx)
            .await
            .map_err(error)?;
        tx.commit().await.map_err(error)
    }
    async fn delete_external_child(
        &self,
        p: &Partition,
        name: &str,
        expected: Generation,
        store: Arc<dyn AttachmentStore>,
    ) -> Result<bool> {
        if p.namespace.is_empty() {
            return Err(error(()));
        }
        let _pin = self.pin(true)?;
        let scope = json(p)?;
        let mut tx = self
            .pool
            .begin_with("BEGIN IMMEDIATE")
            .await
            .map_err(error)?;
        let removed = if let Some(record) = Self::current(&mut tx, &scope, name).await? {
            if record.generation != expected
                || record.database != self.id
                || record.external.is_some_and(|id| id != store.binding())
            {
                return Err(error(()));
            }
            Self::unlink(&mut tx, p, &scope, name, expected).await?;
            sqlx::query(ORPHANS)
                .execute(&mut *tx)
                .await
                .map_err(error)?;
            true
        } else {
            let confirmed: bool =
                sqlx::query_scalar("SELECT EXISTS(SELECT 1 FROM img1_unlinks WHERE receipt=?)")
                    .bind(unlink_key(p, name, expected)?)
                    .fetch_one(&mut *tx)
                    .await
                    .map_err(error)?;
            if !confirmed {
                return Err(error(()));
            }
            false
        };
        tx.commit().await.map_err(error)?;
        self.reclaim(p, store.as_ref()).await?;
        Ok(removed)
    }
    async fn cleanup(
        &self,
        p: &Partition,
        external: Option<Arc<dyn AttachmentStore>>,
    ) -> Result<usize> {
        let _pin = self.pin(true)?;
        let scope = json(p)?;
        let mut tx = self
            .pool
            .begin_with("BEGIN IMMEDIATE")
            .await
            .map_err(error)?;
        let n = self.expire_sessions(&mut tx, p, &scope, Utc::now()).await?;
        sqlx::query(
            "DELETE FROM img1_links WHERE scope=? AND version IN
             (SELECT version FROM img1_objects WHERE scope=? AND julianday(json_extract(info,'$.expires'))<=julianday('now'))"
        ).bind(&scope).bind(&scope).execute(&mut *tx).await.map_err(error)?;
        sqlx::query(ORPHANS)
            .execute(&mut *tx)
            .await
            .map_err(error)?;
        tx.commit().await.map_err(error)?;
        if let Some(store) = external {
            self.reclaim(p, store.as_ref()).await?;
        }
        Ok(n)
    }
}
