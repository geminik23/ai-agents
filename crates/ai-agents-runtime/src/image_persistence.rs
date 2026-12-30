//! Versioned ordinary session operations. Task checkpoints and the text snapshot stay image-free.
use super::*;
use std::collections::BTreeMap;

pub(in crate::runtime) struct ImageHost {
    local_children: std::sync::atomic::AtomicBool,
    pub(in crate::runtime) storage: Arc<dyn AgentStorage>,
    pub(in crate::runtime) sessions: Arc<dyn ImageSessions>,
    pub(in crate::runtime) scope: Partition,
    pub(in crate::runtime) external: Option<Arc<dyn AttachmentStore>>,
}

/// A review is bound to an exact catalog, runtime epoch, destination and expected generation.
#[derive(Clone, PartialEq, Eq)]
pub struct ImageSaveReview {
    name: String,
    epoch: Uuid,
    expected: Option<Generation>,
    versions: Vec<Uuid>,
    excluded: Vec<Uuid>,
    source: Option<(String, Generation)>,
    conversation: [u8; 32],
    turn: u64,
    actor: Option<String>,
    database: Uuid,
    external: Option<Uuid>,
    pub bytes: usize,
    pub unavailable: bool,
    pub replacing: usize,
    pub ttl_seconds: u64,
}
impl ImageSaveReview {
    /// Count originals rather than repeated placements.
    pub fn count(&self) -> usize {
        self.versions.len()
    }
    /// Previously persisted originals to omit, never lost unsaved entries.
    pub fn expired_count(&self) -> usize {
        self.excluded.len()
    }
    /// A text-only replacement unlinks the previous original set.
    pub fn overwrites(&self) -> bool {
        self.expected.is_some()
    }
}
/// Omission is never interpreted as permission to discard unavailable originals.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ImageSaveChoice {
    Originals,
    TextOnly,
}

impl ImageSession {
    // Reissue all display handles, including after rollback. Never restore a prior disclosure grant.
    fn renew(&mut self) {
        self.epoch = Uuid::new_v4();
        self.candidates.clear();
        for e in &mut self.entries {
            e.info.scope = self.epoch;
        }
        for (i, _) in &mut self.saved {
            i.scope = self.epoch;
        }
    }
    // Preserve live draft identity and numbering, but shed resident bytes and old storage bindings.
    fn publish(
        &mut self,
        name: &str,
        generation: Generation,
        manifest: Manifest,
        handles: Vec<ImageReference>,
    ) {
        self.saved = handles.into_iter().zip(manifest.originals).collect();
        self.source = Some((name.to_owned(), generation));
        self.placements = manifest.placements;
        self.entries.clear();
        self.exported.clear();
        self.missing = false;
    }
    // Keep references lazy even for a newly committed local image.
    fn from_record(name: &str, generation: Generation, manifest: Manifest) -> Self {
        let mut s = Self {
            source: Some((name.into(), generation)),
            placements: manifest.placements,
            ..Default::default()
        };
        for o in manifest.originals {
            let info = ImageReference {
                id: s.next,
                turn: o.turn,
                position: o.position,
                dimensions: o.dimensions,
                bytes: o.len,
                scope: s.epoch,
            };
            s.turn = s.turn.max(o.turn);
            s.next += 1;
            s.saved.push((info, o));
        }
        s
    }
}
impl RuntimeAgent {
    /// The declaration alone is not permission to commit bytes.
    pub fn persistent_images(&self) -> bool {
        self.image_host.get().is_some()
            || self
                .image_policy
                .is_some_and(|p| p.retention == ImageRetention::Persistent)
    }

    /// Install an authenticated partition and the actual host-owned object store after storage initialization.
    /// Use a dedicated database for a local single-user host. Never derive owner from actor metadata.
    pub fn enable_image_storage(
        &self,
        owner: &str,
        store: Option<(&str, Arc<dyn AttachmentStore>)>,
    ) -> Result<()> {
        let storage = self
            .storage()
            .ok_or_else(|| invalid("initialize session storage first"))?;
        let sessions = storage
            .image_sessions()
            .ok_or_else(|| invalid("versioned image sessions unsupported"))?;
        if owner.is_empty() || owner.len() > 512 {
            return Err(invalid("invalid image owner"));
        }
        let external = match (self.image_policy.and_then(|p| p.store), store) {
            (Some(ImageStore::Session {}), None) if sessions.supports_inline() => None,
            (None, None)
                if self.image_policy.is_none()
                    && !storage.image_namespace().is_empty()
                    && sessions.supports_inline() =>
            {
                None
            }
            (Some(ImageStore::External { name }), Some((key, s)))
                if sessions.supports_external() && String::from(name) == key =>
            {
                Some(s)
            }
            _ => return Err(invalid("missing or incompatible attachment store")),
        };
        let scope = Partition {
            owner: owner.into(),
            agent: self.info.id.clone(),
            namespace: storage.image_namespace(),
        };
        self.image_host
            .set(ImageHost {
                local_children: Default::default(),
                storage,
                sessions,
                scope,
                external,
            })
            .map_err(|_| invalid("image store already bound"))
    }
    /// Safe display label for storage consent, without paths or credentials.
    pub fn image_store_label(&self) -> Result<String> {
        self.image_host()?;
        match self.image_policy.and_then(|p| p.store) {
            Some(ImageStore::External { name }) => Ok(format!("external {}", String::from(name))),
            Some(ImageStore::Session {}) => Ok("session storage".into()),
            None => Ok("versioned text child".into()),
        }
    }
    /// Explicitly permit local namespaced session operations, never child model disclosure.
    /// This is restricted to the host's actual shared database and declared storage mode.
    pub fn allow_local_child_sessions(&self) -> Result<()> {
        let h = self.image_host()?;
        let shared = self
            .spawner()
            .and_then(|s| s.shared_storage())
            .and_then(|s| s.image_sessions());
        if h.scope.owner != "local"
            || !h.scope.namespace.is_empty()
            || shared.is_none_or(|s| s.binding() != h.sessions.binding())
        {
            return Err(invalid("child sessions require the same local database"));
        }
        h.local_children.store(true, Ordering::Release);
        Ok(())
    }
    /// Full saves require independent child authority within the same installed partition tree.
    pub fn check_image_child(&self, id: &str, child: &RuntimeAgent) -> Result<()> {
        let h = self.image_host()?;
        let expected = h.scope.child(id, &child.info.id);
        if child.image_host.get().is_none() && h.local_children.load(Ordering::Acquire) {
            let actual = child
                .storage()
                .ok_or_else(|| invalid("missing child storage"))?;
            if actual
                .image_sessions()
                .is_none_or(|s| s.binding() != h.sessions.binding())
            {
                return Err(invalid("incompatible child namespace"));
            }
            actual.bind_image_child(&h.scope, id, &child.info.id)?;
            let logical = match child.image_policy.and_then(|p| p.store) {
                Some(ImageStore::External { name })
                    if child.image_policy.and_then(|p| p.store)
                        == self.image_policy.and_then(|p| p.store) =>
                {
                    Some(String::from(name))
                }
                Some(ImageStore::Session {}) if h.external.is_some() => {
                    return Err(invalid("unapproved child store"));
                }
                _ => None,
            };
            child
                .enable_image_storage(&h.scope.owner, logical.as_deref().zip(h.external.clone()))?;
        }
        let c = child.image_host()?;
        if h.sessions.binding() != c.sessions.binding() || c.scope != expected {
            return Err(invalid("incompatible child storage binding"));
        }
        Ok(())
    }
    // The local text fallback cannot treat a child key as a root, even when the configured agent name matches.
    pub(in crate::runtime) async fn delete_local_text(
        &self,
        name: &str,
        full: bool,
    ) -> Result<usize> {
        Self::check_session_name(name)?;
        let h = self.image_host()?;
        if h.scope.owner != "local"
            || !h.scope.namespace.is_empty()
            || self
                .image_session
                .as_ref()
                .is_some_and(|s| s.read().source.as_ref().is_some_and(|(n, _)| n == name))
        {
            return Err(invalid("no authorized local text session"));
        }
        let snapshot = h
            .storage
            .load(name)
            .await?
            .ok_or_else(|| invalid("session not found"))?;
        if snapshot.agent_id != h.scope.agent {
            return Err(invalid("legacy session owner mismatch"));
        }
        let mut keys = BTreeMap::new();
        if full {
            for entry in snapshot.spawned_agents.as_deref().unwrap_or_default() {
                if !h.local_children.load(Ordering::Acquire) {
                    return Err(invalid("legacy child storage not authorized"));
                }
                let adapter =
                    crate::spawner::storage::NamespacedStorage::new(h.storage.clone(), &entry.id);
                if keys
                    .insert(
                        entry.id.clone(),
                        adapter.text_deletion_target(name, &entry.name).await?,
                    )
                    .is_some()
                {
                    return Err(invalid("duplicate legacy child"));
                }
            }
        }
        h.sessions
            .delete_local_text(&h.scope, name, &snapshot, &keys)
            .await
    }
    /// Verify the whole group before unlinking. Only an exact durable receipt proves a prior partial deletion.
    /// Retrying external collection must not expire other groups in the same child partition.
    pub async fn delete_session_full(&self, name: &str) -> Result<usize> {
        let h = self.image_host()?;
        let Some(r) = self.image_record(name).await? else {
            return self.delete_local_text(name, true).await;
        };
        if self
            .image_session
            .as_ref()
            .and_then(|s| s.read().source.clone())
            .is_some_and(|(n, g)| n == name && g != r.generation)
        {
            return Err(invalid("stale session deletion"));
        }
        let mut targets = Vec::new();
        let children = r.snapshot.spawned_agents.unwrap_or_default();
        let mut generations = r.manifest.children;
        if children.len() != generations.len() {
            return Err(invalid("child manifest mismatch; parent retained"));
        }
        for entry in children {
            // Consume each ID once so duplicate entries cannot mask a missing sibling.
            let expected = generations
                .remove(&entry.id)
                .ok_or_else(|| invalid("missing saved child generation; parent retained"))?;
            // A serialized child ID is not a grant. Detached children require a host-authorized local tree.
            if !h.local_children.load(Ordering::Acquire) {
                let child = self
                    .spawner_registry()
                    .and_then(|r| r.get(&entry.id))
                    .ok_or_else(|| invalid("child deletion requires host authorization"))?;
                self.check_image_child(&entry.id, &child)?;
                if child.info.id != entry.name {
                    return Err(invalid("child binding changed"));
                }
            }
            let scope = h.scope.child(&entry.id, &entry.name);
            if let Some(child) = h.sessions.load(&scope, name).await? {
                if child.generation != expected
                    || child.database != h.sessions.binding()
                    || child
                        .external
                        .is_some_and(|v| Some(v) != h.external.as_ref().map(|s| s.binding()))
                {
                    return Err(invalid("child changed; parent retained"));
                }
                targets.push((scope, expected));
            } else if !h.sessions.was_unlinked(&scope, name, expected).await? {
                return Err(invalid(
                    "child missing without an unlink receipt; parent retained",
                ));
            } else if h.external.is_some() {
                targets.push((scope, expected));
            }
        }
        let mut deleted = 0;
        for (scope, expected) in targets {
            if let Some(store) = &h.external {
                deleted += usize::from(
                    h.sessions
                        .delete_external_child(&scope, name, expected, store.clone())
                        .await?,
                );
            } else {
                h.sessions.delete(&scope, name, expected).await?;
                deleted += 1;
            }
        }
        h.sessions.delete(&h.scope, name, r.generation).await?;
        if self
            .image_session
            .as_ref()
            .and_then(|s| s.read().source.clone())
            .is_some_and(|(n, _)| n == name)
        {
            self.clear_session_images();
        }
        Ok(deleted)
    }
    // Check the installed handle, not just a serialized database identifier.
    pub(in crate::runtime) fn image_host(&self) -> Result<&ImageHost> {
        self.image_host
            .get()
            .filter(|h| self.storage().is_some_and(|s| Arc::ptr_eq(&h.storage, &s)))
            .ok_or_else(|| invalid("host must enable persistent image storage"))
    }
    // A borrowed export/import handle cannot silently substitute another database on later reuse.
    pub(in crate::runtime) fn check_image_storage(&self, storage: &dyn AgentStorage) -> Result<()> {
        let h = self.image_host()?;
        if !std::ptr::addr_eq(h.storage.as_ref(), storage)
            || storage.image_sessions().map(|s| s.binding()) != Some(h.sessions.binding())
        {
            return Err(invalid("image storage binding mismatch"));
        }
        Ok(())
    }
    /// Metadata only. An export can shorten a still-resident original's lifetime.
    pub fn image_expired(&self, reference: ImageReference) -> bool {
        self.image_session.as_ref().is_some_and(|s| {
            s.read().catalog().any(|(i, _, o)| {
                i == reference
                    && o.is_some_and(|o| !self.image_policy.unwrap_or_default().live(o, Utc::now()))
            })
        })
    }
    /// Resolve a retained original asynchronously. The returned handle pins the read through dispatch.
    pub fn select_image_async(
        &self,
        reference: ImageReference,
    ) -> impl std::future::Future<Output = Result<ValidatedImage>> + Send + 'static {
        let session = self.image_session.clone();
        let prepared = (|| {
            if let Ok(local) = self.select_image(reference) {
                return Ok(Ok(local));
            }
            let h = self.image_host()?;
            let s = session
                .as_ref()
                .ok_or_else(|| invalid("images disabled"))?
                .read();
            let (name, generation) = s
                .source
                .clone()
                .ok_or_else(|| invalid("image unavailable; attach again"))?;
            let (_, o) = s
                .saved
                .iter()
                .find(|(i, _)| *i == reference)
                .ok_or_else(|| invalid("image unavailable; attach again"))?;
            let policy = self
                .image_policy
                .ok_or_else(|| invalid("image policy unavailable"))?;
            let deadline = policy.deadline(o);
            if o.first_saved > Utc::now() || deadline <= Utc::now() || o.len > policy.max_bytes {
                return Err(invalid("image expired or over limit; attach again"));
            }
            Ok(Err((
                h.sessions.clone(),
                h.scope.clone(),
                h.external.clone(),
                name,
                generation,
                o.clone(),
                deadline,
                policy,
            )))
        })();
        async move {
            let (store, scope, external, name, generation, o, deadline, policy) = match prepared? {
                Ok(local) => return Ok(local),
                Err(args) => args,
            };
            if session
                .as_ref()
                .is_none_or(|s| s.read().epoch != reference.scope)
                || deadline <= Utc::now()
            {
                return Err(invalid("stale image selection"));
            }
            let read = store
                .read(&scope, &name, generation, &o, external)
                .await
                .map_err(|_| invalid("image unavailable; attach again"))?;
            if read.bytes.0.len() != o.len || Sha256::digest(&read.bytes.0)[..] != o.digest {
                return Err(invalid("image integrity mismatch; attach again"));
            }
            let mut image = tokio::task::spawn_blocking(move || {
                ValidatedImage::new(read.bytes.0.to_vec(), policy)
            })
            .await
            .map_err(|_| invalid("image decoding failed"))??;
            if image.mime != o.mime
                || image.size != o.dimensions
                || deadline <= Utc::now()
                || session.is_none_or(|s| s.read().epoch != reference.scope)
            {
                return Err(invalid("image changed; attach again"));
            }
            image.id = o.id;
            image.version = o.version;
            image.reuse = Some((reference.scope, reference.id));
            image.pin = Some(read.pin);
            image.deadline = Some(deadline);
            Ok(image)
        }
    }
    // Read the complete record once. Legacy data is readable only on a dedicated local host.
    pub(in crate::runtime) async fn image_record(&self, name: &str) -> Result<Option<ImageRecord>> {
        let h = self.image_host()?;
        let record = h.sessions.load(&h.scope, name).await?;
        if let Some(r) = &record
            && (r.database != h.sessions.binding()
                || r.external != h.external.as_ref().map(|s| s.binding())
                || r.snapshot.agent_id != h.scope.agent
                || (self.image_policy.is_none() && !r.manifest.originals.is_empty())
                || r.manifest.originals.len() > 32
                || r.manifest.placements.len() > 4096
                || r.manifest
                    .originals
                    .iter()
                    .try_fold(0usize, |b, o| b.checked_add(o.len))
                    .is_none_or(|n| n > 64 * MIB)
                || r.manifest
                    .originals
                    .iter()
                    .any(|o| o.len == 0 || o.len > 10 * MIB || o.expires <= o.first_saved)
                || r.manifest.placements.iter().any(|v| {
                    !r.manifest
                        .originals
                        .iter()
                        .any(|o| o.id == v.original && o.version == v.version)
                }))
        {
            return Err(invalid("incompatible saved image session"));
        }
        if record.is_some() && h.scope.owner == "local" && h.storage.load(name).await?.is_some() {
            return Err(invalid("ambiguous legacy and versioned session name"));
        }
        Ok(record)
    }
    /// Prepare disclosure-independent storage consent without reading any originals from disk.
    /// A review must read one usable history, never a partially restored custom store.
    pub async fn review_image_save(&self, name: &str) -> Result<ImageSaveReview> {
        let _session = self.session_read()?;
        let h = self.image_host()?;
        if name.is_empty() || name.len() > 256 || name.chars().any(char::is_control) {
            return Err(invalid("invalid session name"));
        }
        let previous = self.image_record(name).await?;
        if previous.is_none() && h.scope.owner == "local" && h.storage.load(name).await?.is_some() {
            return Err(invalid("legacy session exists; use a new name"));
        }
        let expected = previous.as_ref().map(|r| r.generation);
        // Even a text-only intervening turn invalidates a confirmation to save this conversation.
        let mut projection =
            serde_json::to_value((self.memory.snapshot().await?, self.session_metadata()))?;
        projection.sort_all_objects();
        let conversation = Sha256::digest(serde_json::to_vec(&projection)?).into();
        let mut s = self
            .image_session
            .as_ref()
            .ok_or_else(|| invalid("images disabled"))?
            .write();
        s.prune();
        if let Some((source, generation)) = &s.source
            && source == name
            && Some(*generation) != expected
        {
            return Err(invalid("session changed; reload before overwriting"));
        }
        let limits = self
            .image_policy
            .and_then(|p| p.persistent)
            .unwrap_or_default();
        let policy = self.image_policy.unwrap_or_default();
        let now = Utc::now();
        let mut versions = vec![];
        let mut excluded = vec![];
        let mut bytes = 0;
        let mut unavailable = s.missing;
        for (info, version, original) in s.catalog() {
            if let Some(o) = original {
                unavailable |= o.first_saved > now;
                if policy.deadline(o) <= now {
                    excluded.push(version);
                    continue;
                }
            }
            versions.push(version);
            bytes += info.bytes;
        }
        unavailable |= (versions.is_empty() && !excluded.is_empty())
            || versions.len() > limits.max_images
            || bytes > limits.max_total_bytes;
        Ok(ImageSaveReview {
            name: name.into(),
            epoch: s.epoch,
            turn: s.turn,
            actor: self.actor_id(),
            versions,
            excluded,
            source: s.source.clone(),
            conversation,
            expected,
            bytes,
            unavailable,
            replacing: previous.map_or(0, |r| r.manifest.originals.len()),
            database: h.sessions.binding(),
            external: h.external.as_ref().map(|e| e.binding()),
            ttl_seconds: limits.ttl_seconds,
        })
    }
    /// Commit the reviewed scope. A new consent is required if the source or destination changed.
    pub async fn save_reviewed_images(
        &self,
        review: &ImageSaveReview,
        choice: ImageSaveChoice,
    ) -> Result<Generation> {
        self.commit_images(review, choice, None, true).await
    }
    /// Save a full parent only after every declared child has returned its committed generation.
    pub async fn save_image_parent(
        &self,
        review: &ImageSaveReview,
        choice: ImageSaveChoice,
        children: BTreeMap<String, Generation>,
    ) -> Result<Generation> {
        self.commit_images(review, choice, Some(children), true)
            .await
    }
    // Capture under root admission. The immutable request, not a regenerated snapshot, identifies an uncertain commit.
    pub(in crate::runtime) async fn commit_images(
        &self,
        review: &ImageSaveReview,
        choice: ImageSaveChoice,
        children: Option<BTreeMap<String, Generation>>,
        bind: bool,
    ) -> Result<Generation> {
        let _root = self
            .root_turn_gate
            .try_lock()
            .map_err(|_| invalid("session busy"))?;
        let _reservation = self
            .autonomy_mutations
            .try_read()
            .map_err(|_| invalid("task admission busy"))?;
        self.check_autonomy_access()?;
        let h = self.image_host()?;
        let name = &review.name;
        self.require_settled_inputs()?;
        let snapshot = if children.is_some() {
            self.save_state_full().await?
        } else {
            self.save_state().await?
        };
        let mut metadata = self.session_metadata();
        metadata.message_count = snapshot.memory.messages.len();
        metadata.last_active = Utc::now();
        if metadata.actor_id.is_none() {
            metadata.actor_id = self.actor_id()
        }
        let mut manifest = Manifest {
            children: children.unwrap_or_default(),
            ..Default::default()
        };
        let declared = snapshot.spawned_agents.as_deref().unwrap_or_default();
        if declared.len() != manifest.children.len()
            || declared
                .iter()
                .any(|c| !manifest.children.contains_key(&c.id))
        {
            return Err(invalid("child set changed"));
        }
        for entry in declared {
            let child = self
                .spawner_registry()
                .and_then(|r| r.get(&entry.id))
                .ok_or_else(|| invalid("child unavailable"))?;
            self.check_image_child(&entry.id, &child)?;
            let actual = child
                .image_record(name)
                .await?
                .ok_or_else(|| invalid("missing child commit"))?;
            if child.info.id != entry.name
                || manifest.children.get(&entry.id) != Some(&actual.generation)
            {
                return Err(invalid("child commit changed"));
            }
        }
        if self.review_image_save(name).await? != *review {
            return Err(invalid("stale image save review"));
        }
        let mut originals = BTreeMap::new();
        let mut handles = Vec::new();
        let session = self
            .image_session
            .as_ref()
            .ok_or_else(|| invalid("images disabled"))?;
        if choice == ImageSaveChoice::Originals {
            let mut s = session.write();
            s.prune();
            if s.epoch != review.epoch || s.missing || review.unavailable {
                return Err(invalid(
                    "missing original; reattach or explicitly save text only",
                ));
            }
            let now = Utc::now();
            let policy = self.image_policy.unwrap_or_default();
            for (info, o) in &s.saved {
                if review.excluded.contains(&o.version) {
                    continue;
                }
                if !policy.live(o, now) {
                    return Err(invalid("image expired; review again"));
                }
                handles.push(*info);
                manifest.originals.push(o.clone());
            }
            for entry in &s.entries {
                let i = &entry.image;
                if review.excluded.contains(&i.version) {
                    continue;
                }
                handles.push(entry.info);
                if let Some(exported) = s.exported.get(&i.version) {
                    if !policy.live(exported, now) {
                        return Err(invalid("exported image expired"));
                    }
                    manifest.originals.push(exported.clone());
                    continue;
                }
                manifest.originals.push(Original {
                    id: i.id,
                    version: i.version,
                    digest: Sha256::digest(&i.bytes).into(),
                    len: i.byte_len(),
                    mime: i.mime.to_owned(),
                    dimensions: i.size,
                    first_saved: now,
                    expires: now + chrono::Duration::seconds(review.ttl_seconds as i64),
                    turn: entry.info.turn,
                    position: entry.info.position,
                });
                originals.insert(i.version, OriginalBytes(i.bytes.clone()));
            }
            if !manifest
                .originals
                .iter()
                .map(|o| o.version)
                .eq(review.versions.iter().copied())
            {
                return Err(invalid("image catalog changed; review again"));
            }
            manifest.placements = s
                .placements
                .iter()
                .filter(|p| {
                    if !manifest
                        .originals
                        .iter()
                        .any(|o| o.id == p.original && o.version == p.version)
                    {
                        return false;
                    }
                    let mut found = snapshot.memory.messages.iter().filter(|m| {
                        m.timestamp == Some(p.message) && m.role == ai_agents_core::Role::User
                    });
                    found.next().is_some_and(|m| {
                        m.content.is_char_boundary(p.offset)
                            && Sha256::digest(m.content.as_bytes())[..] == p.text_digest
                    }) && found.next().is_none()
                })
                .cloned()
                .collect();
        }
        let generation = match review.expected {
            Some(g) => Generation {
                instance: g.instance,
                revision: g
                    .revision
                    .checked_add(1)
                    .ok_or_else(|| invalid("revision exhausted"))?,
            },
            None => Generation {
                instance: Uuid::new_v4(),
                revision: 1,
            },
        };
        let request = ImageCommit {
            partition: h.scope.clone(),
            name: name.clone(),
            expected: review.expected,
            attempt: Uuid::new_v4(),
            originals,
            record: ImageRecord {
                snapshot,
                metadata,
                manifest,
                generation,
                database: review.database,
                external: review.external,
            },
        };
        let outcome = match h.sessions.commit(&request, h.external.clone()).await {
            Ok(Outcome::Unknown) | Err(_) => h
                .sessions
                .resolve(&request)
                .await
                .unwrap_or(Outcome::Unknown),
            Ok(o) => o,
        };
        match outcome {
            Outcome::Committed(g) if g == generation => {}
            Outcome::Conflict => return Err(invalid("image session conflict; review again")),
            Outcome::NotCommitted => return Err(invalid("image session not committed")),
            _ => {
                return Err(AgentError::Persistence(format!(
                    "image commit unconfirmed: {}",
                    request.attempt
                )));
            }
        }
        if !bind && choice == ImageSaveChoice::Originals {
            let mut current = session.write();
            if current.epoch == review.epoch {
                for o in request.record.manifest.originals {
                    current.exported.insert(o.version, o);
                }
            }
            return Ok(generation);
        }
        if bind && self.actor_id() == review.actor {
            let changed = {
                let mut current = session.write();
                // A reset during backend I/O cannot publish an old catalog into the new conversation.
                if current.epoch != review.epoch {
                    return Ok(generation);
                }
                let changed = self.current_session_id.read().as_ref() != Some(name);
                *self.current_session_id.write() = Some(name.clone());
                self.conversation.write().storage_bound = true;
                *self.session_metadata.write() = request.record.metadata;
                // A save does not replace the conversation. Never recycle a visible number within this epoch.
                current.publish(name, generation, request.record.manifest, handles);
                changed
            };
            drop(_root);
            if changed {
                self.hooks.on_session_created(name).await;
            }
        }
        Ok(generation)
    }
    // Install only after actor changes have revoked the previous epoch.
    pub(in crate::runtime) fn apply_image_record(
        &self,
        name: &str,
        record: Option<(Generation, Manifest)>,
    ) {
        if let (Some(s), Some((g, m))) = (&self.image_session, record) {
            *s.write() = ImageSession::from_record(name, g, m);
        }
    }
    // A late topology conflict invalidates disclosure choices without reinstalling a possibly revoked catalog.
    pub(in crate::runtime) fn invalidate_restore_selections(&self) {
        if let Some(session) = &self.image_session {
            let mut live = session.write();
            live.prune();
            live.renew();
        }
    }
    // Resolve a deletion against the loaded instance when possible, never silently replace it with a new one.
    pub(in crate::runtime) async fn delete_images(&self, name: &str) -> Result<bool> {
        let h = self.image_host()?;
        let Some(record) = self.image_record(name).await? else {
            return Ok(false);
        };
        let loaded = self
            .image_session
            .as_ref()
            .and_then(|s| s.read().source.clone());
        if let Some((source, g)) = &loaded
            && source == name
            && *g != record.generation
        {
            return Err(invalid("session changed; reload before deleting"));
        }
        h.sessions.delete(&h.scope, name, record.generation).await?;
        if loaded.is_some_and(|(source, _)| source == name) {
            self.clear_session_images();
        }
        Ok(true)
    }
}
