use super::*;
use ai_agents_core::attachments::*;
use chrono::Utc;
use sha2::{Digest, Sha256};
use uuid::Uuid;
#[path = "image_persistence.rs"]
mod persistence;
pub(in crate::runtime) use persistence::ImageHost;
pub use persistence::{ImageSaveChoice, ImageSaveReview};

/// Display metadata, not an authorization token. Resolve against the current runtime before use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ImageReference {
    pub id: u64,
    pub turn: u64,
    pub position: usize,
    pub dimensions: (u32, u32),
    pub bytes: usize,
    scope: Uuid,
}

#[derive(Clone)]
struct Entry {
    info: ImageReference,
    image: ValidatedImage,
    expires: tokio::time::Instant,
}

#[derive(Clone)]
pub(in crate::runtime) struct ImageSession {
    saved: Vec<(ImageReference, Original)>,
    exported: std::collections::BTreeMap<Uuid, Original>,
    placements: Vec<Placement>,
    source: Option<(String, Generation)>,
    missing: bool,
    epoch: Uuid,
    turn: u64,
    next: u64,
    entries: Vec<Entry>,
    candidates: Vec<(String, String, String)>,
}

impl Default for ImageSession {
    // A new session, even with the same actor or storage key, cannot consume an old selection.
    fn default() -> Self {
        Self {
            epoch: Uuid::new_v4(),
            turn: 0,
            next: 1,
            entries: vec![],
            saved: vec![],
            exported: Default::default(),
            placements: vec![],
            source: None,
            missing: false,
            candidates: vec![],
        }
    }
}

impl ImagePolicy {
    // A stricter host policy can shorten a saved lifetime, never extend it.
    fn deadline(&self, o: &Original) -> chrono::DateTime<Utc> {
        let ttl = self.persistent.unwrap_or_default().ttl_seconds;
        o.expires.min(
            o.first_saved
                .checked_add_signed(chrono::Duration::seconds(ttl as i64))
                .unwrap_or(o.first_saved),
        )
    }

    // Reject future first-save times, including after a host clock regression.
    fn live(&self, o: &Original, now: chrono::DateTime<Utc>) -> bool {
        o.first_saved <= now && self.deadline(o) > now
    }
}

impl ImageSession {
    // Export does not rebind the session, but the exported versions still have absolute deadlines.
    fn original(&self, version: Uuid) -> Option<&Original> {
        self.exported.get(&version).or_else(|| {
            self.saved
                .iter()
                .map(|(_, o)| o)
                .find(|o| o.version == version)
        })
    }

    // Retain expired descriptors for display, but never charge them to new submissions or approvals.
    fn catalog(&self) -> impl Iterator<Item = (ImageReference, Uuid, Option<&Original>)> {
        self.saved
            .iter()
            .map(|(info, o)| (*info, o.version, Some(o)))
            .chain(
                self.entries
                    .iter()
                    .map(|e| (e.info, e.image.version, self.exported.get(&e.image.version))),
            )
    }

    // Removing the catalog entry revokes new reads without invalidating the current dispatch's Arc.
    fn prune(&mut self) {
        let now = tokio::time::Instant::now();
        let wall = Utc::now();
        self.entries.retain(|e| {
            if let Some(o) = self.exported.get(&e.image.version)
                && o.expires <= wall
            {
                self.saved.push((e.info, o.clone()));
                self.exported.remove(&e.image.version);
                return false;
            }
            self.missing |= e.expires <= now;
            e.expires > now
        });
    }

    // Check the entire batch before inserting anything. Duplicated positions still count on the wire.
    fn check(&mut self, scope: Uuid, images: &[ValidatedImage], policy: ImagePolicy) -> Result<()> {
        self.prune();
        if scope != self.epoch {
            return Err(invalid("image session changed"));
        }
        let now = Utc::now();
        let (mut count, mut bytes) = self
            .catalog()
            .filter(|(_, _, o)| o.is_none_or(|o| policy.live(o, now)))
            .fold((0usize, 0usize), |(n, b), (i, _, _)| (n + 1, b + i.bytes));
        let mut seen: std::collections::HashSet<_> = self
            .entries
            .iter()
            .map(|e| e.image.id)
            .chain(self.saved.iter().map(|(_, o)| o.id))
            .collect();
        for image in images {
            if image.deadline.is_some_and(|d| d <= now)
                || self
                    .original(image.version)
                    .is_some_and(|o| !policy.live(o, now))
            {
                return Err(invalid("image expired"));
            }
            if let Some((epoch, id)) = image.reuse {
                if epoch != scope
                    || !(self
                        .entries
                        .iter()
                        .any(|e| e.info.id == id && Arc::ptr_eq(&image.bytes, &e.image.bytes))
                        || (image.pin.is_some()
                            && self.saved.iter().any(|(info, o)| {
                                info.id == id
                                    && o.id == image.id
                                    && o.version == image.version
                                    && o.expires > Utc::now()
                            })))
                {
                    return Err(invalid("image unavailable; attach it again"));
                }
            } else if seen.insert(image.id) {
                count += 1;
                bytes += image.byte_len();
            }
        }
        let limits = policy.session.unwrap_or_default();
        if policy.retention == ImageRetention::Persistent {
            let p = policy.persistent.unwrap_or_default();
            if count > p.max_images
                || bytes > p.max_total_bytes
                || self.placements.len() + images.len() > 4096
            {
                return Err(invalid("persistent image limits exceeded"));
            }
        }
        if policy.retention == ImageRetention::Session
            && (count > limits.max_images || bytes > limits.max_total_bytes)
        {
            return Err(invalid(
                "image session is full; clear retained images or wait for expiry",
            ));
        }
        Ok(())
    }
}

impl RuntimeAgent {
    /// Changes on reset, restore, logout and explicit revocation. This is not a credential.
    pub fn image_epoch(&self) -> Option<Uuid> {
        self.image_session.as_ref().map(|s| s.read().epoch)
    }

    /// Revoke outstanding selections and forget temporary originals, including tool suggestions.
    pub fn clear_session_images(&self) {
        if let Some(session) = &self.image_session {
            *session.write() = ImageSession::default();
        }
    }

    /// Effective limits and destination of the actual binding eligible for interactive consent.
    pub fn image_destination(&self) -> Option<(String, ImagePolicy)> {
        let (provider, policy) = self.image_binding.as_ref()?;
        if !Arc::ptr_eq(provider, &self.get_state_llm().ok()?) {
            return None;
        }
        Some((provider.image_destination()?, *policy))
    }

    /// List catalog metadata without loading originals or requiring a model grant.
    pub fn session_images(&self) -> Vec<ImageReference> {
        let Some(session) = &self.image_session else {
            return vec![];
        };
        let mut session = session.write();
        session.prune();
        session
            .saved
            .iter()
            .map(|(i, _)| *i)
            .chain(session.entries.iter().map(|e| e.info))
            .collect()
    }

    /// Offer only live references; actual reads and submission still revalidate the version.
    pub fn available_images(&self) -> Vec<ImageReference> {
        let Some(session) = &self.image_session else {
            return vec![];
        };
        let mut s = session.write();
        s.prune();
        let now = Utc::now();
        let policy = self.image_policy.unwrap_or_default();
        s.catalog()
            .filter(|(_, _, o)| o.is_none_or(|o| policy.live(o, now)))
            .map(|(info, _, _)| info)
            .collect()
    }

    // Drafts selected before export have no embedded deadline. Check the live version before each dispatch.
    pub(super) fn image_version_expired(&self, version: Uuid) -> bool {
        self.image_session.as_ref().is_some_and(|s| {
            s.read()
                .original(version)
                .is_some_and(|o| !self.image_policy.unwrap_or_default().live(o, Utc::now()))
        })
    }

    /// Select a live version. Submission checks it again, including after waiting for root ownership.
    pub fn select_image(&self, reference: ImageReference) -> Result<ValidatedImage> {
        let mut session = self
            .image_session
            .as_ref()
            .ok_or_else(|| invalid("images disabled"))?
            .write();
        session.prune();
        let entry = session
            .entries
            .iter()
            .find(|e| e.info == reference)
            .ok_or_else(|| invalid("image unavailable; attach it again"))?;
        let mut image = entry.image.clone();
        if let Some(o) = session.exported.get(&image.version) {
            let policy = self.image_policy.unwrap_or_default();
            if !policy.live(o, Utc::now()) {
                return Err(invalid("exported image expired"));
            }
            image.deadline = Some(policy.deadline(o));
        }
        image.reuse = Some((reference.scope, reference.id));
        Ok(image)
    }

    /// Stamp an interactive draft with its original session and perform local preflight without sending.
    pub fn prepare_image_submission(&self, mut input: TurnInput, epoch: Uuid) -> Result<TurnInput> {
        input.scope = Some(epoch);
        self.check_image_submission(&input)?;
        Ok(input)
    }

    /// Repeat the preflight after user or queue delays. This does not replace final dispatch checks.
    pub fn check_image_submission(&self, input: &TurnInput) -> Result<()> {
        self.prepare_image_turn(input)?
            .ok_or_else(|| invalid("no images selected"))?;
        Ok(())
    }

    // Do not admit stale editor drafts or reassign a reference after a reset.
    pub(super) fn check_image_session(
        &self,
        input: &TurnInput,
        policy: ImagePolicy,
    ) -> Result<Uuid> {
        let mut s = self
            .image_session
            .as_ref()
            .ok_or_else(|| invalid("images disabled"))?
            .write();
        let scope = input.scope.unwrap_or(s.epoch);
        s.check(scope, &input.images, policy)?;
        Ok(scope)
    }

    // Supply only the live catalog to the ordinary model. Suggestions are not executable commands.
    pub(in crate::runtime) fn image_reference_hint(&self) -> String {
        if self.image_session.is_none()
            || self.effective_actor_id() != self.actor_id()
            || self.has_image_turn()
            || crate::autonomy::current_execution().is_some()
            || self.image_destination().is_none()
        {
            return String::new();
        }
        let entries = self.available_images();
        if entries.is_empty() {
            return String::new();
        }
        let refs: Vec<_> = entries.iter().map(|e| (e.id, e.turn, e.position)).collect();
        format!(
            "\nAvailable previous images (id, image turn, position): {refs:?}. You cannot see them. Only when the user needs an original again, propose a selection by answering solely with JSON {{\"request_image_reference\":[id]}}. If ambiguous, ask which image. The host requires confirmation."
        )
    }

    // Only published, executed model calls can suggest a URL. Never open it or grant access from metadata.
    pub(in crate::runtime) fn remember_image_candidate(&self, record: &ToolExecutionRecord) {
        let Some(session) = &self.image_session else {
            return;
        };
        if self.effective_actor_id() != self.actor_id()
            || !record.executed
            || !record.success
            || record.cancelled
            || record.timed_out
            || !matches!(record.source, ai_agents_core::ToolCallSource::Model)
            || record.output.len() > 65536
            || record.call_id.len() > 256
            || record.canonical_id.len() > 256
        {
            return;
        }
        let value = serde_json::from_str::<Value>(&record.output).ok();
        let Some(url) = value
            .as_ref()
            .and_then(|v| {
                v.get("image_url")
                    .and_then(Value::as_str)
                    .or_else(|| v.as_str())
            })
            .or_else(|| {
                record
                    .output
                    .starts_with("https://")
                    .then_some(record.output.as_str())
            })
            .filter(|s| s.len() <= 2048 && s.starts_with("https://"))
        else {
            return;
        };
        let mut session = session.write();
        if session.candidates.len() < 32 {
            session.candidates.push((
                record.canonical_id.clone(),
                record.call_id.clone(),
                url.to_owned(),
            ));
        }
    }

    /// Host-only candidate list: canonical tool, call id and untrusted URL. Never automatically fetch or log it.
    pub fn image_url_candidates(&self) -> Vec<(String, String, String)> {
        self.image_session
            .as_ref()
            .map(|s| s.read().candidates.clone())
            .unwrap_or_default()
    }
}

impl ImageTurn {
    // Recheck after root gate acquisition, before modifying memory.
    pub(in crate::runtime) fn check_session(&self, agent: &RuntimeAgent) -> Result<()> {
        let (_, policy) = agent
            .image_binding
            .as_ref()
            .ok_or_else(|| invalid("images disabled"))?;
        agent
            .image_session
            .as_ref()
            .ok_or_else(|| invalid("images disabled"))?
            .write()
            .check(self.scope, &self.images, *policy)
    }

    // Only a committed user message can create references. Reuse never refreshes an old TTL.
    pub(in crate::runtime) fn retain(&self, agent: &RuntimeAgent) -> Result<()> {
        let (_, policy) = agent
            .image_binding
            .as_ref()
            .ok_or_else(|| invalid("images disabled"))?;
        if policy.retention == ImageRetention::Turn {
            return Ok(());
        }
        let store = agent
            .image_session
            .as_ref()
            .ok_or_else(|| invalid("images disabled"))?;
        let mut s = store.write();
        s.check(self.scope, &self.images, *policy)?;
        s.turn += 1;
        let expires = tokio::time::Instant::now()
            + Duration::from_secs(policy.session.unwrap_or_default().ttl_seconds);
        if policy.retention == ImageRetention::Persistent {
            let message = self
                .anchor
                .get()
                .and_then(|m| m.timestamp)
                .ok_or_else(|| invalid("missing committed message"))?;
            let text_digest = Sha256::digest(self.projection.as_bytes()).into();
            let mut images = self.images.iter();
            let mut offset = 0;
            for (part, value) in self.parts.iter().enumerate() {
                match value {
                    InputPart::Text(t) => offset += t.len(),
                    InputPart::Image { .. } => {
                        let image = images.next().ok_or_else(|| invalid("missing image"))?;
                        s.placements.push(Placement {
                            message,
                            text_digest,
                            part,
                            offset,
                            original: image.id,
                            version: image.version,
                        });
                    }
                    _ => return Err(invalid("unsupported input part")),
                }
            }
        }
        let mut added = false;
        let mut seen: std::collections::HashSet<_> = s
            .entries
            .iter()
            .map(|e| e.image.id)
            .chain(s.saved.iter().map(|(_, o)| o.id))
            .collect();
        for (i, image) in self.images.iter().enumerate() {
            if image.reuse.is_some() || !seen.insert(image.id) {
                continue;
            }
            let info = ImageReference {
                id: s.next,
                turn: s.turn,
                position: i + 1,
                dimensions: image.size,
                bytes: image.byte_len(),
                scope: self.scope,
            };
            s.next += 1;
            s.entries.push(Entry {
                info,
                image: image.clone(),
                expires,
            });
            added = true;
        }
        if added && let Ok(handle) = tokio::runtime::Handle::try_current() {
            let weak = Arc::downgrade(store);
            handle.spawn(async move {
                tokio::time::sleep_until(expires).await;
                if let Some(s) = weak.upgrade() {
                    s.write().prune();
                }
            });
        }
        Ok(())
    }
}
