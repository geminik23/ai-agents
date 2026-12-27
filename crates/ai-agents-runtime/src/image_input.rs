//! Turn-local originals are never part of a snapshot, a message or a tool result.
use super::*;
use ai_agents_core::{GenerationRequest, ImageRequest, InputPart};
use image::{ImageDecoder, ImageFormat, ImageReader, Limits};
use serde::{Deserialize, Serialize};
use std::{io::Cursor, sync::OnceLock};

#[path = "image_session.rs"]
mod session;
pub(super) use session::{ImageHost, ImageSession};
pub use session::{ImageReference, ImageSaveChoice, ImageSaveReview};

const MIB: usize = 1024 * 1024;

/// Policy can only narrow the framework limits. It does not install a destination.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct ImagePolicy {
    /// Maximum number of image positions in one user turn.
    pub max_images: usize,
    /// Encoded original bytes per image, before transport encoding.
    pub max_bytes: usize,
    /// Aggregate original bytes, counting repeated positions.
    pub max_total_bytes: usize,
    /// Maximum decoded pixels per image, independent of compression ratio.
    pub max_pixels: u64,
    /// Longest permitted side in pixels.
    pub max_dimension: u32,
    /// Runtime retention only. The host still owns its input.
    pub retention: ImageRetention,
    /// Optional tighter limits for in-process retention, never snapshot storage.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session: Option<ImageSessionLimits>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub store: Option<ImageStore>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub persistent: Option<PersistentLimits>,
}

/// Bounds for retained originals. Reuse never extends their initial deadline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct ImageSessionLimits {
    pub max_images: usize,
    pub max_total_bytes: usize,
    pub ttl_seconds: u64,
}

impl Default for ImageSessionLimits {
    // Keep the session bounded independently of the request and decoder limits.
    fn default() -> Self {
        Self {
            max_images: 32,
            max_total_bytes: 64 * MIB,
            ttl_seconds: 1800,
        }
    }
}

/// A bounded logical identifier keeps prepared policies copyable without interning user input.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct StoreName([u8; 48]);
impl TryFrom<String> for StoreName {
    type Error = String;
    // Logical names are never paths or credentials.
    fn try_from(value: String) -> std::result::Result<Self, String> {
        if value.is_empty()
            || value.len() > 48
            || !value
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
        {
            return Err("invalid attachment store name".into());
        }
        let mut bytes = [0; 48];
        bytes[..value.len()].copy_from_slice(value.as_bytes());
        Ok(Self(bytes))
    }
}
impl From<StoreName> for String {
    // Padding is private and never appears in persisted declarations.
    fn from(name: StoreName) -> Self {
        String::from_utf8_lossy(&name.0)
            .trim_end_matches('\0')
            .to_owned()
    }
}
/// Declares the commit owner, not a live storage grant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ImageStore {
    Session {},
    External { name: StoreName },
}
/// Absolute retention is measured from first persistence, not last access.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PersistentLimits {
    pub max_images: usize,
    pub max_total_bytes: usize,
    pub ttl_seconds: u64,
}
impl Default for PersistentLimits {
    // The local host accepts at most one week without a different retention contract.
    fn default() -> Self {
        Self {
            max_images: 32,
            max_total_bytes: 64 * MIB,
            ttl_seconds: 604800,
        }
    }
}
/// Originals remain volatile unless the host enables explicit session commits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ImageRetention {
    Turn,
    Session,
    Persistent,
}

impl Default for ImagePolicy {
    // The byte limit is independent of decoded pixels and the adapter's encoded request limit.
    fn default() -> Self {
        Self {
            max_images: 8,
            max_bytes: 10 * MIB,
            max_total_bytes: 32 * MIB,
            max_pixels: 16_000_000,
            max_dimension: 8192,
            retention: ImageRetention::Turn,
            session: None,
            store: None,
            persistent: None,
        }
    }
}

impl ImagePolicy {
    // Reject invalid limits rather than silently accepting an ineffective declaration.
    pub(crate) fn validate(self) -> Result<()> {
        if (self.retention == ImageRetention::Persistent) != self.store.is_some()
            || self.persistent.is_some_and(|p| {
                self.store.is_none()
                    || p.max_images == 0
                    || p.max_total_bytes == 0
                    || p.ttl_seconds == 0
            })
            || self.max_images == 0
            || self.max_bytes == 0
            || self.max_total_bytes == 0
            || self.max_pixels == 0
            || self.max_dimension == 0
            || self.session.is_some_and(|s| {
                self.retention != ImageRetention::Session
                    || s.max_images == 0
                    || s.max_total_bytes == 0
                    || s.ttl_seconds == 0
            })
            || self.narrow(Self {
                retention: self.retention,
                store: self.store,
                ..Self::default()
            }) != self
        {
            return Err(AgentError::InvalidSpec(
                "attachments.images requires positive limits within framework ceilings".into(),
            ));
        }
        Ok(())
    }

    // Host ceilings can never be relaxed by loading a different declaration.
    pub(crate) fn narrow(self, other: Self) -> Self {
        Self {
            max_images: self.max_images.min(other.max_images),
            max_bytes: self.max_bytes.min(other.max_bytes),
            max_total_bytes: self.max_total_bytes.min(other.max_total_bytes),
            max_pixels: self.max_pixels.min(other.max_pixels),
            max_dimension: self.max_dimension.min(other.max_dimension),
            retention: if self.retention == other.retention {
                self.retention
            } else {
                ImageRetention::Turn
            },
            store: self.store.filter(|s| Some(*s) == other.store),
            persistent: if self.retention == ImageRetention::Persistent
                && self.store == other.store
                && (self.persistent.is_some() || other.persistent.is_some())
            {
                let a = self.persistent.unwrap_or_default();
                let b = other.persistent.unwrap_or_default();
                Some(PersistentLimits {
                    max_images: a.max_images.min(b.max_images),
                    max_total_bytes: a.max_total_bytes.min(b.max_total_bytes),
                    ttl_seconds: a.ttl_seconds.min(b.ttl_seconds),
                })
            } else {
                None
            },
            session: if self.retention == ImageRetention::Session
                && other.retention == ImageRetention::Session
                && (self.session.is_some() || other.session.is_some())
            {
                let a = self.session.unwrap_or_default();
                let b = other.session.unwrap_or_default();
                Some(ImageSessionLimits {
                    max_images: a.max_images.min(b.max_images),
                    max_total_bytes: a.max_total_bytes.min(b.max_total_bytes),
                    ttl_seconds: a.ttl_seconds.min(b.ttl_seconds),
                })
            } else {
                None
            },
        }
    }
}

/// Validated original shared between editors and requests. Never an authority to send.
#[derive(Clone)]
pub struct ValidatedImage {
    id: uuid::Uuid,
    version: uuid::Uuid,
    pin: Option<Arc<dyn Send + Sync>>,
    deadline: Option<chrono::DateTime<chrono::Utc>>,
    bytes: Arc<[u8]>,
    mime: &'static str,
    size: (u32, u32),
    reuse: Option<(uuid::Uuid, u64)>,
}

impl ValidatedImage {
    /// Decode once, under the caller's effective ceilings, after bounding acquisition itself.
    pub fn new(bytes: Vec<u8>, policy: ImagePolicy) -> Result<Self> {
        policy.validate()?;
        if bytes.len() > policy.max_bytes.min(policy.max_total_bytes) {
            return Err(invalid("image byte limit exceeded"));
        }
        let (mime, size) = validate_bytes(&bytes, policy)?;
        Ok(Self {
            id: uuid::Uuid::new_v4(),
            version: uuid::Uuid::new_v4(),
            pin: None,
            deadline: None,
            bytes: bytes.into(),
            mime,
            size,
            reuse: None,
        })
    }
    /// Encoded size, before provider transport encoding.
    pub fn byte_len(&self) -> usize {
        self.bytes.len()
    }
    /// Dimensions of the decoded static frame.
    pub fn dimensions(&self) -> (u32, u32) {
        self.size
    }
    /// Content type detected from the original, not its filename or response headers.
    pub fn mime_type(&self) -> &'static str {
        self.mime
    }
}

/// An ordered, host-owned user input. No file, URL or display marker is resolved here.
#[derive(Default)]
pub struct TurnInput {
    text: String,
    parts: Vec<InputPart>,
    total_bytes: usize,
    images: Vec<ValidatedImage>,
    scope: Option<uuid::Uuid>,
}

impl TurnInput {
    /// Start an empty draft. Submitting an empty draft is an error.
    pub fn new() -> Self {
        Self::default()
    }

    /// Append literal text without interpreting attachment references.
    pub fn text(mut self, text: impl Into<String>) -> Self {
        let text = text.into();
        self.text.push_str(&text);
        if !text.is_empty() {
            self.parts.push(InputPart::Text(text));
        }
        self
    }

    /// Validate a static PNG or JPEG and retain the exact original, including metadata.
    /// Decoding is synchronous and bounded. Use a worker for input preparation on latency-sensitive hosts.
    pub fn image(self, bytes: Vec<u8>) -> Result<Self> {
        self.check_size(bytes.len())?;
        self.validated_image(ValidatedImage::new(bytes, ImagePolicy::default())?)
    }

    // Count positions rather than unique allocations, including repeated references.
    fn check_size(&self, len: usize) -> Result<()> {
        let policy = ImagePolicy::default();
        if self.images.len() >= policy.max_images
            || len > policy.max_bytes
            || self.total_bytes.saturating_add(len) > policy.max_total_bytes
        {
            return Err(invalid("image count or byte limit exceeded"));
        }
        Ok(())
    }

    /// Add an immutable original. A retained selection remains bound to its originating session.
    pub fn validated_image(mut self, image: ValidatedImage) -> Result<Self> {
        self.check_size(image.byte_len())?;
        self.total_bytes += image.byte_len();
        self.parts.push(InputPart::Image {
            mime_type: image.mime,
            bytes: image.bytes.clone(),
        });
        self.images.push(image);
        Ok(self)
    }
}

// Do not include bytes or decoder metadata in errors delivered to observers.
fn invalid(reason: &str) -> AgentError {
    AgentError::Config(reason.into())
}

// Reject animation and excessive dimensions before allocating a pixel buffer, then decode the full frame.
fn validate_bytes(bytes: &[u8], policy: ImagePolicy) -> Result<(&'static str, (u32, u32))> {
    let bad = |_| invalid("invalid or unsupported static PNG/JPEG");
    let format = image::guess_format(bytes).map_err(bad)?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(policy.max_dimension);
    limits.max_image_height = Some(policy.max_dimension);
    limits.max_alloc = Some(128 * MIB as u64);
    let mime = match format {
        ImageFormat::Png if bytes.ends_with(b"IEND\xaeB\x60\x82") => {
            let decoder =
                image::codecs::png::PngDecoder::with_limits(Cursor::new(bytes), limits.clone())
                    .map_err(bad)?;
            if decoder.is_apng().map_err(bad)? {
                return Err(invalid("animated PNG is unsupported"));
            }
            "image/png"
        }
        ImageFormat::Jpeg if bytes.ends_with(&[0xff, 0xd9]) => "image/jpeg",
        _ => return Err(invalid("expected a complete static PNG or JPEG")),
    };
    let mut reader = ImageReader::with_format(Cursor::new(bytes), format);
    reader.limits(limits);
    let decoder = reader.into_decoder().map_err(bad)?;
    let (width, height) = decoder.dimensions();
    if width == 0
        || height == 0
        || width.max(height) > policy.max_dimension
        || u64::from(width) * u64::from(height) > policy.max_pixels
        || decoder.total_bytes() > 128 * MIB as u64
    {
        return Err(invalid("image dimensions or decoded size exceed limits"));
    }
    image::DynamicImage::from_decoder(decoder).map_err(bad)?;
    Ok((mime, (width, height)))
}

pub(super) struct ImageTurn {
    owner: RootTurnGate,
    destination: Arc<dyn LLMProvider>,
    parts: Vec<InputPart>,
    projection: String,
    pub(super) anchor: OnceLock<ChatMessage>,
    pub(super) estimated_tokens: u32,
    scope: uuid::Uuid,
    images: Vec<ValidatedImage>,
}

tokio::task_local! { static IMAGE_TURN: Arc<ImageTurn>; }

impl ImageTurn {
    // Only the original gate may bind the committed user input. Child runtimes sharing a provider cannot borrow it.
    pub(super) fn current(agent: &RuntimeAgent) -> Option<Arc<Self>> {
        IMAGE_TURN
            .try_with(Arc::clone)
            .ok()
            .filter(|turn| Arc::ptr_eq(&turn.owner, &agent.root_turn_gate))
    }

    // Freeze the actual root write, not the last user-shaped instruction in assembled history.
    pub(super) fn bind(&self, message: &ChatMessage) -> Result<()> {
        if message.content != self.projection || message.timestamp.is_none() {
            return Err(invalid("image text was rewritten"));
        }
        self.anchor
            .set(message.clone())
            .map_err(|_| invalid("duplicate image turn commit"))
    }

    // Re-identify the exact committed message after memory allocation, truncation and corrective prompts.
    // The timestamp is a correlation witness, never authority. Missing or ambiguous witnesses are terminal.
    pub(super) fn request<'a>(
        &'a self,
        agent: &RuntimeAgent,
        provider: &Arc<dyn LLMProvider>,
        request: GenerationRequest<'a>,
    ) -> Result<ImageRequest<'a>> {
        if self.images.iter().any(|i| {
            i.deadline.is_some_and(|d| d <= chrono::Utc::now())
                || agent.image_version_expired(i.version)
        }) || agent.image_epoch() != Some(self.scope)
            || !Arc::ptr_eq(provider, &self.destination)
            || !Arc::ptr_eq(&agent.get_state_llm()?, provider)
        {
            return Err(invalid("image destination changed"));
        }
        let anchor = self
            .anchor
            .get()
            .ok_or_else(|| invalid("missing image turn anchor"))?;
        let mut matches = request
            .messages
            .iter()
            .enumerate()
            .filter(|(_, msg)| msg.role == anchor.role && msg.timestamp == anchor.timestamp);
        let Some((position, message)) = matches.next() else {
            return Err(invalid("image turn was removed from context"));
        };
        if matches.next().is_some()
            || message.content != self.projection
            || message.name.is_some()
            || message.provenance.is_some()
        {
            return Err(invalid("image turn was altered or is ambiguous"));
        }
        let mut tokens = agent
            .estimate_total_tokens(request.messages)
            .saturating_add(self.estimated_tokens);
        if let Some(tools) = request.tools {
            tokens = tokens.saturating_add(agent.estimate_tokens(&serde_json::to_string(tools)?));
        }
        if tokens > agent.max_context_tokens {
            return Err(invalid("image request exceeds context limit"));
        }
        let input = ImageRequest::new(request, position, &self.parts)
            .map_err(|e| AgentError::LLM(e.to_string()))?;
        input
            .check(provider.as_ref())
            .map_err(|e| AgentError::LLM(e.to_string()))?;
        Ok(input)
    }
}

impl RuntimeAgent {
    // Freeze the actual registry handle at construction, not a serialized model name or feature flag.
    pub(crate) fn with_image_binding(
        mut self,
        policy: Option<ImagePolicy>,
        binding: Option<(String, ImagePolicy)>,
    ) -> Result<Self> {
        if let Some(policy) = policy {
            policy.validate()?;
        }
        self.image_policy = policy;
        if policy.is_some_and(|p| p.store.is_some())
            || (policy.is_none()
                && self.storage().is_some_and(|s| {
                    !s.image_namespace().is_empty() && s.image_sessions().is_some()
                }))
        {
            self.image_session = Some(Arc::default());
        }
        if let Some((alias, host)) = binding {
            host.validate()?;
            if let Some(p) = policy
                && p.store != host.store
            {
                return Err(invalid(
                    "persistent image storage requires matching host policy",
                ));
            }
            if host.store.is_some() {
                self.image_policy = Some(host.narrow(policy.unwrap_or(host)));
            }
            let provider = self
                .llm_registry
                .get(&alias)
                .map_err(|e| invalid(&e.to_string()))?;
            if policy.is_some_and(|p| p.retention == ImageRetention::Session)
                && host.retention != ImageRetention::Session
            {
                return Err(invalid("session image retention requires host opt-in"));
            }
            self.image_session = Some(Arc::default());
            self.image_binding = Some((provider, host.narrow(policy.unwrap_or(host))));
        }
        Ok(self)
    }

    // Persist only declarative restrictions, never the installed disclosure grant.
    pub(crate) fn image_policy(&self) -> Option<ImagePolicy> {
        self.image_policy
    }

    // Estimate context occupancy from source geometry, never as a billing or tokenizer guarantee.
    fn prepare_image_turn(&self, input: &TurnInput) -> Result<Option<Arc<ImageTurn>>> {
        if input.images.is_empty() {
            if input.text.trim().is_empty() {
                return Err(invalid("empty turn input"));
            }
            return Ok(None);
        }
        let Some((provider, policy)) = &self.image_binding else {
            return Err(invalid("host has not authorized an image destination"));
        };
        if !Arc::ptr_eq(provider, &self.get_state_llm()?)
            || crate::autonomy::current_execution().is_some()
        {
            return Err(invalid(
                "image input requires the authorized main conversation model",
            ));
        }
        if policy.retention == ImageRetention::Persistent {
            self.image_host()?;
        }
        let scope = self.check_image_session(input, *policy)?;
        if input.images.len() > policy.max_images
            || input.total_bytes > policy.max_total_bytes
            || input.parts.iter().any(
                |p| matches!(p, InputPart::Image {bytes, ..} if bytes.len() > policy.max_bytes),
            )
        {
            return Err(invalid("image count or bytes exceed configured limits"));
        }
        let mut estimated_tokens = 0u32;
        for image in &input.images {
            let (w, h) = image.size;
            if w.max(h) > policy.max_dimension || u64::from(w) * u64::from(h) > policy.max_pixels {
                return Err(invalid("image dimensions exceed configured limits"));
            }
            estimated_tokens += w.div_ceil(32) * h.div_ceil(32);
        }
        if estimated_tokens.saturating_add(self.estimate_tokens(&input.text))
            > self.max_context_tokens
        {
            return Err(invalid("image input exceeds context limit"));
        }
        Ok(Some(Arc::new(ImageTurn {
            owner: self.root_turn_gate.clone(),
            destination: provider.clone(),
            projection: input.text.clone(),
            parts: input.parts.clone(),
            estimated_tokens,
            scope,
            images: input.images.clone(),
            anchor: OnceLock::new(),
        })))
    }

    /// Run a single ordered turn through the ordinary root owner. Only the text projection enters memory.
    pub async fn chat_input(&self, input: &TurnInput) -> Result<AgentResponse> {
        match self.prepare_image_turn(input)? {
            None => self.chat(&input.text).await,
            Some(turn) => IMAGE_TURN.scope(turn, self.chat(&input.text)).await,
        }
    }

    /// Keep the same disclosure scope on stream opening and each poll, without leaking it to the consumer.
    pub async fn chat_input_stream_events<'a>(
        &'a self,
        input: &'a TurnInput,
    ) -> Result<Pin<Box<dyn Stream<Item = AgentStreamEvent> + Send + 'a>>> {
        let Some(turn) = self.prepare_image_turn(input)? else {
            return self.chat_stream_events(&input.text).await;
        };
        let mut events = IMAGE_TURN
            .scope(turn.clone(), self.chat_stream_events(&input.text))
            .await?;
        Ok(Box::pin(async_stream::stream! {
            while let Some(event) = IMAGE_TURN.scope(turn.clone(), events.next()).await {
                if matches!(event, AgentStreamEvent::Final(_) | AgentStreamEvent::Chunk(StreamChunk::Error { .. })) {
                    // Hosts may stop polling at the terminal event. Do not retain the dispatch copy.
                    drop(turn);
                    yield event;
                    return;
                }
                yield event;
            }
        }))
    }

    // A text-only route must never silently replace a required image request.
    pub(super) fn has_image_turn(&self) -> bool {
        ImageTurn::current(self).is_some()
    }

    // Preserve the exact projection through normalization and re-dispatch, or fail before changing its meaning.
    pub(super) fn verify_image_route(&self, text: &str) -> Result<()> {
        if let Some(turn) = ImageTurn::current(self) {
            if turn.projection != text || !Arc::ptr_eq(&turn.destination, &self.get_state_llm()?) {
                return Err(invalid("image input or destination changed during routing"));
            }
            if self
                .state_machine
                .as_ref()
                .and_then(|sm| sm.current_definition())
                .is_some_and(|d| {
                    d.delegate.is_some()
                        || d.concurrent.is_some()
                        || d.group_chat.is_some()
                        || d.pipeline.is_some()
                        || d.handoff.is_some()
                })
            {
                return Err(invalid("image input cannot be delegated"));
            }
        }
        Ok(())
    }
}
