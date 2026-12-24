//! A conditional document replacement fixture, not a service integration or a disk durability claim.
use ai_agents::{
    AgentError, AgentSnapshot, AgentStorage, Result, SessionMetadata, facts::SessionSummary,
    persistence::attachments::*,
};
use async_trait::async_trait;
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};
use uuid::Uuid;

#[derive(Clone, Default)]
struct Documents {
    id: Uuid,
    lose_ack: bool,
    document: Arc<Mutex<Option<ImageCommit>>>,
}
fn unavailable() -> AgentError {
    AgentError::Persistence("outside fixture partition".into())
}
#[async_trait]
impl AgentStorage for Documents {
    fn image_sessions(&self) -> Option<Arc<dyn ImageSessions>> {
        Some(Arc::new(self.clone()))
    }
    async fn save(&self, _: &str, _: &AgentSnapshot) -> Result<()> {
        Err(unavailable())
    }
    async fn load(&self, _: &str) -> Result<Option<AgentSnapshot>> {
        Ok(None)
    }
    async fn delete(&self, _: &str) -> Result<()> {
        Err(unavailable())
    }
    async fn list_sessions(&self) -> Result<Vec<String>> {
        Ok(vec![])
    }
}
#[async_trait]
impl ImageSessions for Documents {
    fn binding(&self) -> Uuid {
        self.id
    }
    fn supports_inline(&self) -> bool {
        true
    }
    async fn load(&self, p: &Partition, n: &str) -> Result<Option<ImageRecord>> {
        Ok(self
            .document
            .lock()
            .unwrap()
            .as_ref()
            .filter(|d| &d.partition == p && d.name == n)
            .map(|d| d.record.clone()))
    }
    async fn list(&self, _: &Partition) -> Result<Vec<SessionSummary>> {
        Err(unavailable())
    }
    async fn commit(
        &self,
        r: &ImageCommit,
        external: Option<Arc<dyn AttachmentStore>>,
    ) -> Result<Outcome> {
        if external.is_some()
            || r.record.database != self.id
            || r.originals.values().map(|b| b.0.len()).sum::<usize>()
                + serde_json::to_vec(&r.record)?.len()
                > 64 * 1024
        {
            return Err(unavailable());
        }
        let mut slot = self.document.lock().unwrap();
        if slot.as_ref().map(|d| d.record.generation) != r.expected
            || slot
                .as_ref()
                .is_some_and(|d| d.partition != r.partition || d.name != r.name)
        {
            return Ok(Outcome::Conflict);
        }
        *slot = Some(r.clone());
        Ok(if self.lose_ack {
            Outcome::Unknown
        } else {
            Outcome::Committed(r.record.generation)
        })
    }
    async fn resolve(&self, r: &ImageCommit) -> Result<Outcome> {
        Ok(match self.document.lock().unwrap().as_ref() {
            Some(d)
                if d.attempt == r.attempt
                    && d.partition == r.partition
                    && d.name == r.name
                    && serde_json::to_value(&d.record)? == serde_json::to_value(&r.record)?
                    && d.originals.len() == r.originals.len()
                    && d.originals
                        .iter()
                        .all(|(v, b)| r.originals.get(v).is_some_and(|a| a.0 == b.0)) =>
            {
                Outcome::Committed(d.record.generation)
            }
            _ => Outcome::Unknown,
        })
    }
    async fn read(
        &self,
        p: &Partition,
        n: &str,
        g: Generation,
        o: &Original,
        external: Option<Arc<dyn AttachmentStore>>,
    ) -> Result<ImageRead> {
        let slot = self.document.lock().unwrap();
        let d = slot
            .as_ref()
            .filter(|d| {
                &d.partition == p
                    && d.name == n
                    && d.record.generation == g
                    && d.record.manifest.originals.contains(o)
                    && external.is_none()
            })
            .ok_or_else(unavailable)?;
        let bytes = d.originals.get(&o.version).ok_or_else(unavailable)?.clone();
        Ok(ImageRead {
            pin: Arc::new(bytes.clone()),
            bytes,
        })
    }
    async fn delete(&self, p: &Partition, n: &str, g: Generation) -> Result<()> {
        let mut slot = self.document.lock().unwrap();
        if slot
            .as_ref()
            .is_none_or(|d| &d.partition != p || d.name != n || d.record.generation != g)
        {
            return Err(unavailable());
        }
        *slot = None;
        Ok(())
    }
    async fn cleanup(&self, _: &Partition, _: Option<Arc<dyn AttachmentStore>>) -> Result<usize> {
        Err(unavailable())
    }
}
#[tokio::test]
async fn runtime_resolves_lost_acknowledgement_without_replacing_the_document() {
    let db = Documents {
        id: Uuid::new_v4(),
        lose_ack: true,
        ..Default::default()
    };
    let agent=ai_agents::AgentBuilder::from_yaml("name: demo\nsystem_prompt: test\nattachments: {images: {retention: persistent, store: {kind: session}}}").unwrap().llm(Arc::new(ai_agents_llm::mock::MockLLMProvider::new("text"))).storage(Arc::new(db.clone())).build().unwrap();
    agent.enable_image_storage("a", None).unwrap();
    agent.save_session("review").await.unwrap();
    assert_eq!(
        db.document
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .record
            .generation
            .revision,
        1
    );
    assert!(agent.load_session("review").await.unwrap());
}

#[tokio::test]
async fn conditional_document_receives_binary_and_reopens_without_paths() {
    let db = Documents {
        id: Uuid::new_v4(),
        ..Default::default()
    };
    let store = db.image_sessions().unwrap();
    let p = Partition {
        owner: "a".into(),
        agent: "demo".into(),
        namespace: vec![],
    };
    let g = Generation {
        instance: Uuid::new_v4(),
        revision: 1,
    };
    let mut originals = BTreeMap::new();
    let mut m = Manifest::default();
    let metadata = SessionMetadata::default();
    for i in 1..=2 {
        let version = Uuid::new_v4();
        use sha2::{Digest, Sha256};
        let mut buffer = std::io::Cursor::new(Vec::new());
        image::DynamicImage::new_rgb8(i, 1)
            .write_to(
                &mut buffer,
                if i == 1 {
                    image::ImageFormat::Png
                } else {
                    image::ImageFormat::Jpeg
                },
            )
            .unwrap();
        let bytes = buffer.into_inner();
        let digest = Sha256::digest(&bytes).into();
        let validated = ai_agents::ValidatedImage::new(bytes.clone(), Default::default()).unwrap();
        originals.insert(version, OriginalBytes(bytes.into()));
        m.originals.push(Original {
            id: Uuid::new_v4(),
            version,
            digest,
            mime: validated.mime_type().into(),
            dimensions: validated.dimensions(),
            len: validated.byte_len(),
            first_saved: metadata.created_at,
            expires: metadata.created_at + std::time::Duration::from_secs(60),
            turn: 1,
            position: i as usize,
        });
    }
    let r = ImageCommit {
        partition: p.clone(),
        name: "review".into(),
        expected: None,
        attempt: Uuid::new_v4(),
        originals,
        record: ImageRecord {
            snapshot: AgentSnapshot::new("demo".into()),
            metadata,
            manifest: m,
            generation: g,
            database: db.id,
            external: None,
        },
    };
    assert_eq!(store.commit(&r, None).await.unwrap(), Outcome::Committed(g));
    let reopened = db.clone().image_sessions().unwrap();
    let record = reopened.load(&p, "review").await.unwrap().unwrap();
    let read = reopened
        .read(&p, "review", g, &record.manifest.originals[1], None)
        .await
        .unwrap();
    assert_eq!(
        read.bytes.0,
        r.originals[&record.manifest.originals[1].version].0
    );
    let agent=ai_agents::AgentBuilder::from_yaml("name: demo\nsystem_prompt: test\nattachments: {images: {retention: persistent, store: {kind: session}}}").unwrap().llm(Arc::new(ai_agents_llm::mock::MockLLMProvider::new("text"))).storage(Arc::new(db.clone())).build().unwrap();
    agent.enable_image_storage("a", None).unwrap();
    assert!(agent.load_session("review").await.unwrap());
    let second = agent
        .select_image_async(agent.session_images()[1])
        .await
        .unwrap();
    assert_eq!(second.mime_type(), "image/jpeg");
    assert_eq!(second.dimensions(), (2, 1));
    drop(second);
    drop(read);
    let mut competing = r.clone();
    competing.attempt = Uuid::new_v4();
    assert_eq!(
        store.commit(&competing, None).await.unwrap(),
        Outcome::Conflict
    );
    competing
        .originals
        .insert(Uuid::new_v4(), OriginalBytes(vec![0; 65536].into()));
    assert!(store.commit(&competing, None).await.is_err());
    assert_eq!(store.resolve(&r).await.unwrap(), Outcome::Committed(g));
    reopened.delete(&p, "review", g).await.unwrap();
    assert!(store.load(&p, "review").await.unwrap().is_none());
}
