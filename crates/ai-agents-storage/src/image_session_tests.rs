use super::*;
use crate::{AgentSnapshot, AgentStorage, SqliteStorage};
use std::{collections::HashMap, sync::Mutex};

fn request(db: &SqliteImages, external: Option<Uuid>) -> ImageCommit {
    let now = Utc::now();
    let version = Uuid::new_v4();
    let bytes = vec![0, 255, 42];
    let original = Original {
        id: Uuid::new_v4(),
        version,
        digest: Sha256::digest(&bytes).into(),
        len: bytes.len(),
        mime: "image/png".into(),
        dimensions: (3, 2),
        first_saved: now,
        expires: now + chrono::Duration::hours(1),
        turn: 1,
        position: 1,
    };
    ImageCommit {
        partition: Partition {
            owner: "local".into(),
            agent: "a".into(),
            namespace: vec![],
        },
        name: "review".into(),
        expected: None,
        attempt: Uuid::new_v4(),
        record: ImageRecord {
            snapshot: AgentSnapshot::new("a".into()),
            metadata: crate::SessionMetadata {
                actor_id: Some("person".into()),
                ..Default::default()
            },
            manifest: Manifest {
                originals: vec![original],
                ..Default::default()
            },
            generation: Generation {
                instance: Uuid::new_v4(),
                revision: 1,
            },
            database: db.id,
            external,
        },
        originals: [(version, OriginalBytes(bytes.into()))].into(),
    }
}
async fn open(tmp: &tempfile::TempDir) -> SqliteStorage {
    SqliteStorage::new(tmp.path().join("test.db").to_str().unwrap())
        .await
        .unwrap()
}
#[tokio::test]
async fn expiry_skips_legacy_and_invalid_rows_without_losing_live_links() {
    let tmp = tempfile::tempdir().unwrap();
    let db = open(&tmp).await;
    let sessions = db.images.as_ref().unwrap();
    let mut saved = Vec::new();
    for (name, ttl) in [
        ("zero", Some(0)),
        ("absent", None),
        ("overflow", Some(u64::MAX)),
        ("string", None),
        ("past", Some(1)),
        ("other", Some(1)),
    ] {
        let mut r = request(sessions, None);
        r.name = name.into();
        if name == "other" {
            r.partition.owner = "other".into();
        }
        r.record.metadata.last_active -= chrono::Duration::minutes(1);
        r.record.metadata.ttl_seconds = ttl;
        assert_eq!(
            sessions.commit(&r, None).await.unwrap(),
            Outcome::Committed(r.record.generation)
        );
        saved.push(r);
    }
    sqlx::query("UPDATE img1_sessions SET body=json_set(body,'$.metadata.ttl_seconds','1') WHERE name='string'")
        .execute(&db.pool).await.unwrap();
    db.close().await;
    let db = open(&tmp).await;
    let sessions = db.images.as_ref().unwrap();
    let scope = &saved[0].partition;
    assert_eq!(sessions.cleanup(scope, None).await.unwrap(), 1);
    assert_eq!(sessions.cleanup(scope, None).await.unwrap(), 0);
    for r in &saved {
        if r.name == "string" {
            assert!(sessions.load(scope, &r.name).await.is_err());
            continue;
        }
        let actual = sessions.load(&r.partition, &r.name).await.unwrap();
        if r.name == "past" {
            assert!(actual.is_none());
            continue;
        }
        let row = actual.unwrap();
        assert_eq!(row.generation, r.record.generation);
        assert!(row.manifest.originals == r.record.manifest.originals);
        let read = sessions
            .read(
                &r.partition,
                &r.name,
                row.generation,
                &row.manifest.originals[0],
                None,
            )
            .await
            .unwrap();
        assert_eq!(&*read.bytes.0, &[0, 255, 42]);
    }
}

#[tokio::test]
async fn expiry_uses_exact_instants_and_preserves_shared_objects_until_last_unlink() {
    for external in [false, true] {
        let tmp = tempfile::tempdir().unwrap();
        let db = open(&tmp).await;
        let s = db.images.as_ref().unwrap();
        let ext = Arc::new(Objects {
            id: Uuid::new_v4(),
            values: Default::default(),
            fail: AtomicBool::new(false),
            reads: Default::default(),
            pause_after_put: None,
        });
        let store = external.then(|| ext.clone() as Arc<dyn AttachmentStore>);
        let mut r = request(s, external.then_some(ext.id));
        let p = r.partition.child("worker", "a");
        r.partition = p.clone();
        let scope = json(&p).unwrap();
        r.record.metadata.ttl_seconds = Some(60);
        for (name, time) in [
            ("equal", "2026-12-25T21:00:00+09:00"),
            ("future", "2026-12-25T12:00:00.000000001Z"),
            ("invalid", "unknown"),
        ] {
            r.name = name.into();
            r.attempt = Uuid::new_v4();
            r.record.generation.instance = Uuid::new_v4();
            assert_eq!(
                s.commit(&r, store.clone()).await.unwrap(),
                Outcome::Committed(r.record.generation)
            );
            r.originals.clear();
            sqlx::query("UPDATE img1_sessions SET body=json_set(body,'$.metadata.last_active',?) WHERE name=?")
                .bind(time).bind(name).execute(&db.pool).await.unwrap();
        }
        let now = "2026-12-25T12:01:00Z".parse().unwrap();
        let mut tx = db.pool.begin_with("BEGIN IMMEDIATE").await.unwrap();
        assert_eq!(
            s.expire_sessions(&mut tx, &p, &scope, now).await.unwrap(),
            1
        );
        tx.commit().await.unwrap();
        assert!(s.load(&p, "equal").await.unwrap().is_none());
        assert!(s.load(&p, "invalid").await.is_err());
        let future = s.load(&p, "future").await.unwrap().unwrap();
        let original = &future.manifest.originals[0];
        assert!(
            s.read(&p, "future", future.generation, original, store.clone())
                .await
                .is_ok()
        );
        sqlx::query("UPDATE img1_sessions SET body=json_set(body,'$.metadata.last_active',?) WHERE name='invalid'")
            .bind(Utc::now().to_rfc3339()).execute(&db.pool).await.unwrap();
        s.delete(&p, "invalid", r.record.generation).await.unwrap();
        if external {
            ext.fail.store(true, Ordering::Release);
            assert!(
                s.delete_external_child(&p, "future", future.generation, ext.clone())
                    .await
                    .is_err()
            );
            assert_eq!(ext.values.lock().unwrap().len(), 1);
            ext.fail.store(false, Ordering::Release);
            assert!(
                !s.delete_external_child(&p, "future", future.generation, ext.clone())
                    .await
                    .unwrap()
            );
            assert!(ext.values.lock().unwrap().is_empty());
        } else {
            s.delete(&p, "future", future.generation).await.unwrap();
        }
        assert_eq!(
            sqlx::query_scalar::<_, i64>("SELECT COUNT(*) FROM img1_objects")
                .fetch_one(&db.pool)
                .await
                .unwrap(),
            0
        );
    }
}

#[tokio::test]
async fn expiry_child_receipt_survives_external_failure_and_reopen() {
    let tmp = tempfile::tempdir().unwrap();
    let db = open(&tmp).await;
    let sessions = db.images.as_ref().unwrap();
    let ext = Arc::new(Objects {
        id: Uuid::new_v4(),
        values: Default::default(),
        fail: AtomicBool::new(false),
        reads: Default::default(),
        pause_after_put: None,
    });
    let mut r = request(sessions, Some(ext.id));
    r.partition = r.partition.child("worker", "a");
    r.record.metadata.ttl_seconds = Some(1);
    r.record.metadata.last_active -= chrono::Duration::minutes(1);
    let g = r.record.generation;
    assert_eq!(
        sessions.commit(&r, Some(ext.clone())).await.unwrap(),
        Outcome::Committed(g)
    );
    ext.fail.store(true, Ordering::Release);
    assert!(
        sessions
            .cleanup(&r.partition, Some(ext.clone()))
            .await
            .is_err()
    );
    assert!(
        sessions
            .load(&r.partition, &r.name)
            .await
            .unwrap()
            .is_none()
    );
    assert_eq!(ext.values.lock().unwrap().len(), 1);
    db.close().await;
    let db = open(&tmp).await;
    let sessions = db.images.as_ref().unwrap();
    assert!(
        sessions
            .was_unlinked(&r.partition, &r.name, g)
            .await
            .unwrap()
    );
    assert!(
        !sessions
            .was_unlinked(&r.partition, &r.name, Generation { revision: 2, ..g })
            .await
            .unwrap()
    );
    ext.fail.store(false, Ordering::Release);
    assert_eq!(
        sessions
            .cleanup(&r.partition, Some(ext.clone()))
            .await
            .unwrap(),
        0
    );
    assert!(ext.values.lock().unwrap().is_empty());
}

#[tokio::test]
async fn child_unlink_receipt_requires_exact_scope_name_generation_and_commit() {
    let tmp = tempfile::tempdir().unwrap();
    let db = open(&tmp).await;
    let sessions = db.images.as_ref().unwrap();
    let mut r = request(sessions, None);
    r.partition = r.partition.child("worker", "a");
    let p = &r.partition;
    let g = r.record.generation;
    assert_eq!(
        sessions.commit(&r, None).await.unwrap(),
        Outcome::Committed(g)
    );
    sqlx::query("CREATE TRIGGER reject_receipt BEFORE INSERT ON img1_unlinks BEGIN SELECT RAISE(ABORT,'reject'); END").execute(&db.pool).await.unwrap();
    assert!(sessions.delete(p, &r.name, g).await.is_err());
    assert!(sessions.load(p, &r.name).await.unwrap().is_some());
    assert!(!sessions.was_unlinked(p, &r.name, g).await.unwrap());
    sqlx::query("DROP TRIGGER reject_receipt")
        .execute(&db.pool)
        .await
        .unwrap();
    sessions.delete(p, &r.name, g).await.unwrap();
    let reopened = open(&tmp).await;
    let sessions = reopened.images.as_ref().unwrap();
    assert!(sessions.was_unlinked(p, &r.name, g).await.unwrap());
    assert!(!sessions.was_unlinked(p, "other", g).await.unwrap());
    assert!(
        !sessions
            .was_unlinked(
                &Partition {
                    owner: "bob".into(),
                    ..p.clone()
                },
                &r.name,
                g
            )
            .await
            .unwrap()
    );
    assert!(
        !sessions
            .was_unlinked(p, &r.name, Generation { revision: 2, ..g })
            .await
            .unwrap()
    );
    assert!(
        !sessions
            .was_unlinked(
                p,
                &r.name,
                Generation {
                    instance: Uuid::new_v4(),
                    ..g
                }
            )
            .await
            .unwrap()
    );
    let mut fresh = request(sessions, None);
    fresh.partition = p.clone();
    assert_eq!(
        sessions.commit(&fresh, None).await.unwrap(),
        Outcome::Committed(fresh.record.generation)
    );
    assert!(!sessions.was_unlinked(p, &r.name, g).await.unwrap());
}

#[tokio::test]
async fn local_text_deletion_rejects_replacement_or_competing_version() {
    let tmp = tempfile::tempdir().unwrap();
    let db = open(&tmp).await;
    let sessions = db.images.as_ref().unwrap();
    let request = request(sessions, None);
    let p = &request.partition;
    let first = &request.record.snapshot;
    let keys = Default::default();
    db.save("review", first).await.unwrap();
    let mut replacement = first.clone();
    replacement.context.insert("changed".into(), true.into());
    db.save("review", &replacement).await.unwrap();
    assert!(
        sessions
            .delete_local_text(p, "review", first, &keys)
            .await
            .is_err()
    );
    assert_eq!(
        db.load("review").await.unwrap().unwrap().context,
        replacement.context
    );
    db.delete("review").await.unwrap();
    assert!(matches!(
        sessions.commit(&request, None).await.unwrap(),
        Outcome::Committed(_)
    ));
    db.save("review", first).await.unwrap();
    assert!(
        sessions
            .delete_local_text(p, "review", first, &keys)
            .await
            .is_err()
    );
    assert!(db.load("review").await.unwrap().is_some());
    assert!(
        sessions
            .delete(p, "review", request.record.generation)
            .await
            .is_err()
    );
    assert!(sessions.load(p, "review").await.unwrap().is_some());
}

fn assert_busy<T: std::fmt::Debug>(result: Result<T>) {
    let err = result.unwrap_err();
    assert!(
        matches!(&err, AgentError::Persistence(message) if message == "image session busy; retry after active use"),
        "{err}"
    );
}

#[test]
fn lock_io_error_is_not_contention_and_does_not_disclose_paths() {
    let io = std::io::Error::new(std::io::ErrorKind::PermissionDenied, "private-sentinel");
    let err = pin_error(TryLockError::Error(io)).to_string();
    assert!(err.contains("PermissionDenied"));
    assert!(!err.contains("busy") && !err.contains("private-sentinel"));
}

// Model the descriptor a concurrently spawned process can retain until exec, without timing a fork.
#[cfg(target_os = "linux")]
#[tokio::test]
async fn duplicate_descriptor_does_not_extend_image_pin() {
    let tmp = tempfile::tempdir().unwrap();
    let db = open(&tmp).await;
    let s = db.images.as_ref().unwrap();
    let current = request(s, None);
    let generation = current.record.generation;
    assert_eq!(
        s.commit(&current, None).await.unwrap(),
        Outcome::Committed(generation)
    );
    let mut stale = request(s, None);
    stale.expected = Some(stale.record.generation);
    stale.record.generation.revision += 1;

    for write in [true, false] {
        let pin = s.pin(write).unwrap();
        let duplicate = pin.file.try_clone().unwrap();
        assert_busy(s.commit(&stale, None).await);
        assert_eq!(s.resolve(&current).await.unwrap(), Outcome::Unknown);
        drop(pin);
        assert_eq!(s.commit(&stale, None).await.unwrap(), Outcome::Conflict);
        assert_eq!(
            s.resolve(&current).await.unwrap(),
            Outcome::Committed(generation)
        );
        drop(duplicate);
    }
}

#[tokio::test]
async fn conditional_commit_is_atomic_and_receipts_survive_replacement() {
    let tmp = tempfile::tempdir().unwrap();
    let db = open(&tmp).await;
    let s = db.images.as_ref().unwrap();
    let a = request(s, None);
    let g = a.record.generation;
    assert_eq!(s.commit(&a, None).await.unwrap(), Outcome::Committed(g));
    for (ddl, drop_trigger) in [
        (
            "CREATE TRIGGER fail_object BEFORE INSERT ON img1_objects BEGIN SELECT RAISE(ABORT,'object'); END",
            "DROP TRIGGER fail_object",
        ),
        (
            "CREATE TRIGGER fail_session BEFORE INSERT ON img1_sessions BEGIN SELECT RAISE(ABORT,'session'); END",
            "DROP TRIGGER fail_session",
        ),
        (
            "CREATE TRIGGER fail_link BEFORE INSERT ON img1_links BEGIN SELECT RAISE(ABORT,'link'); END",
            "DROP TRIGGER fail_link",
        ),
    ] {
        sqlx::raw_sql(ddl).execute(&db.pool).await.unwrap();
        let mut b = request(s, None);
        b.expected = Some(g);
        b.record.generation = Generation { revision: 2, ..g };
        assert!(s.commit(&b, None).await.is_err());
        assert_eq!(s.resolve(&b).await.unwrap(), Outcome::NotCommitted);
        assert_eq!(
            s.load(&a.partition, &a.name)
                .await
                .unwrap()
                .unwrap()
                .generation,
            g
        );
        assert_eq!(
            sqlx::query_scalar::<_, i64>("SELECT COUNT(*) FROM img1_objects")
                .fetch_one(&db.pool)
                .await
                .unwrap(),
            1
        );
        sqlx::raw_sql(drop_trigger).execute(&db.pool).await.unwrap();
    }
    let mut b = request(s, None);
    b.expected = Some(g);
    b.record.generation = Generation { revision: 2, ..g };
    let mut other = b.clone();
    other.attempt = Uuid::new_v4();
    let (first, second) = tokio::join!(s.commit(&b, None), s.commit(&other, None));
    let (winner, loser, rejected) = match (first, second) {
        (Ok(Outcome::Committed(gen_id)), rejected) if gen_id == b.record.generation => {
            (&b, &other, rejected)
        }
        (rejected, Ok(Outcome::Committed(gen_id))) if gen_id == other.record.generation => {
            (&other, &b, rejected)
        }
        outcomes => panic!("no successful conditional write: {outcomes:?}"),
    };
    // A serialized loser sees the new generation; an overlapping one cannot acquire the pin.
    if !matches!(rejected, Ok(Outcome::Conflict)) {
        assert_busy(rejected);
    }
    assert_eq!(
        s.resolve(winner).await.unwrap(),
        Outcome::Committed(winner.record.generation)
    );
    assert_eq!(s.resolve(loser).await.unwrap(), Outcome::NotCommitted);
    assert_eq!(s.resolve(&a).await.unwrap(), Outcome::Committed(g));
    let mut wrong = a.clone();
    wrong.name = "other".into();
    assert_eq!(s.commit(&wrong, None).await.unwrap(), Outcome::Conflict);
    s.delete(&a.partition, &a.name, b.record.generation)
        .await
        .unwrap();
    let mut resurrection = request(s, None);
    resurrection.record.generation = g;
    assert_eq!(
        s.commit(&resurrection, None).await.unwrap(),
        Outcome::Conflict
    );
    let c = request(s, None);
    assert_eq!(
        s.commit(&c, None).await.unwrap(),
        Outcome::Committed(c.record.generation)
    );
    assert!(matches!(s.delete(&a.partition, &a.name, g).await,
        Err(AgentError::Persistence(message)) if message == "image session generation conflict"));
    let mut stale = b.clone();
    stale.attempt = Uuid::new_v4();
    assert_eq!(s.commit(&stale, None).await.unwrap(), Outcome::Conflict);
    assert_eq!(s.resolve(&stale).await.unwrap(), Outcome::NotCommitted);
    assert_eq!(
        s.resolve(winner).await.unwrap(),
        Outcome::Committed(winner.record.generation)
    );
    let actual = s.load(&c.partition, &c.name).await.unwrap().unwrap();
    assert_eq!(actual.generation, c.record.generation);
    assert!(actual.manifest.originals == c.record.manifest.originals);
    db.delete_actor_data("a", "person").await.unwrap();
    assert!(s.load(&a.partition, &a.name).await.unwrap().is_none());
}
struct CrashAfterWrite(crate::FileAttachmentStore);
#[async_trait]
impl AttachmentStore for CrashAfterWrite {
    fn binding(&self) -> Uuid {
        self.0.binding()
    }
    async fn put(&self, p: &Partition, v: Uuid, b: OriginalBytes) -> Result<()> {
        self.0.put(p, v, b).await?;
        std::process::exit(73)
    }
    async fn get(&self, _: &Partition, _: Uuid, _: usize) -> Result<OriginalBytes> {
        panic!("unexpected read")
    }
    async fn remove(&self, _: &Partition, _: Uuid) -> Result<()> {
        panic!("unexpected cleanup")
    }
}
#[tokio::test]
async fn external_crash_after_file_sync_recovers_only_unlinked_version() {
    const KEY: &str = "AI_AGENTS_IMAGE_CRASH_FIXTURE";
    if let Some(path) = std::env::var_os(KEY) {
        let dir = std::path::PathBuf::from(path);
        let db = SqliteStorage::new(dir.join("test.db").to_str().unwrap())
            .await
            .unwrap();
        let s = db.images.as_ref().unwrap();
        let f = Arc::new(CrashAfterWrite(
            crate::FileAttachmentStore::open(dir.join("media")).unwrap(),
        ));
        let r = request(s, Some(f.binding()));
        let _ = s.commit(&r, Some(f)).await;
        panic!("did not reach crash point")
    }
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("media");
    std::fs::create_dir(&root).unwrap();
    let result = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "image_sessions::tests::external_crash_after_file_sync_recovers_only_unlinked_version",
        ])
        .env(KEY, tmp.path())
        .status()
        .unwrap();
    assert_eq!(result.code(), Some(73));
    let db = open(&tmp).await;
    let s = db.images.as_ref().unwrap();
    let f = Arc::new(crate::FileAttachmentStore::open(&root).unwrap());
    let r = request(s, Some(f.binding()));
    assert_eq!(std::fs::read_dir(&root).unwrap().count(), 2);
    assert!(s.load(&r.partition, &r.name).await.unwrap().is_none());
    s.cleanup(&r.partition, Some(f)).await.unwrap();
    assert_eq!(std::fs::read_dir(&root).unwrap().count(), 1);
}

struct Objects {
    id: Uuid,
    values: Mutex<HashMap<Uuid, OriginalBytes>>,
    fail: AtomicBool,
    reads: std::sync::atomic::AtomicUsize,
    pause_after_put: Option<tokio::sync::Notify>,
}
#[async_trait]
impl AttachmentStore for Objects {
    fn binding(&self) -> Uuid {
        self.id
    }
    async fn put(&self, _: &Partition, v: Uuid, b: OriginalBytes) -> Result<()> {
        self.values.lock().unwrap().insert(v, b);
        if let Some(entered) = &self.pause_after_put {
            entered.notify_one();
            std::future::pending::<()>().await;
        }
        if self.fail.load(Ordering::Acquire) {
            return Err(error(()));
        }
        Ok(())
    }
    async fn get(&self, _: &Partition, v: Uuid, limit: usize) -> Result<OriginalBytes> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.values
            .lock()
            .unwrap()
            .get(&v)
            .filter(|v| v.0.len() <= limit)
            .cloned()
            .ok_or_else(|| error(()))
    }
    async fn remove(&self, _: &Partition, v: Uuid) -> Result<()> {
        if self.fail.load(Ordering::Acquire) {
            return Err(error(()));
        }
        self.values.lock().unwrap().remove(&v);
        Ok(())
    }
}
// The external write is outside a SQL transaction. A second process must still see a live writer.
#[tokio::test]
async fn external_prepare_excludes_cleanup_until_cancelled() {
    const KEY: &str = "AI_AGENTS_IMAGE_PIN_PROBE";
    if let Some(path) = std::env::var_os(KEY) {
        // The probe must never create or mutate a database, even if the fixture variable is set by hand.
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .unwrap();
        assert!(matches!(
            file.try_lock_shared(),
            Err(TryLockError::WouldBlock)
        ));
        assert!(matches!(file.try_lock(), Err(TryLockError::WouldBlock)));
        println!("active image writer excluded readers and writers");
        return;
    }

    let tmp = tempfile::tempdir().unwrap();
    let db = open(&tmp).await;
    let s = db.images.as_ref().unwrap();
    let store = Arc::new(Objects {
        id: Uuid::new_v4(),
        values: Default::default(),
        fail: AtomicBool::new(false),
        reads: Default::default(),
        pause_after_put: Some(tokio::sync::Notify::new()),
    });
    let request = request(s, Some(store.id));
    let mut write = s.commit(&request, Some(store.clone()));
    tokio::select! {
        result = &mut write => panic!("commit returned before cancellation: {result:?}"),
        _ = store.pause_after_put.as_ref().unwrap().notified() => {}
    }
    assert_eq!(s.resolve(&request).await.unwrap(), Outcome::Unknown);
    assert_busy(s.cleanup(&request.partition, Some(store.clone())).await);
    let probe = tokio::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "image_sessions::tests::external_prepare_excludes_cleanup_until_cancelled",
            "--nocapture",
        ])
        .env(KEY, &s.lock)
        .kill_on_drop(true)
        .output();
    let output = tokio::time::timeout(std::time::Duration::from_secs(30), probe)
        .await
        .unwrap()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    assert!(
        String::from_utf8_lossy(&output.stdout)
            .contains("active image writer excluded readers and writers")
    );

    drop(write);
    assert_eq!(s.resolve(&request).await.unwrap(), Outcome::NotCommitted);
    assert!(
        s.load(&request.partition, &request.name)
            .await
            .unwrap()
            .is_none()
    );
    assert_eq!(store.values.lock().unwrap().len(), 1);
    s.cleanup(&request.partition, Some(store.clone()))
        .await
        .unwrap();
    assert!(store.values.lock().unwrap().is_empty());
}

#[tokio::test]
async fn pathless_store_recovers_intent_and_defers_collection_until_unpinned() {
    let tmp = tempfile::tempdir().unwrap();
    let db = open(&tmp).await;
    let s = db.images.as_ref().unwrap();
    let ext = Arc::new(Objects {
        id: Uuid::new_v4(),
        values: Default::default(),
        fail: AtomicBool::new(true),
        reads: Default::default(),
        pause_after_put: None,
    });
    let a = request(s, Some(ext.id));
    assert!(s.commit(&a, Some(ext.clone())).await.is_err());
    assert_eq!(s.resolve(&a).await.unwrap(), Outcome::NotCommitted);
    assert!(s.load(&a.partition, &a.name).await.unwrap().is_none());
    assert_eq!(ext.values.lock().unwrap().len(), 1);
    assert!(s.cleanup(&a.partition, Some(ext.clone())).await.is_err());
    db.close().await;
    let db = open(&tmp).await;
    let s = db.images.as_ref().unwrap();
    ext.fail.store(false, Ordering::Release);
    s.cleanup(&a.partition, Some(ext.clone())).await.unwrap();
    assert!(ext.values.lock().unwrap().is_empty());
    let b = request(s, Some(ext.id));
    let g = b.record.generation;
    assert_eq!(
        s.commit(&b, Some(ext.clone())).await.unwrap(),
        Outcome::Committed(g)
    );
    assert!(!db.supports(crate::StorageCapability::ActorDataDeletion));
    assert!(db.delete_actor_data("a", "person").await.is_err());
    let reopened = open(&tmp).await;
    let other = reopened.images.as_ref().unwrap();
    let r = other.load(&b.partition, &b.name).await.unwrap().unwrap();
    assert_eq!(ext.reads.load(Ordering::Relaxed), 0);
    let pin = other
        .read(
            &b.partition,
            &b.name,
            g,
            &r.manifest.originals[0],
            Some(ext.clone()),
        )
        .await
        .unwrap();
    assert_eq!(&*pin.bytes.0, &[0, 255, 42]);
    let retained = pin.pin.clone();
    assert_busy(s.delete(&b.partition, &b.name, g).await);
    drop(pin);
    assert_busy(s.delete(&b.partition, &b.name, g).await);
    assert_busy(s.cleanup(&b.partition, Some(ext.clone())).await);
    drop(retained);
    s.delete(&b.partition, &b.name, g).await.unwrap();
    s.cleanup(&b.partition, Some(ext.clone())).await.unwrap();
    assert!(ext.values.lock().unwrap().is_empty());
}
