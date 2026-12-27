//! SQLite storage backend for agent persistence

use std::str::FromStr;

#[cfg(test)]
#[path = "sqlite_cancel_tests.rs"]
mod cancellation_tests;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::{AgentError, AgentSnapshot, AgentStorage, Result};
use ai_agents_core::traits::storage::{ChildSessionMutation, StorageCapability};
use ai_agents_core::{
    FactCategory, FactFilter, KeyFact, SessionFilter, SessionMetadata, SessionSummary,
};

// Legacy zero and unrepresentable deadlines are not permission to discard a saved session.
pub(super) fn session_expired(
    start: DateTime<Utc>,
    seconds: Option<u64>,
    now: DateTime<Utc>,
) -> bool {
    seconds
        .filter(|v| *v > 0)
        .and_then(|v| i64::try_from(v).ok())
        .and_then(chrono::Duration::try_seconds)
        .and_then(|ttl| start.checked_add_signed(ttl))
        .is_some_and(|end| end <= now)
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SqliteMetadata {
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub user_id: Option<String>,
    #[serde(default)]
    pub custom: std::collections::HashMap<String, serde_json::Value>,
    #[serde(default)]
    pub priority: Option<i32>,
    #[serde(default)]
    pub expires_at: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionInfo {
    pub session_id: String,
    pub agent_id: String,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    pub message_count: usize,
    pub current_state: Option<String>,
    #[serde(default)]
    pub metadata: SqliteMetadata,
}

type SessionInfoRow = (
    String,
    String,
    String,
    String,
    i64,
    Option<String>,
    Option<String>,
);

#[derive(Debug, Clone, Default)]
pub struct SessionQuery {
    pub agent_id: Option<String>,
    pub state: Option<String>,
    pub tag: Option<String>,
    pub user_id: Option<String>,
    pub created_after: Option<DateTime<Utc>>,
    pub created_before: Option<DateTime<Utc>>,
    pub updated_after: Option<DateTime<Utc>>,
    pub limit: Option<u32>,
    pub offset: Option<u32>,
    pub order_by: SessionOrderBy,
}

#[derive(Debug, Clone, Default)]
pub enum SessionOrderBy {
    #[default]
    UpdatedAtDesc,
    UpdatedAtAsc,
    CreatedAtDesc,
    CreatedAtAsc,
    MessageCountDesc,
}

#[cfg(feature = "sqlite")]
pub struct SqliteStorage {
    pub(super) pool: sqlx::SqlitePool,
    durable_task_runs: bool,
    pub(super) images: Option<std::sync::Arc<crate::image_sessions::SqliteImages>>,
}

#[cfg(feature = "sqlite")]
impl SqliteStorage {
    async fn write_snapshot(
        conn: &mut sqlx::SqliteConnection,
        session_id: &str,
        snapshot: &AgentSnapshot,
    ) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        let data =
            serde_json::to_string(snapshot).map_err(|e| AgentError::Persistence(e.to_string()))?;
        let message_count = snapshot.memory.messages.len() as i64;
        let current_state = snapshot
            .state_machine
            .as_ref()
            .map(|state| state.current_state.clone());
        sqlx::query(
            r#"
            INSERT INTO sessions (session_id, agent_id, created_at, updated_at, message_count, current_state, data)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                agent_id = excluded.agent_id,
                updated_at = excluded.updated_at,
                message_count = excluded.message_count,
                current_state = excluded.current_state,
                data = excluded.data
            "#,
        )
        .bind(session_id)
        .bind(&snapshot.agent_id)
        .bind(&now)
        .bind(&now)
        .bind(message_count)
        .bind(&current_state)
        .bind(&data)
        .execute(conn)
        .await
        .map_err(|e| AgentError::Persistence(e.to_string()))?;
        Ok(())
    }

    // RC.16's plain save serialized a default SqliteMetadata. This shape is not ownership evidence.
    // Both reads and retirement require the same independent host binding and reject extra fields or tags.
    async fn legacy_candidate(
        conn: &mut sqlx::SqliteConnection,
        id: &str,
    ) -> Result<Option<AgentSnapshot>> {
        let row: Option<(String, String, Option<String>, bool)> = sqlx::query_as(
            "SELECT agent_id, data, metadata, EXISTS(SELECT 1 FROM session_tags WHERE session_id=?) FROM sessions WHERE session_id=?"
        ).bind(id).bind(id).fetch_optional(conn).await.map_err(|e| AgentError::Persistence(e.to_string()))?;
        let Some((owner, raw, metadata, tagged)) = row else {
            return Ok(None);
        };
        let snapshot: AgentSnapshot = serde_json::from_str(&raw)?;
        let empty = serde_json::to_string(&SqliteMetadata::default())?;
        if tagged
            || snapshot.agent_id != owner
            || !crate::legacy_matches(&raw, &snapshot)?
            || metadata.is_some_and(|value| value != empty)
        {
            return Err(AgentError::Persistence(
                "legacy child ownership or data changed; original retained".into(),
            ));
        }
        Ok(Some(snapshot))
    }

    /// Opens the actual database and distinguishes file-backed durable commits from process-local SQLite databases.
    pub async fn new(path: &str) -> Result<Self> {
        let pool = Self::connect(path).await?;
        let databases: Vec<(i64, String, String)> = sqlx::query_as("PRAGMA database_list")
            .fetch_all(&pool)
            .await
            .map_err(|error| AgentError::Persistence(error.to_string()))?;
        let synchronous: i64 = sqlx::query_scalar("PRAGMA synchronous")
            .fetch_one(&pool)
            .await
            .map_err(|error| AgentError::Persistence(error.to_string()))?;
        // SQLite FULL (2) or EXTRA (3) acknowledges synchronized file commits; an in-memory database has no main filename.
        let durable_task_runs = databases
            .iter()
            .any(|(_, name, file)| name == "main" && !file.is_empty())
            && matches!(synchronous, 2 | 3);
        let mut storage = Self {
            pool,
            durable_task_runs,
            images: None,
        };
        storage.run_migrations().await?;
        if durable_task_runs
            && let Some((_, _, path)) = databases.iter().find(|(_, name, _)| name == "main")
        {
            storage.images = Some(std::sync::Arc::new(
                crate::image_sessions::SqliteImages::open(storage.pool.clone(), path).await?,
            ));
        }
        Ok(storage)
    }

    pub async fn in_memory() -> Result<Self> {
        Self::new(":memory:").await
    }

    /// Closes the SQLite pool and waits for all connections to release their file handles.
    pub async fn close(&self) {
        self.pool.close().await;
    }

    /// Returns connections only after cancelled custom transaction initialization has relinquished its write lock.
    async fn connect(path: &str) -> Result<sqlx::SqlitePool> {
        // Ensure parent directories exist -- SQLite's create_if_missing only creates the file.
        if path != ":memory:"
            && let Some(parent) = std::path::Path::new(path).parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| {
                AgentError::Persistence(format!(
                    "failed to create directory {}: {}",
                    parent.display(),
                    e
                ))
            })?;
        }

        let options = sqlx::sqlite::SqliteConnectOptions::from_str(path)
            .map_err(|e| AgentError::Persistence(e.to_string()))?
            .create_if_missing(true)
            .journal_mode(sqlx::sqlite::SqliteJournalMode::Wal)
            .synchronous(sqlx::sqlite::SqliteSynchronous::Full);

        sqlx::sqlite::SqlitePoolOptions::new()
            .after_release(|connection, _| {
                Box::pin(Self::rollback_cancelled_initialization(connection))
            })
            .connect_with(options)
            .await
            .map_err(|e| AgentError::Persistence(e.to_string()))
    }

    // SQLx custom BEGIN may be acknowledged before its Transaction guard exists; cancellation must not leak that writer into the pool.
    // Backend rollback repairs only the connection, never invocation receipts, effect certainty or retained task ownership.
    async fn rollback_cancelled_initialization(
        connection: &mut sqlx::SqliteConnection,
    ) -> std::result::Result<bool, sqlx::Error> {
        use sqlx::sqlite::SqliteTransactionManager;
        use sqlx_core::transaction::TransactionManager;
        while SqliteTransactionManager::get_transaction_depth(connection) > 0 {
            SqliteTransactionManager::rollback(connection).await?;
        }
        Ok(true)
    }

    async fn run_migrations(&self) -> Result<()> {
        super::sqlite_tasks::migrate(&self.pool).await?;
        sqlx::query(
            r#"
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                agent_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                message_count INTEGER NOT NULL DEFAULT 0,
                current_state TEXT,
                data TEXT NOT NULL,
                metadata TEXT
            )
            "#,
        )
        .execute(&self.pool)
        .await
        .map_err(|e| AgentError::Persistence(e.to_string()))?;

        sqlx::query(
            r#"
            CREATE INDEX IF NOT EXISTS idx_sessions_agent_id ON sessions(agent_id)
            "#,
        )
        .execute(&self.pool)
        .await
        .map_err(|e| AgentError::Persistence(e.to_string()))?;

        sqlx::query(
            r#"
            CREATE INDEX IF NOT EXISTS idx_sessions_updated_at ON sessions(updated_at)
            "#,
        )
        .execute(&self.pool)
        .await
        .map_err(|e| AgentError::Persistence(e.to_string()))?;

        sqlx::query(
            r#"
            CREATE TABLE IF NOT EXISTS session_tags (
                session_id TEXT NOT NULL,
                tag TEXT NOT NULL,
                PRIMARY KEY (session_id, tag),
                FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
            )
            "#,
        )
        .execute(&self.pool)
        .await
        .map_err(|e| AgentError::Persistence(e.to_string()))?;

        // Private maintenance data is session-owned, never copied to the listing metadata.
        // A legacy writer replacing the snapshot must not leave the previous generation attached.
        for ddl in [
            "CREATE TABLE IF NOT EXISTS session_inputs (
                session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                seq INTEGER NOT NULL, agent TEXT NOT NULL, actor TEXT NOT NULL, input_id TEXT NOT NULL,
                data TEXT NOT NULL, facts INTEGER NOT NULL, relationship INTEGER NOT NULL,
                PRIMARY KEY(session_id,seq))",
            "CREATE INDEX IF NOT EXISTS session_inputs_owner ON session_inputs(agent,actor,input_id)",
            "CREATE TRIGGER IF NOT EXISTS clear_session_inputs AFTER UPDATE OF data ON sessions
                BEGIN DELETE FROM session_inputs WHERE session_id=OLD.session_id; END",
            "CREATE TRIGGER IF NOT EXISTS erase_session_inputs AFTER DELETE ON sessions
                BEGIN DELETE FROM session_inputs WHERE session_id=OLD.session_id; END",
        ] {
            sqlx::query(ddl).execute(&self.pool).await.map_err(|e| AgentError::Persistence(e.to_string()))?;
        }

        // actor_facts table for cross-session fact persistence.
        sqlx::query(
            r#"
            CREATE TABLE IF NOT EXISTS actor_facts (
                id TEXT NOT NULL,
                agent_id TEXT NOT NULL,
                actor_id TEXT NOT NULL,
                category TEXT NOT NULL,
                content TEXT NOT NULL,
                confidence REAL NOT NULL,
                salience REAL NOT NULL DEFAULT 1.0,
                extracted_at TEXT NOT NULL,
                last_accessed TEXT,
                source_message_id TEXT,
                source_language TEXT,
                PRIMARY KEY (agent_id, actor_id, id)
            )
            "#,
        )
        .execute(&self.pool)
        .await
        .map_err(|e| AgentError::Persistence(e.to_string()))?;

        // Membership is opt-in at first insertion. Opening an older database never enrolls existing facts.
        sqlx::query("CREATE TABLE IF NOT EXISTS managed_fact_expiry (
            agent_id TEXT NOT NULL, actor_id TEXT NOT NULL, id TEXT NOT NULL,
            PRIMARY KEY(agent_id, actor_id, id),
            FOREIGN KEY(agent_id, actor_id, id) REFERENCES actor_facts(agent_id, actor_id, id) ON DELETE CASCADE
        )").execute(&self.pool).await.map_err(|e| AgentError::Persistence(e.to_string()))?;

        sqlx::query(
            r#"
            CREATE INDEX IF NOT EXISTS idx_actor_facts_agent_actor
            ON actor_facts(agent_id, actor_id)
            "#,
        )
        .execute(&self.pool)
        .await
        .map_err(|e| AgentError::Persistence(e.to_string()))?;

        sqlx::query(
            r#"
            CREATE INDEX IF NOT EXISTS idx_actor_facts_category
            ON actor_facts(agent_id, actor_id, category)
            "#,
        )
        .execute(&self.pool)
        .await
        .map_err(|e| AgentError::Persistence(e.to_string()))?;

        sqlx::query(
            r#"
            CREATE TABLE IF NOT EXISTS actor_relationships (
                agent_id TEXT NOT NULL,
                actor_id TEXT NOT NULL,
                actor_name TEXT,
                dimensions_json TEXT NOT NULL,
                notable_events_json TEXT NOT NULL,
                interaction_count INTEGER NOT NULL,
                first_interaction TEXT NOT NULL,
                last_interaction TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                PRIMARY KEY (agent_id, actor_id)
            )
            "#,
        )
        .execute(&self.pool)
        .await
        .map_err(|e| AgentError::Persistence(e.to_string()))?;

        sqlx::query(
            r#"
            CREATE INDEX IF NOT EXISTS idx_actor_relationships_last_interaction
            ON actor_relationships(agent_id, last_interaction)
            "#,
        )
        .execute(&self.pool)
        .await
        .map_err(|e| AgentError::Persistence(e.to_string()))?;

        Ok(())
    }

    fn extract_session_info(
        session_id: String,
        agent_id: String,
        created_at: String,
        updated_at: String,
        message_count: i64,
        current_state: Option<String>,
        metadata_json: Option<String>,
    ) -> SessionInfo {
        let metadata: SqliteMetadata = metadata_json
            .and_then(|m| serde_json::from_str(&m).ok())
            .unwrap_or_default();

        SessionInfo {
            session_id,
            agent_id,
            created_at: DateTime::parse_from_rfc3339(&created_at)
                .map(|dt| dt.with_timezone(&Utc))
                .unwrap_or_else(|_| Utc::now()),
            updated_at: DateTime::parse_from_rfc3339(&updated_at)
                .map(|dt| dt.with_timezone(&Utc))
                .unwrap_or_else(|_| Utc::now()),
            message_count: message_count as usize,
            current_state,
            metadata,
        }
    }

    pub async fn save_with_metadata(
        &self,
        session_id: &str,
        snapshot: &AgentSnapshot,
        metadata: &SqliteMetadata,
    ) -> Result<()> {
        self.save_record_with_metadata(session_id, snapshot, metadata, &metadata.tags)
            .await
    }

    async fn save_record_with_metadata<M: Serialize>(
        &self,
        session_id: &str,
        snapshot: &AgentSnapshot,
        metadata: &M,
        tags: &[String],
    ) -> Result<()> {
        let mut transaction = self
            .pool
            .begin()
            .await
            .map_err(|e| AgentError::Persistence(e.to_string()))?;

        Self::write_record(&mut transaction, session_id, snapshot, metadata, tags).await?;
        transaction
            .commit()
            .await
            .map_err(|e| AgentError::Persistence(e.to_string()))
    }

    async fn write_record<M: Serialize>(
        transaction: &mut sqlx::SqliteConnection,
        session_id: &str,
        snapshot: &AgentSnapshot,
        metadata: &M,
        tags: &[String],
    ) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        let data =
            serde_json::to_string(snapshot).map_err(|e| AgentError::Persistence(e.to_string()))?;
        let metadata_json =
            serde_json::to_string(metadata).map_err(|e| AgentError::Persistence(e.to_string()))?;
        let message_count = snapshot.memory.messages.len() as i64;
        let current_state = snapshot
            .state_machine
            .as_ref()
            .map(|state| state.current_state.clone());
        let saved = sqlx::query(
            r#"
            INSERT INTO sessions (session_id, agent_id, created_at, updated_at, message_count, current_state, data, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                agent_id = excluded.agent_id,
                updated_at = excluded.updated_at,
                message_count = excluded.message_count,
                current_state = excluded.current_state,
                data = excluded.data,
                metadata = excluded.metadata
            WHERE sessions.agent_id = excluded.agent_id
              AND json_extract(sessions.metadata, '$.actor_id') IS json_extract(excluded.metadata, '$.actor_id')
            "#,
        )
        .bind(session_id)
        .bind(&snapshot.agent_id)
        .bind(&now)
        .bind(&now)
        .bind(message_count)
        .bind(&current_state)
        .bind(&data)
        .bind(&metadata_json)
        .execute(&mut *transaction)
        .await
        .map_err(|e| AgentError::Persistence(e.to_string()))?;

        if saved.rows_affected() != 1 {
            return Err(AgentError::Persistence(
                "session belongs to another agent or actor".into(),
            ));
        }

        sqlx::query("DELETE FROM session_tags WHERE session_id = ?")
            .bind(session_id)
            .execute(&mut *transaction)
            .await
            .map_err(|e| AgentError::Persistence(e.to_string()))?;
        for tag in tags {
            sqlx::query("INSERT INTO session_tags (session_id, tag) VALUES (?, ?)")
                .bind(session_id)
                .bind(tag)
                .execute(&mut *transaction)
                .await
                .map_err(|e| AgentError::Persistence(e.to_string()))?;
        }

        Ok(())
    }

    async fn write_metadata(
        transaction: &mut sqlx::SqliteConnection,
        session_id: &str,
        metadata: &SessionMetadata,
    ) -> Result<()> {
        let meta_json =
            serde_json::to_string(metadata).map_err(|e| AgentError::Persistence(e.to_string()))?;
        let update = sqlx::query("UPDATE sessions SET metadata = ? WHERE session_id = ?")
            .bind(&meta_json)
            .bind(session_id)
            .execute(&mut *transaction)
            .await
            .map_err(|e| AgentError::Persistence(e.to_string()))?;

        if update.rows_affected() == 0 {
            return Err(AgentError::Persistence(format!(
                "session not found: {session_id}"
            )));
        }

        sqlx::query("DELETE FROM session_tags WHERE session_id = ?")
            .bind(session_id)
            .execute(&mut *transaction)
            .await
            .map_err(|e| AgentError::Persistence(e.to_string()))?;

        for tag in &metadata.tags {
            sqlx::query("INSERT INTO session_tags (session_id, tag) VALUES (?, ?)")
                .bind(session_id)
                .bind(tag)
                .execute(&mut *transaction)
                .await
                .map_err(|e| AgentError::Persistence(e.to_string()))?;
        }

        Ok(())
    }

    // Preserve the original extraction timestamp on same-ID updates in both write paths.
    async fn upsert_fact(
        transaction: &mut sqlx::SqliteConnection,
        agent_id: &str,
        actor_id: &str,
        fact: &KeyFact,
    ) -> Result<()> {
        let category_str = fact.category.to_string();
        let extracted_at = fact.extracted_at.to_rfc3339();
        let last_accessed = fact.last_accessed.map(|dt| dt.to_rfc3339());

        sqlx::query(
            r#"
                INSERT INTO actor_facts
                    (id, agent_id, actor_id, category, content, confidence, salience,
                     extracted_at, last_accessed, source_message_id, source_language)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(agent_id, actor_id, id) DO UPDATE SET
                    category = excluded.category,
                    content = excluded.content,
                    confidence = excluded.confidence,
                    salience = excluded.salience,
                    last_accessed = excluded.last_accessed,
                    source_message_id = excluded.source_message_id,
                    source_language = excluded.source_language
                "#,
        )
        .bind(&fact.id)
        .bind(agent_id)
        .bind(actor_id)
        .bind(&category_str)
        .bind(&fact.content)
        .bind(fact.confidence)
        .bind(fact.salience)
        .bind(&extracted_at)
        .bind(&last_accessed)
        .bind(&fact.source_message_id)
        .bind(&fact.source_language)
        .execute(&mut *transaction)
        .await
        .map_err(|error| AgentError::Persistence(error.to_string()))?;
        Ok(())
    }

    // Compare exact RFC3339 instants without rounding future timestamps down to milliseconds.
    // Take the writer lock before selecting so an intervening replacement cannot be deleted.
    async fn cleanup_expired_before(
        &self,
        now: DateTime<Utc>,
        scope: Option<(&str, &str)>,
    ) -> Result<usize> {
        let mut tx = self
            .pool
            .begin_with("BEGIN IMMEDIATE")
            .await
            .map_err(|e| AgentError::Persistence(e.to_string()))?;
        let (agent, actor) = scope.unzip();
        let rows: Vec<(String, String, String)> = sqlx::query_as(
            "SELECT session_id, updated_at, metadata FROM sessions WHERE metadata IS NOT NULL
             AND (?1 IS NULL OR agent_id = ?1) AND CASE WHEN json_valid(metadata) THEN
             json_type(metadata, '$.ttl_seconds') = 'integer' AND (?2 IS NULL OR json_extract(metadata, '$.actor_id') = ?2) ELSE 0 END",
        )
        .bind(agent)
        .bind(actor)
        .fetch_all(&mut *tx)
        .await
        .map_err(|e| AgentError::Persistence(e.to_string()))?;
        let mut count = 0;
        for (id, timestamp, raw) in rows {
            let (Ok(start), Ok(meta)) = (
                timestamp.parse::<DateTime<Utc>>(),
                serde_json::from_str::<SessionMetadata>(&raw),
            ) else {
                continue;
            };
            if session_expired(start, meta.ttl_seconds, now) {
                count += sqlx::query("DELETE FROM sessions WHERE session_id=?")
                    .bind(id)
                    .execute(&mut *tx)
                    .await
                    .map_err(|e| AgentError::Persistence(e.to_string()))?
                    .rows_affected() as usize;
            }
        }
        tx.commit()
            .await
            .map_err(|e| AgentError::Persistence(e.to_string()))?;
        Ok(count)
    }

    pub async fn get_metadata(&self, session_id: &str) -> Result<Option<SqliteMetadata>> {
        let row: Option<(Option<String>,)> =
            sqlx::query_as("SELECT metadata FROM sessions WHERE session_id = ?")
                .bind(session_id)
                .fetch_optional(&self.pool)
                .await
                .map_err(|e| AgentError::Persistence(e.to_string()))?;

        match row {
            Some((Some(metadata_json),)) => {
                let metadata: SqliteMetadata = serde_json::from_str(&metadata_json)
                    .map_err(|e| AgentError::Persistence(e.to_string()))?;
                Ok(Some(metadata))
            }
            Some((None,)) => Ok(Some(SqliteMetadata::default())),
            None => Ok(None),
        }
    }

    pub async fn list_sessions_by_agent(&self, agent_id: &str) -> Result<Vec<SessionInfo>> {
        let rows: Vec<SessionInfoRow> = sqlx::query_as(
            r#"
            SELECT session_id, agent_id, created_at, updated_at, message_count, current_state, metadata
            FROM sessions
            WHERE agent_id = ?
            ORDER BY updated_at DESC
            "#,
        )
        .bind(agent_id)
        .fetch_all(&self.pool)
        .await
        .map_err(|e| AgentError::Persistence(e.to_string()))?;

        Ok(rows
            .into_iter()
            .map(
                |(
                    session_id,
                    agent_id,
                    created_at,
                    updated_at,
                    message_count,
                    current_state,
                    metadata,
                )| {
                    Self::extract_session_info(
                        session_id,
                        agent_id,
                        created_at,
                        updated_at,
                        message_count,
                        current_state,
                        metadata,
                    )
                },
            )
            .collect())
    }

    pub async fn search_sessions(&self, query: &SessionQuery) -> Result<Vec<SessionInfo>> {
        let mut sql = sqlx::QueryBuilder::<sqlx::Sqlite>::new(
            r#"
            SELECT DISTINCT s.session_id, s.agent_id, s.created_at, s.updated_at,
                   s.message_count, s.current_state, s.metadata
            FROM sessions s
            LEFT JOIN session_tags t ON s.session_id = t.session_id
            WHERE 1=1
            "#,
        );

        if let Some(value) = &query.agent_id {
            sql.push(" AND s.agent_id = ").push_bind(value);
        }
        if let Some(value) = &query.state {
            sql.push(" AND s.current_state = ").push_bind(value);
        }
        if let Some(value) = &query.tag {
            sql.push(" AND t.tag = ").push_bind(value);
        }
        if let Some(value) = &query.user_id {
            sql.push(" AND json_extract(s.metadata, '$.user_id') = ")
                .push_bind(value);
        }
        if let Some(value) = &query.created_after {
            sql.push(" AND s.created_at >= ")
                .push_bind(value.to_rfc3339());
        }
        if let Some(value) = &query.created_before {
            sql.push(" AND s.created_at <= ")
                .push_bind(value.to_rfc3339());
        }
        if let Some(value) = &query.updated_after {
            sql.push(" AND s.updated_at >= ")
                .push_bind(value.to_rfc3339());
        }
        sql.push(match query.order_by {
            SessionOrderBy::UpdatedAtDesc => " ORDER BY s.updated_at DESC",
            SessionOrderBy::UpdatedAtAsc => " ORDER BY s.updated_at ASC",
            SessionOrderBy::CreatedAtDesc => " ORDER BY s.created_at DESC",
            SessionOrderBy::CreatedAtAsc => " ORDER BY s.created_at ASC",
            SessionOrderBy::MessageCountDesc => " ORDER BY s.message_count DESC",
        });

        if query.limit.is_some() || query.offset.is_some() {
            sql.push(" LIMIT ")
                .push_bind(query.limit.map_or(-1, i64::from));
        }
        if let Some(offset) = query.offset {
            sql.push(" OFFSET ").push_bind(i64::from(offset));
        }
        let q = sql.build_query_as::<SessionInfoRow>();
        let rows = q
            .fetch_all(&self.pool)
            .await
            .map_err(|e| AgentError::Persistence(e.to_string()))?;

        Ok(rows
            .into_iter()
            .map(
                |(
                    session_id,
                    agent_id,
                    created_at,
                    updated_at,
                    message_count,
                    current_state,
                    metadata,
                )| {
                    Self::extract_session_info(
                        session_id,
                        agent_id,
                        created_at,
                        updated_at,
                        message_count,
                        current_state,
                        metadata,
                    )
                },
            )
            .collect())
    }

    pub async fn expire_sessions(&self, before: DateTime<Utc>) -> Result<usize> {
        let result = sqlx::query("DELETE FROM sessions WHERE updated_at < ?")
            .bind(before.to_rfc3339())
            .execute(&self.pool)
            .await
            .map_err(|e| AgentError::Persistence(e.to_string()))?;

        Ok(result.rows_affected() as usize)
    }

    pub async fn exists(&self, session_id: &str) -> Result<bool> {
        let row: Option<(i64,)> =
            sqlx::query_as("SELECT 1 FROM sessions WHERE session_id = ? LIMIT 1")
                .bind(session_id)
                .fetch_optional(&self.pool)
                .await
                .map_err(|e| AgentError::Persistence(e.to_string()))?;

        Ok(row.is_some())
    }

    pub async fn get_session_info(&self, session_id: &str) -> Result<Option<SessionInfo>> {
        let row: Option<SessionInfoRow> = sqlx::query_as(
            r#"
            SELECT session_id, agent_id, created_at, updated_at, message_count, current_state, metadata
            FROM sessions WHERE session_id = ?
            "#,
        )
        .bind(session_id)
        .fetch_optional(&self.pool)
        .await
        .map_err(|e| AgentError::Persistence(e.to_string()))?;

        Ok(row.map(
            |(
                session_id,
                agent_id,
                created_at,
                updated_at,
                message_count,
                current_state,
                metadata,
            )| {
                Self::extract_session_info(
                    session_id,
                    agent_id,
                    created_at,
                    updated_at,
                    message_count,
                    current_state,
                    metadata,
                )
            },
        ))
    }
}

#[cfg(feature = "sqlite")]
#[async_trait]
impl AgentStorage for SqliteStorage {
    fn image_sessions(
        &self,
    ) -> Option<std::sync::Arc<dyn ai_agents_core::attachments::ImageSessions>> {
        self.images.as_ref().map(|s| s.clone() as _)
    }
    /// SQL operations contain no provider invocations; commit acknowledgements and cancellation retain the existing backend contract.
    fn task_providers(&self) -> Option<Vec<std::sync::Arc<dyn ai_agents_core::LLMProvider>>> {
        Some(vec![])
    }

    async fn create_task_run(
        &self,
        snapshot: &ai_agents_core::autonomy::TaskRunSnapshot,
    ) -> Result<()> {
        self.task_create(snapshot).await
    }
    async fn load_task_run(
        &self,
        key: &ai_agents_core::autonomy::TaskRunKey,
    ) -> Result<Option<ai_agents_core::autonomy::TaskRunSnapshot>> {
        self.task_load(key).await
    }
    async fn list_task_runs(
        &self,
        filter: &ai_agents_core::autonomy::TaskRunFilter,
    ) -> Result<Vec<ai_agents_core::autonomy::TaskRunSummary>> {
        self.task_list(filter).await
    }
    async fn mutate_task_run(
        &self,
        key: &ai_agents_core::autonomy::TaskRunKey,
        mutation: &ai_agents_core::autonomy::TaskRunMutation,
    ) -> Result<ai_agents_core::autonomy::TaskRunSnapshot> {
        self.task_mutate(key, mutation).await
    }
    async fn delete_task_run(
        &self,
        key: &ai_agents_core::autonomy::TaskRunKey,
        revision: u64,
    ) -> Result<()> {
        self.task_delete(key, revision).await
    }

    /// Distinguishes transactional task support from the lifetime of this actual database's backing file.
    fn supports(&self, capability: StorageCapability) -> bool {
        if capability == StorageCapability::ActorDataDeletion
            && self.images.as_ref().is_some_and(|s| s.has_external())
        {
            return false;
        }
        if capability == StorageCapability::DurableTaskRuns {
            return self.durable_task_runs;
        }
        matches!(
            capability,
            StorageCapability::Snapshot
                | StorageCapability::SessionMetadata
                | StorageCapability::SessionFiltering
                | StorageCapability::ExpiryCleanup
                | StorageCapability::ActorFacts
                | StorageCapability::ActorRelationships
                | StorageCapability::ActorDataDeletion
                | StorageCapability::TaskRuns
        )
    }

    async fn save(&self, session_id: &str, snapshot: &AgentSnapshot) -> Result<()> {
        let mut conn = self
            .pool
            .acquire()
            .await
            .map_err(|e| AgentError::Persistence(e.to_string()))?;
        Self::write_snapshot(&mut conn, session_id, snapshot).await
    }

    fn supports_session_inputs(&self) -> bool {
        true
    }

    async fn save_session_inputs(
        &self,
        id: &str,
        snapshot: &AgentSnapshot,
        meta: &SessionMetadata,
        inputs: &[serde_json::Value],
    ) -> Result<()> {
        let actor = meta
            .actor_id
            .as_deref()
            .ok_or_else(|| AgentError::Persistence("pending inputs require an actor".into()))?;
        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| AgentError::Persistence(e.to_string()))?;
        Self::write_record(&mut tx, id, snapshot, meta, &meta.tags).await?;
        for (seq, input) in inputs.iter().enumerate() {
            if input["actor"].as_str() != Some(actor) || input["id"].as_str().is_none() {
                return Err(AgentError::Persistence("input owner mismatch".into()));
            }
            sqlx::query("INSERT INTO session_inputs(session_id,seq,agent,actor,input_id,data,facts,relationship) VALUES(?,?,?,?,?,?,?,?)")
                .bind(id).bind(seq as i64).bind(&snapshot.agent_id).bind(actor).bind(input["id"].as_str())
                .bind(serde_json::to_string(input)?).bind(input["facts"].as_bool()).bind(input["relationship"].as_bool())
                .execute(&mut *tx).await.map_err(|e| AgentError::Persistence(e.to_string()))?;
        }
        tx.commit()
            .await
            .map_err(|e| AgentError::Persistence(e.to_string()))
    }

    async fn load_session_inputs(
        &self,
        id: &str,
        snapshot: &AgentSnapshot,
        actor: &str,
    ) -> Result<Vec<serde_json::Value>> {
        // Recheck the exact snapshot, not just the mutable display name, in the same read as the pending rows.
        let rows: Vec<(String,Option<String>,Option<i64>,Option<i64>)> = sqlx::query_as(
            "SELECT json_extract(s.data,'$.timestamp'),p.data,p.facts,p.relationship FROM sessions s LEFT JOIN session_inputs p ON p.session_id=s.session_id
             AND p.agent=s.agent_id AND p.actor=? WHERE s.session_id=? AND s.agent_id=? AND json_extract(s.metadata,'$.actor_id')=? ORDER BY p.seq")
            .bind(actor).bind(id).bind(&snapshot.agent_id).bind(actor).fetch_all(&self.pool).await.map_err(|e| AgentError::Persistence(e.to_string()))?;
        let Some((raw, ..)) = rows.first() else {
            return Err(AgentError::Persistence("session owner changed".into()));
        };
        if raw.parse::<DateTime<Utc>>().ok() != Some(snapshot.timestamp) {
            return Err(AgentError::Persistence("session revision changed".into()));
        }
        let mut inputs = Vec::new();
        for (_, data, facts, relationship) in rows {
            let Some(data) = data else {
                continue;
            };
            if facts == Some(2) || relationship == Some(2) {
                return Err(AgentError::Persistence(
                    "actor write outcome is unsettled".into(),
                ));
            }
            let mut input: serde_json::Value = serde_json::from_str(&data)?;
            input["facts"] = (facts == Some(1)).into();
            input["relationship"] = (relationship == Some(1)).into();
            inputs.push(input);
        }
        Ok(inputs)
    }

    async fn settle_memory_inputs(
        &self,
        agent: &str,
        actor: &str,
        ids: &[String],
        facts: bool,
        done: bool,
    ) -> Result<()> {
        // 1 is pending, 2 is an uncertain effect, 0 is acknowledged. Aliases share the same input ID.
        let statement = if facts {
            "UPDATE session_inputs SET facts=? WHERE agent=? AND actor=? AND input_id=? AND facts<>0"
        } else {
            "UPDATE session_inputs SET relationship=? WHERE agent=? AND actor=? AND input_id=? AND relationship<>0"
        };
        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| AgentError::Persistence(e.to_string()))?;
        for id in ids {
            sqlx::query(statement)
                .bind(if done { 0 } else { 2 })
                .bind(agent)
                .bind(actor)
                .bind(id)
                .execute(&mut *tx)
                .await
                .map_err(|e| AgentError::Persistence(e.to_string()))?;
        }
        sqlx::query(
            "DELETE FROM session_inputs WHERE agent=? AND actor=? AND facts=0 AND relationship=0",
        )
        .bind(agent)
        .bind(actor)
        .execute(&mut *tx)
        .await
        .map_err(|e| AgentError::Persistence(e.to_string()))?;
        tx.commit()
            .await
            .map_err(|e| AgentError::Persistence(e.to_string()))
    }

    async fn save_snapshot_with_metadata(
        &self,
        session_id: &str,
        snapshot: &AgentSnapshot,
        metadata: &SessionMetadata,
    ) -> Result<()> {
        self.save_record_with_metadata(session_id, snapshot, metadata, &metadata.tags)
            .await
    }

    async fn load(&self, session_id: &str) -> Result<Option<AgentSnapshot>> {
        let row: Option<(String,)> =
            sqlx::query_as("SELECT data FROM sessions WHERE session_id = ?")
                .bind(session_id)
                .fetch_optional(&self.pool)
                .await
                .map_err(|e| AgentError::Persistence(e.to_string()))?;

        match row {
            Some((data,)) => {
                let snapshot = serde_json::from_str(&data)
                    .map_err(|e| AgentError::Persistence(e.to_string()))?;
                Ok(Some(snapshot))
            }
            None => Ok(None),
        }
    }

    async fn load_session_record(
        &self,
        session_id: &str,
    ) -> Result<Option<(AgentSnapshot, Option<SessionMetadata>)>> {
        let row: Option<(String, String, Option<String>)> =
            sqlx::query_as("SELECT agent_id, data, metadata FROM sessions WHERE session_id=?")
                .bind(session_id)
                .fetch_optional(&self.pool)
                .await
                .map_err(|e| AgentError::Persistence(e.to_string()))?;
        let Some((owner, raw, metadata)) = row else {
            return Ok(None);
        };
        let snapshot: AgentSnapshot = serde_json::from_str(&raw)?;
        if snapshot.agent_id != owner {
            return Err(AgentError::Persistence("session owner mismatch".into()));
        }
        // A bare record has no binding. Do not synthesize a new timestamp on each conditional read.
        let meta = metadata
            .as_deref()
            .map(|json| serde_json::from_str(json).unwrap_or_default());
        Ok(Some((snapshot, meta)))
    }

    async fn mutate_child_session(
        &self,
        session_id: &str,
        expected: Option<&(AgentSnapshot, Option<SessionMetadata>)>,
        change: ChildSessionMutation<'_>,
    ) -> Result<()> {
        let mut tx = self
            .pool
            .begin_with("BEGIN IMMEDIATE")
            .await
            .map_err(|e| AgentError::Persistence(e.to_string()))?;
        let row: Option<(String, String, Option<String>)> =
            sqlx::query_as("SELECT agent_id, data, metadata FROM sessions WHERE session_id=?")
                .bind(session_id)
                .fetch_optional(&mut *tx)
                .await
                .map_err(|e| AgentError::Persistence(e.to_string()))?;
        // Compare the original JSON, not just the deserialized owner. Unknown fields cannot authorize overwriting a record.
        match (row, expected) {
            (None, None) => {}
            (Some((owner, data, raw)), Some((old, meta)))
                if owner == old.agent_id
                    && crate::legacy_matches(&data, old)?
                    && raw
                        .as_deref()
                        .map(serde_json::from_str::<serde_json::Value>)
                        .transpose()?
                        == meta.as_ref().map(serde_json::to_value).transpose()? =>
            {
                let tags: Vec<String> = sqlx::query_scalar(
                    "SELECT tag FROM session_tags WHERE session_id=? ORDER BY tag",
                )
                .bind(session_id)
                .fetch_all(&mut *tx)
                .await
                .map_err(|e| AgentError::Persistence(e.to_string()))?;
                let mut expected_tags = meta.as_ref().map(|m| m.tags.clone()).unwrap_or_default();
                expected_tags.sort();
                if tags != expected_tags {
                    return Err(AgentError::Persistence("child session tags changed".into()));
                }
            }
            _ => return Err(AgentError::Persistence("child session changed".into())),
        }
        match change {
            ChildSessionMutation::Save(snapshot) => {
                Self::write_snapshot(&mut tx, session_id, snapshot).await?
            }
            ChildSessionMutation::SaveWithMetadata(snapshot, meta) => {
                Self::write_record(&mut tx, session_id, snapshot, meta, &meta.tags).await?
            }
            ChildSessionMutation::Metadata(meta) => {
                Self::write_metadata(&mut tx, session_id, meta).await?
            }
            ChildSessionMutation::Delete => {
                sqlx::query("DELETE FROM sessions WHERE session_id=?")
                    .bind(session_id)
                    .execute(&mut *tx)
                    .await
                    .map_err(|e| AgentError::Persistence(e.to_string()))?;
            }
        }
        tx.commit()
            .await
            .map_err(|e| AgentError::Persistence(e.to_string()))
    }

    async fn load_legacy_child(&self, session_id: &str) -> Result<Option<AgentSnapshot>> {
        let mut conn = self
            .pool
            .acquire()
            .await
            .map_err(|e| AgentError::Persistence(e.to_string()))?;
        Self::legacy_candidate(&mut conn, session_id).await
    }

    async fn remove_legacy_child(&self, session_id: &str, expected: &AgentSnapshot) -> Result<()> {
        // Recheck data and metadata under the writer lock, not on a separate connection.
        let mut tx = self
            .pool
            .begin_with("BEGIN IMMEDIATE")
            .await
            .map_err(|e| AgentError::Persistence(e.to_string()))?;
        let current = Self::legacy_candidate(&mut tx, session_id).await?;
        if serde_json::to_value(current)? != serde_json::to_value(expected)? {
            return Err(AgentError::Persistence(
                "legacy child changed; original retained".into(),
            ));
        }
        sqlx::query("DELETE FROM sessions WHERE session_id = ?")
            .bind(session_id)
            .execute(&mut *tx)
            .await
            .map_err(|e| AgentError::Persistence(e.to_string()))?;
        tx.commit()
            .await
            .map_err(|e| AgentError::Persistence(e.to_string()))
    }

    async fn delete(&self, session_id: &str) -> Result<()> {
        sqlx::query("DELETE FROM sessions WHERE session_id = ?")
            .bind(session_id)
            .execute(&self.pool)
            .await
            .map_err(|e| AgentError::Persistence(e.to_string()))?;
        Ok(())
    }

    async fn list_sessions(&self) -> Result<Vec<String>> {
        let rows: Vec<(String,)> =
            sqlx::query_as("SELECT session_id FROM sessions ORDER BY updated_at DESC")
                .fetch_all(&self.pool)
                .await
                .map_err(|e| AgentError::Persistence(e.to_string()))?;

        Ok(rows.into_iter().map(|(id,)| id).collect())
    }

    // --- Session metadata extensions ---

    async fn save_metadata(&self, session_id: &str, metadata: &SessionMetadata) -> Result<()> {
        let mut transaction = self
            .pool
            .begin()
            .await
            .map_err(|e| AgentError::Persistence(e.to_string()))?;

        Self::write_metadata(&mut transaction, session_id, metadata).await?;
        transaction
            .commit()
            .await
            .map_err(|e| AgentError::Persistence(e.to_string()))?;
        Ok(())
    }

    async fn load_metadata(&self, session_id: &str) -> Result<Option<SessionMetadata>> {
        let row: Option<(Option<String>,)> =
            sqlx::query_as("SELECT metadata FROM sessions WHERE session_id = ?")
                .bind(session_id)
                .fetch_optional(&self.pool)
                .await
                .map_err(|e| AgentError::Persistence(e.to_string()))?;

        match row {
            Some((Some(json),)) => {
                let meta: SessionMetadata = serde_json::from_str(&json).unwrap_or_default();
                Ok(Some(meta))
            }
            Some((None,)) => Ok(Some(SessionMetadata::default())),
            None => Ok(None),
        }
    }

    async fn list_sessions_filtered(&self, filter: &SessionFilter) -> Result<Vec<SessionSummary>> {
        let mut sql = sqlx::QueryBuilder::<sqlx::Sqlite>::new(
            "SELECT session_id, agent_id, created_at, updated_at, message_count, metadata FROM sessions WHERE 1=1",
        );

        if let Some(ref agent_id) = filter.agent_id {
            sql.push(" AND agent_id = ").push_bind(agent_id);
        }
        if let Some(ref actor_id) = filter.actor_id {
            sql.push(" AND json_extract(metadata, '$.actor_id') = ")
                .push_bind(actor_id);
        }
        if let Some(ref tags) = filter.tags {
            for tag in tags {
                sql.push(" AND session_id IN (SELECT session_id FROM session_tags WHERE tag = ")
                    .push_bind(tag)
                    .push(")");
            }
        }
        if let Some(ref after) = filter.created_after {
            sql.push(" AND created_at >= ")
                .push_bind(after.to_rfc3339());
        }
        if let Some(ref before) = filter.created_before {
            sql.push(" AND created_at <= ")
                .push_bind(before.to_rfc3339());
        }

        sql.push(" ORDER BY updated_at DESC");

        if let Some(limit) = filter.limit {
            sql.push(" LIMIT ")
                .push_bind(i64::try_from(limit).map_err(|_| {
                    AgentError::Persistence("session limit exceeds SQLite integer range".into())
                })?);
        }

        let q = sql.build_query_as::<(String, String, String, String, i64, Option<String>)>();
        let rows = q
            .fetch_all(&self.pool)
            .await
            .map_err(|e| AgentError::Persistence(e.to_string()))?;

        Ok(rows
            .into_iter()
            .map(
                |(session_id, agent_id, created_at, updated_at, message_count, metadata_json)| {
                    let meta: SessionMetadata = metadata_json
                        .and_then(|j| serde_json::from_str(&j).ok())
                        .unwrap_or_default();
                    SessionSummary {
                        session_id,
                        agent_id,
                        actor_id: meta.actor_id,
                        tags: meta.tags,
                        created_at: DateTime::parse_from_rfc3339(&created_at)
                            .map(|dt| dt.with_timezone(&Utc))
                            .unwrap_or_else(|_| Utc::now()),
                        last_active: DateTime::parse_from_rfc3339(&updated_at)
                            .map(|dt| dt.with_timezone(&Utc))
                            .unwrap_or_else(|_| Utc::now()),
                        message_count: message_count as usize,
                    }
                },
            )
            .collect())
    }

    async fn cleanup_expired(&self) -> Result<usize> {
        self.cleanup_expired_before(Utc::now(), None).await
    }

    async fn cleanup_expired_for(&self, agent: &str, actor: &str) -> Result<usize> {
        if agent.is_empty() || actor.is_empty() {
            return Err(AgentError::Config("empty cleanup scope".into()));
        }
        self.cleanup_expired_before(Utc::now(), Some((agent, actor)))
            .await
    }

    async fn save_facts(&self, agent_id: &str, actor_id: &str, facts: &[KeyFact]) -> Result<()> {
        let mut transaction = self
            .pool
            .begin()
            .await
            .map_err(|e| AgentError::Persistence(e.to_string()))?;

        for fact in facts {
            Self::upsert_fact(&mut transaction, agent_id, actor_id, fact).await?;
        }

        transaction
            .commit()
            .await
            .map_err(|e| AgentError::Persistence(e.to_string()))?;
        Ok(())
    }

    fn supports_fact_retention(&self) -> bool {
        true
    }

    // Only a new write under a retention policy enrolls a fact. Never enroll an old row on read or update.
    async fn retain_actor_facts(
        &self,
        agent: &str,
        actor: &str,
        facts: &[KeyFact],
        days: u32,
        max_facts: usize,
    ) -> Result<usize> {
        let mut tx = self
            .pool
            .begin_with("BEGIN IMMEDIATE")
            .await
            .map_err(|e| AgentError::Persistence(e.to_string()))?;
        let now = Utc::now();
        let cutoff = chrono::Duration::try_days(i64::from(days))
            .filter(|age| !age.is_zero())
            .and_then(|age| now.checked_sub_signed(age))
            .ok_or_else(|| AgentError::Config("invalid fact retention period".into()))?;
        let existing: Vec<(String, String, bool, f64)> = sqlx::query_as(
            "SELECT f.id, f.extracted_at, m.id IS NOT NULL, f.confidence * f.salience
             FROM actor_facts f LEFT JOIN managed_fact_expiry m USING(agent_id,actor_id,id)
             WHERE f.agent_id=? AND f.actor_id=? ORDER BY f.rowid",
        )
        .bind(agent)
        .bind(actor)
        .fetch_all(&mut *tx)
        .await
        .map_err(|e| AgentError::Persistence(e.to_string()))?;
        let mut count = 0;
        let mut known = std::collections::HashMap::new();
        let mut priorities = Vec::new();
        for (id, raw, managed, priority) in existing {
            let Ok(date) = raw.parse::<DateTime<Utc>>() else {
                tracing::warn!("invalid fact extraction date; withholding fact without deletion");
                known.insert(id, None);
                continue;
            };
            if date <= cutoff {
                if managed {
                    count += sqlx::query(
                        "DELETE FROM actor_facts WHERE agent_id=? AND actor_id=? AND id=?",
                    )
                    .bind(agent)
                    .bind(actor)
                    .bind(&id)
                    .execute(&mut *tx)
                    .await
                    .map_err(|e| AgentError::Persistence(e.to_string()))?
                    .rows_affected() as usize;
                }
                known.insert(id, None);
            } else {
                known.insert(id.clone(), Some(priorities.len()));
                priorities.push((id, priority));
            }
        }
        let mut wrote = false;
        for fact in facts {
            if !fact.is_current_at(now, days) {
                continue;
            }
            let priority = f64::from(fact.priority());
            let new = match known.get(&fact.id) {
                Some(None) => continue,
                Some(Some(index)) => {
                    priorities[*index].1 = priority;
                    false
                }
                None => {
                    known.insert(fact.id.clone(), Some(priorities.len()));
                    priorities.push((fact.id.clone(), priority));
                    true
                }
            };
            Self::upsert_fact(&mut tx, agent, actor, fact).await?;
            wrote = true;
            if new {
                sqlx::query("INSERT INTO managed_fact_expiry(agent_id,actor_id,id) VALUES(?,?,?)")
                    .bind(agent)
                    .bind(actor)
                    .bind(&fact.id)
                    .execute(&mut *tx)
                    .await
                    .map_err(|e| AgentError::Persistence(e.to_string()))?;
            }
        }
        // Preserve capacity eviction on writes; a sweep alone must never trigger it.
        if wrote && priorities.len() > max_facts {
            priorities.sort_by(|a, b| b.1.total_cmp(&a.1));
            for (id, _) in priorities.into_iter().skip(max_facts) {
                sqlx::query("DELETE FROM actor_facts WHERE agent_id=? AND actor_id=? AND id=?")
                    .bind(agent)
                    .bind(actor)
                    .bind(id)
                    .execute(&mut *tx)
                    .await
                    .map_err(|e| AgentError::Persistence(e.to_string()))?;
            }
        }
        tx.commit()
            .await
            .map_err(|e| AgentError::Persistence(e.to_string()))?;
        Ok(count)
    }

    async fn load_facts(&self, agent_id: &str, actor_id: &str) -> Result<Vec<KeyFact>> {
        let rows: Vec<(
            String,
            String,
            String,
            f64,
            f64,
            String,
            Option<String>,
            Option<String>,
            Option<String>,
        )> = sqlx::query_as(
            r#"
            SELECT id, category, content, confidence, salience,
                   extracted_at, last_accessed, source_message_id, source_language
            FROM actor_facts
            WHERE agent_id = ? AND actor_id = ?
            ORDER BY (salience * confidence) DESC
            "#,
        )
        .bind(agent_id)
        .bind(actor_id)
        .fetch_all(&self.pool)
        .await
        .map_err(|e| AgentError::Persistence(e.to_string()))?;

        Ok(rows
            .into_iter()
            .filter_map(
                |(
                    id,
                    category,
                    content,
                    confidence,
                    salience,
                    extracted_at,
                    last_accessed,
                    source_msg,
                    source_lang,
                )| {
                    Some(KeyFact {
                        id,
                        actor_id: Some(actor_id.to_string()),
                        category: parse_fact_category(&category),
                        content,
                        confidence: confidence as f32,
                        salience: salience as f32,
                        extracted_at: DateTime::parse_from_rfc3339(&extracted_at)
                            .map(|dt| dt.with_timezone(&Utc))
                            .ok()?,
                        last_accessed: last_accessed.and_then(|ref s| {
                            DateTime::parse_from_rfc3339(s)
                                .ok()
                                .map(|dt| dt.with_timezone(&Utc))
                        }),
                        source_message_id: source_msg,
                        source_language: source_lang,
                    })
                },
            )
            .collect())
    }

    async fn query_facts(&self, agent_id: &str, filter: &FactFilter) -> Result<Vec<KeyFact>> {
        let mut sql = sqlx::QueryBuilder::<sqlx::Sqlite>::new(
            "SELECT id, actor_id, category, content, confidence, salience, extracted_at, last_accessed, source_message_id, source_language FROM actor_facts WHERE agent_id = ",
        );
        sql.push_bind(agent_id);

        if let Some(ref actor_id) = filter.actor_id {
            sql.push(" AND actor_id = ").push_bind(actor_id);
        }
        if let Some(ref category) = filter.category {
            sql.push(" AND category = ").push_bind(category.to_string());
        }
        if let Some(min_conf) = filter.min_confidence {
            sql.push(" AND confidence >= ").push_bind(min_conf);
        }
        if let Some(min_sal) = filter.min_salience {
            sql.push(" AND salience >= ").push_bind(min_sal);
        }

        sql.push(" ORDER BY (salience * confidence) DESC");

        if let Some(limit) = filter.limit {
            sql.push(" LIMIT ")
                .push_bind(i64::try_from(limit).map_err(|_| {
                    AgentError::Persistence("fact limit exceeds SQLite integer range".into())
                })?);
        }

        let q = sql.build_query_as::<(
            String,
            String,
            String,
            String,
            f64,
            f64,
            String,
            Option<String>,
            Option<String>,
            Option<String>,
        )>();
        let rows = q
            .fetch_all(&self.pool)
            .await
            .map_err(|e| AgentError::Persistence(e.to_string()))?;

        Ok(rows
            .into_iter()
            .filter_map(
                |(
                    id,
                    actor_id,
                    category,
                    content,
                    confidence,
                    salience,
                    extracted_at,
                    last_accessed,
                    source_msg,
                    source_lang,
                )| {
                    Some(KeyFact {
                        id,
                        actor_id: Some(actor_id),
                        category: parse_fact_category(&category),
                        content,
                        confidence: confidence as f32,
                        salience: salience as f32,
                        extracted_at: DateTime::parse_from_rfc3339(&extracted_at)
                            .map(|dt| dt.with_timezone(&Utc))
                            .ok()?,
                        last_accessed: last_accessed.and_then(|ref s| {
                            DateTime::parse_from_rfc3339(s)
                                .ok()
                                .map(|dt| dt.with_timezone(&Utc))
                        }),
                        source_message_id: source_msg,
                        source_language: source_lang,
                    })
                },
            )
            .collect())
    }

    async fn delete_fact(&self, agent_id: &str, actor_id: &str, fact_id: &str) -> Result<()> {
        sqlx::query("DELETE FROM actor_facts WHERE agent_id = ? AND actor_id = ? AND id = ?")
            .bind(agent_id)
            .bind(actor_id)
            .bind(fact_id)
            .execute(&self.pool)
            .await
            .map_err(|e| AgentError::Persistence(e.to_string()))?;
        Ok(())
    }

    /// Deletes actor data only after excluding active task writers within the same write transaction.
    async fn delete_actor_data(&self, agent_id: &str, actor_id: &str) -> Result<()> {
        let mut transaction = self
            .pool
            .begin_with("BEGIN IMMEDIATE")
            .await
            .map_err(|e| AgentError::Persistence(e.to_string()))?;

        let _images = if let Some(images) = &self.images {
            Some(
                images
                    .delete_actor(&mut transaction, agent_id, actor_id)
                    .await?,
            )
        } else {
            None
        };
        super::sqlite_tasks::delete_actor_tasks(&mut transaction, agent_id, actor_id).await?;

        sqlx::query("DELETE FROM session_inputs WHERE agent=? AND actor=?")
            .bind(agent_id)
            .bind(actor_id)
            .execute(&mut *transaction)
            .await
            .map_err(|e| AgentError::Persistence(e.to_string()))?;

        sqlx::query("DELETE FROM actor_facts WHERE agent_id = ? AND actor_id = ?")
            .bind(agent_id)
            .bind(actor_id)
            .execute(&mut *transaction)
            .await
            .map_err(|error| AgentError::Persistence(error.to_string()))?;

        sqlx::query("DELETE FROM actor_relationships WHERE agent_id = ? AND actor_id = ?")
            .bind(agent_id)
            .bind(actor_id)
            .execute(&mut *transaction)
            .await
            .map_err(|error| AgentError::Persistence(error.to_string()))?;

        sqlx::query(
            "DELETE FROM sessions WHERE agent_id = ? AND json_extract(metadata, '$.actor_id') = ?",
        )
        .bind(agent_id)
        .bind(actor_id)
        .execute(&mut *transaction)
        .await
        .map_err(|error| AgentError::Persistence(error.to_string()))?;

        transaction
            .commit()
            .await
            .map_err(|e| AgentError::Persistence(e.to_string()))?;
        Ok(())
    }

    async fn save_relationship(
        &self,
        agent_id: &str,
        actor_id: &str,
        relationship: &serde_json::Value,
    ) -> Result<()> {
        let actor_name = relationship
            .get("actor_name")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let dimensions_json = serde_json::to_string(
            relationship
                .get("dimensions")
                .unwrap_or(&serde_json::Value::Object(Default::default())),
        )
        .map_err(|e| AgentError::Persistence(e.to_string()))?;
        let notable_events_json = serde_json::to_string(
            relationship
                .get("notable_events")
                .unwrap_or(&serde_json::Value::Array(vec![])),
        )
        .map_err(|e| AgentError::Persistence(e.to_string()))?;
        let mut metadata_value = relationship
            .get("metadata")
            .cloned()
            .unwrap_or_else(|| serde_json::Value::Object(Default::default()));
        if let Some(obj) = metadata_value.as_object_mut() {
            if let Some(model) = relationship.get("model") {
                obj.insert("__relationship_model".to_string(), model.clone());
            }
            if let Some(perceived) = relationship.get("perceived_actor_to_agent") {
                obj.insert("__perceived_actor_to_agent".to_string(), perceived.clone());
            }
        }
        let metadata_json = serde_json::to_string(&metadata_value)
            .map_err(|e| AgentError::Persistence(e.to_string()))?;
        let interaction_count = relationship
            .get("interaction_count")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as i64;
        let first_interaction = relationship
            .get("first_interaction")
            .and_then(|v| v.as_str())
            .unwrap_or("1970-01-01T00:00:00Z")
            .to_string();
        let last_interaction = relationship
            .get("last_interaction")
            .and_then(|v| v.as_str())
            .unwrap_or("1970-01-01T00:00:00Z")
            .to_string();

        sqlx::query(
            r#"
            INSERT INTO actor_relationships
                (agent_id, actor_id, actor_name, dimensions_json, notable_events_json,
                 interaction_count, first_interaction, last_interaction, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(agent_id, actor_id) DO UPDATE SET
                actor_name = excluded.actor_name,
                dimensions_json = excluded.dimensions_json,
                notable_events_json = excluded.notable_events_json,
                interaction_count = excluded.interaction_count,
                first_interaction = excluded.first_interaction,
                last_interaction = excluded.last_interaction,
                metadata_json = excluded.metadata_json
            "#,
        )
        .bind(agent_id)
        .bind(actor_id)
        .bind(actor_name)
        .bind(dimensions_json)
        .bind(notable_events_json)
        .bind(interaction_count)
        .bind(first_interaction)
        .bind(last_interaction)
        .bind(metadata_json)
        .execute(&self.pool)
        .await
        .map_err(|e| AgentError::Persistence(e.to_string()))?;

        Ok(())
    }

    async fn load_relationship(
        &self,
        agent_id: &str,
        actor_id: &str,
    ) -> Result<Option<serde_json::Value>> {
        let row: Option<(Option<String>, String, String, i64, String, String, String)> =
            sqlx::query_as(
                r#"
                SELECT actor_name, dimensions_json, notable_events_json, interaction_count,
                       first_interaction, last_interaction, metadata_json
                FROM actor_relationships
                WHERE agent_id = ? AND actor_id = ?
                "#,
            )
            .bind(agent_id)
            .bind(actor_id)
            .fetch_optional(&self.pool)
            .await
            .map_err(|e| AgentError::Persistence(e.to_string()))?;

        let Some((
            actor_name,
            dimensions_json,
            notable_events_json,
            interaction_count,
            first_interaction,
            last_interaction,
            metadata_json,
        )) = row
        else {
            return Ok(None);
        };

        let dimensions: serde_json::Value = serde_json::from_str(&dimensions_json).map_err(|error| {
            AgentError::Persistence(format!(
                "Malformed relationship dimensions for agent '{agent_id}' actor '{actor_id}': {error}"
            ))
        })?;
        let notable_events: serde_json::Value =
            serde_json::from_str(&notable_events_json).map_err(|error| {
                AgentError::Persistence(format!(
                    "Malformed relationship events for agent '{agent_id}' actor '{actor_id}': {error}"
                ))
            })?;
        let mut metadata: serde_json::Value = serde_json::from_str(&metadata_json).map_err(|error| {
            AgentError::Persistence(format!(
                "Malformed relationship metadata for agent '{agent_id}' actor '{actor_id}': {error}"
            ))
        })?;
        let model = metadata
            .as_object_mut()
            .and_then(|obj| obj.remove("__relationship_model"))
            .unwrap_or_else(|| serde_json::json!("one_sided"));
        let perceived_actor_to_agent = metadata
            .as_object_mut()
            .and_then(|obj| obj.remove("__perceived_actor_to_agent"))
            .unwrap_or_else(|| serde_json::json!({}));

        Ok(Some(serde_json::json!({
            "actor_id": actor_id,
            "model": model,
            "actor_name": actor_name,
            "dimensions": dimensions,
            "perceived_actor_to_agent": perceived_actor_to_agent,
            "notable_events": notable_events,
            "interaction_count": interaction_count,
            "first_interaction": first_interaction,
            "last_interaction": last_interaction,
            "metadata": metadata,
        })))
    }

    async fn list_relationship_actors(&self, agent_id: &str) -> Result<Vec<String>> {
        let rows: Vec<(String,)> = sqlx::query_as(
            "SELECT actor_id FROM actor_relationships WHERE agent_id = ? ORDER BY actor_id ASC",
        )
        .bind(agent_id)
        .fetch_all(&self.pool)
        .await
        .map_err(|e| AgentError::Persistence(e.to_string()))?;
        Ok(rows.into_iter().map(|(actor_id,)| actor_id).collect())
    }

    async fn delete_relationship(&self, agent_id: &str, actor_id: &str) -> Result<()> {
        sqlx::query("DELETE FROM actor_relationships WHERE agent_id = ? AND actor_id = ?")
            .bind(agent_id)
            .bind(actor_id)
            .execute(&self.pool)
            .await
            .map_err(|e| AgentError::Persistence(e.to_string()))?;
        Ok(())
    }
}

/// Parse a category string back into FactCategory enum.
#[cfg(feature = "sqlite")]
fn parse_fact_category(s: &str) -> FactCategory {
    match s {
        "preference" | "user_preference" => FactCategory::UserPreference,
        "context" | "user_context" => FactCategory::UserContext,
        "decision" => FactCategory::Decision,
        "agreement" => FactCategory::Agreement,
        _ => FactCategory::Custom(s.to_string()),
    }
}

#[cfg(all(test, feature = "sqlite"))]
mod tests {
    use super::*;
    use ai_agents_core::{ChatMessage, MemorySnapshot, Role};

    #[tokio::test]
    async fn legacy_child_rc16_sqlite_preserves_unknown_fields_and_rechecks_tags() {
        let db = SqliteStorage::in_memory().await.unwrap();
        // RC.16 wrote a default SqliteMetadata object and no summarized_count.
        let raw = r#"{"version":"1.0.0-rc.16","agent_id":"Reviewer","timestamp":"2026-01-01T00:00:00Z","state_machine":null,"memory":{"messages":[],"summary":null},"context":{}}"#;
        sqlx::query("INSERT INTO sessions(session_id,agent_id,created_at,updated_at,message_count,data,metadata) VALUES ('worker/review','Reviewer','2026-01-01','2026-01-01',0,?,?)")
            .bind(raw).bind(r#"{"tags":[],"user_id":null,"custom":{},"priority":null,"expires_at":null}"#)
            .execute(&db.pool).await.unwrap();
        let original = db
            .load_legacy_child("worker/review")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(original.memory.summarized_count, 0);
        sqlx::query("UPDATE sessions SET data=json_set(data,'$.unknown',42)")
            .execute(&db.pool)
            .await
            .unwrap();
        assert!(
            db.remove_legacy_child("worker/review", &original)
                .await
                .is_err()
        );
        sqlx::query("UPDATE sessions SET data=?")
            .bind(raw)
            .execute(&db.pool)
            .await
            .unwrap();
        sqlx::query("INSERT INTO session_tags VALUES ('worker/review','foreign')")
            .execute(&db.pool)
            .await
            .unwrap();
        assert!(
            db.remove_legacy_child("worker/review", &original)
                .await
                .is_err()
        );
        sqlx::query("DELETE FROM session_tags")
            .execute(&db.pool)
            .await
            .unwrap();
        db.remove_legacy_child("worker/review", &original)
            .await
            .unwrap();
        assert!(db.load("worker/review").await.unwrap().is_none());
    }

    #[tokio::test]
    async fn child_metadata_only_replacement_invalidates_prior_delete() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("other.db");
        let db = SqliteStorage::new(path.to_str().unwrap()).await.unwrap();
        let writer = SqliteStorage::new(path.to_str().unwrap()).await.unwrap();
        let snapshot = AgentSnapshot::new("reviewer".into());
        let meta = SessionMetadata {
            actor_id: Some("one".into()),
            ..Default::default()
        };
        db.save_snapshot_with_metadata("review", &snapshot, &meta)
            .await
            .unwrap();
        let observed = db.load_session_record("review").await.unwrap().unwrap();
        let changed = SessionMetadata {
            actor_id: Some("two".into()),
            tags: vec!["keep".into()],
            ttl_seconds: Some(900),
            ..meta
        };
        writer.save_metadata("review", &changed).await.unwrap();
        let stale = observed.1.as_ref().unwrap();
        for change in [
            ChildSessionMutation::Delete,
            ChildSessionMutation::Save(&snapshot),
            ChildSessionMutation::Metadata(stale),
            ChildSessionMutation::SaveWithMetadata(&snapshot, stale),
        ] {
            assert!(
                db.mutate_child_session("review", Some(&observed), change)
                    .await
                    .is_err()
            );
        }
        let current = db.load_session_record("review").await.unwrap().unwrap();
        assert_eq!(
            serde_json::to_value(&current).unwrap(),
            serde_json::to_value((&snapshot, &changed)).unwrap()
        );
        // A changed index alone must also prevent retirement, even if the JSON still matches.
        sqlx::query("INSERT INTO session_tags VALUES ('review','other')")
            .execute(&writer.pool)
            .await
            .unwrap();
        assert!(
            db.mutate_child_session("review", Some(&current), ChildSessionMutation::Delete)
                .await
                .is_err()
        );
        writer.save_metadata("review", &changed).await.unwrap();
        let updated_at = db
            .get_session_info("review")
            .await
            .unwrap()
            .unwrap()
            .updated_at;
        let next = SessionMetadata {
            tags: vec!["z".into(), "a".into()],
            ..changed
        };
        db.mutate_child_session(
            "review",
            Some(&current),
            ChildSessionMutation::Metadata(&next),
        )
        .await
        .unwrap();
        assert_eq!(
            db.get_session_info("review")
                .await
                .unwrap()
                .unwrap()
                .updated_at,
            updated_at
        );
        let updated = writer.load_session_record("review").await.unwrap().unwrap();
        assert_eq!(updated.1.as_ref().unwrap().tags, next.tags);
        db.mutate_child_session("review", Some(&updated), ChildSessionMutation::Delete)
            .await
            .unwrap();
        assert!(writer.load("review").await.unwrap().is_none());
        writer.close().await;
        db.close().await;
    }

    #[tokio::test]
    async fn child_replacement_rejects_stale_observations_across_connections() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("shared.db");
        let db = SqliteStorage::new(path.to_str().unwrap()).await.unwrap();
        let writer = SqliteStorage::new(path.to_str().unwrap()).await.unwrap();
        let first = AgentSnapshot::new("first".into());
        let replacement = AgentSnapshot::new("replacement".into());
        db.mutate_child_session("key", None, ChildSessionMutation::Save(&first))
            .await
            .unwrap();
        writer.save("key", &replacement).await.unwrap();
        let inspected = (first.clone(), None);
        for expected in [None, Some(&inspected)] {
            for next in [
                ChildSessionMutation::Delete,
                ChildSessionMutation::Save(&first),
            ] {
                assert!(
                    db.mutate_child_session("key", expected, next)
                        .await
                        .is_err()
                );
                assert_eq!(
                    writer.load("key").await.unwrap().unwrap().agent_id,
                    "replacement"
                );
            }
        }
        writer.close().await;
        db.close().await;
    }

    async fn create_test_snapshot() -> AgentSnapshot {
        let mut snapshot = AgentSnapshot::new("test-agent".into());
        snapshot.memory = MemorySnapshot::new(vec![
            ChatMessage {
                provenance: None,
                role: Role::User,
                content: "Hello".to_string(),
                name: None,
                timestamp: None,
            },
            ChatMessage {
                provenance: None,
                role: Role::Assistant,
                content: "Hi there!".to_string(),
                name: None,
                timestamp: None,
            },
        ]);
        snapshot
    }

    fn create_test_fact(actor_id: &str, content: &str) -> KeyFact {
        KeyFact {
            id: "shared-fact".to_string(),
            actor_id: Some(actor_id.to_string()),
            category: FactCategory::UserContext,
            content: content.to_string(),
            confidence: 0.9,
            salience: 0.8,
            extracted_at: Utc::now(),
            last_accessed: None,
            source_message_id: None,
            source_language: None,
        }
    }

    #[tokio::test]
    async fn reports_implemented_capabilities() {
        let storage = SqliteStorage::in_memory().await.unwrap();

        for capability in [
            StorageCapability::Snapshot,
            StorageCapability::SessionMetadata,
            StorageCapability::SessionFiltering,
            StorageCapability::ExpiryCleanup,
            StorageCapability::ActorFacts,
            StorageCapability::ActorRelationships,
            StorageCapability::ActorDataDeletion,
        ] {
            assert!(storage.supports(capability));
        }
    }

    #[tokio::test]
    async fn linked_sqlite_contains_wal_fix() {
        let storage = SqliteStorage::in_memory().await.unwrap();
        let version: String = sqlx::query_scalar("SELECT sqlite_version()")
            .fetch_one(&storage.pool)
            .await
            .unwrap();
        let components: Vec<u32> = version.split('.').map(|n| n.parse().unwrap()).collect();
        println!("linked SQLite {version}");
        assert!(
            components.as_slice() >= [3, 54, 0].as_slice(),
            "unpatched SQLite {version}"
        );
    }

    #[tokio::test]
    async fn test_sqlite_crud() {
        let storage = SqliteStorage::in_memory().await.unwrap();
        let snapshot = create_test_snapshot().await;

        storage.save("session-1", &snapshot).await.unwrap();

        let loaded = storage.load("session-1").await.unwrap();
        assert!(loaded.is_some());
        assert_eq!(loaded.unwrap().agent_id, "test-agent");

        storage.delete("session-1").await.unwrap();
        let loaded = storage.load("session-1").await.unwrap();
        assert!(loaded.is_none());
    }

    #[tokio::test]
    async fn test_sqlite_list_sessions() {
        let storage = SqliteStorage::in_memory().await.unwrap();

        storage
            .save("session-1", &create_test_snapshot().await)
            .await
            .unwrap();
        storage
            .save("session-2", &create_test_snapshot().await)
            .await
            .unwrap();

        let sessions = storage.list_sessions().await.unwrap();
        assert_eq!(sessions.len(), 2);
    }

    #[tokio::test]
    async fn expiry_uses_instants_and_preserves_future_sessions_and_tags() {
        let storage = SqliteStorage::in_memory().await.unwrap();
        let snapshot = create_test_snapshot().await;
        for (id, updated, ttl) in [
            ("past", "2026-12-25T10:59:59Z", Some(3600)),
            ("equal", "2026-12-25T11:00:00Z", Some(3600)),
            ("future", "2026-12-25T17:00:00Z", Some(3600)),
            ("offset", "2026-12-25T20:00:00.500+09:00", Some(3600)),
            ("next", "2026-12-25T23:00:00Z", Some(3600)),
            ("zero", "2025-12-25T00:00:00Z", Some(0)),
            ("unset", "2025-12-25T00:00:00Z", None),
            ("invalid", "not-a-date", Some(1)),
            ("overflow", "2025-12-25T00:00:00Z", Some(u64::MAX)),
        ] {
            let meta = SessionMetadata {
                ttl_seconds: ttl,
                tags: vec!["sample".into()],
                ..Default::default()
            };
            storage
                .save_snapshot_with_metadata(id, &snapshot, &meta)
                .await
                .unwrap();
            sqlx::query("UPDATE sessions SET updated_at=? WHERE session_id=?")
                .bind(updated)
                .bind(id)
                .execute(&storage.pool)
                .await
                .unwrap();
        }
        let now = "2026-12-25T12:00:00Z".parse::<DateTime<Utc>>().unwrap();
        assert_eq!(storage.cleanup_expired_before(now, None).await.unwrap(), 2);
        assert_eq!(storage.cleanup_expired_before(now, None).await.unwrap(), 0);
        assert!(storage.load("past").await.unwrap().is_none());
        assert!(storage.load("equal").await.unwrap().is_none());
        for id in [
            "zero", "future", "offset", "next", "unset", "invalid", "overflow",
        ] {
            assert!(storage.load(id).await.unwrap().is_some(), "{id}");
            assert_eq!(
                storage.load_metadata(id).await.unwrap().unwrap().tags,
                ["sample"]
            );
        }
        let tags: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM session_tags WHERE tag='sample'")
            .fetch_one(&storage.pool)
            .await
            .unwrap();
        assert_eq!(tags, 7);
    }

    #[tokio::test]
    async fn scoped_cleanup_and_atomic_owner_checks_preserve_foreign_rows() {
        let db = SqliteStorage::in_memory().await.unwrap();
        let mut snapshot = create_test_snapshot().await;
        let mut meta = SessionMetadata {
            ttl_seconds: Some(60),
            tags: vec!["original".into()],
            ..Default::default()
        };
        for (id, agent, actor) in [
            ("ours", "a", Some("one")),
            ("peer", "a", Some("two")),
            ("foreign", "b", Some("one")),
            ("legacy", "a", None),
        ] {
            snapshot.agent_id = agent.into();
            meta.actor_id = actor.map(String::from);
            db.save_snapshot_with_metadata(id, &snapshot, &meta)
                .await
                .unwrap();
        }
        meta.actor_id = Some("one".into());
        meta.tags = vec!["replacement".into()];
        for id in ["peer", "foreign", "legacy"] {
            assert!(
                db.save_snapshot_with_metadata(id, &snapshot, &meta)
                    .await
                    .is_err()
            );
            assert_eq!(
                db.load_metadata(id).await.unwrap().unwrap().tags,
                ["original"]
            );
        }
        sqlx::query("UPDATE sessions SET updated_at='2000-01-01T00:00:00Z'")
            .execute(&db.pool)
            .await
            .unwrap();
        assert_eq!(db.cleanup_expired_for("a", "one").await.unwrap(), 1);
        assert_eq!(db.cleanup_expired_for("a", "one").await.unwrap(), 0);
        assert!(db.load("ours").await.unwrap().is_none());
        assert_eq!(
            db.list_sessions_filtered(&SessionFilter {
                tags: Some(vec!["original".into()]),
                ..Default::default()
            })
            .await
            .unwrap()
            .len(),
            3
        );
        assert_eq!(db.cleanup_expired().await.unwrap(), 3);
    }

    #[tokio::test]
    async fn managed_expiry_never_enrolls_legacy_or_resurrects_stale_inputs() {
        let db = SqliteStorage::in_memory().await.unwrap();
        let mut old = create_test_fact("one", "old");
        old.extracted_at -= chrono::Duration::days(2);
        old.last_accessed = Some(Utc::now());
        let mut legacy = old.clone();
        legacy.id = "legacy".into();
        db.save_facts("a", "one", &[legacy]).await.unwrap();
        for (agent, actor) in [("a", "one"), ("a", "two"), ("b", "one")] {
            db.retain_actor_facts(agent, actor, std::slice::from_ref(&old), 5, 10)
                .await
                .unwrap();
        }
        let mut refreshed = old.clone();
        refreshed.extracted_at = Utc::now();
        db.retain_actor_facts("a", "one", &[refreshed], 5, 10)
            .await
            .unwrap();
        let mut recent = create_test_fact("one", "fresh");
        recent.id = "fresh".into();
        recent.confidence = 0.1;
        assert_eq!(
            db.retain_actor_facts("a", "one", &[recent], 1, 1)
                .await
                .unwrap(),
            1
        );
        assert_eq!(
            db.retain_actor_facts("a", "one", &[old], 1, 1)
                .await
                .unwrap(),
            0
        );
        let rows = db.load_facts("a", "one").await.unwrap();
        assert_eq!(rows.len(), 2);
        assert!(rows.iter().any(|r| r.id == "legacy"));
        assert!(rows.iter().any(|r| r.id == "fresh"));
        assert_eq!(db.load_facts("b", "one").await.unwrap().len(), 1);
        assert_eq!(db.load_facts("a", "two").await.unwrap().len(), 1);
        sqlx::query("UPDATE actor_facts SET extracted_at='broken' WHERE id='fresh'")
            .execute(&db.pool)
            .await
            .unwrap();
        assert_eq!(
            db.retain_actor_facts("a", "one", &[], 1, 1).await.unwrap(),
            0
        );
        assert_eq!(db.load_facts("a", "one").await.unwrap().len(), 1);
        let physical: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM actor_facts WHERE id='fresh'")
            .fetch_one(&db.pool)
            .await
            .unwrap();
        assert_eq!(physical, 1);
    }

    #[tokio::test]
    async fn pending_input_fences_and_session_cleanup_share_the_snapshot_lifetime() {
        let db = SqliteStorage::in_memory().await.unwrap();
        let snapshot = AgentSnapshot::new("room".into());
        let meta = SessionMetadata {
            actor_id: Some("one".into()),
            ..Default::default()
        };
        let input =
            serde_json::json!({"actor":"one", "id":"batch", "facts":true, "relationship":true});
        let saved = std::slice::from_ref(&input);
        for name in ["overwrite", "delete", "expire"] {
            db.save_session_inputs(name, &snapshot, &meta, saved)
                .await
                .unwrap();
            assert_eq!(
                db.load_session_inputs(name, &snapshot, "one")
                    .await
                    .unwrap(),
                saved
            );
            assert!(
                db.load_session_inputs(name, &snapshot, "two")
                    .await
                    .is_err()
            );
        }
        let ids = ["batch".to_string()];
        db.settle_memory_inputs("room", "one", &ids, true, false)
            .await
            .unwrap();
        assert!(
            db.load_session_inputs("overwrite", &snapshot, "one")
                .await
                .is_err()
        );
        db.settle_memory_inputs("room", "one", &ids, true, true)
            .await
            .unwrap();
        let remaining = db
            .load_session_inputs("expire", &snapshot, "one")
            .await
            .unwrap();
        assert_eq!(remaining[0]["facts"], false);
        assert_eq!(remaining[0]["relationship"], true);
        db.save_snapshot_with_metadata("overwrite", &snapshot, &meta)
            .await
            .unwrap();
        db.delete("delete").await.unwrap();
        let names: Vec<String> = sqlx::query_scalar("SELECT session_id FROM session_inputs")
            .fetch_all(&db.pool)
            .await
            .unwrap();
        assert_eq!(names, ["expire"]);
        db.expire_sessions(Utc::now() + chrono::Duration::days(1))
            .await
            .unwrap();
        let count: i64 = sqlx::query_scalar("SELECT count(*) FROM session_inputs")
            .fetch_one(&db.pool)
            .await
            .unwrap();
        assert_eq!(count, 0);
        db.close().await;
    }

    #[tokio::test]
    async fn managed_expiry_rollback_and_retry_are_atomic() {
        let db = SqliteStorage::in_memory().await.unwrap();
        let mut old = create_test_fact("one", "old");
        old.extracted_at -= chrono::Duration::days(2);
        db.retain_actor_facts("a", "one", &[old], 3, 5)
            .await
            .unwrap();
        sqlx::query("CREATE TRIGGER fail_insert BEFORE INSERT ON actor_facts BEGIN SELECT RAISE(ABORT,'failure'); END").execute(&db.pool).await.unwrap();
        let mut fresh = create_test_fact("one", "fresh");
        fresh.id = "fresh".into();
        assert!(
            db.retain_actor_facts("a", "one", &[fresh], 1, 5)
                .await
                .is_err()
        );
        assert_eq!(db.load_facts("a", "one").await.unwrap().len(), 1);
        assert_eq!(
            db.retain_actor_facts("a", "one", &[], 1, 5).await.unwrap(),
            1
        );
        assert_eq!(
            db.retain_actor_facts("a", "one", &[], 1, 5).await.unwrap(),
            0
        );
    }

    #[tokio::test]
    async fn save_metadata_synchronizes_tags_and_rejects_missing_sessions() {
        let storage = SqliteStorage::in_memory().await.unwrap();
        storage
            .save("session-1", &create_test_snapshot().await)
            .await
            .unwrap();

        let mut metadata = SessionMetadata {
            tags: vec!["vip".to_string(), "support".to_string()],
            ..Default::default()
        };
        storage.save_metadata("session-1", &metadata).await.unwrap();

        let vip_filter = SessionFilter {
            tags: Some(vec!["vip".to_string()]),
            ..Default::default()
        };
        assert_eq!(
            storage
                .list_sessions_filtered(&vip_filter)
                .await
                .unwrap()
                .len(),
            1
        );

        metadata.tags = vec!["updated".to_string()];
        storage.save_metadata("session-1", &metadata).await.unwrap();

        assert!(
            storage
                .list_sessions_filtered(&vip_filter)
                .await
                .unwrap()
                .is_empty()
        );
        let updated_filter = SessionFilter {
            tags: Some(vec!["updated".to_string()]),
            ..Default::default()
        };
        assert_eq!(
            storage
                .list_sessions_filtered(&updated_filter)
                .await
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            storage
                .load_metadata("session-1")
                .await
                .unwrap()
                .unwrap()
                .tags,
            vec!["updated".to_string()]
        );

        let error = storage
            .save_metadata("missing", &SessionMetadata::default())
            .await
            .unwrap_err();
        assert!(matches!(
            error,
            AgentError::Persistence(message) if message == "session not found: missing"
        ));
        let orphan_tags: (i64,) =
            sqlx::query_as("SELECT COUNT(*) FROM session_tags WHERE session_id = ?")
                .bind("missing")
                .fetch_one(&storage.pool)
                .await
                .unwrap();
        assert_eq!(orphan_tags.0, 0);
    }

    #[tokio::test]
    async fn ordinary_save_preserves_existing_metadata_and_tags() {
        let storage = SqliteStorage::in_memory().await.unwrap();
        let mut original = create_test_snapshot().await;
        original.agent_id = "original".into();
        let metadata = SessionMetadata {
            tags: vec!["keep".into()],
            ..Default::default()
        };
        storage
            .save_snapshot_with_metadata("session", &original, &metadata)
            .await
            .unwrap();

        let mut updated = original.clone();
        updated.agent_id = "updated".into();
        storage.save("session", &updated).await.unwrap();

        assert_eq!(
            storage.load("session").await.unwrap().unwrap().agent_id,
            "updated"
        );
        assert_eq!(
            storage
                .load_metadata("session")
                .await
                .unwrap()
                .unwrap()
                .tags,
            vec!["keep"]
        );
        assert_eq!(
            storage
                .list_sessions_filtered(&SessionFilter {
                    tags: Some(vec!["keep".into()]),
                    ..SessionFilter::default()
                })
                .await
                .unwrap()
                .len(),
            1
        );
    }

    #[tokio::test]
    async fn snapshot_metadata_and_tags_roll_back_together() {
        let storage = SqliteStorage::in_memory().await.unwrap();
        let mut original = create_test_snapshot().await;
        original.agent_id = "original".into();
        let original_metadata = SessionMetadata {
            tags: vec!["original".into()],
            ..Default::default()
        };
        storage
            .save_snapshot_with_metadata("session", &original, &original_metadata)
            .await
            .unwrap();
        sqlx::query(
            r#"
            CREATE TRIGGER reject_session_tag
            BEFORE INSERT ON session_tags
            WHEN NEW.tag = 'reject'
            BEGIN
                SELECT RAISE(ABORT, 'rejected tag');
            END
            "#,
        )
        .execute(&storage.pool)
        .await
        .unwrap();

        let mut replacement = original.clone();
        replacement.agent_id = "replacement".into();
        let rejected_metadata = SessionMetadata {
            tags: vec!["reject".into()],
            ..Default::default()
        };
        assert!(
            storage
                .save_snapshot_with_metadata("session", &replacement, &rejected_metadata)
                .await
                .is_err()
        );

        assert_eq!(
            storage.load("session").await.unwrap().unwrap().agent_id,
            "original"
        );
        assert_eq!(
            storage
                .load_metadata("session")
                .await
                .unwrap()
                .unwrap()
                .tags,
            vec!["original"]
        );
        assert_eq!(
            storage
                .list_sessions_filtered(&SessionFilter {
                    tags: Some(vec!["original".into()]),
                    ..SessionFilter::default()
                })
                .await
                .unwrap()
                .len(),
            1
        );
    }

    #[tokio::test]
    async fn test_sqlite_with_metadata() {
        let storage = SqliteStorage::in_memory().await.unwrap();
        let snapshot = create_test_snapshot().await;

        let metadata = SqliteMetadata {
            tags: vec!["vip".to_string(), "support".to_string()],
            user_id: Some("user-123".to_string()),
            ..Default::default()
        };

        storage
            .save_with_metadata("session-1", &snapshot, &metadata)
            .await
            .unwrap();

        let loaded_metadata = storage.get_metadata("session-1").await.unwrap();
        assert!(loaded_metadata.is_some());
        let loaded_metadata = loaded_metadata.unwrap();
        assert_eq!(loaded_metadata.tags.len(), 2);
        assert_eq!(loaded_metadata.user_id, Some("user-123".to_string()));
    }

    #[tokio::test]
    async fn test_sqlite_list_by_agent() {
        let storage = SqliteStorage::in_memory().await.unwrap();

        let mut snapshot1 = create_test_snapshot().await;
        snapshot1.agent_id = "agent-A".to_string();

        let mut snapshot2 = create_test_snapshot().await;
        snapshot2.agent_id = "agent-B".to_string();

        storage.save("session-1", &snapshot1).await.unwrap();
        storage.save("session-2", &snapshot2).await.unwrap();
        storage.save("session-3", &snapshot1).await.unwrap();

        let sessions = storage.list_sessions_by_agent("agent-A").await.unwrap();
        assert_eq!(sessions.len(), 2);
    }

    #[tokio::test]
    async fn test_sqlite_search() {
        let storage = SqliteStorage::in_memory().await.unwrap();
        let snapshot = create_test_snapshot().await;

        let metadata = SqliteMetadata {
            tags: vec!["vip".to_string()],
            user_id: Some("user-123".to_string()),
            ..Default::default()
        };

        storage
            .save_with_metadata("session-1", &snapshot, &metadata)
            .await
            .unwrap();

        let query = SessionQuery {
            tag: Some("vip".to_string()),
            ..Default::default()
        };

        let results = storage.search_sessions(&query).await.unwrap();
        assert_eq!(results.len(), 1);
    }

    #[tokio::test]
    async fn bound_filters_keep_scope_order_and_pagination() {
        let storage = SqliteStorage::in_memory().await.unwrap();
        let mut snapshot = create_test_snapshot().await;
        let agent = "reader's agent";
        snapshot.agent_id = agent.into();
        let tag = "reader's tag";
        let meta = SqliteMetadata {
            tags: vec![tag.into()],
            user_id: Some("owner".into()),
            ..Default::default()
        };
        for session in ["first", "second"] {
            storage
                .save_with_metadata(session, &snapshot, &meta)
                .await
                .unwrap();
        }
        snapshot.agent_id = "other".into();
        storage
            .save_with_metadata("foreign", &snapshot, &meta)
            .await
            .unwrap();
        let matches = storage
            .search_sessions(&SessionQuery {
                agent_id: Some(agent.into()),
                tag: Some(tag.into()),
                user_id: Some("owner".into()),
                order_by: SessionOrderBy::CreatedAtAsc,
                offset: Some(1),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].agent_id, agent);
        let summaries = storage
            .list_sessions_filtered(&SessionFilter {
                agent_id: Some(agent.into()),
                tags: Some(vec![tag.into()]),
                limit: Some(1),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(summaries.len(), 1);
        assert_eq!(summaries[0].agent_id, agent);

        let fact = create_test_fact("actor", "selected");
        storage
            .save_facts(agent, "actor", std::slice::from_ref(&fact))
            .await
            .unwrap();
        let mut filter = FactFilter {
            actor_id: Some("actor".into()),
            category: Some(fact.category),
            min_confidence: Some(0.85),
            min_salience: Some(0.75),
            limit: Some(1),
        };
        let facts = storage.query_facts(agent, &filter).await.unwrap();
        assert_eq!(facts.len(), 1);
        assert_eq!(facts[0].content, "selected");
        filter.min_confidence = Some(0.95);
        assert!(
            storage
                .query_facts(agent, &filter)
                .await
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn test_sqlite_exists() {
        let storage = SqliteStorage::in_memory().await.unwrap();

        assert!(!storage.exists("session-1").await.unwrap());

        storage
            .save("session-1", &create_test_snapshot().await)
            .await
            .unwrap();

        assert!(storage.exists("session-1").await.unwrap());
    }

    #[tokio::test]
    async fn test_sqlite_expire() {
        let storage = SqliteStorage::in_memory().await.unwrap();

        storage
            .save("session-1", &create_test_snapshot().await)
            .await
            .unwrap();

        let future = Utc::now() + chrono::Duration::hours(1);
        let expired = storage.expire_sessions(future).await.unwrap();
        assert_eq!(expired, 1);

        let sessions = storage.list_sessions().await.unwrap();
        assert!(sessions.is_empty());
    }

    #[tokio::test]
    async fn save_facts_rolls_back_the_batch_on_failure() {
        let storage = SqliteStorage::in_memory().await.unwrap();
        sqlx::query(
            r#"
            CREATE TRIGGER reject_fact_insert
            BEFORE INSERT ON actor_facts
            WHEN NEW.content = 'reject'
            BEGIN
                SELECT RAISE(ABORT, 'rejected fact');
            END
            "#,
        )
        .execute(&storage.pool)
        .await
        .unwrap();

        let mut accepted = create_test_fact("actor", "accepted");
        accepted.id = "accepted".to_string();
        let mut rejected = create_test_fact("actor", "reject");
        rejected.id = "rejected".to_string();

        assert!(
            storage
                .save_facts("agent", "actor", &[accepted, rejected])
                .await
                .is_err()
        );
        assert!(
            storage
                .load_facts("agent", "actor")
                .await
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn delete_actor_data_rolls_back_all_tables_on_failure() {
        let storage = SqliteStorage::in_memory().await.unwrap();
        let mut snapshot = create_test_snapshot().await;
        snapshot.agent_id = "agent".to_string();
        storage.save("session", &snapshot).await.unwrap();
        storage
            .save_metadata(
                "session",
                &SessionMetadata {
                    actor_id: Some("actor".to_string()),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        storage
            .save_facts("agent", "actor", &[create_test_fact("actor", "fact")])
            .await
            .unwrap();
        storage
            .save_relationship(
                "agent",
                "actor",
                &serde_json::json!({ "actor_name": "Actor" }),
            )
            .await
            .unwrap();
        sqlx::query(
            r#"
            CREATE TRIGGER reject_relationship_delete
            BEFORE DELETE ON actor_relationships
            WHEN OLD.agent_id = 'agent' AND OLD.actor_id = 'actor'
            BEGIN
                SELECT RAISE(ABORT, 'rejected relationship deletion');
            END
            "#,
        )
        .execute(&storage.pool)
        .await
        .unwrap();

        assert!(storage.delete_actor_data("agent", "actor").await.is_err());
        assert_eq!(storage.load_facts("agent", "actor").await.unwrap().len(), 1);
        assert!(
            storage
                .load_relationship("agent", "actor")
                .await
                .unwrap()
                .is_some()
        );
        assert!(storage.load("session").await.unwrap().is_some());
    }

    #[tokio::test]
    async fn malformed_relationship_data_fails_closed() {
        let storage = SqliteStorage::in_memory().await.unwrap();
        storage
            .save_relationship(
                "agent",
                "actor",
                &serde_json::json!({ "actor_name": "Actor" }),
            )
            .await
            .unwrap();
        sqlx::query(
            "UPDATE actor_relationships SET dimensions_json = 'not-json' WHERE agent_id = ? AND actor_id = ?",
        )
        .bind("agent")
        .bind("actor")
        .execute(&storage.pool)
        .await
        .unwrap();

        assert!(matches!(
            storage.load_relationship("agent", "actor").await,
            Err(AgentError::Persistence(message)) if message.contains("Malformed relationship dimensions")
        ));
    }

    #[tokio::test]
    async fn actor_data_remains_isolated_after_reopen() {
        let temp_dir = tempfile::TempDir::new().unwrap();
        let path = temp_dir.path().join("actor-data.sqlite");
        let path = path.to_string_lossy().into_owned();
        let records = [
            ("agent-a", "actor-1", "agent-a actor-1"),
            ("agent-a", "actor-2", "agent-a actor-2"),
            ("agent-b", "actor-1", "agent-b actor-1"),
        ];

        let storage = SqliteStorage::new(&path).await.unwrap();
        for &(agent_id, actor_id, content) in &records {
            storage
                .save_facts(agent_id, actor_id, &[create_test_fact(actor_id, content)])
                .await
                .unwrap();
            storage
                .save_relationship(
                    agent_id,
                    actor_id,
                    &serde_json::json!({ "actor_name": content }),
                )
                .await
                .unwrap();
        }
        storage.close().await;

        let storage = SqliteStorage::new(&path).await.unwrap();
        for &(agent_id, actor_id, content) in &records {
            let facts = storage.load_facts(agent_id, actor_id).await.unwrap();
            assert_eq!(facts.len(), 1);
            assert_eq!(facts[0].content, content);
            assert_eq!(facts[0].actor_id.as_deref(), Some(actor_id));

            let relationship = storage
                .load_relationship(agent_id, actor_id)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(relationship["actor_name"], content);
        }
        assert!(
            storage
                .load_facts("agent-b", "actor-2")
                .await
                .unwrap()
                .is_empty()
        );
        assert!(
            storage
                .load_relationship("agent-b", "actor-2")
                .await
                .unwrap()
                .is_none()
        );
        assert_eq!(
            storage.list_relationship_actors("agent-a").await.unwrap(),
            vec!["actor-1".to_string(), "actor-2".to_string()]
        );
    }

    #[tokio::test]
    async fn test_sqlite_get_session_info() {
        let storage = SqliteStorage::in_memory().await.unwrap();
        let snapshot = create_test_snapshot().await;

        storage.save("session-1", &snapshot).await.unwrap();

        let info = storage.get_session_info("session-1").await.unwrap();
        assert!(info.is_some());
        let info = info.unwrap();
        assert_eq!(info.session_id, "session-1");
        assert_eq!(info.agent_id, "test-agent");
        assert_eq!(info.message_count, 2);

        let not_found = storage.get_session_info("nonexistent").await.unwrap();
        assert!(not_found.is_none());
    }
}

#[cfg(all(test, feature = "sqlite"))]
mod task_lifetime_tests {
    use super::*;

    // Identical conditional operations do not make an in-memory database survive process exit.
    #[tokio::test]
    async fn task_durability_comes_from_the_actual_database() {
        let memory = SqliteStorage::in_memory().await.unwrap();
        assert!(memory.supports(StorageCapability::TaskRuns));
        assert!(!memory.supports(StorageCapability::DurableTaskRuns));
        let directory =
            std::env::temp_dir().join(format!("task-durability-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&directory).unwrap();
        let file = SqliteStorage::new(directory.join("tasks.sqlite").to_str().unwrap())
            .await
            .unwrap();
        assert!(file.supports(StorageCapability::TaskRuns));
        assert!(file.supports(StorageCapability::DurableTaskRuns));
        let synchronous: i64 = sqlx::query_scalar("PRAGMA synchronous")
            .fetch_one(&file.pool)
            .await
            .unwrap();
        assert_eq!(synchronous, 2);
        memory.close().await;
        file.close().await;
        std::fs::remove_dir_all(directory).unwrap();
    }
}
