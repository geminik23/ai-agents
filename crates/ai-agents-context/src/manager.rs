use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::RwLock;
use serde_json::{Value, json};

use ai_agents_core::{AgentError, Result};

use super::builtin::get_builtin_value;
use super::provider::ContextProvider;
use super::render::TemplateRenderer;
use super::source::{ContextSource, RefreshPolicy};

pub struct ContextManager {
    schema: HashMap<String, ContextSource>,
    values: RwLock<HashMap<String, Value>>,
    // Only values returned by once sources can cross an explicit boundary, never same-key overrides.
    once_sources: RwLock<HashMap<String, Value>>,
    revision: AtomicU64,
    providers: RwLock<HashMap<String, Arc<dyn ContextProvider>>>,
    agent_name: String,
    agent_version: String,
    renderer: TemplateRenderer,
}

impl ContextManager {
    pub fn new(
        schema: HashMap<String, ContextSource>,
        agent_name: String,
        agent_version: String,
    ) -> Self {
        Self {
            schema,
            values: RwLock::new(HashMap::new()),
            once_sources: Default::default(),
            revision: AtomicU64::new(0),
            providers: RwLock::new(HashMap::new()),
            agent_name,
            agent_version,
            renderer: TemplateRenderer::new(),
        }
    }

    /// Detect context or provider changes while the runtime prepares a new conversation outside its mutation lock.
    pub fn revision(&self) -> u64 {
        self.revision.load(Ordering::Acquire)
    }

    pub fn set(&self, key: &str, value: Value) -> Result<()> {
        self.values.write().insert(key.to_string(), value);
        self.revision.fetch_add(1, Ordering::Release);
        Ok(())
    }

    /// Write a dotted path, creating missing parents but never replacing an existing non-object parent.
    /// Every attempt invalidates prepared readers, including a rejected write or a repeated value.
    pub fn update(&self, path: &str, value: Value) -> Result<()> {
        let mut values = self.values.write();
        self.revision.fetch_add(1, Ordering::Release);
        if path.is_empty() {
            return Err(AgentError::InvalidSpec("Empty path".into()));
        }
        let Some((root_key, tail)) = path.split_once('.') else {
            values.insert(path.to_owned(), value);
            return Ok(());
        };

        // Once a parent is missing, its entire suffix is new and cannot collide with existing data.
        // Keep the same lock through insertion so a failed traversal never leaves partial changes.
        let mut current = values
            .entry(root_key.to_owned())
            .or_insert_with(|| json!({}));
        let mut prefix_len = root_key.len();
        for field in tail.split('.') {
            let parent = current.as_object_mut().ok_or_else(|| {
                AgentError::InvalidSpec(format!(
                    "Cannot set context path '{path}': '{}' is not an object",
                    &path[..prefix_len]
                ))
            })?;
            current = parent.entry(field).or_insert_with(|| json!({}));
            prefix_len += 1 + field.len();
        }
        *current = value;
        Ok(())
    }

    pub fn remove(&self, key: &str) -> Option<Value> {
        self.once_sources.write().remove(key);
        self.revision.fetch_add(1, Ordering::Release);
        self.values.write().remove(key)
    }

    pub fn get(&self, key: &str) -> Option<Value> {
        self.values.read().get(key).cloned()
    }

    pub fn get_path(&self, path: &str) -> Option<Value> {
        let values = self.values.read();
        ai_agents_core::get_dot_path_from_map(&values, path)
    }

    pub fn get_all(&self) -> HashMap<String, Value> {
        self.values.read().clone()
    }

    fn store_source(&self, key: &str, source: &ContextSource, value: Value) {
        if !matches!(source, ContextSource::Runtime { .. })
            && source.refresh_policy() == RefreshPolicy::Once
        {
            self.once_sources
                .write()
                .insert(key.to_owned(), value.clone());
        }
        self.values.write().insert(key.to_owned(), value);
        self.revision.fetch_add(1, Ordering::Release);
    }

    pub async fn refresh(&self, key: &str) -> Result<()> {
        let source = self
            .schema
            .get(key)
            .ok_or_else(|| AgentError::InvalidSpec(format!("Unknown context key: {}", key)))?;

        let value = self.resolve_source(key, source).await?;
        if let Some(v) = value {
            self.store_source(key, source, v);
        }
        Ok(())
    }

    pub async fn refresh_per_turn(&self) -> Result<()> {
        for (key, source) in &self.schema {
            if source.refresh_policy() == RefreshPolicy::PerTurn
                && let Some(value) = self.resolve_source(key, source).await?
            {
                self.store_source(key, source, value);
            }
        }
        Ok(())
    }

    pub async fn refresh_per_session(&self) -> Result<()> {
        for (key, source) in &self.schema {
            if matches!(source, ContextSource::Instructions { .. }) {
                continue;
            }
            match source.refresh_policy() {
                RefreshPolicy::PerSession | RefreshPolicy::Once => {
                    if let Some(value) = self.resolve_source(key, source).await? {
                        self.store_source(key, source, value);
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Prepare a one-shot commit without publishing partial values or passing old session data to providers.
    /// The runtime must check the revision under exclusive mutation admission before invoking the commit.
    /// Only declared once sources survive. Runtime values must be supplied again by the trusted host.
    /// Instructions keep their separate request-time binding, and per-turn sources wait for the next turn.
    pub async fn prepare_new_session(
        &self,
        initialized: bool,
        runtime_values: HashMap<String, Value>,
    ) -> Result<impl FnOnce() + '_> {
        for key in runtime_values.keys() {
            if !matches!(self.schema.get(key), Some(ContextSource::Runtime { .. })) {
                return Err(AgentError::InvalidSpec(format!(
                    "Not a runtime context key: {key}"
                )));
            }
        }
        let staged = Self::new(
            self.schema.clone(),
            self.agent_name.clone(),
            self.agent_version.clone(),
        );
        *staged.providers.write() = self.providers.read().clone();
        let mut values = runtime_values;
        if initialized {
            values.extend(self.once_sources.read().clone());
        }
        for (key, source) in &self.schema {
            if let ContextSource::Runtime {
                default: Some(default),
                ..
            } = source
            {
                values.entry(key.clone()).or_insert_with(|| default.clone());
            }
        }
        staged.restore(values);
        // Reject missing host inputs before a callback or HTTP source can see an incomplete tenant scope.
        staged.validate()?;
        for policy in [RefreshPolicy::Once, RefreshPolicy::PerSession] {
            if initialized && policy == RefreshPolicy::Once {
                continue;
            }
            for (key, source) in &self.schema {
                if !matches!(
                    source,
                    ContextSource::Runtime { .. } | ContextSource::Instructions { .. }
                ) && source.refresh_policy() == policy
                {
                    staged.refresh(key).await?;
                }
            }
        }
        let prepared = staged.values.into_inner();
        let once = staged.once_sources.into_inner();
        Ok(move || {
            if !initialized {
                *self.once_sources.write() = once;
            }
            self.restore(prepared);
        })
    }

    pub async fn initialize(&self) -> Result<()> {
        for (key, source) in &self.schema {
            if matches!(source, ContextSource::Instructions { .. }) {
                continue;
            }
            if let ContextSource::Runtime { default, .. } = source {
                if let Some(default_value) = default
                    && !self.values.read().contains_key(key)
                {
                    self.values
                        .write()
                        .insert(key.clone(), default_value.clone());
                }
            } else if let Some(value) = self.resolve_source(key, source).await? {
                self.store_source(key, source, value);
            }
        }
        Ok(())
    }

    /// Resolves a complete, bounded instruction projection without storing it in ordinary context.
    /// A configured source requires a live host provider; serialized names alone cannot read files.
    pub async fn instruction_snapshot(&self) -> Result<Option<String>> {
        self.instruction_snapshot_for_task(false).await
    }

    /// Requires explicit effect-free, cancellation-safe provider participation for autonomous task work.
    pub async fn instruction_snapshot_for_task(&self, task: bool) -> Result<Option<String>> {
        if !self.has_instruction_sources() {
            return Ok(None);
        }
        tokio::time::timeout(
            std::time::Duration::from_secs(15),
            self.resolve_instruction_snapshot(task),
        )
        .await
        .map_err(|_| {
            AgentError::InstructionUnavailable("instruction preparation timed out".into())
        })?
    }

    // Builds one complete replacement and never publishes a partial result when any source fails.
    async fn resolve_instruction_snapshot(&self, task: bool) -> Result<Option<String>> {
        const MAX_SOURCES: usize = 32;
        const MAX_BYTES: usize = 256 * 1024;
        let mut sources: Vec<_> = self
            .schema
            .iter()
            .filter_map(|(key, source)| match source {
                ContextSource::Instructions { name } => Some((key, name)),
                _ => None,
            })
            .collect();
        if sources.len() > MAX_SOURCES {
            return Err(AgentError::InstructionUnavailable(
                "too many instruction sources".into(),
            ));
        }
        sources.sort_by(|a, b| a.0.cmp(b.0));
        let mut snapshot = String::new();
        for (key, name) in sources {
            let provider = self.providers.read().get(name).cloned().ok_or_else(|| {
                AgentError::InstructionUnavailable(
                    "host instruction provider is not installed".into(),
                )
            })?;
            if task && !provider.task_instruction_safe() {
                return Err(AgentError::InstructionUnavailable(
                    "instruction provider lacks task-safe participation".into(),
                ));
            }
            // Instruction authority comes from the installed host binding, not mutable model context.
            let value = provider.get(key, &Value::Null).await.map_err(|_| {
                AgentError::InstructionUnavailable("host instruction provider failed".into())
            })?;
            let content = value.as_str().ok_or_else(|| {
                AgentError::InstructionUnavailable(
                    "instruction provider must return a string".into(),
                )
            })?;
            if snapshot
                .len()
                .saturating_add(content.len())
                .saturating_add(1)
                > MAX_BYTES
            {
                return Err(AgentError::InstructionUnavailable(
                    "instruction snapshot exceeds the byte limit".into(),
                ));
            }
            if !snapshot.is_empty() && !content.is_empty() {
                snapshot.push('\n');
            }
            snapshot.push_str(content);
        }
        Ok(self.has_instruction_sources().then_some(snapshot))
    }

    /// Reports whether the configured agent requires host-bound instruction preparation.
    pub fn has_instruction_sources(&self) -> bool {
        self.schema
            .values()
            .any(|source| matches!(source, ContextSource::Instructions { .. }))
    }

    /// Returns deterministic source declarations for restoration binding without exposing instruction text.
    pub fn instruction_source_bindings(&self) -> std::collections::BTreeMap<String, String> {
        self.schema
            .iter()
            .filter_map(|(key, source)| match source {
                ContextSource::Instructions { name } => Some((key.clone(), name.clone())),
                _ => None,
            })
            .collect()
    }

    /// Refuses task reconstruction without live, explicitly task-safe instruction providers.
    pub fn validate_task_instruction_bindings(&self) -> Result<()> {
        let providers = self.providers.read();
        if self.instruction_source_bindings().values().any(|name| {
            providers
                .get(name)
                .is_none_or(|provider| !provider.task_instruction_safe())
        }) {
            return Err(AgentError::InstructionUnavailable(
                "task-safe host instruction provider is not installed".into(),
            ));
        }
        Ok(())
    }

    pub fn register_provider(&self, name: &str, provider: Arc<dyn ContextProvider>) {
        self.providers.write().insert(name.to_string(), provider);
        self.revision.fetch_add(1, Ordering::Release);
    }

    /// Checks required runtime keys for top-level presence, including values supplied by defaults.
    /// Nested shape, null values, and fresh host injection are not validated.
    pub fn validate(&self) -> Result<()> {
        for (key, source) in &self.schema {
            if source.is_required() && !self.values.read().contains_key(key) {
                return Err(AgentError::InvalidSpec(format!(
                    "Required context '{}' not provided",
                    key
                )));
            }
        }
        Ok(())
    }

    pub fn snapshot(&self) -> HashMap<String, Value> {
        self.values.read().clone()
    }

    pub fn restore(&self, snapshot: HashMap<String, Value>) {
        *self.values.write() = snapshot;
        self.revision.fetch_add(1, Ordering::Release);
    }

    async fn resolve_source(&self, key: &str, source: &ContextSource) -> Result<Option<Value>> {
        match source {
            ContextSource::Runtime { default, .. } => Ok(default.clone()),

            ContextSource::Builtin { source: src, .. } => Ok(Some(get_builtin_value(
                src,
                &self.agent_name,
                &self.agent_version,
            ))),

            ContextSource::File { path, fallback, .. } => {
                let current_context = self.get_all();
                let resolved_path = self.renderer.render_path(path, &current_context)?;

                match tokio::fs::read_to_string(&resolved_path).await {
                    Ok(content) => Ok(Some(Value::String(content))),
                    Err(_) => {
                        if let Some(fb) = fallback {
                            let fallback_path = self.renderer.render_path(fb, &current_context)?;
                            match tokio::fs::read_to_string(&fallback_path).await {
                                Ok(content) => Ok(Some(Value::String(content))),
                                Err(_) => Ok(None),
                            }
                        } else {
                            Ok(None)
                        }
                    }
                }
            }

            #[cfg(feature = "http-context")]
            ContextSource::Http {
                url,
                method,
                headers,
                timeout_ms,
                fallback,
                ..
            } => {
                let current_context = self.get_all();
                let resolved_url = self.renderer.render(url, &current_context)?;

                let client = reqwest::Client::new();
                let mut request = match method.to_uppercase().as_str() {
                    "POST" => client.post(&resolved_url),
                    "PUT" => client.put(&resolved_url),
                    "DELETE" => client.delete(&resolved_url),
                    _ => client.get(&resolved_url),
                };

                for (k, v) in headers {
                    let resolved_value = self.renderer.render(v, &current_context)?;
                    request = request.header(k, resolved_value);
                }

                if let Some(timeout) = timeout_ms {
                    request = request.timeout(std::time::Duration::from_millis(*timeout));
                }

                match request.send().await {
                    Ok(response) => {
                        if response.status().is_success() {
                            match response.json::<Value>().await {
                                Ok(json) => Ok(Some(json)),
                                Err(_) => Ok(fallback.clone()),
                            }
                        } else {
                            Ok(fallback.clone())
                        }
                    }
                    Err(_) => Ok(fallback.clone()),
                }
            }

            #[cfg(not(feature = "http-context"))]
            ContextSource::Http { fallback, .. } => {
                // HTTP context sources require the "http-context" feature
                tracing::warn!(
                    "HTTP context source requested but 'http-context' feature is not enabled"
                );
                Ok(fallback.clone())
            }

            ContextSource::Env { name } => Ok(std::env::var(name).ok().map(Value::String)),

            ContextSource::Instructions { .. } => Err(AgentError::Config(
                "instruction sources are prepared only for supported model requests".into(),
            )),

            ContextSource::Callback { name, .. } => {
                // Clone the provider to avoid holding the lock across await
                let provider = {
                    let providers = self.providers.read();
                    providers.get(name).cloned()
                };
                if let Some(provider) = provider {
                    let current_context = json!(self.get_all());
                    Ok(Some(provider.get(key, &current_context).await?))
                } else {
                    Ok(None)
                }
            }
        }
    }

    pub fn schema(&self) -> &HashMap<String, ContextSource> {
        &self.schema
    }
}

#[cfg(test)]
mod tests {
    use super::super::source::BuiltinSource;
    use super::*;

    struct InstructionFixture;

    #[async_trait::async_trait]
    impl ContextProvider for InstructionFixture {
        async fn get(&self, _: &str, context: &Value) -> Result<Value> {
            assert!(context.is_null());
            Ok(json!("advisory instruction"))
        }
    }

    #[tokio::test]
    async fn instructions_require_live_provider_and_do_not_enter_context_snapshot() {
        let schema = HashMap::from([(
            "rules".into(),
            ContextSource::Instructions {
                name: "host".into(),
            },
        )]);
        let manager = ContextManager::new(schema, "test".into(), "1".into());
        manager.initialize().await.unwrap();
        manager.refresh_per_session().await.unwrap();
        assert!(manager.instruction_snapshot().await.is_err());
        manager.register_provider("host", Arc::new(InstructionFixture));
        assert_eq!(
            manager.instruction_snapshot().await.unwrap().as_deref(),
            Some("advisory instruction")
        );
        assert!(!manager.snapshot().contains_key("rules"));
        assert!(manager.refresh("rules").await.is_err());
    }

    #[tokio::test]
    async fn new_session_only_preserves_source_values_and_publishes_on_commit() {
        let schema = HashMap::from([
            (
                "stable".into(),
                ContextSource::Builtin {
                    source: BuiltinSource::Session,
                    refresh: RefreshPolicy::Once,
                },
            ),
            (
                "visit".into(),
                ContextSource::Builtin {
                    source: BuiltinSource::Session,
                    refresh: RefreshPolicy::PerSession,
                },
            ),
            (
                "turn".into(),
                ContextSource::Builtin {
                    source: BuiltinSource::Session,
                    refresh: RefreshPolicy::PerTurn,
                },
            ),
            (
                "rules".into(),
                ContextSource::Instructions {
                    name: "host".into(),
                },
            ),
        ]);
        let manager = ContextManager::new(schema, "test".into(), "1".into());
        let commit = manager
            .prepare_new_session(false, HashMap::new())
            .await
            .unwrap();
        assert!(manager.snapshot().is_empty());
        commit();
        let stable = manager.get("stable").unwrap();
        let visit = manager.get("visit").unwrap();
        assert_eq!(manager.snapshot().len(), 2);
        manager.set("stable", json!("host override")).unwrap();
        assert!(
            manager
                .prepare_new_session(true, HashMap::from([("rules".into(), json!(true))]))
                .await
                .is_err()
        );
        let commit = manager
            .prepare_new_session(true, HashMap::new())
            .await
            .unwrap();
        assert_eq!(manager.get("stable"), Some(json!("host override")));
        commit();
        assert_eq!(manager.get("stable"), Some(stable));
        assert_ne!(manager.get("visit"), Some(visit));
        assert!(manager.get("turn").is_none());
        assert!(manager.get("rules").is_none());
    }

    #[test]
    fn test_set_and_get() {
        let manager = ContextManager::new(HashMap::new(), "Test".into(), "1.0".into());
        manager.set("user", json!({"name": "Alice"})).unwrap();
        let user = manager.get("user").unwrap();
        assert_eq!(user.get("name").unwrap(), "Alice");
    }

    #[test]
    fn test_update_nested() {
        let manager = ContextManager::new(HashMap::new(), "Test".into(), "1.0".into());
        manager.set("user", json!({"name": "Alice"})).unwrap();
        manager.update("user.tier", json!("premium")).unwrap();
        let user = manager.get("user").unwrap();
        assert_eq!(user.get("tier").unwrap(), "premium");
        assert_eq!(user.get("name").unwrap(), "Alice");
    }

    #[test]
    fn dotted_updates_reject_every_non_object_parent_without_mutation() {
        for parent in [
            json!("private-old-value"),
            json!(7),
            json!(false),
            json!([]),
            Value::Null,
        ] {
            for prefix in ["item", "item.price", "item.price.usd"] {
                let manager = ContextManager::new(HashMap::new(), "Quote".into(), "1".into());
                manager.update(prefix, parent.clone()).unwrap();
                let before = manager.snapshot();
                let revision = manager.revision();
                for suffix in ["total", "line.total"] {
                    let path = format!("{prefix}.{suffix}");
                    let error = manager
                        .update(&path, json!("private-new-value"))
                        .unwrap_err();
                    assert!(matches!(error, AgentError::InvalidSpec(_)));
                    let message = error.to_string();
                    assert!(
                        message.contains(&path) && message.contains(&format!("'{prefix}'")),
                        "{message}"
                    );
                    assert!(!message.contains("private-"));
                    assert_eq!(manager.snapshot(), before);
                    assert_eq!(manager.get_path(&path), None);
                }
                assert_eq!(manager.revision(), revision + 2);
                manager.update(prefix, json!({"currency":"won"})).unwrap();
                let path = format!("{prefix}.total");
                for _ in 0..2 {
                    manager.update(&path, json!(12)).unwrap();
                    assert_eq!(manager.get_path(&path), Some(json!(12)));
                    assert_eq!(
                        manager.get_path(prefix),
                        Some(json!({"currency":"won","total":12}))
                    );
                }
                assert_eq!(manager.revision(), revision + 5);
            }
        }
    }

    #[test]
    fn dotted_updates_preserve_literal_keys_and_readable_empty_segments() {
        let manager = ContextManager::new(HashMap::new(), "Example".into(), "1".into());
        manager.set("item.total", json!(8)).unwrap();
        manager.update("item.total", json!(7)).unwrap();
        assert_eq!(manager.remove("item.total"), Some(json!(8)));
        assert_eq!(manager.remove("item.total"), None);
        assert_eq!(manager.get_path("item.total"), Some(json!(7)));
        for path in [".leading", "inner..leaf", "trailing."] {
            manager.update(path, json!("ok")).unwrap();
            assert_eq!(manager.get_path(path), Some(json!("ok")));
        }
        manager.set("", json!("literal")).unwrap();
        let revision = manager.revision();
        assert!(manager.update("", json!(0)).is_err());
        assert_eq!(manager.get(""), Some(json!("literal")));
        assert_eq!(manager.revision(), revision + 1);
    }

    #[tokio::test]
    async fn rejected_dotted_update_preserves_once_source_for_the_next_session() {
        let schema = HashMap::from([(
            "session".into(),
            ContextSource::Builtin {
                source: BuiltinSource::Session,
                refresh: RefreshPolicy::Once,
            },
        )]);
        let manager = ContextManager::new(schema, "Example".into(), "1".into());
        manager.initialize().await.unwrap();
        let original = manager.get("session").unwrap();
        manager.set("session", json!(null)).unwrap();
        assert!(manager.update("session.color", json!("blue")).is_err());
        assert_eq!(manager.get("session"), Some(Value::Null));
        manager
            .prepare_new_session(true, HashMap::new())
            .await
            .unwrap()();
        assert_eq!(manager.get("session"), Some(original));
    }

    #[test]
    fn test_get_path() {
        let manager = ContextManager::new(HashMap::new(), "Test".into(), "1.0".into());
        manager
            .set("user", json!({"preferences": {"theme": "dark"}}))
            .unwrap();
        let theme = manager.get_path("user.preferences.theme").unwrap();
        assert_eq!(theme, "dark");
    }

    #[test]
    fn test_snapshot_restore() {
        let manager = ContextManager::new(HashMap::new(), "Test".into(), "1.0".into());
        manager.set("key1", json!("value1")).unwrap();
        manager.set("key2", json!(42)).unwrap();

        let snapshot = manager.snapshot();
        assert_eq!(snapshot.len(), 2);

        let manager2 = ContextManager::new(HashMap::new(), "Test".into(), "1.0".into());
        manager2.restore(snapshot);
        assert_eq!(manager2.get("key1").unwrap(), "value1");
        assert_eq!(manager2.get("key2").unwrap(), 42);
    }

    #[test]
    fn test_validate_required() {
        let mut schema = HashMap::new();
        schema.insert(
            "user".into(),
            ContextSource::Runtime {
                required: true,
                schema: None,
                default: None,
            },
        );

        let manager = ContextManager::new(schema, "Test".into(), "1.0".into());
        assert!(manager.validate().is_err());

        manager.set("user", json!({"name": "Alice"})).unwrap();
        assert!(manager.validate().is_ok());
    }

    #[test]
    fn test_validate_required_only_checks_top_level_presence() {
        let schema = HashMap::from([(
            "voice".to_string(),
            ContextSource::Runtime {
                required: true,
                schema: Some(json!({"brief": "string"})),
                default: None,
            },
        )]);
        let manager = ContextManager::new(schema, "Test".into(), "1.0".into());

        assert!(manager.validate().is_err());
        manager.set("voice", Value::Null).unwrap();
        assert!(manager.validate().is_ok());
        manager.set("voice", json!({})).unwrap();
        assert!(manager.validate().is_ok());
    }

    #[tokio::test]
    async fn test_builtin_datetime() {
        let mut schema = HashMap::new();
        schema.insert(
            "time".into(),
            ContextSource::Builtin {
                source: BuiltinSource::Datetime,
                refresh: RefreshPolicy::PerTurn,
            },
        );

        let manager = ContextManager::new(schema, "Test".into(), "1.0".into());
        manager.initialize().await.unwrap();

        let time = manager.get("time").unwrap();
        assert!(time.get("date").is_some());
        assert!(time.get("time").is_some());
    }

    #[tokio::test]
    async fn test_env_source() {
        // SAFETY: This test runs single-threaded and no other code accesses this env var
        unsafe {
            std::env::set_var("TEST_CONTEXT_VAR", "test_value");
        }

        let mut schema = HashMap::new();
        schema.insert(
            "test_env".into(),
            ContextSource::Env {
                name: "TEST_CONTEXT_VAR".into(),
            },
        );

        let manager = ContextManager::new(schema, "Test".into(), "1.0".into());
        manager.initialize().await.unwrap();

        let value = manager.get("test_env").unwrap();
        assert_eq!(value, "test_value");
    }

    #[tokio::test]
    async fn test_runtime_default() {
        let mut schema = HashMap::new();
        schema.insert(
            "settings".into(),
            ContextSource::Runtime {
                required: false,
                schema: None,
                default: Some(json!({"theme": "light"})),
            },
        );

        let manager = ContextManager::new(schema, "Test".into(), "1.0".into());
        manager.initialize().await.unwrap();

        let settings = manager.get("settings").unwrap();
        assert_eq!(settings.get("theme").unwrap(), "light");
    }
}
