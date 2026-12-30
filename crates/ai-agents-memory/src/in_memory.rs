use std::sync::Arc;

use async_trait::async_trait;
use parking_lot::RwLock;

use ai_agents_core::{ChatMessage, MemorySnapshot, Result};

use super::Memory;
use super::native::NativeRetentionInspection;

pub struct InMemoryStore {
    messages: Arc<RwLock<Vec<ChatMessage>>>,
    max_messages: usize,
}

impl InMemoryStore {
    // Validate native groups and the complete eviction boundary before touching the live store.
    fn prepare_messages(&self, snapshot: MemorySnapshot) -> Result<Vec<ChatMessage>> {
        if !snapshot.incomplete_native_exchanges.is_empty()
            || super::native::has_legacy_incomplete_summary(snapshot.summary.as_deref())
        {
            return Err(ai_agents_core::AgentError::MemoryError(
                "in-memory store cannot restore retained incomplete native observations"
                    .to_string(),
            ));
        }
        let mut prospective = snapshot.messages;
        let evict_count = Self::bounded_eviction_count(&prospective, self.max_messages)?;
        prospective.drain(..evict_count);
        Ok(prospective)
    }

    pub fn new(max_messages: usize) -> Self {
        Self {
            messages: Arc::new(RwLock::new(Vec::new())),
            max_messages,
        }
    }

    pub fn max_messages(&self) -> usize {
        self.max_messages
    }

    // Computes the complete prefix that can be removed before mutating the store.
    fn bounded_eviction_count(messages: &[ChatMessage], max_messages: usize) -> Result<usize> {
        let inspection = NativeRetentionInspection::inspect(messages)?;
        let required = messages.len().saturating_sub(max_messages);
        if required == 0 {
            return Ok(0);
        }
        inspection
            .safe_prefix_len_between(required, messages.len())
            .filter(|count| inspection.incomplete_suffix_start().is_none_or(|start| *count <= start))
            .ok_or_else(|| {
                ai_agents_core::AgentError::MemoryError(
                    "message limit cannot preserve the protected signed native exchange or unsigned batch".to_string(),
                )
            })
    }
}

impl Clone for InMemoryStore {
    fn clone(&self) -> Self {
        Self {
            messages: Arc::clone(&self.messages),
            max_messages: self.max_messages,
        }
    }
}

#[async_trait]
impl ai_agents_core::Memory for InMemoryStore {
    async fn add_message(&self, message: ChatMessage) -> Result<()> {
        let mut messages = self.messages.write();
        let mut prospective = messages.clone();
        prospective.push(message);
        let evict_count = Self::bounded_eviction_count(&prospective, self.max_messages)?;
        prospective.drain(..evict_count);
        *messages = prospective;

        Ok(())
    }

    async fn get_messages(&self, limit: Option<usize>) -> Result<Vec<ChatMessage>> {
        let messages = self.messages.read();
        match limit {
            Some(n) => {
                let start = messages.len().saturating_sub(n);
                Ok(messages[start..].to_vec())
            }
            None => Ok(messages.clone()),
        }
    }

    async fn clear(&self) -> Result<()> {
        self.messages.write().clear();
        Ok(())
    }

    fn len(&self) -> usize {
        self.messages.read().len()
    }

    async fn restore(&self, snapshot: MemorySnapshot) -> Result<()> {
        let prospective = self.prepare_messages(snapshot)?;
        let mut messages = self.messages.write();
        *messages = prospective;
        Ok(())
    }

    async fn evict_oldest(&self, count: usize) -> Result<Vec<ChatMessage>> {
        let mut messages = self.messages.write();
        let requested = count.min(messages.len());
        let inspection = NativeRetentionInspection::inspect(&messages)?;
        let evict_count = if requested == 0 {
            0
        } else {
            inspection
                .safe_prefix_len_between(requested, messages.len())
                .filter(|count| inspection.incomplete_suffix_start().is_none_or(|start| *count <= start))
                .ok_or_else(|| {
                    ai_agents_core::AgentError::MemoryError(
                        "eviction would split the protected signed native exchange or unsigned batch".to_string(),
                    )
                })?
        };
        let evicted: Vec<ChatMessage> = messages.drain(..evict_count).collect();
        Ok(evicted)
    }
}

#[async_trait]
impl Memory for InMemoryStore {
    fn prepare_session_restore(
        &self,
        snapshot: &MemorySnapshot,
    ) -> Result<Option<super::SessionRestoreCommit<'_>>> {
        let messages = self.prepare_messages(snapshot.clone())?;
        Ok(Some(Box::new(move || *self.messages.write() = messages)))
    }

    async fn trim_to_budget(&self, budget: u32) -> Result<usize> {
        super::trim_stored_prefix(&mut self.messages.write(), 0, budget)
    }

    fn try_clear_for_new_session(&self) -> Result<()> {
        self.messages.write().clear();
        Ok(())
    }

    /// This store preserves message metadata and performs no internal provider work.
    fn supports_task_admission(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ai_agents_core::{
        Memory as CoreMemory, NativeCallBinding, NativeProviderState, NativeProviderTarget, Role,
        ToolCall, encode_native_tool_call_markers, encode_native_tool_result_marker,
    };

    fn make_message(content: &str) -> ChatMessage {
        ChatMessage {
            provenance: None,
            role: Role::User,
            content: content.to_string(),
            name: None,
            timestamp: None,
        }
    }

    fn signed_exchange(exchange_id: &str) -> (ChatMessage, ChatMessage) {
        let call = ToolCall {
            id: format!("{exchange_id}-call"),
            name: "lookup".to_string(),
            arguments: serde_json::json!({"query":"fixture"}),
        };
        let state = NativeProviderState::new(
            exchange_id,
            "google",
            "generateContent",
            NativeProviderTarget::new("https://example.invalid/v1beta/", "fixture-model").unwrap(),
            serde_json::json!({
                "role":"model",
                "parts":[{
                    "functionCall":{"name":"lookup","args":{"query":"fixture"}},
                    "thoughtSignature":"fixture-signature"
                }]
            }),
            vec![NativeCallBinding::new(&call.id, 0).unwrap()],
        )
        .unwrap();
        (
            ChatMessage::assistant(
                encode_native_tool_call_markers(std::slice::from_ref(&call), Some(&state)).unwrap(),
            ),
            ChatMessage::function(
                "lookup",
                encode_native_tool_result_marker(&call, serde_json::json!({"ok":true})).unwrap(),
            ),
        )
    }

    #[tokio::test]
    async fn unsupported_incomplete_snapshot_restore_is_rejected_before_mutation() {
        let store = InMemoryStore::new(10);
        store
            .add_message(make_message("preserve existing"))
            .await
            .unwrap();
        let before = serde_json::to_value(store.snapshot().await.unwrap()).unwrap();
        let structured = MemorySnapshot::new(vec![make_message("replace")])
            .with_incomplete_native_exchanges(vec![ai_agents_core::IncompleteNativeExchange {
                run_id: None,
                exchange_id: Some("exchange".into()),
                missing_result_ids: vec!["call".into()],
                unverified_legacy: false,
            }]);
        assert!(store.restore(structured).await.is_err());
        let legacy = MemorySnapshot::default().with_summary(
            r#"old
{"description":"final execution result was not recorded","missing_result_ids":["call"],"native_exchange_status":"incomplete"}"#.into(),
        );
        assert!(store.restore(legacy).await.is_err());
        assert_eq!(
            serde_json::to_value(store.snapshot().await.unwrap()).unwrap(),
            before
        );
    }

    #[tokio::test]
    async fn ended_incomplete_signed_turn_cannot_be_evicted_by_capacity_or_explicit_request() {
        let store = InMemoryStore::new(4);
        let (call, _) = signed_exchange("ended-incomplete");
        for message in [
            make_message("original"),
            call,
            ChatMessage::assistant("finished without a recorded tool result"),
            make_message("next"),
        ] {
            store.add_message(message).await.unwrap();
        }
        let before = serde_json::to_value(store.snapshot().await.unwrap()).unwrap();
        assert!(store.add_message(make_message("overflow")).await.is_err());
        assert!(store.evict_oldest(1).await.is_err());
        assert_eq!(
            serde_json::to_value(store.snapshot().await.unwrap()).unwrap(),
            before
        );
    }

    // Unsigned native batches still require exact call/result correlation even though they carry no signed replay state.
    fn unsigned_batch() -> (ChatMessage, ChatMessage, ChatMessage) {
        let first = ToolCall {
            id: "one".into(),
            name: "lookup".into(),
            arguments: serde_json::json!({}),
        };
        let second = ToolCall {
            id: "two".into(),
            name: "lookup".into(),
            arguments: serde_json::json!({}),
        };
        let call = ChatMessage::assistant(
            encode_native_tool_call_markers(&[first.clone(), second.clone()], None).unwrap(),
        );
        let first_result = ChatMessage::function(
            "lookup",
            encode_native_tool_result_marker(&first, serde_json::json!({"ok":true})).unwrap(),
        );
        let second_result = ChatMessage::function(
            "lookup",
            encode_native_tool_result_marker(&second, serde_json::json!({"ok":true})).unwrap(),
        );
        (call, first_result, second_result)
    }

    // A bounded store must remove a completed unsigned batch as a unit instead of sending orphan results to the next provider.
    #[tokio::test]
    async fn unsigned_eviction_keeps_call_and_result_history_structurally_valid() {
        let store = InMemoryStore::new(5);
        let (call, first, second) = unsigned_batch();
        for message in [
            make_message("objective"),
            call,
            first,
            second,
            ChatMessage::assistant("done"),
            make_message("next"),
            make_message("more"),
        ] {
            store.add_message(message).await.unwrap();
            ai_agents_core::inspect_native_history(&store.get_messages(None).await.unwrap())
                .unwrap();
        }
        let kept = store.get_messages(None).await.unwrap();
        assert_eq!(kept.len(), 3);
        assert_eq!(kept[0].content, "done");
        let snapshot = MemorySnapshot {
            messages: kept.clone(),
            ..Default::default()
        };
        let restored = InMemoryStore::new(3);
        restored.restore(snapshot).await.unwrap();
        ai_agents_core::inspect_native_history(&restored.get_messages(None).await.unwrap())
            .unwrap();
    }

    // The currently active batch cannot be evicted to make room for its results; refusal preserves the prior snapshot.
    #[tokio::test]
    async fn unsigned_active_batch_rejects_an_insufficient_capacity_atomically() {
        let store = InMemoryStore::new(2);
        let (call, first, second) = unsigned_batch();
        store.add_message(call).await.unwrap();
        store.add_message(first).await.unwrap();
        let before = store.get_messages(None).await.unwrap();
        assert!(store.add_message(second).await.is_err());
        assert_eq!(
            serde_json::to_value(store.get_messages(None).await.unwrap()).unwrap(),
            serde_json::to_value(&before).unwrap()
        );
        ai_agents_core::inspect_native_history(&before).unwrap();
    }

    #[tokio::test]
    async fn test_add_and_get_messages() {
        let store = InMemoryStore::new(10);

        store.add_message(make_message("hello")).await.unwrap();
        store.add_message(make_message("world")).await.unwrap();

        let messages = store.get_messages(None).await.unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].content, "hello");
        assert_eq!(messages[1].content, "world");
    }

    #[tokio::test]
    async fn test_max_messages_limit() {
        let store = InMemoryStore::new(3);

        for i in 0..5 {
            store
                .add_message(make_message(&format!("msg{}", i)))
                .await
                .unwrap();
        }

        let messages = store.get_messages(None).await.unwrap();
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[0].content, "msg2");
        assert_eq!(messages[1].content, "msg3");
        assert_eq!(messages[2].content, "msg4");
    }

    #[tokio::test]
    async fn test_get_messages_with_limit() {
        let store = InMemoryStore::new(10);

        for i in 0..5 {
            store
                .add_message(make_message(&format!("msg{}", i)))
                .await
                .unwrap();
        }

        let messages = store.get_messages(Some(2)).await.unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].content, "msg3");
        assert_eq!(messages[1].content, "msg4");
    }

    #[tokio::test]
    async fn test_clear() {
        let store = InMemoryStore::new(10);

        store.add_message(make_message("test")).await.unwrap();
        assert!(!store.is_empty());

        store.clear().await.unwrap();
        assert!(store.is_empty());
    }

    #[tokio::test]
    async fn test_clone_shares_state() {
        let store1 = InMemoryStore::new(10);
        let store2 = store1.clone();

        store1
            .add_message(make_message("from store1"))
            .await
            .unwrap();

        let messages = store2.get_messages(None).await.unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].content, "from store1");
    }

    #[tokio::test]
    async fn test_snapshot_restore() {
        let store = InMemoryStore::new(10);
        store.add_message(make_message("msg1")).await.unwrap();
        store.add_message(make_message("msg2")).await.unwrap();

        let snapshot = store.snapshot().await.unwrap();
        assert_eq!(snapshot.messages.len(), 2);

        store.clear().await.unwrap();
        assert!(store.is_empty());

        store.restore(snapshot).await.unwrap();
        let messages = store.get_messages(None).await.unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].content, "msg1");
    }

    #[tokio::test]
    async fn test_evict_oldest() {
        let store = InMemoryStore::new(10);
        for i in 0..5 {
            store
                .add_message(make_message(&format!("msg{}", i)))
                .await
                .unwrap();
        }

        let evicted = store.evict_oldest(2).await.unwrap();
        assert_eq!(evicted.len(), 2);
        assert_eq!(evicted[0].content, "msg0");
        assert_eq!(evicted[1].content, "msg1");

        let remaining = store.get_messages(None).await.unwrap();
        assert_eq!(remaining.len(), 3);
        assert_eq!(remaining[0].content, "msg2");
    }

    #[tokio::test]
    async fn signed_add_rejects_limit_that_would_split_protected_turn_atomically() {
        let store = InMemoryStore::new(2);
        let (assistant, result) = signed_exchange("active-add");
        store
            .add_message(make_message("current user"))
            .await
            .unwrap();
        store.add_message(assistant.clone()).await.unwrap();

        let error = store.add_message(result).await.unwrap_err();

        assert!(
            error
                .to_string()
                .contains("protected signed native exchange")
        );
        let retained = store.get_messages(None).await.unwrap();
        assert_eq!(retained.len(), 2);
        assert_eq!(retained[0].content, "current user");
        assert_eq!(retained[1].content, assistant.content);
    }

    #[tokio::test]
    async fn signed_add_evicts_completed_past_turn_as_one_group() {
        let store = InMemoryStore::new(3);
        let (assistant, result) = signed_exchange("past-add");
        store.add_message(make_message("old user")).await.unwrap();
        store.add_message(assistant).await.unwrap();
        store.add_message(result).await.unwrap();

        store.add_message(make_message("new user")).await.unwrap();

        let retained = store.get_messages(None).await.unwrap();
        assert_eq!(retained.len(), 1);
        assert_eq!(retained[0].content, "new user");
    }

    #[tokio::test]
    async fn signed_restore_failure_leaves_existing_history_unchanged() {
        let store = InMemoryStore::new(2);
        store.add_message(make_message("existing")).await.unwrap();
        let (assistant, result) = signed_exchange("restore-active");
        let snapshot = MemorySnapshot::new(vec![make_message("restored user"), assistant, result]);

        let error = store.restore(snapshot).await.unwrap_err();

        assert!(
            error
                .to_string()
                .contains("protected signed native exchange")
        );
        let retained = store.get_messages(None).await.unwrap();
        assert_eq!(retained.len(), 1);
        assert_eq!(retained[0].content, "existing");
    }

    #[tokio::test]
    async fn signed_eviction_expands_to_complete_past_turn() {
        let store = InMemoryStore::new(10);
        let (assistant, result) = signed_exchange("past-evict");
        store.add_message(make_message("old user")).await.unwrap();
        store.add_message(assistant).await.unwrap();
        store.add_message(result).await.unwrap();
        store.add_message(make_message("new user")).await.unwrap();

        let evicted = store.evict_oldest(1).await.unwrap();

        assert_eq!(evicted.len(), 3);
        let retained = store.get_messages(None).await.unwrap();
        assert_eq!(retained.len(), 1);
        assert_eq!(retained[0].content, "new user");
    }

    #[tokio::test]
    async fn signed_eviction_rejects_protected_turn_without_mutation() {
        let store = InMemoryStore::new(10);
        let (assistant, result) = signed_exchange("active-evict");
        store
            .add_message(make_message("current user"))
            .await
            .unwrap();
        store.add_message(assistant).await.unwrap();
        store.add_message(result).await.unwrap();

        let before = store.get_messages(None).await.unwrap();
        let error = store.evict_oldest(1).await.unwrap_err();

        assert!(
            error
                .to_string()
                .contains("protected signed native exchange")
        );
        let after = store.get_messages(None).await.unwrap();
        assert_eq!(
            after
                .iter()
                .map(|message| &message.content)
                .collect::<Vec<_>>(),
            before
                .iter()
                .map(|message| &message.content)
                .collect::<Vec<_>>()
        );
    }
}
