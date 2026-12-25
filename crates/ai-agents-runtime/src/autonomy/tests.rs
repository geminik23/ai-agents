use super::*;
use ai_agents_core::{
    AgentError, AgentSnapshot, AgentStorage, ChatMessage, NativeCallBinding, NativeProviderState,
    NativeProviderTarget, Role, ToolCall, encode_native_tool_call_markers,
    encode_native_tool_result_marker,
};
use ai_agents_tools::{TodoItem, TodoStatus, TodoStore};
use serde_json::json;
use std::sync::Arc;

// Fixture configuration identity is host-owned and immutable, not a mutable profile name.
pub(super) fn checkpoint(run_id: &str) -> TaskRunSnapshot {
    let runtime = TaskRuntimeCheckpoint::between_turns(AgentSnapshot::new("agent".into())).unwrap();
    let profile = resolve_profile(
        &AutonomyConfig::default(),
        AutonomyScope::Task,
        None,
        None,
        None,
        None,
        &AutonomyHostCeilings {
            max_turns: Some(30),
            max_active_time_seconds: Some(900),
            max_llm_calls: Some(60),
            max_tool_calls: Some(120),
            max_command_calls: Some(10),
            ..Default::default()
        },
    )
    .unwrap();
    let payload =
        TaskCheckpointPayload::new("objective".into(), "config-v1".into(), &profile, runtime);
    let now = chrono::Utc::now();
    payload
        .bind(TaskRunSnapshot {
            schema_version: TASK_RUN_SCHEMA_VERSION,
            key: TaskRunKey {
                agent_id: "agent".into(),
                run_id: run_id.into(),
            },
            actor_id: None,
            revision: 0,
            status: TaskRunStatus::Paused,
            owner_token: None,
            cancel_requested: false,
            created_at: now,
            updated_at: now,
            payload: json!({}),
        })
        .unwrap()
}

// A completed item fixture uses the same public canonical type as the real todo tool.
fn item(id: &str, status: TodoStatus) -> TodoItem {
    TodoItem {
        id: id.into(),
        content: format!("work {id}"),
        active_form: None,
        status,
    }
}

// Each backend gets the same scoped schema, stale-writer, budget and crash recovery tests.
async fn scoped_contract(storage: Arc<dyn AgentStorage>) {
    let store =
        ScopedTaskRunStore::new(storage.clone(), "agent".into(), None, "config-v1".into()).unwrap();
    let initial = checkpoint("run");
    let mut initial_payload: TaskCheckpointPayload =
        serde_json::from_value(initial.payload.clone()).unwrap();
    initial_payload.controller_state = json!({"exact": "sensitive controller context"});
    initial_payload.clocks.expires_at = Some(initial.created_at + chrono::Duration::days(1));
    initial_payload.adapters.push(TaskAdapterCheckpoint {
        id: "validator".into(),
        adapter: "host.validator".into(),
        contract_version: 2,
        config: json!({"schema": "configured"}),
        state: json!({"exact": "opaque continuation"}),
    });
    initial_payload.progress.replans = 1;
    initial_payload.progress.high_water_marks = json!({"sources": 3});
    initial_payload.progress.history.push(TaskEvidenceRecord {
        run_id: "run".into(),
        sequence: 1,
        stage: Some("review".into()),
        attempt: Some("attempt".into()),
        origin: "host".into(),
        data: json!({"decision": "replan"}),
    });
    initial_payload.children.push(TaskChildCheckpoint {
        child_id: "child".into(),
        parent_run_id: "run".into(),
        config_identity: "child-config".into(),
        runtime: TaskRuntimeCheckpoint::between_turns(AgentSnapshot::new("child-runtime".into()))
            .unwrap(),
        pending: Some(TaskPendingRequest {
            id: "child-question".into(),
            issued_revision: 0,
            kind: TaskPendingKind::UserQuestion,
            reviewed_action: json!({"question": "exact pending child input"}),
        }),
        result: None,
    });
    let initial = initial_payload.bind(initial).unwrap();
    store.create(&initial).await.unwrap();
    assert_eq!(
        serde_json::to_value(store.load("run").await.unwrap().unwrap()).unwrap(),
        serde_json::to_value(&initial).unwrap()
    );
    let wrong_config = ScopedTaskRunStore::new(
        storage.clone(),
        "agent".into(),
        None,
        "different-config".into(),
    )
    .unwrap();
    assert!(wrong_config.load("run").await.is_err());
    let wrong_actor = ScopedTaskRunStore::new(
        storage,
        "agent".into(),
        Some("other".into()),
        "config-v1".into(),
    )
    .unwrap();
    assert!(wrong_actor.load("run").await.is_err());
    assert!(wrong_actor.list().await.unwrap().is_empty());
    let claimed = store
        .mutate(
            "run",
            &TaskRunMutation::Claim {
                expected_revision: 0,
                owner_token: "owner".into(),
            },
        )
        .await
        .unwrap();
    let mut payload: TaskCheckpointPayload = serde_json::from_value(claimed.payload).unwrap();
    payload.counters.llm_attempts = 3;
    payload.clocks.active_millis = 42;
    payload.counters.charged_micro_usd = 7;
    payload.declared_write_targets.push("ticket:123".into());
    payload.reservations.push(TaskReservation {
        id: "external-effect".into(),
        state: TaskEffectState::Dispatched,
        reserved_micro_usd: 7,
        charged_micro_usd: 7,
        write_targets: vec!["ticket:123".into()],
        result: None,
    });
    let running = store
        .mutate(
            "run",
            &TaskRunMutation::Checkpoint {
                expected_revision: 1,
                owner_token: "owner".into(),
                status: TaskRunStatus::Running,
                payload: serde_json::to_value(&payload).unwrap(),
                release: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(running.revision, 2);
    assert!(
        store
            .mutate(
                "run",
                &TaskRunMutation::Checkpoint {
                    expected_revision: 2,
                    owner_token: "owner".into(),
                    status: TaskRunStatus::Paused,
                    payload: serde_json::to_value(&payload).unwrap(),
                    release: true
                }
            )
            .await
            .is_err()
    );
    let recovered = store
        .mutate(
            "run",
            &TaskRunMutation::Recover {
                expected_revision: 2,
                owner_token: "owner".into(),
            },
        )
        .await
        .unwrap();
    assert_eq!(recovered.status, TaskRunStatus::RecoveryRequired);
    assert!(
        store
            .mutate(
                "run",
                &TaskRunMutation::Claim {
                    expected_revision: 3,
                    owner_token: "another".into()
                }
            )
            .await
            .is_err()
    );
    payload.reservations[0].state = TaskEffectState::Completed;
    payload.reservations[0].result = Some(json!({"effect_performed": true, "exact": "한국어"}));
    let resolved = store
        .mutate(
            "run",
            &TaskRunMutation::ResolveRecovery {
                expected_revision: 3,
                payload: serde_json::to_value(&payload).unwrap(),
            },
        )
        .await
        .unwrap();
    let claimed = store
        .mutate(
            "run",
            &TaskRunMutation::Claim {
                expected_revision: resolved.revision,
                owner_token: "next".into(),
            },
        )
        .await
        .unwrap();
    let before = serde_json::to_value(&claimed).unwrap();
    let mut reset = payload.clone();
    reset.counters.llm_attempts = 0;
    assert!(
        store
            .mutate(
                "run",
                &TaskRunMutation::Checkpoint {
                    expected_revision: claimed.revision,
                    owner_token: "next".into(),
                    status: TaskRunStatus::Running,
                    payload: serde_json::to_value(reset).unwrap(),
                    release: false
                }
            )
            .await
            .is_err()
    );
    let mut lost_effect = payload.clone();
    lost_effect.reservations.clear();
    assert!(
        store
            .mutate(
                "run",
                &TaskRunMutation::Checkpoint {
                    expected_revision: claimed.revision,
                    owner_token: "next".into(),
                    status: TaskRunStatus::Running,
                    payload: serde_json::to_value(lost_effect).unwrap(),
                    release: false
                }
            )
            .await
            .is_err()
    );
    let mut changed = payload.clone();
    changed.settings.max_turns = Some(ai_agents_core::autonomy::AutonomyLimit::Finite(999));
    assert!(
        store
            .mutate(
                "run",
                &TaskRunMutation::Checkpoint {
                    expected_revision: claimed.revision,
                    owner_token: "next".into(),
                    status: TaskRunStatus::Running,
                    payload: serde_json::to_value(changed).unwrap(),
                    release: false
                }
            )
            .await
            .is_err()
    );
    assert_eq!(
        serde_json::to_value(store.load("run").await.unwrap().unwrap()).unwrap(),
        before
    );
    payload.children[0].pending = None;
    payload.children[0].result = Some(json!({"child_completed": true}));
    payload.consumed_request_ids.push("child-question".into());
    store
        .mutate(
            "run",
            &TaskRunMutation::Checkpoint {
                expected_revision: claimed.revision,
                owner_token: "next".into(),
                status: TaskRunStatus::Completed,
                payload: serde_json::to_value(payload).unwrap(),
                release: true,
            },
        )
        .await
        .unwrap();
    let summary = serde_json::to_string(&store.list().await.unwrap()).unwrap();
    assert!(
        !summary.contains("objective")
            && !summary.contains("ticket:123")
            && !summary.contains("한국어")
    );
}

// A backend can acknowledge a valid-looking but different successor after the conditional write.
struct ReceiptBackend(TaskRunSnapshot, TaskRunSnapshot);

#[async_trait::async_trait]
impl AgentStorage for ReceiptBackend {
    // Only the task path is under test; ordinary session operations must not be reached.
    fn supports(&self, capability: ai_agents_core::StorageCapability) -> bool {
        capability == ai_agents_core::StorageCapability::TaskRuns
    }
    // Reject accidental use of session persistence instead of the task journal.
    async fn save(&self, _: &str, _: &AgentSnapshot) -> ai_agents_core::Result<()> {
        unreachable!()
    }
    // Session reads cannot supply the previous task revision.
    async fn load(&self, _: &str) -> ai_agents_core::Result<Option<AgentSnapshot>> {
        unreachable!()
    }
    // A rejected receipt must not be treated as permission to delete anything.
    async fn delete(&self, _: &str) -> ai_agents_core::Result<()> {
        unreachable!()
    }
    // Listings are not evidence for a conditional mutation.
    async fn list_sessions(&self) -> ai_agents_core::Result<Vec<String>> {
        unreachable!()
    }
    // Every case starts from the same claimed revision.
    async fn load_task_run(
        &self,
        key: &TaskRunKey,
    ) -> ai_agents_core::Result<Option<TaskRunSnapshot>> {
        assert_eq!(key, &self.0.key);
        Ok(Some(self.0.clone()))
    }
    // Supply an independent backend timestamp or a deliberately mismatched receipt.
    async fn mutate_task_run(
        &self,
        key: &TaskRunKey,
        _: &TaskRunMutation,
    ) -> ai_agents_core::Result<TaskRunSnapshot> {
        assert_eq!(key, &self.0.key);
        Ok(self.1.clone())
    }
}

// Backend time may differ from preflight, but cannot rewind, extend expiry or hide a different write.
#[tokio::test]
async fn task_scoped_receipt_checks_exact_successor_at_backend_time() {
    let mut previous = checkpoint("run");
    previous.created_at -= chrono::Duration::hours(2);
    previous.updated_at = previous.created_at + chrono::Duration::hours(1);
    previous.status = TaskRunStatus::Running;
    previous.owner_token = Some("owner".into());
    let expiry = chrono::Utc::now() + chrono::Duration::hours(1);
    let mut payload: TaskCheckpointPayload =
        serde_json::from_value(previous.payload.clone()).unwrap();
    payload.clocks.expires_at = Some(expiry);
    let previous = payload.bind(previous).unwrap();
    let mutation = TaskRunMutation::Checkpoint {
        expected_revision: previous.revision,
        owner_token: "owner".into(),
        status: TaskRunStatus::Completed,
        payload: previous.payload.clone(),
        release: true,
    };
    let good = previous.transition(&mutation, expiry).unwrap();
    let check = async |saved: TaskRunSnapshot| {
        let store = ScopedTaskRunStore::new(
            Arc::new(ReceiptBackend(previous.clone(), saved)),
            "agent".into(),
            None,
            "config-v1".into(),
        )
        .unwrap();
        store.mutate("run", &mutation).await
    };
    assert_eq!(check(good.clone()).await.unwrap().updated_at, expiry);
    let mut earlier = good.clone();
    earlier.updated_at = previous.updated_at;
    assert_eq!(
        check(earlier).await.unwrap().updated_at,
        previous.updated_at
    );
    let mut expired = good.clone();
    expired.updated_at = expiry + chrono::Duration::seconds(1);
    let mut rewound = good.clone();
    rewound.updated_at = previous.updated_at - chrono::Duration::seconds(1);
    let mut stale = good.clone();
    stale.revision = previous.revision;
    let mut rewritten = good.clone();
    rewritten.payload["controller_state"] = json!({"unexpected": true});
    let mut foreign = good.clone();
    foreign.actor_id = Some("other".into());
    let mut failed = good;
    failed.status = TaskRunStatus::Failed;
    for (case, bad) in [
        ("expiry", expired),
        ("clock rollback", rewound),
        ("revision", stale),
        ("payload", rewritten),
        ("actor", foreign),
        ("status", failed),
    ] {
        bad.validate().unwrap();
        assert!(
            matches!(
                check(bad).await,
                Err(AgentError::TaskRunStorage(
                    TaskRunStorageError::InvalidCheckpoint
                ))
            ),
            "case {case}"
        );
    }
}

// In-memory persistence validates exact data with the same adapter as durable backends.
#[tokio::test]
async fn task_scoped_memory_validates_recovery_and_monotonic_accounting() {
    scoped_contract(Arc::new(ai_agents_storage::InMemoryTaskStorage::default())).await;
}

// SQLite runs identical runtime payload validation without invoking a model or tool.
#[cfg(feature = "sqlite")]
#[tokio::test]
async fn task_scoped_sqlite_validates_recovery_and_monotonic_accounting() {
    scoped_contract(Arc::new(
        ai_agents_storage::SqliteStorage::in_memory().await.unwrap(),
    ))
    .await;
}

// Lists never complete from a prior run, clearing, or cancellation alone.
#[test]
fn task_todos_share_one_authority_and_reject_stale_views() {
    let canonical = TodoStore::default();
    canonical.set(vec![item("old", TodoStatus::Completed)]);
    let key = TaskRunKey {
        agent_id: "agent".into(),
        run_id: "first".into(),
    };
    let adapter = RunTodoAdapter::begin(canonical.clone(), &key).unwrap();
    assert!(!adapter.all_done().unwrap());
    assert!(RunTodoAdapter::begin(canonical.clone(), &key).is_err());
    canonical.set(vec![item("work", TodoStatus::InProgress)]);
    assert!(!adapter.all_done().unwrap());
    canonical.update("work", None, None, Some(TodoStatus::Completed));
    assert!(adapter.all_done().unwrap());
    canonical.clear();
    assert!(!adapter.all_done().unwrap());
    canonical.set(vec![item("cancelled", TodoStatus::Cancelled)]);
    assert!(!adapter.all_done().unwrap());
    canonical.set(vec![item("done", TodoStatus::Completed)]);
    let saved = adapter.checkpoint().unwrap();
    adapter.release().unwrap();
    let new_key = TaskRunKey {
        agent_id: "agent".into(),
        run_id: "second".into(),
    };
    let next = RunTodoAdapter::begin(canonical.clone(), &new_key).unwrap();
    assert!(!next.all_done().unwrap());
    assert!(adapter.checkpoint().is_err());
    assert!(adapter.release().is_err());
    next.release().unwrap();
    assert!(RunTodoAdapter::restore(canonical.clone(), &new_key, saved.clone()).is_err());
    let restored = RunTodoAdapter::restore(canonical, &key, saved).unwrap();
    assert!(restored.all_done().unwrap());
    assert!(adapter.release().is_err());
    assert!(adapter.checkpoint().is_err());
    assert!(restored.all_done().unwrap());
}

// Signed provider content and completed results round-trip exactly, including opaque signatures.
#[test]
fn task_native_history_exact_round_trip_and_corruption_rejection() {
    let call = ToolCall {
        id: "call-1".into(),
        name: "echo".into(),
        arguments: json!({"input": "hello"}),
    };
    let state = NativeProviderState::new("exchange", "google", "generate_content", NativeProviderTarget::new("https://example.invalid", "model").unwrap(),
        json!({"role": "model", "parts": [{"functionCall": {"name": "echo", "args": {"input": "hello"}}, "thoughtSignature": "exact-signature"}]}),
        vec![NativeCallBinding::new("call-1", 0).unwrap()]).unwrap();
    let mut snapshot = AgentSnapshot::new("agent".into());
    snapshot.memory.messages = vec![
        ChatMessage::user("objective"),
        ChatMessage::assistant(
            encode_native_tool_call_markers(std::slice::from_ref(&call), Some(&state)).unwrap(),
        ),
        ChatMessage {
            provenance: None,
            role: Role::Tool,
            content: encode_native_tool_result_marker(&call, json!({"exact": "result"})).unwrap(),
            name: None,
            timestamp: None,
        },
    ];
    let runtime = TaskRuntimeCheckpoint::between_turns(snapshot).unwrap();
    let round_trip: TaskRuntimeCheckpoint =
        serde_json::from_value(serde_json::to_value(&runtime).unwrap()).unwrap();
    round_trip.validate().unwrap();
    assert_eq!(
        serde_json::to_value(&runtime).unwrap(),
        serde_json::to_value(&round_trip).unwrap()
    );
    let mut corrupt = runtime.clone();
    corrupt.snapshot.memory.messages.remove(1);
    assert!(corrupt.validate().is_err());
    let mut missing = runtime;
    missing.snapshot.memory.messages.pop();
    assert!(missing.validate().is_err());
    missing.continuation = TaskContinuation::Suspended {
        request_id: "request".into(),
        turn_id: "turn".into(),
        user_message_committed: true,
        finalized: false,
        skill: None,
        batch: None,
    };
    assert!(missing.validate().is_err());
    missing.continuation = TaskContinuation::Suspended {
        request_id: "request".into(),
        turn_id: "turn".into(),
        user_message_committed: true,
        finalized: false,
        skill: None,
        batch: Some(TaskToolBatchCursor {
            messages: missing.snapshot.memory.messages.clone(),
            call_ids: vec!["call-1".into()],
            next_call: 0,
            completed_results: vec![],
        }),
    };
    missing.validate().unwrap();
    missing
        .snapshot
        .memory
        .messages
        .push(ChatMessage::user("unrelated later turn"));
    assert!(missing.validate().is_err());
}

// Pending answers are single-use identities and cannot silently rewrite reviewed actions.
#[tokio::test]
async fn task_pending_requests_bound_to_revision_and_consumed_once() {
    let store = ScopedTaskRunStore::in_memory("agent".into(), None, "config-v1".into()).unwrap();
    let mut original = checkpoint("pending");
    let mut payload: TaskCheckpointPayload =
        serde_json::from_value(original.payload.clone()).unwrap();
    payload.pending = Some(TaskPendingRequest {
        id: "request-1".into(),
        issued_revision: 0,
        kind: TaskPendingKind::Approval,
        reviewed_action: json!({"operation": "write"}),
    });
    payload.runtime.continuation = TaskContinuation::Suspended {
        request_id: "request-1".into(),
        turn_id: "turn".into(),
        user_message_committed: true,
        finalized: false,
        skill: Some(TaskSkillCursor {
            skill_id: "skill".into(),
            next_step: 1,
            results: vec![json!({"exact": "required template result"})],
        }),
        batch: Some(TaskToolBatchCursor {
            messages: vec![],
            call_ids: vec!["done".into(), "awaiting".into()],
            next_call: 1,
            completed_results: vec![json!({"completed_effect": true})],
        }),
    };
    original = payload.clone().bind(original).unwrap();
    store.create(&original).await.unwrap();
    let claimed = store
        .mutate(
            "pending",
            &TaskRunMutation::Claim {
                expected_revision: 0,
                owner_token: "owner".into(),
            },
        )
        .await
        .unwrap();
    let exact: TaskCheckpointPayload = serde_json::from_value(claimed.payload).unwrap();
    assert_eq!(
        serde_json::to_value(&exact.runtime).unwrap(),
        serde_json::to_value(&payload.runtime).unwrap()
    );
    payload.pending = None;
    payload.runtime.continuation = TaskContinuation::BetweenTurns;
    let mutation = |p: &TaskCheckpointPayload| TaskRunMutation::Checkpoint {
        expected_revision: 1,
        owner_token: "owner".into(),
        status: TaskRunStatus::Running,
        payload: serde_json::to_value(p).unwrap(),
        release: false,
    };
    assert!(store.mutate("pending", &mutation(&payload)).await.is_err());
    payload.consumed_request_ids.push("request-1".into());
    store.mutate("pending", &mutation(&payload)).await.unwrap();
    payload.pending = exact.pending;
    assert!(
        payload
            .bind(store.load("pending").await.unwrap().unwrap())
            .is_err()
    );
}

// Namespaced snapshots must not falsely advertise task operations over a capable backend.
#[tokio::test]
async fn task_namespaced_storage_explicitly_unsupported() {
    let inner = Arc::new(ai_agents_storage::InMemoryTaskStorage::default());
    let storage = crate::spawner::NamespacedStorage::new(inner.clone(), "child");
    assert!(!storage.supports(ai_agents_core::StorageCapability::TaskRuns));
    let snapshot = checkpoint("run");
    assert!(matches!(
        storage.create_task_run(&snapshot).await,
        Err(AgentError::UnsupportedStorageCapability(_))
    ));
    assert!(matches!(
        storage.load_task_run(&snapshot.key).await,
        Err(AgentError::UnsupportedStorageCapability(_))
    ));
    assert!(matches!(
        storage.list_task_runs(&TaskRunFilter::default()).await,
        Err(AgentError::UnsupportedStorageCapability(_))
    ));
    assert!(matches!(
        storage
            .mutate_task_run(
                &snapshot.key,
                &TaskRunMutation::RequestCancel {
                    expected_revision: 0
                }
            )
            .await,
        Err(AgentError::UnsupportedStorageCapability(_))
    ));
    assert!(matches!(
        storage.delete_task_run(&snapshot.key, 0).await,
        Err(AgentError::UnsupportedStorageCapability(_))
    ));
    assert!(inner.load_task_run(&snapshot.key).await.unwrap().is_none());
}

// Between-turn snapshots cannot hide an incomplete unsigned native call behind an otherwise valid history.
#[test]
fn task_between_turns_rejects_incomplete_unsigned_native_batch() {
    let call = ToolCall {
        id: "pending".into(),
        name: "echo".into(),
        arguments: json!({}),
    };
    let mut snapshot = AgentSnapshot::new("agent".into());
    snapshot.memory.messages = vec![
        ChatMessage::user("objective"),
        ChatMessage::assistant(
            encode_native_tool_call_markers(std::slice::from_ref(&call), None).unwrap(),
        ),
    ];
    assert!(TaskRuntimeCheckpoint::between_turns(snapshot.clone()).is_err());
    snapshot.memory.messages.push(ChatMessage::function(
        "echo",
        encode_native_tool_result_marker(&call, json!({"ok":true})).unwrap(),
    ));
    assert!(TaskRuntimeCheckpoint::between_turns(snapshot).is_ok());
}

// Numeric legacy images remain finite; missing replacement fields cannot silently remove limits from control or recovery.
#[test]
fn task_checkpoint_legacy_limits_and_required_presence() {
    let snapshot = checkpoint("legacy-limits");
    let mut value = snapshot.payload.clone();
    value["version"] = json!(1);
    // This frozen numeric image is independent of the new resolver and serializer.
    value["limits"] = serde_json::from_str(r#"{"max_turns":30,"max_active_time_seconds":900,"max_wall_time_seconds":null,"max_llm_calls":60,"max_tool_calls":120,"max_command_calls":10,"max_micro_usd":null,"max_declared_write_paths":null}"#).unwrap();
    let legacy: TaskCheckpointPayload = serde_json::from_value(value.clone()).unwrap();
    assert_eq!(legacy.limits.max_turns, Some(30));
    assert_eq!(legacy.limits.max_llm_calls, Some(60));
    assert_eq!(legacy.limits.max_tool_calls, Some(120));
    assert_eq!(legacy.limits.max_command_calls, Some(10));
    assert_eq!(legacy.limits.max_active_time_seconds, Some(900));
    legacy.bind(snapshot.clone()).unwrap();
    value["limits"]["max_llm_calls"] = serde_json::Value::Null;
    let invalid: TaskCheckpointPayload = serde_json::from_value(value.clone()).unwrap();
    assert!(invalid.bind(snapshot).is_err());
    value["limits"].as_object_mut().unwrap().remove("max_turns");
    assert!(serde_json::from_value::<TaskCheckpointPayload>(value).is_err());
    assert!(serde_json::from_value::<TaskRunLimits>(json!({"max_llm_calls": 70})).is_err());
    let unlimited = json!({"max_turns": null, "max_active_time_seconds": null, "max_llm_calls": null, "max_tool_calls": null, "max_command_calls": null});
    assert!(serde_json::from_value::<TaskRunLimits>(unlimited).is_ok());
}

// Malformed and excessive recovery records fail without truncating the required state.
#[test]
fn task_checkpoint_versions_counts_and_scopes_fail_closed() {
    let s = checkpoint("run");
    let mut payload: TaskCheckpointPayload = serde_json::from_value(s.payload.clone()).unwrap();
    payload.version = 99;
    assert!(payload.clone().bind(s.clone()).is_err());
    payload.version = TASK_PAYLOAD_VERSION;
    payload.evidence.records = (0..=MAX_TASK_CHECKPOINT_RECORDS)
        .map(|i| TaskEvidenceRecord {
            run_id: "run".into(),
            sequence: i as u64,
            stage: None,
            attempt: None,
            origin: "host".into(),
            data: json!({}),
        })
        .collect();
    assert!(payload.clone().bind(s.clone()).is_err());
    payload.evidence.records.clear();
    payload.pending = Some(TaskPendingRequest {
        id: "future".into(),
        issued_revision: 1,
        kind: TaskPendingKind::UserQuestion,
        reviewed_action: json!({}),
    });
    assert!(payload.clone().bind(s.clone()).is_err());
    payload.pending = None;
    payload.runtime.snapshot.agent_id = "other".into();
    assert!(payload.bind(s).is_err());
}
