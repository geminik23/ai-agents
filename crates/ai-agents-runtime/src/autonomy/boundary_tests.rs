use super::*;
use crate::autonomy::{AutonomyTurnInput, AutonomyTurnSource, scope_turn};

// Drop outside the task-local scope must transfer uncertain resource protection to the retained owner.
#[tokio::test]
async fn autonomy_resource_guards_retain_uncertain_locks_without_an_owner_cycle() {
    let agent = boundary_agent();
    let owner = agent.reserve_autonomy_run("run".into()).await.unwrap();
    let key = "test-owned-effect".to_string();
    let mut guards = agent
        .acquire_tool_resource_locks(std::slice::from_ref(&key))
        .await
        .unwrap();
    let lock = agent
        .resource_locks
        .read()
        .get(&key)
        .unwrap()
        .upgrade()
        .unwrap();
    guards.task_owner = Some(owner.clone());
    guards.retain_on_drop = true;
    drop(guards);
    assert!(lock.try_lock().is_err());
    agent.release_autonomy_run(&owner).await.unwrap();
    drop(owner);
    assert!(lock.try_lock().is_ok());
}

// Reserve against the published session and reject direct replacement for the entire active run.
#[tokio::test]
async fn autonomy_reservation_observes_complete_restored_session_identity() {
    let agent = boundary_agent();
    let mut snapshot = AgentSnapshot::new(agent.info().id);
    snapshot
        .memory
        .messages
        .push(ChatMessage::user("restored user"));
    let metadata = ai_agents_core::SessionMetadata {
        actor_id: Some("restored-actor".into()),
        ..Default::default()
    };
    let prepared = agent
        .reserve_session_restore()
        .unwrap()
        .prepare(
            Some("restored-session"),
            StoredSessionRestore {
                pending: Default::default(),
                images: None,
                snapshot,
                metadata: Some(metadata),
            },
        )
        .unwrap();
    session_restore::Prepared::apply(vec![prepared], None)
        .await
        .unwrap();
    let owner = agent.reserve_autonomy_run("run".into()).await.unwrap();
    let protected = agent.session_info();
    let attempted = agent.save_state().await.unwrap();
    assert!(agent.restore_state(attempted).await.is_err());
    assert!(protected.storage_bound);
    assert!(agent.start_new_session().await.is_err());
    assert_eq!(agent.session_info(), protected);
    assert_eq!(owner.actor_id.as_deref(), Some("restored-actor"));
    assert_eq!(
        agent.current_session_id.read().as_deref(),
        Some("restored-session")
    );
    assert_eq!(
        agent.memory.get_messages(None).await.unwrap()[0].content,
        "restored user"
    );
    agent.release_autonomy_run(&owner).await.unwrap();
}

// Separate runtimes use the existing mock provider and production builder, never a replacement turn executor.
fn boundary_agent() -> Arc<RuntimeAgent> {
    let mut provider = ai_agents_llm::mock::MockLLMProvider::new("default");
    provider.add_response(LLMResponse::new(
        "ordinary",
        ai_agents_core::FinishReason::Stop,
    ));
    Arc::new(
        crate::AgentBuilder::new()
            .system_prompt("test")
            .llm(Arc::new(provider))
            .build()
            .unwrap(),
    )
}

// Later actor extraction must exclude persisted task history, not merely skip immediate maintenance.
#[test]
fn autonomy_history_projection_survives_message_round_trip() {
    let user = ChatMessage::user("actual user objective");
    let mut controller_reply = ChatMessage::assistant("controller-only material");
    controller_reply.provenance = Some(ai_agents_core::MessageProvenance {
        operator_input: false,
        run_id: "run".into(),
    });
    let mut controller_input = ChatMessage::user("controller instruction");
    controller_input.provenance =
        Some(serde_json::from_value(serde_json::json!({"run_id":"legacy"})).unwrap());
    let exact = vec![user, controller_reply, controller_input];
    let restored: Vec<ChatMessage> =
        serde_json::from_value(serde_json::to_value(&exact).unwrap()).unwrap();
    assert_eq!(restored.len(), 3);
    let projected = RuntimeAgent::actor_memory_messages(restored).unwrap();
    assert_eq!(projected.len(), 1);
    assert_eq!(projected[0].content, "actual user objective");
    assert_eq!(exact[1].content, "controller-only material");
}

// Preserve the live completion through rejection but never reconstruct it from serialized authorship.
#[tokio::test]
async fn context_regression_operator_input_remains_actor_evidence() {
    use crate::autonomy::{AutonomyRunner, ScopedTaskRunStore};
    for mode in ["session", "task_only"] {
        let agent = boundary_agent();
        let config = serde_yaml::from_str(&format!(
            "enabled: true\nconversation_context: {mode}\ncompletion: {{response_not_empty: true}}"
        ))
        .unwrap();
        let store = Arc::new(
            ScopedTaskRunStore::in_memory(agent.info().id, None, "actor-test".into()).unwrap(),
        );
        let runner = AutonomyRunner::try_new(
            agent.clone(),
            config,
            Default::default(),
            store,
            "actor-test".into(),
        )
        .unwrap();
        runner.run("actual operator objective", None).await.unwrap();
        let snapshot = agent.save_state_full().await.unwrap();
        let link = || {
            agent
                .completed_exchange
                .read()
                .as_deref()
                .map(std::ptr::from_ref)
        };
        let original = link().expect("completed run must retain its live receipt");
        let mut invalid = snapshot.clone();
        invalid
            .memory
            .incomplete_native_exchanges
            .push(ai_agents_core::IncompleteNativeExchange {
                exchange_id: Some("unsupported".into()),
                run_id: None,
                missing_result_ids: vec!["unfinished".into()],
                unverified_legacy: false,
            });
        assert!(agent.restore_state(invalid).await.is_err());
        assert_eq!(link(), Some(original));
        for restored in [false, true] {
            if restored {
                agent.restore_state(snapshot.clone()).await.unwrap();
                assert!(link().is_none());
            }
            let stored = agent.memory.get_messages(None).await.unwrap();
            assert!(stored.iter().all(|m| m.provenance.is_some()));
            let facts = RuntimeAgent::actor_memory_messages(stored).unwrap();
            assert_eq!(
                facts.iter().map(|m| m.content.as_str()).collect::<Vec<_>>(),
                ["actual operator objective"]
            );
        }
    }
}

// A nested ordinary runtime must not inherit another runtime's controller-message classification.
#[tokio::test]
async fn autonomy_input_classification_is_runtime_qualified() {
    let a = boundary_agent();
    let b = boundary_agent();
    let owner = a.reserve_autonomy_run("run-a".into()).await.unwrap();
    scope_turn(
        AutonomyTurnInput {
            owner: owner.clone(),
            objective: "objective".into(),
            controller_message: "private controller".into(),
            source: AutonomyTurnSource::Continuation,
        },
        async {
            assert!(crate::autonomy::current_turn_input(&a.root_turn_gate).is_some());
            assert!(crate::autonomy::current_turn_input(&b.root_turn_gate).is_none());
            assert_eq!(b.chat("ordinary input").await.unwrap().content, "ordinary");
        },
    )
    .await;
    let messages = b.memory.get_messages(None).await.unwrap();
    assert_eq!(messages[0].content, "ordinary input");
    assert!(messages.iter().all(|message| message.provenance.is_none()));
    a.release_autonomy_run(&owner).await.unwrap();
}

// FIFO mutex waiters make release-before-entry deterministic; capability validity must be rechecked after waiting.
#[tokio::test]
async fn autonomy_queued_turn_rechecks_owner_after_release() {
    let agent = boundary_agent();
    let owner = agent.reserve_autonomy_run("run".into()).await.unwrap();
    let gate = agent.root_turn_gate.clone().lock_owned().await;
    let release = agent.release_autonomy_run(&owner);
    let entry = agent.run_autonomy_turn(AutonomyTurnInput {
        owner: owner.clone(),
        objective: "objective".into(),
        controller_message: String::new(),
        source: AutonomyTurnSource::InitialObjective,
    });
    futures::pin_mut!(release, entry);
    assert!(futures::poll!(release.as_mut()).is_pending());
    assert!(futures::poll!(entry.as_mut()).is_pending());
    drop(gate);
    release.await.unwrap();
    assert!(
        entry
            .await
            .unwrap_err()
            .to_string()
            .contains("owner mismatch")
    );
    assert!(agent.memory.is_empty());
}

// Copying the task source label cannot authorize direct tools or state mutation on a reserved runtime.
#[tokio::test]
async fn autonomy_reservation_blocks_direct_host_operations() {
    let agent = boundary_agent();
    let owner = agent.reserve_autonomy_run("run".into()).await.unwrap();
    let request = ToolExecutionRequest::new(
        "host",
        "echo",
        serde_json::json!({"message":"unrelated"}),
        ToolCallSource::Task,
    );
    assert!(
        agent
            .invoke_tool(request)
            .await
            .unwrap_err()
            .to_string()
            .contains("reserved")
    );
    assert!(agent.transition_to("unrelated").await.is_err());
    agent.release_autonomy_run(&owner).await.unwrap();
}

// Direct setters share path validation, but a foreign task reservation must reject before touching the manager.
#[tokio::test]
async fn context_write_respects_ownership_and_allows_retry_after_repair() {
    let agent = boundary_agent();
    agent.set_context("item", Value::from("existing")).unwrap();
    let before = agent.context_manager().revision();
    let owner = agent.reserve_autonomy_run("run".into()).await.unwrap();
    let error = agent
        .update_context("item.total", Value::from(7))
        .unwrap_err();
    assert!(error.to_string().contains("reserved"));
    assert_eq!(agent.context_manager().revision(), before);
    agent.release_autonomy_run(&owner).await.unwrap();

    for result in [
        agent.set_context("item.total", Value::from(7)),
        agent.update_context("item.total", Value::from(8)),
    ] {
        assert!(matches!(result, Err(AgentError::InvalidSpec(_))));
    }
    assert_eq!(agent.get_context()["item"], "existing");
    assert_eq!(agent.context_manager().revision(), before + 2);

    agent
        .set_context("item", serde_json::json!({"currency":"USD"}))
        .unwrap();
    agent.update_context("item.total", Value::from(7)).unwrap();
    assert_eq!(
        agent.context_manager().get_path("item.total"),
        Some(Value::from(7))
    );
    assert_eq!(agent.remove_context("item.total").unwrap(), None);
    assert_eq!(
        agent.get_context()["item"],
        serde_json::json!({"currency":"USD","total":7})
    );
}

// A committed transition keeps its state and literal action keys even if a staged extractor path is blocked.
#[tokio::test]
async fn context_write_staged_collision_does_not_claim_a_nested_result() {
    let agent = crate::AgentBuilder::from_yaml(
        r#"name: Review
system_prompt: Review settings
states:
  initial: editing
  states:
    editing: {}
    approved:
      on_enter:
        - set_context: {preferences.color: blue}
"#,
    )
    .unwrap()
    .llm(Arc::new(ai_agents_llm::mock::MockLLMProvider::new(
        "review",
    )))
    .build()
    .unwrap();
    agent.set_context("preferences", Value::Null).unwrap();
    let staged = HashMap::from([
        ("preferences.color".into(), Value::from("red")),
        ("review.accepted".into(), Value::from(true)),
    ]);
    assert!(
        agent
            .apply_transition_target("editing", "approved", "test", Some(&staged))
            .await
            .unwrap()
    );
    assert_eq!(agent.current_state().as_deref(), Some("approved"));
    assert_eq!(agent.context_manager().get_path("preferences.color"), None);
    assert_eq!(agent.get_context()["preferences"], Value::Null);
    assert_eq!(
        agent.context_manager().get_path("review.accepted"),
        Some(Value::from(true))
    );
    assert_eq!(
        agent.remove_context("preferences.color").unwrap(),
        Some(Value::from("blue"))
    );
}

// The prepared pause carries the admitted operator, not authority to replay input under a new binding.
#[tokio::test]
async fn incremental_reconstruction_requires_the_original_actor_and_run() {
    // Resolve an actual managed evaluator so reconstruction exercises the same admission as a live task.
    let agent = crate::AgentBuilder::from_yaml(
        "name: Room\nsystem_prompt: restore\nmemory:\n  relationships:\n    enabled: true\n    persistence: {enabled: false}\n    auto_update: {enabled: true, llm: router}\n",
    )
    .unwrap()
    .llm(Arc::new(ai_agents_llm::mock::MockLLMProvider::new("default")))
    .llm_alias("router", Arc::new(ai_agents_llm::mock::MockLLMProvider::new("router")))
    .auto_configure_features()
    .unwrap()
    .build()
    .unwrap();
    agent.set_actor_id("one").unwrap();
    let owner = agent.reserve_autonomy_run("original".into()).await.unwrap();
    let input = AutonomyTurnInput {
        owner: owner.clone(),
        objective: "original question".into(),
        controller_message: String::new(),
        source: AutonomyTurnSource::InitialObjective,
    };
    scope_turn(input, async {
        agent.begin_root_turn();
        agent.pre_turn_session_lifecycle().await.unwrap();
        agent
            .commit_root_user_message("original question")
            .await
            .unwrap();
        agent.end_root_turn();
    })
    .await;
    let saved = agent.task_restore_session().await.unwrap();
    assert_eq!(
        saved["personal_draft"]["messages"][0]["content"],
        "original question"
    );
    let snapshot =
        crate::autonomy::TaskRuntimeCheckpoint::between_turns(agent.save_state().await.unwrap())
            .unwrap();
    assert!(
        agent
            .restore_personal_input(&saved, "other", Some("one"))
            .is_err()
    );
    assert!(
        agent
            .restore_personal_input(&saved, "original", Some("other"))
            .is_err()
    );
    agent.release_autonomy_run(&owner).await.unwrap();
    assert!(!agent.capture.owned_by(&owner));
    let restored = agent
        .reserve_reconstructed_owner("original".into(), Some("one".into()))
        .await
        .unwrap();
    agent
        .apply_task_reconstruction(&restored, &snapshot, &saved)
        .await
        .unwrap();
    assert!(agent.capture.owned_by(&restored));
    agent.release_autonomy_run(&restored).await.unwrap();
}
