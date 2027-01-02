//! Check source-aware configuration at the public boundary without installing live services.
use ai_agents_llm::mock::MockLLMProvider;
use ai_agents_runtime::{AgentBuilder, RuntimeAgent, spec::PreparedAgentSpec};
use std::sync::Arc;

const BASE: &str = "name: Desk\nsystem_prompt: Respond\n";

fn build(prepared: PreparedAgentSpec) -> RuntimeAgent {
    AgentBuilder::from_prepared_spec(prepared)
        .llm(Arc::new(MockLLMProvider::new("main")))
        .build()
        .unwrap()
}

#[test]
fn legacy_projections_keep_their_compatibility_limits() {
    for suffix in ["", "max_iterations: 10\n"] {
        let prepared = PreparedAgentSpec::from_yaml_strict(&format!("{BASE}{suffix}")).unwrap();
        let typed = AgentBuilder::from_spec(prepared.clone().try_into_spec().unwrap())
            .llm(Arc::new(MockLLMProvider::new("typed")))
            .build()
            .unwrap();
        assert_eq!(prepared.spec().max_iterations, 10);
        let original = build(prepared);
        let root = |agent: &RuntimeAgent| {
            serde_json::to_value(agent.task_iteration_policy()).unwrap()["root_configured"]
                .as_bool()
                .unwrap()
        };
        assert_eq!(root(&original), !suffix.is_empty());
        assert!(root(&typed));
    }
    let prepared = PreparedAgentSpec::from_yaml_strict(&format!(
        "{BASE}memory:\n  facts: {{enabled: true, extraction: {{interval_turns: 3}}}}\n"
    ))
    .unwrap();
    assert!(prepared.clone().try_into_spec().is_err());
    assert_eq!(prepared.fact_interval(), 3);
    let (typed, policy, images) = prepared.into_complete_parts();
    let reconstructed = PreparedAgentSpec::new(typed, policy).with_image_policy(images);
    assert_eq!(reconstructed.fact_interval(), 1);
}

const COMBINED: &str = r#"
name: Desk
system_prompt: Respond
tools: [echo, read_output]
reasoning: {mode: cot}
states:
  initial: inbox
  states:
    inbox:
      reasoning: {mode: cot, max_iterations: 5}
      initial: review
      states:
        review:
          prompt: Read
          reasoning: {mode: cot}
attachments:
  images: {max_images: 2}
memory:
  type: compacting
  summarizer_llm: summary
  max_summary_length: 4000
  compress_at_context_percent: 75
  facts: {enabled: true, extractor_llm: summary, extraction: {interval_turns: 3}}
tool_output: {enabled: true, storage: {ttl_seconds: 12}}
"#;

fn assert_policies(original: &PreparedAgentSpec, edited: &PreparedAgentSpec) {
    assert_eq!(
        original.task_iteration_policy(),
        edited.task_iteration_policy()
    );
    assert_eq!(original.image_policy(), edited.image_policy());
    assert_eq!(original.compaction_policy(), edited.compaction_policy());
    assert_eq!(original.fact_interval(), edited.fact_interval());
    assert_eq!(original.output_policy(), edited.output_policy());
}

#[test]
fn prepared_edit_keeps_omission_and_optional_policies_together() {
    use ai_agents_runtime::{OutputHost, autonomy::TaskHostScope};
    let original = PreparedAgentSpec::from_yaml_strict(COMBINED).unwrap();
    let scope = |value: &PreparedAgentSpec| {
        TaskHostScope::from_prepared_spec(value, std::path::Path::new("."), None).unwrap()
    };
    let mut change = original.spec().clone();
    change.name = "Revised".into();
    change.system_prompt = "Check".into();
    change
        .states
        .as_mut()
        .unwrap()
        .states
        .get_mut("inbox")
        .unwrap()
        .states
        .as_mut()
        .unwrap()
        .get_mut("review")
        .unwrap()
        .prompt = Some("Review".into());
    let edited = original.with_edited_spec(change).unwrap();
    let fresh = PreparedAgentSpec::from_yaml_strict(
        &COMBINED
            .replace("Desk", "Revised")
            .replace("Respond", "Check")
            .replace("prompt: Read", "prompt: Review"),
    )
    .unwrap();
    assert_policies(&original, &edited);
    assert_policies(&fresh, &edited);
    assert_ne!(scope(&original).identity(), scope(&edited).identity());
    assert_eq!(scope(&fresh).identity(), scope(&edited).identity());
    let configure = || {
        AgentBuilder::from_prepared_spec(edited.clone())
            .llm_alias("default", Arc::new(MockLLMProvider::new("main")))
            .llm_alias("summary", Arc::new(MockLLMProvider::new("summary")))
            .auto_configure_features()
            .unwrap()
    };
    let denied = configure().build().err().unwrap();
    assert!(
        denied.to_string().contains("requires a host grant"),
        "{denied}"
    );
    let agent = configure()
        .tool_output_host(OutputHost::memory("default", ["echo"]))
        .build()
        .unwrap();
    assert_eq!(
        agent.task_iteration_policy(),
        original.task_iteration_policy()
    );
    assert_eq!(agent.compaction_policy(), original.compaction_policy());
    assert_eq!(agent.fact_interval(), 3);
    assert_eq!(agent.tool_output_policy(), original.output_policy());
    assert_eq!(agent.current_state().as_deref(), Some("inbox.review"));
    assert!(agent.image_destination().is_none());
}

#[test]
fn prepared_edit_validates_each_policy_and_refuses_ambiguous_rebinding() {
    for declaration in [
        "attachments: {images: {max_images: 2}}",
        "memory: {type: compacting, max_summary_length: 5000}",
        "memory: {facts: {enabled: true, extraction: {interval_turns: 3}}}",
        "tool_output: {enabled: true}",
    ] {
        let prepared =
            PreparedAgentSpec::from_yaml_strict(&format!("{BASE}{declaration}\n")).unwrap();
        let mut candidate = prepared.spec().clone();
        candidate.name = "New name".into();
        let edited = prepared.with_edited_spec(candidate).unwrap();
        assert_policies(&prepared, &edited);
        assert!(edited.try_into_spec().is_err());
    }

    let prepared = PreparedAgentSpec::from_yaml_strict(COMBINED).unwrap();
    let reject = |candidate| assert!(prepared.with_edited_spec(candidate).is_err());
    let mut images = prepared.image_policy().unwrap();
    images.max_images = 0;
    let invalid = prepared.clone().with_image_policy(Some(images));
    assert!(invalid.with_edited_spec(invalid.spec().clone()).is_err());
    let mut candidate = prepared.spec().clone();
    let inbox = candidate
        .states
        .as_mut()
        .unwrap()
        .states
        .get_mut("inbox")
        .unwrap();
    inbox.reasoning.as_mut().unwrap().max_iterations = 7;
    reject(candidate);
    let mut candidate = prepared.spec().clone();
    candidate.name.clear();
    reject(candidate);
    let mut candidate = prepared.spec().clone();
    candidate.max_iterations = 12;
    reject(candidate);
    let mut candidate = prepared.spec().clone();
    candidate.reasoning = Default::default();
    reject(candidate);
    let mut candidate = prepared.spec().clone();
    candidate.memory.facts = None;
    reject(candidate);
    let mut candidate = prepared.spec().clone();
    candidate.memory.memory_type = "in_memory".into();
    reject(candidate);
    let mut candidate = prepared.spec().clone();
    candidate.max_context_tokens = 0;
    reject(candidate);
    let mut candidate = prepared.spec().clone();
    let inbox = candidate
        .states
        .as_mut()
        .unwrap()
        .states
        .get_mut("inbox")
        .unwrap();
    inbox.initial = Some("renamed".into());
    let children = inbox.states.as_mut().unwrap();
    let previous = children.remove("review").unwrap();
    children.insert("renamed".into(), previous);
    candidate.validate().unwrap();
    reject(candidate);
    let mut candidate = prepared.spec().clone();
    let states = &mut candidate.states.as_mut().unwrap().states;
    let duplicate = states["inbox"].states.as_ref().unwrap()["review"].clone();
    states.insert("inbox.review".into(), duplicate);
    reject(candidate);
    let mut candidate = prepared.spec().clone();
    candidate
        .states
        .as_mut()
        .unwrap()
        .states
        .get_mut("inbox")
        .unwrap()
        .reasoning = None;
    reject(candidate);
}

#[test]
fn prepared_edit_resolves_relative_skills_against_the_selected_directory() {
    use ai_agents_runtime::autonomy::TaskHostScope;
    let first = tempfile::tempdir().unwrap();
    let second = tempfile::tempdir().unwrap();
    for (dir, text) in [(first.path(), "first"), (second.path(), "second")] {
        std::fs::write(dir.join("review.yaml"),format!("id: review\ndescription: Review\ntrigger: Check a case\nsteps:\n  - prompt: {text}\n")).unwrap();
    }
    let source =
        PreparedAgentSpec::from_yaml_strict(&format!("{BASE}skills: [{{file: review.yaml}}]\n"))
            .unwrap();
    let mut candidate = source.spec().clone();
    candidate.name = "Changed".into();
    let edited = source.with_edited_spec(candidate).unwrap();
    let left = TaskHostScope::from_prepared_spec(&edited, first.path(), None).unwrap();
    let right = TaskHostScope::from_prepared_spec(&edited, second.path(), None).unwrap();
    assert_ne!(left.identity(), right.identity());
    let builder = || AgentBuilder::from_prepared_spec_with_base_dir(edited.clone(), second.path());
    assert!(builder().task_host_scope(left).is_err());
    assert!(builder().task_host_scope(right).is_ok());
    std::fs::remove_file(second.path().join("review.yaml")).unwrap();
    assert!(TaskHostScope::from_prepared_spec(&edited, second.path(), None).is_err());
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn prepared_edit_preserves_the_actual_extraction_interval() {
    use ai_agents_runtime::Agent;
    let prepared=PreparedAgentSpec::from_yaml_strict(&format!("{BASE}memory:\n  facts: {{enabled: true, extractor_llm: notes, extraction: {{interval_turns: 3}}}}\n")).unwrap();
    let mut candidate = prepared.spec().clone();
    candidate.name = "Rebound".into();
    let edited = prepared.with_edited_spec(candidate).unwrap();
    let mut primary = MockLLMProvider::new("main");
    primary.set_response("ok");
    let mut helper = MockLLMProvider::new("notes");
    helper.set_response("[]");
    let helper = Arc::new(helper);
    let agent = AgentBuilder::from_prepared_spec(edited)
        .llm(Arc::new(primary))
        .llm_alias("notes", helper.clone())
        .storage(Arc::new(
            ai_agents_storage::SqliteStorage::in_memory().await.unwrap(),
        ))
        .auto_configure_features()
        .unwrap()
        .build()
        .unwrap();
    agent.set_actor_id("client").unwrap();
    for (i, text) in ["first", "second", "third"].iter().enumerate() {
        agent.chat(text).await.unwrap();
        assert_eq!(helper.call_count(), usize::from(i == 2));
    }
    let prompt = &helper.last_call().unwrap().messages[0].content;
    for word in ["first", "second", "third"] {
        assert!(prompt.contains(word));
    }
}

#[tokio::test]
async fn prepared_edit_spawns_with_the_declared_base_and_live_shared_models() {
    use ai_agents_runtime::spawner::AgentSpawner;
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("review.yaml"),
        "id: review\ndescription: Review\ntrigger: Review\nsteps: [{prompt: Check}]\n",
    )
    .unwrap();
    let original = PreparedAgentSpec::from_yaml_strict(
        r#"
name: Mail
system_prompt: Help
skills: [{file: review.yaml}]
memory:
  type: compacting
  max_summary_length: 3400
  summarizer_llm: summary
  facts: {enabled: false, extraction: {interval_turns: 3}}
"#,
    )
    .unwrap();
    let mut edit = original.spec().clone();
    edit.name = "Renamed".into();
    let prepared = original.with_edited_spec(edit).unwrap();
    let mut providers = ai_agents_llm::LLMRegistry::new();
    let model = Arc::new(MockLLMProvider::new("shared"));
    providers.register("default", model.clone());
    let missing = AgentSpawner::new().with_shared_llms(providers.clone());
    assert!(
        missing
            .spawn_from_prepared_spec(prepared.clone(), Some(dir.path()))
            .await
            .is_err()
    );
    assert_eq!(missing.spawned_count(), 0);
    providers.register("summary", model.clone());
    let host = AgentSpawner::new()
        .with_shared_llms(providers)
        .with_max_agents(1);
    let wrong = tempfile::tempdir().unwrap();
    assert!(
        host.spawn_from_prepared_spec(prepared.clone(), Some(wrong.path()))
            .await
            .is_err()
    );
    assert_eq!(host.spawned_count(), 0);
    let child = host
        .spawn_from_prepared_spec(prepared.clone(), Some(dir.path()))
        .await
        .unwrap();
    assert_eq!(child.agent.info().name, "Renamed");
    assert_eq!(
        child.agent.task_iteration_policy(),
        original.task_iteration_policy()
    );
    assert_eq!(child.agent.fact_interval(), 3);
    assert_eq!(
        child.agent.compaction_policy(),
        original.compaction_policy()
    );
    assert!(Arc::ptr_eq(
        &host.llm_registry().unwrap().get("summary").unwrap(),
        &child.agent.llm_registry().get("summary").unwrap()
    ));
    assert!(
        host.spawn_from_prepared_spec(prepared, Some(dir.path()))
            .await
            .is_err()
    );
    assert_eq!(host.spawned_count(), 1);
    assert_eq!(model.call_count(), 0);
}
