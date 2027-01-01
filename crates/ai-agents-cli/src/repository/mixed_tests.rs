// Exercise a programmatic policy change that cannot be issued by reloading the foreground YAML.
use super::*;
use ai_agents::autonomy::{AutonomyProfile, TaskResumeInput, TaskRunStatus};
use ai_agents::llm::{FinishReason, LLMResponse};
use ai_agents_llm::mock::MockLLMProvider;

#[tokio::test]
#[ignore = "requires native Linux bubblewrap and a rustup toolchain"]
async fn legacy_choice_survives_guidance_edit_test_and_next_request() -> Result<()> {
    let folder = tempfile::tempdir()?;
    let root = folder.path();
    fs::create_dir(root.join("src"))?;
    fs::write(
        root.join("Cargo.toml"),
        "[package]\nname='choice'\nversion='0.1.0'\nedition='2021'\n",
    )?;
    fs::write(
        root.join("Cargo.lock"),
        "version = 4\n[[package]]\nname='choice'\nversion='0.1.0'\n",
    )?;
    let source = root.join("src/lib.rs");
    fs::write(
        &source,
        "pub const VALUE: u32 = 0;\n#[test] fn selected() {assert_eq!(VALUE,9);}\n",
    )?;
    let yaml = r#"name: Consumer
system_prompt: Help the operator.
llm: {provider: openai, model: fixture}
tools: [file_read, file_edit, command]
context: {workspace_root: {type: runtime, required: true}}
tool_security: {enabled: true, fail_closed: true}
autonomy: {enabled: true, completion: {response_not_empty: true}, hitl: {on_approval_required: pause_run, on_user_question: pause_run}}
states: {initial: work, states: {work: {}}}
"#;
    let state = Arc::new(State {
        root: root.into(),
        local: Default::default(),
        permissions: Default::default(),
        selection: None,
        watch: Default::default(),
        review: Default::default(),
        tested: Default::default(),
        awaiting_validation: Default::default(),
        results: None,
    });
    state.refresh()?;
    let mut extensions = AutonomyExtensions::builtins();
    evidence::install_checks(&mut extensions, state.clone(), ["work".to_owned()])?;
    let mut provider = MockLLMProvider::new("fixture");
    let text = |s: &str| LLMResponse::new(s, FinishReason::Stop);
    let tool = |id: &str, name: &str, arguments: Value| {
        LLMResponse::new("", FinishReason::ToolCall)
            .with_tool_calls(vec![
                serde_json::from_value(json!({"id":id,"name":name,"arguments":arguments})).unwrap(),
            ])
            .unwrap()
    };
    let score = |n: f64| text(&json!({"overall_score":n}).to_string());
    let selected = evidence::restricted_check_id(
        &json!(root),
        &json!(["cargo", "test", "--locked", "--offline", "--lib"]),
        "selected",
    );
    for response in [
        text("Yes."),
        text("Claimed complete."),
        score(0.5),
        score(1.),
        score(1.),
        score(1.),
        tool("read", "file_read", json!({"path":source})),
        tool(
            "edit",
            "file_edit",
            json!({"path":source,"old_text":"u32 = 0","new_text":"u32 = 9"}),
        ),
        tool(
            "check",
            "command",
            json!({"cwd":root,"argv":["cargo","test","--locked","--offline","--lib"],"expected_test":"selected"}),
        ),
        text("Changed to nine and verified selected."),
        text(
            &json!({"resolved":true,"commands":[{"kind":"check", "id":selected,"count":1}]})
                .to_string(),
        ),
        score(1.),
        text("Nine."),
    ] {
        provider.add_response(response);
    }
    let agent = AgentBuilder::from_prepared_spec(declaration(yaml, root, None)?)
        .tools(workspace_tools(&state, &Default::default())?)
        .hooks(state.clone())
        .llm(Arc::new(provider.clone()))
        .auto_configure_features()?
        .autonomy_extensions(extensions)
        .approval_handler(crate::CliApprovalHandler::from_metadata(None))
        .task_interaction_delivery(true)
        .build_task_host()
        .await?;
    agent.set_command_runner(Arc::new(command::CargoRunner {
        root: root.into(),
        toolchain: installed_toolchain()?,
        state: state.clone(),
    }));
    let runner = agent.task_runner()?;
    let choices = "Compare seven first and nine second.";
    assert_eq!(
        runner.run(choices, None).await?.run.status,
        TaskRunStatus::Completed
    );
    let profile: AutonomyProfile = serde_yaml::from_str(
        r#"
conversation_context: session
premature_finish: {action: ask_user, on_unavailable: stop}
validation: {checks: [{id: work, adapter: repository.receipts, schedule: completion, config: {criteria: [Check the requested change and test.]}}]}
completion: {validator_passed: work}
"#,
    )?;
    let objective = "Apply the second option and run its test.";
    let pending = runner
        .run_with_overrides(objective, None, &profile)
        .await?
        .run;
    let id = pending.key.run_id.clone();
    assert!(matches!(
        runner
            .task_interaction(&id, pending.revision)
            .await?
            .unwrap()
            .prompt,
        TaskHostPrompt::Question(_)
    ));
    let mut result = runner
        .resume(
            &id,
            pending.revision,
            TaskResumeInput::UserAnswer {
                request_id: pending.pending.unwrap().id,
                answer: json!("Continue with the original choice."),
            },
        )
        .await?;
    for expected in ["file_edit", "command"] {
        let review = runner
            .task_interaction(&id, result.run.revision)
            .await?
            .expect("expected approval");
        assert!(
            matches!(&review.prompt,TaskHostPrompt::Approval{trigger,..} if trigger["name"]==expected)
        );
        state.presenting(&review);
        result = runner
            .resume(
                &id,
                result.run.revision,
                TaskResumeInput::Approval {
                    request_id: review.request_id,
                    result: ai_agents::ApprovalResult::approved(),
                },
            )
            .await?;
    }
    assert_eq!(result.run.status, TaskRunStatus::Completed);
    assert!(fs::read_to_string(source)?.contains("u32 = 9"));
    assert_eq!(state.tested.lock().unwrap().commands.len(), 1);
    let calls = provider.call_history();
    assert!(calls[1].messages.iter().any(|m| m.content == choices));
    let data: Value =
        serde_json::from_str(&calls.last().unwrap().messages.last().unwrap().content)?;
    let judged: Value = serde_json::from_str(data["response"].as_str().unwrap())?;
    assert_eq!(judged["preceding_exchange"]["operator"], choices);
    assert!(
        judged["current_task_receipts"]
            .as_array()
            .unwrap()
            .iter()
            .any(|r| r["verified_on_current_files"] == true)
    );
    let follow: AutonomyProfile = serde_yaml::from_str("conversation_context: session")?;
    assert_eq!(
        runner
            .run_with_overrides("What did we select?", None, &follow)
            .await?
            .run
            .status,
        TaskRunStatus::Completed
    );
    assert!(
        provider
            .last_call()
            .unwrap()
            .messages
            .iter()
            .any(|m| m.content.contains("Changed to nine"))
    );
    Ok(())
}

#[tokio::test]
async fn edit_diagnostics_reread_requires_a_new_decision() -> Result<()> {
    use ai_agents::tools::{ToolApprovalRecord, ToolApprovalStatus};
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("notes");
    fs::write(&path, "draft\n")?;
    let state = Arc::new(State {
        root: dir.path().into(),
        local: Default::default(),
        selection: None,
        permissions: Default::default(),
        watch: Default::default(),
        review: Default::default(),
        results: None,
        tested: Default::default(),
        awaiting_validation: Default::default(),
    });
    let tools = workspace_tools(&state, &Default::default())?;
    let input = json!({"path":path});
    let read = || tools.get("file_read").unwrap();
    let ctx = ToolExecutionContext::test("file_read");
    let old = state.refresh()?;
    assert!(read().execute(input.clone(), ctx.clone()).await.success);
    let args = json!({"path":path,"old_text":"draft","new_text":"done","dry_run":true});
    let propose = |version| {
        let epoch = state.permissions.lock().unwrap().epoch;
        *state.review.lock().unwrap() = Some(Review {
            id: "review".into(),
            tool: "file_edit".into(),
            args: args.clone(),
            epoch,
            token: Some(version),
            remember: false,
            challenge: None,
        });
    };
    propose(old.clone());
    fs::write(&path, "draft\ndraft\n")?;
    let mut edit_ctx = ToolExecutionContext::test("file_edit");
    edit_ctx.policy_snapshot = json!({"read_paths":[dir.path()], "write_paths":[dir.path()], "require_read_before_write":true});
    edit_ctx.approval = Some(ToolApprovalRecord {
        status: ToolApprovalStatus::Approved,
        reason: None,
        modified_arguments: None,
    });
    let edit = tools.get("file_edit").unwrap();
    let stale = edit.execute(args.clone(), edit_ctx.clone()).await;
    assert!(!stale.success && stale.output.contains("fresh approval"));
    let result = read().execute(input, ctx).await;
    assert!(result.success);
    let new = state.current().unwrap();
    assert_ne!(new, old);
    assert_eq!(result.metadata.unwrap()["_workspace_read"], new);
    assert!(!edit.execute(args.clone(), edit_ctx.clone()).await.success);
    propose(new);
    let hint = edit.execute(args.clone(), edit_ctx).await;
    assert!(
        !hint.success && hint.output.contains("lines [1, 2]"),
        "{}",
        hint.output
    );
    assert_eq!(fs::read_to_string(path)?, "draft\ndraft\n");
    Ok(())
}

#[test]
fn edit_diagnostics_never_expand_the_read_grant() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let yaml = r#"name: Edits
system_prompt: Inspect.
llm: {provider: openai, model: fixture}
tools: [file_read, file_edit]
context: {workspace_root: {type: runtime, required: true}}
tool_security:
  enabled: true
  fail_closed: true
  tools:
    file_read: {blocked_paths: [private]}
    file_edit: {blocked_paths: [readonly]}
states: {initial: work, states: {work: {}}}
"#;
    let policy = local::Policy::default();
    for local in [None, Some(&policy)] {
        let prepared = declaration(yaml, dir.path(), local)?;
        let edit = &prepared.spec().tool_security.tools["file_edit"];
        for name in ["private", "readonly"] {
            assert!(
                edit.blocked_paths
                    .contains(&dir.path().join(name).display().to_string())
            );
        }
        let narrow = yaml.replace("work: {}", "work: {tools: [file_edit]}");
        let prepared = declaration(&narrow, dir.path(), local)?;
        assert!(
            prepared.spec().tool_security.tools["file_edit"]
                .read_paths
                .is_empty()
        );
    }
    Ok(())
}

#[tokio::test]
async fn repository_compaction_reaches_the_selected_model() -> Result<()> {
    use ai_agents::Agent;
    let dir = tempfile::tempdir()?;
    let yaml = r#"name: History
system_prompt: Inspect.
llm: {provider: openai, model: fixture}
tools: []
context: {workspace_root: {type: runtime, required: true}}
tool_security: {enabled: true, fail_closed: true}
states: {initial: work, states: {work: {}}}
max_context_tokens: 10000
memory: {type: compacting, compress_at_context_percent: 80, max_summary_length: 25000, summarize_batch_size: 2, max_recent_messages: 2}
"#;
    let mut model = MockLLMProvider::new("one-binding");
    model.set_responses(
        [
            "a",
            "b",
            "c",
            "d",
            "first",
            "second",
            "combined",
            "third",
            "merged latest",
            "answer",
        ]
        .map(String::from)
        .to_vec(),
        false,
    );
    let agent = AgentBuilder::from_prepared_spec(declaration(yaml, dir.path(), None)?)
        .llm(Arc::new(model.clone()))
        .build()?;
    for marker in ["original", "correction", "recheck", "keep original"] {
        agent
            .chat(&format!("{marker} {}", "한".repeat(200)))
            .await?;
    }
    assert_eq!(model.call_count(), 4);
    model.set_input_token_limit(Some(900));
    agent.chat("now?").await?;
    let calls = model.call_history();
    assert_eq!(calls.len(), 10);
    for (request, expected) in
        calls[4..9]
            .iter()
            .zip(["original", "correction", "second", "recheck", "combined"])
    {
        assert!(
            request
                .messages
                .iter()
                .any(|m| m.content.contains(expected))
        );
        assert!(
            !request
                .messages
                .iter()
                .any(|m| m.content.contains("keep original") || m.content.contains("now?"))
        );
    }
    for expected in ["merged latest", "keep original", "now?"] {
        assert!(
            calls[9]
                .messages
                .iter()
                .any(|m| m.content.contains(expected))
        );
    }
    Ok(())
}

#[tokio::test]
async fn repository_compaction_is_explicit_and_provider_free_at_validation() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let recipe = &fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples/yaml/code-agent/repository.yaml"),
    )?;
    let compact =
        "memory: {type: compacting, compress_at_context_percent: 70, max_summary_length: 25000}";
    let yaml = format!("{recipe}\n{compact}\ntool_output: {{enabled: true}}\n");
    let local = local::Policy::default();
    for policy in [None, Some(&local)] {
        let original = declaration(recipe, dir.path(), policy)?;
        assert!(!original.spec().memory.is_compacting());
        assert!(!original.spec().observability.enabled);
        let observed = declaration(
            &format!("{recipe}\nobservability: {{enabled: true}}"),
            dir.path(),
            policy,
        )?;
        let config = &observed.spec().observability;
        assert!(
            config.enabled
                && !config.export.write_report
                && !config.export.write_raw_events
                && !config.privacy.hash_inputs
        );
        for option in [
            "privacy: {include_prompts: true}",
            "export: {write_report: true}",
            "cost: {pricing_file: outside}",
        ] {
            assert!(
                declaration(
                    &format!("{recipe}\nobservability: {{enabled: true, {option}}}"),
                    dir.path(),
                    policy
                )
                .is_err()
            );
        }
        let prepared = declaration(&yaml, dir.path(), policy)?;
        assert_eq!(prepared.compaction_policy().max_summary_length, Some(25000));
        assert_eq!(
            prepared.compaction_policy().compress_at_context_percent,
            Some(70)
        );
        assert!(prepared.output_policy().enabled);
        for suffix in [
            "actor_memory: {}",
            "facts: {}",
            "relationships: {}",
            "session: {}",
            "summarizer_llm: private",
            "token_budget: {}",
        ] {
            let invalid = yaml.replace("25000}", &format!("25000, {suffix}}}"));
            assert!(
                declaration(&invalid, dir.path(), policy).is_err(),
                "{suffix}"
            );
        }
        for invalid in [
            yaml.replace(": 70,", ": 100,"),
            yaml.replace("compacting", "in-memory"),
            yaml.replace("25000", "0"),
        ] {
            assert!(declaration(&invalid, dir.path(), policy).is_err());
        }
    }
    run(
        &yaml,
        dir.path(),
        RepositoryOptions {
            check_only: true,
            ..Default::default()
        },
    )
    .await?;
    Ok(())
}

// Validate both repository modes without requesting operator consent or starting any process.
#[test]
fn output_grants_survive_repository_preparation_only_with_memory_policy() -> Result<()> {
    let fixture = tempfile::tempdir()?;
    let root = fixture.path();
    let yaml = r#"name: Lookup
system_prompt: Inspect.
llm: {provider: openai, model: fixture}
tool_output: {enabled: true, storage: {mode: memory, ttl_seconds: 15}}
tools: [command, read_output, search_output]
context: {workspace_root: {type: runtime, required: true}}
tool_security: {enabled: true, fail_closed: true}
states: {initial: work, states: {work: {tools: [read_output]}}}
"#;
    let policy = local::Policy::default();
    for local in [None, Some(&policy)] {
        let prepared = declaration(yaml, root, local)?;
        let original = PreparedAgentSpec::from_yaml_strict(yaml)?;
        assert_eq!(
            prepared.task_iteration_policy(),
            original.task_iteration_policy()
        );
        assert_eq!(prepared.output_policy(), original.output_policy());
        assert_eq!(prepared.output_policy().storage.ttl_seconds, Some(15));
        let unsupported = format!(
            "{yaml}memory: {{facts: {{enabled: true, extraction: {{interval_turns: 3}}}}}}\n"
        );
        assert!(PreparedAgentSpec::from_yaml_strict(&unsupported).is_ok());
        let error = declaration(&unsupported, root, local).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("unsupported repository host setting"),
            "{error}"
        );
        for id in ["read_output", "search_output"] {
            assert!(prepared.spec().tool_security.tools.contains_key(id));
        }
        assert_eq!(
            prepared.spec().states.as_ref().unwrap().states["work"]
                .tools
                .as_ref()
                .unwrap()
                .len(),
            1
        );
        assert!(declaration(&yaml.replace("mode: memory", "mode: disk"), root, local).is_err());
        assert!(
            declaration(
                &yaml.replace("enabled: true, storage", "enabled: false, storage"),
                root,
                local
            )
            .is_err()
        );
    }
    Ok(())
}
