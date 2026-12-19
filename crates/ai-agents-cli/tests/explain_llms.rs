use ai_agents_cli::{Cli, Command, ValidateArgs};
use std::process::Command as Process;

#[test]
fn embedded_cli_still_accepts_existing_literals_and_matches() {
    let cli = Cli {
        command: Command::Validate(ValidateArgs {
            trusted_workspace: None,
            agent: "agent.yaml".into(),
        }),
    };
    match cli.command {
        Command::Validate(args) => assert!(args.trusted_workspace.is_none()),
        Command::Task(_) | Command::Run(_) | Command::Eval(_) => unreachable!(),
    }
}

#[test]
fn selection_tracks_each_local_and_inheritance_source() {
    let mut yaml =
        include_str!("../../../examples/yaml/reasoning/hierarchical_routing.yaml").to_owned();
    for (source, alias, remove) in [
        (
            "process.input[0].config.llm",
            "structured",
            "llm: structured",
        ),
        ("llm.router.process.detect", "fast", "detect: fast"),
        (
            "llm.router.process.default",
            "classifier",
            "default: classifier",
        ),
        ("llm.router.default", "fast", "default: fast"),
        ("llm.default", "main", ""),
    ] {
        let spec = ai_agents::spec::AgentSpec::from_yaml_strict(&yaml).unwrap();
        let text = spec.explain_llms().unwrap();
        assert!(
            text.contains(&format!(
                "process.input[0] [process.detect] -> {alias} (from {source})"
            )),
            "{text}"
        );
        yaml = yaml.replacen(remove, "", 1);
    }
}

#[test]
fn explanation_separates_legacy_mapping_and_invalid_local_bindings() {
    let source = "name: demo\nsystem_prompt: secret-prompt\nllms:\n  default: {provider: openai-compatible, model: private-model, base_url: 'https://private.invalid/?secret-query', api_key_env: SECRET_KEY}\n  other: {provider: cohere, model: other}\nprocess:\n  input:\n    - {type: detect, config: {detect: [language]}}\n    - {type: detect, config: {llm: other, detect: [language]}}\n";
    for router in [
        "",
        "llm: {router: null}",
        "llm: {router: other}",
        "llm: {router: {}}",
    ] {
        let spec =
            ai_agents::spec::AgentSpec::from_yaml_strict(&format!("{source}{router}")).unwrap();
        let text = spec.explain_llms().unwrap();
        assert_eq!(text.contains("Router mapping"), router.contains("{}"));
        assert_eq!(
            text.contains("process.input[0] [process.detect] -> other"),
            router.ends_with("other}")
        );
        assert!(text.contains(
            "process.input[1] [process.detect] -> other (from process.input[1].config.llm)"
        ));
        assert!(text.contains("[legacy preset]"));
        assert!(
            !text.contains("secret") && !text.contains("SECRET_KEY") && !text.contains("gpt-4")
        );
    }
    let bad = source.replace("llm: other", "llm: typo");
    let spec = ai_agents::spec::AgentSpec::from_yaml_strict(&format!("{bad}llm: {{router: {{}}}}"))
        .unwrap();
    assert!(
        spec.explain_llms()
            .unwrap_err()
            .to_string()
            .contains("process.input[1].config.llm")
    );
}

#[test]
fn choice_only_routing_and_inactive_declarations_do_not_imply_calls() {
    let yaml = r#"
name: decisions
system_prompt: test
llms:
  writer: {provider: openai, model: text}
  selector: {provider: openai, model: choice, protocol: decisions}
llm:
  default: writer
  router: {orchestration: {routing: selector}, memory: {facts: writer}}
spawner:
  orchestration_tools: [route_to_agent]
"#;
    let spec = ai_agents::spec::AgentSpec::from_yaml_strict(yaml).unwrap();
    let report = spec.explain_llms().unwrap();
    assert!(report.contains("[orchestration.routing] -> selector (from llm.router.orchestration.routing) | openai/choice | decisions [choice only; not text generation]"));
    assert!(report.contains("llm.router.memory.facts"));
    assert!(!report.contains("[memory.facts]"));
    let bad = ai_agents::spec::AgentSpec::from_yaml_strict(
        &yaml.replace("facts: writer", "facts: missing"),
    )
    .unwrap();
    assert!(
        bad.explain_llms()
            .unwrap_err()
            .to_string()
            .contains("llm.router.memory.facts")
    );
}

#[test]
fn binary_explains_real_example_without_credentials() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/yaml/reasoning/hierarchical_routing.yaml"
    );
    for explain in [false, true] {
        let mut command = Process::new(env!("CARGO_BIN_EXE_ai-agents-cli"));
        command.env_clear().args(["validate", path]);
        if explain {
            command.arg("--explain-llms");
        }
        let output = command.output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let text = String::from_utf8(output.stdout).unwrap();
        assert!(text.contains("Valid agent spec:"));
        assert_eq!(
            text.contains(
                "process.input[0] [process.detect] -> structured (from process.input[0].config.llm)"
            ),
            explain
        );
        assert_eq!(text.contains("skills[0].steps[0] -> main"), explain);
        assert_eq!(text.contains("[state.transition] -> precise"), explain);
    }
}
