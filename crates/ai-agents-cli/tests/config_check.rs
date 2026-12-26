use std::{fs, path::Path, process::Command};

const ROUTER: &str =
    include_str!("../../../examples/yaml/orchestration/customer_support_router.yaml");
const RESTART: &str = include_str!("../../../examples/yaml/autonomy/restartable_analysis.yaml");
const BUFFER: &str =
    include_str!("../../../examples/yaml/runtime-optimization/buffered_streaming.yaml");
const CHILD: &str = "name: Child\nsystem_prompt: private-sentinel\n";
const SUITE: &str =
    "name: check\nagent: agents/root.yaml\nscenarios: [{id: check, turns: [{input: test}]}]\n";

struct Case(std::path::PathBuf);
impl Drop for Case {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
impl Case {
    fn new() -> Self {
        let root = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        fs::create_dir(&root).unwrap();
        fs::create_dir_all(root.join("agents/agents")).unwrap();
        fs::write(root.join("suite.yaml"), SUITE).unwrap();
        for child in ["billing", "technical"] {
            fs::write(
                root.join(format!("agents/agents/{child}_agent.yaml")),
                CHILD,
            )
            .unwrap();
        }
        Self(root)
    }
    fn check(&self, yaml: &str, expected: &[&str]) {
        fs::write(self.0.join("agents/root.yaml"), yaml).unwrap();
        for args in [
            &["validate", "agents/root.yaml"][..],
            &["validate", "agents/root.yaml", "--explain-llms"],
            &[
                "eval",
                "--scenarios",
                "suite.yaml",
                "--dry-config-check",
                "--agent",
                "agents/root.yaml",
            ],
            &["eval", "--scenarios", "suite.yaml", "--dry-config-check"],
        ] {
            check_process(&self.0, args, expected);
        }
    }
}
fn check_process(root: &Path, args: &[&str], expected: &[&str]) {
    let output = Command::new(env!("CARGO_BIN_EXE_ai-agents-cli"))
        .env_clear()
        .current_dir(root)
        .args(args)
        .output()
        .unwrap();
    let error = String::from_utf8_lossy(&output.stderr);
    let code = if expected.is_empty() {
        0
    } else if args[0] == "validate" {
        1
    } else {
        2
    };
    assert_eq!(output.status.code(), Some(code), "{args:?}: {error}");
    for text in expected {
        assert!(error.contains(text), "{args:?}: missing {text} in {error}");
    }
    assert!(!error.contains("private-sentinel"));
    assert_eq!(fs::read_dir(root).unwrap().count(), 2);
    assert_eq!(fs::read_dir(root.join("agents")).unwrap().count(), 2);
}

#[test]
fn config_checks_do_not_start_services_or_create_storage() {
    let c = Case::new();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let endpoint = listener.local_addr().unwrap();
    let yaml = format!(
        "name: Offline\nsystem_prompt: test\nllm: {{provider: openai-compatible, model: offline, base_url: 'http://{endpoint}/v1', api_key_env: ABSENT_TEST_KEY}}\nstorage: {{type: sqlite, path: forbidden.sqlite}}\ntools:\n  - {{name: never, type: mcp, transport: stdio, command: missing-mcp-test-program, args: []}}\n"
    );
    c.check(&yaml, &[]);
    assert_eq!(
        listener.accept().unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );
}

// Mutate the parsed example: a multiline text replacement can silently do nothing on a CRLF checkout.
fn disabled_persistence(source: &str) -> serde_yaml::Value {
    let mut spec: serde_yaml::Value = serde_yaml::from_str(source).unwrap();
    let autonomy = &mut spec["autonomy"];
    assert_eq!(autonomy["enabled"].as_bool(), Some(true));
    let persistence = &mut autonomy["persistence"];
    assert_eq!(persistence["enabled"].as_bool(), Some(true));
    assert_eq!(persistence["resume_on_start"].as_bool(), Some(true));
    persistence["enabled"] = false.into();
    spec
}

// Explicit output options and a real-provider suite must not turn a dry check into an attempt.
#[test]
fn dry_check_skips_real_attempt_and_report_even_with_output_options() {
    let c = Case::new();
    fs::write(
        c.0.join("suite.yaml"),
        format!("{SUITE}fixtures:\n  llm: {{mode: real}}\n"),
    )
    .unwrap();
    let args = [
        "eval",
        "--scenarios",
        "suite.yaml",
        "--dry-config-check",
        "--output",
        "reports",
        "--junit",
    ];
    for (yaml, expected) in [
        (RESTART.to_owned(), &[][..]),
        (
            serde_yaml::to_string(&disabled_persistence(RESTART)).unwrap(),
            &["persistence.enabled", "resume_on_start"][..],
        ),
    ] {
        fs::write(c.0.join("agents/root.yaml"), yaml).unwrap();
        check_process(&c.0, &args, expected);
        assert!(!c.0.join("reports").exists());
        assert!(!c.0.join("data").exists());
        assert!(!c.0.join("agents/data").exists());
    }
}

#[test]
fn nested_and_multi_agent_targets_are_checked() {
    let c = Case::new();
    for (field, value) in [
        ("delegate", "missing"),
        ("concurrent", "{agents: [missing]}"),
        ("group_chat", "{participants: [{id: missing}]}"),
        ("pipeline", "{stages: [missing]}"),
        (
            "handoff",
            "{initial_agent: missing, available_agents: [missing]}",
        ),
    ] {
        let yaml = format!(
            "name: Parent\nsystem_prompt: test\nstates:\n  initial: outer\n  states:\n    outer:\n      initial: inner\n      states:\n        inner:\n          {field}: {value}\n"
        );
        c.check(
            &yaml,
            &[
                &format!("states.states.outer.states.inner.{field}"),
                "missing",
            ],
        );
    }
}

#[test]
fn standalone_checks_do_not_spawn_children() {
    let c = Case::new();
    c.check(ROUTER, &[]);
    c.check(
        &ROUTER.replace("agents/technical_agent.yaml", "agents"),
        &["spawner.auto_spawn[1].agent", "technical"],
    );
    #[cfg(unix)]
    c.check(
        &ROUTER.replace("agents/technical_agent.yaml", "/dev/null"),
        &["spawner.auto_spawn[1].agent", "technical"],
    );
    c.check(
        &ROUTER.replace("delegate: billing ", "delegate: billingx "),
        &["states.states.billing_help.delegate", "billingx"],
    );
    c.check(
        &ROUTER.replace("id: technical", "id: billing"),
        &["duplicate", "billing"],
    );
    let path = c.0.join("agents/agents/technical_agent.yaml");
    fs::remove_file(&path).unwrap();
    c.check(
        ROUTER,
        &["spawner.auto_spawn[1].agent", "technical_agent.yaml"],
    );
    for (suffix, reason) in [
        ("oops: [private-sentinel", "invalid child"),
        ("max_iteratons: 1", "invalid child"),
        (
            "parallel_tools: {max_parallel: 0}",
            "parallel_tools.max_parallel",
        ),
        (
            "spawner: {auto_spawn: [{id: x, agent: missing.yaml}]}",
            "nested spawner",
        ),
    ] {
        fs::write(&path, format!("{CHILD}{suffix}\n")).unwrap();
        c.check(ROUTER, &[reason, "technical"]);
    }
}

#[test]
fn session_cleanup_is_an_explicit_local_operator_grant() {
    let c = Case::new();
    let path = c.0.join("agents/root.yaml");
    fs::write(&path, CHILD).unwrap();
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_ai-agents-cli"))
            .env_clear()
            .current_dir(&c.0)
            .args([
                "run",
                "agents/root.yaml",
                "--plain",
                "--allow-session-cleanup",
            ])
            .args(args)
            .output()
            .unwrap()
    };
    assert_eq!(run(&[]).status.code(), Some(2));
    let unsupported = run(&["--actor", "one"]);
    assert_eq!(unsupported.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&unsupported.stderr).contains("ordinary local SQLite"));
}

#[test]
fn retention_requires_positive_representable_durations() {
    let c = Case::new();
    for (field, value) in [
        ("session: {ttl_seconds: 0}", "memory.session.ttl_seconds"),
        (
            "session: {ttl_seconds: 18446744073709551615}",
            "memory.session.ttl_seconds",
        ),
        (
            "actor_memory: {enabled: true, privacy: {retention_days: 0}}",
            "retention_days",
        ),
    ] {
        c.check(
            &format!("name: Test\nsystem_prompt: test\nmemory:\n  {field}\n"),
            &[value],
        );
    }
}

#[test]
fn effective_profiles_and_buffer_policy() {
    let c = Case::new();
    c.check(BUFFER, &[]);
    c.check(
        &BUFFER.replace("buffer_size: 256", "buffer_size: 0"),
        &["streaming.buffer_size"],
    );
    c.check(RESTART, &[]);
    let check = |spec: &serde_yaml::Value, expected: &[&str]| {
        c.check(&serde_yaml::to_string(spec).unwrap(), expected);
    };
    let mut disabled = disabled_persistence(RESTART);
    check(&disabled, &["persistence.enabled", "resume_on_start"]);

    let mut saving = disabled.clone();
    let policy = saving["autonomy"]["persistence"].as_mapping_mut().unwrap();
    policy.remove("resume_on_start");
    policy.insert("save_after_each_step".into(), true.into());
    check(&saving, &["persistence.enabled", "save_after_each_step"]);

    let mut inherited: serde_yaml::Value = serde_yaml::from_str(RESTART).unwrap();
    inherited["autonomy"]["profiles"]["volatile"]["persistence"]["enabled"] = false.into();
    check(&inherited, &["profiles.volatile", "resume_on_start"]);
    inherited["autonomy"]["profiles"]["volatile"]["persistence"]["resume_on_start"] = false.into();
    check(&inherited, &[]);

    disabled["autonomy"]["enabled"] = false.into();
    check(&disabled, &[]);
}

#[test]
fn restart_conflict_survives_both_checkout_line_endings() {
    let c = Case::new();
    let lf = RESTART.replace("\r\n", "\n");
    for source in [&lf, &lf.replace('\n', "\r\n")] {
        let disabled = disabled_persistence(source);
        assert_eq!(
            disabled["autonomy"]["persistence"]["enabled"].as_bool(),
            Some(false)
        );
        c.check(
            &serde_yaml::to_string(&disabled).unwrap(),
            &["persistence.enabled", "resume_on_start"],
        );
    }
}

#[test]
fn eval_reads_declared_children_without_materializing_files() {
    let c = Case::new();
    let yaml = ROUTER.replace(
        "agents/technical_agent.yaml",
        "'{{ eval.workspace }}/child.yaml'",
    );
    fs::write(c.0.join("agents/root.yaml"), yaml).unwrap();
    let args = ["eval", "--scenarios", "suite.yaml", "--dry-config-check"];
    check_process(&c.0, &args, &["child.yaml"]);
    for (source, expected) in [(CHILD, &[][..]), ("bad: true", &["invalid child"][..])] {
        fs::write(
            c.0.join("suite.yaml"),
            format!("{SUITE}fixtures:\n  files:\n    child.yaml: {source:?}\n"),
        )
        .unwrap();
        check_process(&c.0, &args, expected);
    }
}
