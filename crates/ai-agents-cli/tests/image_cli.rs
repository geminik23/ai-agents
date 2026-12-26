//! Exercise actual terminal acquisition and model HTTP requests, never a live provider.
#[test]
fn binary_store_binding_is_explicit_and_excludes_ordinary_cleanup() {
    let run = |args: &[&str]| {
        std::process::Command::new(env!("CARGO_BIN_EXE_ai-agents-cli"))
            .arg("run")
            .args(args)
            .output()
            .unwrap()
    };
    let help = run(&["--help"]);
    assert!(help.status.success());
    let text = String::from_utf8(help.stdout).unwrap();
    assert!(text.contains("--attachment-store <NAME=DIR>"));
    assert!(text.contains("--allow-session-cleanup"));
    let tmp = tempfile::tempdir().unwrap();
    let yaml = tmp.path().join("agent.yaml");
    std::fs::write(&yaml, "name: demo\nsystem_prompt: test\n").unwrap();
    let path = yaml.to_str().unwrap();
    let conflict = run(&[
        path,
        "--attachment-store",
        "media=media",
        "--allow-session-cleanup",
        "--actor",
        "a",
    ]);
    assert_eq!(conflict.status.code(), Some(2));
    let unrelated = run(&[path, "--attachment-store", "media=media"]);
    assert!(!unrelated.status.success());
    assert!(String::from_utf8_lossy(&unrelated.stderr).contains("external image policy"));
    std::fs::write(&yaml, "name: demo\nsystem_prompt: test\nattachments: {images: {retention: persistent, store: {kind: external, name: media}}}\n").unwrap();
    let piped = run(&[path, "--attachment-store", "media=media"]);
    assert!(!piped.status.success());
    assert!(String::from_utf8_lossy(&piped.stderr).contains("interactive ordinary host"));
}

#[cfg(unix)]
#[test]
fn image_turns_through_real_terminals() {
    let result = std::process::Command::new("python3")
        .args([
            "-B",
            concat!(env!("CARGO_MANIFEST_DIR"), "/tests/image_terminal.py"),
            env!("CARGO_BIN_EXE_ai-agents-cli"),
        ])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
}
