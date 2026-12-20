//! Exercise actual terminal acquisition and model HTTP requests, never a live provider.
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
