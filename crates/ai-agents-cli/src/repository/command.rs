// Supported commands run on a private, read-only projection of visible regular files.
use super::*;
use ai_agents::tools::CommandExecutionState;

pub(super) fn commands() -> Vec<Vec<String>> {
    ["", " --lib", " --tests"]
        .map(|suffix| {
            format!("cargo test --locked --offline{suffix}")
                .split_whitespace()
                .map(str::to_owned)
                .collect()
        })
        .into()
}

// Template variables are individual argv operands; the runner validates their narrower grammar again at dispatch.
pub(super) fn templates() -> Value {
    let mut rules = Vec::new();
    for suffix in [
        "--test {target}",
        "--test {target} {case}",
        "--test {target} {case} -- --exact",
        "--lib {case}",
        "{case}",
    ] {
        let words = format!("cargo test --locked --offline {suffix}");
        rules.push(json!({"name":format!("cargo-test-{}",rules.len()),"argv":words.split_whitespace().collect::<Vec<_>>()}));
    }
    Value::Array(rules)
}

fn allowed(argv: &[String]) -> bool {
    let args: Vec<_> = argv.iter().map(String::as_str).collect();
    let Some(rest) = args.strip_prefix(&["cargo", "test", "--locked", "--offline"]) else {
        return false;
    };
    let ident = |s: &str| {
        !s.is_empty()
            && !s.starts_with('-')
            && s.bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-' | b':'))
    };
    match rest {
        [] | ["--tests"] | ["--lib"] => true,
        [case] | ["--lib", case] => ident(case),
        ["--test", target] => ident(target),
        ["--test", target, case] | ["--test", target, case, "--", "--exact"] => {
            ident(target) && ident(case)
        }
        _ => false,
    }
}

pub(super) struct CargoRunner {
    pub root: PathBuf,
    pub toolchain: PathBuf,
    pub state: Arc<State>,
}

pub(super) fn unavailable(reason: impl ToString) -> CommandResponse {
    CommandResponse {
        termination: "unavailable".into(),
        execution_state: CommandExecutionState::NotStarted,
        stderr: reason.to_string(),
        combined_output: reason.to_string(),
        ..Default::default()
    }
}
#[async_trait]
impl CommandRunner for CargoRunner {
    async fn run_command(
        &self,
        mut req: CommandRequest,
        ctx: ToolExecutionContext,
    ) -> CommandResponse {
        if !allowed(&req.argv) || req.cwd.as_deref() != self.root.to_str() || !req.env.is_empty() {
            return unavailable("command outside the repository test policy");
        }
        let Some(version) = self.state.current() else {
            return unavailable("repository changed before command");
        };
        let projection = match tempfile::tempdir() {
            Ok(p) => p,
            Err(e) => return unavailable(e),
        };
        let proj = projection.path();
        if proj.starts_with(&self.root) {
            return unavailable("choose TMPDIR outside the repository for isolated test inputs");
        }
        if let Err(err) = tree::walk(
            &self.root,
            |p| fs::create_dir_all(proj.join(p.strip_prefix(&self.root).unwrap())),
            |p| fs::copy(p, proj.join(p.strip_prefix(&self.root).unwrap())).map(|_| ()),
        ) {
            return unavailable(err);
        }
        if self.state.current().as_ref() != Some(&version) {
            return unavailable("repository changed while preparing test inputs");
        }
        let argv = req.argv.clone();
        let mut isolated:Vec<String>="/usr/bin/bwrap --unshare-all --die-with-parent --new-session --clearenv --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib64 /lib64 --ro-bind /etc/alternatives /etc/alternatives --proc /proc --dev /dev --tmpfs /tmp --ro-bind".split_whitespace().map(str::to_owned).collect();
        isolated.extend([
            self.toolchain.to_string_lossy().into_owned(),
            "/toolchain".into(),
            "--ro-bind".into(),
            proj.to_string_lossy().into_owned(),
            "/project".into(),
        ]);
        isolated.extend("--chdir /project --setenv PATH /toolchain/bin:/usr/bin --setenv HOME /tmp --setenv CARGO_TARGET_DIR /tmp/target /toolchain/bin/cargo".split_whitespace().map(str::to_owned));
        isolated.extend_from_slice(&argv[1..]);
        req.argv = isolated;
        let mut response = ProcessCommandRunner.run_command(req, ctx).await;
        response.argv_redacted = argv;
        response
    }
}

// Only an actual complete Cargo receipt for the test named in the reviewed operands can close the gate.
pub(super) fn passed(receipt: &Value, name: &str) -> bool {
    !name.is_empty()
        && !name.chars().any(char::is_whitespace)
        && finished(receipt)
        && receipt["stdout"].as_str().is_some_and(|stdout| {
            stdout
                .lines()
                .any(|line| line == format!("test {name} ... ok"))
        })
}

pub(super) fn finished(receipt: &Value) -> bool {
    receipt["exit_code"] == 0
        && receipt["success"] == true
        && receipt["truncated"] == false
        && receipt["execution_state"] == "finished"
        && receipt["termination"] == "exited"
}

// A shortened Cargo log cannot establish the origin of a matching line. Keep the strict legacy gate.
pub(super) fn assess(
    process: Option<ai_agents::tools::output::ProcessEvidence>,
    receipt: &Value,
    name: &str,
    local: bool,
    check: Option<&local::Check>,
    fresh: bool,
) -> outcomes::Receipt {
    use outcomes::Receipt::*;
    let Some(process) = process else {
        return Unavailable;
    };
    if process.exit != 0 {
        return Failed;
    }
    if let Some(check) = check {
        return match check.verified(fresh, process.stdout_line) {
            Some(true) => Verified,
            Some(false) => Failed,
            None => Unavailable,
        };
    }
    if !local && passed(receipt, name) {
        Verified
    } else {
        Unavailable
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn incomplete_display_is_not_failure_or_authority() {
        use ai_agents::tools::output::ProcessEvidence;
        use outcomes::Receipt::*;
        let receipt = json!({"execution_state":"finished","termination":"exited","success":true,"exit_code":0,"truncated":true,"stdout":"test boundary ... ok"});
        let proof = Some(ProcessEvidence {
            exit: 0,
            stdout_line: Some(true),
        });
        assert_eq!(
            assess(proof, &receipt, "boundary", false, None, true),
            Unavailable
        );
        let check: local::Check = serde_json::from_value(
            json!({"id":"test","argv":["check"],"evidence":{"type":"stdout_line","line":"ok"}}),
        )
        .unwrap();
        assert_eq!(
            assess(proof, &receipt, "", true, Some(&check), true),
            Verified
        );
        assert_eq!(
            assess(None, &receipt, "", true, Some(&check), true),
            Unavailable
        );
        assert_eq!(
            assess(
                Some(ProcessEvidence {
                    exit: 1,
                    stdout_line: None
                }),
                &receipt,
                "",
                true,
                Some(&check),
                true
            ),
            Failed
        );
    }

    #[test]
    fn named_test_requires_complete_successful_execution() {
        let receipt = json!({
            "execution_state": "finished", "termination": "exited", "exit_code": 0,
            "success": true, "truncated": false, "stdout": "test boundary ... ok\n"
        });
        assert!(passed(&receipt, "boundary"));
        for (key, value) in [
            ("truncated", json!(true)),
            ("execution_state", json!("not_started")),
            ("termination", json!("unavailable")),
            ("exit_code", json!(101)),
            ("success", json!(false)),
            ("stdout", json!("running 0 tests")),
            ("stdout", json!("test other::boundary ... ok")),
        ] {
            let mut incomplete = receipt.clone();
            incomplete[key] = value;
            assert!(!passed(&incomplete, "boundary"), "{key}");
        }
    }

    #[test]
    fn cargo_selectors_cannot_supply_cargo_options() {
        for (suffix, ok) in [
            ("--test settings precedence", true),
            ("--test settings precedence -- --exact", true),
            ("--test --config false", false),
            ("--test ../settings", false),
            ("--config alternate", false),
            ("--test settings --list", false),
        ] {
            let argv = format!("cargo test --locked --offline {suffix}")
                .split_whitespace()
                .map(str::to_owned)
                .collect::<Vec<_>>();
            assert_eq!(allowed(&argv), ok, "{suffix}");
        }
    }
}
