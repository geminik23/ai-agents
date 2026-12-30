// Supported commands run on a private, read-only projection of visible regular files.
use super::outcomes::Receipt;
use super::*;
use ai_agents::tools::CommandExecutionState;
use std::cell::Cell;
use std::io::Read;
use tokio::io::AsyncReadExt;
use tokio::net::unix::pipe;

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

// The operator reviews the fixed harness option as part of the restricted adapter, never as a model-supplied path.
const REPORT_PATH: &str = "/libtest-results";
const MAX_REPORT_BYTES: usize = 1024 * 1024;

pub(super) fn confirmation() -> String {
    format!(
        "Run the proposed offline Cargo tests once in the read-only copy? The host passes --logfile {REPORT_PATH} to standard libtest for a temporary result pipe. Only approve trusted test harnesses."
    )
}

// An adapter may only publish the result for its own reviewed dispatch. A command-shaped ToolResult is not evidence.
struct NamedCheck {
    state: Arc<State>,
    call: String,
    name: String,
    verdict: Cell<Option<Receipt>>,
}

tokio::task_local! { static CHECK: NamedCheck; }

pub(super) async fn observe_cargo(
    state: &Arc<State>,
    call: &str,
    name: &str,
    work: impl std::future::Future<Output = ToolResult>,
) -> (ToolResult, Receipt) {
    let check = NamedCheck {
        state: state.clone(),
        call: call.into(),
        name: name.into(),
        verdict: Cell::new(None),
    };
    CHECK
        .scope(check, async {
            let result = work.await;
            let verdict = CHECK.with(|check| check.verdict.get().unwrap_or(Receipt::Unavailable));
            (result, verdict)
        })
        .await
}

// libtest emits one completion record per case, independently of test stdout and stderr.
// A malformed record, duplicate target, ignored case or empty selection cannot prove a pass.
fn named_result(bytes: &[u8], name: &str, success: bool) -> Receipt {
    if bytes.len() > MAX_REPORT_BYTES
        || !bytes.ends_with(b"\n")
        || name.is_empty()
        || name.chars().any(char::is_whitespace)
    {
        return Receipt::Unavailable;
    }
    let Ok(log) = std::str::from_utf8(bytes) else {
        return Receipt::Unavailable;
    };
    let mut matched = None;
    for line in log.lines() {
        let Some((kind, case)) = line.split_once(' ') else {
            return Receipt::Unavailable;
        };
        if !matches!(kind, "ok" | "ignored" | "failed")
            || (success && kind == "failed")
            || case.is_empty()
            || case.chars().any(char::is_whitespace)
        {
            return Receipt::Unavailable;
        }
        if case == name {
            if matched.is_some() {
                return Receipt::Unavailable;
            }
            matched = Some(kind);
        }
    }
    match (matched, success) {
        (Some("ok"), true) => Receipt::Verified,
        (Some("failed"), false) => Receipt::Failed,
        _ => Receipt::Unavailable,
    }
}

// The projection's private parent owns the FIFO. Nothing is written to the source tree or a persistent log.
// Keep the writer open between Cargo targets; drain independently of the command preview and output store.
struct ReportPipe {
    reader: pipe::Receiver,
    keepalive: pipe::Sender,
}
impl ReportPipe {
    fn open(path: &Path) -> std::io::Result<Self> {
        use rustix::fs::{CWD, Mode, mkfifoat};
        mkfifoat(CWD, path, Mode::RUSR | Mode::WUSR)?;
        let reader = pipe::OpenOptions::new().open_receiver(path)?;
        let keepalive = pipe::OpenOptions::new().open_sender(path)?;
        Ok(Self { reader, keepalive })
    }

    // No worker survives cancellation. On interruption do not wait for another writer or infer quiescence.
    async fn collect(
        mut self,
        work: impl std::future::Future<Output = CommandResponse>,
    ) -> (CommandResponse, Option<Vec<u8>>) {
        tokio::pin!(work);
        let mut buffer = vec![0u8; 8192];
        let mut log = Vec::new();
        let response = loop {
            tokio::select! {
                response = &mut work => break response,
                read = self.reader.read(&mut buffer) => match read {
                    Ok(0) | Err(_) => {
                        drop(self);
                        return (work.await, None);
                    }
                    Ok(n) => {
                        let room = MAX_REPORT_BYTES + 1 - log.len();
                        log.extend_from_slice(&buffer[..n.min(room)]);
                    }
                }
            }
        };
        drop(self.keepalive);
        // Consume bytes queued before exit even if the wait future won the last poll. WouldBlock is not EOF.
        let complete = response.execution_state == CommandExecutionState::Finished
            && self.reader.into_nonblocking_fd().ok().is_some_and(|fd| {
                let left = MAX_REPORT_BYTES + 1 - log.len();
                fs::File::from(fd)
                    .take(left as u64)
                    .read_to_end(&mut log)
                    .is_ok()
                    && log.len() <= MAX_REPORT_BYTES
            });
        (response, complete.then_some(log))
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
        let source = projection.path().join("source");
        let proj = source.as_path();
        if projection.path().starts_with(&self.root) {
            return unavailable("choose TMPDIR outside the repository for isolated test inputs");
        }
        let path = projection.path().join("results");
        let report = match fs::create_dir(proj).and_then(|_| ReportPipe::open(&path)) {
            Ok(pipe) => pipe,
            Err(_) => return unavailable("cannot prepare a private libtest result channel"),
        };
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
            "--ro-bind".into(),
            path.to_string_lossy().into_owned(),
            REPORT_PATH.into(),
        ]);
        isolated.extend("--chdir /project --setenv PATH /toolchain/bin:/usr/bin --setenv HOME /tmp --setenv CARGO_TARGET_DIR /tmp/target /toolchain/bin/cargo".split_whitespace().map(str::to_owned));
        isolated.extend_from_slice(&argv[1..]);
        if !argv.iter().any(|arg| arg == "--") {
            isolated.push("--".into());
        }
        isolated.extend(["--logfile".into(), REPORT_PATH.into()]);
        req.argv = isolated;
        let call = ctx.call_id.clone();
        let (mut response, log) = report
            .collect(ProcessCommandRunner.run_command(req, ctx))
            .await;
        let _ = CHECK.try_with(|check| {
            if !Arc::ptr_eq(&check.state, &self.state) || check.call != call {
                return;
            }
            let verdict = if check.verdict.get().is_some()
                || response.execution_state != CommandExecutionState::Finished
                || response.termination != "exited"
                || response.timed_out
                || self.state.current().as_ref() != Some(&version)
            {
                Receipt::Unavailable
            } else {
                // A compiler or harness error with no case record is not a failed execution of the named case.
                match (response.exit_code, log.as_deref()) {
                    (Some(code), Some(bytes)) if (code == 0) == response.success => {
                        named_result(bytes, &check.name, response.success)
                    }
                    _ => Receipt::Unavailable,
                }
            };
            check.verdict.set(Some(verdict));
        });
        response.argv_redacted = argv;
        response
    }
}

pub(super) fn finished(receipt: &Value) -> bool {
    receipt_exit(receipt) == Some(0) && receipt["truncated"] == false
}

// Use the actual bounded command receipt when the host did not collect independent output evidence.
pub(super) fn assess_receipt(
    receipt: &Value,
    check: Option<&local::Check>,
    fresh: bool,
) -> Receipt {
    let Some(exit) = receipt_exit(receipt) else {
        return Receipt::Unavailable;
    };
    // A complete exit is an independent observation. The legacy proof contract still requires
    // the entire transcript to verify a successful named check or a freshly generated file.
    if receipt["truncated"] != false {
        return Receipt::Unavailable;
    }
    let stdout_line = check
        .and_then(local::Check::stdout_target)
        .and_then(|line| {
            receipt["stdout"]
                .as_str()
                .map(|text| text.lines().any(|s| s == line))
        });
    assess_local(
        Some(ai_agents::tools::output::ProcessEvidence { exit, stdout_line }),
        check,
        fresh,
    )
}

// The tool can return a valid envelope even when the process did not start or its status is unknown.
pub(super) fn receipt_exit(receipt: &Value) -> Option<i32> {
    let exit = i32::try_from(receipt["exit_code"].as_i64()?).ok()?;
    (receipt["execution_state"] == "finished"
        && receipt["termination"] == "exited"
        && receipt["timed_out"] != true
        && receipt["success"].as_bool() == Some(exit == 0))
    .then_some(exit)
}

// A local operator check and the restricted harness use different sources of truth.
pub(super) fn assess_local(
    process: Option<ai_agents::tools::output::ProcessEvidence>,
    check: Option<&local::Check>,
    fresh: bool,
) -> Receipt {
    let Some(process) = process else {
        return Receipt::Unavailable;
    };
    if process.exit != 0 {
        return Receipt::Failed;
    }
    match check.and_then(|check| check.verified(fresh, process.stdout_line)) {
        Some(true) => Receipt::Verified,
        Some(false) => Receipt::Failed,
        None => Receipt::Unavailable,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn incomplete_or_unavailable_receipts_do_not_establish_failure() {
        use Receipt::*;
        let check: local::Check = serde_json::from_value(
            json!({"id":"report","argv":["render"],"evidence":{"type":"stdout_line","line":"published"}}),
        ).unwrap();
        let complete = json!({"execution_state":"finished","termination":"exited","exit_code":0,"success":true,"truncated":false,"stdout":"published"});
        let assess = |value: &Value| assess_receipt(value, Some(&check), true);
        assert_eq!(assess(&complete), Verified);
        let mut other = complete.clone();
        other["stdout"] = json!("other");
        assert_eq!(assess(&other), Failed);
        for (field, value) in [
            ("truncated", json!(true)),
            ("termination", json!("killed")),
            ("execution_state", json!("not_started")),
            ("stdout", Value::Null),
            ("exit_code", json!(2)),
        ] {
            let mut input = complete.clone();
            input[field] = value;
            assert_eq!(assess(&input), Unavailable, "{field}");
        }
        other["exit_code"] = json!(2);
        other["success"] = json!(false);
        assert_eq!(assess(&other), Failed);
        other["truncated"] = json!(true);
        assert_eq!(assess(&other), Unavailable);
        assert_eq!(receipt_exit(&other), Some(2));
        assert_eq!(assess_receipt(&complete, None, true), Unavailable);
    }

    #[test]
    fn preexisting_artifacts_and_io_errors_are_not_failed_builds() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("report.txt");
        let check: local::Check = serde_json::from_value(
            json!({"id":"report","argv":["render"],"evidence":{"type":"fresh_file","path":path,"text":"ready"}}),
        ).unwrap();
        let receipt = json!({"execution_state":"finished","termination":"exited","exit_code":0,"success":true,"truncated":false});
        let assess = |fresh| assess_receipt(&receipt, Some(&check), fresh);
        let fresh = check.ready();
        assert_eq!(assess(fresh), Receipt::Failed);
        fs::write(&path, "ready").unwrap();
        assert_eq!(assess(fresh), Receipt::Verified);
        assert_eq!(assess(check.ready()), Receipt::Unavailable);
        fs::remove_file(&path).unwrap();
        fs::create_dir(&path).unwrap();
        assert_eq!(assess(fresh), Receipt::Unavailable);
    }

    #[test]
    fn incomplete_display_is_not_failure_or_authority() {
        use ai_agents::tools::output::ProcessEvidence;
        use outcomes::Receipt::*;
        let proof = Some(ProcessEvidence {
            exit: 0,
            stdout_line: Some(true),
        });
        let check: local::Check = serde_json::from_value(
            json!({"id":"test","argv":["check"],"evidence":{"type":"stdout_line","line":"ok"}}),
        )
        .unwrap();
        assert_eq!(assess_local(proof, Some(&check), true), Verified);
        assert_eq!(assess_local(None, Some(&check), true), Unavailable);
        assert_eq!(
            assess_local(
                Some(ProcessEvidence {
                    exit: 1,
                    stdout_line: None
                }),
                Some(&check),
                true
            ),
            Failed
        );
    }

    #[test]
    fn named_test_requires_complete_successful_execution() {
        assert_eq!(
            named_result(b"ok other\nok boundary\n", "boundary", true),
            Receipt::Verified
        );
        assert_eq!(
            named_result(b"failed boundary\n", "boundary", false),
            Receipt::Failed
        );
        for absent in ["", "ok boundary\nfailed other\n", "failed other\n"] {
            assert_eq!(
                named_result(absent.as_bytes(), "boundary", false),
                Receipt::Unavailable
            );
        }
        for report in [
            "",
            "test boundary ... ok\n",
            "ok other::boundary\n",
            "ignored boundary\n",
            "ok boundary",
            "ok boundary\nok boundary\n",
            "ok boundary\nfailed other\n",
            "ignored: reason\nok boundary\n",
            // Free-form ignore reasons do not have an unambiguous record boundary in the text log.
            "ignored: not selected today other\nok boundary\n",
            "ignored: not selected today\nok boundary\nignored other\n",
        ] {
            assert_eq!(
                named_result(report.as_bytes(), "boundary", true),
                Receipt::Unavailable,
                "{report:?}"
            );
        }
        assert_eq!(
            named_result(&[0xff, b'\n'], "boundary", true),
            Receipt::Unavailable
        );
        assert_eq!(
            named_result(&vec![b'\n'; MAX_REPORT_BYTES + 1], "boundary", true),
            Receipt::Unavailable
        );
    }

    #[tokio::test]
    async fn report_limit_does_not_block_the_writer_or_accept_a_prefix() {
        use tokio::io::AsyncWriteExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("results");
        for size in [MAX_REPORT_BYTES, MAX_REPORT_BYTES + 1] {
            let pipe = ReportPipe::open(&path).unwrap();
            let writer = async {
                let mut out = pipe::OpenOptions::new().open_sender(&path).unwrap();
                out.write_all(&vec![b'x'; size]).await.unwrap();
                CommandResponse {
                    execution_state: CommandExecutionState::Finished,
                    ..Default::default()
                }
            };
            let (_, report) =
                tokio::time::timeout(std::time::Duration::from_secs(5), pipe.collect(writer))
                    .await
                    .unwrap();
            assert_eq!(
                report.map(|r| r.len()),
                (size == MAX_REPORT_BYTES).then_some(size)
            );
            fs::remove_file(&path).unwrap();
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
