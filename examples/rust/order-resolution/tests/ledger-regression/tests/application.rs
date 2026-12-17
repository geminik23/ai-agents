use ai_agents::AgentBuilder;
use ai_agents_eval::{EvalHost, EvalRunner, EvalRunnerOptions, fixtures::AttemptFixtureContext};
use anyhow::Result;
use example_order_resolution::{install, ledger::Ledger};
use std::{
    io::{BufRead, BufReader, Write},
    path::Path,
    process::{Command, Stdio},
    sync::{Arc, Mutex},
};

// This suite deliberately has one fresh attempt. A reset must not quietly reuse its ledger.
struct Host(Mutex<Option<Ledger>>);
#[async_trait::async_trait]
impl EvalHost for Host {
    fn configure(
        &self,
        builder: AgentBuilder,
        _: &AttemptFixtureContext,
    ) -> ai_agents_eval::Result<AgentBuilder> {
        let db = self.0.lock().unwrap().take().ok_or_else(|| {
            ai_agents::AgentError::Config(
                "this single-scenario fixture requires a fresh ledger per attempt".into(),
            )
        })?;
        Ok(install(builder, db)?)
    }
}
#[tokio::test]
async fn real_eval_host_verifies_the_reviewed_effect() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let db = Ledger::init(&dir.path().join("db")).await?;
    let r = EvalRunner::from_file(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/substitution.yaml"),
        EvalRunnerOptions {
            output: dir.path().join("report"),
            ..Default::default()
        },
    )?
    .with_host(Arc::new(Host(Mutex::new(Some(db.clone())))))
    .run()
    .await?;
    assert_eq!(
        (r.total, r.passed, r.failed, r.skipped),
        (1, 1, 0, 0),
        "{:?}",
        r.scenarios
    );
    assert_eq!(db.inspect().await?["reservation"]["quantity"], 2);
    Ok(())
}

fn cli() -> Command {
    Command::new(env!("CARGO_BIN_EXE_example-order-resolution"))
}
#[test]
fn operator_and_foreground_use_independent_processes() -> Result<()> {
    for decision in ["stale", "cancel", "reject", "approve", "handoff"] {
        let dir = tempfile::tempdir()?;
        let db = dir.path().join("db");
        let run = |action: &str, extra: &[&str]| -> Result<String> {
            let out = cli().arg(action).arg(&db).args(extra).output()?;
            anyhow::ensure!(
                out.status.success(),
                "{}",
                String::from_utf8_lossy(&out.stderr)
            );
            Ok(String::from_utf8(out.stdout)?)
        };
        run("init", &[])?;
        let inspect =
            || -> Result<serde_json::Value> { Ok(serde_json::from_str(&run("inspect", &[])?)?) };
        let policy = if decision == "handoff" {
            "handoff.yaml"
        } else {
            "substitute.yaml"
        };
        let mut child = cli()
            .arg("sample")
            .arg(&db)
            .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join(policy))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        if decision != "handoff" {
            let mut reader = BufReader::new(child.stdout.take().unwrap());
            let mut seen = String::new();
            loop {
                let mut line = String::new();
                assert!(
                    reader.read_line(&mut line)? > 0,
                    "never reached actual approval: {seen}"
                );
                seen.push_str(&line);
                if line.starts_with("Type approve") {
                    break;
                }
            }
            assert!(
                seen.contains("white-cup")
                    && seen.contains("2026-12-11")
                    && seen.contains("order-1")
            );
            assert!(inspect()?["reservation"].is_null());
            if decision == "stale" {
                run("stock", &["white-cup", "1"])?;
            }
            writeln!(
                child.stdin.take().unwrap(),
                "{}",
                match decision {
                    "stale" => "approve\n",
                    other => other,
                }
            )?;
            let status = child.wait()?;
            assert_eq!(
                status.code(),
                Some(if decision == "reject" { 1 } else { 0 })
            );
            drop(reader);
        } else {
            let out = child.wait_with_output()?;
            assert!(out.status.success());
            assert!(String::from_utf8(out.stdout)?.contains("Handoff complete; order unresolved"));
        }
        let state = inspect()?;
        if decision == "approve" {
            assert_eq!(state["reservation"]["quantity"], 2);
            assert_eq!(state["sku"], "white-cup");
        } else {
            assert!(state["reservation"].is_null());
            assert_eq!(state["sku"], "blue-cup");
        }
        assert_eq!(
            state["catalog"][1]["available"],
            match decision {
                "stale" => 1,
                "approve" => 0,
                _ => 2,
            }
        );
        assert_eq!(state["handoff"]["id"].is_number(), decision == "handoff");
    }
    Ok(())
}
