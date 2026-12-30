use super::*;
use serde_json::json;
use tempfile::tempdir;

fn context() -> ToolExecutionContext {
    ToolExecutionContext::test("search")
}

fn result(r: ToolResult) -> Value {
    assert!(r.success, "{}", r.output);
    serde_json::from_str(&r.output).expect("complete discovery JSON")
}

#[tokio::test]
async fn discovery_pages_apply_the_escaped_json_budget_after_offset() {
    let dir = tempdir().unwrap();
    let line = "한글 \"표시\" \\ ".repeat(4);
    let lines = (1..=51).map(|n| format!("{line}{n}\n")).collect::<String>();
    fs::write(dir.path().join("문서.txt"), lines).unwrap();
    let mut args = json!({"path":dir.path(),"pattern":"표시","mode":"literal","output_mode":"content","max_results":50});
    let tool = GrepTool::new();
    assert_eq!(
        result(tool.execute(args.clone(), context()).await)["count"],
        50
    );
    args["max_output_chars"] = json!(640);
    args["offset"] = json!(50);
    let last = result(tool.execute(args.clone(), context()).await);
    assert_eq!(last["matches"][0]["line"], 51);
    assert_eq!(last["matches"][0]["text"], format!("{line}51"));
    assert!(last["next_offset"].is_null());
    let mut offset = 0;
    loop {
        args["offset"] = json!(offset);
        let response = tool.execute(args.clone(), context()).await;
        assert!(response.output.chars().count() <= 640);
        let page = result(response);
        assert_eq!(page["total_count"], 51);
        for row in page["matches"].as_array().unwrap() {
            offset += 1;
            assert_eq!(row["line"], offset);
        }
        if page["next_offset"].is_null() {
            break;
        }
        assert_eq!(page["next_offset"], offset);
        assert!(page["count"].as_u64().unwrap() > 0);
    }
    assert_eq!(offset, 51);
    args["max_output_chars"] = json!(10);
    assert!(!tool.execute(args, context()).await.success);
}

#[tokio::test]
async fn discovery_long_line_never_hides_a_later_file_or_duplicates_context() {
    let dir = tempdir().unwrap();
    fs::write(dir.path().join("a"), format!("hit{}\n", "x".repeat(12000))).unwrap();
    fs::write(
        dir.path().join("b"),
        "첫째\r\nhit late\r\nmiddle\r\nhit again\r\nlast",
    )
    .unwrap();
    let args = json!({"path":dir.path(),"pattern":"hit","output_mode":"content","context":1});
    let page = result(GrepTool::new().execute(args, context()).await);
    let rows = page["matches"].as_array().unwrap();
    assert_eq!(rows.len(), 6);
    assert_eq!(rows[0]["text_truncated"], true);
    assert_eq!(rows[2]["text"], "hit late");
    assert_eq!(rows[5]["line"], 5);
    assert_eq!(page["scan_complete"], true);
    assert!(page["next_offset"].is_null());
}

#[tokio::test]
async fn discovery_streams_the_tail_only_within_host_and_request_bounds() {
    let dir = tempdir().unwrap();
    let file = dir.path().join("long.txt");
    let mut source = "no\n".repeat(360_000);
    source.push_str("late marker\n");
    let len = source.len() as u64;
    fs::write(&file, source).unwrap();
    for (host, requested, found) in [
        (len - 1, len, false),
        (len, len, true),
        (len + 1, len, true),
        (len + 1, len - 1, false),
    ] {
        let mut ctx = context();
        ctx.limits.max_file_size_bytes = Some(host);
        let data=result(GrepTool::new().execute(json!({"path":file,"pattern":"late marker","output_mode":"content","max_file_size_bytes":requested}),ctx).await);
        if found {
            assert_eq!(data["matches"][0]["line"], 360001);
            assert_eq!(data["matches"][0]["path"], "long.txt");
        } else {
            assert_eq!(data["skipped_large"], 1);
            assert!(data["total_count"].is_null());
        }
        assert_eq!(data["scan_complete"], found);
    }
    let data = result(
        GrepTool::new()
            .execute(
                json!({"path":file,"pattern":"late","max_file_size_bytes":len}),
                context(),
            )
            .await,
    );
    assert_eq!(data["skipped_large"], 1);
}

#[tokio::test]
async fn discovery_incomplete_files_never_supply_partial_matches() {
    let dir = tempdir().unwrap();
    let mut input = "needle\n".repeat(2000).into_bytes();
    input.push(0xff);
    fs::write(dir.path().join("binary"), input).unwrap();
    fs::write(dir.path().join("valid"), "needle\nneedle\n").unwrap();
    let data = result(
        GrepTool::new()
            .execute(
                json!({"path":dir.path(),"pattern":"needle","output_mode":"count"}),
                context(),
            )
            .await,
    );
    assert_eq!(data["skipped_binary"], 1);
    assert_eq!(data["scan_complete"], false);
    assert!(data["total_count"].is_null());
    assert_eq!(data["count"], 1);
    assert_eq!(data["matches"][0]["count"], 2);
    assert_eq!(data["files"], json!(["valid"]));
    let missing = result(
        GrepTool::new()
            .execute(
                json!({"path":dir.path().join("missing"),"pattern":"x"}),
                context(),
            )
            .await,
    );
    assert_eq!(missing["unreadable"], 1);
    assert_eq!(missing["scan_complete"], false);
}

#[tokio::test]
async fn discovery_glob_pages_fit_the_final_host_limit_or_fail() {
    let dir = tempdir().unwrap();
    for n in 0..12 {
        fs::write(dir.path().join(format!("{n:02}{}", "문서".repeat(20))), "").unwrap();
    }
    let mut ctx = context();
    ctx.limits.max_output_chars = Some(310);
    let tool = GlobTool::new();
    let mut offset = 0;
    loop {
        let r = tool
            .execute(
                json!({"path":dir.path(),"pattern":"*","offset":offset}),
                ctx.clone(),
            )
            .await;
        assert!(r.output.chars().count() <= 310);
        let data = result(r);
        assert_eq!(data["total_count"], 12);
        for file in data["paths"].as_array().unwrap() {
            assert!(file.as_str().unwrap().starts_with(&format!("{offset:02}")));
            offset += 1;
        }
        if data["next_offset"].is_null() {
            break;
        }
        assert!(data["count"].as_u64().unwrap() > 0);
        assert_eq!(data["next_offset"], offset);
    }
    assert_eq!(offset, 12);
    ctx.limits.max_output_chars = Some(18);
    assert!(
        !tool
            .execute(json!({"path":dir.path(),"pattern":"*"}), ctx)
            .await
            .success
    );
}

#[tokio::test]
async fn discovery_separates_global_exhaustion_from_file_and_page_limits() {
    let dir = tempdir().unwrap();
    fs::write(dir.path().join("a"), "find this\n").unwrap();
    let large = fs::File::create(dir.path().join("b")).unwrap();
    large.set_len(64 * 1024 * 1024).unwrap();
    let args = json!({"pattern":"find","path":dir.path()});
    let mut ctx = context();
    ctx.limits.max_file_size_bytes = Some(64 * 1024 * 1024);
    let page = result(GrepTool::new().execute(args.clone(), ctx.clone()).await);
    assert_eq!(page["count"], 1);
    assert_eq!(page["scan_limit_reached"], true);
    assert_eq!(page["skipped_large"], 0);
    assert_eq!(page["scan_complete"], false);
    assert!(page["next_offset"].is_null());
    assert!(page["total_count"].is_null());
    ctx.limits.timeout_ms = Some(0);
    let timed = GrepTool::new().execute(args, ctx).await;
    assert!(!timed.success && timed.output.contains("time limit"));
}

#[cfg(unix)]
#[tokio::test]
async fn discovery_never_relabels_backslashes_or_newlines_as_directories() {
    let dir = tempdir().unwrap();
    let name = "줄\n\"a\\b.txt";
    fs::write(dir.path().join(name), "hit").unwrap();
    let data = result(
        GrepTool::new()
            .execute(json!({"path":dir.path(),"pattern":"hit"}), context())
            .await,
    );
    assert_eq!(data["files"], json!([name]));
    let paths = result(
        GlobTool::new()
            .execute(json!({"path":dir.path(),"pattern":"**"}), context())
            .await,
    );
    assert_eq!(paths["paths"], json!([name]));
}

#[tokio::test]
async fn directory_discovery_never_loses_json_at_the_executor_limit() {
    let dir = tempdir().unwrap();
    for i in 0..20 {
        fs::write(
            dir.path().join(format!("{i:02}-{}", "entry".repeat(10))),
            "",
        )
        .unwrap();
    }
    let mut ctx = context();
    ctx.limits.max_output_chars = Some(900);
    let mut offset = 0;
    loop {
        let page = FileListTool::new()
            .execute(json!({"path":dir.path(),"offset":offset}), ctx.clone())
            .await;
        assert!(page.output.chars().count() <= 900);
        let value = result(page);
        assert_eq!(value["total_count"], 20);
        for row in value["entries"].as_array().unwrap() {
            assert!(
                row["path"]
                    .as_str()
                    .unwrap()
                    .starts_with(&format!("{offset:02}-"))
            );
            offset += 1;
        }
        if value["next_offset"].is_null() {
            break;
        }
        assert_eq!(value["next_offset"], offset);
        assert!(value["count"].as_u64().unwrap() > 0);
    }
    assert_eq!(offset, 20);
}
