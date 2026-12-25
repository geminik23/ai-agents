//! Compare the two foreground displays with actual executor records, not with model text.
use super::*;
use crate::session::{FrontendSession, Input, Output};
use ai_agents::tools::{
    Tool, ToolApprovalStatus, ToolCallSource, ToolExecutionContext, ToolExecutionRecord, ToolResult,
};
use ai_agents_core::{FinishReason, LLMResponse, ToolCall, ToolChoice};
use ai_agents_llm::mock::MockLLMProvider;
use async_trait::async_trait;
use serde_json::{Value, json};
use std::sync::Mutex;
use std::time::Duration;

#[derive(Default)]
struct Probe {
    entered: Mutex<Vec<String>>,
    records: Mutex<Vec<ToolExecutionRecord>>,
}

#[async_trait]
impl ai_agents::AgentHooks for Probe {
    async fn on_tool_execution_record(&self, record: &ToolExecutionRecord) {
        self.records.lock().unwrap().push(record.clone());
    }
}

#[async_trait]
impl Tool for Probe {
    fn id(&self) -> &str {
        "review"
    }
    fn name(&self) -> &str {
        self.id()
    }
    fn description(&self) -> &str {
        "Count body entries before returning a failure"
    }
    fn input_schema(&self) -> Value {
        json!({"type":"object"})
    }
    async fn execute(&self, _: Value, ctx: ToolExecutionContext) -> ToolResult {
        self.entered.lock().unwrap().push(ctx.call_id);
        ToolResult::error("fixture failure")
    }
}

fn fixture(io: &FrontendSession, native: bool, probe: Arc<Probe>) -> RuntimeAgent {
    let mut model = MockLLMProvider::new("review");
    if native {
        model.set_tool_choice(Some(ToolChoice::Auto));
    }
    for id in ["denied", "invoked"] {
        model.add_response(if native {
            LLMResponse::new("", FinishReason::ToolCall)
                .with_tool_calls(vec![ToolCall {
                    id: id.into(),
                    name: "review".into(),
                    arguments: json!({}),
                }])
                .unwrap()
        } else {
            LLMResponse::new(
                json!([{"id":id,"tool":"review","arguments":{}}]).to_string(),
                FinishReason::Stop,
            )
        });
    }
    model.add_response(LLMResponse::new("finished", FinishReason::Stop));
    model.add_response(LLMResponse::new("clean reply", FinishReason::Stop));
    let yaml = "name: Review\nsystem_prompt: test\ntools: [review]\nhitl:\n  tools:\n    review: {require_approval: true}\n";
    ai_agents::AgentBuilder::from_yaml(yaml)
        .unwrap()
        .llm(Arc::new(model))
        .approval_handler(io.bridge())
        .hooks(probe.clone())
        .auto_configure_features()
        .unwrap()
        .tool(probe)
        .build()
        .unwrap()
}

// Failure details follow the status and may wrap across several rows in the terminal.
fn statuses(text: &str) -> impl Iterator<Item = &str> {
    text.lines()
        .filter(|line| line.starts_with("[Tool: "))
        .map(|line| line.split_inclusive(']').next().unwrap())
}

// A prompt refusal has no result. Native refusal and an executed error both have failed results.
fn check_turn(turn: usize, text: &str, native: bool, probe: &Probe) {
    let records = probe.records.lock().unwrap();
    let entered = probe.entered.lock().unwrap();
    let lines = statuses(text).collect::<Vec<_>>();
    assert!(!text.contains("Tools used:"), "{text}");
    if turn == 0 {
        assert!(text.contains("Operation cancelled"), "{text}");
        assert_eq!(records.len(), 1);
        let denied = &records[0];
        assert_eq!(denied.call_id, "denied");
        assert!(matches!(denied.source, ToolCallSource::Model));
        assert!(matches!(
            denied.approval.as_ref().unwrap().status,
            ToolApprovalStatus::Rejected
        ));
        assert!(!denied.executed && !denied.success && entered.is_empty());
        let mut expected = vec!["[Tool: review (denied) requested]"];
        if native {
            expected.push("[Tool: review (denied) failed]");
        }
        assert_eq!(lines, expected, "{text}");
    } else {
        assert!(
            !text.contains("(denied)") && !text.contains("Operation cancelled"),
            "{text}"
        );
        assert_eq!(records.len(), 2);
        let called = &records[1];
        assert_eq!(called.call_id, "invoked");
        assert!(matches!(called.source, ToolCallSource::Model));
        assert!(matches!(
            called.approval.as_ref().unwrap().status,
            ToolApprovalStatus::Approved
        ));
        assert!(called.executed && !called.success);
        assert_eq!(entered.as_slice(), ["invoked"]);
        if turn == 1 {
            assert_eq!(
                lines,
                [
                    "[Tool: review (invoked) requested]",
                    "[Tool: review (invoked) failed]"
                ],
                "{text}"
            );
            assert!(text.contains("fixture failure") && text.contains("finished"));
        } else {
            assert!(lines.is_empty() && text.contains("clean reply"), "{text}");
        }
    }
}

#[tokio::test]
async fn plain_rejection_distinguishes_non_execution_and_next_exchange() {
    for native in [false, true] {
        let (io, input, mut output) = FrontendSession::embedded();
        let bridge = io.bridge();
        let probe = Arc::new(Probe::default());
        let config = CliReplConfig {
            mode: ReplMode::Streaming,
            show_tool_calls: true,
            prompt: crate::PromptStyle::Simple,
            ..Default::default()
        };
        let driver = crate::CliRepl::new(fixture(&io, native, probe.clone()))
            .with_config(config)
            .run_with_io(io);
        let display = async {
            let mut turn = 0;
            let mut text = String::new();
            while let Some(event) = output.recv().await {
                match event {
                    Output::Text(s) if s == "You > " => {
                        if turn > 0 {
                            check_turn(turn - 1, &text, native, &probe);
                            text.clear();
                        }
                        bridge.set_auto_approval(Some(turn != 0));
                        let line = if turn == 3 { "/quit" } else { "work" };
                        input.send(Input::Line(line.into())).await.unwrap();
                        turn += 1;
                    }
                    Output::Text(s) => text.push_str(&s),
                    Output::Flush(ack) => ack.send(()).unwrap(),
                    _ => panic!("unexpected plain output"),
                }
            }
            assert_eq!(turn, 4);
        };
        let (result, ()) = tokio::time::timeout(Duration::from_secs(15), async {
            tokio::join!(driver, display)
        })
        .await
        .unwrap();
        result.unwrap();
    }
}

#[tokio::test]
async fn tui_rejection_distinguishes_non_execution_and_next_exchange() {
    for native in [false, true] {
        let (io, input, mut output) = FrontendSession::embedded();
        let bridge = io.bridge();
        let probe = Arc::new(Probe::default());
        let agent = Arc::new(fixture(&io, native, probe.clone()));
        let config = CliReplConfig {
            mode: ReplMode::Streaming,
            show_tool_calls: true,
            ..Default::default()
        };
        let (tx, _rx) = channel(32);
        let mut app = App::new(
            agent.clone(),
            config.clone(),
            tx,
            Theme::default(),
            "dark".into(),
        );
        app.attach_host(input.clone());
        let driver = tokio::spawn(crate::tui::host::run(io, agent, config));
        let mut terminal =
            ratatui::Terminal::new(ratatui::backend::TestBackend::new(160, 30)).unwrap();
        for turn in 0..3 {
            bridge.set_auto_approval(Some(turn != 0));
            app.input.insert_str("work");
            app.update(AppMessage::Key(KeyEvent::new(
                KeyCode::Enter,
                KeyModifiers::NONE,
            )))
            .await;
            assert!(app.host_busy);
            let mut rendered = String::new();
            let mut text = String::new();
            while app.host_busy {
                let event = tokio::time::timeout(Duration::from_secs(10), output.recv())
                    .await
                    .unwrap()
                    .unwrap();
                if let Output::Text(chunk) = &event {
                    text.push_str(chunk);
                }
                app.host_output(event);
                if app.chat.streaming_content.is_some() {
                    terminal.draw(|frame| app.render(frame)).unwrap();
                    rendered = terminal
                        .backend()
                        .buffer()
                        .content()
                        .iter()
                        .map(|cell| cell.symbol())
                        .collect();
                }
            }
            assert!(app.chat.streaming_content.is_none());
            check_turn(turn, &text, native, &probe);
            if turn > 0 {
                assert!(!rendered.contains("[Tool: review (denied)"));
            }
            for line in statuses(&text) {
                assert!(rendered.contains(line), "{line}");
            }
            let final_message = app.chat.messages.last().unwrap();
            assert!(text.contains(&final_message.content));
            if turn == 2 {
                assert_eq!(final_message.content, "clean reply");
                assert!(!rendered.contains("[Tool: review (invoked)"));
                assert!(final_message.tools.is_empty());
            }
        }
        input.send(Input::Line("/quit".into())).await.unwrap();
        driver.await.unwrap().unwrap();
    }
}
