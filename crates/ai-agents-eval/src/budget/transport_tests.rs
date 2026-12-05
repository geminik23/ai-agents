use super::*;
use ai_agents_llm::providers::{ProviderType, UnifiedLLMProvider};
use futures::StreamExt;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;

#[tokio::test]
async fn local_ollama_budget_matches_requests_at_the_exact_reservation_boundary() {
    let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let (tx, mut requests) = tokio::sync::mpsc::unbounded_channel();
    let server = tokio::spawn(async move {
        while let Ok((socket, _)) = listener.accept().await {
            let mut reader = BufReader::new(socket);
            let mut length = None;
            loop {
                let mut line = String::new();
                assert_ne!(reader.read_line(&mut line).await.unwrap(), 0);
                if line == "\r\n" {
                    break;
                }
                if let Some((name, value)) = line.split_once(':')
                    && name.eq_ignore_ascii_case("content-length")
                {
                    length = Some(value.trim().parse::<usize>().unwrap());
                }
            }
            let mut bytes = vec![0; length.unwrap()];
            reader.read_exact(&mut bytes).await.unwrap();
            let body: Value = serde_json::from_slice(&bytes).unwrap();
            tx.send(body).unwrap();
            let output = json!({"model":"test","message":{"role":"assistant","content":"ok"},
                "done":true,"done_reason":"stop","prompt_eval_count":1,"eval_count":1})
            .to_string();
            let reply = format!(
                "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{output}\n",
                output.len() + 1
            );
            reader.get_mut().write_all(reply.as_bytes()).await.unwrap();
        }
    });

    let declaration: ai_agents_runtime::spec::LLMConfig = serde_yaml::from_str(
        "provider: ollama\nmodel: test\nprovider_options: {options: {num_predict: 23}}",
    )
    .unwrap();
    let preset = ProviderType::Ollama;
    let default_config = declaration.to_provider_config(preset);
    let inner = Arc::new(
        UnifiedLLMProvider::from_spec_config(preset, "test", None, Some(base), default_config)
            .unwrap(),
    );
    let messages = [ChatMessage::user("hello")];
    let input = upper_bound_message_tokens(&messages);
    let with_budget = |total| {
        ScenarioBudgetTracker::new(
            ScenarioBudget {
                max_total_tokens: total,
                max_llm_calls: Some(1),
                ..Default::default()
            },
            None,
        )
        .wrap(
            inner.clone(),
            BudgetProviderConfig::from_declaration(&declaration),
        )
    };

    let smaller =
        LLMConfig::default().with_extra("provider_options", json!({"options":{"num_predict":7}}));
    for (cfg, limit) in [(None, 23), (Some(&smaller), 7)] {
        let err = with_budget(Some(input + limit - 1))
            .complete(&messages, cfg)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("projected reserved total"),
            "{err}"
        );
        assert!(requests.try_recv().is_err());
        with_budget(Some(input + limit))
            .complete(&messages, cfg)
            .await
            .unwrap();
        assert_eq!(
            requests.try_recv().unwrap()["options"]["num_predict"],
            limit
        );

        let mut stream = with_budget(Some(input + limit))
            .complete_stream(&messages, cfg)
            .await
            .unwrap();
        while let Some(chunk) = stream.next().await {
            chunk.unwrap();
        }
        let body = requests.try_recv().unwrap();
        assert_eq!(body["stream"], true);
        assert_eq!(body["options"]["num_predict"], limit);
    }

    let mut legacy_body =
        LLMConfig::default().with_extra("extra_body", json!({"options":{"num_predict":9}}));
    preset
        .apply_default_output_limit(&mut legacy_body, std::num::NonZeroU32::new(23).unwrap())
        .unwrap();
    assert!(!legacy_body.extra.contains_key("provider_options"));
    for cfg in [
        legacy_body
            .clone()
            .with_extra("provider_options", json!({"options":{"num_predict":12}})),
        legacy_body,
        LLMConfig::default(),
        LLMConfig::default().with_max_tokens(10),
        LLMConfig::default().with_extra("provider_options", json!({"options":{"num_predict":-1}})),
    ] {
        let err = with_budget(Some(1000))
            .complete(&messages, Some(&cfg))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("explicit output ceiling"), "{err}");
        assert!(requests.try_recv().is_err());
    }
    with_budget(None)
        .complete(&messages, Some(&LLMConfig::default()))
        .await
        .unwrap();
    assert!(
        requests.try_recv().unwrap()["options"]
            .get("num_predict")
            .is_none()
    );
    server.abort();
}
