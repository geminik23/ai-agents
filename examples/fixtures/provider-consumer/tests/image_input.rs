//! Compile and submit in-memory input from a downstream facade consumer with no filesystem or key.
use ai_agents::{AgentBuilder, ImagePolicy, PreparedAgentSpec, TurnInput};
use std::io::Cursor;

#[tokio::test]
async fn host_bytes_and_source_limits_survive_preparation() {
    let source = "name: host\nsystem_prompt: brief\nattachments:\n  images: {max_images: 1, retention: turn}\n";
    let prepared = PreparedAgentSpec::from_yaml_strict(source).unwrap();
    assert!(prepared.clone().try_into_spec().is_err());
    assert_eq!(prepared.image_policy().unwrap().max_images, 1);
    let agent = AgentBuilder::from_prepared_spec(prepared)
        .llm(std::sync::Arc::new(
            ai_agents_llm::mock::MockLLMProvider::new("text"),
        ))
        .allow_image_input("default", ImagePolicy::default())
        .build()
        .unwrap();
    let mut input = TurnInput::new();
    for format in [image::ImageFormat::Png, image::ImageFormat::Jpeg] {
        let mut data = Cursor::new(Vec::new());
        image::DynamicImage::new_rgb8(2, 3)
            .write_to(&mut data, format)
            .unwrap();
        input = input.text("same").image(data.into_inner()).unwrap();
    }
    let error = agent.chat_input(&input).await.err().unwrap();
    assert!(error.to_string().contains("configured limits"));
    assert!(agent.save_state().await.unwrap().memory.messages.is_empty());
}
