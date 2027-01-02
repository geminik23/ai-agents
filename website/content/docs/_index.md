+++
title = "Documentation"
description = "Run a YAML agent, control its tools, verify a task or embed the same definition in Rust."
sort_by = "weight"
template = "docs-index.html"
transparent = false

[extra]
seo_title = "Rust AI Agent Framework Documentation"

[extra.first_file]
name = "The name printed by validate."
system_prompt = "Change these instructions to try another role."
llm = "Groups the model settings."
provider = "The hosted model service used for this example."
model = "The model requested for a reply."
protocol = "Selects the Responses API explicitly."
reasoning_effort = "Requests low reasoning effort from this model."

[extra.groups]
start = {label = "Get started", next = "control-execution", action = "Give the agent a tool"}
build = {label = "Build agents", next = "test-and-observe", action = "Test the behavior"}
run = {label = "Run & verify", next = "rust-api", action = "Connect your own implementation"}
understand = {label = "Understand", next = "build-behavior", action = "Choose a building block"}
reference = {label = "Reference", next = "compatibility", action = "Check host and platform support"}
upgrade = {label = "Upgrade & support", next = "test-and-observe", action = "Recheck your application"}
+++

**No hosted key?** [Run Ollama locally](@/docs/getting-started.md#start-with-a-local-model) with a model download, or [run a fixed test](@/docs/getting-started.md#start-with-a-mocked-evaluation) from source without a model.
