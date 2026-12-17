+++
title = "Documentation"
description = "Run a YAML agent, control its tools, verify a task or embed the same definition in Rust."
sort_by = "weight"
template = "docs-index.html"
transparent = false

[extra]
seo_title = "Rust AI Agent Framework Documentation"

[extra.groups]
start = {label = "Get started", next = "control-execution", action = "Give the agent a tool"}
build = {label = "Build agents", next = "test-and-observe", action = "Test the behavior"}
run = {label = "Run & verify", next = "rust-api", action = "Connect your own implementation"}
understand = {label = "Understand", next = "build-behavior", action = "Choose a building block"}
reference = {label = "Reference", next = "compatibility", action = "Check host and platform support"}
upgrade = {label = "Upgrade & support", next = "test-and-observe", action = "Recheck your application"}
+++

**No hosted key?** [Run Ollama locally](@/docs/getting-started.md#start-with-a-local-model) with a model download, or [run a fixed test](@/docs/getting-started.md#start-with-a-mocked-evaluation) from source without a model.
