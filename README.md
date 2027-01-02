# AI Agents Framework

[![Crates.io](https://img.shields.io/crates/v/ai-agents?style=flat-square&color=06b6d4)](https://crates.io/crates/ai-agents)
[![docs.rs](https://img.shields.io/docsrs/ai-agents?style=flat-square&label=docs.rs)](https://docs.rs/ai-agents)
[![License](https://img.shields.io/crates/l/ai-agents?style=flat-square)](LICENSE-APACHE)
[![GitHub Stars](https://img.shields.io/github/stars/geminik23/ai-agents?style=flat-square&color=f59e0b)](https://github.com/geminik23/ai-agents)

**One YAML = Any Agent.** Define an agent’s behavior in YAML, run it with the CLI, or embed the same definition in a Rust application with your own tools and data.

> Status: **1.4** — Long-Running Agents & Memory Continuity
>
> [Upgrading from 1.3?](website/content/docs/migrating-from-1-3.md) Check required inputs, actor identity and saved sessions before switching. For earlier releases, start with the [1.2](website/content/docs/migrating-from-1-2.md) or [1.1.x](website/content/docs/migrating-from-1-1-2.md) guide.

## What can you build?

| Example | What you can try | How you check the result |
| --- | --- | --- |
| [Coding Agent](examples/README.md#work-in-a-repository) | Ask for a repository change, review the edit and run relevant tests in the Linux CLI. | Inspect the diff and the test results for the changed source. |
| [Order Resolution Agent](examples/rust/order-resolution/README.md) | Place, look up, amend and cancel an order in a conversation backed by a demo HTTP API. No database installation is needed. | Review each write, then compare the order returned by a fresh API read with the change you approved. |

## Quick Start

Use Rust **1.94 or newer**. To try 1.4 before publication, install from the root of a [1.4 source checkout](website/content/docs/getting-started.md#option-3-from-source):

```sh
cargo install --path crates/ai-agents-cli --locked
ai-agents-cli --version
```

Check for `ai-agents-cli 1.4.0`. Once the 1.4 series is available on [crates.io](https://crates.io/crates/ai-agents-cli), you can instead run `cargo install ai-agents-cli --version '~1.4' --locked` without a checkout.

For the example below, set `OPENAI_API_KEY` in your environment. Chat sends your messages to OpenAI and may incur charges. To use a local model instead, follow the [Ollama quick start](https://ai-agents.rs/docs/getting-started/#start-with-a-local-model).

Create `agent.yaml`:

```yaml
name: MyAgent
system_prompt: "You are a helpful assistant."
llm:
  provider: openai
  model: gpt-6.1-terra
  protocol: responses
  reasoning_effort: low
```

This example selects the OpenAI Responses API explicitly. Omitting `protocol` keeps Chat Completions. See [model and protocol selection](https://ai-agents.rs/docs/providers/#openai) for a lower-cost router and native tools.

From the directory containing `agent.yaml`, check the definition, then start a conversation:

```sh
ai-agents-cli validate agent.yaml
ai-agents-cli run agent.yaml
```

Type a question at the prompt to see the model’s reply. No tools or task profile are needed for ordinary chat.

### Use the same YAML from Rust

Add these dependencies to your application’s `Cargo.toml`. Before publication, replace the `ai-agents` line with `ai-agents = { path = "../ai-agents/crates/ai-agents" }` if your application and checkout are sibling directories. For registry installs, use `"~1.4"` to stay on 1.4.x instead of accepting later compatible 1.x releases:

```toml
[dependencies]
ai-agents = "1.4"
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
```

In `src/main.rs`, load the same `agent.yaml`. Run `cargo run` from the directory containing that file with the same provider configuration:

```rust
use ai_agents::{Agent, AgentBuilder};

#[tokio::main]
async fn main() -> ai_agents::Result<()> {
    let agent = AgentBuilder::from_yaml_file("agent.yaml")?
        .auto_configure_llms()?
        .auto_configure_features()?
        .auto_configure_mcp().await?
        .auto_configure_spawner().await?
        .build()?;

    let response = agent.chat("Hello!").await?;
    println!("{}", response.content);
    Ok(())
}
```

Prefer to build entirely in Rust? See the [Rust API guide](https://ai-agents.rs/docs/rust-api/).

## Features

- **Define behavior in YAML.** Add states, reusable skills, memory and multi-agent routing as needed. Models interpret natural language; the runtime validates structure and enforces tool permissions and configured limits.
- **Connect models and tools.** Choose [hosted or local providers](https://ai-agents.rs/docs/providers/), use built-in tools, connect MCP servers, or register a Rust implementation for your own service.
- **Verify work beyond chat.** [Task profiles](https://ai-agents.rs/docs/task-autonomy/) can pause for a question or approval and check completion against evidence from the host. [Scenario evals](https://ai-agents.rs/docs/evaluation/) let you test those workflows separately.

Model-callable tools require explicit grants. Tool policy and human review are not an OS sandbox: the host remains responsible for filesystem and network isolation, credentials and custom integrations. For platform limits and configured restart prerequisites, see [Support and compatibility](https://ai-agents.rs/docs/compatibility/).

Run `ai-agents-cli validate agent.yaml --explain-llms` to [trace declared model selections](website/content/docs/cli.md#explain-llms) without a provider call. With observability enabled, inspect `provider_usage` in the JSON report to compare request and reported models, estimated versus reported tokens, and the share of calls with a price. These are estimates for observed calls, not a bill. See [evaluation reports](website/content/docs/evaluation.md#observability-results).

A Rust host can [send ordered text and images](website/content/docs/rust-api.md#image-turns) to an explicitly authorized OpenAI binding. The agent does not automatically attach the originals to later turns. The [interactive CLI](website/content/docs/cli.md#image-drafts) can also attach images mid-conversation, ask before sharing them and optionally keep originals in memory for explicit reuse. With [explicit persistent storage](website/content/docs/cli.md#saved-images), save originals in a private SQLite database or registered directory and select them again after restart. Storage consent is separate from sending an image to a model.

The runtime also reuses capacity in [independent tool batches](website/content/docs/yaml-reference.md#parallel-tools). When one call finishes, another can start without waiting for a slower sibling. The model still receives results in request order.

Use [`/session info` and `/new`](website/content/docs/cli.md#new-conversation) to inspect or replace the current conversation without restarting the CLI. Save first if you need the current history. The published 1.3 CLI does not include these commands.

Use [request compaction](website/content/docs/yaml-reference.md#request-compaction) to summarize eligible history before a long request. [Retained tool output](website/content/docs/yaml-reference.md#retained-tool-output) lets an authorized host inspect omitted lines without rerunning a tool. Both features are opt-in.

Rust hosts can [keep chatting during a read-only investigation](website/content/docs/rust-api.md#independent-work). Try the offline `independent-work` example to finish two turns before a seat lookup returns.

The [Linux repository host](website/content/docs/cli.md#repository-discovery) can search files without a command grant and compare selected paths with their task-start, staged and committed versions. Use the [long-running recipe](examples/yaml/code-agent/repository-autonomous.yaml) to [investigate a selected file while chatting](website/content/docs/cli.md#repository-explore) under shared limits.

The [usage report](website/content/docs/yaml-reference.md#usage-fields) separates provider counts, text estimates and unknown values. It also shows which model calls have prices.

## Documentation

[Getting started](https://ai-agents.rs/docs/getting-started/) · [CLI guide](https://ai-agents.rs/docs/cli/) · [YAML reference](https://ai-agents.rs/docs/yaml-reference/) · [Rust API docs](https://docs.rs/ai-agents) · [Examples](https://ai-agents.rs/examples/) · [Roadmap](https://ai-agents.rs/roadmap/)

<details>
<summary>Built-in tool catalog</summary>

30 canonical built-in IDs: `calculator`, `echo`, `datetime`, `json`, `random`, `file`, `glob`, `grep`, `file_read`, `file_write`, `file_edit`, `patch`, `copy_path`, `move_path`, `delete_path`, `file_list`, `file_info`, `git_status`, `git_diff`, `diagnostics`, `ask_user`, `todo`, `sleep`, `web_fetch`, `web_search`, `command`, `text`, `template`, `math`, and `http`.

See [Built-in tools](https://ai-agents.rs/docs/built-in-tools/) for inputs, outputs and host requirements.

</details>

## Independence Notice

This repository is an independent open-source project maintained by the author in a personal capacity.

It is not an official product or offering of any employer, and no employer owns or governs this project.

See [INDEPENDENCE.md](./INDEPENDENCE.md) for details.

## License

Licensed under the Apache License, Version 2.0.

See [LICENSE-APACHE](LICENSE-APACHE) or http://www.apache.org/licenses/LICENSE-2.0.
