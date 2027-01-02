+++
title = "Getting Started"
weight = 10
template = "docs.html"
description = "Start with the CLI, embed in Rust, use a local model, or run a no-key evaluation."

[extra]
group = "start"
+++

Choose a path: [CLI conversation](#your-first-agent-cli), [Rust application](#your-first-agent-rust), [local Ollama](#start-with-a-local-model), or [mocked evaluation](#start-with-a-mocked-evaluation).

> **Upgrading?** Start with the guide for your current version: [1.3](@/docs/migrating-from-1-3.md), [1.2](@/docs/migrating-from-1-2.md) or [1.1.x](@/docs/migrating-from-1-1-2.md).

## Prerequisites

- **Rust 1.94+ for 1.4** - install from [rust-lang.org](https://rust-lang.org/tools/install) if you don't have it
- **A model for live conversations** - the hosted quickstart uses an OpenAI API key; [local Ollama](#start-with-a-local-model) needs no hosted provider key.
- **No model or API key for mocked evaluation** - the [evaluation path](#start-with-a-mocked-evaluation) supplies fixed model responses.

## Installation

For a conversation, you only need the CLI. If `ai-agents-cli --version` shows 1.4.x, [save your first file](#your-first-agent-cli). Before publication, or for the full example catalog and fixed tests, [build from source](#option-3-from-source).

### Option 1: CLI only (fastest)

Once [crates.io lists the 1.4 CLI](https://crates.io/crates/ai-agents-cli), install the latest 1.4.x patch without a checkout:

```sh
cargo install ai-agents-cli --version '~1.4' --locked
```

### Option 2: As a library

Before publication, place your application next to the [source checkout](#option-3-from-source) and use `ai-agents = { path = "../ai-agents/crates/ai-agents" }`. Once [the library is published](https://crates.io/crates/ai-agents), use the registry dependency below. Choose `"~1.4"` instead of `"1.4"` to stay on 1.4.x.

```toml
[dependencies]
ai-agents = "1.4"
```

### Option 3: From source

Use the integration branch before publication. Record the commit because the branch can move. Once the `v1.4.0` tag exists, use that tag instead of `release/v1.4.0` for the exact release.

```sh
git clone --branch release/v1.4.0 https://github.com/geminik23/ai-agents.git
cd ai-agents
git rev-parse HEAD
cargo build --release --locked -p ai-agents-cli
target/release/ai-agents-cli --version
```

Check for `ai-agents-cli 1.4.0` before continuing. For the commands below, put `target/release` on your `PATH` or use the absolute path to this binary. The mocked test runs from the checkout root; the first conversation can run anywhere.

---

## Your First Agent (CLI)

Start in an empty directory with the [1.4 CLI](#installation). **Downloaded a homepage agent?** Use its filename (for example, `assistant.yaml`, `assistant-tools.yaml`, `assistant-memory.yaml`, `assistant-states.yaml`, `translator.yaml` or `tutor.yaml`) in both commands below instead of creating `agent.yaml`. The homepage shows a recorded mock; running your copy uses a real model.


### 1. Create `agent.yaml`

**agent.yaml · complete file**

```yaml
name: MyAgent
system_prompt: "You are a helpful assistant."
llm:
  provider: openai
  model: gpt-6.1-terra
  protocol: responses
  reasoning_effort: low
```

This example selects [GPT-6.1 Terra via Responses](@/docs/providers.md#openai). Without `protocol`, the OpenAI preset uses Chat Completions, even for Terra.

This agent omits top-level `tools:`, so it has no tool access. Add top-level `tools:` explicitly when you want to grant tools.

**Terminal · same directory** (substitute your downloaded filename here and when running)

```sh
ai-agents-cli validate agent.yaml
```

Look for `Valid agent spec: MyAgent` or your downloaded agent’s name. This checks the definition, not connectivity or model access. If the file cannot be found, check your directory and filename first.

### 2. Set your API key

Set `OPENAI_API_KEY` in your terminal environment, not in the YAML. **Running this example sends your prompt and messages to OpenAI and may incur charges.** Use sample data. Prefer not to send anything? [Run a fixed test](#start-with-a-mocked-evaluation) or [use a local model](#start-with-a-local-model).

### 3. Run it

```sh
ai-agents-cli run agent.yaml
```

**In the terminal UI**, ask `How should I plan a focused morning?` and press Enter. Look for a reply, then type `/quit`. On an interactive terminal `run` normally opens a full-screen interface. For a line prompt (`You >`), use `ai-agents-cli run agent.yaml --plain` instead. If validation passed but chat fails, check the provider key and model access.

### Change one instruction

Using the complete file above, replace just `system_prompt` with `"Answer in exactly three short steps."` Save, validate, start another session and ask the same question. Compare the structure, not exact wording. A new conversation can incur another charge. The instruction changes the request to the model; it does not enforce a format or add tools.

**Choose what to change next.** A task is optional.

- [Allow a calculator and prove it ran](@/docs/control-execution.md#check-a-calculator-grant) using a separate no-key source example.
- [Change behavior across turns](@/docs/build-behavior.md) or [embed the same file in Rust](#your-first-agent-rust).

- [Manage an order in conversation](@/docs/verified-workflows.md#manage-an-order): use a configured model and a local demo shop to place an order, change it, and read it back.
- [Configure your first autonomous task](@/docs/configure-autonomy-task.md): run a tutor with the CLI and OpenAI, choose the audience and check whether the explanation fits. Both writing and grading use model calls.

---

## Your First Agent (Rust)

Use a Rust 1.94+ binary project (`cargo new my-agent`, then `cd my-agent`). No CLI installation is needed. Add both entries to the existing dependencies section; don’t duplicate its header. For a local build, replace the `ai-agents` line with the [path dependency](#option-2-as-a-library).

**Cargo.toml · dependencies**

```toml
[dependencies]
ai-agents = "1.4"
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
```

Save the [complete agent.yaml](#your-first-agent-cli) next to `Cargo.toml`. Set `OPENAI_API_KEY` outside the file. The app sends the prompt and greeting to OpenAI and may incur charges.

**src/main.rs · complete file**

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

This is the same builder chain used by the CLI. `auto_configure_mcp()` and `auto_configure_spawner()` are safe to keep in the chain even when the YAML does not use MCP tools or a `spawner:` section.

**Terminal · project root:** run `cargo run`. Look for the model’s reply to `Hello!` on standard output. See [the builder](@/docs/rust-api.md#agentbuilder) for extension points.

**Alternative src/main.rs:** to build entirely in code without YAML, replace the file above with this version:

```rust
use ai_agents::{Agent, AgentBuilder, UnifiedLLMProvider, ProviderType};
use std::sync::Arc;

#[tokio::main]
async fn main() -> ai_agents::Result<()> {
    let llm = UnifiedLLMProvider::from_spec_config(
        ProviderType::OpenAI,
        "gpt-6.1-terra",
        None, // Read OPENAI_API_KEY from the environment.
        None,
        ai_agents::llm::LLMConfig {
            temperature: None,
            top_p: None,
            ..Default::default()
        }
        .with_extra("protocol", "responses".into())
        .with_reasoning_effort("low"),
    )?;

    let agent = AgentBuilder::new()
        .system_prompt("You are a helpful assistant.")
        .llm(Arc::new(llm))
        .build()?;

    let response = agent.chat("Hello!").await?;
    println!("{}", response.content);
    Ok(())
}
```

Run this alternative with `cargo run` from the same directory. It makes its own paid model request.

---

## Start With a Local Model

Install the [CLI](#option-1-cli-only-fastest) and [Ollama](https://ollama.com). Start the local server and download `llama3.1` (network and disk space required). The [separate local recipe](@/examples/recipe-local-chat.md) uses `llama3.2`; match the exact model name to the file you run. If the server is already running, only the pull command is needed. Run the pull command in a second terminal while `serve` is running.

```sh
ollama serve
```

```sh
ollama pull llama3.1
```

Save this complete agent as `local-agent.yaml`:

```yaml
name: LocalAgent
system_prompt: "You are a helpful assistant."
llm:
  provider: ollama
  model: llama3.1
```

From the same directory, run these commands. Send a greeting and look for a reply, then enter `/quit`.

```sh
ai-agents-cli validate local-agent.yaml
ai-agents-cli run local-agent.yaml
```

The model runs through your local Ollama server, with no hosted provider API key. The initial model download requires network access and enough local disk space; model performance depends on your hardware. See [Ollama configuration](@/docs/providers.md#ollama) to change the server address or context window.

## Start With a Mocked Evaluation

Use this path to try agent construction, runtime execution, assertions, and reports without installing a model or setting an API key. It uses the repository's agent and suite files, so first follow the source checkout instructions under [Installation](#installation).

**Terminal · repository root.** Cargo may download dependencies the first time. Use a new output directory if you already have a report.

```sh
cargo run -p ai-agents-cli -- eval \
  --agent examples/yaml/basic/simple_chat.yaml \
  --scenarios examples/eval/mocked/basic/simple_chat_mocked.yaml \
  --output target/eval/mocked/basic/simple_chat_mocked
```

Expect `1/1 passed, 0 failed, 0 skipped` and the output path. This suite supplies a fixed greeting and checks the response. Open `target/eval/mocked/basic/simple_chat_mocked/summary.md` for the result. Compilation may download dependencies; the scenario itself does not call a model provider.

Try [removing one calculator grant](@/docs/control-execution.md#check-a-calculator-grant), or continue with [Test and Observe](@/docs/test-and-observe.md) to inspect evidence, add assertions, and distinguish mocked regression tests from live model checks.

---

## CLI Options

These flags work with `ai-agents-cli run`:

| Flag             | Description                                      |
| ---------------- | ------------------------------------------------ |
| `--stream`       | Request [streaming](@/docs/cli.md#streaming) on a supporting backend |
| `--show-tools`   | Display tool activity; [check success separately](@/docs/cli.md#example-session) |
| `--show-state`   | Display agent state after each turn               |
| `--show-timing`  | Show how long each LLM call takes                |

Example with all flags:

```sh
ai-agents-cli run agent.yaml --stream --show-tools --show-state --show-timing
```

---

## REPL Commands

Once inside the REPL session, these slash commands are available:

| Command              | Description                                                          |
| -------------------- | -------------------------------------------------------------------- |
| `/help`, `?`         | Show available commands                                              |
| `/reset`             | Clear memory and reset state                                         |
| `/state`             | Show current state machine state                                     |
| `/history`           | Show state transition history                                        |
| `/info`              | Show agent name, version, skills, spawned agents                     |
| `/memory`, `/mem`    | Show memory status and token budget                                  |
| `/save [name]`       | Save session (parent + all spawned agents). Default name: `default`  |
| `/save self [name]`  | Save parent session only                                             |
| `/save agent <id>`   | Save one spawned agent's session                                     |
| `/load [name]`       | Load session (parent + restore spawned agents)                       |
| `/load self [name]`  | Load parent session only                                             |
| `/load agent <id>`   | Load one spawned agent's session                                     |
| `/sessions`          | List saved sessions                                                  |
| `/delete <name>`     | Delete a saved session                                               |
| `/quit`, `/exit`     | Exit the REPL                                                        |

---

## Using Other Providers

For this tool-free chat, replace the `llm` block and configure the destination’s credentials. Check [provider requirements](@/docs/providers.md#overview) before reusing settings: output limits, streaming and native tools differ by endpoint and model.

### Anthropic

```yaml
llm:
  provider: anthropic
  model: claude-haiku-4-5-20251001
  max_tokens: 8192
```

```sh
export ANTHROPIC_API_KEY=sk-ant-...
```

### Google

```yaml
llm:
  provider: google
  model: gemini-2.5-flash
```

```sh
export GOOGLE_API_KEY=AI...
```

### Ollama (local, no API key needed)

```yaml
llm:
  provider: ollama
  model: llama3.1
```

No environment variable required - just make sure [Ollama](https://ollama.com) is running locally on the default port.

---

## YAML CLI Metadata

YAML files can include optional `metadata.cli` for a better interactive experience:

```yaml
metadata:
  cli:
    welcome: "=== My Agent ==="
    hints:
      - "Try asking about the weather"
      - "Type '/help' for commands"
```

---

## Next Steps

A longer conversation can still be a chat. [Compare example configurations](@/explore/_index.md) without running a model, or choose what you want to change next:

| I want to… | Try this |
| --- | --- |
| Change instructions as a conversation progresses | [Move one agent between states](@/docs/build-behavior.md#separate-a-conversation-into-states) or [delegate to a specialist](@/docs/multi-agent-patterns.md#start-with-a-support-router). |
| Repeat a procedure | [Define a reusable skill](@/docs/build-behavior.md#reuse-work-as-a-skill). |
| Remember information | [Choose between recent messages, saved sessions and actor facts](@/docs/memory-and-identity.md#choose-what-to-remember). |
| See whether a tool ran | [Change the calculator grant](@/docs/control-execution.md#check-a-calculator-grant) and [inspect the evidence](@/docs/test-and-observe.md). |
| Use a different model for a supporting step | [Explore model selection](@/explore/roles.md) without making a request. |
| Continue toward a goal across turns with checks and limits | [Run a task](@/docs/configure-autonomy-task.md). |

[Examples](@/examples/_index.md) · [CLI Guide](@/docs/cli.md) · [YAML Reference](@/docs/yaml-reference.md) · [Runtime architecture](@/docs/concepts.md#architecture)
