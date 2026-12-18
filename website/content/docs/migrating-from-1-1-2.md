+++
title = "Migrating from 1.1.2 to 1.2"
weight = 61
template = "docs.html"
description = "Check model defaults, update Rust callers and verify existing agents, reports and saved conversations on 1.2."

[extra]
group = "upgrade"
+++

**You can keep using ordinary chat.** You do not need an `autonomy` section, a task profile or a new database. Check your model settings even if your YAML still validates: an omitted `max_tokens` used to give the agent a limit of 2,000. With OpenAI Chat the provider now chooses the limit; with Anthropic you must supply one.

| If you use… | Check before switching |
|---|---|
| Agent YAML or the CLI | [Model settings and CLI commands](#yaml-and-the-cli) |
| A Rust application or integration | [Dependencies](#before-upgrading), then [source changes](#rust-applications) |
| Evaluation suites or a report reader | [JSONL input and report schemas](#evaluations-and-reports) |
| Saved conversations or SQLite | [Backups, dependencies and a trial restore](#saved-conversations-and-sqlite) |

## Before upgrading

Building the CLI or libraries now requires **Rust 1.94 or newer**, up from 1.88, even without SQLite. Update your build and CI toolchains. Running a prebuilt CLI does not require Rust.

**1.2.0 breaks Rust source compatibility, including some Stable APIs.** This is an exception to the usual v1 SemVer guarantee. A Cargo requirement such as `ai-agents = "1.1"` already allows 1.2.

**Before you switch**, preserve your working application source, manifests and `Cargo.lock` together. Use `cargo build --locked` to reproduce that build. Pinning just the facade to `=1.1.2` does not pin its dependencies: the published 1.1.2 crates use requirements such as `^1.1.2`, which allow 1.2. A fresh resolution or partial update can mix incompatible versions. For example, the old memory crate constructs messages without the new `provenance` field.

**When you switch**, wait until all required packages are available on crates.io. Update `ai-agents` and every `ai-agents-*` crate you depend on directly to the 1.2 series together. Keep the features you use. For example, in an app that uses only the facade:

```toml
[dependencies]
ai-agents = "~1.2"
```

Run `cargo tree` in the application and review its `Cargo.lock` diff. Check that all framework packages resolve to 1.2.x. If a dependency still requires 1.1.x, upgrade that dependency too or restore your previous application and lockfile. Mixed 1.1/1.2 builds are not supported. Build with the features you deploy: a workspace build that includes the CLI can enable features your app never selected.

## YAML and the CLI

If you install from crates.io, use `cargo install ai-agents-cli --version '~1.2' --locked` once 1.2 is available. From the directory containing your existing `agent.yaml`, check the CLI version and validate the file:

```sh
ai-agents-cli --version
ai-agents-cli validate agent.yaml
```

Look for `ai-agents-cli 1.2.x` and `Valid agent spec`. The version on the second line belongs to the **agent**, not the CLI. Validation does not send a model request or prove that the endpoint accepts the settings.

### Moving from 1.2.0 to 1.2.1

Run `ai-agents-cli validate` before starting a session. If `parallel_tools.max_parallel` is zero, choose a positive limit or explicitly [disable parallel execution](@/docs/yaml-reference.md#parallel-tools). Review both aliases for [streaming recovery](@/docs/providers.md#streaming-and-fallback); `deepseek` and `phind` cannot substitute a blocking response for a failed stream. The updated OpenAI examples select models and protocols explicitly and do not migrate your existing configuration.

### Model settings

Check both `llm` and each named entry under `llms`, including routers and fallbacks. Confirm that the provider still accepts requests for your model. For example, this 1.1.2 declaration relied on defaults:

```yaml
llm:
  provider: openai
  model: gpt-4.1-mini
```

This is a historical example, not a model recommendation. Check [OpenAI’s retirement schedule](https://developers.openai.com/api/docs/deprecations/) before reusing an old ID. For new main responses, select Terra and the Responses endpoint explicitly:

```yaml
llm:
  provider: openai
  model: gpt-6.1-terra
  protocol: responses
  reasoning_effort: low
  max_tokens: 2000
```

This preserves the former output ceiling, not the sampling setting. Omit `max_tokens` to use the service limit. Previously saved numeric values are still explicit. Remove incompatible sampling options and allow for reasoning tokens. To keep Chat Completions, omit `protocol` and choose a [compatible model and effort](@/docs/providers.md#openai). Changing model or protocol is not a migration of saved tool history.

| Provider path | What to check |
|---|---|
| [OpenAI and compatible Chat](@/docs/providers.md#first-party-chat-completions-development) | Both omit an unspecified output ceiling. `openai` omits temperature; `openai-compatible` retains `0.7`. |
| [Anthropic](@/docs/providers.md#anthropic) | Set a positive `max_tokens` even without a `protocol`. For manual thinking, set it above the thinking budget. Default Anthropic keeps `0.7`; explicit Messages and Messages-compatible requests omit unspecified temperature. |
| [Local Ollama](@/docs/providers.md#migrating-local-ollama-options) | Legacy top-level sampling and output settings did not reach the daemon. To send them, use `provider_options.options.temperature` and `provider_options.options.num_predict` instead of duplicating the old keys. |

Ollama Cloud also leaves unspecified sampling and output options to the provider. For other providers, check the [provider matrix](@/docs/providers.md#provider-support-in-1-2-development). If you use a custom endpoint, verify the credential source for that destination. A valid declaration alone does not show that an adapter transmits an output limit.

Check the [tool-choice matrix](@/docs/providers.md#tool-choice-support) when changing endpoints. In particular, switching from local Ollama to Ollama Cloud requires `tool_choice: auto` to expose granted tools. Review [streaming fallback](@/docs/providers.md#streaming-and-fallback) separately: the DeepSeek and Phind compatibility backends reject both token streaming and use as a backup for a failed stream. If you wrap an `LLMProvider`, forward [the blocking fallback preflight](@/docs/rust-api.md#streaming) to the wrapped provider.

The ordinary interactive command remains `ai-agents-cli run agent.yaml`. Test with non-sensitive input and isolated services: a live run can send data to the configured provider, incur charges and execute permitted tools. Compare a familiar response and any required tool results. If you later opt into tasks, a successful REPL exit does not mean a task completed. Check its [reported status](@/docs/cli.md#development-task-cli).

## Rust applications

### Model declarations

The change is in `ai_agents::spec::LLMConfig`, re-exported from the runtime. The request type `ai_agents_core::LLMConfig` already used options in 1.1.2. Keep numbers in YAML; use `Some` only in Rust.

**1.1.2**

```rust
use ai_agents::spec::LLMConfig;

let config = LLMConfig {
    temperature: 0.7,
    max_tokens: 2000,
    ..Default::default()
};
```

**1.2**, preserving both explicit values:

```rust
use ai_agents::spec::LLMConfig;

let config = LLMConfig {
    temperature: Some(0.7),
    max_tokens: Some(2000),
    ..Default::default()
};
```

Use `None` to omit a setting. Code reading these fields must now handle absence. `..Default::default()` alone no longer supplies the two numbers.

### Structs and matches

If you construct every field, add the fields below. In patterns, bind the new fields or use `..` if you genuinely do not need them. Serde defaults help read old data; they do not fill Rust literals. Prefer constructors where available.

| Type | Change for existing code |
|---|---|
| `AgentSpec` | Add `autonomy: Default::default()` for ordinary chat. |
| `StateDefinition`, `SkillDefinition` | Add `autonomy: None`. See the [Rust example](@/docs/rust-api.md#autonomy-configuration-migration-development-only). |
| `ChatMessage` | Use `provenance: None` for ordinary messages. Preserve actual provenance when forwarding history. |
| `MemorySnapshot`, `ConversationContext` | Use `incomplete_native_exchanges: Vec::new()` only for legacy data without observations. Preserve existing observations on save. |
| `RelationshipConfig` | Add `display_name_path: None` for legacy name lookup. A display name is not an actor ID. |
| `ReflectionConfig`, `EvaluationResult` | Direct `pass_threshold` and `confidence` values are now `f64`. `with_pass_threshold` and `EvaluationResult::new` still accept `f32`. |
| `ToolExecutionContext` | Use `admitted_write_footprint: None` for a legacy context. Only the host can establish actual admission. |
| `CommandResponse` | Use `execution_state: CommandExecutionState::Unspecified` for legacy reports. An interrupted command without acknowledgement remains uncertain. |

Update exhaustive matches for `ContextSource::Instructions` and `ProviderType::{AnthropicCompatible, OllamaCloud}`. Keep the fallback arms already required for `AgentStreamEvent`, `AgentError` and `StorageCapability`.

### Runtime mutations

`clear_actor_id`, `register_context_provider` and `set_session_metadata` now return `Result<()>` instead of `()`. `remove_context` returns `Result<Option<Value>>` instead of `Option<Value>`. A call used as a statement can still compile while discarding the error.

In a fallible host function, change `let old = agent.remove_context("draft");` to `let old = agent.remove_context("draft")?;`. `Ok(None)` means the key was absent. An error can mean the current task owns the state and refused the change. Propagate or handle that refusal rather than retrying under another owner.

### Extension implementations

Review [HITL timeouts](@/docs/yaml-reference.md#hitl-human-in-the-loop) before upgrading. The default deadline now also covers mandatory tool confirmations. A slow approval handler can no longer authorize a tool after expiry. `on_timeout: approve` is not a way to skip mandatory security, classification or host checks.

Ordinary implementations of `LLMProvider`, `Memory`, `Tool`, `AgentStorage`, `AgentHooks` and `ApprovalHandler` can keep their required methods. Check the types they construct against the table above. Check custom `Tool::input_schema()` against actual arguments, including optional fields and local references. The runtime [validates before approval and rechecks final arguments](@/docs/control-execution.md). Register each tool only once.

Task participation is separate. Snapshot support alone does not grant `TaskRuns`. Do not advertise capabilities unless your implementation preserves the required state, provenance and accounting.

### Embedded CLI and TUI

If you construct CLI arguments in Rust, add `trusted_workspace: None` to `ValidateArgs` and `RunArgs`, plus `share_workspace: false` and `results: None` to `RunArgs`. Handle `Command::Task` in exhaustive matches. These additions do not require new flags for ordinary chat.

Use modal constructors or initialize `ModalState.review_scroll`. `TuiQuestionHandler::new`, `tui::app::App::new` and `TuiLogLayer::new` now take a bounded Tokio `Sender<AppMessage>`. Replace `unbounded_channel()` with `channel(capacity)` and keep draining the receiver. Handle backpressure and closure for questions and decisions. Only display logs may be dropped when full.

## Evaluations and reports

Ordinary chat JSONL rows still work. The old reader ignored `task`, `steps` and `interactions`; the new reader rejects those keys even when empty. Remove unused keys or move intentional controls to a [YAML suite](@/docs/evaluation.md#typed-steps-and-exact-continuation).

For [token or cost budgets](@/docs/evaluation.md#scenario-provider-budgets), ensure each request has an output bound the adapter actually sends. `settings.default_max_tokens` supplies an eval-only default; explicit agent or role limits take precedence. A call-count limit alone does not require this setting.

Run the same mocked chat suite before and after upgrading. From the root of the 1.1.2 source checkout, put the CLI you want to test on your path. Use a fresh output directory for each run. This example needs no provider key.

```sh
ai-agents-cli eval \
  --scenarios examples/eval/mocked/basic/simple_chat_mocked.yaml \
  --output target/upgrade-check --json
```

Check `passed: 1` and `total: 1` in the JSON output and `summary.json`. Select the reader by `schema_version`: **1** for 1.1.2, **3** for 1.2. Reject unknown schemas explicitly. In the same chat case, schema 3 adds an empty `interactions` list to the turn. For tasks, read `task` and `interactions` separately. When `response_present` is false, there was no parent response; never substitute a participant result.

For Rust readers and fixtures:

- Add `task: None` to ordinary `Assertion`, `TurnEvidence` and `TurnResult`. Initialize `interactions` on `TurnResult` and `Scenario` with `Vec::new()` for ordinary chat.
- Use an empty map for `FixturesConfig.files` if there are no files, and an empty list for `TurnObservabilityEvidence.events` if no events were collected.
- Handle `ScenarioStep::Task`, `ToolExecutionSource::Task` and `EventType::TaskLifecycle` in exhaustive matches.
- `EvalMetrics` adds `observed_task_runs`, `observed_task_statuses` and `observed_task_llm_attempts`. These [observations](@/docs/evaluation.md#development-report-and-rust-migration) are not a provider invoice.

## Saved conversations and SQLite

Back up your data before the first write. Open a disposable copy with 1.2, load a known session and check its messages, summary and application context. Save under a new ID, reopen it and compare the result. Old messages and memory snapshots can load with defaults. Older writers can discard new provenance or incomplete exchanges, so keep the original backup for rollback.

With `sqlite`, run `cargo tree -i libsqlite3-sys` in your application. The backend uses SQLx 0.9.1 and bundled `libsqlite3-sys` 0.40.x. Applications without SQLite do not need to add it.

If an older lockfile blocks resolution, update SQLx and the native dependency together. For example, the framework’s previous lockfile also needed `cargo update -p sqlx -p libsqlite3-sys -p futures-core`. Review your own dependency graph before using that command. If another crate requires an incompatible native SQLite version, update that crate too. Cargo needs one native SQLite library.

Reading a conversation does not resume a task. If you used a development build with paused tasks, see [checkpoint and restart requirements](@/docs/compatibility.md#yaml-stored-data-and-reports) before changing binaries or configuration.

If you adapted the development support example, install the matching Rust host and update the recipe and driver together. Replace the combined ticket operation with `ticket_source`, `ticket_choice`, `ticket_resolve` and `ticket_escalate`. After answering the question, handle a new approval request before expecting completion. Do not reuse a pending request from the old example. Ordinary chat and hosts that do not register [reviewed choices](@/docs/rust-api.md#reviewed-choices) require no new settings.

If you used the development task API, add `rework: None` to exhaustive `PrematureFinishConfig` literals. Existing validators need not implement `rework`. The repository and synthetic research adapters now restrict what a continuation may execute; see [rework after validation](@/docs/yaml-reference.md#validation-rework).

## Verify the upgrade

Run `cargo check --locked` and `cargo test --locked` in your updated Rust app with its deployment features. Check the actual test count. For YAML-only use, validate your agent, then exercise your own workflow in isolation. A passing example suite verifies the example and report format, not your credentials, integrations or business outcome.
