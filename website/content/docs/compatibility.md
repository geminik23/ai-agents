+++
title = "Support and compatibility"
weight = 15
template = "docs.html"
description = "Understand the development task support boundaries and migration from the published 1.1.2 Rust, YAML, CLI and report contracts."
+++

This page compares the development checkout with published **1.1.2**. The checkout still carries that manifest version; it does not mean the development additions were published in 1.1.2. The development target is 1.2; publication remains separate. Building the development libraries or CLI requires **Rust 1.94 or newer**, including builds without SQLite. Published 1.1.2 retains its Rust 1.88 minimum. Running a prebuilt CLI does not require installing Rust.

The development SQLite backend uses SQLx 0.9.1 and the bundled SQLite from libsqlite3-sys 0.40.x (SQLite 3.54.0 or newer). This addresses [RUSTSEC-2026-0459](https://rustsec.org/advisories/RUSTSEC-2026-0459.html) without changing the storage schema or requiring a system SQLite installation. Library consumers that do not enable SQLite do not acquire this native dependency. When migrating an existing application, refresh its own lockfile, not just the framework lockfile. If Cargo keeps the previous native library locked, update SQLx and libsqlite3-sys together and check the resolved version. For example, migrating the previous workspace lock also required unlocking futures-core: `cargo update -p sqlx -p libsqlite3-sys -p futures-core`. If another SQLite crate in your application requires an incompatible libsqlite3-sys version, update that dependency as well: Cargo must resolve one native SQLite library.

The development Linux repository CLI defaults to restricted offline Cargo tests. Its [trusted local mode](@/docs/cli.md#trusted-local-commands-development-linux-cli) is operator-selected, not inferred from existing agent YAML. Rust callers using exhaustive literals for `RunArgs`, `ValidateArgs` or `RepositoryOptions` must initialize the new workspace inputs (or use `..Default::default()` where supported).

## Task support boundaries

The 1.2 support contract includes the task APIs and behaviors listed below as supported framework functionality, including configured prepared-pause restart on Linux and macOS. Runtime prerequisites such as durable storage, current authorization and synchronized time are enforced admission requirements. Application-specific tools, validators and service state use supported Rust extension points; the application supplies their implementation and recovery binding.


A task continues, pauses or finishes according to configured completion evidence and host decisions. YAML describes common behavior, profiles, stages and policy; Rust integrations supply application services and domain evidence. Research, support, operations, reports, code and tool-free analysis use the same controller. A particular profile does not make tools, filesystem access, todos or SQLite mandatory for every task.

| Development surface | Available behavior | Required host contract or limitation |
|---|---|---|
| Ordinary chat and streaming | Existing conversation, state and skill paths | Omitted or disabled autonomy preserves ordinary execution |
| Explicit task and skill invocation | Named profiles and per-run overrides through Rust and CLI | Required reviews and host ceilings remain effective; overrides belong to that run |
| Automatic state and selected-skill tasks | Enabled scoped input enters the same controller | Prepared input and completed skill work are retained; scope exit alone does not establish success |
| Human decisions and retained continuation | Questions, approvals, objective/limit changes and explicit resume | The live host must service the exact run/request/revision; old decisions cannot authorize new work |
| CLI, REPL, TUI and task events | Foreground execution, local review and bounded observations | Exact local prompts are sensitive; cancellation requests are distinct from acknowledged cleanup |
| Composition and managed background/speculative work | Supported child and runtime work participates in task accounting | Actual participants must preserve ownership, admission and result acknowledgement; arbitrary custom background work is not automatically covered |
| Validation and resource admission | Configured completion gates, fresh evidence and explicit cost/write capabilities | Domain implementations and actual provider/tool bindings must be installed; names and approvals alone confer no authority |
| Task storage | Conditional task operations in SQLite and process-local task storage | Process exit requires a file-backed durable journal; File/Redis snapshots and in-memory SQLite do not provide it |
| Prepared safe-pause reconstruction | Configured YAML/CLI hosting and explicit Rust APIs restore acknowledged prepared pauses | SQLite, positive restoration work timeout, OS time evidence, matching bindings and fresh review; application services supply their own component state contract |
| Evaluation and observation | Typed task operations and shared application/eval hosts | Scenario success proves its assertions, including expected refusals; it is not unconditional business success |

The CLI supports retained work and configured new-process `task resume --revision`. Set `autonomy.restoration_timeout_ms` and enable persistence with file-backed SQLite. An acknowledged saved pause uses exit code 3; it does not grant permission to execute its pending work. Automatic abandoned-owner takeover, arbitrary in-flight call-stack reconstruction, OS sandboxing and exactly-once external effects are not provided.

New task profiles have no implicit cumulative count/time budget. Explicit limits, host ceilings, per-invocation bounds, accounting, cancellation and completion checks still apply. Evaluation budgets belong to the evaluation suite, not ordinary application defaults.

See [task hosting](@/docs/task-autonomy.md), [YAML configuration](@/docs/yaml-reference.md#development-only-autonomy-configuration), [Rust hosting](@/docs/rust-api.md#automatic-state-and-skill-tasks-development-only) and [CLI behavior](@/docs/cli.md#development-task-cli) for the actual entry points.

## Provider migration for 1.2

Existing YAML can keep its provider ID. OpenAI and OpenAI-compatible Chat apply configured retries around the SDK request. Local Ollama users can opt into sending previously omitted daemon settings by moving them to native option paths. Rust callers can continue using the raw `build_llm()` return type with supported presets or select a direct SDK client for a specific protocol. [Provider support matrix](@/docs/providers.md#provider-support-in-1-2-development) · [Local Ollama option migration](@/docs/providers.md#migrating-local-ollama-options)

## Rust migration from 1.1.2

The development checkout contains source-breaking changes to existing public types. Optional YAML fields and serde defaults do not preserve exhaustive Rust literals or matches. Using the crate facade also does not hide changes to the types it re-exports. The 1.2 migration includes the changes below; the version label does not make existing exhaustive Rust usage source-compatible.

For struct construction, prefer existing constructors or `..Default::default()` where the type supports them. Existing exhaustive literals need the following additions. Exhaustive destructuring also needs the added fields or `..` where ignoring them is appropriate.

| Public type | Changes and migration |
|---|---|
| `AgentSpec` | `autonomy: AutonomyConfig::default()` preserves an ordinary agent |
| `ai_agents::spec::LLMConfig` | `temperature` is now `Option<f32>`. Wrap explicit values in `Some(value)`. Rust and YAML preserve omission through serialization. OpenAI omits the option on the wire. OpenAI-compatible Chat and default Anthropic retain their historical `0.7`. Explicit Messages, Messages-compatible and Ollama Cloud preserve omission. Previously saved numeric values remain explicit. When moving an existing OpenAI declaration to provider defaults, its effective configuration and task namespace may change. |
| `ai_agents::spec::LLMConfig::max_tokens` | Wrap a numeric Rust declaration in `Some(limit)` or use `None` for omission. New ordinary generations defer to the provider when omitted. Anthropic Messages requires a positive explicit limit, including the default preset. To keep the previous YAML ceiling and active task configuration identity, declare `max_tokens: 2000`. Finish already-paused tasks with their original binary and declaration before upgrading if exact restoration inputs cannot be reproduced. A new uncapped run has a different identity from a capped one. Hard-priced runs and token/cost-budgeted evals need an explicit output bound. |
| `ProviderType` | Rust consumers with exhaustive matches must handle `AnthropicCompatible` and `OllamaCloud`. Both default Anthropic and explicit Messages require a positive output ceiling. Default Anthropic retains its sampling and streaming behavior. An older paused Anthropic tool exchange can resume when the stored configuration establishes that thinking was off. Work whose tool continuation needs missing signatures is held before additional execution. |
| `ReflectionConfig`, `EvaluationResult` | `pass_threshold` and `confidence` now use `f64`. Use `f64` for direct field assignments and reads; `with_pass_threshold` and `EvaluationResult::new` also accept existing `f32` inputs. YAML and JSON still use numbers. |
| `RelationshipConfig` | Add `display_name_path: None` to exhaustive literals to preserve legacy name lookup. A display label is never an actor ID. |
| `StateDefinition`, `SkillDefinition` | `autonomy: None` preserves the previous scope |
| `ChatMessage` | `provenance: None` for ordinary messages; preserve actual task provenance when processing task history |
| `MemorySnapshot`, `ConversationContext` | `incomplete_native_exchanges: Vec::new()` for legacy data with no such observations; preserve real observations when present |
| `ToolExecutionContext` | `admitted_write_footprint: None` for a legacy context; never manufacture an admitted footprint to bypass task admission |
| `CommandResponse` | `execution_state: CommandExecutionState::Unspecified` for legacy reports; an interrupted response without acknowledgement remains uncertain |
| Eval `Assertion`, `TurnEvidence`, `TurnResult` | Optional `task` data; `TurnResult` also includes `interactions` |
| Eval `Scenario` | `interactions` for separately hosted participant controls; use an empty list for an ordinary scenario |
| Eval `FixturesConfig` | `files` for isolated fixture files; use an empty map when no files are required |
| Eval `TurnObservabilityEvidence` | `events` for actual collected observations; an empty list is not evidence that unobserved work did not occur |
| `EvalMetrics` | Task observation counters and status counts; missing measurements do not establish zero actual usage |
| CLI TUI `ModalState` | `review_scroll`; use the existing modal constructors when possible |

Existing exhaustive matches must handle `ContextSource::Instructions`, CLI `Command::Task`, eval `ScenarioStep::Task` and `ToolExecutionSource::Task`, and observation `EventType::TaskLifecycle`. Already non-exhaustive enums such as `AgentStreamEvent`, `AgentError` and `StorageCapability` still require their existing fallback arm. Whether to handle or ignore a new event depends on the consumer's purpose.

The following runtime methods now return errors when task ownership prevents mutation:

| Method | Previous return | Development return |
|---|---|---|
| `clear_actor_id` | `()` | `Result<()>` |
| `register_context_provider` | `()` | `Result<()>` |
| `set_session_metadata` | `()` | `Result<()>` |
| `remove_context` | `Option<Value>` | `Result<Option<Value>>` |

Propagate or handle the error, for example with `?` in a fallible host operation. Treat the runtime's refusal as a refused mutation; do not convert it to success or retry against another active owner. Calls used as statements may still compile while ignoring the new `Result`, but that is not correct error handling.

### Embedded TUI channels

`TuiQuestionHandler::new`, `tui::app::App::new` and `TuiLogLayer::new` now accept Tokio bounded `Sender<AppMessage>` instead of `UnboundedSender<AppMessage>`. Embedded TUI hosts must own a bounded channel and service its receiver. Choose capacity for that host's display workload. Required question/control delivery must handle awaiting capacity and receiver closure; the logging layer may discard display-only log hints when full. Do not use an unbounded forwarding task or silently discard decisions to satisfy the new constructor type.

### Extension implementations

The original required methods of `LLMProvider`, core and extended `Memory`, `Tool`, `AgentStorage`, `AgentHooks` and `ApprovalHandler` remain available. New defaulted methods allow ordinary implementations to compile without immediately implementing task capabilities. This does not make literals of the changed message, memory, tool-context or result types source-compatible.

Custom tool authors should check that `Tool::input_schema()` accepts the inputs their implementation supports, including optional fields and local references. The development runtime enforces this schema before approval and rechecks the final arguments before execution. Bundle referenced definitions with the schema. See [Control execution](@/docs/control-execution.md).

Task participation requires the corresponding real capability. A custom memory implementation must preserve provenance and managed provider accounting; an ordinary storage backend does not acquire `TaskRuns` from snapshot support. Keep unsupported capability errors visible. Do not opt in merely to make admission succeed.

## YAML, stored data and reports

Omitted autonomy remains ordinary. Existing explicit settings retain their meaning; unknown framework keys remain errors. New task configuration is not expected to load in the older release.

`AutonomyConfig` adds the optional agent-wide `restoration_timeout_ms` field; explicit Rust literals must initialize it (usually `None` for volatile hosting). Development `TaskRestoreManifest` Rust literals also need `clock_evidence` (`None` only for the original explicit-host contract); JSON readers retain its optional default. CLI task subcommands add explicit cleanup/recovery and require an exact revision for resume. Configured restart manifests use version 3 with OS UTC evidence. Existing lower-level host versions 1/2 remain readable under their original contracts; they do not automatically acquire configured-host or process-durability authority. `StorageCapability::DurableTaskRuns` describes actual journal lifetime and is separate from `TaskRuns`.

Older messages and memory snapshots can be read with defaults for the new fields. Older readers may discard task provenance and incomplete native-history observations when saving new data again. Therefore readability is not a lossless downgrade promise. A custom memory backend must preserve the new information before declaring the corresponding task support.

Task checkpoints have their own envelope and runtime payload versions. Their decoding, configuration compatibility and executable restoration are separate checks. A serialized identity or successfully decoded checkpoint is not a live execution binding.

Published 1.1.2 eval output uses report schema **1**; development output uses schema **3**. Report readers should select supported schemas explicitly. Development reports distinguish a parent's response from task results and participant controls. `response_present: false` means there was no parent response; control results must not be substituted for it. Task observation metrics describe collected evidence, not a complete provider invoice. Shared reports remain redacted; exact recovery and assertion data require trusted host access.

Ordinary chat JSONL input remains supported. Task operations and participant interactions use strict YAML suites; they are rejected in the chat-only JSONL adapter. The older adapter ignored these extra keys, so remove them from ordinary chat rows or move intentional task/control scenarios to YAML. See [evaluation](@/docs/evaluation.md) for report and assertion semantics.

## Features and environments

The facade retains `default`, `sqlite`, `redis-storage`, `http-context`, `full-storage` and `full`. A workspace build can unify features from other members, including the CLI. Check an embedded consumer with its own selected features rather than inferring its available APIs from a workspace all-features build.

| Environment or integration | 1.2 support boundary |
|---|---|
| Linux and macOS configured restart | Configured restart requires file-backed SQLite, compatible bindings, fresh review and valid synchronized kernel time evidence. Process tests on synchronized Linux and macOS hosts cover normal restart and failure recovery. On a macOS runner that reported `STA_UNSYNC`, tests exercised safe refusal before task creation. |
| Reboot, suspend and clock correction | The same original deadlines and fresh OS evidence are required. Missing evidence or detected discontinuity blocks restoration. These lifecycle transitions have not been exercised in dedicated real-machine experiments. |
| VM snapshot replay or host migration | No automatic certification of clock or external-state continuity; restoring a copied journal alone grants no execution authority. |
| Windows CLI (x64 MSVC) | Supported for ordinary CLI use and task execution, including pause and resume in a live CLI session. Native CI covers the default workspace and MCP over stdio and Streamable HTTP. |
| Windows configured restart | Unavailable. Restoring a saved SQLite task in a new process requires native clock evidence and an exclusive process lease. The configured host provides these on Linux and macOS. |
| Custom domain or opaque service, including MCP state | Supported component-factory integration; the installed host supplies truthful state compatibility and interrupted-preparation evidence. The default CLI cannot infer opaque server state. |
| Redis | Experimental snapshot storage; no task-run durability capability. |

The SQLite audit exception remains tracked pending an upstream dependency fix. The platform and extension boundaries above do not change the published 1.1.2 contract or complete release preparation.
