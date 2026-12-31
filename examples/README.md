# Examples

Examples are organized by usage style:

- `yaml/` - YAML-first declarations; stock examples run with `ai-agents-cli`, while domain autonomy examples document their required Rust host
- `rust/` - Rust examples for embedding, extension, and custom integrations

Browse by goal: [YAML agents](#yaml-examples), [Rust integration](#rust-examples), or [evaluation suites](#evaluation-examples).

Within YAML: [start small](#yaml-basic), [compare pictures](#yaml-session), [state workflows](#yaml-state-machine), [tools](#yaml-tools), [human approvals](#yaml-hitl), and [multi-agent orchestration](#yaml-orchestration).

## Quick Start

The OpenAI examples use GPT-6.1 Terra on Responses for main answers and GPT-6 Luna on Chat Completions for lightweight routing. These are explicit recipe choices, not library defaults. See [model selection and tool support](https://ai-agents.rs/docs/providers/#openai). Check the model on every alias before a paid run. When upgrading a model or protocol, start a fresh session rather than reusing incompatible tool history.

### Run a YAML example

From the framework root, inspect the declared model first. The first command is local; the second sends messages to the provider and may incur charges.

```sh
cargo run -p ai-agents-cli --locked -- validate examples/yaml/basic/simple_chat.yaml --explain-llms
cargo run -p ai-agents-cli -- run examples/yaml/basic/simple_chat.yaml
```

Another example:

```sh
cargo run -p ai-agents-cli -- run examples/yaml/state-machine/support_state_machine.yaml
```

### Run a Rust example

Go to a Rust example directory and run a binary:

```sh
cd examples/rust/basic-api

cargo run --bin simple-chat
```


### Validate the Rust examples workspace

The examples are a separate, non-publishable workspace validated with Rust 1.97.0; the framework's root MSRV is a separate contract. `examples/Cargo.lock` is local and git-ignored. On first use, or when changed path-package manifests make an existing lock stale, prepare it explicitly before locked validation:

```sh
cargo +1.97.0 update --manifest-path examples/Cargo.toml --workspace
cargo +1.97.0 test --manifest-path examples/Cargo.toml --workspace --locked
```

For an existing lock, `update --workspace` preserves external dependency pins unless a manifest change requires otherwise; inspect its changes and preserve any lock needed to reproduce earlier results. Add `--offline` when the required index and packages are cached. Do not delete the lock or run a general dependency update just to bypass a locked-validation error. A fresh lock may require registry access; preparing it constructs no LLM provider and executes no example application. Tests and mocked evals are separate from live-provider examples.

## Evaluation Examples

Evaluation suites run an agent against declarative scenarios and write reports for CI, debugging, and release checks. Suites are organized by run mode first, then by the YAML example category.

```text
eval/
├── mocked/              # deterministic no-key suites for CI and regression checks
├── live/examples/       # intentional real-provider smoke checks for runnable examples
├── live/quality/        # intentional real-provider semantic or judge checks
└── replay/              # optional cassette/replay artifacts and notes
```

Use `eval/mocked/**/*.yaml` for default no-key checks. Do not glob all of `eval/**/*.yaml` for CI unless live provider calls are intentional.

### Mocked no-key suites

The mock suite tree covers these YAML categories: autonomy, basic, context, disambiguation, error-recovery, HITL, memory, observability, orchestration, persona, process, reasoning, relationships, runtime-optimization, session, skills, spawner, state-machine, and tools. The repository Coding Agent instead has a separate session regression. Each mock suite uses a mock LLM provider, requires no API keys, and runs deterministically. Suites verify structural runtime evidence such as tool calls, state transitions, context paths, orchestration metadata, observability counts, relationship scores, fact extraction, disambiguation status, and persona secret gating.

Run all mocked suites with the convenience helper:

```sh
sh examples/eval/mocked/run_mocked_evals.sh
sh examples/eval/mocked/run_mocked_evals.sh --category state-machine
sh examples/eval/mocked/run_mocked_evals.sh --list
```

Or run a single suite directly:

```sh
cargo run -p ai-agents-cli -- eval \
  --scenarios examples/eval/mocked/basic/simple_chat_mocked.yaml \
  --output target/eval/mocked/basic/simple_chat_mocked
```

### Live suites

Live suites under `eval/live/examples/` drive runnable YAML examples with a real provider and combine meaningful response checks with structural evidence for tools, skills, threshold-aware disambiguation, cross-runtime fact persistence, multi-actor isolation, public plan-and-execute outcomes, exact state lifecycle behavior, observability, recovery, context injection, and input/output processing. External dependencies remain read-only, fixture-backed, no-socket, or dry-run-only. These suites require provider credentials, may incur cost, and are intended for intentional release smoke checks rather than default no-key CI.

Semantic or judge-based live checks live under `eval/live/quality/` so they do not mix with example smoke checks. The live example helper intentionally excludes that quality directory. Structural tool-execution suites use explicit required tool choice and `executed: true` evidence; automatic tool discovery remains provider/model quality evidence.

See `eval/live/README.md` for the full registry, risk tags, status vocabulary, category helper, and run commands.

```sh
# Parse-check one live category without provider calls.
sh examples/eval/live/run_live_example_evals.sh --dry-config-check --category context

# Run one category intentionally with a real provider.
sh examples/eval/live/run_live_example_evals.sh --yes-live --category process

# Run one suite directly.
cargo run -p ai-agents-cli -- eval \
  --scenarios examples/eval/live/examples/tools/code_search_live.yaml \
  --output target/eval/live/examples/tools/code_search \
  --real-llm

# Live provider quality example. Requires an API key and may incur provider cost.
cargo run -p ai-agents-cli -- eval \
  --agent examples/yaml/basic/simple_chat.yaml \
  --scenarios examples/eval/live/quality/basic/simple_chat_semantic_judge_live.yaml \
  --output target/eval/live/quality/basic/simple_chat_semantic_judge \
  --real-llm
```

## YAML Examples

Run YAML examples with:

```sh
cargo run -p ai-agents-cli -- run <path-to-yaml>
```

Some YAML files include optional `metadata.cli` fields such as welcome text, hints, and display preferences. These only affect CLI presentation.

### `yaml/basic/`

Minimal getting-started examples.

| File | Description |
|------|-------------|
| `simple_chat.yaml` | Smallest YAML-first chat agent with explicit `tools: []` |
| `simple_chat_stream.yaml` | Minimal streaming chat example |
| `simple_tools.yaml` | Minimal built-in tools example |
| `openai_compatible.yaml` | Connect to any OpenAI-compatible server such as LM Studio, vLLM, TGI, LocalAI, or Ollama `/v1` |
| `ollama_chat.yaml` | Local Ollama chat with explicit context window and keep-alive settings |

Examples:

```sh
cargo run -p ai-agents-cli -- run examples/yaml/basic/simple_chat.yaml
cargo run -p ai-agents-cli -- run examples/yaml/basic/simple_chat_stream.yaml
cargo run -p ai-agents-cli -- run examples/yaml/basic/simple_tools.yaml
cargo run -p ai-agents-cli -- run examples/yaml/basic/openai_compatible.yaml
cargo run -p ai-agents-cli -- run examples/yaml/basic/ollama_chat.yaml
```

### `yaml/skills/`

Skill examples - from a single inline skill to multi-step tool pipelines.

| File | Description |
|------|-------------|
| `skill_inline_only.yaml` | Single inline skill with LLM-based trigger routing |
| `skill_external_only.yaml` | Loads a skill from a separate file for cross-agent reusability |
| `skill_with_tools.yaml` | Skills that chain multiple tool calls and LLM prompts in a single pipeline |
| `skill_agent.yaml` | Combined: inline skills, external skill files, and tool-using skills together |
| `skills/math_helper.skill.yaml` | External math skill (used by `skill_external_only` and `skill_agent`) |
| `skills/weather_clothes.skill.yaml` | External weather/clothing skill (used by `skill_agent`) |

Note: The skill router (LLM) compares user input against each skill's `trigger` description and selects the best match.
Skills that reference tools (e.g., `calculator`) must list those tools in the agent's `tools:` section.

Examples:

```sh
cargo run -p ai-agents-cli -- run examples/yaml/skills/skill_inline_only.yaml
cargo run -p ai-agents-cli -- run examples/yaml/skills/skill_external_only.yaml
cargo run -p ai-agents-cli -- run examples/yaml/skills/skill_with_tools.yaml
cargo run -p ai-agents-cli -- run examples/yaml/skills/skill_agent.yaml
```

### `yaml/state-machine/`

Declarative state machine examples - from minimal transitions to production-grade multi-branch routing.

| File | Description |
|------|-------------|
| `two_state_greeting.yaml` | Minimal: 2 states, 1 transition each |
| `guard_transitions.yaml` | Context-based guard transitions (deterministic, no LLM call) |
| `nested_states.yaml` | Hierarchical sub-states with `^` escape and turn timeout |
| `state_with_tools.yaml` | Top-level maximum tool grants with per-state narrowing |
| `state_lifecycle.yaml` | `on_enter` / `on_exit` / `on_reenter` actions in a draft-review workflow, plus a secondary retry path with cooldown |
| `support_state_machine.yaml` | Full customer support workflow with hierarchical technical support, global escalation, and fallback clarification |

Examples:

```sh
cargo run -p ai-agents-cli -- run examples/yaml/state-machine/two_state_greeting.yaml
cargo run -p ai-agents-cli -- run examples/yaml/state-machine/guard_transitions.yaml
cargo run -p ai-agents-cli -- run examples/yaml/state-machine/nested_states.yaml
cargo run -p ai-agents-cli -- run examples/yaml/state-machine/state_with_tools.yaml
cargo run -p ai-agents-cli -- run examples/yaml/state-machine/state_lifecycle.yaml
cargo run -p ai-agents-cli -- run examples/yaml/state-machine/support_state_machine.yaml
```

### `yaml/tools/`

Progressive tool usage examples - from basic tool calls to multi-tool composition.

Top-level `tools:` is an explicit ordinary-tool grant. Omitted or empty top-level `tools:` means no ordinary LLM-callable tools. Explicit feature flags such as orchestration tools and persona evolution can also grant their generated tools. State-level `tools` can narrow the effective grant but cannot expose tools that were not granted.

| File | Description |
|------|-------------|
| `basic_tools.yaml` | Calculator and DateTime - LLM auto-selects the right tool |
| `workspace_research.yaml` | Read-only workspace discovery with `glob`, `grep`, `file_list`, `file_read`, `file_info`, and `todo` |
| `code_search.yaml` | Read-only docs and code search with `glob`, `grep`, `file_list`, `file_read`, and `file_info` |
| `repo_review.yaml` | Read-only repository inspection with `git_status`, `git_diff`, and optional `file_read` follow-up |
| `file_write_sandbox.yaml` | Create or overwrite a sandboxed file with `file_write`, dry-run review, and explicit write policy |
| `file_edit_review.yaml` | Exact file replacement with `file_edit`, read-before-write policy, dry-run review, and HITL-ready apply |
| `patch_review.yaml` | Unified diff validation with `patch`, bounded file and line caps, and HITL-ready apply |
| `command_validation.yaml` | Exact allowlisted validation commands with `command`, bounded output, and explicit working directories |
| `interactive_choice.yaml` | Structured user follow-up questions through `ask_user` in plain REPL or TUI modal form |
| `todo_workflow.yaml` | Session-local planning and progress tracking with the `todo` tool |
| `sleep_wait.yaml` | Short policy-bounded waits with the `sleep` tool and no shell access |
| `diagnostics_review.yaml` | Host-provided diagnostics review; returns unavailable when no diagnostics provider is installed |
| `web_fetch_research.yaml` | Bounded public web fetch with redirect checks, DNS/IP safety, and optional extraction prompt |
| `text_and_json.yaml` | Unicode-aware text processing and structured JSON operations |
| `file_and_template.yaml` | Legacy file I/O plus Jinja2 template rendering |
| `copy_review.yaml` | Copy a file or directory with `copy_path`, dry-run review, and explicit write policy |
| `move_review.yaml` | Move or rename a file or directory with `move_path`, dry-run review, and source/destination policy |
| `delete_review.yaml` | Delete a file or directory with `delete_path`, recursive-delete gating, dry-run review, and explicit write policy |
| `web_search_research.yaml` | Host-provided web search with an unavailable result when no provider is installed; separately grants `web_fetch` for known-URL retrieval |
| `math_and_random.yaml` | Statistical math and random value generation with required tool selection |
| `multi_tool_agent.yaml` | Require at least one tool and run up to three safe calls concurrently; the model decides how many to request |
| `http_tool.yaml` | Raw HTTP API client tool for external API calls (makes real network requests) |
| `mcp_agent.yaml` | MCP-backed filesystem tool with views - one MCP server scoped into `fs_read` and `fs_write` view tools for per-state least-privilege access |

Note: The `system_prompt` in these examples intentionally does NOT list tool names or descriptions.
The framework auto-injects tool information (names, descriptions, argument schemas) into the prompt at runtime.
The system prompt focuses on behavioral guidance only.
Security, HITL, recovery, and eval use canonical tool IDs after display names or aliases are resolved.

Examples:

```sh
cargo run -p ai-agents-cli -- run examples/yaml/tools/basic_tools.yaml
cargo run -p ai-agents-cli -- run examples/yaml/tools/workspace_research.yaml
cargo run -p ai-agents-cli -- run examples/yaml/tools/code_search.yaml
cargo run -p ai-agents-cli -- run examples/yaml/tools/repo_review.yaml
cargo run -p ai-agents-cli -- run examples/yaml/tools/file_write_sandbox.yaml
cargo run -p ai-agents-cli -- run examples/yaml/tools/file_edit_review.yaml
cargo run -p ai-agents-cli -- run examples/yaml/tools/patch_review.yaml
cargo run -p ai-agents-cli -- run examples/yaml/tools/command_validation.yaml
cargo run -p ai-agents-cli -- run examples/yaml/tools/interactive_choice.yaml
cargo run -p ai-agents-cli -- run examples/yaml/tools/todo_workflow.yaml
cargo run -p ai-agents-cli -- run examples/yaml/tools/sleep_wait.yaml
cargo run -p ai-agents-cli -- run examples/yaml/tools/diagnostics_review.yaml
cargo run -p ai-agents-cli -- run examples/yaml/tools/web_fetch_research.yaml
cargo run -p ai-agents-cli -- run examples/yaml/tools/text_and_json.yaml
cargo run -p ai-agents-cli -- run examples/yaml/tools/file_and_template.yaml
cargo run -p ai-agents-cli -- run examples/yaml/tools/copy_review.yaml
cargo run -p ai-agents-cli -- run examples/yaml/tools/move_review.yaml
cargo run -p ai-agents-cli -- run examples/yaml/tools/delete_review.yaml
cargo run -p ai-agents-cli -- run examples/yaml/tools/web_search_research.yaml
cargo run -p ai-agents-cli -- run examples/yaml/tools/math_and_random.yaml
cargo run -p ai-agents-cli -- run examples/yaml/tools/multi_tool_agent.yaml
cargo run -p ai-agents-cli -- run examples/yaml/tools/http_tool.yaml
cargo run -p ai-agents-cli -- run examples/yaml/tools/mcp_agent.yaml
```

In 1.3, independent calls from a single response can reuse a free slot. To see this with a deterministic three-call batch and a limit of two, run `cargo test -p ai-agents-runtime --locked --test parallel_tools parallel_tools_body_order` from the repository root. This uses a mock provider and checks actual tool entry and ordered follow-up results without an API key. Running the live example alone does not guarantee a multi-call response.

### `yaml/process/`

Declarative input/output processing pipeline - preprocessing before the LLM, post-processing after.

| File | Description |
|------|-------------|
| `input_normalize.yaml` | Simplest pipeline - whitespace cleanup and length validation (no LLM cost) |
| `detect_language.yaml` | LLM-based language and sentiment detection stored in context |
| `extract_and_validate.yaml` | Structured entity extraction with typed schema and validation rules |
| `output_sanitize.yaml` | Output PII masking, quality validation, and response formatting |

Note: Input stages run before the LLM; output stages run after. LLM-based stages use the router (fast/cheap) model.
Output processing only works in blocking mode - with `--stream`, tokens are printed before output stages run.

Examples:

```sh
cargo run -p ai-agents-cli -- run examples/yaml/process/input_normalize.yaml
cargo run -p ai-agents-cli -- run examples/yaml/process/detect_language.yaml
cargo run -p ai-agents-cli -- run examples/yaml/process/extract_and_validate.yaml
cargo run -p ai-agents-cli -- run examples/yaml/process/output_sanitize.yaml
```

### `yaml/context/`

Dynamic context injection examples - from runtime values to environment variables and state integration.

| File | Description |
|------|-------------|
| `runtime_context.yaml` | Inject user data at runtime - system prompt adapts via `{{ context.user.* }}` |
| `builtin_context.yaml` | Built-in sources (datetime, session, agent info) with auto-refresh |
| `env_context.yaml` | Environment variable injection - config and secrets without hardcoding |
| `template_context.yaml` | Jinja2 conditionals, defaults, and filters for tier-based behavior |
| `context_with_state.yaml` | Context + state machine - personalized multi-step support flow |

Note: The CLI supports runtime context at startup with `--context key=value` and `--context-file path.json`.
Most `runtime` context sources in these examples still include `default:` blocks so they work out of the box.
In a Rust host, use `agent.set_context("user", json!({...}))` to override defaults.
For a full Rust context injection example, see `rust/context/` below.

Examples:

```sh
cargo run -p ai-agents-cli -- run examples/yaml/context/runtime_context.yaml
cargo run -p ai-agents-cli -- run examples/yaml/context/builtin_context.yaml
cargo run -p ai-agents-cli -- run examples/yaml/context/env_context.yaml
cargo run -p ai-agents-cli -- run examples/yaml/context/template_context.yaml
cargo run -p ai-agents-cli -- run examples/yaml/context/context_with_state.yaml
```

### `yaml/memory/`

Progressive memory examples - from simplest to production-grade.

| File | Description |
|------|-------------|
| `memory_basic.yaml` | Simplest memory - in-memory storage with a message limit |
| `memory_compacting.yaml` | Compacting memory with automatic LLM-based summarization |
| `memory_budget.yaml` | Token budgeting - per-component allocation controlling prompt size |
| `memory_agent.yaml` | Full production config combining compacting, budgeting, and hooks |

Examples:

```sh
cargo run -p ai-agents-cli -- run examples/yaml/memory/memory_basic.yaml
cargo run -p ai-agents-cli -- run examples/yaml/memory/memory_compacting.yaml
cargo run -p ai-agents-cli -- run examples/yaml/memory/memory_budget.yaml
cargo run -p ai-agents-cli -- run examples/yaml/memory/memory_agent.yaml
```

For session persistence (save/restore across restarts), see `rust/storage/` below.

### `yaml/error-recovery/`

Production-essential error recovery - from automatic retries to LLM failover and context overflow handling.

| File | Description |
|------|-------------|
| `basic_retry.yaml` | Automatic retry with exponential backoff on transient errors |
| `llm_fallback.yaml` | Fall back to a different LLM when the primary fails |
| `context_overflow.yaml` | Summarize or truncate when the conversation exceeds the context window |

Note: Error recovery is transparent and works behind the scenes.
Set `RUST_LOG=ai_agents_recovery=warn` to see retry attempts and fallback activations, or `RUST_LOG=debug` for context overflow and summarization details.
`context_overflow.yaml` uses a deliberately low token limit (2048) so accumulated admissible messages trigger recovery. Its mocked suite checks actual summarization and intact recent messages, plus refusal before provider dispatch when a first input cannot fit. Summarization is not a guarantee that every input fits; `max_summary_tokens` requests a summary length while the final assembled context limit remains enforced.

Examples:

```sh
cargo run -p ai-agents-cli -- run examples/yaml/error-recovery/basic_retry.yaml
cargo run -p ai-agents-cli -- run examples/yaml/error-recovery/llm_fallback.yaml
cargo run -p ai-agents-cli -- run examples/yaml/error-recovery/context_overflow.yaml
```

### `yaml/observability/`

Observability and tracing examples - latency, token usage, cost estimates, privacy-safe reports, and metric breakdowns.

| File | Description |
|------|-------------|
| `basic_metrics.yaml` | Safe default metrics with JSON report export and no raw prompt or response retention |
| `cost_by_model.yaml` | Router/main model split with cost grouped by model and purpose |
| `pricing_file.yaml` | Load shared model prices from `pricing.yaml`, with inline override behavior |
| `language_breakdown.yaml` | Process pipeline language detection with metrics grouped by detected language |
| `tools_and_skills_metrics.yaml` | Skill routing, skill prompt, and tool-call telemetry in one run |
| `orchestration_metrics.yaml` | Parent and delegated child agent traces in a multi-agent support flow |

For `pricing_file.yaml`, compare `provider_usage.total.priced` with `provider_usage.total.calls` in `target/observability/pricing_file/report.json`. A partial estimate is not a bill.

Note: Observability is disabled by default. These examples write reports under `target/observability/` after each turn. Raw prompts, responses, tool args, and tool outputs stay off unless a `privacy.include_*` field explicitly enables them.

Examples:

```sh
cargo run -p ai-agents-cli -- run examples/yaml/observability/basic_metrics.yaml --plain
cargo run -p ai-agents-cli -- run examples/yaml/observability/cost_by_model.yaml --plain
cargo run -p ai-agents-cli -- run examples/yaml/observability/pricing_file.yaml --plain
cargo run -p ai-agents-cli -- run examples/yaml/observability/language_breakdown.yaml --plain
cargo run -p ai-agents-cli -- run examples/yaml/observability/tools_and_skills_metrics.yaml --plain
cargo run -p ai-agents-cli -- run examples/yaml/observability/orchestration_metrics.yaml --plain
```

### `yaml/runtime-optimization/`

Runtime latency optimization examples - safe opt-in routing, speculative branch execution, and post-turn maintenance policies.

| File | Description |
|------|-------------|
| `pre_response_transition.yaml` | Pre-response deterministic state transition that skips a stale old-state LLM response when a guard already proves the next state |
| `pre_response_transition_disabled.yaml` | Baseline post-response guard transition for comparing optimized and default routing |
| `pre_response_extractor.yaml` | Pre-response extractor routing with staged context writes that commit only after the route wins |
| `parallel_transition.yaml` | Speculative main draft plus response-independent transition decision with losing branch discard |
| `speculative_skill_routing.yaml` | Speculative skill selection that executes skill steps only after the skill branch wins |
| `speculative_reasoning_auto.yaml` | Speculative auto reasoning that commits a plain draft when the judge selects no reasoning |
| `buffered_streaming.yaml` | Streaming-safe parallel transition routing that hides stale branch output until routing is resolved |
| `losing_tool_draft.yaml` | Speculative transition winner that proves parsed tool calls in a losing draft remain inert |
| `post_turn_maintenance.yaml` | Background facts and relationship maintenance with same-actor freshness for the next turn |
| `orchestration_vote_order.yaml` | Bounded parallel vote extraction that keeps declaration-order tie-breaking stable |

Note: Runtime optimization is disabled by default. Pre-response transitions must be explicitly marked with `timing: pre_response` and only work for response-independent routes such as guards or resolved intents. Speculative branches require a positive `max_speculative_llm_calls_per_turn` and can increase token use because losing branches are still observed and discarded. The speculative examples enable branch observability reports under `target/observability/` so committed, discarded, failed, and cancelled outcomes are inspectable. Background actor memory is eventually consistent unless the relevant task policy waits for the same actor or all turns.

Examples:

```sh
cargo run -p ai-agents-cli -- run examples/yaml/runtime-optimization/pre_response_transition.yaml --context request.topic=billing --plain
cargo run -p ai-agents-cli -- run examples/yaml/runtime-optimization/pre_response_transition_disabled.yaml --context request.topic=billing --plain
cargo run -p ai-agents-cli -- run examples/yaml/runtime-optimization/pre_response_extractor.yaml --plain
cargo run -p ai-agents-cli -- run examples/yaml/runtime-optimization/parallel_transition.yaml --plain
cargo run -p ai-agents-cli -- run examples/yaml/runtime-optimization/speculative_skill_routing.yaml --plain
cargo run -p ai-agents-cli -- run examples/yaml/runtime-optimization/speculative_reasoning_auto.yaml --plain
cargo run -p ai-agents-cli -- run examples/yaml/runtime-optimization/buffered_streaming.yaml --stream --plain
cargo run -p ai-agents-cli -- run examples/yaml/runtime-optimization/losing_tool_draft.yaml --plain
cargo run -p ai-agents-cli -- run examples/yaml/runtime-optimization/post_turn_maintenance.yaml --actor user_1 --plain
cargo run -p ai-agents-cli -- run examples/yaml/runtime-optimization/orchestration_vote_order.yaml --plain
```

### `yaml/hitl/`

Declarative human-in-the-loop approval - from a single tool requiring sign-off to localized multi-language approval messages.

| File | Description |
|------|-------------|
| `hitl_basic.yaml` | Every HTTP call requires y/N approval before execution |
| `hitl_conditions.yaml` | GET proceeds freely; POST/PUT/DELETE/PATCH requires approval |
| `hitl_multilingual.yaml` | Context-driven localized approval messages -- process pipeline detects user language, HITL picks the matching translation (en/ko/ja) |

Note: The CLI prompts interactively in the terminal. Use `metadata.cli.hitl.style: auto_approve` to bypass prompts in demos, or `auto_reject` to test rejection paths without user input.
For a custom approval handler (Slack, webhook, email), see `rust/custom-hitl/` below.

Examples:

```sh
cargo run -p ai-agents-cli -- run examples/yaml/hitl/hitl_basic.yaml
cargo run -p ai-agents-cli -- run examples/yaml/hitl/hitl_conditions.yaml
cargo run -p ai-agents-cli -- run examples/yaml/hitl/hitl_multilingual.yaml
```

### `yaml/reasoning/`

`hierarchical_routing.yaml` demonstrates independent state/skill roles, reasoning group defaults, and an explicit process-stage alias override. It uses the 1.1 routing contract; `eval/mocked/reasoning/hierarchical_routing_mocked.yaml` verifies its deterministic state and context outcomes without credentials.

Progressive reasoning and reflection examples - from single-mode isolation to per-state overrides.

| File | Description |
|------|-------------|
| `reasoning_cot.yaml` | Chain-of-thought with tagged output and visible step-by-step thinking |
| `hierarchical_routing.yaml` | Hierarchical auxiliary aliases with state/skill roles, reasoning defaults, and a local process override |
| `reasoning_plan.yaml` | Plan-and-execute with planner LLM, tool filtering, and plan-level reflection (replan on failure) |
| `reasoning_reflection.yaml` | Self-evaluation with domain-specific criteria, confidence threshold, and retry loop |
| `reasoning_with_state.yaml` | Per-state reasoning overrides - full replacement semantics (not merge) |

Examples:

```sh
cargo run -p ai-agents-cli -- run examples/yaml/reasoning/reasoning_cot.yaml
cargo run -p ai-agents-cli -- run examples/yaml/reasoning/reasoning_plan.yaml
cargo run -p ai-agents-cli -- run examples/yaml/reasoning/reasoning_reflection.yaml
cargo run -p ai-agents-cli -- run examples/yaml/reasoning/reasoning_with_state.yaml
```

### `yaml/disambiguation/`

LLM-based intent disambiguation and clarification - the agent asks before acting on vague input. No regex, works in any language.

| File | Description |
|------|-------------|
| `disambiguation_basic.yaml` | Enable disambiguation in 4 lines, clarification flow, social skip |
| `disambiguation_with_state.yaml` | State machine + `intent:` labels for deterministic routing after disambiguation |
| `disambiguation_multilingual.yaml` | Multi-language detection + skill-level overrides with `clarification_templates` |
| `disambiguation_agent.yaml` | Full config with all aspects, context-aware detection, and all skip rules |

Examples:

```sh
cargo run -p ai-agents-cli -- run examples/yaml/disambiguation/disambiguation_basic.yaml
cargo run -p ai-agents-cli -- run examples/yaml/disambiguation/disambiguation_with_state.yaml
cargo run -p ai-agents-cli -- run examples/yaml/disambiguation/disambiguation_multilingual.yaml
cargo run -p ai-agents-cli -- run examples/yaml/disambiguation/disambiguation_agent.yaml
```

### `yaml/spawner/`

Dynamic agent spawning - create, message, list, and remove agents at runtime from a parent agent.

| File | Description |
|------|-------------|
| `game_master.yaml` | Game master that spawns NPC agents on demand using four management tools (`spawn_agent`, `send_agent_message`, `list_agents`, `remove_agent`) with shared LLMs, named templates, and auto-naming |
| `team_manager.yaml` | Team manager that spawns specialist agents (researcher, writer) with shared SQLite storage, tool allowlist, and multi-template LLM selection |

Note: Spawner management tools are registered by `AgentBuilder::auto_configure_spawner()` and granted when `spawner.management_tools` is enabled.

Examples:

```sh
cargo run -p ai-agents-cli -- run examples/yaml/spawner/game_master.yaml
cargo run -p ai-agents-cli -- run examples/yaml/spawner/team_manager.yaml
```

### `yaml/persona/`

Agent persona - structured identity, personality traits, evolution, and context-conditional secrets.

| File | Description |
|------|-------------|
| `persona_basic.yaml` | Minimal persona with identity (name, role, affiliation), personality traits, speaking style, goals, and hidden goals that coexist with `system_prompt` |
| `persona_evolution.yaml` | Evolvable persona where `traits.personality`, `traits.speaking_style`, and `goals.primary` can be mutated at runtime via Rust API or the auto-registered and granted `persona_evolve` tool |
| `persona_secrets.yaml` | Persona with context-conditional secrets revealed only when `ContextManager` values satisfy typed conditions (`gte`, `eq`, `all`, `any`) - includes runtime context defaults for CLI testing |

Note: Persona is prepended to the system prompt automatically. It survives `prompt_mode: replace` in state machines. The `persona_evolve` tool is registered and granted only when `evolution.allow_llm_evolve: true`. Secrets with no `reveal_conditions` never auto-reveal (API-only access).

Examples:

```sh
cargo run -p ai-agents-cli -- run examples/yaml/persona/persona_basic.yaml
cargo run -p ai-agents-cli -- run examples/yaml/persona/persona_evolution.yaml
cargo run -p ai-agents-cli -- run examples/yaml/persona/persona_secrets.yaml
```

### `yaml/relationships/`

Actor-scoped relationship memory - agents track trust, sentiment, familiarity, rapport, and notable relationship events for each actor across sessions.

| File | Description |
|------|-------------|
| `support_relationship.yaml` | General-purpose support agent that adapts to returning actors using persisted trust, sentiment, familiarity, and rapport |
| `two_sided_relationship.yaml` | Two-sided relationship model showing `agent_to_actor`, `perceived_actor_to_agent`, and derived `mutual` scores |
| `persona_trust_secret.yaml` | Persona secret reveal pattern where `relationships.current_actor.trust` controls whether confidential information enters the prompt |

Note: Relationship memory is separate from facts. Facts capture what the agent knows about an actor. Relationships capture how the agent relates to that actor. Relationship values are injected into context at `relationships.current_actor.*` and can be used by persona secrets, state guards, tools, and prompt templates.

Examples:

```sh
cargo run -p ai-agents-cli -- run examples/yaml/relationships/support_relationship.yaml --actor customer_42
cargo run -p ai-agents-cli -- run examples/yaml/relationships/two_sided_relationship.yaml --actor customer_42
cargo run -p ai-agents-cli -- run examples/yaml/relationships/persona_trust_secret.yaml --actor visitor_1
```

### `yaml/session/`

Choose what to keep across sessions: actor facts, conversation metadata or explicitly saved images. A saved image is not a grant to send it to a model.

| File | Description |
|------|-------------|
| `pictures.yaml` | Save selected PNG or JPEG originals in SQLite and explicitly reuse one after restart. |
| `facts_basic.yaml` | Minimal facts extraction setup. Shows `memory.facts` categories, `auto_extract`, `dedup`, and `{{ actor_facts }}` template injection. Run twice with the same `--actor` to verify facts survive the session. |
| `cross_session.yaml` | Full cross-session memory with `actor_memory` + `facts` + `session` blocks. Demonstrates `injection.mode`, `privacy`, token budget allocation for facts, and session TTL. Run twice with `--actor customer_42` to see prior facts loaded on the second session. |
| `multi_actor.yaml` | NPC guard that tracks facts about each player independently using `identification.method: from_context`. Custom categories (suspicion, favor, contraband) show how to extend the built-in category set for domain-specific extraction. |

**Compare pictures and reuse one (1.3).** Copy `examples/yaml/session/pictures.yaml` and two non-sensitive PNGs named `before.png` and `after.png` into a new private folder. Use an interactive terminal in that folder. The example creates `review.db` locally. It uses OpenAI Responses; approved originals and metadata leave your machine and calls can incur charges. Set `OPENAI_API_KEY` only for live use.

```sh
ai-agents-cli validate pictures.yaml --explain-llms
ai-agents-cli run pictures.yaml --plain
```

Enter `/attach before.png`, `/attach after.png`, then `/compose Before: @image:1 After: @image:2 What changed?`. Review the destination before confirming with the displayed code. After the answer, enter `/save review` and explicitly confirm originals. Restart in the same folder, `/load review`, then `/images`. Within one hour of the first save, enter `/reuse 2` and ask a new question. Check that the prompt names just one image. Loading alone does not share it. The `examples/fixtures/provider-consumer/tests/image_storage.rs` consumer exercises binary persistence without a local path or a service SDK.

In the actor facts examples, automatic extraction uses the router LLM. The image comparison example does not enable fact extraction. SQLite is the only built-in backend that persists facts and generic session metadata. File and Redis are snapshot-only, and configurations requiring unsupported capabilities fail explicitly before execution. The `--actor` flag sets a startup actor. With `identification.method: from_context`, ordinary chat reads the dotted path unless the host supplies a turn-specific actor. Switching actors preserves the shared transcript. Use `/facts` or `/actor facts` in the REPL to inspect extracted facts. For ordinary SQLite sessions, `/cleanup` requires a trusted startup grant with `--allow-session-cleanup --actor ID`. Persistent image sessions use a separate partition; do not combine the grant with image storage.

Examples:

```sh
# Session 1: tell the agent something about yourself
cargo run -p ai-agents-cli -- run examples/yaml/session/facts_basic.yaml --actor user_1

# Session 2: the agent remembers without being told again
cargo run -p ai-agents-cli -- run examples/yaml/session/facts_basic.yaml --actor user_1

# Full cross-session memory demo (run twice with the same actor)
cargo run -p ai-agents-cli -- run examples/yaml/session/cross_session.yaml --actor customer_42

# NPC with context-based actor switching (player_1 and player_2 have separate fact stores)
cargo run -p ai-agents-cli -- run examples/yaml/session/multi_actor.yaml \
  --context player.id=player_1 --context player.name=Aldric
cargo run -p ai-agents-cli -- run examples/yaml/session/multi_actor.yaml \
  --context player.id=player_2 --context player.name=Serafine
```

### `yaml/orchestration/`

Multi-agent orchestration patterns using pre-spawned sub-agents. Router uses delegate states plus transitions; pipeline, concurrent, group chat, and handoff have dedicated state configuration.

| File | Description |
|------|-------------|
| `customer_support_router.yaml` | Router pattern - routing state delegates to billing or technical sub-agents via LLM-evaluated transitions |
| `content_pipeline.yaml` | Pipeline state - writer, reviewer, editor run sequentially in one state with per-stage input templates |
| `stock_analysis_concurrent.yaml` | Concurrent state - three analysts run in parallel, results aggregated via LLM synthesis |
| `code_review_group_chat.yaml` | Group chat state - architect, security, and performance reviewers discuss until consensus |
| `support_handoff.yaml` | Handoff state - LLM-directed agent-to-agent control transfer between general, technical, and billing |
| `team_coordinator.yaml` | Orchestration tools - coordinator LLM picks which tool and agents to use for each request (route, pipeline, concurrent, group discussion, handoff) |
| `agents/*.yaml` | Sub-agent stubs - general, billing, technical, writer, reviewer, editor, researcher, analyst, 3 analysts, architect, security reviewer, performance reviewer |

Note: Orchestration uses `spawner.auto_spawn` to create sub-agents at startup. Each sub-agent is a standalone YAML file in `agents/`. Delegate states forward messages to registry agents. Pipeline, concurrent, group chat, and handoff states run entirely within a single `chat()` call. The parent's transition evaluator watches orchestration responses to decide when to move on.

Examples:

```sh
cargo run -p ai-agents-cli -- run examples/yaml/orchestration/customer_support_router.yaml
cargo run -p ai-agents-cli -- run examples/yaml/orchestration/content_pipeline.yaml
cargo run -p ai-agents-cli -- run examples/yaml/orchestration/stock_analysis_concurrent.yaml
cargo run -p ai-agents-cli -- run examples/yaml/orchestration/code_review_group_chat.yaml
cargo run -p ai-agents-cli -- run examples/yaml/orchestration/support_handoff.yaml
cargo run -p ai-agents-cli -- run examples/yaml/orchestration/team_coordinator.yaml
```

### `yaml/autonomy/`

The 1.3 task profiles use the shared controller, not a coding-specific execution loop. The no-key suites provide their actual fixtures; normal application hosts must supply authorized providers/tools/domain bindings and any requested resource ceilings. A runnable example does not by itself configure safe restart for your application.

| File | Description |
|------|-------------|
| `research_corpus_task.yaml` | Actual synthetic document retrieval, exact fact/citation checks and a managed grounded-comparison judge; shared Rust application/eval host required |
| `research_task.yaml` | Named profile that compares recorded IDs and citations (no document retrieval), with a quality check and custom progress; Rust domain host required |
| `support_resolution.yaml` | Single ticket with a fixed choice, independent approval and a verified change; Rust domain host required |
| `artifact_generation.yaml` | Actual isolated file creation, repair and managed content validation with an explicit one-path host ceiling; Rust domain host required |
| `report_records.yaml` | Current task report write plus a separate stored shape check; Rust domain host required |
| `code_fix.yaml` | Actual isolated discovery/read/edit with fixture-backed command and diagnostics checks; no real shell execution in its mocked suite |
| `ops_remediation.yaml` | Required remediation/verification/review stages and actual escalation evidence; Rust domain host required |
| `world_state.yaml` | Host revision-bound world predicate, not response claims; Rust domain host required |
| `tool_free_analysis.yaml` | Iterative analysis with semantic judge feedback and one shared call allowance; no tools or todos |
| `skill_task.yaml` | Automatic selected-skill entry with one-time scripted preparation and retained continuation |
| `state_task.yaml` | State-scope exit with an explicit post-exit gate, without unrelated destination work |
| `approval_task.yaml` | Exact task approval/rejection; its mocked suite replaces approved HTTP output and opens no socket |
| `controlled_analysis.yaml` | Tool-free objective/limit revisions, explicit Continue, stop/cancel and bounded reviewed replanning |
| `restartable_analysis.yaml` | Configured SQLite restart with OS time evidence, a separately reviewed clarification and semantic validation; provider credentials required for execution |
| `unrelated_exit.yaml` | Negative state-scope control: movement into an unrelated destination is incomplete, not success |
| `independent_research.yaml` | Ordinary parent with two independent state-task questions serviced while its original future is pending |
| `agents/independent_a.yaml` | First independently hosted researcher; selected through actual session participation, not a label-derived runner |
| `agents/independent_b.yaml` | Second independently hosted researcher with a distinct inherited provider alias |
| `composed_research.yaml` | Concurrent child findings, one coordinating question, no completed-prefix replay and an exact shared four-call cap |
| `agents/source_a.yaml` | Ordinary research participant A; inherits the coordinating owner in the composed profile, not a separate task host |
| `agents/source_b.yaml` | Ordinary research participant B; inherits the coordinating owner in the composed profile, not a separate task host |

From the repository root:

```sh
sh examples/eval/mocked/run_mocked_evals.sh --category autonomy
cargo run --manifest-path examples/Cargo.toml -p example-custom-llm --bin task-domain-evals -- examples/eval/mocked/autonomy/research_mocked.yaml target/eval/research
```

`rust/custom-llm/src/task_domain.rs` is shared by the embedded `task-domain-host` and `task-domain-evals`; customize its real record integration and pure predicates without modifying the controller, core gates or eval helper. Its consumer acceptance is `cargo test --manifest-path examples/Cargo.toml -p example-custom-llm --test task_domain_acceptance`: recorded-source/citation rejection, pre-question state and cumulative usage, required operations stage order, protected budget refusal and actual offline application execution. These isolated records do not certify web-source authenticity, health recovery or live model quality. Follow `website/content/docs/task-autonomy.md` for configuration, typed delivery, evidence interpretation and your own host executable.

Configured restoration of the shared ticket/source/corpus integration is checked offline with `cargo test --manifest-path examples/Cargo.toml -p example-custom-llm --test task_domain_acceptance configured_public_consumer`. This uses the public configured host, real SQLite and fresh component instances; runtime/CLI tests separately cover independent OS processes and interrupted recovery. The `restartable_analysis.yaml` application uses normal provider credentials and is not a mocked-eval suite.


For intentional provider-backed checks, run `sh examples/eval/live/run_live_example_evals.sh --dry-config-check --category autonomy`, then explicitly choose `--yes-live`. Four suites cover tool-free analysis, synthetic corpus comparison, retained support confirmation and reviewed incident escalation. The domain executable reads `metadata.domain_eval_contract` from the recipe before execution, not from scenario IDs. Its in-memory checks and suite assertions must both pass; `acceptance.json` names the contract without exporting source text. Source-ID research remains a separate deterministic contract.

In the support demo, `ticket_source` records context. The host supplies the question and options through `ticket_choice`. Select `yes` to review `ticket_resolve`, `escalate` to review `ticket_escalate`, or `no` to leave the ticket open. A choice is not approval. Selecting `no` without a change leaves the resolution task incomplete. Rejecting a proposed change stops it with `approval_rejected`. The stop notice is not a ticket report, and an unverified draft is not delivered in its place. An unrelated answer, a missing choice or another task's selection cannot open the change review. Only an independently approved matching change can consume the open ticket. The service must check the target version and apply the change atomically. A report must have a matching write in the current task, not just a valid record left in the host.

To choose how a failed check is handled, set `premature_finish.rework` in the active profile. For example, `rework: {response: continue, evidence: ask_user, repair: ask_user}` lets the agent revise an incomplete report without rerunning its generation command. A missing check still needs evidence, and a new tool call still needs its normal authorization. See `examples/yaml/autonomy/research_corpus_task.yaml` for a policy that continues with missing reads but stops on unresolved input.

Use the default `research` profile for questions that change between turns. It checks the accuracy of submitted fields, not whether every requested field is present. The `catalog_report` profile requires a successful list before any read, every catalog entry and the fields `id`, `monthly_usd`, `events_per_minute` and `p95_ms` on each source. A missing field can be corrected without reading again. A read before the list cannot be undone. The full comparison suite (`examples/eval/live/examples/autonomy/research_corpus_task_live.yaml`) declares the same public requirements for an independent check. The two-source mock (`examples/eval/mocked/autonomy/research_corpus_mocked.yaml`) still uses `research`.

In the current corpus host, a managed model call checks references, budget source and comparison scope before the comparison judge sees the candidate. A catalog-wide conclusion requires fresh reads of every entry. A named comparison needs current reads of the requested services, not just the right number of reads. For example, reading Aster and Birch cannot establish a comparison of Birch and Cedar. An unrestricted sample needs at least two sources. The check may receive the preceding operator objective and current clarification; it does not receive an earlier answer as evidence. A missing reference can leave the task incomplete. Restate the budget in the new question when necessary, especially with `task_only`. A second task must read its own sources even if it refers to the first task.

For application use, run `cargo run --manifest-path examples/Cargo.toml -p example-custom-llm --bin task-domain-live -- --agent examples/yaml/autonomy/research_corpus_task.yaml --dry-config-check`. Replace the last flag with `--real-llm` to construct providers. Try `/task run --profile research Compare prices for a 40 USD budget.` Enter `/quit`, start the same application again and try `/task run --profile research Which services offer SMS, and what fees remain unknown?` Each task needs its own catalog reads. A model answering from previous conversation history alone cannot satisfy that check. Inspect the task status, not just the process exit code. Use `/task run --profile research OBJECTIVE`, `/task run OBJECTIVE` for operations/tool-free, or ordinary input for support. Provider/model settings come from YAML; the executable adds no turn, call, time or price ceiling and preserves omitted task iteration limits. The supplied OpenAI configurations require `OPENAI_API_KEY`. Output caps are 16,384 tokens for main and 8,192 for judge per request, not cumulative task budgets. Use the separate eval suites when a bounded evaluation is needed. It does not authenticate real sources, restore processes or operate a customer system.

The helper's fixed host marker selects that Rust application only where adapters/ceilings are required; it still uses the same `EvalRunner`. Top-level autonomy defaults/profile loading does not turn every ordinary input into a task. Explicit invocations start task profiles, while the state/skill examples declare automatic scoped entry. `{{ eval.workspace }}` in file/command profiles is a generated eval token: replace it with the application's authorized path outside the eval harness. Keep attempt-local file fixtures and command/HTTP/approval fixtures intact. Compile/build-only validation does not prove live model quality or production restart support.

### `yaml/code-agent/`

| File | Description |
|------|-------------|
| `repository.yaml` | Discuss and implement work in one repository session, with reviewed edits, isolated Cargo tests or explicitly trusted local commands |
| `repository-autonomous.yaml` | Development Linux CLI: opt into shared limits, read-only investigation, compaction, output lookup and final-change checks with explicit workspace targets |
| `agent.yaml` | Offline scripted code task using the included sample project |
| `workspace.yaml` | Host-bound task for explicitly selected files and a trusted external checker |
| `workspace-read-only.yaml` | Host-bound question over selected files without edit or checker authority |
| `workspace-root.yaml` | Host-bound task over a whole workspace root with protected checker inputs and a trusted external checker |

The standard CLI owns both repository recipes; the example binary also exposes a compatibility wrapper for `repository.yaml`. The other definitions below use the companion Rust host. They do not replace the separate command-and-diagnostics contract in `yaml/autonomy/code_fix.yaml`.

## Rust Examples

Rust examples are for embedding and extension scenarios.

### Place, change and cancel an order

Start the database-free demo HTTP API using `examples/rust/order-resolution/README.md`, then run `ai-agents-cli run examples/rust/order-resolution/agent.yaml` from the checkout root. Ask about current stock, place an order, change one item and cancel the same order. Each write has its own approval. The model does not choose the authenticated customer or decide whether a reservation succeeded.

### `rust/code-agent/`

#### Work in a repository

Open a trusted repository once. Ask the agent to compare two approaches, say “implement the second one”, then ask for the relevant tests or an update to the README. Each request uses the same conversation. The host shows the proposed edit or Cargo operands before execution. A request to save a design uses an ordinary file of your choosing.

Use the CLI on Linux with rustup, Python 3 and bubblewrap installed. From the framework checkout, build the CLI and try the example in a disposable repository:

```bash
export CARGO_TARGET_DIR="$PWD/target/repository-build"
cargo build --locked -p ai-agents-cli
export AI_AGENTS_CLI_BIN="$CARGO_TARGET_DIR/debug/ai-agents-cli"
agent="$PWD/examples/yaml/code-agent/repository.yaml"
report="$PWD/examples/rust/code-agent/repository/report.py"
trial=$(mktemp -d)
cp -R examples/rust/code-agent/repair-eval/fixture "$trial/project"
printf '# Range repair\n\nMerge half-open integer ranges.\n' > "$trial/project/README.md"
(cd "$trial/project" && "$AI_AGENTS_CLI_BIN" validate "$agent")
python3 examples/rust/code-agent/repository/test_session.py -v
```

With the CLI binary on your PATH, open your trusted repository and run `ai-agents-cli run /absolute/path/to/repository.yaml`. The CLI asks before sharing source and test output with the configured provider. For a recorded trial using the sample and `OPENAI_API_KEY`:

```bash
(cd "$trial/project" && "$AI_AGENTS_CLI_BIN" run "$agent" --results "$trial/results")
python3 "$report" "$trial/results" > "$trial/session.md"
```

Ask “Investigate the shrinking union and compare two fixes. Just discuss them first.” Select an approach in your own words, ask for the relevant tests, then ask for an update to the existing README. Each edit and test gets its own review. Use `--plain` for a line-based terminal session.

Open `$trial/session.md` for requests, answers, approvals, applied diffs and test output. `events.jsonl` contains the underlying observations. Keep these files private. Source, conversation, reviewed changes and test output may reach the configured provider. The completion judge uses that provider. The host checks whether the objective requires any missing effect. A requested edit needs a successful file mutation in this run and objective revision. A requested test needs a matching pass on the current source. Previews and a model’s claim of success cannot supply either receipt. Discussion can finish with no tool calls. The requirement check starts with the current objective alone. With `conversation_context: session`, a reference can use retained earlier choices and the confirmed final objective of the preceding task. Change just this field to `task_only` to start each task independently while keeping its own approval and tool turns. Both modes require fresh authority and receipts. At a completion-guidance question a proposed replacement is shown for explicit confirmation before it becomes the objective. The local report links the guidance, proposed objective and deadline, submitted decision, and runtime outcome by run and request ID. An acknowledged reply includes the resulting goal and its revision. An expired confirmation or a submission without an acknowledgement supplies no proof of a goal change. Reset or restore clears this live reference. If an effect assessment needed a prior exchange to interpret the objective, the relevance check requires that same evidence. An independently understandable request can omit optional dialogue to fit the checkpoint. The host checks the size of the accumulated validation journal before sending each observation. If the essential request and its receipt cannot fit, the default policy asks for guidance.

By default the host supports UTF-8 text edits and a read-only source projection for offline Cargo tests. Use a project whose dependencies are available in the projection, such as this dependency-free sample. Tests run in bubblewrap with the installed toolchain and a disposable target directory. Hidden entries, links and target directories are excluded from the test inputs. The example assumes a trusted local workspace and trustworthy tests. A named passing case and a complete command receipt attest to execution; their relevance to the request is judged separately. Asking for two passes requires two distinct successful calls for that target, not a repeated report of the first pass. In a copy of the YAML, change `premature_finish.action` from `ask_user` to `continue` to request rework after a failed completion check. Further edits and test execution still require approval.

For a trusted project that needs its own tools or dependencies, pass `--trusted-workspace /absolute/path/to/operator.yaml` to the CLI's `validate` and `run` commands. The operator file must be outside the workspace. Local processes run with your OS privileges after review. An empty policy permits proposals without pre-registering programs; register checks separately to verify named test output or fresh artifacts. Asking for two passes requires two distinct current executions, while a request just to report the exit code can be satisfied by accurately reporting a nonzero exit. See the [CLI policy example](https://ai-agents.rs/docs/cli/#trusted-local-commands-development-linux-cli). Omitting the flag keeps the restricted runner.

**Read-only discovery in a development checkout.** In a copy of the repository recipe, replace the top-level tool list with `[file_read, file_list, grep, glob]`. Run the CLI in the sample workspace without the local command flag and ask where `merge_ranges` is called. Check the matching paths and lines. For instructions and comparisons on explicitly selected files, see the [repository discovery walkthrough](https://ai-agents.rs/docs/cli/#repository-discovery).

#### Fixed-checker integrations

The `example-code-agent` package contains the Rust host and a small test target under `rust/code-agent/sample-project/`. `run-offline` loads `agent.yaml` and uses scripted model responses, but performs the actual `file_read`, `file_edit` and command validation through the shared runtime. It first checks that the sample fails, then checks the actual edit and a fresh acceptance. This verifies the execution path, not a live model's ability to solve code tasks.

On Linux or WSL, choose a new path under `/tmp` and use absolute paths to co-located trusted `cargo` and `rustc` binaries from the same toolchain. `rustup which cargo` and `rustup which rustc` show the paths; set `CARGO_BIN` and `RUSTC_BIN` to those values before the commands below.

```sh
cargo run --manifest-path examples/Cargo.toml -p example-code-agent --bin code-agent-setup --offline -- prepare /tmp/code-agent-sample
cargo run --manifest-path examples/Cargo.toml -p example-code-agent --bin code-agent-setup --offline -- check-config /tmp/code-agent-sample "$CARGO_BIN" "$RUSTC_BIN"
cargo run --manifest-path examples/Cargo.toml -p example-code-agent --bin code-agent-setup --offline -- run-offline /tmp/code-agent-sample "$CARGO_BIN" "$RUSTC_BIN"
```

Append `--rust-analyzer /absolute/path/to/rust-analyzer` to `run-offline` to require fresh native diagnostics for the edited file alongside the command checker. The caller supplies a trusted executable and exclusive use of the disposable sample.

`prepare` refuses to overwrite an existing path. `check-config` neither constructs a provider nor starts a task. `run-offline` requires the original failing sample and cannot be repeated on the already fixed workspace; prepare a new directory for another run.

For a manual evaluation of real model repairs, build `code-agent-setup` and run `python3 examples/rust/code-agent/repair-eval/campaign.py --dry-config-check BINARY NEW_OUTPUT` from the repository root. Use the built binary's path and a new private directory for each campaign. On Linux with bubblewrap and an installed rustup toolchain, `--verify-fixture` checks the independent behavioral tests without model credentials. After explicit spending and source-sharing approval, `--real-llm` runs three independent synthetic range repairs with the selected-file host. Review each proposed edit and fixed checker command individually. This separately priced benchmark deliberately pins the standard OpenAI GPT-5.4 mini snapshot with a USD 2 ceiling and 16 model attempts. Do not replace the ID alone: the endpoint, server token ceilings, pricing and budget reservation must be audited together. The campaign records every outcome in `results.json` and allocates at most USD 6. Use a standard-priced API project.

The sample verifier accepts only the original source or its exact reviewed reference correction. It checks the protected manifest, lockfile, instructions and test bytes, rejects extra entries and source changes during verification, and requires all five named tests. The verifier retains temporary evidence; timeout or a dropped process does not prove descendant cleanup.

For a read-only question about existing files, choose an absolute `WORKSPACE`, a relative primary `SOURCE` inside it, and a provider and model. The read-only declaration grants `file_read`, optionally grants bounded discovery, and installs neither an edit tool grant nor a checker. The host selects this configuration explicitly; the model's wording cannot grant edits. A nonempty answer is not proof of correctness.

```sh
cargo run --manifest-path examples/Cargo.toml -p example-code-agent --bin code-agent-setup --offline -- check-read-only "$WORKSPACE" "$SOURCE" openai gpt-6.1-terra
cargo run --manifest-path examples/Cargo.toml -p example-code-agent --bin code-agent-setup --offline -- run-read-only --share-source "$WORKSPACE" "$SOURCE" openai gpt-6.1-terra
```

`check-read-only` does not construct a provider, install a checker or start a task. `run-read-only` requires explicit source-sharing consent and opens the same task-only foreground controls. Repeat `--file RELATIVE_PATH`, optionally select one workspace-relative instruction file or opt into `--auto-instructions`, and opt into `--allow-discovery` or `--max-output-tokens N` as needed. The selected content, objective, instructions and any discovery results may be sent to the provider and incur costs. An edit requires starting a separately authorized edit configuration; changing a prompt does not grant it.

For edits to explicitly selected files in an existing workspace, the host instead loads `workspace.yaml` and a selected provider. Choose an absolute `WORKSPACE`, a relative primary `SOURCE` inside it, and an absolute executable `CHECKER` outside it. Repeat `--file RELATIVE_PATH` to add existing regular files to the read/edit scope, or `--new-file RELATIVE_PATH` to authorize creation of an absent file under an existing directory. New-file ownership is supported on Unix; the host refuses an existing entry or symlinked parent and requires an actual host-owned creation before the path can be read or edited. A created file requires a successful `file_read` before each edit, and all mutations still require approval. This is an exact selected-path grant, not general workspace creation. Optionally append a workspace-relative instruction file for the existing initial snapshot, or use `--auto-instructions` instead. Paths containing whitespace or shell metacharacters are not supported by either workspace configuration.

`--auto-instructions` separately authorizes reading and sharing `AGENTS.md` from the canonical workspace root and ancestor directories of selected existing or new paths. It does not recursively walk unrelated directories or widen file tool grants. Each supported new work request prepares a bounded snapshot, so changes and deletions are reflected; a failed read, invalid UTF-8, symlink or exceeded limit stops the request rather than silently reusing stale instructions. A capacity-paused request retains its already prepared snapshot. The root and instruction contents may be sensitive; review the selection before using `--share-source`. The caller must prevent concurrent untrusted path replacement; this is not a sandbox or an atomic external filesystem snapshot. Automatic mode and an explicit instruction file are mutually exclusive.

```sh
cargo run --manifest-path examples/Cargo.toml -p example-code-agent --bin code-agent-setup --offline -- check-workspace "$WORKSPACE" "$SOURCE" "$CHECKER" openai gpt-6.1-terra
cargo run --manifest-path examples/Cargo.toml -p example-code-agent --bin code-agent-setup --offline -- run-workspace --trust-checker --share-source "$WORKSPACE" "$SOURCE" "$CHECKER" openai gpt-6.1-terra
```

`check-workspace` validates configuration without constructing a provider or executing the checker. Append `--max-output-tokens N` to choose a positive output limit supported by the selected model, and `--checker-timeout-ms N` to choose a positive checker attempt timeout; omitted settings use the provider output default and a 30000 ms checker timeout. The host binds a supplied checker timeout into the check, tool policy and fixed approval request, while other applicable task or tool limits can still shorten execution. `check-workspace` displays the effective configured values without running the checker. `--allow-discovery` additionally grants bounded `file_list`, `glob` and `grep` access under the workspace root. This can send file names and search matches outside the selected edit files, including sensitive content, to the provider; omit it unless that broader disclosure is authorized.

The live command requires both explicit flags, constructs the selected provider, and opens an interactive session; start work with `/task run <objective>`. Selected sources, the instruction snapshot, objective, opt-in discovery results and eligible checker output may be sent to the provider and may incur costs. Provider credentials must be supplied through its usual environment, not stored in the YAML, source or checker. This host does not configure a custom provider base URL, so `openai-compatible` is rejected rather than silently using an unintended endpoint.

After an approved checker actually executes and fails, the profile can send a bounded tail of that untrusted output to the selected provider for up to three forced continuations. Each feedback-bearing model request is one-shot and is not forwarded to provider retries or fallback. Rejected, unavailable, stale or changed checks and exhausted feedback retries request guidance or stop rather than automatically retrying. Some admission failures, such as a checker changed while awaiting approval, return an error and require the host to inspect and cancel or reconcile the retained task. A subsequent edit and a fresh checker invocation still require approval. This profile omits cumulative task count/time budgets; host ceilings and separate context, output, per-command and checkpoint limits still apply.

The model can directly read and request edits only for explicitly selected files; optional discovery is the separate broader read-only grant above. Every edit, creation and fixed host-only checker invocation require human approval; a modified approval still passes current policy and binding checks. Each explicit task captures a bounded local Git-status baseline and selected-file observations before starting, then reports observed changes, actual mutation receipts and command exit counts. Up to 32 existing status entries and 128 selected paths are displayed with bounded names; their local paths may be sensitive. Baseline contents are not sent to the provider. Git status is limited to 1 MiB and excludes submodules; at most 128 selected files of at most 1 MiB each are compared, and a total observation timeout or unavailable Git is reported rather than treated as clean. Status codes do not prove identical index contents, and these observations cannot conclusively separate all user, checker and agent changes. Interrupted or unacknowledged work is not reported as cleaned up.\n\nOn Unix, ordinary permission bits are preserved, but source files with special permission bits are rejected and ownership, ACLs and extended attributes are not guaranteed to survive atomic replacement. The checker receives the canonical workspace followed by all selected source and new-file paths, starts without inherited environment variables, and must return zero only after its independent acceptance has actually passed. An unchanged checker is required before each invocation; its executable must be outside the workspace and no larger than 8 MiB. The example cannot prove that the checker's tests are independent, that its dependencies cannot be modified, or that it safely executes changed code.\n\nThe default CLI does not install a host revision source and cannot certify freshness against arbitrary external changes during or after a check. `--assume-exclusive-workspace` opts into a live revision for managed selected-file operations only when the caller actually prevents all other writes to the workspace and keeps every checker input, executable and dependency immutable throughout the session. The checker must not modify any validation input; the host does not enforce or detect violations of these conditions. The framework `WorkspaceGuard` marks its revision unavailable during mutation and after uncertain effects, and cannot be shared between separately built runtimes. A tool rejection that changed nothing, such as a missing `overwrite` flag or a non-matching edit, keeps the revision and the session usable, but an uncertain effect leaves the guard unavailable until the host reconciles the workspace and starts a new session. Revision sampling is not an external transaction or filesystem lock. An embedding host may instead install an actually synchronized `HostRevisionSource` through `extensions_with_target`.\n\nFor a task where the agent chooses its own files, root mode loads `workspace-root.yaml` instead of selecting sources. Choose an absolute `WORKSPACE`, an absolute executable `CHECKER` outside it, and repeat `--protect RELATIVE_PATH` for every existing file or directory the checker relies on, such as acceptance tests and manifests; at least one is required. The agent can list, search and read anything under the root, change existing files with exact `file_edit` replacements, and create new files with `file_write`, including missing parent directories. `file_write` never replaces an existing file, so concurrent user changes in a file are kept. Every change requires approval by default, and a write to a protected input is denied before approval. If the agent attempts such a write, a later failed check asks for human guidance instead of sending its output back automatically. All file tools run through the framework `WorkspaceGuard`, which keeps targets inside the root, rejects symlinked components and tracks the files the agent created. The checker receives only the canonical workspace. `--auto-instructions`, `--file`, `--new-file` and `--allow-discovery` are not available in this mode; an explicit instruction file may be appended.

```sh
cargo run --manifest-path examples/Cargo.toml -p example-code-agent --bin code-agent-setup --offline -- check-root "$WORKSPACE" "$CHECKER" openai gpt-6.1-terra --protect "$PROTECTED"
cargo run --manifest-path examples/Cargo.toml -p example-code-agent --bin code-agent-setup --offline -- run-root --trust-checker --share-workspace "$WORKSPACE" "$CHECKER" openai gpt-6.1-terra --protect "$PROTECTED"
```

`check-root` validates the configuration without constructing a provider or running the checker. `run-root` requires both flags because any file name, search match or file content under the root may be sent to the provider. `--assume-exclusive-workspace`, `--max-output-tokens N` and `--checker-timeout-ms N` behave as in the selected-file mode. Protecting checker inputs prevents the agent from weakening its own acceptance through these tools; it does not make the checker independent, isolate the process or stop other writers. The task report additionally lists the paths that carry actual mutation receipts.

The user must supply a trusted checker and any required process/filesystem/network isolation, and prevent concurrent untrusted path replacement. **Neither approval, an allowlist, `--trust-checker` nor the exclusive-workspace assumption is a sandbox.** Do not run untrusted projects or code without a suitably isolated host. There is no hard monetary ceiling or declared-write containment guarantee in this example.

### `rust/basic-api/`

Beginner Rust entrypoints that show embedding and code-first usage after the YAML basics.

| Binary | Description |
|--------|-------------|
| `simple-chat` | Smallest Rust-first agent using `AgentBuilder::new()` and a single LLM |
| `tool-agent` | Rust-built agent that demonstrates built-in tools and interactive tool-call visibility |
| `yaml-loader` | Minimal Rust example that loads and runs a YAML-defined agent |
| `prepared-edits` | Rename a YAML agent offline and compare Task limits and fact intervals with legacy projections |
| `streaming-chat` | Minimal Rust example that enables streaming mode from the builder and streams output in the REPL |

Run from:

```sh
cd examples/rust/basic-api
cargo run --bin simple-chat
cargo run --bin tool-agent
cargo run --bin yaml-loader
cargo run --bin prepared-edits
cargo run --bin streaming-chat
```

### `rust/state-machine/`

Rust wrapper around a YAML-defined state machine example.

| Binary | Description |
|--------|-------------|
| `state-machine-agent` | Multi-branch support flow with hierarchical states |

Run from:

```sh
cd examples/rust/state-machine
cargo run --bin state-machine-agent
```

### `rust/storage/`

Programmatic memory and persistence examples.

| Binary | Description |
|--------|-------------|
| `save-restore-session` | Minimal session persistence - `/save` and `/load` only |
| `memory-agent` | Compacting memory with hooks monitoring compression and budget warnings |
| `sqlite-persistence` | Full session CRUD - save, load, list, search, delete, info |

Run from:

```sh
cd examples/rust/storage
cargo run --bin save-restore-session
cargo run --bin memory-agent
cargo run --bin sqlite-persistence
```

### `rust/observability/`

The development example compares reported token fields, missing usage and estimates for the registered model. It sends two prompts with the configured provider and writes a private local report. Set `OPENAI_API_KEY` before running. The known component subtotal can overlap the full-call estimate.

| Binary | Description |
|--------|-------------|
| `report` | Loads an observed YAML agent, runs a few turns, prints `ObservabilityReport`, and exports files |

Run from:

```sh
cd examples/rust/observability
cargo run --bin report
```

### `rust/context/`

Rust-side context injection - `set_context()` and custom `ContextProvider` implementation.

| Binary | Description |
|--------|-------------|
| `context-injection` | Overrides YAML defaults with runtime user data and registers a callback provider for live usage stats |

Run from:

```sh
cd examples/rust/context
cargo run --bin context-injection
```

### `rust/custom-hitl/`

Custom approval handler examples - from a minimal y/N handler to a full modify-capable implementation.

| Binary | Description |
|--------|-------------|
| `simple-approval` | Minimal `ApprovalHandler` implementation - one method, y/N only |
| `hitl-agent` | Full handler with approve/reject/modify support and multi-language messages |

Note: When the handler returns `Modified { changes }`, the runtime merges the new values into the tool arguments before execution.
For example, changing a payment amount from $5000 to $500 in the modify prompt updates the actual tool call.
The `simple-approval` handler supports y/N only; `hitl-agent` demonstrates the full approve/reject/modify flow.

Run from:

```sh
cd examples/rust/custom-hitl
cargo run --bin simple-approval
cargo run --bin hitl-agent
```

### `rust/custom-llm/`

Custom LLM provider examples - from implementing `LLMProvider` from scratch to multi-provider routing.

| Binary | Description |
|--------|-------------|
| `ordinary-turns` | Offline single-writer streams and five JSON replies showing the difference between a tool proposal, rejection and execution |
| `output-lookup` | Offline: search and read a retained catalog page, then check one producer call and release the session bytes |
| `custom-provider` | Implement `LLMProvider` from scratch with an offline echo/rule-based provider - no API key needed |
| `openai-compatible` | HTTP adapter for any OpenAI-compatible server (LM Studio, Ollama, vLLM, LocalAI, TGI) |
| `multi-provider` | Multi-provider routing with `MultiLLMRouter` - expensive model for users, cheap model for internal tasks |
| `independent-work` | Development checkout: finish two chat turns during a seat lookup, change the hour and recover the current notice on reconnect without a third lookup (offline) |
| `task-events` | Offline task events with run-local settings, a retained question and explicit resume; no API key or tools |
| `automatic-tasks` | YAML state/skill automatic task entry, safe events and explicit host resume through the same controller; offline with no tools or API key |
| `task-domain-live` | Explicitly authorized provider-backed task REPL with the same synthetic domain and user-configured limits; provider-free dry checking |
| `task-domain-host` | Offline embedded support round trip with actual ticket evidence and the same runtime-only domain installation as eval |
| `task-domain-evals` | Explicit Rust validator/progress/tool integration for the same EvalRunner; isolated business state and default-redacted reports; no-key mock default, explicit live and provider-free dry options |


Note: For a zero-code YAML alternative, see `yaml/basic/openai_compatible.yaml` which uses the built-in `provider: openai-compatible` with `base_url` - no custom Rust code needed.

Run from:

```sh
cd examples/rust/custom-llm

# No API key needed - runs entirely offline
cargo run --bin custom-provider
cargo run --bin ordinary-turns
cargo run --offline --bin output-lookup

# Task API: offline, finite and no external effects
cargo run --offline --bin independent-work
cargo run --bin task-events
cargo run --bin automatic-tasks

# Requires a running OpenAI-compatible server
LOCAL_LLM_BASE_URL=http://localhost:1234/v1 cargo run --bin openai-compatible

# OPENAI_API_KEY
cargo run --bin multi-provider
```

### `rust/custom-tools/`

Custom tool examples - from a context-aware `Tool::execute(args, ctx)` implementation to a full `ToolProvider` with dynamic discovery.

| Binary | Description |
|--------|-------------|
| `simple-tool` | Minimal `Tool` trait, hand-written JSON Schema, `.tool()` registration |
| `schema-tool` | Auto-generated `input_schema` via `schemars::JsonSchema` - no hand-written JSON |
| `stateful-tool` | Tool with mutable state across calls using `RwLock` (interior mutability pattern) |
| `yaml-custom-tool` | YAML-defined agent + Rust domain tool injection (recommended production pattern) |
| `context-tool` | YAML-defined custom tool config exposed through `ToolExecutionContext.custom_config` and `ctx.limits` |
| `tool-provider` | Custom `ToolProvider` - dynamic tool discovery, health checks, multi-language aliases |

Run from:

```sh
cd examples/rust/custom-tools

cargo run --bin simple-tool
cargo run --bin schema-tool
cargo run --bin stateful-tool
cargo run --bin yaml-custom-tool
cargo run --bin context-tool
cargo run --bin tool-provider
```

### `rust/disambiguation/`

Advanced disambiguation demo with Rust-side startup options and metadata display.
Start with `yaml/disambiguation/` for the core concepts.

| Binary | Description |
|--------|-------------|
| `disambiguation-agent` | Override clarification style and fallback at runtime, display disambiguation metadata via AgentHooks |

Run from:

```sh
cd examples/rust/disambiguation
cargo run --bin disambiguation-agent
```
