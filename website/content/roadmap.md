+++
title = "Roadmap"
template = "page.html"
description = "What's shipped, what's next, and where the framework is headed."
+++

**Documentation series: 1.4.** [Upgrade from 1.3](@/docs/migrating-from-1-3.md) or check [platform and host support](@/docs/compatibility.md#task-support-boundaries). For published packages, see [crates.io](https://crates.io/crates/ai-agents).

[1.4 highlights](#in-development) · [1.3 highlights](#highlights-of-v1-3) · [Future directions](#up-next) · [Feature catalog](#feature-catalog) · [Release history](#what-s-shipped)

## Long-running agents and memory continuity in 1.4 {#in-development}

These features are implemented in the [1.4 source checkout](@/docs/getting-started.md#option-3-from-source). Check package availability separately before using a registry dependency.

The [task dashboard](@/docs/cli.md#task-dashboard) shows foreground progress, authorized investigations, request pressure, output availability and optional usage in both terminals. Inspecting another job leaves the original decision pending.

[Independent work](@/docs/rust-api.md#independent-work) lets Rust hosts keep chatting during a bounded investigation, wait for one job and inspect its current result. Linux hosts can bind the repository readers without installing editing or command tools. [Idle notifications](@/docs/rust-api.md#idle-delivery) deliver current authorized results to connected Rust or embedded terminal hosts without replaying work.

[Shared budgets](@/docs/rust-api.md#shared-budgets) let a Rust host reserve capacity across chat and tasks before dispatch. An uncertain charge remains protected even after the corresponding usage event leaves the reporting window.

[Usage accounting](@/docs/yaml-reference.md#usage-fields) preserves partial counts and shows the rates behind known costs. Compare provider activity with mock and replay calls, including separate summary and merge roles.

[Session permissions](@/docs/cli.md#session-permissions) let Linux repository operators choose individual review, remember exact commands or explicitly switch to trusted local access in either terminal interface.

[Repository discovery](@/docs/cli.md#repository-discovery) lets you search a trusted workspace without local command execution, load instructions for selected files and inspect changes since the task began. The [long-running Linux CLI recipe](@/docs/cli.md#repository-explore) connects independent reads and idle results with shared limits, optional compaction and final change checks.

[Task recovery](@/docs/yaml-reference.md#verified-attempts) can compare verified attempts, explain a failed check and use the existing bounded replan policy.

[Task working context](@/docs/rust-api.md#task-working-context) carries selected verification facts into the next primary request. The [Linux repository host](@/docs/cli.md#repository-evidence) can distinguish a missing report from a check that needs fresh evidence.

[Turn preparation](@/docs/compatibility.md#turn-preparation) checks required inputs and selects the current actor before timeout actions. A rejected input leaves the pending transition available for a corrected request.

[Retained tool output](@/docs/yaml-reference.md#retained-tool-output) lets a participating host search and read omitted lines without running the producer again. Private lookups can [resume in the same process](@/docs/compatibility.md#output-limits) after approval or a capacity wait. This opt-in API is not in the 1.3 packages.

[Incremental actor memory](@/docs/yaml-reference.md#incremental-actor-memory) tracks facts and relationship evaluation separately. Ordinary chat can batch facts by turn while managed tasks settle their own input.

[Request compaction](@/docs/yaml-reference.md#request-compaction) lets chat and autonomous tasks summarize eligible history at a configured percentage of the active input allowance. Stored summary length and memory eviction are separate controls.

[Explicit conversation changes](@/docs/cli.md#new-conversation) separate starting a new conversation from resetting or loading one. The 1.4 CLI and [Rust runtime](@/docs/rust-api.md#new-conversation) expose the live conversation identity without using a saved name as proof of ownership.

## Highlights of v1.3

| What you can do | Where to start |
| --- | --- |
| Explain model selection without a network call, then compare the model requested with the one reported. | [Selection diagnostics](@/docs/cli.md#explain-llms) · [Request checks](@/docs/providers.md#request-checks) |
| Separate agent and judge calls, reported tokens, estimated prices and observed HTTP attempts. | [Usage reports](@/docs/evaluation.md#observability-results) |
| Reuse a free slot for independent tools and still receive ordered results. Mixed batches remain serial. | [Parallel tools](@/docs/yaml-reference.md#parallel-tools) |
| Check which sessions and image originals survive a restart and when cleanup is allowed. | [Stored data](@/docs/migrating-from-1-2.md#stored-data) · [Image retention](@/docs/cli.md#saved-images) |

## Highlights of v1.2

| What you can do | Where to start |
| --- | --- |
| Run a task from YAML, Rust or the CLI. Pause for review, resume with the same limits and check the outcome against evidence. Ordinary chat needs no task profile. | [Task hosting](@/docs/task-autonomy.md) |
| Review a repository edit and its test results, or place, amend and cancel an order against a demo HTTP API. | [Run the flagship examples](@/docs/verified-workflows.md) |
| Choose a first-party integration or an existing compatibility backend. Streaming and tool support depend on the request path and model. | [Provider support matrix](@/docs/providers.md#provider-support-in-1-2-development) |
| Upgrade from 1.1.2. Building the libraries and CLI requires Rust 1.94. | [Migration guide](@/docs/migrating-from-1-1-2.md) |

Configured restart covers prepared safe pauses on Linux and macOS with file-backed SQLite, valid clock evidence and fresh review. It does not restore an arbitrary in-flight call or guarantee exactly-once external effects.

## 1.2.1 maintenance

This patch addresses Rust API documentation builds, rejects invalid [parallel tool limits](@/docs/yaml-reference.md#parallel-tools) and corrects [streaming fallback](@/docs/providers.md#streaming-and-fallback) for the DeepSeek and Phind compatibility presets. The [OpenAI examples](@/docs/providers.md#openai) select Terra and Luna explicitly; existing agent definitions keep their configured models.

## Up Next

The following directions have no assigned release:

- **Knowledge retrieval:** let agents search local documents or use an existing search service, with control over what conversation context each source receives.
- **Python bindings:** start with YAML loading, validation, chat and streaming backed by the Rust runtime; task bindings are a later integration.
- **Observability and realtime interfaces:** explore external trace export and typed audio interfaces without making either a prerequisite for ordinary chat.

---

## Feature Catalog

Done means implemented in the indicated series. Check the support table for prerequisites. Planned work has no promised release date.

| Feature | Description | Status | Notes |
| --- | --- | --- | --- |
| **Advanced Memory** | CompactingMemory, token budgeting, SQLite/Redis storage | ✅ Done | rc.1 |
| **Tool Provider System** | ToolProvider trait, multi-language aliases, extensibility | ✅ Done | rc.2 |
| **Workspace Refactoring** | Modular crates for parallel compilation and feature isolation | ✅ Done | rc.3 |
| **Reasoning & Reflection** | Chain-of-Thought, ReAct, Plan-and-Execute, self-evaluation | ✅ Done | rc.4 |
| **Intent Disambiguation** | LLM-based ambiguity detection and clarification | ✅ Done | rc.5 |
| **MCP Integration** | Connect to any MCP server for instant tool access | ✅ Done | rc.6 |
| **Dynamic Agent Spawning** | Runtime agent creation from YAML/templates, agent registry, parent-to-child messaging | ✅ Done | rc.7 |
| **Multi-Agent Orchestration** | Router, pipeline, concurrent, group chat, and handoff patterns with context policy and HITL gates | ✅ Done | rc.8 |
| **Agent Persona** | Structured, persistent, evolvable agent identity with personality, backstory, goals, secrets | ✅ Done | rc.9 |
| **CLI Context Injection + TUI** | Runtime context injection (`--context`, `--context-file`), ratatui-based TUI with side panels, `--plain` fallback, streaming render | ✅ Done | rc.10 |
| **Session Management + Key Facts** | Cross-session actor memory, key facts extraction, and session metadata | ✅ Done | rc.11 |
| **Relationship Memory** | Actor-scoped trust, sentiment, rapport, notable relationship events, two-sided relationships, and actor-aware inter-agent context | ✅ Done | rc.12 |
| **LLM Provider Enhancement** | Provider factory, stable token counting, client caching, config passthrough | ✅ Done | rc.13 |
| **Observability & Tracing** | Privacy-safe per-call latency, token usage, cost estimates, trace context, reports, and exporters | ✅ Done | rc.13 |
| **Evaluation Framework** | YAML/JSONL scenario runner with assertions, LLM judge, fixtures, strict redaction, parallel execution, observability overlay, and CI reports | ✅ Done | rc.14 |
| **Runtime Latency Optimization** | Pre-response deterministic transitions, background actor-memory maintenance, stable orchestration ordering, branch-aware observability foundations, and eval flushing | ✅ Done | rc.15 |
| **Speculative Branch Execution** | Bounded speculative main drafts, parallel response-independent transitions, skill routing, auto reasoning, buffered streaming, and branch observability finalization | ✅ Done | rc.15 |
| **Built-in Tool Expansion** | Safe discovery, repository inspection, diagnostics, interactive questions, session todos, bounded waits, web retrieval primitives, context-aware tool policy, file write/edit, patch review, and controlled validation commands | ✅ Done | rc.16 |
| **Stable Foundation Release** | Dynamic spawning, orchestration, persona, actor memory, relationship memory, CLI/TUI, runtime optimization, built-in tools, and release hardening | ✅ Done | v1.0.0 |
| **Hierarchical LLM Routing** | Typed auxiliary role defaults and local aliases across execution, orchestration, memory, spawning, web extraction, and evaluation | ✅ Done | v1.1.0; one-time documented Rust source-compatibility exception |
| **Generalized Autonomy Runner** | YAML-configured task runs with lifecycle stages, optional todos, completion gates, validation loops, retained pause/resume, composition and task events | ✅ Done | v1.2.0; [support boundaries](@/docs/compatibility.md#task-support-boundaries) |
| **Multimodal conversations** | Ordered image input, explicit sharing, optional storage and reselection | ✅ Done | v1.3.0; [image policy](@/docs/yaml-reference.md#image-policy) |
| **Provider diagnostics** | Role selection, request checks and usage attribution | ✅ Done | v1.3.0; [provider usage](@/docs/evaluation.md#observability-results) |
| **Python Runtime Bindings** | Native Python package initially covering YAML loading and validation, chat and streaming, context injection, sessions, actor memory, relationships, and observability through the Rust runtime. Task-run bindings are a separate future integration, not part of the first Python package scope. | Planned | Release unassigned |
| **OpenTelemetry Exporter** | Export privacy-safe `ai-agents` runtime traces through OTLP to external observability backends such as LangSmith, Grafana Tempo, Jaeger, and Datadog. Covers LLM calls, tool calls, skill routing, state transitions, memory operations, multi-agent handoffs, speculative branch outcomes, eval metadata, latency, token usage, and cost estimates. | Planned | Release unassigned; builds on existing observability and tracing |
| **Realtime & Audio Interfaces** | Typed turn APIs and provider-neutral adapters for audio-input models, realtime speech sessions, runtime delegation, external history sync, interruption handling, and safe committed-text streaming | Planned | Release unassigned |
| **Context-aware knowledge retrieval** | Local document search and replaceable search providers | Proposed | No release assigned; embedding search planned as an example |
| **Background Tasks & Runtime Maintenance Scheduling** | Run scheduled reports and event-driven tasks through the existing runtime maintenance queue | Planned | Release unassigned |
| **Desktop Agent Studio** | Optional desktop app for authoring, validating, running, and inspecting YAML agents | Planned optional | May be skipped, shipped as a separate product, or added as an optional workspace. Repo and license are TBD. Not a v1.0 blocker. |
| **Episodic Memory** | Structured event records with participants, significance, and source tracking | Planned | Release unassigned |
| **Conversation Style Modifiers** | LLM-based dynamic tone, formality, and style adaptation | Planned | Should remain separate from core behavior semantics |
| **Shared Memory** | Group-level shared memory stores with publish/subscribe | Planned | Needs Multi-Agent Orchestration |
| **Memory Dynamics** | Salience scoring, time-based decay, and context-aware retrieval ranking | Planned | Needs evaluation strategy |
| **Agent Composition Patterns** | Composite workflows, magentic orchestration, advanced multi-agent patterns | Planned | Needs Multi-Agent Orchestration |
| **Budget Control** | Per-session and per-agent cost limits with fallback on budget exceeded | Planned | Needs Observability |
| **Conversation Scripts** | Declarative guided flows such as wizards and forms with LLM extraction | Planned | May build on state machines |
| **Semantic Caching** | Cache semantically similar queries to reduce LLM calls | Planned | Needs privacy and invalidation design |
| **Hot Reload** | Live YAML config updates with graceful session handling and auto-rollback | Planned | Developer experience feature |
| **Code Interpreter** | Sandboxed code execution with templates and persistent library | Planned | Needs sandbox and safety model |
| **A2A Protocol** | Cross-service agent collaboration protocol | Planned | Needs Multi-Agent Orchestration |
| **Custom Reasoning Prompts** | Domain and language-specific CoT/ReAct instruction templates | Planned | Needs evaluation strategy |
| **Reasoning Depth Control** | Auto shallow/standard/deep reasoning with resource limits | Planned | Needs Custom Reasoning Prompts and budget control |

---

*This roadmap reflects current plans and may change as priorities evolve.*

---

## Release History {#what-s-shipped}

| Release | Highlights |
| --- | --- |
| **Pre-RC** | Core framework: YAML agents, tools, skills, states, hooks, HITL, streaming, error recovery, process pipeline |
| **rc.1** | CompactingMemory, token budgeting, SQLite/Redis storage |
| **rc.2** | Tool provider system, multi-language aliases, TrustLevel |
| **rc.3** | Workspace refactoring - modular crates for parallel compilation and feature isolation |
| **rc.4** | Reasoning & reflection - Chain-of-Thought, ReAct, Plan-and-Execute, self-evaluation |
| **rc.5** | Intent disambiguation - LLM-based ambiguity detection and clarification |
| **rc.6** | MCP integration, tool scoping, intent-based routing, `openai-compatible` provider |
| **rc.7** | Dynamic agent spawning - runtime agent creation, registry, template system |
| **rc.8** | Multi-agent orchestration - router, pipeline, concurrent, group chat, handoff patterns |
| **rc.9** | Agent persona - structured identity, evolution, secrets, templates; dot-path refactor |
| **rc.10** | CLI context injection (`--context`, `--context-file`, `--plain`) and ratatui TUI with side panels, streaming, themes |
| **rc.11** | Session management and key facts - cross-session actor memory, key facts extraction, session metadata, and CLI/TUI actor commands |
| **rc.12** | Relationship memory - actor-scoped trust, sentiment, rapport, two-sided relationships, actor-aware inter-agent context, and relationship inspection in the REPL/TUI |
| **rc.13** | LLM provider enhancements and observability - capability overrides, Ollama options, privacy-safe tracing, cost metrics, reports, raw events, and Prometheus text export |
| **rc.14** | Evaluation framework - YAML and JSONL scenario suites, fixtures, assertions, judges, strict redaction, observability overlay, and CI reports |
| **rc.15** | Runtime latency optimization + speculative branch execution - pre-response routing, background actor-memory maintenance, stable orchestration ordering, parallel transition decisions, speculative skill and reasoning branches, buffered streaming, branch observability, and eval flush support |
| **rc.16** | Built-in tool expansion - canonical tool identity, read-only discovery tools, mutation tools with dry-run review, command allowlists, interactive questions, session todos, bounded waits, web retrieval, diagnostics, tool policy enforcement, live example eval suites, and committed fixture files |
| **v1.0.0** | Stable foundation - frozen public contracts, Rust 1.88 MSRV, strict validation, focused safety hardening, release checks, and synchronized documentation |
| **v1.1.0** | Hierarchical LLM Routing - auxiliary role aliases with local overrides, validated bindings, child snapshots, and documented Rust API migration |
| **v1.1.1–v1.1.2** | Maintenance releases for embedded evaluations and Redis snapshot cleanup |
| **v1.2.0** | Autonomy Runner with reviewed actions and resumable tasks, native provider integrations, workspace diagnostics and two end-to-end examples. [Rust 1.94 and source migration](@/docs/migrating-from-1-1-2.md) |
| **v1.2.1** | 2026-12-19 · [Maintenance update](#1-2-1-maintenance): Rust API documentation builds, parallel tool limit validation, streaming fallback fixes and updated OpenAI examples. |
| **v1.3.0** | 2026-12-26 · [Image attachments, provider diagnostics and parallel tools](#highlights-of-v1-3). Review [migration steps](@/docs/migrating-from-1-2.md) or [use the 1.3.0 source tag](https://github.com/geminik23/ai-agents/tree/v1.3.0). |
| **v1.4.0** | 2027-01-02 · [Long-running agents and memory continuity](#in-development). Review the [upgrade guide for 1.3 users](@/docs/migrating-from-1-3.md). |

---
