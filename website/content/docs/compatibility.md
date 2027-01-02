+++
title = "Support and compatibility"
weight = 60
template = "docs.html"
description = "Understand the 1.4 task support boundaries for hosts, storage, platforms and prepared restart."

[extra]
group = "upgrade"
+++

Upgrading an existing application? Start with [Migrating from 1.3 to 1.4](@/docs/migrating-from-1-3.md). For the previous upgrade, see [Migrating from 1.2 to 1.3](@/docs/migrating-from-1-2.md). For earlier releases see [Migrating from 1.1.2 to 1.2](@/docs/migrating-from-1-1-2.md) before updating your lockfile.

Building the libraries or CLI requires **Rust 1.94 or newer**, including builds without SQLite. Published 1.1.2 retains its Rust 1.88 minimum. Running a prebuilt CLI does not require installing Rust.

The 1.4 SQLite backend uses SQLx 0.9.1 and the bundled SQLite from libsqlite3-sys 0.40.x (SQLite 3.54.0 or newer). This addresses [RUSTSEC-2026-0459](https://rustsec.org/advisories/RUSTSEC-2026-0459.html) without requiring a system SQLite installation. The 1.4 backend also adds storage for [pending actor input](#incremental-memory-in-development); back up existing databases before upgrading. Library consumers that do not enable SQLite do not acquire this native dependency.

The Linux repository CLI defaults to restricted offline Cargo tests. Its [trusted local mode](@/docs/cli.md#trusted-local-commands-development-linux-cli) is operator-selected, not inferred from existing agent YAML. The CLI still asks by default. Interactive [session permissions](@/docs/cli.md#session-permissions) are opt-in; there is no saved grant to migrate. Type approval replies directly: the interactive repository host rejects bracketed pastes as replies or permission controls.

## Turn preparation in 1.4 {#turn-preparation}

The 1.4 runtime refreshes per-turn sources and checks required runtime keys before a `max_turns` transition can run exit or entry actions. Earlier versions could run the transition before reporting a missing key. Move required values supplied by transition actions into host input or a YAML default. A callback that used to read an entry action's output must now use data available before the transition.

For ordinary chat, correct a missing input or a failed refresh and retry. If an exit action has already started and the transition is interrupted, the runtime blocks automatic replay in that state generation. Check any external effects before explicitly resetting or restoring the session. An error or a dropped stream cannot undo an action.

With `identification.method: from_context`, provide the ID in the configured context path. An absent or invalid ID clears the prior actor, including one supplied at CLI startup with `--actor`. Use `explicit` if the startup actor should remain the default. Use separate runtimes and storage scopes when users must not share history.

## Incremental memory in 1.4 {#incremental-memory-in-development}

The new [pending actor input](@/docs/memory-and-identity.md#pending-actor-input) is separate from a 1.3 history snapshot. Old snapshots load without assigning prior messages to an actor. Named SQLite saves can now retain additional sensitive text until the input is settled or removed. Back up the database before upgrading, and drain pending work before downgrading or using older writers. File and Redis snapshots do not acquire actor storage. Existing custom extractors should return errors for incomplete results instead of empty successes. See [Rust extension contracts](@/docs/rust-api.md#pending-actor-memory).

## Retained output in 1.4 {#output-limits}

[Output lookup](@/docs/yaml-reference.md#retained-tool-output) requires a live host and the original runtime, actor, conversation generation and, when applicable, task owner and objective. A changed host revision, state, policy, registry or command runner can invalidate a reference. Stored references do not reopen output after restart. Child declarations do not inherit a parent's live grant. The standard repository CLI supports memory only. Do not enable the feature in another host unless it supplies its own grant.

Output-enabled streaming buffers model decisions. A managed lookup can pause for approval or capacity and continue with the same live task owner. If the model budget is exhausted after a lookup, the host can revise the limit and resume without repeating the lookup. Only a confirmed refusal before model admission permits this reuse. A request carrying an excerpt is not automatically retried or sent to a fallback, and cannot be combined with image input.

For native tool calls, the runtime keeps private replay material in memory for the active exchange and restores the original provider message only on the pinned model request. A subsequent call may require that original protocol history again, not another copy of the excerpt. Missing or expired material, a changed target or an incompatible provider can stop the exchange. This is not a promise of compatibility with every remote provider.

Keep the original process alive through these waits. Restart preparation refuses a pending private lookup, excerpt or replay because the checkpoint cannot restore the private material. This refusal leaves the live pause available for cancellation. A timeout does not approve a private lookup.

Increasing the model limit does not renew the output lifetime. If the source expires while waiting for approval or model capacity, the host cannot use that pause to retrieve or send the result. Cancel the paused task at its current revision instead of retrying the approval or running the producer again. Protect the [local review channel](@/docs/rust-api.md#output-host), ordinary producer previews, user-visible answers and any traffic your host captures separately.

## Independent work in 1.4 {#independent-work-in-development}

[Independent work](@/docs/rust-api.md#independent-work) is opt-in for same-process Rust hosts. Existing chat, foreground task, stream and snapshot contracts do not change. Both the repository investigation adapter and the opt-in [repository CLI controls](@/docs/cli.md#repository-explore) require Linux. Existing recipes do not enable them. Keep the live host and its individual worker bindings; a job ID, session save or task checkpoint cannot recreate them. [Idle delivery](@/docs/rust-api.md#idle-delivery) requires a live authenticated connection. It supports bounded notice retries after same-host reconnection, not background writes, process restart, distributed execution or exactly-once display. Runtime policy is not an OS sandbox.

## Shared budgets in 1.4 {#shared-budget-scope}

A [shared budget](@/docs/rust-api.md#shared-budgets) belongs to a live Rust host, not a saved session. Existing callers need no migration. Use the same account across operations that share a ceiling. Scoped tasks can pause and resume in the same process, but not opt into automatic persistent restart. Explicit restart preparation refuses a live shared account without consuming the original pause. Keep the owner available for resume or cancellation. An exported balance is not a recovery credential.

## Task support boundaries

The 1.4 support contract includes the task APIs and behaviors listed below as supported framework functionality, including configured prepared-pause restart on Linux and macOS. Runtime prerequisites such as durable storage, current authorization and synchronized time are enforced admission requirements. Application-specific tools, validators and service state use supported Rust extension points; the application supplies their implementation and recovery binding.


A task continues, pauses or finishes according to configured completion evidence and host decisions. YAML describes common behavior, profiles, stages and policy; Rust integrations supply application services and domain evidence. Research, support, operations, reports, code and tool-free analysis use the same controller. A particular profile does not make tools, filesystem access, todos or SQLite mandatory for every task.

| 1.4 surface | Available behavior | Required host contract or limitation |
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

## Provider support in 1.4 {#provider-migration-for-1-2}

The 1.4 SDK does not replace every external backend. Check the [framework, direct SDK and raw Rust paths](@/docs/providers.md#provider-support-in-1-2-development) and [omitted model settings](@/docs/migrating-from-1-1-2.md#model-settings). For streaming, check both the main and [fallback provider](@/docs/providers.md#streaming-and-fallback); the `deepseek` and `phind` compatibility presets reject both direct streams and recovery from a failed stream. Rust provider wrappers must forward [the blocking fallback check](@/docs/rust-api.md#streaming).

## Rust migration from 1.1.2

1.2.0 is an exception to the v1 SemVer guarantee for Rust source compatibility. Some Stable APIs changed even for applications that use only ordinary chat. [Check dependency resolution before upgrading](@/docs/migrating-from-1-1-2.md#before-upgrading), then see [Rust applications](@/docs/migrating-from-1-1-2.md#rust-applications) for declarations, exhaustive matches and fallible runtime mutations.

### Embedded TUI channels

See [embedded CLI and TUI](@/docs/migrating-from-1-1-2.md#embedded-cli-and-tui) for bounded channels and argument changes.

### Extension implementations

See [extension implementations](@/docs/migrating-from-1-1-2.md#extension-implementations) for custom traits and tool schemas.

## YAML, stored data and reports

For 1.3, [review stored data before upgrading](@/docs/migrating-from-1-2.md#stored-data). A legacy child name alone no longer authorizes import. The new `AgentStorage` methods have defaults for existing implementations. The default `load_session_record` and `mutate_child_session` require exclusive host access. Concurrent backends must read the snapshot and its metadata together and compare both inside the mutation, including for tag updates and deletion. Serialize access to a file store across writers. Metadata-aware stores must verify legacy reads, and retiring a legacy record requires an atomic comparison. Without support, preserve the old record and inspect any new save before retrying.

Custom `Memory` implementations still compress through `compress(None)`. To continue emitting `on_memory_compress`, implement `compress_observed` and return measurements from that operation. The runtime no longer treats bytes or estimated savings as before-and-after token counts.

See the upgrade guide for [ordinary YAML and CLI use](@/docs/migrating-from-1-1-2.md#yaml-and-the-cli), [saved conversations and SQLite](@/docs/migrating-from-1-1-2.md#saved-conversations-and-sqlite) and [evaluation reports](@/docs/migrating-from-1-1-2.md#evaluations-and-reports). Do not expect 1.1.2 to load new task configuration.

**For hosts using 1.2 development checkpoints:** if you cannot reproduce the original configuration and bindings, finish paused tasks with the original binary and declaration before upgrading. Changing an explicit output limit to omission can change the task identity. An older Anthropic exchange that needs missing signatures cannot continue automatically.

`AutonomyConfig` adds the optional agent-wide `restoration_timeout_ms` field; explicit Rust literals must initialize it (usually `None` for volatile hosting). Development `TaskRestoreManifest` Rust literals also need `clock_evidence` (`None` only for the original explicit-host contract); JSON readers retain its optional default. CLI task subcommands add explicit cleanup/recovery and require an exact revision for resume. Configured restart manifests use version 3 with OS UTC evidence. Existing lower-level host versions 1/2 remain readable under their original contracts; they do not automatically acquire configured-host or process-durability authority. `StorageCapability::DurableTaskRuns` describes actual journal lifetime and is separate from `TaskRuns`.

Task checkpoints have their own envelope and runtime payload versions. Their decoding, configuration compatibility and executable restoration are separate checks. A serialized identity or successfully decoded checkpoint is not a live execution binding.

## Features and environments

[Interactive images](@/docs/cli.md#image-drafts) are optional in 1.4. Local files and explicit HTTPS acquisition are distinct from Linux PNG clipboard integration. Neither current-turn nor running-session retention restores originals after a restart. Opt-in [persistent image sessions](@/docs/rust-api.md#image-session-storage) use file-backed SQLite with separate BLOBs or a registered attachment store. Built-in File and Redis session backends and in-memory SQLite do not implement this contract. The external directory adapter requires trusted private local storage, stable identity and OS locking. External originals exclude atomic actor deletion. Use a dedicated database with no legacy writers. Existing `RunArgs` literals and `run(Cli)` calls are unchanged. The binary accepts `--attachment-store NAME=DIR`; an embedded CLI host can explicitly call `ai_agents_cli::run::run_with_attachment_store(args, binding)` instead. The extra flag belongs to the binary, not the derived `Cli` parser.

The facade retains `default`, `sqlite`, `redis-storage`, `http-context`, `full-storage` and `full`. A workspace build can unify features from other members, including the CLI. Check an embedded consumer with its own selected features rather than inferring its available APIs from a workspace all-features build.

| Environment or integration | 1.4 support boundary |
|---|---|
| Linux and macOS configured restart | Configured restart requires file-backed SQLite, compatible bindings, fresh review and valid synchronized kernel time evidence. Process tests on synchronized Linux and macOS hosts cover normal restart and failure recovery. On a macOS runner that reported `STA_UNSYNC`, tests exercised safe refusal before task creation. |
| Reboot, suspend and clock correction | The same original deadlines and fresh OS evidence are required. Missing evidence or detected discontinuity blocks restoration. These lifecycle transitions have not been exercised in dedicated real-machine experiments. |
| VM snapshot replay or host migration | No automatic certification of clock or external-state continuity; restoring a copied journal alone grants no execution authority. |
| Windows CLI (x64 MSVC) | Supported for ordinary CLI use and task execution, including pause and resume in a live CLI session. Native CI covers the default workspace and MCP over stdio and Streamable HTTP. |
| Windows configured restart | Unavailable. Restoring a saved SQLite task in a new process requires native clock evidence and an exclusive process lease. The configured host provides these on Linux and macOS. |
| Custom domain or opaque service, including MCP state | Supported component-factory integration; the installed host supplies truthful state compatibility and interrupted-preparation evidence. The default CLI cannot infer opaque server state. |
| Redis | Experimental snapshot storage; no task-run durability capability. |
