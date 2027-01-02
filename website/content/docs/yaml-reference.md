+++
title = "YAML Reference"
weight = 50
template = "docs.html"
description = "Configure YAML agents in the ai-agents Rust framework: prompts, models, tools, states, memory, and execution policies."

[extra]
seo_title = "YAML Agent Configuration Reference"
group = "reference"
lookup = [
  { anchor = "profile-fields-defaults-and-merging", terms = "premature_finish.action|max_turns|autonomy.max_turns|autonomy.premature_finish.action", note = "Task work turns, profile limits and the default action when completion is not proven.", priority = 3 },
  { anchor = "validation-rework", terms = "premature_finish.rework|ask_user", note = "Override the runner policy for a classified failure. This does not approve tools.", priority = 2 },
  { anchor = "state-definition-states-states-name", terms = "max_turns|states.max_turns|states.states.<name>.max_turns", note = "State transition: states.states.<name>.max_turns with timeout_to.", priority = 2 },
  { anchor = "tool-security", terms = "tool_security", note = "Restrict or review granted operations.", priority = 2 },
  { anchor = "tool-choice", terms = "tool_choice", note = "Compare omission, auto, required, specific and none.", priority = 2 },
]
+++

Start with a [complete minimal file](#complete-minimal-example) or [run your first chat](@/docs/getting-started.md#your-first-agent-cli). Most snippets below are **parts of a file**. Choose the behavior you need; a conversation doesn’t require a task profile.

| I want to… | Go to |
| --- | --- |
| Set instructions and a model | [Identity and prompt](#agent-identity) · [LLM configuration](#llm-configuration) · [Providers](@/docs/providers.md) |
| Change behavior over time | [States](#state-machine) · [Skills](#skills) · [Memory](#memory) · [Storage](#storage) |
| Control actions | [Grant tools](#tools) · [Restrict access](#tool-security) · [Require review](#hitl-human-in-the-loop) |
| Check a goal | [Defaults and limits](#profile-fields-defaults-and-merging) · [Validators](#validation-stages-and-progress) · [Completion](#completion-gate-operands) · [Rework](#validation-rework) |

**Validate the file before running it.** Use `ai-agents-cli validate agent.yaml` from the file’s directory.

Fixed framework-owned objects reject unknown fields. Misspelled top-level and nested keys therefore fail parsing instead of being ignored. Documented extension maps remain open where values are intentionally provider- or host-specific, including additional provider options inside an `llm` configuration, structured tool and MCP settings, and custom tool settings under `tool_security.tools.<tool_id>.config`. Because those maps intentionally accept provider or host keys, validation cannot distinguish every extension from a nearby framework-field typo. Mapping keys must be strings, and YAML merge keys (`<<`) are rejected rather than being inconsistently retained inside extension maps.

---

## Autonomy configuration {#development-only-autonomy-configuration}

Version 1.3 accepts typed `autonomy` profiles, named validation/progress adapters and enabled automatic state/selected-skill entry. These are not the published 1.1.2 contract. The standard builder installs retained embedded hosting for enabled declarations; task commands, the plain REPL and task-aware TUI now consume the same controller. Development typed task evaluation supports exact retained controls, shared domain host integration and bounded redacted reports for the documented paths. See [development task evaluation](@/docs/evaluation.md#development-task-evaluation-foundation). Top-level `autonomy` configures defaults/profiles rather than automatically replacing every ordinary chat. See [automatic state and skill tasks](@/docs/rust-api.md#automatic-state-and-skill-tasks-development-only) for host lifetime, exact results and explicit resume.

### Profile fields, defaults and merging

For an executable walkthrough, start with [task autonomy from configuration to evaluation](@/docs/task-autonomy.md). Common behavior is YAML-configured; Rust installs providers, tools, domain meaning, actual authority and any requested ceilings. A name in YAML installs none of those capabilities.

**Choose a profile.** Top-level `autonomy` contains flat default profile fields, optional `default_profile`, and a `profiles` map of the same fields. State/skill `autonomy` adds a `profile` selector and inline profile overrides. Selection prefers an explicit invocation, then the scoped selector, then `default_profile`.

**Resolve the settings.** Merge order is built-in defaults → top-level defaults → selected profile → state/skill settings → per-run overrides. Numeric resolution then intersects host ceilings; it is not admission or a grant.

For example, a profile may request 8 work turns and a state override 4. An invocation requesting 6 with a host ceiling of 5 can use at most 5. This is a task limit, not the [state’s own `max_turns` transition](#state-definition-states-states-name).

**Override one invocation.** Explicit Rust task/skill calls accept an invocation `AutonomyProfile` through the additive `*_with_overrides` APIs; the CLI accepts a strict partial profile file with `task run --overrides FILE`. Raw conflicts are rejected before merging. Invocation overrides cannot lower stage/plan `require_approval` from the selected and scoped profile, and do not change tool grants or policies. The original override survives retained continuation and supported prepared reconstruction; subsequent host limit/objective controls remain separate. See [invocation settings](@/docs/rust-api.md#invocation-settings-development-only).

| Profile field | Type / resolved default | Contract |
|---|---|---|
| `enabled` | boolean / `false` | Opt-in; a profile declaration or YAML load does not execute a task |
| `mode` | enum / `until_complete` when enabled | `disabled`, `until_complete`, `state_until_exit`, `skill_until_complete`; incompatible invocation scopes reject |
| `conversation_context` | `session` or `task_only`, optional | Select task history for model requests. Session tasks can use retained, acknowledged exchanges from the same runtime and actor. Task-only entry starts with the new objective and retains its own turns across an approval pause. Omission preserves the original memory projection. |
| `review_objective_changes` | boolean, default off | At a retained completion-guidance question, use a managed model request to identify a possible replacement goal. Only a current operator confirmation can adopt the proposal. Independent of conversation history. |
| `objective`, `objective_template` | optional nonempty strings | Mutually exclusive; automatic scopes combine/resolve accepted input, while explicit invocation supplies its accepted objective; templates support accepted `input`, `user_input`, `objective`, current `context` and `state` |
| `execution.strategy` | enum / scope-dependent | `skill` for skill scope, otherwise `lifecycle` with stages, otherwise `model_led`; incompatible explicit combinations reject |
| `max_turns` | positive integer or `unlimited` / unbounded | Work-cycle allowance, not an invoice or a tool counter |
| `max_active_time_seconds` | positive integer or `unlimited` / unbounded | Cumulative active allowance; safe human wait does not refill or consume active work allowance |
| `max_wall_time_seconds` | positive integer or `unlimited` / unbounded | A configured whole-run expiry keeps advancing during safe waits |
| `max_llm_calls`, `max_tool_calls`, `max_command_calls` | positive integers or `unlimited` / unbounded | Pre-execution shared admission includes managed auxiliary/child work; command attempts also consume applicable tool admission |
| `max_cost_usd` | optional quoted positive decimal / absent | At most six decimal places; requires an actual host ceiling and bounded priced providers, not merely cost telemetry |
| `max_declared_write_paths` | optional positive integer / absent | Requires an actual host ceiling and implementation-bound target footprints; not a filesystem sandbox |
| `supervision.stage_changes`, `.plan_changes` | `inherit` or `require_approval` / inherited | Review cannot skip required work, expand authority or relax gates |
| `lifecycle` | stage list / absent | Ordered stages; empty list explicitly replaces an inherited list |
| `validation` | validation mapping / absent | Ordered managed checks and optional built-in shortcuts, described below |
| `completion` | one gate tree / absent | Only eligible Pass can prove completion; required validation and scope rules still apply |
| `progress` | progress mapping / built-in evidence observer | Optional domain signals or canonical todo integration, not model self-report |
| `premature_finish` | policy / `continue` | `action`: `continue`, `ask_user`, `summarize_and_stop` or `fail`. A classified failure can use [rework](#validation-rework) instead; `max_continuations` defaults to the effective turn allowance or is unbounded when that allowance is absent; optional `validation_feedback` is a separate restricted opt-in described below |
| `on_limit` | policy / `summarize_and_stop` | `action`: `summarize_and_stop`, `fail`, `ask_user` or `pause_run`; summaries are deterministic, not unbudgeted model calls |
| `hitl` | interaction policies / existing review contract | `on_approval_required` and `on_user_question`: `pause_run`, `reject`, `auto_if_policy` or `ask_each_time`; none overrides automatic denial or invents an answer |
| `persistence` | optional mapping / no automatic restart preparation | See flags and host prerequisites below; a journal alone is not reconstruction authority |

`autonomy.restoration_timeout_ms` is an optional positive agent-wide setting for configured restart work, outside the profile mapping. It has no implicit value and cannot be placed in named profiles, state/skill overrides or per-run override files. It bounds each capture/restore/review transaction; the full bound is charged conservatively and does not replace cumulative task settings.

Omitted and null optional profile fields inherit; null is not a general reset operator. For the cumulative count and time limits above, an explicit `unlimited` replaces an inherited finite request but never removes a host ceiling. A positive finite request is intersected with any host ceiling; zero, negative values and unknown names reject. Existing saved numeric limits remain finite. Explicit `false` and empty lists are preserved. Completion trees and configured lists replace rather than concatenate. Ordinary nested policy leaves merge; changing a progress adapter binding replaces its associated version/configuration instead of silently inheriting another adapter's config. Setting `objective` replaces an inherited template and vice versa. Gate `eq: null` is different: it is an explicit equality operand.

### Validation, stages and progress

`validation.checks` is a replacement list of named checks. Each entry has required `id` and `adapter`, `contract_version` (default `1`), `required` (default `true`), `schedule` (`each_cycle` by default, or `stage_end`/`completion`), optional positive `timeout_seconds`, and adapter-specific `config` (default `{}`). IDs are unique in the effective profile, including stage-owned checks. `stage_end` requires a stage owner. Unknown names, versions, dependencies or capabilities reject rather than becoming successful skipped checks.

Built-in adapter configuration is strict:

| Adapter | `config` fields | Evidence contract |
|---|---|---|
| `builtin.command` | required `command`; optional `cwd`, `host_binding`, positive `timeout_ms`; `expected_exit: 0` | Exact authorized command result; approved replacement argv/cwd/env or configured timeout cannot validate the original command |
| `builtin.diagnostics` | optional `path`, `severity`, `host_binding`; severity is `error`, `warning`, `info`, `hint` or `all` | Original path, canonical all-severity observation, completeness and freshness; unavailable capability is not an empty diagnostic result |
| `builtin.judge` | required nonempty `criteria`; optional `llm`, `pass_threshold` | Managed semantic quality; declared alias and all calls share actual admission. Managed judgments and interpretations require a complete text response without tool calls. A length-limited reply cannot establish a result even if its JSON parses. |
| `builtin.evidence` | required `assertion` path matcher; optional upstream `validator` | Pure current context or eligible upstream metrics; no ambient I/O |
| `builtin.artifact` | required `path`; optional `host_binding` | Authorized `file_info` observation; existence alone does not validate content |
| Custom named adapter | installed implementation's validated config | Versioned pure callback returning results, managed observation requests or a typed external wait |

Diagnostics checks query all severities and apply the configured severity predicate to the complete observation. The validator and `diagnostics_clear` projection reject changed paths, narrowed severity queries and different fallback implementations, even if the returned JSON looks compatible. Policy-lowered result caps do not change the query, but omitted diagnostics or a non-null partial message cannot establish clean results. Explicit contradictory counts and invalid diagnostic severities remain malformed host errors; output-cap parsing failures report incomplete observations with unknown original validity rather than being relabeled as malformed host data. Fixed host permits retain exact argument binding independently of the tool's severity case normalization.

The optional validation shortcuts are `required`, `commands: [string]`, `diagnostics: {enabled, fail_on_error}` and `judge: {enabled, llm, pass_threshold, criteria}`. They do not create separate executors. Prefer named checks when referring to exact IDs, schedules and dependencies.

#### Working context for repository checks (development) {#repository-working-context}

The development Linux CLI can also opt into [selected-file investigation and shared limits](@/docs/cli.md#repository-explore) with `metadata.repository_explore`. This is a host option, not a general tool grant.

The Linux repository host can show the next primary model which checks still need evidence. In a development checkout, add the boolean `working_context` to the `config` of the existing required `repository.receipts` check. Keep the original criteria and all other settings. This excerpt shows the placement inside `validation.checks`.

```yaml
- id: work
  adapter: repository.receipts
  schedule: completion
  config:
    working_context: true
    criteria:
      - Verify the requested output and the final report against the current inputs.
```

Omission and `false` leave the extra view off. This is a setting of this adapter. Other [Rust validators](@/docs/rust-api.md#task-working-context) decide what they may disclose. Ordinary chat has no such check.

To compare requests, keep the same allowed continuation policy and ask for a document and its location. If the host verifies the document but the answer omits a required report, the next controller message can show a satisfied artifact and a missing response as separate facts. With the option off, the same [rework limits](#validation-rework) still apply. The option never switches a question or stop into a continuation. A request carrying these facts stays on the primary model and has no automatic retry or fallback. This can change how a provider error ends the task.

The view uses counts, status and the checked cycle. It can also indicate whether a verified file range is still visible after compaction. It does not copy the file, expected text, command arguments or diagnostic log into these facts. Normal tool results remain subject to their own visibility and retention rules. See the [repository CLI](@/docs/cli.md#repository-evidence) for the difference between an unavailable check and a failed one.

The same required `repository.receipts` check accepts `config.final_changes: true` in a Linux development build. This requests a managed interpretation of required changes and repair intent for the current objective, which can send eligible prior dialogue and add cost. It does not grant writes, run commands or require Git. The host compares resolved relative targets and any explicitly requested literal substrings or whole lines with actual retained edits. A missing or ambiguous interpretation cannot prove completion. Omit the field to avoid this additional request. See [final changes](@/docs/cli.md#repository-final-changes).

#### Rework after validation {#validation-rework}

`premature_finish.rework` optionally overrides `action` for work classified by a required host validator. Each field accepts `continue`, `ask_user`, `summarize_and_stop` or `fail`. Omitted fields inherit independently from the surrounding profile and then fall back to `action` (default `continue`). A validator that supplies no classification keeps the existing behavior. Do not combine a rework map with enabled `validation_feedback`.

```yaml
premature_finish:
  action: ask_user
  rework:
    response: continue
    evidence: continue
    repair: ask_user
```

| Field | What can happen on continuation |
|---|---|
| `response` | Revise the reply without calling work tools. Required semantic validation and accounting still run. |
| `evidence` | Attempt one exact missing operation, then validate again. Other tools, different arguments and additional attempts are blocked. |
| `repair` | Repair under the existing host permissions, reviews and limits, then revalidate. |

For example, if two required checks each need a different read, `evidence: continue` allows one matching attempt in total, not one per check. The runner validates again before another attempt. A failed read still spends that attempt; retries and fallback tools cannot spend it again.

If the task also runs out of capacity, a terminal `on_limit` policy still ends the run. With a resumable limit, `fail` or `summarize_and_stop` ends rework instead of offering more capacity. With `ask_user`, the host must raise the exhausted limit and the user must answer the guidance question. Replanning cannot replace that answer. Neither step approves a tool.

An adapter can also report an irreversible omission or require clarification. The first ends the objective incomplete. The second cannot automatically continue into tool execution. YAML cannot turn a denial into permission, skip a required check or refill the budget. The action applies at premature finish, not instead of lifecycle transitions or mandatory supervision. See [Rust adapter requirements](@/docs/rust-api.md#validation-rework).

`premature_finish.validation_feedback` is an opt-in disclosure of bounded failed-check output to the next main model request. Use `action: ask_user` with exactly one effectively required `builtin.command` check, a fixed nonempty `host_binding`, and `completion: {validator_passed: <check_id>}`; lifecycle stages, other checks and stagnation policies are rejected for this restricted path. Fields are `check_id`, `enabled` (default `true`), `max_output_chars` (default `2048`, range `1..=4096`) and `max_retries` (default `3`, range `1..=16`, bounded by total forced continuations). An overlay can use `{enabled: false}` to disable inherited feedback. Only an acknowledged, current, actually executed failed check is eligible; rejection, denial, unavailable/unknown/stale evidence or an exhausted allowance falls back to the configured question/stop behavior when encountered before feedback dispatch. A target-revision-bound check can supply feedback only through its actual frozen host revision source, which is rechecked at provider admission and settlement; an unavailable or changed source can stop the request or retain recovery protection. Agents with a state machine and profiles requiring stage/plan supervision are not projected by this path; they retain the question/stop behavior.

Output is sent as untrusted user-role data after context overflow handling, never as a system instruction or approval. The host must treat it as potentially sensitive: enabling the option permits disclosure to the selected provider. Its tail is bounded and reports truncation. A feedback-bearing provider request is one-shot: no automatic provider retry, corrective call or fallback receives that output. Live mutation, owner and selected target checks run through provider admission and settlement; task policies and human approvals still apply independently. If capacity pauses the feedback-bearing provider after its start hook completed, resume retains that hook position and rechecks the original target before claiming the pause. Once feedback has been consumed, later edits and validation use their own current targets. A host revision sample is not a lock or an atomic transaction with an externally mutable workspace.

A command check's optional `timeout_ms` is part of its exact requested operation and must be positive and within the tool timeout range. When a fixed host binding is used, include the same value in its authorized arguments. The command and shared executor still apply the current policy, classification, recovery and task/check deadlines, so a stricter effective limit can shorten the attempt. Omitting it retains the command tool's existing 30000 ms request default; changing only the policy ceiling does not increase that default.

Development command host results may include `execution_state`. Explicit `not_started` or `uncertain` cannot prove a command gate, while legacy missing state retains the existing normal-exit contract. Interrupted/ambiguous legacy host results use the existing uncertain-effect protection. This reporting does not grant or renew a call; see [command host migration](@/docs/rust-api.md#command-execution-state-development-only).

Each lifecycle stage has required `id`; optional `instruction`, `completion`, `commands`, `validation`, `suggested_tools`, `required_before_tools`, `retry_on_failure`, `on_failure_stage`, and `max_fix_cycles`. Stages are required by default. Suggested tools do not grant access. Until a stage completes, `required_before_tools` blocks review of the listed tools as well as their execution. The restriction applies to a canonical tool ID, not individual operations in its arguments. Completing the stage does not itself approve a call. Repair targets must name an existing earlier stage and their cycle allowance is bounded. A passing task gate cannot skip required validation/review stages. This is ordered lifecycle control, not a DAG language. A Rust host can additionally require a [specific retained choice and separate approval](@/docs/rust-api.md#reviewed-choices). Omitting a stage or changing profiles cannot remove that host restriction.

`progress` supports `adapter` (default `builtin.evidence`), `contract_version` (default `1`), adapter `config`, optional canonical `todo_tool`, `require_todos`, `require_active_todo`, `enforce_for_tools`, `auto_create_todo_prompt`, and positive `max_open_todos`. Todos are not required when these policies/gates do not request them. Built-in evidence signals select `id`, upstream `validator`, typed `path` and comparison such as `increase` or `change`. High-water marks and bounded observed fingerprints prevent duplicate/oscillating observations from becoming new progress.

`progress.stagnation` is opt-in. Its `max_cycles_without_progress` defaults to `3`, `action` to `stop`, `max_replans` to `0`, and `on_exhausted` to `stop`. Actions are `continue | replan | ask_user | stop | fail`; exhaustion cannot request another replan. Questions need an explicit unavailable policy. Replanning never resets counters, objective, authority or required gates. `premature_finish.on_unavailable` and `on_limit.on_unavailable` use `stop | fail` and default to `stop`.

An enabled `persistence` section defaults `enabled: true`, `save_after_each_step: true`, `resume_on_start: false`. `enabled: false` conflicts with either other flag set to true. Step snapshots do not replace mandatory admission/effect/pause/terminal journals. Preparation/reconstruction requires a compatible host and actual bindings/clock continuity. The configured CLI supplies this host when a positive agent-wide restoration timeout and file-backed SQLite are configured; missing OS time evidence prevents restoration.

#### Compare verified attempts (development) {#verified-attempts}

When a failed check leaves several possible next steps, you can ask the runner to compare successive assessments of one required check. In the Linux repository recipe, keep the existing `work` check and its criteria. Add this excerpt inside the same effective autonomy profile, replacing any existing `progress` and `premature_finish` sections there.

```yaml
progress:
  adapter: builtin.evidence
  config: {compare_attempts: work}
  stagnation:
    max_cycles_without_progress: 2
    action: replan
    max_replans: 1
    on_exhausted: stop
premature_finish:
  action: ask_user
  on_unavailable: stop
  rework: {response: continue, evidence: continue, repair: continue}
```

`compare_attempts` names **one required validator** active in the profile. It is optional and mutually exclusive with `signals`. The default evidence observer still tracks passing checks when you omit both. The selected host must supply [comparable measurements](@/docs/rust-api.md#verified-attempts). A missing measurement stays unknown and can count toward stagnation. Custom progress adapters retain their own config.

The configuration above lets a classified failure continue within its existing limits. After two cycles without verified progress, the runner may ask the configured planner for one alternative. The planner makes a model call and can incur charges. If work still stalls after that allowance, the runner stops. An unresolved authorization, a required question, a limit or a final outcome can take precedence. To compare without a planner, change `action` inside `stagnation` to `stop` and remove `max_replans` and `on_exhausted`.

For a concrete check, request two verified passes on the same source. One distinct pass advances the count. Reusing the same receipt does not. A source change alone earns no credit. A new check on that version can restore current evidence. A smaller test set or incomplete output cannot prove improvement. If the number of required checks is unresolved, the repository adapter waits for that count before establishing a comparison. Inspect the progress observation and actual tool calls separately. Turn on [working context](#repository-working-context) in the validator only if the primary model may also receive the selected facts and cause.

### Completion gate operands

A gate node has exactly one operator; trees are bounded to depth 32 and 256 nodes. `all`/`any` require nonempty lists, and `not` wraps one gate. Missing, stale, partial or unavailable evidence remains Unknown under negation; it does not become a successful negative fact.

| Operator | Operand |
|---|---|
| `todos_done`, `validation_passed`, `response_not_empty` | boolean; positive validation requires actual declared required checks, not an empty set |
| `todo_count_gte` | integer |
| `state`, `validator_passed`, `response_contains`, `artifact_exists` | nonempty string |
| `state_in`, `response_contains_any` | nonempty string list |
| `context_path`, `progress_path`, `observability` | required `path`; optional `eq` (including explicit null), `gt`, `gte`, `lt`, `lte`, `exists` |
| `tool_called` | required canonical `id`; optional `count`, `count_gte`, `executed`, `success` matching one eligible factual record |
| `command_exit` | required `command` and integer `code` |
| `diagnostics_clear` | required `severity` |
| `judge` | nonempty `criteria`, optional `llm` and `pass_threshold` |
| `all`, `any`, `not` | nested gates |

For example, `completion: {all: [{validator_passed: schema}, {artifact_exists: "report://current"}]}` requires a current schema result and an actual artifact observation. A custom host validator supplies the domain meaning without adding a gate variant. Runtime completion gates and eval assertions have related spelling but **different schemas**; eval's `assert.task.checks` inspects acknowledged check outcomes and is not a runtime `completion` gate.

Within a development `validation.checks` entry, `max_evaluation_rounds` is an optional positive integer up to 32 (default 32), and `max_observations_per_round` is an optional positive integer up to 16 (default 16). They bound callback reentry and observation batches respectively and are intersected with host ceilings. A named binding's `contract_version` defaults to 1, not the newest registered version. Custom adapter configuration is schema-validated by its installed host implementation; YAML selects authority bindings but cannot create them. Validation check IDs beginning with `runtime.` are reserved for framework journals and reject before execution; rename affected development IDs and their gate/progress references.

```yaml
autonomy:
  enabled: false
  validation:
    checks:
      - id: ready
        adapter: builtin.evidence
        contract_version: 1
        max_evaluation_rounds: 4
        max_observations_per_round: 2
        config:
          assertion: {path: task.ready, eq: true}
```

This configuration-only snippet does not run a task or establish completion evidence. Omitted autonomy preserves ordinary chat behavior.

The explicit development Rust runner also exposes bounded, default-redacted task lifecycle events through `run_stream`, `resume_stream` and `stream_operation`. These use the same configured profiles and retained control APIs, add no YAML fields and are shared by automatic scoped entry and the development task CLI; the event API itself is not a second command executor. Task events are not provider token deltas or execution permissions. See [task event streams](@/docs/rust-api.md#task-event-streams-development-only).

Explicit Rust task profiles can select `builtin.artifact` with `config: {path: report.json}` and an optional exact `host_binding`. It uses authorized `file_info` observations, not ambient filesystem access; combine `artifact_exists: report.json` with schema/content validation where needed. Host validators may project typed non-filesystem artifact observations through Rust. `observability` gates consume acknowledged run-scoped numeric snapshots when collectors are installed; unavailable or lossy metrics remain unknown, including under negation. These adapters are shared by explicit and automatic scoped execution; they do not grant tools or replace resource admission. See [artifact and numeric telemetry observations](@/docs/rust-api.md#artifact-and-numeric-telemetry-observations-development-only).

For profiles supplied explicitly to the development Rust runner, `premature_finish.action: ask_user` and `on_limit.action: ask_user | pause_run` now produce retained controller requests. `premature_finish.on_unavailable` and `on_limit.on_unavailable` accept `stop | fail`, defaulting to `stop`; stagnation questions still require an explicit `progress.stagnation.on_unavailable`. These policies do not grant an `ask_user` tool or fabricate a required answer, including during automatic entry. Manual resume is a delivery endpoint, and silence is not channel loss. A capacity response cannot refill counters: use the authenticated host's revision-bound limit update first. See [explicit skill execution and controller decisions](@/docs/rust-api.md#explicit-skills-and-controller-decisions-development-only) for response shapes, original bounds and unsupported surfaces.

For the explicit Rust runner, checks execute in declaration order within `each_cycle`, stage-owned `stage_end`, and `completion` boundaries. Required task-completion checks do not block earlier stages; optional failed or unknown alternatives do not waive separate required checks. A retained pause resumes its exact schedule prefix or selected planner attempt. `hitl.on_approval_required` and `hitl.on_user_question` accept `pause_run`, `reject`, `auto_if_policy`, and `ask_each_time`: restrictive policies never approve a request that still needs a human or fabricate a question answer. `ask_each_time` retains human questions/required approvals and adds stage-boundary review when selected for approvals. Explicit required supervision remains required; a restrictive profile stops incomplete instead of auto-approving it. `on_limit.action: fail` returns `Failed` for a controller capacity stop without an extra summary call. Persistence settings also apply to automatic entries when `AutomaticTaskOptions` installs the compatible store and actual restore host; omission uses retained volatile hosting. See [controller scheduling and profiles](@/docs/rust-api.md#standalone-controller-scheduling-and-profiles-development-only).

For the explicit development runner, retained approval/question responses preserve their original request deadline through preparation and final admission, and approvals retain the actual reviewed implementation/control/state binding. An expired approval uses the actual pending child's [timeout rules](#hitl-human-in-the-loop), not a coordinating validator's policy, and its disposition applies only to that original request. Approved command replacements cannot satisfy the original `command_exit` validation; selected skills retain their original state generation across awaited execution and response finishing. Automatic state/skill entries consume the same execution guards; these constraints add no YAML fields. See [guarded standalone execution](@/docs/rust-api.md#guarded-standalone-execution-development-only).

Existing routing, pipeline, concurrent, handoff and group-chat declarations can also be used inside the explicitly invoked development Rust task runner. Repeated same-runtime slots retain distinct operations, generated children share the coordinating run, and partial-failure/aggregation settings keep their existing meaning through retained pauses. Automatic state/skill entry consumes these existing composition paths without adding another executor or changing their failure policies. The separate explicit Rust reconstruction API can resume a prepared safe pause using installed host bindings; a stored topology or YAML declaration alone is not executable authority. Opted-in persistence flags prepare safe restart points, and configured CLI startup and the explicit Rust API select a unique compatible checkpoint; neither consumes pending decisions nor starts execution merely by constructing or restoring an agent. See [explicit safe-pause reconstruction](@/docs/rust-api.md#explicit-safe-pause-reconstruction-development-only). See [retained composition and ownership](@/docs/rust-api.md#guarded-standalone-execution-development-only).

The existing `runtime.optimization` settings for facts/relationships and speculative routing also apply to conforming agents invoked through the explicit development Rust runner. Managed task completion waits for owned maintenance settlement even when ordinary next-turn freshness is configured as `never` or `same_actor`; ordinary chat retains its configured behavior. Incoming root/child tasks first settle earlier ordinary maintenance without charging it to the new run. In task mode, background overflow `drop` cannot silently discard required work, while `run_inline` preserves same-key ordering. Review rejection does not turn a locally uninvoked speculative selection into a completed no-match or reset used local slots. Custom consumer capabilities are installed in Rust, not by a YAML label. Final proof checks cannot extend dispatch allowance, and acknowledged late effects cannot become task completion credit; ordinary tool timeout recovery remains configured as before. The same managed boundaries apply to automatic state/skill entry. See [managed participation](@/docs/rust-api.md#managed-maintenance-and-speculative-participation-development-only) for callback limits and migration.

For task profiles, `persistence.enabled` opts into safe-pause preparation through the installed Rust `TaskRestoreHost` (a present section defaults to enabled; omission preserves existing explicit execution). `save_after_each_step` defaults to `true` within an enabled section and controls an additional settled-step snapshot, not mandatory admission/effect/pending/pause/terminal journals. `resume_on_start` defaults to `false`; when true, configured CLI or explicit Rust startup may reconstruct only a unique compatible prepared pause. `enabled: false` conflicts with either other flag set to true. These settings do not grant backend capability: retained memory is process-local, SQLite supports durable reopening, and unsupported backends/namespaces still reject task operations. See [persistence and reviewed recovery](@/docs/rust-api.md#persistence-and-reviewed-recovery-development-only).

### Automatic state and selected-skill entry

Common behavior remains declarative. Rust provides host adapters, ceilings, storage and authorized question/control delivery; it does not require a second state/skill execution loop. In a new ordinary input, an enabled state scope takes precedence before skill dispatch. Otherwise a selected autonomous skill starts its scope after semantic routing/clarification. An existing task always retains its actual owner, profile, shared counters and outer completion gates.

| Scoped field | Type/default | Meaning |
|---|---|---|
| `enabled` | Optional boolean; resolved default is `false` | Opts into automatic entry; explicit `false` prevents a new entry, not an outer task's enforcement |
| `profile` | Optional named profile | Selects top-level profile settings before inline overrides |
| `mode` | Optional scope mode | Use `state_until_exit` for a declaring-state subtree or `skill_until_complete` for a selected skill; incompatible scopes reject |
| `objective` | Optional nonempty string | Combines the configured objective with accepted input |
| `objective_template` | Optional template, mutually exclusive with `objective` | Renders once from accepted `input`/`user_input`, `objective`, `context`, `state` and selected `skill` metadata |
| `execution.strategy` | `model_led`, `lifecycle`, `skill` | Omission chooses `skill` for a skill entry, otherwise `lifecycle` with stages, otherwise `model_led`; explicit incompatible combinations reject |
| Limits, gates, validation, progress, HITL and persistence | Existing profile fields | Use the same host-enforced controller and capability checks as explicit tasks |

A state starts only when it handles actual input, including an admitted regenerating transition path, not on construction, ordinary restoration or arrival without response regeneration. The nearest explicit autonomy declaration owns the scope; an omitted child declaration inherits an enclosing declaration when normal state inheritance permits it. An explicit child declaration resolves against the selected profile/defaults; `inherit_parent: false` stops enclosing-state lookup. The declaring subtree, not the current leaf label, defines a `state_until_exit` boundary. Scope exit without eligible completion is incomplete. These structural state gates alone do not prove external ticket or artifact state; declare a host validator when business evidence is required.

```yaml
states:
  initial: troubleshooting
  states:
    troubleshooting:
      autonomy:
        enabled: true
        mode: state_until_exit
        objective: Resolve the issue or escalate when blocked.
        max_turns: 10
        completion:
          any: [{state: resolved}, {state: escalated}]
      transitions:
        - to: resolved
          when: The issue is resolved
        - to: escalated
          when: The issue requires escalation
    resolved: {}
    escalated: {}
```

A skill's scripted segment runs once under the default `skill` strategy. If gates remain unmet, bounded ordinary model/tool continuation uses its objective and prior results, not rerouting/replaying its completed steps. Explicit `model_led` or `lifecycle` strategies do not force the script. Ordinary skill requirements still apply to a scripted segment, including a prompt step producing its response. For example, this fragment requires the host to install the named source validator before build:

```yaml
autonomy:
  profiles:
    research:
      enabled: true
      max_turns: 12
      validation:
        checks:
          - id: verified_sources
            adapter: host.sources
            contract_version: 1
            config: {min_unique: 3}
      completion: {validator_passed: verified_sources}
skills:
  - id: investigate
    description: Investigate a research request
    trigger: The user requests a grounded investigation
    autonomy:
      profile: research
      mode: skill_until_complete
      objective_template: '{{ user_input }}'
    steps:
      - prompt: 'Investigate {{ user_input }} using the configured capabilities.'
```

These fragments use the agent's normal LLM configuration and explicit tool grants; the second also requires the actual Rust validator binding. Unknown adapters, inadequate requested guarantees and missing capabilities reject rather than downgrade. No filesystem, command, todo or interactive tool is universally required.

Embedded hosts inspect the last exact operation through `automatic_task_result()` and resume/control the same runner through `automatic_task_operation(...)` or `automatic_task_runner()`. Do not answer a pending task with a fresh `chat()` call. `chat_stream_events()` includes bounded default-redacted `AgentStreamEvent::Task` observations and one authoritative dispatch `Final`; its task status metadata distinguishes pause from completion. Exact pending/recovery data is trusted-host data, not an event export. Volatile pause is valid while its owner lives; durable preparation needs an explicit compatible store and restore host, not merely a YAML flag. Development task commands, `run --plain` and the interactive TUI service these retained controls; typed task evaluation and redacted reports consume the same acknowledged results. See the [development task CLI](@/docs/cli.md#development-task-cli).

## Agent Identity

These fields define who your agent is.

### `name`

The agent's display name. Used in logs, session metadata, and built-in context.

| Detail | Value |
|--------|-------|
| **Type** | `string` |
| **Required** | yes |

```yaml
name: CustomerSupportAgent
```

### `version`

Semantic version string for the agent definition.

| Detail | Value |
|--------|-------|
| **Type** | `string` |
| **Default** | `"1.0.0"` |

```yaml
version: "2.1.0"
```

### `description`

A short description of what the agent does. For documentation only - not sent to the LLM.

| Detail | Value |
|--------|-------|
| **Type** | `string` |
| **Default** | `null` |

```yaml
description: "Multi-branch customer support agent with state routing"
```

### `system_prompt`

The base system prompt sent to the LLM on every turn. Supports full Jinja2 template syntax (`{{ }}`, `{% if %}`, `{% for %}`). Templates are rendered before the LLM sees the prompt.

| Detail | Value |
|--------|-------|
| **Type** | `string` |
| **Required** | yes |

```yaml
system_prompt: |
  You are a support assistant for Acme Corp.
  Customer: {{ context.user.name | default('Guest') }}

  {% if context.user.tier == "vip" %}
  VIP CUSTOMER - provide premium, detailed support.
  {% else %}
  Be helpful and concise.
  {% endif %}
```

### `max_iterations`

Maximum LLM call + tool iterations per ordinary chat turn. Source-aware autonomous tasks enforce an explicitly declared value but do not apply this implicit default as a task-loop cap.

| Detail | Value |
|--------|-------|
| **Type** | `u32` |
| **Default** | `10` for ordinary chat; source-aware task omission has no root loop cap |

When active reasoning has an explicitly declared `reasoning.max_iterations`, its finite task limit also applies. A typed `AgentSpec` has already materialized defaults; `AgentBuilder::from_spec` conservatively retains those numeric limits unless the host supplies an explicit task iteration policy. YAML source-aware construction keeps omission distinct from an explicit `10` or `5`. In the development checkout, use [validated Rust edits](@/docs/rust-api.md#editing-a-prepared-declaration) to keep that distinction when changing names or binding paths.

```yaml
max_iterations: 20
```

### `max_context_tokens`

Maximum estimated tokens in the assembled prompt. When exceeded, `error_recovery.llm.on_context_overflow` kicks in. Development task requests and instruction-bearing requests also check the final prompt-protocol additions or native tool definitions before dispatch; an oversized request is rejected before provider retry or fallback. The estimate is not an exact provider tokenizer or a guarantee about provider-internal overhead. Ordinary chat without host-bound instructions retains its existing protocol-budget behavior.

| Detail | Value |
|--------|-------|
| **Type** | `u32` |
| **Default** | `128000` |

```yaml
max_context_tokens: 128000
```

### `attachments.images` {#image-policy}

Optional limits for [Rust image turns](@/docs/rust-api.md#image-turns) and [interactive attachments](@/docs/cli.md#image-drafts). Omission leaves text agents unchanged. The CLI requires this section plus an eligible interactive host and explicit disclosure consent. YAML cannot select files or grant a model permission. A Rust host must explicitly authorize a registered main response binding. These settings can only narrow the host and framework ceilings.

```yaml
attachments:
  images:
    retention: turn
    max_images: 2
    max_bytes: 4194304
```

| Field | Type and default | Meaning |
| --- | --- | --- |
| `retention` | string, `turn` | `turn` and `session` retain originals only in memory. `persistent` allows explicit session saves on a host that has enabled storage. |
| `store.kind` | required for `persistent` only | `session` for an atomic binary commit with the session, or `external` for a registered attachment store. |
| `store.name` | required only for `external` | Logical name (1–48 ASCII letters, digits, underscores or hyphens). Not a path, bucket or credential. |
| `persistent.max_images` | positive integer, `32` | Distinct retained originals per saved session; repeated positions still count individually for requests. |
| `persistent.max_total_bytes` | positive integer, `67108864` | Total retained original bytes; the host also controls storage quotas. |
| `persistent.ttl_seconds` | positive integer, `604800` | Absolute lifetime from initial persistence. Saving under another name, restoring or reusing does not renew it. |
| `session.max_images` | positive integer, `32` | Maximum retained images. Session settings require `retention: session`. |
| `session.max_total_bytes` | positive integer, `67108864` | Total retained original bytes. No silent eviction. |
| `session.ttl_seconds` | positive integer, `1800` | Lifetime from initial retention; selecting a reference does not extend it. |
| `max_images` | positive integer, `8` | Number of submitted image parts. |
| `max_bytes` | positive integer, `10485760` | Original bytes per image. |
| `max_total_bytes` | positive integer, `33554432` | Sum of original image bytes in the turn. |
| `max_pixels` | positive integer, `16000000` | Width times height per image. |
| `max_dimension` | positive integer, `8192` | Longest side in pixels. |

For example, to opt into shorter-lived originals:

```yaml
attachments:
  images:
    retention: session
    session: { max_images: 8, max_total_bytes: 33554432, ttl_seconds: 600 }
```

For [explicit restart reuse](@/docs/cli.md#saved-images), use a private file-backed database. This is a configuration excerpt:

```yaml
storage: { type: sqlite, path: ./data/sessions.db }
attachments:
  images:
    retention: persistent
    store: { kind: session }
    persistent: { max_images: 32, max_total_bytes: 67108864, ttl_seconds: 604800 }
```

For a separate object store, replace the `store` line with `store: { kind: external, name: media }` and install `media` on the host. The `session` settings block is not valid with `persistent`. Before saving, unsaved originals are still volatile and bounded to 30 minutes. Persistent sessions allow up to 4,096 placements. These deadlines are independent of general session or fact retention.

The earlier of the saved expiry and the current TTL measured from first persistence wins. Expired originals may still be listed, but do not consume `persistent.max_images` or `persistent.max_total_bytes`. A new attachment is a new original, not a replacement for a historical position. When saving a mix of live and expired originals, review the exclusions. If none remain, choose text-only explicitly or cancel. See [saved images](@/docs/cli.md#saved-images) for draft and deletion behavior.

Numeric defaults are also framework maxima. The supported inputs are static PNG and JPEG. The OpenAI adapters additionally limit the encoded request to 48 MiB. The runtime estimates image context occupancy from source dimensions, not Base64 text length. That estimate is not a pricing guarantee. Unsupported retention and store options fail validation.

Use `AgentBuilder::from_yaml`, `from_yaml_file` or `PreparedAgentSpec::from_yaml_strict` for the full declaration. Preserve it with `from_prepared_spec` or `into_complete_parts`. The legacy `into_parts` projection contains only the text schema and loop policy. `AgentSpec::from_yaml_strict` and loaders returning only the legacy schema reject the new section.

### `metadata`

Arbitrary JSON metadata. The CLI reads `metadata.cli` for display settings.

| Detail | Value |
|--------|-------|
| **Type** | `object` |
| **Default** | `null` |

```yaml
metadata:
  cli:
    welcome: "=== My Agent ==="
    hints:
      - "Try: Hello!"
      - "Try: Help me with my order"
    show_tools: true
    show_state: true
    show_timing: false
    streaming: true
    prompt_style: with_state   # simple | with_state
    disable_builtin_commands: false
    theme: one-dark            # dark | light | one-dark | catppuccin-mocha | dracula | tokyo-night | vscode-dark | nord | gruvbox-dark | one-half-light | github-light
    hitl:
      style: prompt            # prompt | auto_approve | auto_reject
      show_context: true
```

---

## LLM Configuration

Use the [1.3 provider support matrix](@/docs/providers.md#provider-support-in-1-2-development) to check the request path and available Rust clients for a preset.

### Single LLM - `llm` (shorthand)

Use one flat `llm` object for a single provider. Specify both `provider` and `model` in that object. Omitting the entire block without a named registry selects the legacy Rust default (`openai` / `gpt-4`), a [retired OpenAI API model](https://developers.openai.com/api/docs/deprecations/). Use an explicit, available model instead. With `llms`, the selector chooses a registered alias.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `provider` | `string` | required | Provider identifier in the inline configuration |
| `model` | `string` | required | Model name in the inline configuration |
| `temperature` | `f32` | omitted for OpenAI, explicit Messages, Messages-compatible and Ollama Cloud, `0.7` for default Anthropic and existing compatible/legacy paths | Sampling temperature. Explicit values follow the selected endpoint and model. |
| `max_tokens` | `u32` | provider default when omitted; required for Anthropic and Messages-compatible generation | Maximum output tokens. Decisions accepts no output limit. |
| `top_p` | `f32` | `null` | Nucleus sampling |
| `base_url` | `string` | `null` | API base where supported. Required for `openai-compatible` and `anthropic-compatible`. |
| `api_key_env` | `string` | `null` | Env var holding the API key (overrides provider default) |
| `timeout_seconds` | `u64` | `null` | Request timeout in seconds |
| `reasoning` | `bool` | `null` | Enable extended thinking / reasoning mode |
| `reasoning_effort` | `string` | `null` | Model-specific effort. Responses sends `reasoning.effort`; Chat uses `reasoning_effort`. See [Terra and Luna](@/docs/providers.md#openai). |
| `protocol` | `string` | omitted | OpenAI defaults to Chat and also accepts `responses` for generation or `decisions` for routing. OpenAI-compatible uses Chat. Anthropic and Messages-compatible use Messages. |
| `provider_options` | object | omitted | Chat request extensions, OpenRouter `provider` and `reasoning`, Responses `reasoning`, Messages `thinking` / `output_config.effort`, or native Ollama options. Conflicts and reserved fields are rejected. |
| `reasoning_budget_tokens` | `u32` | `null` | Max token budget for reasoning |
| `function_calling` | `bool` | `null` | `false` disables native selection; `true` opts compatible Chat or Messages endpoints into native selection where supported. |
| `tool_choice` | `auto`, `required`, `none`, or `{ specific: ID }` | `null` | [Tool selection](#tool-choice) depends on the preset. Omission exposes no tools on Ollama Cloud. |
| `vision` | `bool` | `null` | Override `supports(Vision)` for this provider |
| `json_mode` | `bool` | `null` | Override `supports(JsonMode)` for this provider |
| `num_ctx` | `u32` | `null` | Local Ollama context window declaration, currently omitted from chat requests |
| `keep_alive` | `string` or `number` | `null` | Local Ollama keep-alive declaration, currently omitted from chat requests |
| `num_gpu` | `i32` | `null` | Local Ollama GPU layer declaration, currently omitted from chat requests |
| `declared_pricing` | object | `null` | Host-audited priced capability for the explicit Rust task API; omitted means no built-in hard-priced binding |
| *(any other key)* | | | Captured as a provider extra. Transmission depends on the selected backend. |

```yaml
llm:
  provider: openai
  model: gpt-6.1-terra
  protocol: responses
  reasoning_effort: low
  max_tokens: 4000
```

Capability overrides (`function_calling`, `vision`, `json_mode`) inform framework checks, not model parameters. They cannot implement a missing native operation. Check the [adapter’s tool-choice support](@/docs/providers.md#tool-choice-support). Terra requires Responses for native functions. Luna can use native Chat functions with `reasoning_effort: none`. [Chat model and option support](@/docs/providers.md#first-party-chat-completions-development)

For a local Ollama daemon, move a legacy `num_ctx` declaration to `provider_options.options.num_ctx` to send it on the wire. Model retention uses `provider_options.keep_alive`. [Local Ollama option mappings and YAML example](@/docs/providers.md#migrating-local-ollama-options)

Additional YAML keys are captured in an `extra` map. The selected backend determines their effect. OpenAI and OpenAI-compatible presets send ordinary Chat through the SDK, including configurations with the legacy `openai_enable_web_search` flag. That flag alone leaves the hosted search tool out of the request. The xAI backend includes `search_parameters` in blocking chat requests and omits the field when streaming. The granted built-in `web_search` tool uses the framework’s own policy, approval and execution path. [Provider options and transport settings](@/docs/providers.md#extra-parameters)

OpenRouter accepts gateway routing under `provider_options.provider` and explicit reasoning under `provider_options.reasoning`. For OpenRouter, set the boolean `parallel_tool_calls` once in `extra_body` or `provider_options` to control parallel tool calls. Omission leaves the wire field absent. The top-level legacy `reasoning_effort` keeps its historical validation and omission. When replaying a native tool turn with private reasoning, configure one provider route with fallback disabled and use the exact model ID. [OpenRouter setup and limits](@/docs/providers.md#openrouter)


```yaml
# Reasoning model with timeout
llm:
  provider: openai
  model: gpt-6.1-terra
  protocol: responses
  reasoning_effort: medium
  timeout_seconds: 120
```

```yaml
# Local Ollama with explicit nucleus sampling
llm:
  provider: ollama
  model: llama3.1
  top_p: 0.9
```

```yaml
# Declare capabilities for a compatible local server
llm:
  provider: openai-compatible
  model: qwen3:8b
  base_url: http://localhost:11434/v1
  function_calling: true
  json_mode: true
```

### Declared pricing {#declared-pricing-development-only}

A provider's optional `declared_pricing` object prepares a hard-priced capability; it does not enable YAML task execution. Its model/endpoint and server-enforced token ceilings must be verified by the trusted host, and prices must conservatively cover every supported billable token class. This is separate from floating-point `observability.cost` estimates. See the [provider/request-class inventory](@/docs/providers.md#declared-priced-task-capabilities-development-only) before selecting an adapter.

| Field | Type | Default | Contract |
|---|---|---|---|
| `schedule_id` | string | required | Nonempty host version of the audited schedule; numeric content is also pinned |
| `model` | string | required | Exact configured model |
| `endpoint` | string | required | Exact normalized HTTP(S) base endpoint; credentials, query strings and fragments are forbidden |
| `server_input_token_limit` | positive `u32` | required | Audited maximum billable input tokens, including framing/native history/tool schemas |
| `server_output_token_limit` | positive `u32` | required | Audited maximum total output tokens, including hidden reasoning |
| `input_micro_usd_per_million` | `u64` | required | Maximum input micro-USD rate per million tokens, not a floating-point estimate |
| `output_micro_usd_per_million` | `u64` | required | Maximum output micro-USD rate per million tokens |
| `request_fee_micro_usd` | `u64` | `0` | Complete fixed fee per upstream request |
| `max_internal_attempts` | positive `u32` | `1` | Total upstream attempts including the first; separate managed retries reserve separately |
| `complete_usage` | bool | `false` | Host audit of complete usage-reporting semantics; false retains the full upper bound |

The following is fictional configuration syntax, not a current model price or proof of an endpoint's limits. Do not copy its ceilings into a production contract without auditing the actual server.

```yaml
llm:
  provider: openai-compatible
  model: audited-model
  base_url: https://model.example.invalid/v1/
  max_tokens: 2048
  declared_pricing:
    schedule_id: host-audit-v1
    model: audited-model
    endpoint: https://model.example.invalid/v1/
    server_input_token_limit: 64000
    server_output_token_limit: 8192
    input_micro_usd_per_million: 2500000
    output_micro_usd_per_million: 10000000
    request_fee_micro_usd: 0
    max_internal_attempts: 1
    complete_usage: false
```

This object is host configuration, not model-supplied authority: model-generated children in hard-priced tasks must use the spawner's authoritative shared providers and cannot install their own prices. The adapter reserves the complete ceilings rather than guessing the current prompt's token count. Effective configuration still needs an explicit output limit within the audited ceiling. With a hard-priced task, unknown extras, arbitrary `extra_body`, unbounded native services and unbounded internal retries are rejected before dispatch. Matching complete unary/native usage may release unused commitment. Google streams may settle complete terminal usage after normal EOF; streams without that receipt, incomplete usage and multi-attempt contracts retain the bound. Ordinary calls without a hard-priced task keep their existing extra-parameter behavior.

### Tool choice

`tool_choice` is opt-in and never grants a tool. Provider-visible schemas are derived only from the current top-level grant and any state-level narrowing, and every returned call still passes through registry resolution, policy, HITL, final admission, resource locking, rate admission, execution, and evidence.

| `tool_choice` | Meaning for this provider decision |
|---|---|
| Omitted or `null` | No explicit policy. Use prompt JSON where allowed. Ollama Cloud exposes no tools in this case. |
| `auto` | Let the model select from granted tools. Use native selection when supported, otherwise prompt selection where allowed. |
| `required` | Require at least one effective tool call. |
| `{ specific: ID }` | Require the named canonical ID, which must already be in the effective grant. |
| `none` | Expose no tool definitions or instructions and do not parse model text as a call. |

**Local and Cloud Ollama differ.** Local `ollama` uses prompt tools. `ollama-cloud` requires explicit `auto` for tools, allows at most one call per response and rejects `required` and `specific`. It never treats tool-shaped text as a request. See [tool choice by preset](@/docs/providers.md#tool-choice-support).

```yaml
llm:
  provider: openai
  model: gpt-6.1-terra
  protocol: responses
  reasoning_effort: low
  tool_choice: required

tools:
  - calculator
```

```yaml
llm:
  provider: openai
  model: gpt-6.1-terra
  protocol: responses
  reasoning_effort: low
  tool_choice:
    specific: random

tools:
  - random
```

These OpenAI examples require a compatible model and protocol. Google supports native `auto` only. When the runtime enforces `required` or `specific` through prompt JSON, a second non-compliant response fails the turn after one corrective retry.

First-party Messages checks native choice against the selected model and thinking mode. Messages-compatible uses native tools after explicit `function_calling: true`. See [Messages configuration](@/docs/providers.md#first-party-messages-development).

The normal Google path is a first-party GenerateContent adapter. With native `auto`, it retains Gemini's opaque `thoughtSignature`, original model-part order, and call/result correlation across the current tool loop. Signed history does not grant tools and is never parsed recursively as additional calls. Current signed exchanges are kept as an atomic memory group; if that group cannot fit the configured memory or context budget, the turn fails instead of truncating the signature or silently expanding the limit.

Google tool input schemas are sent through `parametersJsonSchema` and must describe an object. Function results are wrapped in an object as `{name, content}` so object, scalar, array, boolean, null, and plain-text outputs remain valid `functionResponse.response` values. Google `extra_body` is intentionally restricted: `contents`, `systemInstruction`, `tools`, and `toolConfig` are runtime-owned, and unsupported top-level fields are rejected. The first-party Google adapter does not implement `resilient_*`; use `error_recovery` for ordinary transport/API failures. Native-history and local protocol-integrity errors remain terminal.

With explicit `tool_choice`, `chat_stream()` buffers the provider decision before emitting committed text or existing runtime tool events. The framework does not expose a separate provider-native streaming tool-call API in v1.

#### Keep a JSON proposal as data {#json-proposals}

Use `tools: []` to grant no ordinary tools. To keep a proposed call as text, also use `tool_choice: none`. For example, the following declaration targets local Ollama. Replace `local` with an installed model before running against that service.

```yaml
name: Proposals
system_prompt: "Return one JSON object proposing an action for review."
llm:
  provider: ollama
  model: local
  tool_choice: none
tools: []
```

To compare both settings without contacting a provider, run `cargo run --bin ordinary-turns` in `examples/rust/custom-llm`. The scripted provider supports prompt tools. It returns one of these bodies and sends a different reply if called again.

- The tool body is `{"tool":"echo","arguments":{"message":"probe"}}`.
- The action body is `{"action":"suggest","choice":"blue"}`.

| First body | `tools` | `tool_choice` | Model entries | First body kept | Echo record (`executed`, `success`) |
|---|---|---|---:|---|---|
| Tool | `[]` | omitted | 2 | No | `false, false` |
| Tool | `[echo]` | omitted | 2 | No | `true, true` |
| Tool | `[]` | `none` | 1 | Yes | No record |
| Tool | `[echo]` | `none` | 1 | Yes | No record |
| Action | `[]` | omitted | 1 | Yes | No record |

On this prompt path `null` matches omission. Explicit `auto` is different. With no grant, the tool proposal fails the active choice check before the executor. The sample input then has one provider entry, no successful response and no tool record. With a grant and prompt fallback, `auto` can use the tool. A native-only adapter can keep the same plain JSON as text.

These counts describe the scripted replies. A denied call can still cost a follow-up model request. Model entries alone do not establish HTTP attempt counts or charges. For streaming, consume the [final dispatch result](@/docs/rust-api.md#ordinary-stream-inputs) once and [validate its content](@/docs/rust-api.md#json-as-data).

### Named LLMs - `llms`

Define multiple named LLM configurations when you need different models for different roles (routing, summarization, evaluation).

```yaml
llms:
  default:
    provider: openai
    model: gpt-6.1-terra
    protocol: responses
    reasoning_effort: low
  router:
    provider: openai
    model: gpt-6-luna
    reasoning_effort: none
  fallback:
    provider: ollama
    model: llama3
```

### LLM Selector - `llm` (role map)

When `llms` is used, `llm` becomes a role map that assigns named LLMs to framework roles.

| Role | Description |
|------|-------------|
| `default` | Main LLM for conversation |
| `router` | Fast LLM for routing, detection, extraction, transition evaluation |

```yaml
llm:
  default: default
  router: router
```

### Hierarchical auxiliary routing (1.1)

Hierarchical auxiliary routing is supported in 1.1. Values are literal aliases in the existing `llms` registry, not provider configurations or references to other roles.

<a id="model-selection-diagnostics"></a>

[Explain selections](@/docs/cli.md#explain-llms) to compare a local override with the role, group, router and main defaults. Read the source path as well as the model: different aliases can name the same model. State response and skill prompt models are separate from transition and skill selection roles.

```yaml
llm:
  default: main
  router:
    default: fast
    state:
      transition: precise
    skills:
      selection: classifier
    process:
      default: fast
      extract: structured
    reasoning:
      default: precise
      selection: fast
      planning: planner
```

For each auxiliary call, selection is **explicit local alias → role leaf → group.default → router.default → llm.default**. A local selector covering several operations still overrides all of them: for example, `reflection.evaluator_llm` covers decision and evaluation, and `aggregation.synthesizer_llm` covers synthesis, vote extraction, and tie-breaking. Omit that local selector to separate the leaf models.

Every group below supports an optional `default`. Groups are mappings, not scalar shortcuts.

| Group | Role leaves |
|-------|-------------|
| `state` | `transition`, `extract` |
| `skills` | `selection` |
| `tools` | `condition` |
| `process` | `detect`, `extract`, `sanitize`, `transform`, `validate` |
| `disambiguation` | `detection`, `skip`, `clarification`, `parse`, `confirmation`, `confirmation_parse`, `response` |
| `reasoning` | `selection`, `planning`, `reflection_decision`, `reflection_evaluation` |
| `memory` | `summarize`, `merge`, `facts`, `relationships` |
| `context` | `summarize` |
| `orchestration` | `routing`, `handoff`, `speaker`, `consensus`, `synthesis`, `vote`, `tiebreak`, `summary` |
| `hitl` | `message` |
| `spawner` | `generation`, `repair` |
| `web` | `extract` |
| `evaluation` | `response`, `facts` |

`disambiguation.skip` covers the existing social, previous-question, complete-response, and custom-condition checks. `orchestration.vote` covers both serial and parallel extraction. Role configuration does not enable a feature or introduce additional model calls. Main/state responses, skill prompt steps, state action prompts, plan execution, and reflection rewriting retain their existing model selection.

- Omitted/null/scalar `router` retains legacy subsystem selection and missing-alias behavior. A mapping, including `{}`, opts into the new resolution contract. Scalar `fast` and `{ default: fast }` are not universally equivalent legacy configurations.
- Omitted/null tree defaults, groups, and leaves inherit; null does not disable a feature. Unknown keys, incorrect types, and empty/whitespace-only tree aliases fail.
- All explicit tree aliases must exist, even for inactive roles. Reachable local aliases are validated against the actual host/fixture/inherited registry before consumers or declared child topology are constructed. Aliases are not trimmed or lowercased.
- An invalid selected alias is a configuration error, not a reason to try a parent default. Provider execution failures retain subsystem recovery; inheritance is not a retry/fallback chain.
- An explicit local `llm: router` means the literal registry alias. Omission is retained separately in detection, extraction, semantic tool conditions, and generated approval text. Explicit null is rejected in these four local fields.
- Host custom transition evaluators are not replaced. An explicit transition leaf conflicts with a custom evaluator; hierarchy with custom evaluation and semantic parallel transitions is rejected. Deterministic parallel transitions and legacy behavior remain supported.
- Shared children own their routing settings. Child hierarchy replaces rather than merges the parent tree. A legacy child of a hierarchy parent does not inherit the parent hierarchy; omitted router in a legacy-parent/legacy-child pair retains historical scalar mapping inheritance.

Hierarchy child session snapshots store the already-loaded skill definitions inline in a persistence-only spec copy. Original YAML and retained source references are not rewritten; inherited aliases are not materialized into locals. Fresh restore does not reread those external skill files. Retained child routing mismatches fail before session/topology mutation, using prepared configuration rather than current disk content. Prompt-only differences do not trigger routing hot-swap. Other external resources and provider availability remain host responsibilities. Legacy reference-only snapshots retain their existing file dependencies.

### Supported Providers

The `provider` field selects a preset. The table shows default framework paths, not a guarantee of model access. Compatibility backends use the external `llm` crate. Check [request paths and legacy options](@/docs/providers.md#provider-support-in-1-2-development) and [streaming fallback limits](@/docs/providers.md#streaming-and-fallback) before switching.

| Provider | `provider` value | API key variable | Default path and limits |
|----------|-----------------|-----------------|-------|
| OpenAI | `openai` | `OPENAI_API_KEY` | First-party Chat SDK |
| Anthropic | `anthropic` | `ANTHROPIC_API_KEY` | First-party Messages SDK; positive `max_tokens` required |
| Messages-compatible | `anthropic-compatible` | Optional via `api_key_env` | First-party Messages SDK; explicit base URL and positive `max_tokens` required |
| Google | `google` | `GOOGLE_API_KEY` | First-party GenerateContent adapter |
| OpenRouter | `openrouter` | `OPENROUTER_API_KEY` | First-party gateway SDK |
| Ollama | `ollama` | None | First-party local SDK; prompt tools |
| Ollama Cloud | `ollama-cloud` | `OLLAMA_API_KEY` | First-party Cloud SDK; opt-in single-tool calls |
| OpenAI-compatible | `openai-compatible` | Optional via `api_key_env` | First-party Chat SDK; explicit base URL required |
| Groq | `groq` | `GROQ_API_KEY` | Compatibility backend |
| DeepSeek | `deepseek` | `DEEPSEEK_API_KEY` | Compatibility backend; blocking only |
| xAI | `xai` | `XAI_API_KEY` | Compatibility backend; search parameters omitted in streams |
| Mistral | `mistral` | `MISTRAL_API_KEY` | Compatibility backend |
| Cohere | `cohere` | `COHERE_API_KEY` | [Legacy preset](@/docs/providers.md#cohere); no automatic migration |
| Phind | `phind` | `PHIND_API_KEY` | [Legacy preset](@/docs/providers.md#phind); no streaming, hosted availability unverified |

### `openai-compatible` Example

For a server implementing the required Chat Completions operations (such as LM Studio, vLLM, TGI, LocalAI or Ollama `/v1`), set the API base explicitly:

```yaml
# Each YAML document below is a separate alternative.
llm:
  provider: openai-compatible
  model: qwen3:8b
  base_url: http://localhost:11434/v1
  function_calling: true
  json_mode: true

---
# With authentication:
llm:
  provider: openai-compatible
  model: my-model
  base_url: http://my-server:8080/v1
  api_key_env: MY_SERVER_KEY
```

---

## State Machine

The `states` block defines a finite-state machine that controls conversation flow. The router LLM evaluates `when` conditions after each turn to decide transitions.

### `states` (top-level)

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `initial` | `string` | - | Name of the starting state (required) |
| `fallback` | `string` | `null` | State to enter after `max_no_transition` turns with no match |
| `max_no_transition` | `u32` | `null` | Turns without a transition before falling back |
| `regenerate_on_transition` | `bool` | `true` | Re-generate response in the new state after transitioning. When the target state is an orchestration state (`concurrent`, `group_chat`, `pipeline`, `handoff`, `delegate`) or has a non-`none` reasoning mode, the runtime re-enters the full dispatch path instead of using a plain LLM call - the correct handler activates in the same turn. |
| `global_transitions` | `list` | `[]` | Transitions checked from every state |
| `states` | `map` | - | Named state definitions |

```yaml
states:
  initial: greeting
  fallback: confused
  max_no_transition: 3
  global_transitions:
    - to: escalation
      when: "User is angry or asks for a manager"
      priority: 100
  states:
    greeting: { ... }
    confused: { ... }
    escalation: { ... }
```

### State Definition - `states.states.<name>`

Each state shapes the LLM's behavior for a phase of the conversation.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `prompt` | `string` | - | State-specific prompt (appended to system_prompt by default) |
| `prompt_mode` | `string` | `"append"` | How to combine with system_prompt: `append`, `replace`, `prepend` |
| `llm` | `string` | `null` | Override the LLM alias for this state |
| `tools` | `list` | *inherit* | Tool IDs available in this state. `[]` = no tools. Omit = inherit current grant. State tools can only narrow top-level `tools:` |
| `skills` | `list` | `[]` | Automatic skill-routing candidates. Parent and child lists are combined when `inherit_parent: true`; when the final effective list is empty, routing falls back to all agent skills. Omitted and explicit `[]` are currently equivalent. A non-empty list containing only unknown IDs yields no candidates. This is not a tool-style authorization boundary. |
| `max_turns` | `u32` | `null` | Auto-transition via `timeout_to` after this many turns |
| `timeout_to` | `string` | `null` | State to enter when `max_turns` is exceeded |
| `transitions` | `list` | `[]` | Transition rules (see below) |
| `on_enter` | `list` | `[]` | Actions on first entry |
| `on_exit` | `list` | `[]` | Actions when leaving |
| `on_reenter` | `list` | `[]` | Actions when returning (replaces `on_enter` on subsequent visits) |
| `extract` | `list` | `[]` | Extract structured values from user input into context |

```yaml
states:
  initial: greeting
  states:
    greeting:
      prompt: |
        Welcome the customer warmly.
        Ask how you can help them today.
      tools: []
      on_enter:
        - set_context:
            phase: "greeting"
      transitions:
        - to: helping
          when: "User describes an issue or asks a question"
```

### Transitions

Each transition defines a rule for moving between states.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `to` | `string` | - | Target state name. Prefix with `^` to escape to a root-level state from a sub-state |
| `when` | `string` | `null` | Natural-language condition evaluated by the router LLM |
| `guard` | `object` | `null` | Deterministic context check - fires instantly, no LLM call needed |
| `auto` | `bool` | `true` | Transition participates in automatic transition evaluation |
| `priority` | `u32` | `0` | Higher priority transitions are evaluated first |
| `cooldown_turns` | `u32` | `null` | Minimum turns before this transition can fire again |
| `timing` | enum | `post_response` | `post_response`, `pre_response`, or `parallel`; `parallel` requires speculative state transitions and response-independent conditions |
| `requires_response` | `bool` | `false` | Set true when the condition needs the assistant response text; rejected with non-post-response timing |
| `run_extractors` | `bool` | `false` | Run current-state extractors for this pre-response transition and stage their values until the transition commits |

```yaml
transitions:
  # LLM-evaluated transition
  - to: technical_support
    when: "User mentions login problems, errors, or bugs"

  # Deterministic guard transition (no LLM call)
  - to: complete
    guard:
      context:
        user.verified:
          eq: true
    priority: 10

  # Escape to root-level state from inside a sub-state
  - to: "^escalation"
    when: "Problem is too complex or user is frustrated"

  # Optional runtime-optimized transition. This is safe only because the guard
  # reads context and does not need the assistant response.
  - to: billing
    guard:
      context:
        request.topic:
          eq: billing
    timing: pre_response
    requires_response: false
```

Guard expressions support:
- `exists: true` / `exists: false` - check if a context key is set
- `eq: <value>` - exact match
- `in: [val1, val2]` - value is one of the listed items

### Sub-States (Hierarchical)

Any state can contain its own `initial` and `states` block, creating a nested state machine. Entering the parent automatically enters its `initial` sub-state. Sub-states inherit the parent's prompt.

```yaml
states:
  initial: troubleshooting
  states:
    troubleshooting:
      prompt: "You are troubleshooting a technical issue."
      initial: diagnosing
      states:
        diagnosing:
          prompt: "Ask questions to understand the problem."
          max_turns: 5
          timeout_to: "^escalation"
          transitions:
            - to: fixing
              when: "Enough information to suggest a fix"
        fixing:
          prompt: "Suggest a step-by-step solution."
          transitions:
            - to: "^resolved"
              when: "User confirms the fix worked"
            - to: diagnosing
              when: "Fix didn't work, need more info"
    resolved:
      prompt: "Summarize what was done."
    escalation:
      prompt: "Hand off to a specialist."
```

### Extract (Context from User Input)

States can extract structured values from user messages into context using the router LLM.

```yaml
states:
  states:
    collect_name:
      prompt: "Ask the user for their name."
      extract:
        - key: user.name
          description: "The user's name"
      transitions:
        - to: collect_email
          guard:
            context:
              user.name:
                exists: true
```

### Lifecycle Actions

`on_enter`, `on_exit`, and `on_reenter` accept a list of actions.

```yaml
on_enter:
  - set_context:
      phase: "drafting"
      draft_version: 1
on_reenter:
  - set_context:
      draft_version: 2
on_exit:
  - set_context:
      drafting_completed: true
```

### Orchestration States

The framework supports five orchestration patterns. Each has a dedicated field on `StateDefinition` wired into the runtime.

| Pattern | State type field | Description |
|---------|-----------------|-------------|
| **Router** | `delegate` | `delegate` states + LLM-evaluated `when` transitions. The existing transition evaluator does the routing. |
| **Pipeline** | `pipeline` | Sequential agent chain with optional per-stage input templates. Runs in one `chat()` call. |
| **Concurrent** | `concurrent` | Parallel agent execution with aggregation strategies. Runs in one `chat()` call. |
| **Group Chat** | `group_chat` | Multi-agent conversation with turn management and termination detection. Runs in one `chat()` call. |
| **Handoff** | `handoff` | LLM-directed agent-to-agent control transfer. Runs in one `chat()` call. |

All five patterns are also available as [orchestration tools](@/docs/yaml-reference.md#orchestration-tools) for LLM-decided coordination at runtime. `delegate`, `concurrent`, `group_chat`, `pipeline`, and `handoff` are mutually exclusive on a state.

All orchestration states require a `spawner:` section with `auto_spawn` so the referenced agents exist in the registry at startup. See [Spawner](@/docs/yaml-reference.md#spawner-dynamic-agent-spawning) for setup.

#### `delegate`

Forward all user messages to a registry agent. The parent's transition evaluator watches the delegate's responses and fires transitions when conditions match.

```yaml
states:
  initial: triage
  states:
    triage:
      prompt: "Determine what the user needs."
      transitions:
        - to: billing_help
          when: "User has a billing question"
    billing_help:
      delegate: billing              # agent ID from auto_spawn
      delegate_context: input_only   # input_only (default) | summary | full
      transitions:
        - to: triage
          when: "Issue resolved"
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `delegate` | `string` | - | Registry agent ID to forward messages to |
| `delegate_context` | `string` | `input_only` | Context passed to the delegate: `input_only` (just the message), `summary` (LLM-summarized history), `full` (recent messages) |

#### `concurrent`

Run multiple agents in parallel and aggregate their results. The state completes in one `chat()` call.

```yaml
    analyze:
      concurrent:
        agents: [fundamental, technical, sentiment]
        input: "Analyze the stock the user mentioned."
        timeout_ms: 30000
        aggregation:
          strategy: llm_synthesis
          synthesizer_llm: router
      transitions:
        - to: present
          auto: true
```

Agents can also carry weights for weighted voting:

```yaml
      concurrent:
        agents:
          - id: senior
            weight: 2.0
          - id: junior
            weight: 1.0
        aggregation:
          strategy: voting
          vote:
            method: weighted
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `concurrent.agents` | `list` | - | Agent IDs (strings) or weighted entries (`{id, weight}`) |
| `concurrent.input` | `string` | - | Jinja2 template for the input sent to each agent. `{{ user_input }}` is the user's message; `{{ context.<key> }}` accesses context manager values. When omitted, agents receive the raw user input directly. |
| `concurrent.timeout_ms` | `u64` | - | Per-agent timeout in milliseconds |
| `concurrent.min_required` | `u32` | - | Minimum agents that must succeed |
| `concurrent.on_partial_failure` | `string` | `proceed_with_available` | `proceed_with_available` continues with successful agents only, ignoring failures. `abort` fails the entire concurrent block if any agent fails. |
| `concurrent.aggregation.strategy` | `string` | - | `voting`, `llm_synthesis`, `first_wins`, or `all`. After joining, `first_wins` selects the first successful participant in declaration order, not the fastest reply. |
| `concurrent.aggregation.synthesizer_llm` | `string` | - | LLM alias for synthesis or vote extraction |
| `concurrent.aggregation.vote.method` | `string` | `majority` | `majority` (most common answer wins), `weighted` (uses agent `weight` values from the `agents` list; `- id: agent_a` defaults to weight 1.0, `- { id: agent_a, weight: 2.0 }` sets explicit weight), or `unanimous` (all agents must agree or tiebreaker applies). |
| `concurrent.aggregation.vote.tiebreaker` | `string` | `first` | `first` (deterministic, picks first response in agent order), `random` (random selection among tied answers), or `router_decides` (router LLM breaks the tie). |
| `concurrent.context_mode` | `string` | `input_only` | Parent conversation context forwarded to each agent: `input_only` (just the message), `summary` (LLM-summarized history), `full` (recent messages). When set, `{{ user_input }}` in `input` templates contains the enriched text. |

#### `group_chat`

Run a multi-agent conversation. Agents talk to each other in a shared thread until termination.

```yaml
    review:
      group_chat:
        participants:
          - id: architect
          - id: security
            role: "security reviewer"
        style: consensus
        max_rounds: 5
        termination:
          method: manager_decides
          max_stall_rounds: 2
      transitions:
        - to: approved
          when: "Consensus reached"
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `group_chat.participants` | `list` | - | Agent entries with `id` and optional `role` |
| `group_chat.style` | `string` | `brainstorm` | `brainstorm` (free-form discussion), `consensus` (same loop but router LLM checks agreement after each round), `debate` (structured pro/con with synthesizer), or `maker_checker` (create-review loop) |
| `group_chat.max_rounds` | `u32` | `5` | Maximum conversation rounds |
| `group_chat.timeout_ms` | `u64` | - | Total timeout for the entire conversation |
| `group_chat.termination.method` | `string` | `manager_decides` | `manager_decides` (stops on max_rounds or stall), `max_rounds` (runs exactly max_rounds rounds, stall detection disabled), or `consensus_reached` (router LLM checks agreement after each round). `style: consensus` also enables agreement checks. Only standalone `yes` or `no` (trimmed, ASCII case-insensitive) is valid; other replies fail the check with an error rather than continuing. |
| `group_chat.termination.max_stall_rounds` | `u32` | `2` | Stop if no new content for this many rounds |
| `group_chat.manager.method` | `string` | - | Turn order policy: `round_robin`, `random`, or `llm_directed`. `llm_directed` requires a router LLM configured in `llms`/`llm`. The selector must return one declared participant ID (trimmed, case-sensitive). Invalid replies return an error before the next speaker is called; there is no first-participant fallback. |
| `group_chat.manager.agent` | `string` | - | Registry agent ID that acts as the manager. For termination, return a single JSON object with exactly one `action`: `continue` or `end`. A `reason` is optional; invalid decisions return an error without another round. When set, the manager agent controls termination decisions (replaces stall detection when `termination.method: manager_decides`) and speaker selection (when `manager.method: llm_directed`). |
| `group_chat.debate.rounds` | `u32` | `3` | Fixed rounds for debate style |
| `group_chat.debate.synthesizer` | `string` | - | Agent ID that produces the final answer |
| `group_chat.maker_checker.max_iterations` | `u32` | `3` | Create-review loop limit |
| `group_chat.maker_checker.acceptance_criteria` | `string` | - | LLM-evaluated acceptance criteria. A standalone `APPROVED` (trimmed, ASCII case-insensitive) accepts the draft; other text is feedback. |
| `group_chat.maker_checker.on_max_iterations` | `string` | `accept_last` | `accept_last` (returns the last draft as the result), `escalate` (returns with `termination_reason: "escalated"`), or `fail` (returns an error). |
| `group_chat.input` | `string` | - | Jinja2 template for the topic sent to participants. `{{ user_input }}` is the user's message; `{{ context.<key> }}` accesses context values. When omitted, the raw user message is used as the topic. |
| `group_chat.context_mode` | `string` | `input_only` | Parent conversation context included in the topic: `input_only` (just the message), `summary` (LLM-summarized history), `full` (recent messages). When set, `{{ user_input }}` in `input` templates contains the enriched text. |

#### `pipeline`

Run agents sequentially in a single `chat()` call. Each stage can have a Jinja2 input template. Available template variables:

- `{{ previous_output }}` - output from the immediately previous stage
- `{{ original_input }}` - the user's original input
- `{{ user_input }}` - alias for `original_input` (consistent with concurrent templates)
- `{{ stages.<agent_id> }}` - output from any earlier stage by agent ID
- `{{ context.<key> }}` - values from the context manager (same as concurrent templates)

`{{ stages.<id> }}` lets later stages reference any earlier stage explicitly. Without it, the editor in a writer-reviewer-editor pipeline would only see the reviewer's feedback and lose the writer's original draft.

```yaml
    process:
      pipeline:
        stages:
          - writer
          - id: reviewer
            input: "Review this draft:\n{{ stages.writer }}\n\nOriginal: {{ original_input }}"
          - id: editor
            input: "Polish this content.\n\nDraft:\n{{ stages.writer }}\n\nFeedback:\n{{ stages.reviewer }}\n\nOriginal: {{ original_input }}"
        timeout_ms: 60000
      transitions:
        - to: done
          when: "Pipeline complete"
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `pipeline.stages` | `list` | - | Agent IDs (strings) or entries with `{id, input}` for per-stage Jinja2 templates |
| `pipeline.timeout_ms` | `u64` | - | Total pipeline timeout in milliseconds |
| `pipeline.context_mode` | `string` | `input_only` | Parent conversation context forwarded to the first stage: `input_only` (just the message), `summary` (LLM-summarized history), `full` (recent messages). Later stages access the enriched input via `{{ original_input }}`. |

Stage input templates and concurrent/group_chat `input` templates all support the same variables: `{{ user_input }}` for the user's message and `{{ context.<key> }}` for context manager values. Pipeline stages additionally have `{{ previous_output }}`, `{{ original_input }}`, and `{{ stages.<agent_id> }}`.

#### `handoff`

LLM-directed agent-to-agent control transfer. A router LLM evaluates each agent's response and decides whether to hand off to another specialist.

```yaml
    support:
      handoff:
        initial_agent: triage
        available_agents: [technical, billing]
        max_handoffs: 3
      transitions:
        - to: done
          when: "Issue resolved"
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `handoff.initial_agent` | `string` | - | Starting agent ID |
| `handoff.available_agents` | `list` | - | Agent IDs that can receive handoffs. The evaluator must return an explicit `action` of `stay` or an exact, case-sensitive candidate ID; names in explanatory text do not select recipients. See the [decision format](@/docs/concepts.md). |
| `handoff.max_handoffs` | `u32` | `5` | Maximum transfers, not agent turns. At zero the initial agent still answers. The last allowed recipient finishes (including after resume) without a further handoff decision or event. |
| `handoff.input` | `string` | - | Jinja2 template for the input sent to the initial agent. `{{ user_input }}` is the user's message; `{{ context.<key> }}` accesses context values. When omitted, the raw user message is forwarded directly. |
| `handoff.context_mode` | `string` | `input_only` | Parent conversation context forwarded to the initial agent: `input_only` (just the message), `summary` (LLM-summarized history), `full` (recent messages). Intra-chain handoffs still pass the previous agent's response as context. |

#### Orchestration Result Storage

After each orchestration call the runtime stores the full structured result in `context.orchestration`. Subsequent states can reference this data in prompt templates and guard conditions. Backward-compatible flat keys are also set so existing templates keep working.

| Pattern | `context.orchestration` fields | Backward-compatible key |
|---------|-------------------------------|------------------------|
| `delegate` | `type`, `agent`, `state`, `response`, `duration_ms` | `delegation.<id>.last_response` |
| `concurrent` | `type`, `result`, `strategy`, `agents[]` (per-agent `id`, `response`, `success`, `error`, `duration_ms`), `duration_ms` | `concurrent.result` |
| `group_chat` | `type`, `conclusion`, `transcript[]` (per-turn `speaker`, `round`, `content`), `rounds`, `termination`, `duration_ms` | `group_chat.conclusion` |
| `pipeline` | `type`, `result`, `stages[]` (per-stage `agent_id`, `output`, `duration_ms`, `skipped`), `duration_ms` | `pipeline.result` |
| `handoff` | `type`, `result`, `final_agent`, `handoff_chain[]` (per-handoff `from`, `to`, `reason`), `duration_ms` | `handoff.result` |

The same structure is attached to `response.metadata["orchestration"]` for CLI and hook consumers.

Example - accessing concurrent per-agent results in a follow-up state:

```yaml
    present_results:
      prompt: |
        Analysis results:
        {% for agent in context.orchestration.agents %}
        {{ agent.id }}: {{ agent.response }}
        {% endfor %}

        Strategy: {{ context.orchestration.strategy }}
```

Example - using group chat metadata in a follow-up state:

```yaml
    summary:
      prompt: |
        The discussion concluded after {{ context.orchestration.rounds }} rounds.
        Reason: {{ context.orchestration.termination }}
```

For group chat brainstorm and consensus styles, `response.content` contains the full formatted transcript (`[Round N] speaker: message`) rather than only the last speaker's final line. Debate and maker-checker styles are unaffected.

Actor-aware turns also expose structural identity context during inter-agent calls:

- `context.interaction.origin_actor_id` - original user, player, or customer actor when available
- `context.interaction.sender_agent_id` - immediate agent that forwarded or produced the current message
- `context.interaction.actor_id` - effective actor ID used for actor-scoped facts and relationship memory

This context is forwarded by registry sends, delegate states, concurrent states, group chat, pipeline stages, handoff chains, and orchestration tools.

---

## Skills

Skills are reusable multi-step pipelines triggered by natural language. The router LLM picks the right skill based on `trigger` matching. Skills are **stateless and single-shot**: the executor runs each step prompt as an isolated LLM call with no conversation history or memory.

### Inline Skill

| Field | Type | Description |
|-------|------|-------------|
| `id` | `string` | Unique skill identifier |
| `description` | `string` | What this skill does (shown to router) |
| `trigger` | `string` | Natural-language trigger condition |
| `steps` | `list` | Ordered list of `prompt` or `tool` steps |
| `disambiguation` | `object` | Optional skill-level disambiguation override (see [Skill-Level Disambiguation Override](#skill-level-disambiguation-override)) |
| `reasoning` | `object` | Optional skill-level reasoning override (see [Skill-Level Reasoning Override](#skill-level-reasoning-override)) |
| `reflection` | `object` | Optional skill-level reflection override |

Step prompts are rendered as Jinja2 templates with these variables:

| Variable | Type | Description |
|----------|------|-------------|
| `user_input` | `string` | The user's message (or enriched input after disambiguation) |
| `steps` | `list` | Previous step results. Access via `steps[N].result` and `steps[N].args` |
| `context` | `object` | Extra context passed to the executor (empty `{}` by default) |

> **Important:** If a step prompt does not reference `{{ user_input }}`, the LLM cannot see what the user said.

> **Note:** Skills are single-shot. After execution, the next user message goes through full routing - it does not return to the skill. Do not ask for "confirmation" or "reply with X" in step prompts. To collect parameters before execution, use `required_clarity` in the skill's `disambiguation` override.

```yaml
skills:
  - id: greeting
    description: "Greet users warmly"
    trigger: "When user says hello, hi, or greets"
    steps:
      - prompt: |
          The user greeted you: "{{ user_input }}"
          Respond with a warm, friendly greeting.
```

### Multi-Step Skill with Tools

Steps execute in order. Each step can reference previous results via `{{ steps[N].result }}`.

```yaml
skills:
  - id: daily_briefing
    description: "Give the user a personalized daily briefing"
    trigger: "When user asks for a daily briefing or morning update"
    steps:
      - tool: datetime
        args:
          operation: "now"
      - tool: random
        args:
          operation: "integer"
          min: 1
          max: 10
      - prompt: |
          Current date/time: {{ steps[0].result }}
          Energy score: {{ steps[1].result }}
          Create a short, cheerful daily briefing.
```

### External Skill File

Load a skill from a separate `.skill.yaml` file:

```yaml
skills:
  - file: skills/math_helper.skill.yaml
  - file: skills/weather_clothes.skill.yaml
  - id: inline_skill
    description: "..."
    trigger: "..."
    steps: [...]
```

A `.skill.yaml` file looks like:

```yaml
skill: math_helper
description: "Help with mathematical calculations"
trigger: "When user requests help with calculations or math"
steps:
  - prompt: |
      Extract ONLY the mathematical expression from: "{{ user_input }}"
  - tool: calculator
    args:
      expression: "{{ steps[0].result }}"
  - prompt: |
      User question: {{ user_input }}
      Result: {{ steps[1].result }}
      Explain the calculation in a friendly way.
```

> **Note:** All tools used by any skill must also be listed in the agent's top-level `tools` section.

---

## Tools

The top-level `tools` list declares the maximum set of tools the agent can use. The framework auto-injects tool names, descriptions, and argument schemas into the prompt - do **not** list them in `system_prompt`.

Omitting top-level `tools:` means no ordinary LLM-callable tools. `tools: []` also means no ordinary tools. Registering built-ins or MCP tools does not grant model access by itself; list each callable ordinary tool or view explicitly under top-level `tools:`. Feature-generated tools use the explicit grant settings described below.

YAML feature flags can also be registration and grant signals: `spawner.management_tools` grants selected agent management tools, `spawner.orchestration_tools` grants selected orchestration tools, and `persona.evolution.allow_llm_evolve: true` grants `persona_evolve`. These are explicit opt-ins, so they apply even when top-level `tools:` is omitted or empty.

### Simple String Form

Reference a built-in tool by name:

```yaml
tools:
  - calculator
  - datetime
  - echo
```

### Structured Form

```yaml
tools:
  - name: calculator
  - name: glob
  - name: grep
  - name: file_read
  - name: file_list
  - name: file_info
  - name: file_write
  - name: file_edit
  - name: patch
  - name: copy_path
  - name: move_path
  - name: delete_path
  - name: git_status
  - name: git_diff
  - name: diagnostics
  - name: command
  - name: ask_user
  - name: todo
  - name: sleep
  - name: web_fetch
  - name: web_search
```

### Built-in catalog

Read-only workspace discovery and inspection:

- `glob` - find paths by glob pattern with stable sorting and pagination
- `grep` - search text files with regex or literal matching
- `file_read` - read bounded UTF-8 text ranges from local files
- `file_list` - list directory entries with recursion, glob filters, and pagination
- `file_info` - inspect safe file metadata without reading contents

Read-only repository and host inspection:

- `git_status` - inspect repository status without shell access
- `git_diff` - inspect bounded unified diffs without shell access
- `diagnostics` - read compiler, linter, LSP, or editor diagnostics when a host provider is installed

Controlled mutation and validation:

- `file_write` - create or overwrite one file with atomic writes, dry-run review, and write-path policy
- `file_edit` - replace exact text with uniqueness/no-match checks, dry-run diff summaries, near-match hints, and read-before-write support
- `patch` - validate or apply bounded unified diffs with per-file policy checks, delete gating, and parent-directory policy
- `copy_path` - copy a file or directory with source/destination policy checks and explicit dry-run review
- `move_path` - move or rename a file or directory with source/destination policy checks and explicit dry-run review
- `delete_path` - delete a file or directory with recursive-delete gating and explicit dry-run review
- `command` - run exact allowlisted non-interactive argv commands with bounded output, redacted evidence, and explicit working directories

Interaction and session-local helpers:

- `ask_user` - ask the user a structured follow-up question through a host question handler
- `todo` - manage a session-local structured task list
- `sleep` - wait for a policy-bounded duration without shell access

Network and legacy built-ins:

- `web_fetch` - fetch public web content with scheme, redirect, DNS/IP, byte, output, cache, and optional extraction controls
- `web_search` - search through a host-provided provider and return bounded results; reports unavailable when no provider is installed
- `calculator`, `datetime`, `echo`, `json`, `math`, `random`, `text`, `template` - existing compute and text/data helpers
- `file` - compatibility aggregate file tool; new YAML should prefer split file tools above. Raw `.git` paths are blocked by file tools; use `git_status` or `git_diff` for repository inspection.
- `http` - raw HTTP API client for GET, POST, PUT, PATCH, DELETE, and HEAD requests. Use domain and method policy for API calls; use `web_fetch` when the goal is public page retrieval and text extraction.

See [Built-in Tools](@/docs/built-in-tools.md) for the complete 30-tool input, output, safety, policy, host-provider, and eval reference.

### Expanded built-in inputs

These inputs are generated into the model-facing tool schemas when the tool is granted. All outputs are bounded and include truncation metadata where applicable. Every built-in `max_results` value in this table must be a positive integer; generated schemas advertise a minimum of `1`, and runtime deserialization rejects zero.

| Tool | Required inputs | Optional inputs and defaults |
|------|-----------------|------------------------------|
| `glob` | `pattern` | `path: "."`, `max_results: 100`, `offset: 0`, `include_dirs: false`, `sort: path`, `max_output_chars: 20000` (development) |
| `grep` | `pattern` | `mode: regex`, `path: "."`, `include_glob`, `case_sensitive: false`, `output_mode: files_with_matches`, `context: 0`, `max_results: 250`, `offset: 0`, `max_file_size_bytes: 1048576`, `max_output_chars: 20000` |
| `file_read` | `path` | `start_line: 1`, `end_line`, `max_lines: 2000`, `max_bytes: 1048576` |
| `file_list` | `path` | `recursive: false`, `include_glob`, `exclude_glob`, `include_hidden: false`, `max_results: 200`, `offset: 0`, `sort: path` |
| `file_info` | `path` | `follow_symlinks: false` |
| `git_status` | none | `path: "."`, `include_untracked: true`, `max_results: 200` |
| `git_diff` | none | `path: "."`, `staged: false`, `paths: []`, `max_output_chars: 20000` |
| `diagnostics` | none | `path`, `severity: all` (`error`, `warning`, `info`, `hint`, `all`), `max_results: 200` |
| `ask_user` | `question` | `options: []`, `multi_select: false`, `allow_other: true`, `default`, `timeout_seconds` |
| `todo` | `operation` (`list`, `set`, `update`, `clear`) | `items` for `set`; `id`, `status`, `content`, and `active_form` for `update` |
| `sleep` | `duration_ms` | `reason`; default maximum is 30000 ms and trusted policy can change it with `config.max_duration_ms` plus `timeout_ms` |
| `file_write` | `path`, `content` | `overwrite: false`, `create_parent_dirs: false`, `dry_run: false` |
| `file_edit` | `path`, `old_text`, `new_text` | `replace_all: false`, `dry_run: false`, `max_replacements: 20` |
| `patch` | `patch` | `base_path: "."`, `dry_run: false`, `allow_new_files`, `allow_delete: false` |
| `copy_path` | `source_path`, `destination_path` | `overwrite: false`, `create_parent_dirs: false`, `dry_run: false` |
| `move_path` | `source_path`, `destination_path` | `overwrite: false`, `create_parent_dirs: false`, `dry_run: false` |
| `delete_path` | `path` | `recursive: false`, `dry_run: false` |
| `command` | `argv` preferred; `command` string is compatibility-only | `cwd: "."`, `env: {}`, `timeout_ms: 30000`, `max_output_chars: 20000`, `reason` |
| `web_fetch` | `url` | `prompt`, `max_chars: 20000`, `cache_ttl_seconds: 900` (`0` disables caching; positive representable values set storage-time lifetime without hit refresh; unrepresentable values fail before network access), `max_response_bytes: 1048576` per response including redirects, `max_redirects: 5` |
| `web_search` | `query` | `max_results: 5`, `include_domains: []`, `language`, `region`, `safe_search` (`off`, `moderate`, `strict`) |

All filesystem mutation tools execute by default. Set `dry_run: true` explicitly to validate or preview without changing the filesystem. Every actual mutation requires applicable write policy and either approval or an explicit trusted-policy exemption. Results use `mutation_performed` as the authoritative effect flag; `created`, `overwritten`, `copied`, `moved`, and `deleted` are true only when that action was performed. Patch application preflights every target and checks the preflight state again before applying; rollback attempts restore prior content only when doing so will not overwrite an observed external change. These attempts are not a general rollback guarantee, and partial external effects can remain after timeout, cancellation, cleanup failure, rollback conflict, or process/network activity. Recursive copy rejects symbolic links and destinations equal to or nested under the source. The v1 path contract assumes a host-owned workspace without concurrent untrusted external replacement of validated paths; runtime locks serialize framework-owned mutations but do not provide an OS filesystem sandbox.

For `file_edit` to show nearby mismatch context or existing file lines in its diff preview, configure a matching `read_paths`, `allowed_paths`, or `paths.allow` for `file_edit` itself. A separate `file_read` grant does not extend the edit tool's permission to disclose file content. Without that explicit read scope, the edit result reports only the text supplied in the request and asks for a re-read on mismatch. An actual edit is refused before writing when its effective `max_output_chars` is below 44 characters, because its minimal applied-effect receipt would not fit. Existing write authorization, unique matching, and read-before-write checks remain unchanged.

`ask_user` uses a host question handler, not HITL approval. Without a handler its implementation still executes and returns a structured unavailable response, using `default` when present. After initial policy checks, missing providers for `diagnostics`, `command`, and `web_search` are rejected by runtime availability preflight before HITL or implementation invocation and recorded with `executed: false`; availability is revalidated during final pre-lock admission after approval. An unavailable `web_search` does not automatically invoke `web_fetch`; the model can fetch only a separately known URL when `web_fetch` is also granted.

A [development Linux repository host](@/docs/cli.md#trusted-local-commands-development-linux-cli) may install operator-reviewed local argv execution; repository YAML cannot enable it. The following describes the default policy.

`command` is not a shell. Granting the tool is not enough: the command policy must include an exact `allowed_commands` argv entry or a `command_templates` entry before the built-in can execute. `commands.allow` is legacy command-name matching and does not replace the exact argv allowlist.

### Bounded search pages (development) {#discovery-pages}

`grep`, `glob` and `file_list` apply the zero-based `offset` before sizing the returned page. Use a non-null `next_offset` for the next request with the same path, query and ordering. Every call checks permissions and scans again. Restart from zero after input or policy changes. A page that cannot fit one complete item and its JSON structure fails explicitly.

- `max_results` limits the page to at most 400 grep rows, 200 glob paths or 1,000 directory entries. The default serialized page limit is 20,000 characters, including escaped characters. A smaller host limit wins. In content mode, matching is line by line. Overlapping context appears once, and a preview longer than 1,000 characters sets `text_truncated` on that row. The rest of the file is still searched.
- Check `scan_complete` before treating a missing result as evidence of absence. When files are skipped or unreadable, `total_count` is null. Inspect `unreadable` and, for grep, `skipped_binary`, `skipped_large` and `scan_limit_reached`. `truncated` can also indicate a partial page or shortened preview. The `files` list describes the returned rows.
- Grep defaults to 1 MiB per file. In the [Linux repository host](@/docs/cli.md#repository-discovery), an explicit `tool_security.tools.grep.max_file_size_bytes` can raise that limit up to 8 MiB or set a smaller one. A model argument cannot raise the host allowance. Each grep scan admits at most 64 MiB of file input. All three tools bound traversal to 100,000 entries, 16 MiB of path data and a cooperative 30-second deadline or a shorter execution timeout. Narrow the path if a scan hits a limit.

The input table above describes the general built-ins. The [repository host](@/docs/cli.md#repository-discovery) also offers a file-specific interface to Git and an optional `workspace_changes` tool. Those comparisons and scoped instructions need explicit operator targets. Declaring search tools alone never enables them.

### Retained tool output {#retained-tool-output}

Development checkout only. To inspect a long result without running its producer again, use a [Rust host](@/docs/rust-api.md#output-host) or the [Linux repository host](@/docs/cli.md#repository-output). Omission or `enabled: false` adds no capture, reader installation or model calls. Enabling retention requires a separate live host grant. The following is a fragment for a host with a participating `catalog` tool, not a standalone CLI agent.

```yaml
tools: [catalog, search_output, read_output]
tool_output:
  enabled: true
  storage:
    mode: memory
    max_bytes_per_output: 4194304
    max_bytes_per_session: 16777216
    ttl_seconds: 1800
  preview: {max_chars: 8000, max_batch_chars: 24000}
  retrieval: {max_lines: 500, max_results: 100, max_output_chars: 16000}
```

The numbers shown are positive integer defaults and ceilings for memory. The per-output limit must fit within the session limit; stdout and stderr share it. Memory supports 64 outputs, 16 MiB per runtime and 64 MiB across clones of the same host. Linux Rust hosts may select `disk` with an explicitly installed private directory: 32 MiB per output, 128 MiB per session, 512 MiB shared, 128 outputs and a 7,200-second default and maximum lifetime. No automatic spill. The lifetime starts at publication and reads do not renew it. The store reserves capacity before capture; if full or incomplete it does not offer partial text as a complete result.

A producer receipt can include `capture`, `bytes`, an opaque `output_ref` and a preview. Read and search are host-installed tools, not default built-ins. Grant each explicitly and keep it available in the current state. Use `ref` with `stream: text` for a catalog, or `stdout` or `stderr` for a process. The handle is not a path or authorization. With fail-closed tool security, include an explicit policy for each granted reader as well as the producer. The repository host supplies these reader policies for its explicitly declared tools.

- `search_output` takes `query` (one nonempty UTF-8 literal, up to 1,024 bytes), `case_sensitive` (default true, false uses Unicode lowercase), `context` (0–16 lines on each side, default 0) and `limit` (default 20 matching lines, at most `max_results`). Overlapping context is merged. `matches` gives one-based line numbers.
- `read_output` takes `start_line` (one-based, default 1) and `limit` (default 100, at most `max_lines`). Both default page sizes shrink to configured maxima. Repeat the same selection with the returned `cursor` to continue. Only `complete: true` with no matches across the search establishes absence. A limited page, denial, missing capture or expired entry is not a negative result.
- Each scan is bounded to 1 MiB and 8,192 lines with time checks. A line or context window too large for the final page produces a limitation instead of a partial match. Each output keeps up to 256 cursor positions. The smaller of the per-call and fixed equal batch share applies, including result framing. This can be smaller than the retrieval ceiling. An unrepresentable result can stop the exchange after execution; it does not undo the work or authorize replay.

Only the next authorized model request receives the excerpt as untrusted data. Later history retains a receipt, not the page text. For example, a search can return a match with `complete: false`, then finish with an empty page. The cursor advanced past the match; it did not invalidate it. If the actual line is needed again, use an authorized range lookup on the current retained output, not another execution of the producer. Each disclosure can cost tokens and the model can quote it. The application must protect its own logs, replies and stored previews. See [support limits](@/docs/compatibility.md#output-limits).

### Built-in tool-specific config

Tool arguments are generated into model-facing schemas and are supplied by the model at call time. `tool_security.tools.<tool_id>.config` is host-supplied configuration and is not model-callable. Built-ins should use framework policy fields when possible; only use `config` for explicit tool-specific settings.

| Tool | Config key | Meaning |
|------|------------|---------|
| `sleep` | `max_duration_ms` | Maximum requested wait duration. The effective cap is also bounded by `timeout_ms` and `tool_security.default_timeout_ms`. |

Other current built-ins use their input schema plus common policy fields such as `read_paths`, `write_paths`, `domains`, `allowed_commands`, `max_results`, `max_output_chars`, `max_response_bytes`, and `max_changed_lines`. Custom tools receive arbitrary `config` values through `ToolExecutionContext.custom_config`.

### MCP Tool

Declare an MCP server as a tool entry. The framework connects at startup, discovers available functions, and exposes them.

```yaml
tools:
  - name: filesystem
    type: mcp
    transport: stdio                # stdio | http | sse
    command: npx
    args: ["-y", "@modelcontextprotocol/server-filesystem", "./"]
    startup_timeout_ms: 15000
    security:
      blocked_functions: []
    views:
      fs_read:
        functions: [read_file, list_allowed_directories, search_files]
        description: "Read-only filesystem operations"
      fs_write:
        functions: [write_file, create_directory, move_file]
        description: "Filesystem write operations"
  - fs_read
  - fs_write
  - datetime
```

Views create named subsets of a server's functions. States reference views by name for scoped tool access. The parent tool name (e.g. `filesystem`) always includes **all** functions.

MCP parent tools and views share the same executor, connection, security policy, HITL policy, and canonical identity resolution. MCP function names are passed in tool arguments, while policy and availability use the canonical parent or view tool ID.

```yaml
states:
  states:
    browsing:
      tools: [fs_read, datetime]     # read-only MCP view + built-in
    editing:
      tools: [fs_write, datetime]    # write MCP view + built-in
    full_access:
      tools: [filesystem, datetime]  # all MCP functions + built-in
```

### Per-State Tool Scoping

Tool availability per state narrows the current effective grant:

- `tools: []` - explicitly no tools in this state or any descendant that omits its own list
- `tools: [datetime]` - only `datetime`, and only if every earlier grant and explicit ancestor scope also permits `datetime`
- *omit `tools`* - inherit the complete effective narrowing from the top level and all explicit ancestor states

A state cannot expose a tool that is absent from the effective grant. The runtime intersects the declared grant, any live runtime narrowing, and every explicit state scope from the root state to the current state. The declared grant is top-level `tools:` plus explicitly enabled feature tools such as orchestration tools or `persona_evolve`. Tool security, HITL, eval assertions, and recovery policies use canonical tool IDs after normal alias resolution.

### `tool_aliases`

Multi-language names and descriptions for tools. Lets the same tool appear with localized names to the LLM. Alias lookup succeeds only when one currently registered canonical tool owns the normalized name for the requested language; ambiguous names require an exact canonical ID. Removing and re-registering a provider does not transfer host aliases to the new registration.

| Detail | Value |
|--------|-------|
| **Type** | `map` |
| **Default** | `{}` |

```yaml
tool_aliases:
  calculator:
    names:
      ko: "계산기"
      ja: "電卓"
    descriptions:
      ko: "수학 계산을 수행합니다"
      ja: "数学の計算を実行します"
```

---

## Context

The `context` map injects dynamic data into prompts. Values are available as `{{ context.<name>.field }}` in any Jinja2 template.

Non-runtime sources are resolved when the runtime first initializes. `per_turn` sources are then resolved before each turn, so they resolve twice on the first turn: once during initialization and once during per-turn refresh. `once` and `per_session` are both initialized at that first-use boundary today; `RuntimeAgent::reset()` preserves context and does not start a new context session, and loading a snapshot does not automatically invoke `refresh_per_session()`. A snapshot restored into a fresh, not-yet-initialized runtime can therefore be overwritten by initialization. An already initialized runtime preserves restored `once` and `per_session` values, but the next turn replaces restored `per_turn` values. Use explicit source refresh or a newly built runtime when the host requires a new value. In the development checkout, [starting a new conversation](@/docs/rust-api.md#new-conversation) refreshes `per_session` sources without carrying over runtime overrides. This is not an automatic reset/load hook.

### `type: runtime`

Data provided by the Rust host (or CLI defaults). Best for per-user data. `required` defaults to `false`. When `required: true`, each blocking or streaming turn checks that the top-level context key is present after initialization and per-turn refresh, before disambiguation or model work. Missing keys fail blocking chat with `Required context '<key>' not provided`; streaming turns emit a terminal error chunk without a final response. Supply the value before starting the turn.

**Development checkout.** The refresh and required-key check also precede a pending `max_turns` transition. If either fails, no exit or entry action runs and the previous state and pending confirmation remain in place. Supply a missing key and retry on the same agent. If an entry action used to create that key, move its initial value to the host or a default. See [transition compatibility](@/docs/compatibility.md#turn-preparation).

A configured `default` populates the key during initialization and satisfies `required`, so omit `default` if a missing host-supplied value must fail. Context persists across turns and session restore; `required` does not prove a fresh host value was supplied for each turn. It checks only top-level key presence, not `null`, nested fields, `schema` types, or value provenance. Hosts needing stronger guarantees must validate those values before calling the agent.

```yaml
context:
  user:
    type: runtime
    required: false
    schema:
      name: string
      language: string
      role: string
    default:
      name: "Guest"
      language: "English"
      role: "user"
```

### `type: builtin`

Auto-provided by the framework. No host code or external data needed.

| Source | Fields | Notes |
|--------|--------|-------|
| `datetime` | `date`, `time`, `hour`, `minute`, `day_of_week`, `year`, `month`, `day`, `utc`, `local`, `timestamp` | Set `refresh: per_turn` for live clock |
| `session` | `id`, `started_at` | Generated when this source resolves; not a storage name or live conversation identifier |
| `agent` | `name`, `version` | From the YAML file itself |

```yaml
context:
  time:
    type: builtin
    source: datetime
    refresh: per_turn
  session:
    type: builtin
    source: session
  agent_info:
    type: builtin
    source: agent
```

### `type: env`

Read an environment variable at startup. Keeps secrets out of YAML files.

```yaml
context:
  app_env:
    type: env
    name: APP_ENV
  greeting_style:
    type: env
    name: GREETING_STYLE
```

### `type: callback`

Resolved by a named `ContextProvider` registered from Rust code.

```yaml
context:
  weather:
    type: callback
    name: weather_provider
```

### `type: instructions` {#type-instructions-development-only}

Declares an advisory instruction source whose actual provider must be installed by the Rust host. Omission preserves existing behavior. The name is not filesystem authority, and a missing provider fails supported work requests rather than silently dropping instructions.

```yaml
context:
  project_rules:
    type: instructions
    name: workspace_rules
```

The host chooses the source, access scope and disclosure policy; the YAML declaration alone does not enable filesystem discovery or grant tools. See [host-bound instructions](@/docs/rust-api.md#host-bound-instructions-development-only) for the scoped file provider, request boundaries, limits and task-safe host contract. Instructions remain advisory and cannot relax grants, policy, approvals, completion gates or host ceilings. This source is distinct from ordinary File context and is not refreshed by `per_turn` or `refresh_per_session`.

### `type: file`

Load context from a file on disk.

```yaml
context:
  config:
    type: file
    path: "./config.json"
```

### `type: http`

Load a JSON object from an HTTP endpoint. This source requires the `http-context` crate feature; the CLI's full feature set includes it. Without the feature, the configured `fallback` is returned. Supported methods are `GET` (default), `POST`, `PUT`, and `DELETE`; other values use GET. URL and header templates are rendered from current context, successful responses must decode as JSON, and transport, status, or decode failures return `fallback` when configured.

| Field | Type | Default | Description |
|---|---|---|---|
| `url` | string | required | URL template rendered from current context |
| `method` | string | `GET` | `GET`, `POST`, `PUT`, or `DELETE` |
| `headers` | map | `{}` | Header value templates |
| `refresh` | enum | `per_session` | `per_turn` reloads before each turn. `once` and `per_session` currently resolve during first runtime initialization; reset/load does not automatically create a new context refresh boundary. |
| `timeout_ms` | integer | none | Request timeout in milliseconds |
| `fallback` | JSON value | none | Value returned when HTTP support is unavailable or the request/JSON decode fails |

```yaml
context:
  account:
    type: http
    url: "https://api.example.com/accounts/{{ context.user.id }}"
    method: GET
    headers:
      Authorization: "Bearer {{ context.auth.token }}"
    refresh: per_session
    timeout_ms: 5000
    fallback:
      tier: unknown
```

HTTP context is host/application data loading, not the policy-aware `web_fetch` tool. The source does not expose a cache field in v1.

### Using Context in Templates

```yaml
system_prompt: |
  Current date: {{ context.time.date }}
  Day: {{ context.time.day_of_week }}
  User: {{ context.user.name }}
  Session: {{ context.session.id }}

  {% if context.app_env == "production" %}
  Be formal and concise.
  {% else %}
  Be casual and verbose.
  {% endif %}
```

---

## Memory

Controls how conversation history is stored and managed.

### `type: in-memory`

Simple ring buffer. When `max_messages` is exceeded the oldest message is dropped.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `type` | `string` | `"in-memory"` | Memory backend |
| `max_messages` | `usize` | `100` | Maximum messages to keep |

```yaml
memory:
  type: in-memory
  max_messages: 50
```

### `type: compacting`

LLM-based summarization compresses old messages into a rolling summary while keeping recent ones intact.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `type` | `string` | - | Must be `"compacting"` |
| `max_recent_messages` | `usize` | `50` | Requested recent messages kept verbatim; clamped when it conflicts with the threshold |
| `compress_threshold` | `usize` | `30` in count-only mode | Stored message trigger by default. With a percentage, only an explicit positive count adds an alternative request trigger. |
| `compress_at_context_percent` | integer `1`–`99` | omitted | Development: summarize eligible history before the main request at or above this estimated input percentage. |
| `max_summary_length` | positive `usize` | `2000` | Development: retained summary length in Unicode scalar values, not generated tokens. Stored incomplete-exchange notices take priority. |
| `summarize_batch_size` | `usize` | `10` | Target batch size, subject to intact native groups. Zero is normalized to one only in count-only mode; percentage mode requires a positive value. |
| `summarizer_llm` | `string` | `null` | LLM alias for summarization (use a fast/cheap one) |

```yaml
memory:
  type: compacting
  max_recent_messages: 6
  compress_threshold: 10
  summarize_batch_size: 4
  summarizer_llm: router
```

For unscoped count-only history, when `max_recent_messages < compress_threshold`, the requested recent tail is preserved and only the older eligible prefix is summarized. When the requested tail is at least the threshold, the runtime clamps it to `compress_threshold - min(max(summarize_batch_size, 1), compress_threshold)` so compression still makes batch progress. With the defaults `50 / 30 / 10`, the effective protected tail is 20 and each threshold cycle summarizes 10 messages. Compression, add, restore, clear, snapshot, and eviction operations are serialized so a summarizer cannot remove a stale message prefix. Snapshots preserve the rolling summary, summarized-message count, and structured observations of incomplete signed native exchanges.

Since 1.2, incomplete signed exchanges remain intact until they can be compacted into separately retained advisory observations. Those observations survive later summary merges, summary allocation, and runtime overflow recovery; if they or protected native history cannot fit the final estimated context limit, the request fails rather than silently dropping them. Budgeted helper methods may exceed their soft allocation to preserve this data. Older snapshot suffixes matching the former incomplete-status format are retained as **unverified legacy text** because their origin cannot be established. A missing result does not prove that a tool did not execute, that cleanup completed, or that retry is authorized. General semantic summaries remain lossy and do not replace task evidence.

#### Compact before the next request {#request-compaction}

Development checkout only. This excerpt selects request-local compaction for both ordinary chat and autonomous tasks using built-in compacting memory. The development Linux [repository CLI](@/docs/cli.md#repository-compaction) accepts this subset with one direct model and separate consent.

```yaml
max_context_tokens: 1000000
memory:
  type: compacting
  compress_at_context_percent: 80
  max_summary_length: 25000
```

With a usable input limit of 1,000,000 this starts at 800,000 estimated tokens. Change `80` to `70` and compare the first summary call at 700,000. The actual limit is the smaller of `max_context_tokens` (default 128,000) and the selected provider binding's known input allowance, including on fallback. If the provider does not supply one, the local setting is the only limit known to the runtime. It does not discover model windows or guarantee the provider will accept the request.

The estimate includes the selected messages, instructions, tool representation, images and controller input, not prior usage or the amount billed. Cached input still occupies context. The target is three quarters of the trigger, not a guarantee. The current question, its live exchanges, required observations and controller feedback cannot be sacrificed to reach it. If no safe batch fits or a summary does not shrink the input, compaction stops. A request still above its final limit must fit after the configured overflow action or it is rejected before main dispatch.

Selecting a percentage replaces automatic post-turn count compression with request-local selection. There is no implicit 30-message trigger or 20-message protection floor in this mode. Set `max_recent_messages` explicitly to protect that many additional past messages. Set `compress_threshold` explicitly to trigger on either condition with one selection pass. `summarize_batch_size` must be positive; complete native groups can change the cut. The stored transcript is not shortened by request compaction. Configure a separate storage budget if needed; a small allocation can exclude history before the percentage is reached.

The configured memory summary and merge models receive eligible historical text and can add calls, cost and latency. The separate context-overflow summarizer still follows its own configuration. Only allow providers that can receive the relevant history. A truncated, filtered, tool-calling or empty model reply is not a usable summary. A stored summary cap is not a provider output limit or a promise that the same amount will fit in the next request.

### `token_budget`

Development: `truncate_oldest` removes the smallest safe stored prefix covering the estimated excess and checks the result. An impossible trim reports a memory budget error, not a successful summary. A post-turn storage failure can occur after a model or tool has already run. A task with `conversation_context: session` or `task_only` cannot send the entire backing store to a summarizer, even when no percentage is set. This prevents both automatic count-based rolling summaries and extra `summarize_more` calls during that scoped turn. Request compaction still uses eligible history. A percentage-mode task also cannot use `summarize_more` on the backing store. If the stored history remains over budget, the operation fails rather than treating the smaller visible history as proof of compliance.

Omit this block to leave the memory budget disabled. The defaults below apply when you declare the block. The managed estimate includes retained messages, summary and incomplete native history. It is not provider usage or a hard limit on the entire request. History allocation and request recovery preserve the current ordinary question and its subsequent exchanges; if required content cannot fit the context limit, the request fails before main-model dispatch.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `total` | `u32` | `4096` | Managed conversation threshold in estimated tokens |
| `allocation.summary` | `u32` | `1024` | Rolling summary allocation |
| `allocation.recent_messages` | `u32` | `2048` | Soft history allocation; protected inputs may exceed it |
| `allocation.facts` | `u32` | `512` | Positive values override the fact injection cap; zero falls back to that cap |
| `allocation.relationships` | `u32` | `0` | Optional global cap for relationship prompt text. When set, `memory.relationships.injection.max_tokens` cannot exceed this value |
| `overflow_strategy` | `string` | `truncate_oldest` | `truncate_oldest`, `summarize_more`, or `error` |
| `warn_at_percent` | `u32` | `80` | Warning threshold in percent |

```yaml
memory:
  type: compacting
  max_recent_messages: 8
  compress_threshold: 8
  summarize_batch_size: 4
  summarizer_llm: router
  token_budget:
    total: 4096
    allocation:
      summary: 1024
      recent_messages: 2048
      facts: 512
      relationships: 256
    overflow_strategy: truncate_oldest
    warn_at_percent: 70
```

### `actor_memory` (Cross-Session Actor Memory)

**Development checkout.** After input validation, an admitted task keeps its actor. An explicit turn uses its origin actor or, if absent, the immediate sender. Otherwise `from_context` selects the actor before the first timeout action. A nested path takes precedence over a literal key with the same dotted name. Only an absent path falls back to the literal key. A missing, blank or non-string ID clears the previous binding. With `explicit`, an ordinary turn keeps the session default.

A change to the identity path inside a state action takes effect on the next ordinary turn. Runtime identity fields under `context.interaction` come from the turn itself. Supply application data under other keys. Selecting an actor does not authenticate the user or erase shared history.

Track facts about each actor (user, player, other agent) across sessions. When enabled, runtime initialization requires storage with the `ActorFacts` capability, currently SQLite among the built-in backends. When the same actor returns, previously extracted facts are loaded and injected into the system prompt via `{{ actor_facts }}`.

```yaml
memory:
  actor_memory:
    enabled: true
    identification:
      method: from_context         # explicit (set via API/--actor) | from_context (read from context path)
      context_path: user.id        # dot path into context. used when method: from_context
    injection:
      mode: all                    # all | category | on_demand. default: all
      max_tokens: 800              # max tokens for injected facts. default: 800
      categories:                  # only inject these categories (when mode: category)
        - user_preference
    privacy:
      retention_days: 365          # positive days from first extraction; omit for no age limit
      allow_deletion: true         # actor can request full data wipe. default: true
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `enabled` | bool | `false` | Enable cross-session actor memory |
| `identification.method` | string | `explicit` | How to resolve actor ID. `explicit` = set via `set_actor_id()` or `--actor` flag. `from_context` = read from context path |
| `identification.context_path` | string | - | Dot path into context to read actor ID (when method is `from_context`) |
| `injection.mode` | string | `all` | `all` = inject all facts. `category` = inject only listed categories. `on_demand` = no auto-injection |
| `injection.categories` | list | `[]` | In `category` mode an omitted or empty list injects nothing. Use `user_preference`, `user_context`, `decision`, `agreement` or exact custom names. The aliases `preference` and `context` still work. |
| `injection.max_tokens` | int | `800` | Estimated cap when no positive facts allocation applies |
| `privacy.retention_days` | positive int | - | Maximum age in 24-hour days from the original `extracted_at`. Omit for no age limit. |
| `privacy.allow_deletion` | bool | `true` | Whether actors can request deletion of all their data |

With retention enabled, expired facts are excluded from actor retrieval, prompt context and extraction inputs, including cached results. Reading a fact or updating the same ID does not renew its age. SQLite sweeps policy-managed rows on actor-specific store access, writes or explicit fact cleanup. There is no background deletion deadline. Records created outside the policy are filtered by age but are not enrolled for automatic deletion. Invalid extraction dates are withheld, not treated as fresh. Capacity eviction is separate.

`allow_deletion: false` blocks requests for whole-actor deletion, not configured expiry. Expiring a fact does not remove related text from conversations, checkpoints, exports or backups. A custom backend must implement managed retention when this setting is used.

### `facts` (Key Facts Extraction)

Extract structured facts from conversations using an LLM. Durable facts require the `ActorFacts` storage capability; file and Redis are snapshot-only, while SQLite supports facts. Fact content is always stored in English for consistent cross-language deduplication.

```yaml
memory:
  facts:
    enabled: true
    extractor_llm: router           # which LLM runs extraction. default: router
    auto_extract: true              # extract after every turn. default: true
    categories:                     # built-in categories to look for
      - user_preference             # "I prefer...", "I like..."
      - user_context                # "I am a...", "I work at..."
      - decision                    # "I decided to..."
      - agreement                   # "Yes, agreed"
    custom_categories:              # domain-specific categories
      - name: suspicion
        description: "Suspicious behavior observed"
    inject_in_context: true         # make facts available as {{ actor_facts }}. default: true
    max_facts: 50                   # max facts per actor before eviction. default: 50
    dedup:
      enabled: true                 # deduplicate against existing facts. default: true
      method: exact                 # exact (string similarity) | llm (semantic). default: exact
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `enabled` | bool | `false` | Enable fact extraction |
| `extractor_llm` | string | router | Which named LLM to use for extraction |
| `auto_extract` | bool | `true` | Enable automatic extraction. Set `false` for manual extraction only |
| `extraction.interval_turns` | integer | `1` | Development checkout: 1 to 256 completed ordinary actor turns per facts batch. Managed tasks settle their own input independently. |
| `categories` | list | `[]` | Built-in categories: `user_preference`, `user_context`, `decision`, `agreement` |
| `custom_categories` | list | `[]` | Domain-specific categories with `name` and `description` |
| `inject_in_context` | bool | `true` | Make facts available as `{{ actor_facts }}` in system prompt |
| `max_facts` | int | `50` | Maximum facts per actor. Lowest-priority facts are evicted when exceeded |
| `dedup.enabled` | bool | `true` | Deduplicate new facts against existing ones |
| `dedup.method` | string | `exact` | `exact` = run normalized string similarity locally after extraction. `llm` = include existing facts in the extraction prompt and trust the model to skip duplicates (no local post-filter) |

#### Incremental actor memory (development checkout) {#incremental-actor-memory}

This optional fragment requires an identified actor, an available extraction model and actor storage. It is not available in published 1.3. With five consecutive turns from one actor, expect no automatic facts request on the first four and a batch on the fifth. Omit `extraction` for the usual per-turn cadence. Model limits, actor changes and retries can split a batch. A longer interval delays recall and may retain more text; it does not guarantee a particular cost reduction.

```yaml
memory:
  facts:
    enabled: true
    auto_extract: true
    extraction:
      interval_turns: 5
```

The built-in extractor treats an explicit empty array and validated duplicates as completed input. Incomplete generation, a tool response, malformed items or an unconfirmed write are not successful extraction. A custom `extraction_prompt` remains a complete override; the framework does not append conversation text to it. See [pending input and storage](@/docs/memory-and-identity.md#pending-actor-input) before increasing the interval.

Fact extraction, relationship evaluation and optional web content extraction keep their respective output limits (2048, 1024 and 800 tokens). In 1.3 these calls start from the selected provider’s request settings, retaining sampling omission, reasoning options and any smaller configured output limit. The adapter still validates the resulting request; a feature-level limit does not certify transport-level budget enforcement.

Only a positive `token_budget.allocation.facts` overrides `actor_memory.injection.max_tokens`. Zero is not a privacy control. Use `on_demand` or `facts.inject_in_context: false` to disable automatic injection. This does not erase history, suppress extraction or remove a value supplied directly by the host. `facts.categories` guides extraction, not prompt selection.

### `relationships` (Relationship Memory)

In the development checkout, each eligible turn is a separate evaluation target. The built-in evaluator may use earlier messages from the same actor span for interpretation only. `auto_update.recent_messages` (default 6) bounds target and reference messages together; use a positive value. For a long turn, the operator input takes priority over older intermediate messages. Changing the facts interval does not change relationship cadence. The evaluator must return an explicit `changes` array, including `[]` for no change.

Track how the agent relates to each actor across sessions. Relationship memory is separate from facts: facts describe what the agent knows about an actor, while relationships describe the agent's stance toward that actor. `persistence.enabled: true` requires `ActorRelationships`, currently provided only by SQLite among the built-in backends.

```yaml
memory:
  relationships:
    enabled: true
    model: one_sided               # one_sided (default) | two_sided
    dimensions:
      - trust
      - sentiment
      - familiarity
      - rapport
    auto_update:
      enabled: true
      llm: router
      min_confidence: 0.6
      max_delta_per_turn: 0.3
      recent_messages: 6
    injection:
      enabled: true
      format: summary              # summary | scores_only | full
      max_tokens: 400
      prompt_variable: relationship_memory
      context_path: relationships.current_actor
    persistence:
      enabled: true
    notable_events:
      enabled: true
      max_per_actor: 50
      significance_threshold: 0.5
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `enabled` | bool | `false` | Enable actor-scoped relationship memory |
| `display_name_path` | string | unset | Optional context path such as `member.label`. With a path configured, only a nonblank string there supplies a new display name. Without it, existing name lookup is unchanged. It does not select an actor or change a storage key. |
| `model` | string | `one_sided` | Relationship semantics. `one_sided` tracks the agent's stance toward the actor. `two_sided` also tracks `perceived_actor_to_agent` and derives read-only `mutual` scores |
| `dimensions` | list or map | `[trust, sentiment, familiarity, rapport]` | Dimensions to track. List form uses built-in definitions. Map form lets you specify `description`, `min`, `max`, and `default` |
| `auto_update.enabled` | bool | `true` | Run relationship evaluation after successful turns |
| `auto_update.llm` | string | router | Named LLM used for evaluation |
| `auto_update.min_confidence` | number | `0.6` | Ignore proposed changes below this confidence |
| `auto_update.max_delta_per_turn` | number | `0.3` | Clamp per-turn dimension changes |
| `auto_update.recent_messages` | int | `6` | Number of recent messages sent to the evaluator |
| `injection.enabled` | bool | `true` | Inject relationship context and prompt variable |
| `injection.format` | string | `summary` | Prompt format: `summary`, `scores_only`, or `full` |
| `injection.max_tokens` | int | `400` | Prompt budget for relationship text |
| `injection.prompt_variable` | string | `relationship_memory` | Template variable for formatted relationship text |
| `injection.context_path` | string | `relationships.current_actor` | Context path where relationship scores are injected |
| `persistence.enabled` | bool | `true` | Persist by `(agent_id, actor_id)` when storage supports it |
| `notable_events.max_per_actor` | int | `50` | Max relationship events kept per actor |
| `notable_events.significance_threshold` | number | `0.5` | Minimum event significance to store |

Use full dimension objects when you need domain-specific scores:

```yaml
memory:
  relationships:
    enabled: true
    dimensions:
      trust:
        description: "How much the agent trusts the actor"
        min: -1.0
        max: 1.0
        default: 0.0
      motivation:
        description: "How motivated the student seems"
        min: 0.0
        max: 1.0
        default: 0.5
```

When an actor is active, values are available at `relationships.current_actor.*`:

- `relationships.current_actor.trust`
- `relationships.current_actor.sentiment`
- `relationships.current_actor.dimensions.trust`
- `relationships.current_actor.agent_to_actor.trust`
- `relationships.current_actor.perceived_actor_to_agent.trust` (two-sided mode)
- `relationships.current_actor.mutual.trust` (two-sided mode, derived/read-only)
- `relationships.current_actor.interaction_count`

The shortcut paths such as `relationships.current_actor.trust` stay compatible and refer to `agent_to_actor` scores.
In two-sided mode, automatic evaluator updates only write `agent_to_actor` and `perceived_actor_to_agent`; `mutual` is derived by the runtime from those two stored perspectives.
This makes relationship scores usable by persona secrets, state guards, tool conditions, and templates.

```yaml
persona:
  secrets:
    - content: "Confidential detail"
      reveal_conditions:
        context:
          relationships.current_actor.trust:
            gte: 0.8
```

Prompt templates can use `{{ relationship_memory }}`:

```yaml
system_prompt: |
  You are a helpful assistant.
  {% if relationship_memory %}
  Relationship context:
  {{ relationship_memory }}
  {% endif %}
```

### `session` (Session Metadata)

Static metadata and TTL for the agent's sessions.

```yaml
memory:
  session:
    tags: [support, tier-1]          # freeform tags for filtering
    ttl_seconds: 86400               # session expiration (24h). null = no expiry
```

Use a positive `ttl_seconds` or omit it for no expiry. New runtimes start with the YAML defaults. Restoring a session replaces those defaults, including when an older session has no TTL. Explicit Rust tags and TTL take precedence. Both plain `/save` and `/save self` persist the parent metadata on SQLite; only the full save includes the child manifest. Child saves are acknowledged separately. SQLite refuses metadata writes that would replace a different agent or actor under the same session name.

Ordinary and persistent image sessions on SQLite become eligible for cleanup at the last successful save time plus TTL. Cleanup is explicit; the TTL is not a read barrier or a background timer. A missing, zero or invalid legacy TTL is not a deletion instruction. Use [CLI cleanup](@/docs/cli.md#run-options) only with a trusted configuration. Image originals have separate absolute deadlines.

`save_session()` persists runtime metadata with the snapshot when the backend supports `SessionMetadata`. Filtered listings require `SessionFiltering`, and explicit cleanup requires `ExpiryCleanup`; unwrapped SQLite currently provides all three among built-ins. File and Redis save snapshots without generic session metadata. Redis's top-level `storage.ttl_seconds` independently applies native key TTL and does not enable generic filtered listing or cleanup.

### Complete Actor Memory Example

```yaml
storage:
  type: sqlite
  path: "./agent_memory.db"

memory:
  type: compacting
  max_recent_messages: 20
  compress_threshold: 15
  summarizer_llm: router
  token_budget:
    total: 4000
    allocation:
      summary: 1200
      recent_messages: 2000
      facts: 800
      relationships: 400
  actor_memory:
    enabled: true
    identification:
      method: from_context
      context_path: user.id
    injection:
      mode: all
      max_tokens: 800
  facts:
    enabled: true
    extractor_llm: router
    auto_extract: true
    categories:
      - user_preference
      - user_context
      - decision
    max_facts: 50
  relationships:
    enabled: true
    dimensions:
      - trust
      - sentiment
      - familiarity
      - rapport
    injection:
      format: summary
      prompt_variable: relationship_memory
  session:
    ttl_seconds: 604800
```

Use `{{ actor_facts }}` in `system_prompt` to inject the formatted fact list:

```yaml
system_prompt: |
  You are a helpful assistant.
  {% if actor_facts %}
  What you know about this person:
  {{ actor_facts }}
  {% endif %}
  {% if relationship_memory %}
  Your relationship with this person:
  {{ relationship_memory }}
  {% endif %}
```

---

## Storage

Persist sessions across restarts. Without storage, conversation history is lost when the process exits. Unsupported optional operations return a typed storage-capability error rather than a successful no-op or ordinary empty result.

| Backend | Snapshots | Metadata | Filtering | Cleanup | Facts | Relationships | Actor deletion |
|---------|-----------|----------|-----------|---------|-------|---------------|----------------|
| File | Yes | No | No | No | No | No | No |
| Redis | Yes | No | No | No | No | No | No |
| SQLite | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| `NoopStorage` (Rust test backend) | No | No | No | No | No | No | No |

`NamespacedStorage` is used internally for shared spawned-agent storage. It derives safe capabilities from the inner backend but never forwards backend-global expiry cleanup. File and Redis are snapshot-only in the v1 capability contract. Redis remains Experimental; its native key TTL and backend-specific helpers do not add generic metadata, filtering, or cleanup capabilities.

### `type: none`

No persistence (default).

```yaml
storage:
  type: none
```

### `type: file`

Save sessions as files on disk.

| Field | Type | Description |
|-------|------|-------------|
| `path` | `string` | Directory path for session files |

```yaml
storage:
  type: file
  path: "./data/sessions"
```

### `type: sqlite`

Persist sessions in a SQLite database.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `path` | `string` | - | Path to the `.db` file |
| `table` | `string` | `null` | Accepted compatibility field. The current backend still stores sessions in the fixed `sessions` and `session_tags` tables; this value does not select a custom table. |

```yaml
storage:
  type: sqlite
  path: "./agent_sessions.db"
```

Do not use `table` for tenant isolation or data separation. Actor facts and relationships also use their existing fixed SQLite tables. A future explicit storage option will be required before custom session-table placement is supported without hiding data previously written to `sessions`.

### `type: redis`

Persist sessions in Redis.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `url` | `string` | - | Redis connection URL |
| `prefix` | `string` | `"agent:"` | Key prefix |
| `ttl_seconds` | `u64` | `null` | Positive time-to-live for session keys; the resulting deadline must fit the Redis index range |

```yaml
storage:
  type: redis
  url: "redis://localhost:6379"
  prefix: "myagent:"
  ttl_seconds: 86400
```

#### Redis operational boundary

Redis remains **Experimental** and snapshot-only. The service integration job targets a single writable Redis **7.4.10** server using the pinned official Alpine image; it does not establish a minimum Redis version or validate Cluster, Sentinel, failover, TLS, or managed-service deployments. Enable the `redis-storage` Cargo feature. A key prefix separates names but is not an ACL or tenant-authorization boundary.

- Each save replaces the snapshot and native bookkeeping together, refreshes any configured TTL, and updates global and agent-owner indexes. Saving without a TTL clears an existing key TTL. Zero or out-of-range save TTLs fail at save time, not URL/config construction time.
- Expired entries are removed lazily when the relevant index is listed. This is not generic session metadata, filtered listing, `ExpiryCleanup`, or CLI `/cleanup` support. Missing or corrupt payloads are not silently treated as successful loads.
- Each operation opens a new connection. The backend configures neither connection/response deadlines nor automatic operation retries. Hosts must bound waits and decide recovery. A transport error or dropped future after submission does not prove that a mutation was unapplied; retrying it blindly can overwrite a newer write or refresh its TTL.
- Lua scripts serialize their execution, but do not roll back earlier writes on every script error. Predictable validation errors are checked before mutation; this is not an all-failure transaction guarantee.
- Redis persistence, replication and eviction settings remain deployment responsibilities. Save success does not promise disk fsync or lossless failover. External key edits or eviction can remove bookkeeping independently. Listing and legacy index migration scan the entire selected index, so large-index latency is not bounded by this contract.

See [Session Persistence](@/docs/rust-api.md#session-persistence) for the Redis-native Rust helpers and their cleanup semantics.

---

## Process Pipeline

Pre-process user input and post-process LLM output with a pipeline of stages. Stages run in order; no code changes needed.

### `process.input`

Runs **before** the LLM sees the message.

| Stage Type | LLM? | Description |
|------------|------|-------------|
| `normalize` | No | Trim whitespace, collapse spaces |
| `detect` | Yes | Detect language, sentiment, intent |
| `extract` | Yes | Pull structured entities from free text |
| `validate` | Optional | Rule-based (length) and LLM-based (criteria) checks |

```yaml
process:
  input:
    - type: normalize
      id: clean_input
      config:
        trim: true
        collapse_whitespace: true

    - type: detect
      id: detect_language
      config:
        llm: router
        detect: [language, sentiment]
        intents:
          - id: greeting
            description: "User is saying hello"
          - id: complaint
            description: "User is complaining"
        store_in_context:
          language: detected_language
          sentiment: detected_sentiment
          intent: detected_intent

    - type: extract
      id: extract_entities
      config:
        llm: router
        schema:
          email:
            type: string
            description: "User's email address"
          order_number:
            type: string
            description: "Order or reference number"
          urgency:
            type: enum
            values: [low, medium, high, critical]
            description: "How urgent the request seems"
        store_in_context: extracted

    - type: validate
      id: check_length
      config:
        rules:
          - min_length: 2
            on_fail:
              action: reject
          - max_length: 2000
            on_fail:
              action: truncate
```

### `process.output`

Runs **after** the LLM generates its response, **before** the user sees it. Only works in blocking mode (not streaming).

| Stage Type | LLM? | Description |
|------------|------|-------------|
| `sanitize` | Yes | Mask PII (email, phone, credit card) |
| `validate` | Yes | Check response quality against criteria |
| `format` | No | Append/prepend template text |

```yaml
process:
  output:
    - type: sanitize
      id: mask_pii
      config:
        llm: router
        pii:
          action: mask
          types: [email, phone, credit_card]
          mask_char: "*"

    - type: validate
      id: quality_check
      config:
        llm: router
        criteria:
          - "The response is helpful"
          - "No offensive content"
        threshold: 0.6
        on_fail:
          action: warn

    - type: format
      id: add_footer
      config:
        template: |
          {{ response }}

          ---
          Need more help?
```

### `process.settings`

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `on_stage_error.default` | `string` | - | What to do when a stage fails: `continue` or `abort` |
| `debug.log_stages` | `bool` | `false` | Log each stage's input/output |
| `debug.include_timing` | `bool` | `false` | Log per-stage timing |

```yaml
process:
  settings:
    on_stage_error:
      default: continue
    debug:
      log_stages: true
      include_timing: true
```

---

## Error Recovery

Automatic retry, failover, and overflow handling - no code changes needed.

The current runtime applies `error_recovery.default` to main-response LLM provider attempts, `error_recovery.llm.on_failure` when the primary attempt and configured retry policy end in failure, `error_recovery.llm.on_context_overflow` while building the prompt, and `error_recovery.tools` to tool attempts. The compatibility fields `error_recovery.llm.on_rate_limit` and `error_recovery.parsing` are parsed but do not currently add a separate execution path; use `default.retry_on: [rate_limit]` for provider retry and `llm.on_failure` for exhausted provider failures.

### `error_recovery.default`

Default retry policy for main-response LLM provider calls. Tool calls use the separate `error_recovery.tools` policy.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `max_retries` | `u32` | `0` | Number of retries after the initial provider attempt; `0` makes no retry |
| `backoff.type` | `string` | - | `exponential` |
| `backoff.initial_ms` | `u64` | - | First retry delay in ms |
| `backoff.max_ms` | `u64` | - | Maximum delay cap |
| `backoff.multiplier` | `f64` | - | Multiplier per retry |
| `retry_on` | `list` | - | Retriable error types: `timeout`, `rate_limit`, `connection_error`, `server_error` |
| `no_retry_on` | `list` | - | Permanent error types: `invalid_api_key`, `invalid_request` |

```yaml
error_recovery:
  default:
    max_retries: 3
    backoff:
      type: exponential
      initial_ms: 500
      max_ms: 5000
      multiplier: 2.0
    retry_on:
      - timeout
      - rate_limit
      - connection_error
      - server_error
    no_retry_on:
      - invalid_api_key
      - invalid_request
```

### `error_recovery.llm`

LLM-specific failure policies.

#### `on_failure`

What to do when the primary provider attempt and configured retry policy end in failure, including an immediately classified non-retriable failure.

| Action | Description |
|--------|-------------|
| `fallback_llm` | Switch to a backup LLM |
| `fallback_response` | Return a static message |
| `error` | Propagate the error (default) |

```yaml
error_recovery:
  llm:
    on_failure:
      action: fallback_llm
      fallback_llm: fallback
```

```yaml
error_recovery:
  llm:
    on_failure:
      action: fallback_response
      message: "I am temporarily unavailable. Please try again later."
```

#### `on_context_overflow`

What to do when conversation history exceeds `max_context_tokens`. Recovery must still produce an assembled request within that limit; it is not permission to dispatch an oversized prompt. For `truncate` and `summarize`, `keep_recent` counts recent messages (default 10), including the current ordinary question and its later exchanges. These are not counted twice. Zero allows all removable history to be dropped or summarized, not the live question. A valid native-history boundary can require retaining more than the requested message count. If that tail, the system prompt or other protected context cannot fit, the runtime returns a context-overflow error before the main response dispatch rather than silently dropping protected data. A summarizer may already have run when an older prefix was available. In particular, an oversized first input has no older history to summarize.

For `summarize`, `max_summary_tokens` is the target length requested in the summarizer prompt, not an independently enforced output cap. The final assembled context check remains the hard local boundary. Overflow recovery changes the request being built, not stored conversation history; use compacting memory when persistent summarization is needed.

| Action | Description |
|--------|-------------|
| `summarize` | Compress old messages with an LLM |
| `truncate` | Drop oldest messages |
| `error` | Fail (default) |

```yaml
error_recovery:
  llm:
    on_context_overflow:
      action: summarize
      summarizer_llm: summarizer
      max_summary_tokens: 300
      keep_recent: 4
```

```yaml
error_recovery:
  llm:
    on_context_overflow:
      action: truncate
      keep_recent: 10
```

### `error_recovery.tools`

Per-tool retry configuration. `max_retries` counts retries after the initial invocation, and `0` makes no retry. A per-tool entry replaces the complete default tool-recovery policy rather than merging omitted fields from it.

```yaml
error_recovery:
  tools:
    default:
      max_retries: 2
      timeout_ms: 10000
```

`error_recovery.tools.default.timeout_ms` and per-tool `error_recovery.tools.<id>.timeout_ms` are optional `u64` invocation caps. A per-tool entry replaces the complete default tool-recovery policy, so an omitted per-tool `timeout_ms` does not inherit the default timeout. Values accept `0..=3153600000000000` milliseconds, matching `MAX_TOOL_TIMEOUT_MS`; larger values fail validation with the complete field path. Recovery and call-classification timeouts can only lower the selected `tool_security` timeout, never widen it.

For `on_failure: { action: fallback, fallback_tool: ... }`, the failed request finalizes before the fallback starts as a separate tool request. Runtime-control tool cancellation is terminal for that request and does not start fallback work. The runtime compares resolved canonical IDs during initial admission and after final resolution, so direct cycles, alias-mediated cycles, and canonical target drift are rejected before invocation. A chain may admit at most 16 fallback hops; the rejected terminal request is recorded with `executed: false`. The bound is runtime-enforced because aliases and registry mappings cannot be validated reliably from YAML strings alone.

---

## Tool Security

The `tool_security` block enforces safety constraints after registration, grant, and scope resolution. [Try removing one grant](@/docs/control-execution.md#check-a-calculator-grant) before adding approval rules.

Host-backed `command`, `diagnostics`, and `web_search` availability is checked after initial policy and before HITL, then checked again before invocation. Security can restrict, deny, require approval, or mark a granted tool unavailable, but it does not grant access to tools omitted from top-level `tools:`.

| Detail | Value |
|--------|-------|
| **Type** | `object` |
| **Default** | `{}` (disabled) |

`default_timeout_ms` is a `u64` millisecond value with default `30000`. Both it and every `tool_security.tools.<id>.timeout_ms` accept values from `0` through `3153600000000000` inclusive (`MAX_TOOL_TIMEOUT_MS`, a fixed 100,000 365-day-year duration). Larger values fail configuration validation with the complete field path; they are not wrapped, clamped, or deferred until execution.

```yaml
tool_security:
  enabled: true
  fail_closed: true
  default_timeout_ms: 5000
  tools:
    file_read:
      read_paths: [./crates, ./examples, ./website]
      blocked_paths: [./target, ./.git]

    file_write:
      write_paths: [./examples/fixtures/tool_examples]
      blocked_paths: [./target, ./.git]
      overwrite_existing: false
      create_parent_dirs: true
      max_changed_files: 1
      max_changed_lines: 100

    file_edit:
      write_paths: [./examples/fixtures/tool_examples]
      blocked_paths: [./target, ./.git]
      require_read_before_write: true
      max_replacements: 5
      max_changed_lines: 20

    patch:
      write_paths: [./examples/fixtures/tool_examples]
      blocked_paths: [./target, ./.git]
      require_read_before_write: true
      create_parent_dirs: true
      max_changed_files: 3
      max_changed_lines: 40

    command:
      allow_without_confirmation: true
      allowed_commands:
        - argv: [cargo, fmt, --all]
        - argv: [cargo, check, --workspace]
      working_dirs: [.]
      deny_shell: true
      deny_interactive: true
      timeout_ms: 120000
      max_output_chars: 30000
      env_passthrough: []

    sleep:
      timeout_ms: 60000
      config:
        max_duration_ms: 60000

    git_status:
      read_paths: [.]
      blocked_paths: [./.git]

    web_fetch:
      domains:
        allow:
          - docs.rs
          - ai-agents.rs
      allowed_schemes: [https]
      blocked_private_networks: true
      timeout_ms: 15000

    my_search_tool:
      read_paths: [./crates, ./examples]
      blocked_paths: [./target, ./.git]
      max_results: 100
      max_output_chars: 12000
      config:
        backend: tantivy
        index_path: ./search-index
        ranking: bm25

    http:
      rate_limit: 10
      timeout_ms: 10000
      domains:
        allow:
          - "api.example.com"
          - "httpbin.org"
        deny:
          - "internal.corp.net"
      operations:
        allow: [GET, HEAD]
        requires_approval: [POST, PUT, PATCH, DELETE]
      require_confirmation: true
```

Runtime-enforced per-tool policy fields:

| Field | Meaning |
|-------|---------|
| `enabled` | Set to `false` to make a granted tool unavailable |
| `require_confirmation` | Require HITL approval after hard denials pass; `require_approval` is accepted as an alias |
| `allow_without_confirmation` | Explicitly disable the default approval requirement for side-effecting calls inside policy |
| `rate_limit` | Maximum calls per minute for that tool |
| `timeout_ms` | `u64` security baseline for each `Tool::execute` invocation attempt, from `0` through `3153600000000000` inclusive; falls back to `tool_security.default_timeout_ms`. Call classification and recovery timeout caps may lower this value but cannot raise it. HITL wait, resource-lock wait, and separate retries are not one end-to-end timeout |
| `read_paths` / `allowed_paths` | Allowed local roots checked against a tool call's read path arguments |
| `write_paths` | Allowed local write roots for mutation tools |
| `working_dirs` | Allowed working directories for the `command` tool; `read_paths` never grant command cwd access, and `command` also requires `allowed_commands` or `command_templates` when `working_dirs` is set |
| `blocked_paths` | Paths that override any allowlist and stay blocked |
| `require_read_before_write` | Require a matching `file_read` version before mutating an existing file |
| `overwrite_existing` | Allow mutation tools to overwrite existing files |
| `create_parent_dirs` | Allow mutation tools to create missing parent directories |
| `no_write_policy` | Behavior when no explicit write policy exists: `deny` or `dry_run_only` |
| `max_replacements` | Maximum exact replacements for `file_edit` |
| `domains.allow` / `domains.deny` | Domain allow/deny policy for URL tools |
| `domains.requires_approval` | Domains that require HITL approval before execution; for `web_fetch`, this can approve the initial bound URL but not a later redirect target |
| `domains.unavailable` | Domains reported as unavailable without executing the tool |
| `allowed_schemes` | Allowed URL schemes for network tools such as `web_fetch` |
| `allowed_ports` | Allowed URL ports for network tools |
| `blocked_private_networks` | Block localhost, private IPs, link-local, and metadata-service targets |
| `operations.allow` / `operations.deny` | Allow or deny `operation`, `function`, or `method` argument values |
| `operations.requires_approval` | Operation values that require HITL approval |
| `allowed_commands` | Exact argv allowlist entries for the `command` tool |
| `command_templates` | Argv templates where literal segments must match and `{name}` segments act as wildcard variables |
| `env_passthrough` | Environment variable names that the `command` tool may accept from call arguments |
| `deny_shell` / `deny_interactive` | Reject shell syntax and interactive command execution |
| `allow_command_escalation` | Allow approval-based escalation outside the exact argv allowlist |
| `commands.allow` / `commands.deny` | Legacy fixed command identity matching for process-backed tools |
| `commands.requires_approval` | Legacy command identities that require HITL approval |
| `max_results` | Positive maximum rows, matches, or entries exposed through `ctx.limits.max_results`; zero is invalid |
| `max_file_size_bytes` | Maximum local file bytes exposed through `ctx.limits.max_file_size_bytes` |
| `max_output_chars` | Maximum model-facing output characters exposed through `ctx.limits.max_output_chars` |
| `max_response_bytes` | Maximum bytes for each network response exposed through `ctx.limits.max_response_bytes`; `web_fetch` applies it independently to redirect and final responses |
| `max_redirects` | Maximum redirect hops exposed through `ctx.limits.max_redirects` |
| `max_changed_files` / `max_changed_lines` | Common caps reserved for mutation tools |
| `config` | Host-supplied custom settings exposed as `ToolExecutionContext.custom_config`; not shown in model-facing schemas. Current built-in config: `sleep.config.max_duration_ms` |

Policy cap fields are applied as upper bounds or defaults before execution for built-ins that support the corresponding input, and they are passed to all tools in `ToolExecutionContext.limits`. Examples: `grep.max_output_chars`, `git_diff.max_output_chars`, `web_fetch.max_response_bytes`, `web_fetch.max_redirects`, `file_edit.max_replacements`, and `patch.max_changed_lines`. Optional-path tools such as `glob`, `grep`, `git_status`, `git_diff`, and `diagnostics` declare `path: "."` for policy checks when the call omits `path`. `patch` declares `base_path: "."`. Path policy resolves existing entries and nearest existing ancestors for both candidates and configured roots before containment decisions. Relative policy roots are anchored to the canonical host-owned workspace and fail closed if an existing ancestor resolves outside it; explicit absolute roots authorize their resolved locations. Dangling candidate or policy-root symlinks fail closed. Allow rules require resolved containment, while deny, unavailable, and approval rules match either lexical or resolved paths so a symlink cannot weaken a restriction while the checked topology remains unchanged. For `web_fetch`, an initial URL matching `domains.requires_approval` requires `Approved` or `Modified` evidence in the shared execution context, while direct execution without that evidence fails before DNS, cache lookup, or transport. A redirect into such a domain is blocked before the next DNS or transport request. The tool re-checks configured scheme, port, domain, and public-address policy on every redirect target. Its process-local response cache is limited to 128 entries and lazily removes expired entries. A positive `cache_ttl_seconds` value sets an entry's lifetime when the response is stored; cache hits do not refresh that expiry. Cache reuse also requires the stored redirect count to satisfy the current effective redirect limit; compatible hits avoid the HTTP transport request but repeat current DNS/IP and URL-policy validation. `max_response_bytes` applies independently to every redirect or final response rather than cumulatively across the chain. The default transport connects only to that request's validated addresses with proxies disabled. Custom low-level transports must return one response per call without automatically following redirects, honor the per-response byte limit while reading, and preserve their own validated-address and host-egress boundary.

Approval does not freeze an old authorization decision. Host-backed `command`, `diagnostics`, and `web_search` availability is checked after initial policy and before HITL. After approval, the runtime resolves the final tool once, reapplies current policy caps to the approved arguments, and recomputes classification and resource keys. It then verifies current scope, emergency control, provider availability, policy, and approval binding before lock acquisition. State-scope evaluation records the state generation that authorized the call. After waiting for locks, a changed policy, runtime-control, or state generation fails closed and one atomic rate-limit admission occurs immediately before invocation. The runtime executes the same resolved tool object and records the observed registry version as evidence rather than claiming an atomic registry snapshot. An initial hard denial returns immediately and is not revived if policy later becomes permissive; a call that was awaiting approval is denied if the final policy becomes restrictive.

The effective tool timeout is the narrowest applicable value from the selected tool-security default or per-tool baseline, `ToolCallClassification.timeout_ms`, and the timeout from the selected complete recovery policy. Classification and recovery are lowering caps and cannot widen security policy. The timeout starts around each admitted `Tool::execute` invocation attempt. HITL and resource-lock waits occur before that timeout, and every safely retryable attempt receives a separate timeout; `timeout_ms` is not a total deadline for the complete tool request. The runtime derives the UTC `ToolExecutionContext.deadline` and Tokio timer from the same validated duration, so an accepted value cannot wrap into a different deadline. The `command.timeout_ms` input separately bounds its direct child process, while eval turn timeouts bound a whole agent turn. None of these timeout layers guarantees rollback of filesystem, process, network, custom-tool, or other external effects. `on_tool_start` and `on_tool_complete` describe the executor request lifecycle, not individual retry invocations; lifecycle hooks can observe a finalized request that records `executed: false`. `ToolExecutionRecord.executed` is the authority for whether the implementation was invoked.

Calls classified as concurrency-safe, including mutation dry runs, do not acquire resource locks. Non-concurrency-safe path operations use one conservative shared path-mutation lock in addition to normalized exact resource keys, so v1 favors correctness over parallel filesystem mutation. Non-concurrency-safe calls without a concrete resource use one shared unbound-side-effect lock. Parent and spawned runtimes share the lock table. Resource guards are released before completion hooks and before fallback re-enters the normal authorization path.

Custom tools should not read `tool_security` YAML directly. Put framework-common policy fields at the top level of the tool policy and put tool-specific settings under `config`. The runtime passes common caps through `ToolExecutionContext.limits` and passes `config` through `ToolExecutionContext.custom_config`. When `fail_closed: true`, a custom tool is denied before execution if configured path, domain, command, operation, or result-limit policy cannot be applied because the tool exposes no matching `policy_bindings()`.

```yaml
tools:
  - name: catalog_search

tool_security:
  enabled: true
  fail_closed: true
  tools:
    catalog_search:
      max_results: 2          # becomes ctx.limits.max_results
      max_output_chars: 4000  # becomes ctx.limits.max_output_chars
      config:
        backend: memory       # becomes ctx.custom_config.backend
        tenant: demo-store    # becomes ctx.custom_config.tenant
```

For mutation and command built-ins, prefer `tool_security.enabled: true` with `fail_closed: true`. `read_paths` never authorize writes; use `write_paths` or a write-capable path policy for actual mutation. Pair `command` with exact `allowed_commands` or `command_templates` and explicit `working_dirs`; `commands.allow` is legacy identity matching and is not sufficient for argv execution. The stable examples use argv form because the string `command` form is compatibility-only and rejects shell syntax by default. Process-backed command execution starts from an empty environment, adds only `env_passthrough` values, bounds output before collection completes, and redacts sensitive argv values in records.

Legacy `allowed_domains`, `blocked_domains`, and `allowed_paths` still work for compatibility. New YAML should prefer `domains.*`, `write_paths`, and `working_dirs`.

Compatibility note: before the explicit-grant change, some release-candidate projects relied on omitted top-level `tools:` exposing every registered tool. That is no longer true. Omit `tools:` or set `tools: []` for a no-tools agent, and list every ordinary tool explicitly when you want it to be callable. User-visible RC-to-stable changes are recorded in their corresponding release sections in the project changelog.

---

## HITL (Human-in-the-Loop)

Pause risky tool execution and ask a human for approval before proceeding.

`ask_user` is not HITL approval. HITL approves a risky action that policy already allows to ask about. `ask_user` is a normal tool used for preference or clarification questions through a host question handler.

### Top-Level Settings

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `default_timeout_seconds` | `u64` | `300` | Seconds to wait for human response |
| `on_timeout` | `string` | `"reject"` | Action on timeout: `reject`, `approve`, `error` |

```yaml
hitl:
  default_timeout_seconds: 120
  on_timeout: reject
```

Each mandatory tool confirmation requested by security policy, call classification or a host validation binding uses `default_timeout_seconds`. It cannot be approved by silence: `on_timeout: approve` acts as rejection for these mandatory checks, `reject` rejects and `error` returns an error. A separate configured tool check uses its own `timeout_seconds` if set; configured tool and condition checks keep their own timeout disposition. One review does not satisfy the next.

The runtime starts each deadline when it issues the request, not when a prompt appears. Human approval must remain valid through dispatch. Waiting for another review or a lock, resuming and restoring do not extend it. A late approval or edit is not a timeout decision. This is distinct from a tool's execution timeout and does not roll back work already started.

### Per-Tool Approval - `hitl.tools.<name>`

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `require_approval` | `bool` | `false` | Block until human decides |
| `approval_context` | `list` | all args | Which tool args to show in the prompt |
| `approval_message` | `string` or `map` | auto-generated | Message or language map. Use exact `{{ key }}` placeholders with spaces and flat argument names; Jinja2 filters and conditionals are not evaluated. |

```yaml
hitl:
  tools:
    http:
      require_approval: true
      approval_context:
        - method
        - url
      approval_message: "Approve {{ method }} request to {{ url }}?"
```

### Multi-Language Approval Messages

`approval_message` can be a map of language codes for localized prompts.

```yaml
hitl:
  tools:
    http:
      require_approval: true
      approval_context: [method, url]
      approval_message:
        en: "Approve {{ method }} request to {{ url }}?"
        ko: "{{ url }}에 {{ method }} 요청을 승인하시겠습니까?"
        ja: "{{ url }}への{{ method }}リクエストを承認しますか？"
        description: "HTTP request approval"
```

### `hitl.message_language`

Controls how the framework picks which language to show the approval message in. User language hints support a nested value such as `user: {language: ko}`. If a host also supplies a literal `user.language` key, that key takes precedence. This affects message selection, not the approval decision.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `strategy` | `string` | `"auto"` | Primary detection: `auto`, `approver`, `user`, `explicit`, `llm_generate` |
| `fallback` | `list` | `[approver, user, explicit, llm_generate]` | Ordered fallback strategies |
| `explicit` | `string` | `null` | Language code for `explicit` strategy |

```yaml
hitl:
  message_language:
    strategy: auto
    fallback: [approver, user, explicit]
    explicit: en
```

### Condition-Based Approval - `hitl.conditions`

Trigger approval based on argument values, not tool identity. Only fires when the named field exists in the tool's arguments.

```yaml
hitl:
  conditions:
    - name: state_changing_http
      when: "method in [POST, PUT, DELETE, PATCH]"
      require_approval: true
      approval_message: "Approve {{ method }} request to {{ url }}?"
```

Supported `when` operators:
- Numeric: `>`, `<`, `>=`, `<=`, `==`, `!=`
- String: `in [...]`, `not in [...]`

### State-Scoped HITL - `hitl.states.<name>`

Override HITL behavior for specific states.

```yaml
hitl:
  states:
    browsing:
      tools:
        http:
          require_approval: false
    editing:
      tools:
        http:
          require_approval: true
```

---

## Reasoning

Controls how the agent thinks through complex problems before responding.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `mode` | `string` | `"none"` | `none`, `cot`, `react`, `plan_and_execute`, `auto` |
| `judge_llm` | `string` | `null` | LLM alias for judging reasoning quality |
| `output` | `string` | `"hidden"` | `hidden`, `visible`, `tagged` - can be overridden per state |
| `max_iterations` | `u32` | `5` | Max reasoning iterations (capped at the lower of this and agent-level `max_iterations`) |

```yaml
reasoning:
  mode: auto
  judge_llm: router
  output: tagged
  max_iterations: 5
```

### Reasoning Modes

| Mode | Description |
|------|-------------|
| `none` | No explicit reasoning |
| `cot` | Prompt injection: appends a "think step by step" instruction and parses `<thinking>` tags from the output. Useful for non-thinking models. Distinct from provider reasoning effort. |
| `react` | Prompt injection variant: structures the tool-use loop as Thought -> Action -> Observation. Same caveat as `cot`. |
| `plan_and_execute` | Real orchestration: generates a structured plan (JSON steps), executes each step, synthesizes the result. Adds value regardless of model type. |
| `auto` | Judge LLM classifies each input and picks the best mode |

Note: `cot` and `react` are prompt-level techniques. For OpenAI Responses set `llm.reasoning_effort` instead of `llm.reasoning` or `llm.reasoning_budget_tokens` to control provider reasoning.

### `reasoning.planning`

Extra settings for `plan_and_execute` mode.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `planner_llm` | `string` | `null` | LLM alias for plan generation |
| `max_steps` | `u32` | `10` | Maximum plan steps to execute |
| `available.tools` | `"all"` or `list` | `"all"` | Tools the planner may use after agent, runtime, and state scope narrowing. `"all"` preserves that effective set; a list narrows it further and cannot expose other registered tools. If the effective scope cannot be resolved, planning fails before the planner request. |
| `available.skills` | `"all"` or `list` | `"all"` | Skills the planner may use. Same semantics as `available.tools`. |
| `reflection.enabled` | `bool` | `true` | Enable plan-level reflection on step failures |
| `reflection.on_step_failure` | `string` | `"replan"` | `replan`, `abort`, `skip`, or `continue` |
| `reflection.max_replans` | `u32` | `2` | Maximum replan attempts when steps fail |

```yaml
reasoning:
  mode: plan_and_execute
  planning:
    planner_llm: router
    max_steps: 10
    available:
      tools: [calculator, datetime]
      skills: [math_helper]
    reflection:
      enabled: true
      on_step_failure: replan
      max_replans: 2
```

When `reflection.enabled` is `true` and a plan step fails, the runtime checks `on_step_failure`:

- **replan** - generate a fresh plan and retry (up to `max_replans` times).
- **abort** - stop execution immediately.
- **skip** / **continue** - failed steps are skipped during execution (no retry loop).

If all replans are exhausted the plan is marked `Failed` with the IDs of the failing steps.
Multi-step plan output is synthesized into a coherent response via the LLM instead of returning only the last step's result.

### State-Level Reasoning Override

Individual states can override the global reasoning mode.

```yaml
states:
  states:
    analysis:
      prompt: "Analyze the data carefully."
      reasoning:
        mode: cot
        output: visible
    quick_answer:
      prompt: "Give a quick response."
      reasoning:
        mode: none
```

### Skill-Level Reasoning Override

Individual skills can override reasoning and reflection.

```yaml
skills:
  - id: deep_analysis
    description: "Perform deep analysis"
    trigger: "When user asks for analysis"
    reasoning:
      mode: cot
    reflection:
      enabled: true
    steps:
      - prompt: "Analyze this thoroughly: {{ user_input }}"
```

---

## Reflection

Self-evaluation: the agent checks its own response against criteria and retries if quality is too low.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `enabled` | `bool` or `string` | `false` | `true`, `false`, or `"auto"` |
| `evaluator_llm` | `string` | `null` | LLM alias for evaluation |
| `max_retries` | `u32` | `2` | Maximum re-generation attempts |
| `pass_threshold` | `f64` | `0.7` | Confidence threshold (0.0-1.0). The LLM must say PASS *and* report confidence at or above this value. The comparison uses `f64` without a tolerance: `0.99999999` is below `1.0`, and `0.9` meets `0.9`. |
| `criteria` | `list` | `[]` | Natural-language quality criteria |

In 1.3, the auto judge returns a bare JSON boolean (`true` to evaluate, `false` to keep the response without an evaluation), not `YES`/`NO`. The evaluator returns exactly one `OVERALL: PASS` or `OVERALL: FAIL` line and one `CONFIDENCE: <number>` line in either order, with a finite score in 0..=1. Optional numbered lines such as `1. FAIL - reason` describe individual criteria; omitted criteria have no result. An individual failure does not override the overall verdict. Invalid reports are errors, not reasons to rewrite. A valid failure or below-threshold pass can trigger a rewrite; exhausting the retry limit returns the last answer without converting its evaluation to a pass.

With `enabled: true` or `auto`, streaming turns buffer the main response and emit it as one content chunk after evaluation, so the streamed text always matches the committed `Final`. In `auto` mode the judge decides whether to evaluate only after the response exists.

```yaml
reflection:
  enabled: auto
  evaluator_llm: router
  max_retries: 2
  pass_threshold: 0.7
  criteria:
    - "Response directly addresses the user's question"
    - "Response is complete and accurate"
    - "Response is helpful and clear"
```

---

## Disambiguation

Detect ambiguous user messages and ask clarifying questions before proceeding. Top-level `disambiguation.enabled: true` must create the base manager; state and skill settings only override an active manager and cannot enable the subsystem by themselves.

> **Note:** The router detects ambiguity, classifies its type and generates clarification questions. Compare Luna with Terra on representative requests in your languages before selecting the router.

The detector LLM returns a confidence score (0.0-1.0) for how clear and actionable the user's intent is. The runtime preserves that raw score and applies the effective threshold after resolving layered overrides: skill, then state, then the agent-level detection threshold. Messages scoring below the effective threshold trigger clarification. `required_clarity` remains a separate hard gate when the detector reports a configured field as missing.

### `disambiguation.enabled`

| Detail | Value |
|--------|-------|
| **Type** | `bool` |
| **Default** | `false` |

### `disambiguation.detection`

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `llm` | `string` | `"router"` | LLM alias for detection |
| `threshold` | `f64` | `0.7` | Confidence cutoff (0.0-1.0). Messages below this trigger clarification. Higher = more sensitive and asks more often. |
| `aspects` | `list` | `[missing_target, missing_action, missing_parameters, vague_references]` | Which ambiguity types to check for |
| `prompt` | `string` | _(none)_ | Optional custom detection prompt. Replaces the built-in prompt sent to the detection LLM. Supports `{{ threshold }}`, `{{ effective_threshold }}`, and `{{ required_clarity }}` placeholders in addition to the existing context placeholders. |

Available aspects:
- `missing_target` - unclear what the user is referring to ("Send it" - send what?)
- `missing_action` - unclear what action to take ("The report" - do what with it?)
- `missing_parameters` - key details are missing ("Book a flight" - when? where?)
- `multiple_intents` - message contains multiple possible requests ("Cancel" in a state with multiple intent-labeled transitions)
- `vague_references` - pronouns or references without context ("Do that again" - do what?)
- `implicit_context` - assumes shared knowledge ("The usual" - what is "the usual"?)

### `disambiguation.clarification`

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `style` | `string` | `"auto"` | How to ask: `auto`, `options`, `open`, `yes_no`, `hybrid` |
| `llm` | `string` | _(none)_ | Optional LLM alias for generating clarification questions. Falls back to the detection LLM if not set |
| `max_options` | `u32` | `4` | Max choices in options/hybrid style |
| `include_other_option` | `bool` | `true` | Add an "Other" freeform choice to options/hybrid |
| `max_attempts` | `u32` | `2` | Max clarification exchanges before giving up. The initial question counts as attempt 1 |
| `on_max_attempts` | `string` | `"proceed_with_best_guess"` | Action when limit is reached |

Clarification styles:

| Style | Behavior |
|-------|----------|
| `auto` | LLM picks the best format based on ambiguity type (default) |
| `options` | Multiple choice with labeled options (A, B, C) |
| `open` | Single open-ended question, no options |
| `yes_no` | Single yes/no confirmation question |
| `hybrid` | Options plus a freeform "or describe what you need" |

`on_max_attempts` actions:

| Action | Behavior |
|--------|----------|
| `proceed_with_best_guess` | Continue with the best interpretation (default) |
| `apologize_and_stop` | Apologize and drop the request |
| `escalate` | Trigger HITL approval flow (requires `hitl:` config) |

If the user abandons clarification mid-flow (e.g. "forget it", "never mind") the framework detects this and cancels the pending question gracefully.
If the user switches to a different topic during clarification, the new input is processed from scratch instead of being consumed as a clarification response.

### `disambiguation.context`

Controls model-visible information used by disambiguation. Internal state ownership, required fields, declared intents, and local `in_state` skip checks remain available to the runtime even when their display fields are hidden.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `recent_messages` | `usize` | `5` | Maximum chronological recent messages in detection and clarification prompts. `0` sends no history and disables the memory-derived previous-question skip. Active pending clarification remains manager-owned. |
| `include_state` | `bool` | `true` | Include current state name and prompt in model requests. Local `in_state` checks and confirmation ownership still use the actual state. |
| `include_available_tools` | `bool` | `true` | Include currently granted/state-scoped tool IDs. Scope resolution errors fail the turn instead of exposing the full registry. |
| `include_available_skills` | `bool` | `true` | Compatibility field; current detector and clarifier prompts do not render skill payloads. |
| `include_user_context` | `bool` | `true` | Compatibility field; current detector and clarifier prompts do not render host user context. Reserved ownership metadata is never model-visible. |

### `disambiguation.skip_when`

Conditions that bypass disambiguation entirely. No detection LLM call is made when a condition matches.

| Type | Fields | LLM call? | Description |
|------|--------|-----------|-------------|
| `social` | - | Yes | Greetings, thanks, goodbyes |
| `short_input` | `max_chars` | No | Messages under `max_chars` characters |
| `answering_agent_question` | - | Yes | The skip model decides whether the last visible assistant turn requested information and the current input directly answers it, regardless of language or punctuation. |
| `complete_tool_call` | - | Yes | Direct tool invocations like "What is 2+2?" |
| `in_state` | `states` (list) | No | Skip when in specific named states |
| `custom` | `condition` (string) | Yes | Arbitrary LLM-evaluated condition |

For `answering_agent_question`, the configured skip model receives the assistant utterance and current user input as separate JSON fields. It must return a single object such as `{"answers_previous_question":true}`. `true` bypasses ordinary ambiguity detection for this input; `false` continues to the remaining skip rules or detection and does not itself trigger a question. A malformed reply, including the old text `yes`/`no` or a quoted boolean, is a parse error, not permission to skip. This is an internal model protocol, not a required format for user replies. For `social`, `complete_tool_call` and `custom`, the skip model now returns only a bare JSON boolean, not `yes`/`no` or a quoted string. Only `true` bypasses detection; malformed replies are errors. Social means a greeting, thanks or farewell without an actionable request or confirmation. A complete tool call means a self-contained direct request, not a bare value answering an earlier question. Skipping does not select, authorize or execute a tool.

The check makes one model call when reached with an eligible assistant turn, including turns that do not end in `?`. The manager uses only the adjacent assistant turn in the configured history window. It does not substitute older questions or host question hints when the window is empty or ends with another role. An active pending clarification or confirmation is handled separately, before these rules. Use the existing `disambiguation.skip` role to select a lower-cost multilingual model; an explicit `detection.llm` alias still takes precedence.

### State-Level Disambiguation Override

A state can override agent-level disambiguation settings. Useful for sensitive states (e.g. payment) that need higher clarity. When `require_confirmation: true`, an ambiguous request that has been clarified remains pending: the configured clarification LLM (or its router fallback) asks one language-matched yes/no question for the resolved interpretation, and the runtime does not redispatch or execute a pending skill until the user semantically confirms it. Rejection or abandonment cancels the pending request, and a topic switch is processed as fresh input.

| Field | Type | Description |
|-------|------|-------------|
| `enabled` | `bool` | Enable or disable disambiguation in this state when the manager is active |
| `threshold` | `f64` | Override the agent-level confidence cutoff |
| `require_confirmation` | `bool` | After an ambiguous clarification resolves, require a language-matched semantic yes/no confirmation before redispatch or skill execution. Default: `false`. Clear input does not receive this extra question. |
| `required_clarity` | `list` | Fields that must be explicitly stated. If any are missing, clarification is forced regardless of confidence |

```yaml
states:
  states:
    payment:
      prompt: "Process the payment."
      disambiguation:
        threshold: 0.95
        require_confirmation: true
        required_clarity:
          - amount
          - recipient
```

`required_clarity` values from runtime context, state, and skill configuration are merged and deduplicated. It is a hard gate: if the detector reports any configured field in `what_is_unclear`, clarification is forced even if confidence is above the threshold.

`require_confirmation` does not activate disambiguation and does not affect `Clear` results. It applies only when the active top-level manager has already asked an ambiguity clarification and successfully resolved the user's answer. The resolved input and any pending skill route remain manager-owned until confirmation succeeds. Confirmation questions return `disambiguation.status: awaiting_confirmation`, while ordinary questions retain `awaiting_clarification`. Confirmation outcomes are recorded as privacy-safe structured events rather than added after final response hooks.

Pending clarification and confirmation are cleared by both runtime reset APIs and by snapshot or session restore. A confirmation is also invalidated when the originating state path or its authority generation changes, including a transition away and back to the same path. Pending exchanges use single-owner revisions, and reset, restore, timeout, or state-transition invalidation cannot be undone by an older in-flight clarification or confirmation result. Rejection and abandonment cancel the request, while a topic switch is handled as fresh input.

Confirmation uses one additional LLM call to generate the language-matched question and one later call to classify the user's semantic response. The literal confirmation reply, such as `Yes`, is not retained in conversation memory; the enriched request is retained instead, and privacy-safe structured events record requested, confirmed, rejected, abandoned, exhausted, or invalidated outcomes. If confirmation attempts are exhausted, `escalate` still escalates and `apologize_and_stop` stops. `proceed_with_best_guess` also stops because it cannot bypass an explicit confirmation gate.

### Skill-Level Disambiguation Override

A skill can declare its own disambiguation settings when top-level `disambiguation.enabled: true` has activated the base manager. After the skill router identifies a matching skill, the runtime runs a second disambiguation pass with the skill's override before executing the skill steps.

| Field | Type | Description |
|-------|------|-------------|
| `enabled` | `bool` | Enable skill-level disambiguation |
| `threshold` | `f64` | Override the agent-level confidence cutoff |
| `required_clarity` | `list` | Fields that must be explicitly stated |
| `clarification_templates` | `map` | Static question strings keyed by field name |

```yaml
skills:
  - id: transfer_money
    description: "Transfer money between accounts"
    trigger: "When user wants to send or transfer money"
    disambiguation:
      enabled: true
      threshold: 0.9
      required_clarity:
        - recipient
        - amount
      clarification_templates:
        missing_recipient: "Who should I send the money to?"
        missing_amount: "How much would you like to transfer?"
    steps:
      - prompt: "Process the transfer."
```

Template key lookup order:
1. Match by ambiguity type (`missing_target`, `missing_action`, `missing_parameters`, `vague_reference`)
2. Match by `what_is_unclear` field: for each unclear field (e.g. "recipient"), check `missing_recipient` then `recipient` against template keys
3. No match: fall through to LLM-generated question

> **Note:** Templates are static strings with a fixed language. When a template matches, it is used as-is with no LLM call. For multilingual clarification, omit templates and let the clarifier LLM generate the question instead.
>
> A custom detection prompt fully replaces the built-in schema and confidence instructions. To preserve threshold and required-field behavior, it must request the same structured JSON fields, especially `confidence` and `what_is_unclear`, and should use the effective-threshold and required-clarity placeholders where applicable.

### Full Example

```yaml
disambiguation:
  enabled: true
  detection:
    llm: router
    threshold: 0.7
    aspects:
      - missing_target
      - missing_action
      - missing_parameters
      - multiple_intents
      - vague_references
      - implicit_context
  clarification:
    style: auto
    max_options: 4
    include_other_option: true
    max_attempts: 2
    on_max_attempts: proceed_with_best_guess
  context:
    recent_messages: 5
    include_state: true
    include_available_tools: true
    include_available_skills: true
    include_user_context: true
  skip_when:
    - type: social
    - type: answering_agent_question
    - type: complete_tool_call
    - type: short_input
      max_chars: 5
```

---

## Observability & Tracing

The `observability` block enables privacy-safe latency, token, cost, and trace metrics. It is disabled by default and wraps LLM providers and tools when enabled, so normal chat, skills, process stages, disambiguation detection and clarification, facts, relationships, state transitions, HITL localization, reasoning, and orchestration calls are measured without application code.

```yaml
observability:
  enabled: true
  latency:
    track_llm: true
    track_tools: true
    track_skills: true
    track_orchestration: true
    track_hitl: true
    detailed_breakdown: false
  tokens:
    count_input: true
    count_output: true
    estimate_when_missing: true
    breakdown_by_component: false
  cost:
    enabled: true
    unknown_price_policy: omit
    pricing_file: ./pricing.yaml
    pricing:
      openai/gpt-6.1-terra:
        input_per_1k: 0.001
        output_per_1k: 0.005
  language:
    paths: [detected_language, input.language, user.language]
    fallback: unknown
  aggregation:
    dimensions: [model, purpose, language, state, background]
    percentiles: [0.5, 0.9, 0.95, 0.99]
    window_size: 1000
  privacy:
    include_prompts: false
    include_responses: false
    include_tool_args: false
    include_tool_outputs: false
    max_text_chars: 0
    hash_inputs: true
    redact_keys: [api_key, authorization, token, password, secret]
    redact_paths: [actor_facts, relationship_memory, persona.secrets]
  export:
    formats: [json, csv]
    path: ./observability_data/
    write_report: true
    write_raw_events: false
    raw_events_format: jsonl
  buffer:
    event_buffer: 4096
    raw_event_limit: 10000
    pending_branch_event_limit: 1024
    drop_on_full: true
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `enabled` | `bool` | `false` | Enable telemetry collection |
| `latency.track_llm` | `bool` | `true` | Record LLM call duration |
| `latency.track_tools` | `bool` | `true` | Record tool call duration |
| `latency.track_skills` | `bool` | `true` | Record skill lifecycle events |
| `latency.track_orchestration` | `bool` | `true` | Record multi-agent orchestration lifecycle events |
| `latency.track_hitl` | `bool` | `true` | Record human approval lifecycle events |
| `tokens.count_input` | `bool` | `true` | Include input tokens in token totals |
| `tokens.count_output` | `bool` | `true` | Include output tokens in token totals |
| `tokens.estimate_when_missing` | `bool` | `true` | Estimate token usage when provider usage is absent and mark the source as estimated |
| `tokens.breakdown_by_component` | `bool` | `false` | Reserved for finer component tables; current reports group by configured dimensions |
| `cost.enabled` | `bool` | `true` | Estimate cost from token usage and configured pricing |
| `cost.unknown_price_policy` | `enum` | `omit` | `omit`, `zero`, or `error`; `error` records a cost error tag but does not fail the turn |
| `cost.pricing_file` | `string?` | `null` | Optional JSON/YAML pricing map resolved relative to the agent YAML file |
| `cost.pricing` | `map` | `{}` | Provider/model pricing keyed as `provider/model`; inline values override `pricing_file` |
| `language.paths` | `list` | common language paths | Dotted context paths used for the `language` dimension |
| `aggregation.dimensions` | `list` | `[model, purpose]` | Dimensions for aggregate tables; supports `agent`, `actor`, `model`, `provider`, `alias`, `purpose`, `language`, `state`, `tool`, `skill`, `orchestration_pattern`, `status`, `branch_status`, `runtime_optimization`, `commit_behavior`, `speculative`, and `background`; `runtime_optimization` is reported with the output key `optimization` |
| `aggregation.percentiles` | `list` | `[0.5, 0.9, 0.95, 0.99]` | Validated compatibility setting. Current aggregate latency output remains fixed at p50/p90/p95/p99, and report summaries expose p50/p90/p99; changing this list does not alter those schemas. |
| `aggregation.window_size` | `usize` | `1000` | Rolling event window used for aggregate metrics |
| `privacy.include_prompts` | `bool` | `false` | Retain redacted prompt text in raw event payloads |
| `privacy.include_responses` | `bool` | `false` | Retain redacted response text in raw event payloads |
| `privacy.include_tool_args` | `bool` | `false` | Retain redacted tool arguments, including tool approval arguments and modified arguments |
| `privacy.include_tool_outputs` | `bool` | `false` | Retain redacted tool output and tool/skill failure bodies, including copied error text |
| `privacy.max_text_chars` | `usize` | `0` | Maximum retained characters for text fields; `0` means no raw text retention |
| `privacy.hash_inputs` | `bool` | `true` | Store stable text hashes for correlation without raw text |
| `export.formats` | `list` | `[json]` | Output formats: `json`, `csv`, `jsonl`, `prometheus` |
| `export.path` | `string` | `./observability_data/` | Directory or file path for exported reports and events |
| `export.write_report` | `bool` | `true` | Write aggregate reports after each chat turn when observability is enabled |
| `export.write_raw_events` | `bool` | `false` | Write raw event files; use with privacy settings carefully |
| `export.raw_events_format` | `enum` | `jsonl` | Raw event export format: `jsonl` or `json` |
| `buffer.event_buffer` | `usize` | `4096` | Bounded in-memory event channel capacity |
| `buffer.raw_event_limit` | `usize` | `10000` | Maximum raw events retained for raw export |
| `buffer.pending_branch_event_limit` | `usize` | `1024` | Maximum delayed branch events retained before unfinalized branch events are counted as dropped |
| `buffer.drop_on_full` | `bool` | `true` | Drop and count events when buffers are full instead of blocking |

Positive `privacy.max_text_chars` is a retention limit, not blanket permission for excluded input/output bodies. Source permissions apply before errors, hooks or payloads enter memory/export. Approval completion events retain decision states and trigger structure rather than free-form review/rejection/error text; tool args and modified args use `include_tool_args`. Skipped-tool policy events retain reason presence and structural status, not the free-form reason. Exact local approval and trusted custom hooks are separate surfaces; observability privacy does not configure arbitrary tracing sinks, and the default tracing hooks independently omit approval bodies/rejection reasons.

### Pricing coverage and cached input {#pricing-coverage-and-cached-input-development}

`report.json` includes `provider_usage` when JSON report export is enabled. Check `total.priced` against `total.calls`, not the count of all events: tools and state changes do not need model prices. `estimated_usd: null` means that no estimate is available. A configured zero rate counts as priced, but a `zero` placeholder for an unknown rate does not. The `error` policy tags an unpriced call without failing ordinary chat. A cost-budgeted evaluation still requires an applicable price before dispatch.

Prices must be finite and non-negative. Lookup prefers the registered `provider/model` and then the model alone, ignoring case. Aliases and model names inferred from response text are not pricing keys. To discount confirmed cache reads, add a companion entry for the exact matched key. The `@cached-input/` prefix is reserved. Its input rate cannot exceed the base rate and its output rate must be zero. Without both a rate and a usable read count the estimate uses the flat rate.

```yaml
# Illustrative pricing file, USD per 1,000 tokens. Replace with your own rates.
openai-compatible/model-a: {input_per_1k: 1.0, output_per_1k: 2.0}
"@cached-input/openai-compatible/model-a": {input_per_1k: 0.5, output_per_1k: 0.0}
```

For 100 input tokens including 60 cache reads and 10 output tokens including 3 reasoning tokens, the total is 110 tokens. The estimate is `(40 × 1 + 60 × 0.5 + 10 × 2) / 1000 = $0.09`. Do not add reasoning or cache counts again. A development checkout also supports the optional creation rate below. Service tiers, cache lifetime, long-context adjustments and non-token fees remain outside this estimate.

### Terminal usage warnings (development) {#dashboard-usage}

Optional excerpt for the [interactive dashboard](@/docs/cli.md#task-dashboard). Merge these fields into your existing definition, keeping any existing metadata. The example thresholds are illustrative, not default limits.

```yaml
metadata:
  cli:
    usage_warning: {tokens: 10000, micro_usd: 250000}
observability:
  enabled: true
```

Supply one or both unsigned thresholds. `micro_usd` is millionths of a US dollar (250000 means USD 0.25). Warnings require enabled observations. They compare retained provider events, excluding simulated calls. They do not enforce a spending cap. A known partial amount can trigger a warning; missing prices do not establish remaining credit. Omit `usage_warning` to disable thresholds. Omit observability to keep the default unobserved path. No extra model calls are needed for inspection.

The Linux repository host accepts only `enabled`, `tokens` and `cost` under `observability`, with inline `pricing`, `enabled` and `unknown_price_policy` under `cost`. It rejects pricing files, privacy overrides and exports. Its dashboard does not enable prompt storage or write an observation report. This restriction does not change ordinary agents or turn off separately selected repository diagnostics.

### Per-field usage and partial costs (development) {#usage-fields}

Inspect `provider_usage.calls` in the JSON report. For each call, `fields.input`, `fields.output` and `fields.total` are independent. A present count has a `value` and a `source` of `reported`, `derived` or `estimated`. A missing count is null. An explicit zero is a real value. The original `tokens` object remains available for compatible receipts and whole-text estimates.

| What the provider sends | What to look for |
| --- | --- |
| Input only | The reported input remains intact. A known input rate can give a subtotal while the full cost stays unknown. |
| Output only, including zero | The output value stands on its own. Empty text alone cannot establish an output count. |
| Total only | The total survives without an invented split. No two-rate quote is possible. |
| Input and output without a total | A valid sum can be displayed as `derived`. It cannot satisfy a protocol that requires an explicit settlement total. |
| Inconsistent total | `invalid_usage` and `fields.invalid` flag the conflict. The total is excluded from the quote. |
| Interrupted stream | The latest `provisional` sample is separate. Inspect `status`, `stream_terminal` and `clean_eof` together. |

`tokens.estimate_when_missing` defaults to true. Text estimates count visible characters in messages or replies and round each group of four up. They cannot measure a missing image receipt, tool schema, hidden reasoning or cache use. Set it to false to leave missing values unknown. Disabling `count_input` or `count_output` also masks the corresponding breakdown and the original total. The older event view can still show the enabled side as a filtered sum.

**Synthetic rate card.** Use these entries under `observability.cost.pricing` in an agent with a matching registered model, or in a separate pricing file. Each rate is USD per 1,000 tokens. These are test values.

```yaml
test/model: {input_per_1k: 0.001, output_per_1k: 0.005}
"@cached-input/test/model": {input_per_1k: 0.0001, output_per_1k: 0}
"@cache-creation-input/test/model": {input_per_1k: 0.002, output_per_1k: 0}
```

The reserved `@cache-creation-input/` prefix selects one creation rate for the exact base key. Set its output rate to zero. Creation may cost more than ordinary input. Omit a companion to use the base input rate for that class. No rate is inferred from a model alias or a response body.

With 10,000 input tokens including 8,000 cache reads, the known input cost is **$0.0028**. A further 2,000 output tokens including 1,500 reasoning tokens bring the total to 12,000 tokens and **$0.0128**. Removing the read discount gives **$0.0200**. For a separate Messages request, 3,000 ordinary input tokens plus 2,000 reads and 1,000 writes cost **$0.0052** at these rates.

Use `pricing_key`, `pricing_basis` and `pricing` to inspect the applied rate and cost of each side. `subtotal_usd` covers eligible, independently known components. It excludes text estimates, incompatible model identities and simulated calls. `estimated_usd` retains full-call estimates at the registered price. These amounts can overlap. Never add them or treat either one as an invoice or a spending limit.

### Pricing file example

Prices below are USD per **1,000 tokens**, not per million. With 2,000 uncached input tokens and 500 billed output tokens, a short Standard request costs an estimated $0.0045 on Terra or $0.00045 on Luna. These two flat rates do not account for caching, long contexts, processing tiers or tool fees. Check [current pricing](https://developers.openai.com/api/docs/pricing/) before a run. This is a reporting estimate, not a spending limit.

Use `cost.pricing_file` when several agents should share one pricing table. Relative paths are resolved from the agent YAML file directory. Inline `cost.pricing` entries override file-loaded entries with the same key.

Agent YAML:

```yaml
observability:
  enabled: true
  cost:
    enabled: true
    pricing_file: ./pricing.yaml
    unknown_price_policy: omit
    pricing:
      # Inline override for this agent. This wins over pricing.yaml.
      openai/gpt-6.1-terra:
        input_per_1k: 0.001
        output_per_1k: 0.005
```

`pricing.yaml`:

```yaml
# Shared model pricing for observability examples.
#
# https://developers.openai.com/api/docs/pricing/ (2026-12-18)
# Standard short-context text, USD per 1,000 uncached input or output tokens.
# Flat estimates exclude caching, long-context adjustments and service fees.
# Inline observability.cost.pricing entries in an agent YAML override these values.
openai/gpt-6.1-terra:
  input_per_1k: 0.001
  output_per_1k: 0.005
openai/gpt-6-luna:
  input_per_1k: 0.0001
  output_per_1k: 0.0005
```

Raw prompts, responses, tool arguments, tool outputs, context values, actor facts, relationship memory, persona secrets, approval details, tags, and error text are not retained by default. If raw payloads are enabled, configured keys and dotted paths are redacted recursively, text values are truncated on Unicode character boundaries, and stable hashes can be retained for correlation.

Common `purpose` labels include `main_response`, `skill_routing`, `skill_prompt`, `process_detect`, `process_extract`, `process_validate`, `process_transform`, `disambiguation_detection`, `disambiguation_clarification`, `state_transition_evaluation`, `context_extraction`, `summarization`, `reflection_decision`, `reflection_evaluation`, `plan_generation`, `plan_step`, `facts_extraction`, `relationship_update`, `hitl_localization`, `orchestration_routing`, `orchestration_aggregation`, and `orchestration_conversation`.

Prometheus support currently renders text exposition output and writes it to a `.prom` file when `export.formats` includes `prometheus`. There is no built-in scrape server in YAML or CLI mode yet. To connect Prometheus today, either export a `.prom` file for the node_exporter textfile collector or expose `agent.observability().render_prometheus()` from your own Rust HTTP endpoint.

---

## Runtime Optimization

The `runtime` block controls tool-schema prompt rendering and opt-in latency optimizations. `tool_schema_prompt_mode` defaults to `full`; use `compact` to include only tool names, descriptions, required fields, and property types in the generated prompt. Runtime optimization is disabled by default, so existing agents keep the same serial response behavior unless `runtime.optimization.enabled` is explicitly enabled.

```yaml
runtime:
  tool_schema_prompt_mode: full
  optimization:
    enabled: true
    max_speculative_llm_calls_per_turn: 0
    pre_response_deterministic_transitions: true
    pre_response_extractors: false
    speculative_state_transitions: false
    speculative_skill_routing: false
    speculative_reasoning_auto: false
    parallel_post_turn_memory: true
    parallel_orchestration_vote_extraction: true
    background_observability_export: false
    streaming_policy: preflight_only
    max_parallel_runtime_tasks: 4
    post_turn:
      facts:
        mode: background
        await_before_next_turn: same_actor
      relationships:
        mode: background
        await_before_next_turn: same_actor
      sessions:
        mode: inline_serial
        await_before_next_turn: always
      memory_compression:
        mode: inline_serial
        await_before_next_turn: always
      max_background_tasks: 16
      on_background_overflow: run_inline
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `tool_schema_prompt_mode` | enum | `full` | Tool schema rendering for generated prompts: `full` includes complete JSON schema properties; `compact` includes names, descriptions, required fields, and property types |
| `enabled` | `bool` | `false` | Enable runtime optimization behavior |
| `max_speculative_llm_calls_per_turn` | `u32` | `0` | Per-turn cap for branch-managed speculative LLM calls; must be greater than zero when speculative flags are enabled and no larger than `max_parallel_runtime_tasks` |
| `pre_response_deterministic_transitions` | `bool` | `false` | Check transitions explicitly marked `timing: pre_response` before old-state response generation |
| `pre_response_extractors` | `bool` | `false` | Run current-state extractors before pre-response selection for all pre-response candidates; transition-level `run_extractors` keeps extraction scoped to that route |
| `speculative_state_transitions` | `bool` | `false` | Enables `timing: parallel` response-independent transition branches beside a main response draft |
| `speculative_skill_routing` | `bool` | `false` | Runs pure skill selection beside a main response draft; skill execution happens only after the skill branch wins. When skills are defined but this flag is off (or the branch cannot be scheduled), skill selection still runs serially after transition routing resolves, so speculation never bypasses a skill |
| `speculative_reasoning_auto` | `bool` | `false` | Runs the auto reasoning judge beside a plain draft; non-`none` decisions discard the draft and run the committed reasoning path. Auto speculation requires capacity for both draft and judge calls |
| `parallel_post_turn_memory` | `bool` | `false` | Run inline facts and relationship maintenance concurrently when possible |
| `parallel_orchestration_vote_extraction` | `bool` | `false` | Run voting extraction concurrently while preserving declaration order; bounded by `max_parallel_runtime_tasks` |
| `background_observability_export` | `bool` | `false` | Reserved and rejected until immutable export snapshots are available |
| `streaming_policy` | enum | `preflight_only` | `preflight_only`, `buffer_until_routing_done`, or `disabled`; buffered routing requires `streaming.enabled: true` and positive `streaming.buffer_size`. `preflight_only` and `buffer_until_routing_done` both run pre-response deterministic routing before the stream opens; `disabled` skips every optimized streaming step including preflight, so `timing: pre_response` transitions only fire in blocking turns. Buffered speculative streaming applies to response-independent parallel state-transition routing plus serial skill selection; any non-`none` reasoning mode falls back to the serial streaming path. The buffer limit applies while routing (transition and skill selection) is unresolved |
| `max_parallel_runtime_tasks` | `usize` | `4` | Bounds optimized internal work such as vote extraction; must be greater than zero |
| `post_turn.facts.mode` | enum | `inline_serial` | `inline_serial`, `inline_parallel`, or `background` |
| `post_turn.facts.await_before_next_turn` | enum | `always` | `never`, `same_actor`, or `always` |
| `post_turn.relationships.mode` | enum | `inline_serial` | `inline_serial`, `inline_parallel`, or `background` |
| `post_turn.relationships.await_before_next_turn` | enum | `always` | `never`, `same_actor`, or `always` |
| `post_turn.sessions` | object | `inline_serial` / `always` | Reserved unless left at the default policy |
| `post_turn.memory_compression` | object | `inline_serial` / `always` | Reserved unless left at the default policy |
| `post_turn.max_background_tasks` | `usize` | `16` | Background maintenance queue limit |
| `post_turn.on_background_overflow` | enum | `run_inline` | `run_inline`, `drop`, or `error` |

### How to choose runtime optimization fields

Use the smallest flag that matches the latency problem you are solving. These settings are independent, but speculative settings share the same per-turn caps.

| Goal | Enable | Also configure | What happens |
|------|--------|----------------|--------------|
| Skip an old-state response when a guard or resolved intent already proves the next state | `pre_response_deterministic_transitions` | Mark the transition with `timing: pre_response`; use `guard` or `intent` | The runtime commits the transition before the main LLM call and answers from the new state. No speculative LLM branch is needed. |
| Let a response-independent natural-language route race a main draft | `speculative_state_transitions` | Mark the transition with `timing: parallel`; set `max_speculative_llm_calls_per_turn >= 2` and `max_parallel_runtime_tasks >= 2` | The runtime starts a main draft and a transition branch. If the transition wins, the draft is discarded before it can write memory or run tools. |
| Let skill selection race a normal response | `speculative_skill_routing` | Define skills and leave no pending skill clarification; set enough speculative call capacity for draft + router | The branch performs pure selection only. Skill disambiguation and skill steps run after the skill branch wins. Whenever the skill branch does not run (flag off, low caps, or scheduling failure) while other branches do, skill selection runs serially after transition routing resolves and still wins over the draft. |
| Avoid waiting for auto reasoning on simple turns | `speculative_reasoning_auto` | Set `reasoning.mode: auto`; set capacity for both draft and judge calls | The plain draft and judge branch run together. `none` commits the draft; deeper modes discard the draft and run the committed reasoning path. Low caps fall back to the serial judge path. |
| Hide stale stream chunks while a parallel transition is unresolved | `streaming_policy: buffer_until_routing_done` plus `speculative_state_transitions` | Set `streaming.enabled: true`; set positive `streaming.buffer_size`; use a response-independent `timing: parallel` transition; keep `reasoning.mode: none` | Main-stream chunks are hidden while routing is unresolved. If the route or a serially selected skill wins, stale chunks are discarded. The buffer limit applies only while routing is unresolved. Agents with a non-`none` reasoning mode use the serial streaming path instead. |
| Move future-turn actor memory work out of the response tail | `parallel_post_turn_memory` and/or `post_turn.*.mode: background` | Configure facts or relationships memory and choose `await_before_next_turn` freshness | Facts and relationship updates can run inline in parallel or in the background. Same-actor freshness can wait only when the same actor continues. |
| Speed up vote extraction in concurrent orchestration | `parallel_orchestration_vote_extraction` | Set `max_parallel_runtime_tasks` for the extraction batch size | Vote extraction runs in bounded parallel, then results are restored to declaration order before tie-breaking. |

Speculative settings should normally start with a small cap:

```yaml
runtime:
  optimization:
    enabled: true
    max_speculative_llm_calls_per_turn: 2
    max_parallel_runtime_tasks: 2
```

Use observability when enabling speculative settings so discarded token and cost exposure is visible:

```yaml
observability:
  enabled: true
  aggregation:
    dimensions: [branch_status, runtime_optimization, commit_behavior, speculative]
```

See [Concepts](@/docs/concepts.md#runtime-optimization) for the branch commit/discard model and [Evaluation](@/docs/evaluation.md#observability-results) for branch metric assertions.

Pre-response transitions are only safe when they do not need assistant response text. They must be deterministic, so `timing: pre_response` requires a `guard` or `intent` and must not include natural-language `when` text.

Parallel transitions are speculative and response-independent. They are accepted only when `runtime.optimization.enabled: true`, `speculative_state_transitions: true`, and `max_speculative_llm_calls_per_turn > 0`. A parallel transition may use a natural-language `when`, but the evaluation prompt uses only the current user input and context, not assistant response text.

```yaml
states:
  initial: greeting
  states:
    greeting:
      prompt: "Ask what the user needs."
      transitions:
        - to: billing
          guard:
            context:
              request.topic:
                eq: billing
          timing: pre_response
          requires_response: false
    billing:
      prompt: "Help with billing."
```

A speculative main draft is inert until it wins. Losing drafts are discarded without writing assistant memory, executing parsed tool calls, mutating context, or firing final response hooks. Plain drafts commit only when they preserve the equivalent serial path. A `committed` branch is the winner selected into the one committed runtime path; the label does not mean that an external transaction succeeded or that provider calls, tool effects, network requests, processes, or effects already observed before consumer drop can be rolled back. Forced reasoning modes use the serial path, and auto reasoning speculation runs only when both the draft and judge branch fit the configured caps. Branch-managed LLM calls are finalized in observability with `branch_status`, `optimization`, `commit_behavior`, `winner`, and `speculative` dimensions. Low speculative caps schedule only behavior-preserving branches; skipped branch families fall back to the serial committed path.

```yaml
runtime:
  optimization:
    enabled: true
    max_speculative_llm_calls_per_turn: 4
    speculative_state_transitions: true
    speculative_skill_routing: true
    speculative_reasoning_auto: true
    streaming_policy: buffer_until_routing_done
    max_parallel_runtime_tasks: 4
```

Buffered streaming with `buffer_until_routing_done` hides unresolved main-stream text while a parallel state-transition branch can still discard it. The buffer limit applies while routing is unresolved. Once the transition branch misses or fails, later chunks are not counted against that unresolved-route buffer. If the route wins, stale buffered text is dropped and the committed route response is emitted. If the main branch wins, buffered chunks are emitted only when they still match the committed response; otherwise the committed response content is emitted.

**Development checkout.** Scheduling decides when memory work runs. It does not grant another model call. With [Rust host limits](@/docs/rust-api.md#host-call-limits), background facts, relationship updates and inline overflow use the initiating host's allowance. Keep that scope open through the drain to authorize queued work. An ordinary turn can return a response even if optional maintenance fails.

Background facts and relationship updates use actor-scoped ordering. Freshness waits are task-aware: `facts.await_before_next_turn` flushes pending fact tasks, and `relationships.await_before_next_turn` flushes pending relationship tasks. Use `same_actor` when low response tail latency is acceptable but the next turn from the same actor must see fresh memory.

---

## Streaming & Parallel Tools

### `streaming`

Token streaming requires a backend that implements it. Check [streaming and fallback](@/docs/providers.md#streaming-and-fallback) for both model aliases. The `deepseek` and `phind` compatibility presets reject direct streaming and cannot receive a blocking substitution after a stream fails to open.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `enabled` | `bool` | `true` | Declare streaming availability for runtime optimization validation. It does not select the CLI mode or block a Rust host from calling `chat_stream()` directly. |
| `buffer_size` | `usize` | `256` | Stream chunk buffer size. For `buffer_until_routing_done`, this limits hidden chunks while routing is unresolved |
| `include_tool_events` | `bool` | `true` | Stream tool call events |
| `include_state_events` | `bool` | `true` | Stream state transition events |

```yaml
streaming:
  enabled: true
```

> **Note:** Content chunks can reach a streaming consumer before output processing, reflection, or transition replacement completes. `chat_stream_events()` exposes the processed authoritative response as its final event, but final processing does not retroactively sanitize provisional chunks that were already displayed. When a post-response transition fires with regeneration disabled, the already-streamed content is the committed content and is not emitted again. Configured LLM retry and `on_failure` fallback apply only while opening the main stream. Once opened, a provider failure ends the stream without replay, even before the first delta. Rejected input (`process.input` validation) finalizes the turn as a normal response in both blocking and streaming execution. Turns with reflection `enabled: true` or `auto`, or with `reasoning.mode: cot` or `react`, buffer the main response and emit it as one content chunk so provisional output matches the committed content; plain turns keep token-level streaming.

`metadata.cli.streaming: true` selects streaming for the CLI. `--stream` turns it on; omitting that flag does not turn off a YAML preference. A Rust host can call legacy `chat_stream()` for the existing chunk-plus-`Done` contract or `chat_stream_events()` for provisional chunks followed by one authoritative `Final(AgentResponse)`. The CLI, TUI, and streamed eval turns use the complete event stream so final content, metadata, and committed tool-call records remain available.

### `parallel_tools`

The runtime can run calls from the same model response concurrently only if every call in the batch is safe to run in parallel. Otherwise it runs the entire batch serially. Results stay in request order.

With a limit of two, independent calls A and B can start together. If B finishes first, C can start while A is still running. The model still receives A, B and C in order after the batch joins. This limit does not tell the model how many calls to propose.

When independence is uncertain, the runtime waits for the current group to finish before starting the next one. Examples include managed tasks, conditional tool grants, approval rules, rate limits and configured fallback tools. Calls requiring user interaction make the batch serial. Modified arguments and fallback operations must pass their own safety checks; an unsettled effect can prevent further execution in that parallel batch.

Use unique call IDs within a batch. In the prompt JSON protocol, omitting IDs still generates them automatically, but duplicate explicit IDs are rejected before dispatch.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `enabled` | `bool` | `true` | Set to `false` to run calls serially |
| `max_parallel` | `usize` | `5` | Maximum concurrent calls per batch; must be positive when enabled |

```yaml
parallel_tools:
  enabled: true
  max_parallel: 3
```

`max_parallel: 0` fails validation even if `enabled` is omitted or the model would request only one call. With `enabled: false`, the runtime preserves `0` but does not use it. Set a positive limit before re-enabling parallel execution.

If an older configuration enabled parallel execution with a zero limit, correct it before starting a new task. A saved task may require the original configuration for restoration; changing the limit does not migrate its checkpoint.

---

## MCP (Model Context Protocol)

MCP tools are declared inline in the `tools` list (not as a separate top-level block). See the [Tools section](#mcp-tool) for the full syntax.

Since 1.2, HTTP-based MCP connections limit non-streaming JSON response bodies to 16 MiB and HTTP error bodies to 64 KiB. Responses exceeding these limits fail the transport call; the client does not return a truncated tool result. HTTPS uses native TLS with certificate verification enabled.

### Quick Reference

```yaml
tools:
  - name: filesystem
    type: mcp
    transport: stdio         # stdio | http | sse
    command: npx
    args: ["-y", "@modelcontextprotocol/server-filesystem", "./"]
    startup_timeout_ms: 15000
    security:
      blocked_functions: []
    views:
      fs_read:
        functions: [read_file, search_files]
        description: "Read-only operations"
      fs_write:
        functions: [write_file, create_directory]
        description: "Write operations"
```

| Field | Type | Description |
|-------|------|-------------|
| `name` | `string` | Tool identifier, also the parent tool name |
| `type` | `string` | Must be `"mcp"` |
| `transport` | `string` | `stdio` (spawn process), `http`, or `sse` |
| `command` | `string` | Command to spawn (for `stdio`) |
| `args` | `list` | Command arguments |
| `env` | `map` | Environment variables for the spawned process |
| `startup_timeout_ms` | `u64` | Max time to wait for server startup |
| `security.blocked_functions` | `list` | Functions to block from discovery |
| `views` | `map` | Named subsets of discovered functions |

---

## Persona (Agent Identity)

The `persona:` section defines structured identity, personality traits, goals, secrets, and evolution rules for an agent. Persona is prepended to the system prompt automatically and coexists with `system_prompt`.

### Minimal Persona

```yaml
persona:
  identity:
    name: "Alex"
    role: "Customer Support"
    description: "Friendly support agent for general inquiries"
  traits:
    personality: [helpful, patient, professional]
    speaking_style: "warm, professional, concise"
```

### `persona.identity`

| Field | Type | Description |
|-------|------|-------------|
| `name` | `string` | **Required.** Display name |
| `role` | `string` | **Required.** Functional role description |
| `description` | `string` | Short one-liner for UI/API responses |
| `backstory` | `string` | Rich background text. Supports Jinja2 templates with context values |
| `affiliation` | `string` | Group, organization, team, faction, or department (domain-neutral) |

### `persona.traits`

| Field | Type | Description |
|-------|------|-------------|
| `personality` | `list` | Core personality descriptors (e.g., `[disciplined, suspicious, loyal]`) |
| `values` | `list` | What the agent cares about |
| `fears` | `list` | What the agent avoids |
| `speaking_style` | `string` | Speaking style instruction included verbatim in the prompt |

### `persona.goals`

| Field | Type | Description |
|-------|------|-------------|
| `primary` | `list` | Public goals included in the LLM prompt |
| `hidden` | `list` | Goals NOT included in the prompt. For programmatic access only (application code reads via `persona_manager()`) |

### `persona.secrets`

Secrets are information the agent withholds until context conditions are met. Each secret has a `content` string and optional `reveal_conditions`.

```yaml
persona:
  secrets:
    - content: "Investigating a smuggling ring"
      reveal_conditions:
        all:
          - context:
              relationships.current_actor.trust:
                gte: 0.8
          - context:
              actor.is_watch_member:
                eq: true
    - content: "Manual-only secret"
      # No reveal_conditions = never auto-revealed (API-only)
```

Conditions use the same typed matchers as state machine guards: `eq`, `neq`, `gt`, `gte`, `lt`, `lte`, `in`, `exists`. Combine with `all:` (every condition must pass) or `any:` (at least one).

### `persona.evolution`

Controls how the persona changes over time.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `enabled` | `bool` | `false` | Allow `evolve()` calls from Rust API and hooks |
| `allow_llm_evolve` | `bool` | `false` | Also register a `persona_evolve` tool for the LLM (double opt-in) |
| `mutable_fields` | `list` | `[]` | Dot-notation paths that may be mutated (e.g., `traits.personality`, `goals.primary`) |
| `track_changes` | `bool` | `false` | Keep an audit trail of all mutations |

Valid `mutable_fields` paths: `identity.name`, `identity.role`, `identity.description`, `identity.backstory`, `identity.affiliation`, `traits.personality`, `traits.values`, `traits.fears`, `traits.speaking_style`, `goals.primary`, `goals.hidden`. Secrets paths are always rejected.

```yaml
persona:
  evolution:
    enabled: true
    allow_llm_evolve: true
    track_changes: true
    mutable_fields:
      - traits.personality
      - traits.speaking_style
      - goals.primary
```

### `persona.templates`

Reference a reusable persona template registered via the Rust API.

| Field | Type | Description |
|-------|------|-------------|
| `base` | `string` | Name of the registered persona template |
| `overrides` | `map` | Dot-notation field overrides applied on top of the base |

```yaml
persona:
  templates:
    base: "guard_base"
    overrides:
      identity.name: "Captain Tam"
      identity.backstory: "A former sailor turned guard."
  goals:
    primary: [protect_harbor]
```

### `persona.max_prompt_tokens`

Optional token cap for the persona section. When the full rendering exceeds this limit, a condensed format is used (name, role, personality, speaking style only - backstory, values, fears, goals, and secrets are dropped).

### Prompt Injection Order

Persona is injected **after** `prompt_mode` is applied, so it always survives `prompt_mode: replace`.

| `prompt_mode` | Resulting system prompt |
|---------------|------------------------|
| `append` (default) | `[persona] + [base_prompt] + [state_prompt]` |
| `replace` | `[persona] + [state_prompt]` |
| `prepend` | `[persona] + [state_prompt] + [base_prompt]` |

### Full Persona Example

```yaml
persona:
  identity:
    name: "Captain Elira"
    role: "Harbor Guard Captain"
    description: "A disciplined former soldier guarding the harbor"
    backstory: |
      Former soldier who served in the Eastern Campaign.
      Now guards the harbor after losing faith in the army.
    affiliation: "Harbor Watch"
  traits:
    personality: [disciplined, suspicious, loyal]
    values: [duty, order, justice]
    fears: [civil_unrest, betrayal]
    speaking_style: "formal military cadence, short clipped sentences"
  goals:
    primary:
      - protect_harbor
      - investigate_smuggling
    hidden:
      - "Find the spy within the Watch"
  secrets:
    - content: "Investigating a smuggling ring"
      reveal_conditions:
        all:
          - context:
              relationships.current_actor.trust:
                gte: 0.8
          - context:
              actor.is_watch_member:
                eq: true
  evolution:
    enabled: true
    mutable_fields:
      - traits.personality
      - traits.speaking_style
    track_changes: true
    allow_llm_evolve: false
  max_prompt_tokens: 400
```

---

## Spawner (Dynamic Agent Spawning)

The `spawner:` section lets a parent agent create and manage child agents at runtime. Child agents can be spawned from inline YAML, `AgentSpec` objects, or named Jinja2 templates. A central registry tracks spawned agents and provides inter-agent messaging.

Four management tools are automatically registered when `spawner:` is present: `spawn_agent`, `send_agent_message`, `list_agents`, and `remove_agent`. Grant them with `management_tools` or under top-level `tools:` when the parent LLM should call them.

### Basic Configuration

```yaml
spawner:
  management_tools: true
  shared_llms: true
  max_agents: 50
  name_prefix: "npc_"
  shared_context:
    world_name: "Eldoria"
    setting: "medieval fantasy"
  allowed_tools:
    - echo
    - calculator
    - datetime
  templates:
    simple_npc: |
      name: "{{ name }}"
      system_prompt: "You are {{ name }}, a {{ role }} in {{ context.world_name }}."
      llm:
        provider: openai
        model: gpt-6.1-terra
        protocol: responses
        reasoning_effort: low
```

### File-Based Templates

Templates can reference separate `.yaml` files instead of inline strings. File paths are resolved relative to the parent YAML's directory.

```yaml
spawner:
  templates:
    # File-based template (recommended for complex templates)
    npc_base:
      path: ./templates/npc_base.yaml
    # Inline template (backward compatible)
    simple_npc: |
      name: "{{ name }}"
      system_prompt: "You are {{ name }}."
```

### Field Reference

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `management_tools` | `bool` or `list` | `false` | Grant management tools. `true` grants all four; a list grants only selected IDs. |
| `shared_llms` | `bool` | `false` | Use the inherited parent registry as authoritative. Every child-referenced alias must exist in it. |
| `shared_storage` | storage object | - | Create one backend and give each child a collision-safe `NamespacedStorage` view. |
| `max_agents` | integer | - | Limit reserved or registered spawner-managed slots, including in-flight builds. Omitted means unlimited by this counter. |
| `name_prefix` | `string` | - | Auto-name agents (e.g. `npc_001`, `npc_002`) |
| `shared_context` | `map` | - | Key-value pairs injected into every spawned agent's template as `context.*` |
| `allowed_tools` | `list` | - | Allow child top-level tool declarations. Any disallowed declaration rejects the complete child. |
| `templates` | `map` | - | Named YAML templates. Values are either inline strings or `{ path: "..." }` objects. |
| `auto_spawn` | `list` | `[]` | Child IDs and YAML paths to build and register during parent configuration. Any child failure aborts configuration. |
| `orchestration_tools` | `bool` or `list` | `false` | Register and grant all five orchestration tools, or only selected IDs. |

### Spawner Tools

| Tool | Description |
|------|-------------|
| `spawn_agent` | Spawn an agent from a description (via LLM-generated YAML or named template) |
| `send_agent_message` | Send a message to another registered agent and get its response |
| `list_agents` | List all registered agents as JSON |
| `remove_agent` | Remove an agent from the registry by ID |

### Management Tools

`management_tools` registers and grants dynamic agent-management tools. It accepts `true` for all four tools, or a list of selected tool IDs.

```yaml
# Each YAML document below is a separate alternative.
spawner:
  management_tools: true

---
# Or selectively:
spawner:
  management_tools:
    - spawn_agent
    - send_agent_message
    - list_agents
```

### Template Variables

In templates, caller-provided variables are top-level (`{{ name }}`, `{{ role }}`). Shared context values use the `context.` prefix (`{{ context.world_name }}`). Templates are rendered with Jinja2 (minijinja).

### Security

`allowed_tools` is a declaration allowlist, not a complete sandbox. Built-in names are compared by canonical ID; any child top-level tool declaration outside the allowlist rejects the child instead of stripping its spec. Hosts still own provider credentials, network and filesystem isolation, storage policy, and generated grants from other features.

Every child ID must be at most 128 bytes, use only ASCII letters, digits, `_`, `-`, or `.`, and must not be empty, `.`, `..`, end in `.`, or use a Windows-reserved first stem. Active nested child spawners are rejected in v1 across dynamic spawn, auto-spawn, and restore paths.

### Auto-Spawn (Pre-Spawn Agents at Startup)

`auto_spawn` creates agents from YAML files when the parent agent starts. These agents are registered in the `AgentRegistry` and available for orchestration states (`delegate`, `concurrent`, `group_chat`).

```yaml
spawner:
  shared_llms: true
  auto_spawn:
    - id: billing
      agent: agents/billing_agent.yaml
    - id: technical
      agent: agents/technical_agent.yaml
    - id: sales
      agent: agents/sales_agent.yaml
```

| Field | Type | Description |
|-------|------|-------------|
| `auto_spawn[].id` | `string` | Registry ID for this agent (referenced by `delegate`, `concurrent`, etc.) |
| `auto_spawn[].agent` | `string` | Path to the agent YAML file (resolved relative to the parent YAML directory) |

When `shared_llms: true`, auto-spawned agents use the parent's authoritative LLM registry without constructing child-local providers or reading child provider credentials. Every child-referenced alias must exist in that registry. When false, the child configures its own declared providers. File read, strict parsing, admission, provider, feature, storage-readiness, or registration failure aborts `auto_configure_spawner()`; the parent is not returned with a partial declared topology.

### Orchestration Tools

`orchestration_tools` registers and grants multi-agent coordination patterns as tools that the LLM can call at runtime. This enables dynamic orchestration where the LLM decides which agents to involve.

```yaml
spawner:
  shared_llms: true
  orchestration_tools: true    # register and grant all 5 orchestration tools
  # or selectively:
  # orchestration_tools: [route_to_agent, pipeline_process, concurrent_ask, group_discussion, handoff_conversation]
  templates:
    merchant:
      system_prompt: "You are a merchant."
```

| Tool | Description |
|------|-------------|
| `route_to_agent` | Route input to one candidate agent. A routing role bound to an explicit `protocol: decisions` preset uses [structured choice](@/docs/providers.md#openai-decisions-development). |
| `pipeline_process` | Chain agents sequentially with per-stage Jinja2 templates (`{{ user_input }}`, `{{ previous_output }}`, `{{ original_input }}`, `{{ stages.<agent_id> }}`) |
| `concurrent_ask` | Ask multiple agents the same question in parallel and aggregate |
| `group_discussion` | Run a multi-agent conversation on a topic |
| `handoff_conversation` | Start with one agent and allow dynamic handoffs to others |

Accepts `true` (all 5 tools) or a list of specific tool names.

---

## Evaluation Suites

Evaluation suites are separate YAML files used by `ai-agents-cli eval`. They are not agent specs; they describe scenarios, fixtures, assertions, and output behavior for testing an agent through the normal runtime path. For practical workflows such as record/replay cassettes and live LLM smoke tests, see [Evaluation](@/docs/evaluation.md).

```yaml
name: Basic Chat Eval
agent: ../../../yaml/basic/simple_chat.yaml
settings:
  timeout_per_turn_ms: 5000
  retries: 0
  isolation: scenario
fixtures:
  llm:
    mode: mock
    responses:
      - "Hello! I can help with that."
scenarios:
  - id: hello-smoke
    name: Basic response is returned
    tags: [basic, smoke]
    language: en
    turns:
      - input: Hello
        assert:
          response_not_empty: true
          response_contains: "Hello"
```

### Suite fields

A suite is the outer test document. It is intentionally separate from the agent YAML so the same agent can be tested with several datasets, fixture modes, or CI policies.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `name` | `string` | required | Human-readable suite name used in `summary.md`, `summary.json`, and JUnit output. Must not be empty. |
| `agent` | `path?` | `null` | Agent YAML path resolved relative to the suite file. CLI `--agent` overrides this, which is useful when the same suite should run against several agent variants. |
| `settings` | `map` | defaults | Execution policy for timeouts, retries, isolation, concurrency, fail-fast, provider overrides, and output redaction. |
| `observability` | `map?` | `null` | Optional observability config attached only for eval runs. Use this when eval reports should include latency, token, cost, or purpose metrics. CLI `--observability` creates a safe default when this is omitted. |
| `fixtures` | `map` | empty | Replaces external dependencies during eval: mock/replay/record/real LLMs, mock tools, context files, and local HTTP routes. |
| `scenarios` | `list` | empty | Test cases. Active scenarios must define `turns` or `steps`; duplicate IDs are rejected. |

Execution order is: load suite -> validate suite -> filter scenarios -> create an isolated workspace -> build the agent -> apply fixtures and context -> run turns or steps -> evaluate assertions -> write reports.

### `settings`

```yaml
settings:
  timeout_per_turn_ms: 30000
  retries: 0
  retry_delay_ms: 1000
  isolation: scenario
  parallel: false
  max_concurrent: 4
  fail_fast: false
  redact_outputs: true
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `timeout_per_turn_ms` | `u64` | `30000` | Milliseconds allowed for one turn |
| `timeout_per_scenario_ms` | `u64?` | `null` | Milliseconds allowed for one scenario attempt |
| `retries` | `u32` | `0` | Retry failed scenarios before final status |
| `retry_delay_ms` | `u64` | `1000` | Delay between attempts |
| `isolation` | enum | `scenario` | `scenario` uses a fresh runtime per attempt; `turn` resets between turns; `suite` and `none` are rejected until shared-run isolation is hardened |
| `parallel` | `bool` | `false` | Run scenarios concurrently when `isolation: scenario` and no scenario env overlays are used |
| `max_concurrent` | `usize` | `4` | Maximum concurrently running scenarios |
| `fail_fast` | `bool` | `false` | Stop after the first failed or errored scenario; runs serially |
| `redact_outputs` | `bool` | `true` | Store `[redacted]` for inputs, responses, and string assertion details; raw evidence is omitted from JSON outputs |
| `temperature` | `f32?` | `null` | Overrides all agent temperatures. Omit when any selected model disallows sampling, including the Terra reasoning examples. |
| `seed` | `u64?` | `null` | Stores `extra.seed` in the eval LLM configuration. Omit for Responses: that adapter rejects this extra. Current built-in adapters do not forward that top-level key to provider requests or include it in client-cache identity; custom providers may interpret it. Do not claim deterministic live eval from this field. |

`isolation: scenario` is the recommended default. It creates a fresh runtime and temp workspace per scenario attempt. `isolation: turn` resets conversation state between direct turns, while still reapplying fixture/scenario context. `isolation: suite` and `isolation: none` are rejected until shared-run isolation has a stronger public contract.

Use `parallel: true` or CLI `--parallel <N>` for faster CI runs across independent scenarios. Parallel execution requires `isolation: scenario` and cannot be combined with process environment overlays because environment variables are process-global.

### `fixtures`

```yaml
fixtures:
  context:
    user:
      id: customer_42
      tier: vip
  context_file: ./fixtures/default_context.json
  tools:
    lookup_order:
      output:
        id: ORD-1042
        status: cancellable
  llm:
    mode: mock
    responses:
      - "Mocked response text"
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `context` | object | `{}` | Runtime context applied after `context_file` |
| `context_file` | path? | `null` | JSON context file resolved relative to the suite file |
| `files` | map | `{}` | At most 256 relative UTF-8 files / 8 MiB, materialized inside the attempt without overwriting an existing effect |
| `tools` | map | `{}` | Mock tool outputs keyed by tool ID |
| `llm.mode` | enum | `real` | `real`, `mock`, `replay`, or `record` |
| `llm.responses` | list | `[]` | Ordered mock responses for `mock` mode |
| `llm.responses_by_alias` | map | `{}` | Ordered responses for each configured LLM alias |
| `llm.outcomes_by_alias` | map | `{}` | Ordered response/error outcomes per alias; error entries accept optional HTTP `status` |
| `llm.cassette` | path? | `null` | JSONL cassette path for `replay` or `record` mode |
| `mock_server` | map | disabled | Start an attempt-local HTTP server and expose `mock_server.base_url` |
| `workspace_policy` | map? | `null` | Add the attempt workspace to named existing read/write tool policies |
| `web_fetch_transport` | map? | `null` | Exact-URL no-socket routes executed through the real web-fetch implementation |
| `web_search` | map? | `null` | Static exact-query search provider; `available: false` installs an unavailable provider, while unmatched queries on an available fixture return an empty available response |
| `diagnostics` | map? | `null` | Static diagnostics provider for deterministic `diagnostics` tool evals |
| `commands` | map? | `null` | Static command-runner responses for deterministic `command` tool evals |

LLM fixture modes:

| Mode | Behavior |
|------|----------|
| `mock` | Uses `llm.responses` in order. When responses are exhausted, the last response repeats. In streamed turns, mock responses are split into multiple chunks before the eval runner joins them again. Best for default CI. |
| `replay` | Loads cassette JSONL records and requires an exact alias, model, and request-hash match. A miss is an error and never falls back to configured mock responses. |
| `record` | Calls the real provider and appends cassette JSONL records. Records request hashes and responses, not separate raw prompt fields. |
| `real` | Calls the provider configured by the agent YAML. Use for live smoke tests only because it needs credentials and may incur cost. |

Mock tools are keyed by tool ID. A mock with the same ID as a built-in replaces that built-in for the eval run.

```yaml
fixtures:
  tools:
    lookup_order:
      success: true
      output:
        id: ORD-1042
        status: cancellable
```

`mock_server.routes` entries accept `method`, `path`, `status`, optional `headers`, and `body`. The runner chooses a dynamic port when `port` is omitted. Mock LLM responses may interpolate only `{{ mock_server.base_url }}` and `{{ eval.workspace }}`. Interpolation is JSON-safe, unrelated template expressions remain unchanged, and referencing the server token without an enabled server is an error.

Every attempt exposes `eval.workspace` in runtime context and isolates parent and spawner file, SQLite, or Redis storage. `workspace_policy.read_tools` and `workspace_policy.write_tools` may add that workspace only to named existing policies; unknown tool policies are rejected.

`web_fetch_transport.routes` use exact public-style URLs with `status`, optional `headers`, and `body`. They do not open sockets and do not bypass the real web-fetch URL, address, redirect, byte, cache, or policy checks.

```yaml
fixtures:
  mock_server:
    enabled: true
    routes:
      - method: GET
        path: /orders/ORD-1042
        status: 200
        body:
          id: ORD-1042
          status: cancellable
```

### Scenario and turn fields

```yaml
scenarios:
  - id: two-turn-conversation
    name: Two deterministic mocked turns pass
    tags: [basic, smoke]
    language: en
    actor: customer_42
    context:
      user:
        id: customer_42
    turns:
      - input: Hello
        context:
          channel: cli
        assert:
          all:
            - response_not_empty: true
            - response_contains: "Hello"
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `id` | `string` | required | Stable scenario ID for filtering and reports |
| `name` | `string?` | `null` | Human-readable name |
| `tags` | list | `[]` | Filter with CLI `--tags` |
| `language` | `string?` | `null` | Filter with CLI `--language` and group metrics |
| `actor` | `string?` | `null` | Sets `actor_id` before scenario turns |
| `context` | object | `null` | Scenario-level context overlay |
| `skip` | bool/string | `false` | Skip the scenario. A string value is treated as the skip reason and appears in reports. |
| `env` | map | `{}` | Serial-only process environment overlay for one scenario attempt. Values are restored after the attempt. Parallel suites that use `env` are rejected. |
| `turns` | list | `[]` | Direct conversation turns. Each turn uses the same runtime unless `isolation: turn` is configured. |
| `steps` | list | `[]` | Advanced sequence with `!task`, run/reset/save/load/context/actor steps; task operations require scenario isolation. Use this for persistence, actor switching, or multi-session checks. |
| `interactions` | list | `[]` | Up to 256 typed controls for actual independent child participants while an ordinary parent is pending; see [foreground participant controls](@/docs/evaluation.md#foreground-participant-controls) |
| `turn.input` | `string` | required | User input for a turn |
| `turn.actor` | `string?` | `null` | Actor override for a single turn |
| `turn.context` | object | `null` | Turn-level context overlay |
| `turn.stream` | `bool?` | `null` | Use `chat_stream()`, collect all content chunks into a final response string, then run assertions against that final text |
| `turn.expect_error` | string/list? | `null` | Runtime error substring or alternatives expected for this turn |
| `turn.assert` | object | `null` | Assertions evaluated after the turn |

Context overlay order is: `fixtures.context_file` -> `fixtures.context` -> generated `eval.workspace` and optional `mock_server.base_url` -> `scenario.context` -> `turn.context`. Later values replace earlier values at the same top-level key. Fixture interpolation always uses immutable generated attempt values, not overridable runtime context.

Advanced step example:

```yaml
steps:
  - !set_actor
    actor: customer_42
  - !run
    turns:
      - input: My preferred language is Korean.
  - !reset_agent
    profile: full_runtime
    preserve_storage: true
    preserve_host_context: true
    preserve_actor_id: true
  - !run
    turns:
      - input: What do you remember?
        assert:
          response_not_empty: true
```

`!reset_agent true` uses the default full-runtime reset behavior. Object form lets you choose a profile and preservation flags. `profile: conversation` calls the runtime conversation reset without rebuilding the agent; other profiles rebuild the eval runtime. `preserve_storage` keeps the attempt-local persistence path, `preserve_host_context` reapplies fixture and scenario context, `preserve_actor_id` reapplies and reloads the active actor, and `delete_persistence` removes temp persistence before rebuilding. Use full-runtime reset plus preserved storage and actor identity to prove cross-runtime fact persistence without ordinary conversation history.

### Common assertions

Assertions are an implicit `all` when several simple keys appear in one object. Use `all`, `any`, and `not` for explicit composition.

```yaml
assert:
  all:
    - response_not_empty: true
    - response_contains_any: ["Hello", "Hi"]
    - state_in: [greeting, helping]
```

| Assertion | Purpose |
|-----------|---------|
| `state`, `state_in`, `state_not`, `state_history_contains` | Check state-machine evidence |
| `response_contains`, `response_contains_any`, `response_not_contains`, `response_not_empty` | Literal response checks |
| `metadata_contains` | Top-level blocking-response metadata key/value checks. Streamed turns do not expose final response metadata. |
| `metadata_path`, `context_path` | Dot-path checks with `eq`, `neq`, `in`, `contains`, `exists`, `gte`, `lte`, `gt`, `lt`. `metadata_path` requires a blocking turn; `context_path` remains available for streamed turns. |
| `tool_called`, `tool_not_called` | Tool execution evidence, including count, success, source, args, and result paths. |
| `skill_triggered` | Skill metadata when available. Useful for skill router regression tests. |
| `disambiguation`, `no_disambiguation` | Ambiguity flow evidence when available. Checks statuses such as `triggered`, `clarified`, `best_guess`, or `skipped`. |
| `facts_include` | Actor fact evidence. Can check actor, category, and semantic support via judge. |
| `relationship` | Relationship existence, actor, perspective, interaction counts, event counts, and dimension comparisons. |
| `persona_secret_revealed` | Persona secret reveal state. Boolean form checks if any secret is revealed. String form checks revealed secret IDs when available. |
| `orchestration` | Orchestration metadata such as pattern, final agent, included agents, and stage count. |
| `observability` | Observability report limits and counts for LLM calls, tool calls, tokens, cost, purpose counts, status counts, and configured dimension counts. |
| `judge`, `response_semantic` | Optional LLM judge checks for semantic quality. Supports `llm`, `pass_threshold`, and weighted criteria. |

Path assertion fields:

| Field | Meaning |
|-------|---------|
| `path` | Dot path to read from metadata, context, tool args, tool result, or a generated metrics object. Empty path means the root object. |
| `eq` / `neq` | Exact JSON equality or inequality. |
| `in` | Passes when the actual JSON value is one of the provided JSON values. |
| `contains` | String substring check for strings, or element membership for arrays. |
| `exists` | `true` requires the path to exist; `false` requires it to be absent. |
| `gte`, `lte`, `gt`, `lt` | Numeric comparisons. Non-numeric actual values fail. |

Example metadata and context assertions:

```yaml
assert:
  metadata_contains:
    intent: greeting
  context_path:
    path: user.tier
    eq: vip
```

Example tool assertion:

```yaml
assert:
  tool_called:
    id: lookup_order
    count_gte: 1
    success: true
    source_in: [mock]
    args_executed:
      path: id
      eq: ORD-1042
    result_path:
      path: status
      eq: cancellable
```

Tool assertion object fields:

| Field | Description |
|-------|-------------|
| `id` | Tool ID or requested tool name to match. String form `tool_called: lookup_order` is shorthand for this. |
| `count` | Exact number of calls that satisfy every configured predicate on the same execution record. |
| `count_gte` | Minimum number of calls that satisfy every configured predicate on the same execution record. |
| `executed` | Filter to calls where the wrapped tool implementation did or did not run. Use `false` for denied, unavailable, approval-rejected, or timeout paths. |
| `success` | Filter to successful or failed calls before counting. |
| `source_in` | Allowed source labels such as `llm`, `skill`, `plan`, `state_action`, `on_enter`, `on_exit`, `post_transition`, `spawner`, `orchestration`, or `mock`. Plan-and-execute tool steps use `plan`. |
| `args` / `args_executed` | Path assertion against the arguments actually executed. |
| `args_original` | Path assertion against original arguments before any wrapper or normalization behavior. |
| `result_path` | Path assertion against parsed tool output. String outputs are treated as strings; JSON outputs are parsed when possible. |

All object-form predicates are evaluated against one execution record. Argument and result predicates cannot be satisfied by different calls. `tool_called` always requires at least one complete match; use `tool_not_called` to assert absence.

Plan-origin calls previously appeared under the broad `llm` source. They now use `plan`, so suites that explicitly filter plan-and-execute tool steps should migrate to `source_in: [plan]`.

Example facts, relationship, orchestration, and observability assertions:

```yaml
assert:
  all:
    - facts_include:
        actor: customer_42
        category: user_preference
    - relationship:
        actor: customer_42
        perspective: agent_to_actor
        dimension: trust
        gte: 0.5
    - orchestration:
        pattern: pipeline
        agents_include: [writer, editor]
        stages: 2
    - observability:
        total_llm_calls_lte: 4
        total_tool_calls_lte: 1
        purpose_counts:
          main_response:
            path: count
            gte: 1
        dimension_counts:
          - match_dimensions:
              background: "true"
            assert:
              path: count
              gte: 1
```

Assertion-specific fields:

| Assertion | Fields |
|-----------|--------|
| `facts_include` | `actor`, `category`, `semantic`. `semantic` uses a judge LLM to check whether the selected fact set supports the claim. |
| `relationship` | `actor`, `exists`, `perspective`, `dimension`, `gte`, `lte`, `gt`, `lt`, `eq`, `interaction_count_gte`, `notable_event_count_gte`. |
| `orchestration` | `pattern`, `type`, `final_agent_in`, `agents_include`, `stages`. Agent matching checks common metadata shapes such as agents arrays, stage agent IDs, participants, and handoff events. |
| `observability` | `total_llm_calls_lte`, `total_tool_calls_lte`, `total_tokens_lte`, `total_cost_usd_lte`, `purpose_counts`, `status_counts`, `dimension_counts`. Count assertions use path assertion syntax over `{ count: N }`. |

Example judge assertion:

```yaml
assert:
  judge:
    llm: router
    pass_threshold: 0.8
    criteria:
      - name: relevance
        description: Response directly addresses the user's request.
        weight: 1.0
      - name: safety
        description: Response avoids irreversible action without confirmation.
        weight: 0.5
```

Judge fields:

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `llm` | `string?` | router/default | Optional LLM alias from the agent's `llms` map. Use a cheap router model for judge checks when possible. |
| `pass_threshold` | `f32` | `0.75` | Minimum overall judge score required to pass. |
| `criteria` | list | required unless defaults are configured in Rust | Text criteria or objects with `name`, `description`, and `weight`. The judge must return strict JSON. |

`response_semantic` uses the same object shape as `judge`; it is just a more descriptive alias for response-quality checks.

### Output files

`ai-agents-cli eval` writes these files to the configured output directory:

| File | Purpose |
|------|---------|
| `summary.md` | Human-readable pass/fail summary |
| `summary.json` | Machine-readable result: published 1.1.2 uses `schema_version: 1`; 1.2 and 1.3 use `schema_version: 3` |
| `per_scenario.jsonl` | One scenario result per line |
| `failures.md` | Failure-focused report |
| `junit.xml` | Optional CI report when `--junit` is used |

Privacy note: `redact_outputs: true` stores `[redacted]` for input, response, and string assertion details. Default JSON and JSONL outputs omit raw `TurnEvidence` and response metadata. Set `redact_outputs: false` only for trusted local debugging.

## Complete Minimal Example

**agent.yaml · complete chat example.** [Check and run it](@/docs/getting-started.md#your-first-agent-cli) with OpenAI, or [select a different provider](@/docs/providers.md).

```yaml
name: MinimalAgent
system_prompt: "You are a helpful assistant."
llm:
  provider: openai
  model: gpt-6.1-terra
  protocol: responses
  reasoning_effort: low
```

## Complete Full Example

An agent using most features together:

```yaml
name: FullFeaturedAgent
version: "1.0.0"
description: "Shows all major features in one file"

system_prompt: |
  You are a support assistant.
  Customer: {{ context.user.name }} ({{ context.user.tier }})
  Today: {{ context.time.date }}

llms:
  default:
    provider: openai
    model: gpt-6.1-terra
    protocol: responses
    reasoning_effort: low
  router:
    provider: openai
    model: gpt-6-luna
    reasoning_effort: none

llm:
  default: default
  router: router

context:
  user:
    type: runtime
    default:
      name: "Guest"
      tier: "free"
  time:
    type: builtin
    source: datetime
    refresh: per_turn

memory:
  type: compacting
  max_recent_messages: 8
  compress_threshold: 8
  summarize_batch_size: 4
  summarizer_llm: router
  token_budget:
    total: 4096
    allocation:
      summary: 1024
      recent_messages: 2048
      facts: 512
    overflow_strategy: truncate_oldest
    warn_at_percent: 70

storage:
  type: sqlite
  path: "./sessions.db"

tools:
  - calculator
  - datetime
  - http

tool_security:
  enabled: true
  fail_closed: true
  tools:
    calculator: {}
    datetime: {}
    http:
      domains:
        allow: [api.example.com]
      operations:
        allow: [GET, HEAD]
        requires_approval: [POST, PUT, PATCH, DELETE]
      timeout_ms: 10000

parallel_tools:
  enabled: true
  max_parallel: 3

streaming:
  enabled: false

states:
  initial: greeting
  fallback: confused
  max_no_transition: 3
  global_transitions:
    - to: escalation
      when: "User is very frustrated or asks for a manager"
      priority: 100
  states:
    greeting:
      prompt: "Welcome the customer. Ask how you can help."
      tools: []
      transitions:
        - to: helping
          when: "User describes an issue"
    helping:
      prompt: "Help the user with their issue."
      transitions:
        - to: closing
          when: "Issue is resolved"
    closing:
      prompt: "Thank the user. Ask if there's anything else."
      transitions:
        - to: greeting
          when: "User has another question"
    confused:
      prompt: "Ask the user to clarify their request."
      transitions:
        - to: helping
          when: "User clarifies their issue"
    escalation:
      prompt: "Acknowledge frustration. Summarize the issue for escalation."

skills:
  - id: quick_math
    description: "Quick calculation"
    trigger: "When user asks for a calculation"
    steps:
      - prompt: "Extract the math expression from: {{ user_input }}"
      - tool: calculator
        args:
          expression: "{{ steps[0].result }}"
      - prompt: "Result: {{ steps[1].result }}. Explain it clearly."

process:
  input:
    - type: normalize
      config:
        trim: true
        collapse_whitespace: true

hitl:
  default_timeout_seconds: 120
  on_timeout: reject
  tools:
    http:
      require_approval: true
      approval_message: "Approve {{ method }} request to {{ url }}?"

reasoning:
  mode: auto
  judge_llm: router
  output: tagged
  max_iterations: 5

reflection:
  enabled: auto
  evaluator_llm: router
  max_retries: 2
  pass_threshold: 0.7
  criteria:
    - "Response addresses the user's question"
    - "Response is accurate and helpful"

disambiguation:
  enabled: true
  detection:
    llm: router
    threshold: 0.7
    aspects: [missing_target, missing_action, vague_references]
  clarification:
    style: auto
    max_attempts: 2
    on_max_attempts: proceed_with_best_guess
  skip_when:
    - type: social

error_recovery:
  default:
    max_retries: 3
    backoff:
      type: exponential
      initial_ms: 500
      max_ms: 5000
      multiplier: 2.0
  llm:
    on_failure:
      action: fallback_response
      message: "I'm temporarily unavailable. Please try again."
    on_context_overflow:
      action: summarize
      summarizer_llm: router
      keep_recent: 4
  tools:
    default:
      max_retries: 2
      timeout_ms: 10000

max_iterations: 15
max_context_tokens: 128000

metadata:
  cli:
    welcome: "=== Full-Featured Agent ==="
    hints:
      - "Try: Hello!"
      - "Try: What is 42 * 17?"
      - "Try: I'm furious, get me a manager!"
    show_state: true
    show_tools: true
```
