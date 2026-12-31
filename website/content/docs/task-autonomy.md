+++
title = "Build, host and evaluate a task"
weight = 32
template = "docs.html"
description = "Connect a task to your own checks in Rust, handle questions and approvals, and evaluate the same host."
[extra]
group = "run"
+++

## From an objective to verified work

**New to tasks?** Start with [Your first autonomous task](@/docs/configure-autonomy-task.md) to try an interactive CLI task that requires both a question and a graded answer. This guide shows how to connect your own checks, handle pauses and evaluate the result.

This guide covers version **1.3**, including task APIs introduced since 1.1.2. A task asks when the host may stop, not just how often a model should answer. The same controller supports research, support, reports, code, operations, world-state and tool-free analysis. Normal chat remains ordinary unless an enabled state or selected skill promotes accepted input into a task, or the application explicitly invokes a task.

<figure class="docs-flow">
  <picture>
    <source media="(max-width: 659px)" srcset="/img/diagrams/autonomy-runner-narrow.svg" width="320" height="576">
    <img src="/img/diagrams/autonomy-runner.svg" width="660" height="464" alt="A YAML profile and Rust host configure a task. The runner checks evidence and limits, then continues, replans, waits for a reply or ends the run. A reply resumes the same task with usage preserved.">
  </picture>
  <figcaption>The dashed arrows show two ways to keep working. Continuing starts another turn. A reply can resume a paused turn. Both keep the task’s accumulated usage.</figcaption>
</figure>

The diagram shows a completion decision. A question or [tool review](@/docs/control-execution.md#understand-the-execution-boundary) can also interrupt a turn before it produces a reply. In the [offline support example](#3-run-a-real-domain-round-trip-offline), the host answers a pending question and reviews the selected change without repeating the source record. [Restarting in a new process](#configured-process-restart) requires a separately prepared pause.

Explicit task/skill invocations can supply a partial profile through Rust `*_with_overrides` methods or CLI `task run --overrides FILE`. It follows named/scoped settings, preserves required reviews and host ceilings, and remains bound to the same run through continuation and supported reconstruction. See [invocation settings](@/docs/rust-api.md#invocation-settings-development-only) and [CLI usage](@/docs/cli.md#development-task-cli).

See [support and compatibility](@/docs/compatibility.md) for host prerequisites and release boundaries, or [migrating from 1.1.2](@/docs/migrating-from-1-1-2.md) for upgrade steps.

**Need the next chat turn before the task finishes?** In a development checkout, a Rust application can [host independent read-only work](@/docs/rust-api.md#independent-work). It retains each worker through pauses and cleanup. This differs from handling child questions while the parent is still waiting. Check the actual result and its target revision, not just the submission receipt. For a follow-up without another question, [connect an authenticated recipient](@/docs/rust-api.md#idle-delivery). A notice does not answer a pending question or grant permission to resume.

## 1. Choose the smallest appropriate profile

Start from the source definitions in `examples/yaml/autonomy/`:

| Need | Definition | What establishes completion |
|---|---|---|
| Existing tools and validation | `code_fix.yaml` | Fresh command/diagnostic checks after scoped mutation |
| Research without local files | `research_task.yaml` | Distinct recorded IDs and matching citations, not document retrieval |
| Human-assisted support | `support_resolution.yaml` | Actual resolved ticket or recorded escalation |
| Non-file report | `report_records.yaml` | Actual artifact reference plus content/schema predicate |
| File report | `artifact_generation.yaml` | Authorized existence and content observations, with a real write-target ceiling |
| Operations | `ops_remediation.yaml` | Health or actual escalation, without skipping required stages |
| World or simulation | `world_state.yaml` | Host revision-bound world predicate |
| Tool-free refinement | `tool_free_analysis.yaml` | Managed judge/progress evidence within one allowance |
| Coordinating task composition | `composed_research.yaml` | Child and aggregator work under one coordinating owner/ledger |
| Ordinary parent with independent child tasks | `independent_research.yaml` | Separate acknowledged child results serviced before aggregation |

Changing a profile, stage order or completion policy normally requires YAML changes, not a new Rust execution loop. Named profiles inherit top-level defaults and can be narrowed by state/skill declarations. Scope, execution strategy and supervision are different decisions. See the full [field/default/merge reference](@/docs/yaml-reference.md#profile-fields-defaults-and-merging).

No profile universally requires tools, todos, filesystem access or SQLite. A requested capability must actually be installed. Registration, model-call source labels and approval do not bypass scope, policy, resource admission or current implementation bindings.

### Reviewed order substitution

The developer regression fixture at `examples/rust/order-resolution/tests/ledger-regression/` compares the current task’s acknowledged write with a fresh SQLite ledger read. Its scripted inputs exercise stale approvals and rollback, not a conversational commerce integration.

### Code Agent workspace modes

The development `yaml/code-agent/agent.yaml` and `rust/code-agent` host provide a scripted offline task against a reviewed sample project. For your own workspace, choose the smallest scope:

| Declaration under `examples/yaml/code-agent/` | File access | Validation |
|---|---|---|
| `workspace-read-only.yaml` | Read selected files without an edit grant | No checker; a nonempty answer is not proof of correctness |
| `workspace.yaml` | Read/edit selected existing files and explicitly selected new paths; broader read-only discovery is opt-in | Approved host-only checker receives the canonical workspace and selected paths |
| `workspace-root.yaml` | Discover/read under one root, edit existing files with `file_edit` and create new files with `file_write` | Approved host-only checker receives only the canonical workspace; declared checker inputs are protected from writes |

For conversational work, the Linux CLI loads an external YAML definition with `metadata.cli_host: repository`. A configured state can start a task from ordinary input. A user can discuss alternatives, select one, review a concrete edit and ask for a relevant Cargo test in the same session. The host checks actual command receipts against the current source. [Operator-selected local execution](@/docs/cli.md#trusted-local-commands-development-linux-cli) binds project-specific checks without treating every command as a Rust test. The YAML selects conversation continuity and how unmet completion is handled. A new task can reference earlier choices with `conversation_context: session`. With `task_only`, earlier dialogue supplies neither the request nor its completion context. Workspace files remain accessible under the current grants. Following an objective replacement, subsequent tasks can refer to the verified final objective and its returned answer. The earlier native operations remain in the task record. With `review_objective_changes: true`, answering a retained completion-guidance question can use a managed model request to identify a proposed goal replacement. The operator reviews the exact text before the goal revision changes. An inconclusive classification or acknowledged provider rejection leaves the goal unchanged and asks for fresh guidance. An uncertain dispatch retains recovery protection and its cost commitment. See the [repository walkthrough](@/examples/_index.md#work-in-a-repository) for the provider-free check, live session and local report.

Root mode uses `check-root` for provider-free configuration validation and `run-root --trust-checker --share-workspace` for a live task. Supply an absolute workspace, an absolute executable checker outside it, and repeat `--protect RELATIVE_PATH` for every existing checker input inside the root, such as acceptance tests and manifests; at least one is required. Protection is enforced through the existing `paths.deny` policy before approval, and approval cannot override it. Changes and checker execution require approval by default. New-file writes never overwrite existing files, and edits require a current read. A protected-input write attempt followed by a failed checker asks for human guidance instead of automatically forwarding that failure to the model. Root mode accepts an explicit instruction snapshot, not `--auto-instructions`, `--file`, `--new-file` or `--allow-discovery`.

Both editing modes consume the framework `WorkspaceGuard` for root/selected containment, symlink rejection and created-file identity tracking. Its cooperative revision is unavailable during mutation or after uncertain effects or detected replacement; an effect-free tool rejection keeps the previous revision. Host reconciliation and a new session are required before reusing an unavailable guard. `--assume-exclusive-workspace` binds this revision as validation evidence only when the caller actually prevents all other relevant writes and keeps checker inputs, executable and dependencies immutable throughout the session. The flag does not enforce or monitor that contract, and the default CLI does not track arbitrary external changes. See [workspace protection](@/docs/rust-api.md#workspace-file-protection-development-only).

Per-task local Git and selected-file observations distinguish recorded effects from changes of unknown origin but do not prove complete attribution, identical Git index contents or external freshness. Root-mode reports additionally list up to 32 paths with actual mutation receipts. The caller must supply an independent trusted checker and any required isolation: path policy does not sandbox changed code, stop external writers or certify checker independence. These profiles use command validation, not an installed diagnostics host. Deterministic acceptance uses mock models and real checker processes; live model effectiveness remains a separate checkpoint. Live use may send file content and eligible bounded failed-check output to the provider and incur cost; root mode can expose any file name, search match or readable content under the root. See the [examples catalog](@/examples/_index.md) for setup commands, consent flags and support limits.

## 2. Bind application meaning, not a new framework gate

A support gate such as `completion: {validator_passed: records}` is meaningful only after an actual `host.records` implementation has been installed. The application owns ticket state, source identity, report schema or world revision; the controller owns evidence eligibility and completion.

`examples/rust/custom-llm/src/task_domain.rs` is a runtime-only integration module shared by the application and eval examples. Its `install_domain(builder)` installs:

- separate source, choice, resolution and escalation tools for one isolated ticket, plus independent operations records;
- strict named/versioned validators and a progress adapter;
- exact host target revision services;
- a content validator that requests authorized `file_read` observations instead of reading ambient files inside its callback;

The reusable installer does not replace caller hosting options, storage or ceilings. The eval executable explicitly supplies the one-path ceiling needed by its file-artifact profile; that ceiling does not grant a path.

For your own domain, replace the record integration and pure predicate/config validation, then select the installed IDs in YAML. Keep callback work bounded and pure. Return managed observation requests or a typed external wait for required I/O. Checkpoints and registered IDs do not serialize executable authority. See [validator and progress contracts](@/docs/rust-api.md#completion-validation-and-progress-development-only).

The module deliberately has **no eval dependency**. It owns its named adapter registry; combine additional domain adapters before applying that registry once, rather than replacing a previously captured implementation. Ordinary installation creates fresh state; a retained pause keeps that actual installation alive. `install_domain_state` additionally accepts a checked domain binding for the configured component factory, preserving ticket records, source references, corpus read receipts and their revisions. The public Rust consumer in `examples/rust/custom-llm/tests/support/task_domain_restoration.rs` demonstrates this integration. A new runtime must not silently start a new ticket record and call it a restored task.

## 3. Run a real domain round trip offline

Use a [1.3 source checkout](@/docs/getting-started.md#option-3-from-source) and rustup. From the repository root, prepare the separate examples workspace. Its `examples/Cargo.lock` is not checked in. On a fresh checkout, install the examples toolchain, create the lock and build the host while online. These steps may download dependencies but do not call a model.

```sh
rustup toolchain install 1.97.0 --profile minimal
cargo +1.97.0 update --manifest-path examples/Cargo.toml --workspace
cargo +1.97.0 build --manifest-path examples/Cargo.toml -p example-custom-llm --bin task-domain-host --locked
```

If you already have a compatible examples lock, keep it and skip the update. Now run the support task offline from the same directory:

```sh
cargo +1.97.0 run --manifest-path examples/Cargo.toml -p example-custom-llm --bin task-domain-host --locked --offline
```

Look for `summary.status` set to `completed` and `counters.llm_attempts` set to `4` in the final JSON. The host checks that the same run paused after two attempts for the question, paused after three for approval and finished after four. It also verifies that the original ticket reference survived, each domain operation ran once and the limits stayed unchanged.

The example loads `support_resolution.yaml`, installs the domain module and uses a finite offline provider. It supplies a typed choice and then approves only the matching resolution request. The ticket validator still has to pass. It opens no socket and uses no customer system or provider credentials. Fixed replies prove this protocol, not live answer quality.

For a normal application, configure providers/features first, install your domain before final construction, declare whether you can service responses, and retain the runtime/runner across pauses. `build_task_host().await` prepares configured task-capable storage; it does not start an objective or install production restart support.

## Configured process restart

**Do you still have the original session?** Answering a question does not usually require a new process. Restart is an optional host capability, not part of the first tutor exercise.

| Same foreground process | New process after a prepared pause |
| --- | --- |
| Keep the live runner and pending request. | Confirm the durable save and prepared exit (`3`), not merely `Paused`. |
| Answer the displayed question or review. | Check revision, clock, policy and bindings; review restoration separately. |
| Resume within the original usage and deadlines. | Answer the original request under current checks, retaining prior usage. |

If the save or external outcome is uncertain, stop and reconcile it. `RecoveryRequired` is not permission to repeat the operation. See [support boundaries](@/docs/compatibility.md#task-support-boundaries).

Use `ConfiguredTaskRestoreHost` for declarative runtimes that must survive a prepared pause. The CLI installs this host when `autonomy.restoration_timeout_ms` is present. The complete `examples/yaml/autonomy/restartable_analysis.yaml` example configures a clarification question and semantic completion check:

```yaml
storage: {type: sqlite, path: data/tasks.sqlite}
autonomy:
  enabled: true
  restoration_timeout_ms: 5000
  persistence: {enabled: true, resume_on_start: true}
  hitl: {on_user_question: pause_run, on_approval_required: pause_run}
```

Choose a positive restoration transaction bound for your deployment. It is an agent-wide host setting, outside profiles and invocation overrides, with no implicit default. The entire bound is conservatively charged for each capture, reconstruction and review transaction; it does not introduce a cumulative task budget. Original active allowances, whole expiry, pending-request deadlines and accumulated usage are retained.

```sh
ai-agents-cli task run agent.yaml "Explain the selected topic" --non-interactive --json
ai-agents-cli task resume agent.yaml RUN_ID --revision REVISION
```

A confirmed saved pause exits with code **3** and reports its run ID and revision. Resume validates that exact revision, reconstructs unpublished objects, then asks for **restoration review** before asking the original question. Neither approval authorizes a policy-denied operation. With `resume_on_start: true`, `run agent.yaml` performs the same selection and interaction through plain or TUI hosting before starting new input. Ambiguous candidates require explicit run selection; an unfinished owned or recovery-required run is not silently replaced by a new task.

Keep the current working directory, prepared YAML/loaded skills, declared children, actor, storage and implementation bindings compatible. Credentials come from the current host; do not put them in recovery state. Saved native history, state/skill positions, shared child topology, file-read evidence and usage are reconstructed. A changed source or policy is rejected before pending work executes. Ordinary/disabled autonomy and volatile pauses continue to work without SQLite or synchronized-time evidence.

The configured host requires actual file-backed SQLite with full synchronization, checks the acknowledged snapshot through a fresh backend connection, and uses a process-held file lock during preparation/recovery. An in-memory database or a `TaskRuns` capability alone does not justify exiting with a durable pause. Protect the database and its adjacent lock directory as application state.

Linux reads `adjtimex`; macOS has an `ntp_adjtime` reader. Both require synchronized OS status and a reported error bound. Capture projects deadlines from the interval's earlier UTC bound; admission uses the later bound. Missing evidence or a demonstrable rollback blocks restoration. After reboot or suspend, fresh valid OS evidence and the original stored cuts are required; this is not an authentication mechanism for VM snapshot replay or a different machine. For a clock refusal, the CLI reports the kernel call error or the reported synchronization state, status bits and maximum error. The macOS hosted runner reported an unsynchronized kernel clock. Its tests check that the real CLI refuses before model calls or task creation. A synchronized macOS runner passed the strict restart and failure-recovery cases. On an acceptance host, set `AI_AGENTS_REQUIRE_NATIVE_RESTORE_CLOCK=1` for the test harness to require the successful restart cases. Dedicated reboot/suspend experiments have not been performed. Windows x64 MSVC supports ordinary CLI use and task pause and resume within a live session. Configured restoration into a new process is unavailable on Windows. See the [environment support table](@/docs/compatibility.md#features-and-environments) for the exact boundary.

`task cancel` only records a request. Use `task cleanup agent.yaml RUN_ID --revision REVISION` to reconstruct and acknowledge cleanup of a cancellation-requested prepared pause. After a failed preparation, `task recover ... --action resume-prepared|cancel-prepared --reason TEXT` can reconcile only work for which the host proves exclusive preparation and no unknown semantic effect. A dead process or released file lock does not prove that a dispatched tool stopped. Unknown effects remain protected for application-specific recovery.

Application tools, domain validators, services and opaque MCP state use an installed Rust `TaskRestoreComponents` factory. It validates immutable bindings, restores actual state and constructs resources without replaying model/tool/business work. The default CLI does not invent that contract for opaque remote services. See [configured Rust hosting](@/docs/rust-api.md#configured-restart-host-development-only) for the extension boundary. This is prepared continuation recovery, not transparent reconstruction of an arbitrary in-flight call stack.

## 4. Service exact decisions and keep polling

Read the acknowledged operation result and use its run/revision to obtain `task_interaction`. The typed prompt distinguishes questions, approval, Continue, capacity, stage/plan review, external conditions and validation observations. Obtain the response from your authenticated UI and submit the corresponding `TaskResumeInput`. Never answer a reserved task by calling a new `chat()`.

A response is bound to the actual pending request. Silence is not endpoint loss; an event is not permission. Objective/limit changes are host controls, not model instructions, and do not refill usage or automatically continue work. A newly reconstructed pause requires separate restoration review before its original decision is answered.

An ordinary parent can remain pending while independent children ask questions. Use `TaskHostSession` around the original operation and its controls, discover only its actual participating runners, and poll both the parent and controls. Public ACK revision gates a usable prompt. Task-owned children remain under their coordinating request; do not answer a displayed nested leaf using a different controller. The library's [foreground session contract](@/docs/rust-api.md#foreground-host-scopes-and-sessions-development-only) is shared by embedded hosts, CLI/TUI and eval.

A judge score of `0.2` is a real measurement: the configured threshold and task policy determine what happens next. A score of `1.5`, malformed score JSON or an invalid interpretation object is not a measurement. When the runtime can link the invalid reply to a single acknowledged model attempt and persist the failed observation, an otherwise settled task returns `Failed` with `run.stop_reason` set to `validation_invalid_result`. The failed observation supplies no score or gate result and does not trigger another work turn. Your validator still decides whether the fields in a valid interpretation object satisfy its domain contract.

A returned ordinary execution error in an admitted entry, or in controller reentry after a tool-batch response and its runtime checkpoint are fully acknowledged, is terminally settled without replaying completed work or refilling usage. Settled work can return `Failed`; unsettled effects, children or maintenance retain `RecoveryRequired` protection. Interrupted interaction, clarification, skill or review processing before that acknowledgement still returns its error and retains its live recovery cursor. Storage or acknowledgement failures likewise keep custody rather than claiming a clean stop. Rejected responses before claim leave the existing pause intact.

On shutdown, distinguish a running cancellation request from acknowledged paused cleanup. Continue polling the original work. Timeout, drop, abort and a stored terminal row do not prove quiescence, rollback or exactly-once external effects. Uncertain work can require explicit recovery and retain protection.

Command host execution state is separate from exit success and output completeness. A known pre-start refusal still consumes an invoked tool/command attempt; a normal nonzero exit or partial log does not by itself imply unfinished effects. Uncertain command effects retain the existing recovery protection without replay. The built-in runner's timeout/wait-error cleanup cannot certify descendants, so its interrupted results are conservative. Exact local decisions and trusted execution records remain available even when first-party log/observation projections omit their bodies; copied error text follows output permission and approval arguments follow argument permission.

## 5. Evaluate that same integration

```sh
cargo run --manifest-path examples/Cargo.toml -p example-custom-llm --bin task-domain-evals --locked --offline -- examples/eval/mocked/autonomy/support_mocked.yaml target/eval/support
sh examples/eval/mocked/run_mocked_evals.sh --category autonomy
```

`task-domain-evals` calls `EvalRunner::with_host`. Its `EvalHost::configure` delegates to the same `install_domain`, preserving the eval-provided providers, budgets, hooks, workspace and policies. New attempts/resets install fresh isolated domain state; resume retains the current state and task. To add a domain, use your own executable with the same public traits. Do not modify the repository helper or add a core gate variant. The helper's fixed marker selects only this repository-owned binary; it is not a dynamic program/plugin loader.

The research fixture verifies deduplicated recorded source IDs and rejects missing or unrecorded citations before accepting the matching answer; it does not authenticate web sources or measure real research quality. The support scenario checks one synthetic ticket across two pauses. `ticket_source` records context without changing the ticket version. The host fixes the target and choices in `ticket_choice`: `yes` selects `ticket_resolve`, `escalate` selects `ticket_escalate`, and `no` permits neither. A missing or mismatched choice blocks even the change review. A matching answer still requires separate approval. The service consumes the open version under a lock and the validator checks the actual outcome. A generic `ask_user` reply is not write authorization. See the [Rust host contract](@/docs/rust-api.md#reviewed-choices).

`report_records.yaml` requires a successful write on the current task and objective whose input and receipt match the stored report. A string title and two numeric rows validate shape, not the accuracy of a calculation. Verify business totals separately. A previous task’s record is not proof of a new write.

The operations fixture preserves failed health while a real isolated escalation satisfies the alternative goal; the required verification and review stages still run. Its host does not implement a health-recovery operation.

For stronger consumer acceptance, run `cargo test --manifest-path examples/Cargo.toml -p example-custom-llm --test task_domain_acceptance`. These tests consume the same installer and suites, inspect exact controller checkpoints and ordered stage events in memory, and execute the offline application rather than counting its compilation as a round trip. The lower enclosing-budget case verifies an exact provider refusal and the retained cleanup-unacknowledged error, not successful task completion or clean cancellation. Exact domain data remain outside serialized reports.

Use `!task` for explicit run/skill/control steps and returned foreground pauses. Use scenario `interactions` when an ordinary parent still awaits independently hosted child decisions. See [typed steps](@/docs/evaluation.md#typed-steps-and-exact-continuation) and [foreground controls](@/docs/evaluation.md#foreground-participant-controls).

### Provider-backed examples

[Try a follow-up question](@/docs/verified-workflows.md#follow-a-reference-in-the-current-source-checkout) with `research_corpus_task.yaml` and a small synthetic service catalog.

The Rust host supplies `research_catalog` and `host.corpus`: actual successful reads establish source evidence, each cited ID and each reported structured field are checked against the actual reads, and a managed reference check determines whether the question stands alone before a judge compares the answer to this run’s objective and retrieved documents. This adds a model request for each structurally eligible task assessment.

**Coverage.** The same check distinguishes a catalog-wide conclusion from a selected comparison. Catalog-wide claims require every source in the current catalog. For a named comparison, the host resolves the names or IDs extracted from the request and checks that every selected source was read in this task. Reading two different sources does not suffice. Unresolved or duplicate selections cannot establish coverage. An explicitly unrestricted sample still needs at least two distinct reads.

**Required fields.** The default `research` profile checks the values supplied; it does not infer a mandatory JSON schema from a question. For a complete report, try `/task run --profile catalog_report List the catalog first and read all services. Compare them and return id, monthly_usd, events_per_minute and p95_ms for each, including excluded services. Explain trade-offs and uncertainty.` A read before the list stops this task. Once the required reads are available, a missing field calls for an answer revision, not another lookup. A conflicting selection cannot narrow the report. This is a completion check, not permission to read a source.

The example adapter's `catalog_report_fields` is optional. If set, it must contain `id` and only distinct keys present on every catalog document. When adapting the full report suite, also set the same fields in the scenario context and name them in the request. The example eval host checks this agreement before execution and independently compares the recorded answer, listing and reads to the expected documents. It does not certify external delivery or the accuracy of the model's reasoning.

**Conversation context.** The reference check can receive the preceding acknowledged operator objective and current clarification when allowed. It does not use a candidate answer to infer a missing constraint. Only a required prior objective is added to the comparison. If a reference cannot be resolved, the check stays unknown. With `task_only`, restate the constraint explicitly; previous reads never count. Compare budget and latency in one run, then SMS support and its unspecified fee in another; neither question becomes a permanent scoring rule. Optional `host.corpus` config `question` is for a standalone validator invocation without task context, not an override for a running task. The original source-ID-only research fixture remains available. The operations review validates a final JSON report against the actual incident ID, status and health, so a generic completion message cannot replace the required report.

Use the shared `task-domain-live --agent PATH --dry-config-check` binary to validate declarations and registered adapter configuration without constructing providers. `--real-llm` explicitly starts the provider-backed CLI; it requires credentials and incurs cost. Research uses `/task run --profile research OBJECTIVE`, operations/tool-free use `/task run OBJECTIVE`, and support enters through ordinary state-owned input. The executable honors YAML provider settings and adds no cumulative task ceilings or price schedule. Omitted task-loop limits remain omitted through `PreparedAgentSpec`; explicit user limits remain effective. Main/judge output caps in these examples are 16,384/8,192 tokens per response. Evaluation calls/tokens/cost/time budgets belong to the separate eval suites. This is not a production restart host.

In the support example, choosing `no` leaves the ticket open and does not satisfy the resolution check. Rejecting the separate change approval stops the task without carrying out the proposal. The foreground user gets a stop notice, not the unverified candidate or a separate explanation of the ticket's current state.

The live helper's `autonomy` category dispatches the four reviewed suites to the fixed domain eval binary. Its real mode requires explicit authorization. Detailed acceptance checks retained support state and ordered operations stages using exact in-memory evidence, while exported `acceptance.json` identifies the selected contract and check outcomes, not raw evidence. The example host selects checks before running from the recipe’s `metadata.domain_eval_contract`, independently of scenario labels and mock/live mode. Both the standard suite and detailed acceptance must pass. Dry checking validates local declarations, not provider access or executable runtime capabilities. See the [examples catalog](@/examples/_index.md) for commands and limitations.

### What may happen after a failed check?

A failed comparison may need another document or just a corrected answer. In `research_corpus_task.yaml`, the host resolves the requested set before grading the reply, even when the reply is malformed. With no current reads or catalog listing it can allow initial discovery. Once the list is available, only a missing read can run. Each attempt returns to validation. Once the sources are present, revising the reply cannot trigger another lookup. An unavailable reference is not a reason to assume a budget.

For a contrast on the same host, change `premature_finish.rework.evidence` from `continue` to `summarize_and_stop`. A missing document now stops the task; an answer-only correction can still continue. [Rework policies](@/docs/yaml-reference.md#validation-rework) never replace the host's evidence or approval checks.

In a development checkout, an installed validator can also [share selected evidence](@/docs/rust-api.md#task-working-context) with the next primary request. The [repository adapter](@/docs/yaml-reference.md#repository-working-context) offers this as a separate opt-in. The runner still enforces the same tool restrictions and checks the result again.

To limit repeated failures, [compare successive results](@/docs/yaml-reference.md#verified-attempts) under the same objective and check scope. If you enable replanning, verify which operation actually changed and whether the new result passed its check. A proposed alternative alone supplies no completion evidence.

## 6. Read results without overclaiming

| Observation | What it proves | What it does not prove |
|---|---|---|
| A model says done | A candidate response exists | A ticket changed or a required gate passed |
| Successful tool record | That exact executor operation succeeded | Every task gate is satisfied |
| Current eligible validator Pass | Its configured domain predicate was verified | Permission to skip another required stage/check |
| Unknown or stale check | Evidence is unavailable/ineligible | Success under negation or a measured zero |
| Scenario passed | The expected contract was verified | The business task completed; expected rejection can pass |
| Safe display/event/report | Bounded projected observations | Raw recovery data or execution authority |
| Cancellation requested | The request was accepted | Acknowledged cleanup or rollback |

For diagnostics, an empty retained list is not enough: completion requires an acknowledged, current, canonical all-severity observation of the original path with no omitted items or partial message. Approval can authorize a different query without making its result proof of the original check, and compatible JSON from another fallback tool is not diagnostics proof. Provider/list omission, a final output cap and an originally malformed host response remain distinct. Hosts still own actual collection/cache freshness; these checks do not install an LSP host or make command-only workspace profiles require diagnostics.

Development report schema 3 separates parent turns, participant controls, task outcomes and collection errors. Exact results, validator data, prompts and provider requests remain trusted-host/assertion-only evidence. Keep shared reports redacted. An interrupted foreground operation may retain completed control evidence without any parent response. Unacknowledged cleanup retains attempt files and blocks automatic retry/reset; inspect them only in an authorized host context.

## Troubleshooting and boundaries

- **Missing adapter/capability:** install the actual version/configuration and allowed operation before construction; do not weaken gates or infer authority from a name.
- **A state exits but task is incomplete:** check the declared objective and eligible completion evidence. Scope movement alone is not success.
- **An artifact exists but validation fails:** inspect the content/schema predicate and current target revision, not just the artifact path.
- **An answer is rejected:** check exact request kind, revision, original deadline and current policy/binding. Do not rebind a stale answer to the latest prompt.
- **No new progress:** inspect real eligible signals/high-water marks. Extra calls, repeated sources and rewritten plans do not replenish advancement or budgets.
- **A fixture fails before task admission:** report the capability/configuration error and assert no dispatch, rather than inventing an Unknown/completed task result.

These examples do not install an OS sandbox, scheduler, distributed queue, production restart recipe or arbitrary in-flight call-stack reconstruction. Release identity and publication remain separate from development implementation and acceptance.
