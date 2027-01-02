+++
title = "CLI Guide"
weight = 51
template = "docs.html"
description = "Install ai-agents-cli to run YAML agents, validate configuration, and execute evaluation suites from the command line."

[extra]
seo_title = "AI Agents CLI: Run, Validate, and Evaluate YAML Agents"
group = "reference"
lookup = [
  { anchor = "explain-llms", terms = "--explain-llms", note = "Trace model aliases and their sources without calling a provider.", priority = 2 },
  { anchor = "run-options", terms = "--plain|--allow-session-cleanup|--attachment-store", note = "Choose the terminal mode, authorize session cleanup or bind an image store at startup.", priority = 2 },
  { anchor = "development-task-cli", terms = "task resume", note = "Resume a prepared task with its run ID and exact revision.", priority = 2 },
  { anchor = "repl-commands", terms = "/cleanup", note = "Check which sessions the startup grant lets you clean up.", priority = 2 },
  { anchor = "image-drafts", terms = "/attach|/reuse|/compose|/images", note = "Select images for this turn and confirm what goes to the model.", priority = 2 },
  { anchor = "saved-images", terms = "pictures.yaml|/reuse|/cleanup|--attachment-store", note = "Save originals, select one after restart and check what cleanup removes." },
  { anchor = "ask-user-behavior", terms = "ask_user", note = "Question tool: answer a prompt in the CLI.", priority = 3 },
]
+++

The `ai-agents-cli` crate runs YAML-defined agents on the ai-agents Rust runtime. Use it to start a conversation, validate an agent configuration, or run evaluation suites from the terminal. For provider setup and your first conversation, follow [Getting Started](@/docs/getting-started.md).

---

[Start a conversation](#run) · [Use the line prompt](#plain-mode-fallback) · [Run a task](#development-task-cli) · [Work in a Linux repository](#work-in-a-repository) · [Test a scenario](#eval) · [Read task results](#output-cancellation-and-exit)

## Installation

Building the CLI requires Rust 1.94 or newer.

### From crates.io

Install the latest 1.3.x patch from crates.io. To build exactly 1.3.0 with its examples, use the [tagged source](#from-source).

```sh
cargo install ai-agents-cli --version '~1.3' --locked
```

### From source

Check out the release tag, record the commit and check for `ai-agents-cli 1.3.0` before running examples.

```sh
git clone --branch v1.3.0 https://github.com/geminik23/ai-agents.git
cd ai-agents
git rev-parse HEAD
cargo build --release --locked -p ai-agents-cli
target/release/ai-agents-cli --version
```

### Without installing {#without-installing-development}

```sh
cargo run -p ai-agents-cli -- run agent.yaml
```

---

## Commands

The CLI provides the following commands:

| Command    | Description                                      |
| ---------- | ------------------------------------------------ |
| `run`      | Load an agent YAML and start an interactive REPL |
| `eval`     | Run declarative scenario suites against an agent |
| `validate` | Check a YAML file for errors without starting    |
| `task` | Task execution and scoped journal management |

### `run`

```sh
ai-agents-cli run <agent.yaml> [OPTIONS]
```

#### Work in a repository

On Linux, start the 1.3 CLI in the trusted workspace with `ai-agents-cli run /path/to/repository.yaml`. The representative YAML selects `metadata.cli_host: repository`. The host binds the current directory, reviewed file operations, scoped test receipts and an isolated offline Cargo runner. The sharing prompt comes before model execution. Use `--share-workspace` to acknowledge it in advance and `--results DIR` to record sensitive evidence outside the workspace. Goal reviews include the proposal, original deadline when configured, operator reply and exact runtime outcome. The run revision identifies the prompt snapshot, while the objective revision identifies the accepted goal. Provider endpoint and credential rules follow the selected provider, including native Ollama daemon URLs. See the [walkthrough](@/examples/_index.md#work-in-a-repository).

In either execution mode, asking for the same check to pass twice requires two distinct passing calls on the current source. A later failure is not covered by an earlier pass. If the request is to repair a failure instead, a new passing check on the edited source can establish the repair. The model is asked to distinguish a progress report about the first failure from an explicit request to report the final exit code. Check the recorded target kind if that interpretation looks wrong. The default runner still requires a named Cargo test; this completion rule does not authorize additional commands.

The repository validator distinguishes the next safe step from the final outcome. A confirmed missing intermediate failure report stops the objective before another edit or command review. If the result is verified but the requested artifact or exit report is missing, continuation can revise only the answer. A missing repeat check can authorize no more than one matching attempt under the existing approval policy. A low relevance score alone does not prove that only wording is wrong. Configure [rework actions](@/docs/yaml-reference.md#validation-rework) to choose when to ask or stop.

#### Search and compare selected files (development) {#repository-discovery}

In a Linux development build, you can search a trusted workspace without enabling local commands. In a copy of `examples/yaml/code-agent/repository.yaml`, replace the top-level `tools` list with `[file_read, file_list, grep, glob]`. Keep the existing approval and validation settings. This grants no edit or command tool. Ask for the definition and callers of a symbol, then check the reported file and line numbers.

The repository host requires absolute search paths. Both execution modes exclude hidden entries, `target`, links and nested repositories with their own `.git` entry. The restricted Cargo projection excludes those entries too. `file_list` lists one visible directory at a time. Additional blocked paths on file reads and listings also constrain discovery. If directory search is refused, use an allowed file as the `grep` path. See [page limits and incomplete searches](@/docs/yaml-reference.md#discovery-pages).

**Editing after a change.** A file read exclusion also blocks edits to that path. If any editing state omits `file_read`, the shared edit policy omits nearby text and line hints. After a source change, request a fresh foreground `file_read`, narrow the exact match and propose a new edit. A new read does not renew prior approvals, check results or independent investigations. Comparisons do not count as reads for editing.

**Optional file context.** To add applicable instructions, compare versions and search files up to 2 MiB, replace the same three top-level sections in your copy with the following. The rest of the recipe stays in place.

```yaml
tools: [file_read, file_list, grep, glob, workspace_changes, git_status, git_diff]
context:
  workspace_root: {type: runtime, required: true}
  workspace_instructions: {type: instructions, name: workspace_instructions}
tool_security:
  enabled: true
  fail_closed: true
  tools:
    grep: {max_file_size_bytes: 2097152, max_results: 50, max_output_chars: 6000}
```

From the root of a trusted Git checkout containing `src/lib.rs` and `docs/guide.md`, use your own paths in these commands.

```sh
ai-agents-cli validate /path/to/inspect.yaml --workspace-target src/lib.rs --workspace-target docs/guide.md
ai-agents-cli run /path/to/inspect.yaml --workspace-target src/lib.rs --workspace-target docs/guide.md
```

`validate` checks declarations and target eligibility without sending files, loading instruction text or testing the Git installation. `run` can send instruction text, file contents and older Git versions to the configured model and can incur model charges. Review these files and their history before accepting sharing. Keep any `--results` directory private and outside the workspace.

- Pass one to 32 relative filenames with `--workspace-target` when using instructions or any comparison tool. Include `file_read` in every active state. The list limits these extra features. Ordinary file and search grants still apply to the visible workspace.
- The first target selects the starting instructions for each operator request. The host reads applicable `AGENTS.md` files from the root through the selected parent in order. Reading another selected file switches the scope. Reading outside the selection clears it. New work requests reload the files. A prepared request retained during a capacity wait keeps its original input. Instructions are advisory and cannot grant tools.
- `workspace_changes` compares one selected absolute path with the task's starting copy and, when available, the last observed read. It reports an enclosing changed range, whether a fresh read is needed and whether earlier checks became stale. A comparison cannot satisfy a read-before-write requirement. Edits already present at the start are part of the baseline. The author of later changes remains unknown.
- In this host, `git_status` and `git_diff` take a **single selected absolute file** as `path`. Status compares HEAD, the index and the working copy. Diff compares the index to the working file by default. Set `staged: true` for HEAD to index. Renames appear as separate additions and deletions. The host reads raw bytes and executable bits without invoking checkout filters or external diff tools. Results can differ from Git's converted worktree view.

Comparisons keep bounded snapshots in memory for the task. Each version is limited to 256 KiB. Text previews show up to 1,000 characters per side of the enclosing range. Separate changes may include unchanged lines between them. Binary or non-UTF-8 text has no preview. An unavailable comparison cannot prove a clean file. Git inspection requires system Git and an ordinary checkout with a committed HEAD and a local `.git` directory. It rejects unresolved merges, links and submodules. For a workspace without Git, omit the two Git tools and keep `workspace_changes`.

To verify the distinction, start with an unstaged edit and ask how it differs from the index and from the start of the task. The Git comparison should show the edit. The task comparison should show no new change.

#### Check what remains to do (development) {#repository-evidence}

With [working context](@/docs/yaml-reference.md#repository-working-context) enabled, a task that needs another answer can show current verification counts, stale inputs, stale artifacts and missing reports to the primary model. The view works with or without `--results`. The flag still controls a separate, sensitive diagnostic record. It does not turn on model disclosure.

The repository adapter can include a structured reason such as `check_failed`, `missing_evidence` or `missing_report` and the controller's combined restriction. A request for repair still requires review of each edit and command. A missing-evidence continuation can attempt only one matching operation. To compare verified results without showing those reasons to the model, configure [attempt comparison](@/docs/yaml-reference.md#verified-attempts) and leave `working_context` off.

A process exit, a named check and a report are separate requirements. A complete exit may answer a question about the process even if the host lacks proof of a named check. A partial transcript without independent proof, an unreadable artifact or an artifact that already matched before the command cannot establish a failed build. A replaced artifact invalidates an earlier failure as well as a pass. The host may need clarification or a new review.

For a file request with an explicit end line, the host checks that it received that line. A range can be complete even if the file continues. A lower line cap or an earlier end of file leaves the requested range incomplete. Reuse visible source only while the same version and permissions apply.

#### Retain command output (development) {#repository-output}

The Linux repository host supports [memory retention](@/docs/yaml-reference.md#retained-tool-output) in both restricted and trusted modes. Add `tool_output: {enabled: true}` and explicitly grant `search_output` and `read_output` alongside the participating `command` in the repository declaration and applicable state. Validation does not open the store or run a command. At startup type `retain` only if authorized to retain output and send selected excerpts to the default model. `--share-workspace` does not grant this permission. Each command still requires its own review by default. Retention does not change [session permissions](#session-permissions). Lookup does not execute the command again.

With retention enabled, an operator-registered local check can use an independently observed complete stdout line or a fresh artifact and current source despite a shortened display. An actual exit status is separate from both checks. A shortened restricted Cargo receipt alone still cannot certify a named test. Insufficient evidence is not proof of test failure or permission to edit. Output retrieval does not override a rework restriction. Protect `--results` separately; the ordinary command preview and approved arguments may be recorded.

**Named Cargo checks (development):** With or without retention, the restricted host defaults to asking you to approve one Cargo invocation with a fixed libtest argument: `--logfile /libtest-results`. The host adds the harness separator when needed, preserves your target and filter (including `--exact`) and does not rerun the command. The recorded `argv` identifies the reviewed Cargo request. The host mounts a separate temporary FIFO outside the source copy and drains it alongside stdout and stderr. No test log file is kept in the workspace.

A passing check needs the current source, a successful exit and one unambiguous `ok` record for the exact `expected_test` in that channel. A test printing a success line on stdout cannot supply it. A missing, ignored, ambiguous, malformed or oversized report (over 1 MiB) cannot prove success. An unsuccessful exit without a matching failure record does not establish that the case ran and failed. Inspect `unverified_execution` before deciding what to do next.

An ignored test with a free-form reason can make the whole report ambiguous, even when a different test passed. If you need to verify just one case, review a target and an exact case filter before approving the command. The host does not narrow a previously approved command on its own.

Use only trusted repositories with the standard Rust test harness. This channel separates normal output from results; it does not authenticate hostile code that writes directly to the result pipe. Custom harnesses are unsupported. The Rust harness marks `--logfile` deprecated; an incompatible toolchain may reject it. The host never falls back to grading stdout or running a second command.

#### Investigate a file while chatting (development, Linux) {#repository-explore}

From a trusted disposable project containing `README.md`, use the development CLI and the long-running example. Validation is provider-free. Running can send history, instructions, file contents and tool results to the configured model, incur charges and modify reviewed files. Set `OPENAI_API_KEY` for the example only when authorized. The restricted test runner requires rustup, bubblewrap and cached dependencies.

```sh
ai-agents-cli validate /absolute/path/to/repository-autonomous.yaml --workspace-target README.md
ai-agents-cli run /absolute/path/to/repository-autonomous.yaml --workspace-target README.md --plain
```

Omit `--plain` for the TUI. Review each separate startup choice: output retention, workspace sharing, compaction and investigation. Declining stops startup. Number the distinct `--workspace-target` files from 1 in argument order. Each investigation gets one file, a separate read-only runtime and no command, write, instruction injection, retained output or standing approvals. The foreground still has its own grants. Use only on a private terminal and keep external writers under control.

| Typed when idle | Result |
|---|---|
| `/explore find 1 installation` | Search target 1 locally with `grep`, without a model call. The lookup includes the configured search limits. Inspect the new job number and check the reported lines. |
| `/explore ask 1 Locate the installation instructions` | Allow the primary model to select reads and searches of target 1. This sends the request and may send file text and incur charges. |
| `/explore status 1` or `/explore wait 1` | Inspect job 1 and its current revision, or wait for up to two seconds. Waiting does not cancel it. |
| `/explore correct 1 REV TEXT` | Replace `REV` with the observed revision. For a direct search this retires the old selection before a new search of the same file. For model work this requests a correction; check status for application or a missed correction. |
| `/explore continue 1 REV` | Continue a managed investigation only at an acknowledged Continue pause. |
| `/explore cancel 1 REV` or `/explore revoke 1 REV` | Request cancellation or revoke the result binding. Revocation is not cancellation. Check status; shutdown waits for worker cleanup and reports unresolved work. |
| `/explore budget` | Show shared model, tool and command admission counts including outstanding calls. These are not prices. |

Ask another question before the investigation finishes. When idle, the terminal can show the current job and target numbers, observed line ranges (up to eight) and coverage without another prompt. This is evidence of what was read, not a model answer or proof that a search was exhaustive. No source excerpts are printed in the notice. A changed target, replaced conversation, expired selection or revoked binding cannot deliver the old report. A display is not a receipt. Replacing the conversation invalidates the investigation connection; restart the CLI to enable a fresh one. Restarting does not resume investigations. If delivery fails after acceptance, use the reported job number to inspect status rather than resubmitting. If shutdown reports unresolved work, do not retry or remove the workspace. An embedding caller can retain the original owner and unresolved IDs by downcasting the error to `ai_agents_cli::repository::InvestigationRecovery`. An exited CLI process cannot provide in-process recovery.

To opt in, use the example's `metadata.repository_explore` map with built-in commands, one direct model, selected files, and `file_read` and `grep` in every active state. All six fields are required: `parallel` is the maximum active jobs, `capacity` counts all accepted jobs including finished jobs (1 ≤ parallel ≤ capacity ≤ 64). `max_llm_calls`, `max_tool_calls`, `max_command_calls` are shared counts; zero prevents admission. Commands consume a tool call too. `max_wall_seconds` is a positive deadline measured from account creation including human waits. Task limits still apply. Each model investigation is limited to four turns and eight model calls. Omitting the map leaves the existing foreground behavior unchanged.

#### Compact repository history (development) {#repository-compaction}

Use [request compaction](@/docs/yaml-reference.md#request-compaction) with one direct `llm` and no `llms` map. In this host, `memory` requires `type: compacting` and `compress_at_context_percent` (1–99). The only optional memory fields are `max_summary_length`, `max_recent_messages`, `summarize_batch_size` and `compress_threshold`. Leave `memory` out for the previous behavior. Actor memory, separate summary destinations, storage settings and investigation memory are not enabled by this option.

`validate` does not construct a provider. At startup, check the primary destination and type `compact` only if the same model may also receive eligible history for summaries and merges. This can add calls and cost. Neither `--share-workspace` nor `retain` authorizes these calls. Declining ends startup. Retaining command output remains separate.

#### Verify final changes (development) {#repository-final-changes}

A successful edit is history, not proof it remains. The Linux repository host compares guarded writes with the first confirmed state under a continuous watch, including pre-existing user edits. A new foreground input starts a new baseline. It tracks up to 1,024 paths per input; a missing baseline is not an empty file. After an external interruption, previously unseen files cannot establish the initial state. Reverting to an earlier external version earns no change credit. The host remembers up to 16 distinct prior reread versions per path in addition to the current one and withdraws proof on overflow. Use canonical operator policy paths without symlinks.

To require every resolved target, set `final_changes: true` alongside `criteria` in the required `repository.receipts` configuration. This adds a model request to interpret the objective, not one per file. The model can misinterpret requirements. The existing workspace scan keeps local metadata fingerprints for up to 100,000 visible files to check identities first read after a guarded write. A missing fingerprint cannot prove an existing file was unchanged. Exact line requirements compare whole lines rather than substrings; this is not a document-format parser. For literal checks the host keeps changed UTF-8 text locally for the task (256 KiB per file, 4 MiB total); unavailable text cannot satisfy a required literal. Digests are independent of that limit. Model relevance still matters for semantic requirements. A check failure alone cannot authorize repair. Leave the setting out to avoid extra interpretation and local text retention.

Command selection stays with the model within the host grants. A command can invalidate the workspace watch, even by changing metadata. A lost current proof does not mean the command never ran. Do not replay uncertain writes. File watches are not isolation: control external writers and dependencies. An exit alone cannot certify an external result.

#### Why a passing check may not finish the task

The repository host asks two different questions: what did you request, and does the answer meet that request? For example, asking for the heading of a named file does not by itself require an edit or a test. Asking for “the other one” may require earlier dialogue to identify the file. If the target remains unclear, the host cannot infer permission to proceed.

A successful read does not certify the answer. The final relevance check receives the proposed reply and a receipt for the read, not a separate copy of the file contents. It can still reject a reply or lack enough evidence to confirm it. Compare the reported values with the current source before relying on them.

With `--results DIR`, both repository modes write a `validation` entry to `DIR/events.jsonl` when the repository validator reaches a decision. Match `run` and `objective_revision` to the final `answer` task, then compare `cycle` and `check_id`. The task status tells you why the run stopped. The validation entry tells you which condition the adapter assessed at that point, not whether the runtime accepted a final result.

For a file question, join each `current_ranges[].call` to its matching `tool` event to check the full path. `start` and `end` are inclusive line numbers from complete file reads or complete content matches on a single file under the current workspace watch. Directory scans and count-only searches supply no ranges. `ranges_omitted: true` means more than 256 ranges qualified; only the first 256 are shown, newest calls first. Missing locations do not prove that a file was never read. These diagnostics include no excerpts, do not establish what a model saw and do not authorize another read.

| `reason_code` | What to inspect |
|---|---|
| `missing_execution`, `stale_source`, `stale_artifact`, `latest_failed`, `unverified_execution` | Check the requested target, current inputs and actual execution receipt. A previous pass cannot cover a later failure. |
| `insufficient_attempts` | Compare `targets[].verified` with `required`. Only distinct calls in the most recent requested window count. A failed reproduction is not a second pass on the repaired source. |
| `failure_report_missing` | The original reply was judged to have omitted a required intermediate report. Later work cannot repair the order of events. |
| `failure_report_unavailable` | The original reporting obligation or reply could not be established. This is not a confirmed omission. |
| `artifact_report_missing` | A `fresh_file` check passed, but the reply was judged to be missing requested results. Check which values the agent could actually see. |
| `exit_report_mismatch` | The interpretation identified a missing, ambiguous or conflicting exit claim. A verified `exit` target does not certify a test or artifact. |
| `exit_report_unavailable` | The interpretation could not be bound to this reply or did not supply one valid slot per requested exit. This leaves the check unknown rather than requesting an automatic answer rewrite. |
| `insufficient_relevance` | The answer scored below the configured threshold even though the preceding evidence checks passed. Compare `relevance.score` with `relevance.threshold` and review the answer against the objective. |
| `missing_edit`, `missing_check`, `missing_edit_and_check` | A required effect still lacks eligible evidence. An approval or preview does not supply it. |
| `unresolved`, `checkpoint_limit` | Inspect the stage and reason before deciding whether to clarify the request or reduce the evidence size. |

`targets` describes check or exit obligations. Before the requested count is known, a restricted execution check reports only the latest result and omits `required`. No `relevance` value is recorded when that assessment did not run. `retryable` describes a failed check that can be reassessed with new evidence or a revised answer (`false` for a pass or an already missed intermediate report, `null` for an unknown outcome). It does not grant another turn, authorize a command or make it safe to replay an effect. Keep the entire directory private: other entries can contain source and command output.

#### Trusted local commands (Linux CLI) {#trusted-local-commands-development-linux-cli}

Use this only for code you trust to run as your OS user. From the workspace root, pass the same operator-owned policy file to validation and execution:

```sh
ai-agents-cli validate /path/to/repository.yaml --trusted-workspace /path/outside/project/operator.yaml
ai-agents-cli run /path/to/repository.yaml --trusted-workspace /path/outside/project/operator.yaml
```

An empty policy (`{}`) enables individual review of arbitrary non-interactive argv, **not automatic approval**. The model must supply argv and an absolute working directory within the selected root. The subprocess starts with a cleared environment; use absolute executables or supply the needed `PATH` and other literal variables in `env`. A policy can deny exact program spellings with `deny_programs`; this is not containment of the approved process. The repository YAML may narrow the command policy with exact `allowed_commands` or `command_templates`, but cannot select trusted execution or override a denial. Changing or replacing the operator policy requires a new session. With no flag, the existing restricted Cargo mode is unchanged; it never escalates to local execution on failure.

A local `command` receipt proves invocation and exit, **not** that the requested test passed or artifact was built. In the external policy, associate a trusted command at the workspace root with an outcome you can verify. For example, for a project with this pytest case and pytest installed in the specified environment:

```json
{
  "env": {"PATH": "/opt/project-venv/bin:/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"},
  "checks": [{"id": "invoice-total", "argv": ["pytest", "-p", "no:cacheprovider", "-rA", "-q", "test_invoice.py::test_total"], "evidence": {"type": "stdout_line", "line": "PASSED test_invoice.py::test_total"}}]
}
```

`checks` is not a program allowlist. Other commands require separate review by default and do not supply these checks. Choose a trustworthy test runner and a line specific to a passing case, not a generic success banner. For a build, `fresh_file` takes an absolute `path` in a canonical output directory outside the workspace and the exact expected UTF-8 `text` (up to 65,536 bytes). The file must not already match before the command and must still match at validation. Use a fresh output location for repeat builds. Without opt-in output retention, both checks require a complete, untruncated successful receipt and unchanged watched source. See [independent evidence](@/docs/cli.md#repository-output) for the development host. Put generated files, build targets and caches outside the workspace; in local mode changes inside it invalidate source evidence. Keep external tools, dependencies and outputs under operator control.

When the requested checks include a verified `fresh_file`, a separate managed interpretation checks whether the final reply supplies any results the operator requested. This can add a model call before relevance scoring. It does not forward the operator’s expected text or read the external file into the conversation. If the user needs a summary, have the reviewed program print only the values you intend to share. A missing report is not evidence that the build failed. When the missing report is the only remaining work, the controller permits answer correction and blocks additional work tools, including another command.

The repository host declines further edits and commands while a failed check is waiting for the controller, before asking you to review a proposal it cannot run. It still checks the actual operands and workspace revision at execution. When a check fails, a managed interpretation request compares that turn’s actual reply with the reporting obligation and observed failures. This can cost an additional model call even without `--results`. Later relevance checks receive the same objective’s report decisions, execution cycles, observed exits and final command requirements. Reporting a failure before editing does not replace an explicit request to report the final exit. Earlier results do not prove that the current files pass.

The repository validator resolves which command outcomes the current objective requires before comparing them with execution records. Asking for two passes requires two distinct passing calls; asking for a test and a guide requires both results. Asking only for the exit status requires an actual invocation and an accurate report, even when the program exits nonzero. A later successful check on edited source can establish a repair. A missing, stale or ambiguous result cannot be supplied by the final relevance judge. These checks do not run commands or authorize retries.

Both `validate` and `run` reject an unknown explicit validation judge alias. A required `builtin.command` validator supplies a command string and is incompatible with trusted argv execution; use an operator check instead. Validation checks preparation, not the availability or success of an external program.

In addition to [scoped discovery](#repository-discovery), local mode supports declared runtime context supplied with `--context`/`--context-file`, multiple retained task states and additional installed checks. States still require the repository receipt gate and retained approvals. If a directory search is blocked, use an explicitly allowed file. Workspace source, command arguments and output may reach the provider and reports. Do not place credentials in argv or policy examples. File tool path restrictions do not isolate an approved local process; do not use this mode for untrusted repositories or enable it just to retry a failed isolated command.

#### Session permissions (development, Linux repository host) {#session-permissions}

Use `/permissions` in the plain terminal or TUI to inspect the current workspace, execution environment, review mode and remembered command IDs. This requires built-in commands. Both restricted and `--trusted-workspace` sessions start in **Ask**. The flag selects where commands run, not whether to ask. `--share-workspace` does not grant execution permission.

| Operator control | What changes |
|---|---|
| `/permissions ask` | Require a fresh decision for each reviewed command or edit and forget standing grants. Ordinary permitted reads still need no prompt. In the TUI, `Ctrl+G` also downgrades while a decision is open. |
| `/permissions remember` | At an eligible command review, type `yes` for this request only, `remember CODE` with the displayed code to remember it, or `no` to reject. The limit is 64 commands. Edits still require review. |
| `/permissions revoke ID` or `/permissions clear` | Remove one remembered command by its current ID or forget all entries. Clearing the list does **not** turn off Full Access; use `ask` for that. |
| `/permissions full /absolute/path/to/operator.yaml` | From a restricted workspace with commands enabled, select a trusted policy **outside** the workspace. If started with `--trusted-workspace`, use `/permissions full` without a path. |

**Full Access runs trusted code with your local OS privileges, not in an OS sandbox.** Within the current tool grants it removes routine prompts for new programs and file changes. A program can read or modify data outside the project. Commands, content and output may reach your provider or private results directory. Do not enable this for untrusted code. File guards, explicit denials, narrower task scopes, required individual decisions and budget limits still apply. A separate read-only investigation does not inherit these permissions.

To increase permission, wait for an idle session, check the workspace and warning, then type `/permissions confirm CODE` with the new code or `/permissions cancel`. Do not paste replies. Both input and output must be interactive. Terminals that do not mark pasted text cannot distinguish it from typing; do not automate this channel. A pending approval cannot be upgraded. Downgrading invalidates unstarted decisions, not effects already in progress. After a temporary switch to local execution, the restricted runner returns at idle; until then further local effects are blocked. A session started with a local policy stays local when you return to Ask. Restart to replace the pinned policy file.

For example, remember a test requested as an exact `argv` vector with a canonical working directory, then change the source and request it again. **The same command can run changed code.** The second call must supply fresh evidence; a previous pass does not satisfy it. Changing the arguments or directory requires new review or results in denial. Shell strings and model-supplied environments are not remembered. Use `/permissions` to find the ID, revoke it, then request the same command and check for a fresh prompt. Grants are held in memory only. A new conversation, reset, restored session, different actor or replacement workspace cannot inherit them.

### `eval`

```sh
ai-agents-cli eval [--agent <agent.yaml>] --scenarios <suite.yaml> [OPTIONS]
```

Runs YAML or JSONL scenario suites, evaluates assertions from structured turn evidence, and writes `summary.md`, schema-versioned `summary.json`, `per_scenario.jsonl`, `failures.md`, and optionally `junit.xml`. `--agent` is required only when the suite does not declare `agent:`; when supplied, it overrides the suite path.

### `validate`

```sh
ai-agents-cli validate <agent.yaml>
```

Parses and validates the YAML spec. Fixed framework-owned configuration objects reject unknown fields, so typos such as `max_iteratons` fail validation; documented provider-specific keys under `llm` remain available through the provider extension map. Returns exit code `0` on success and `1` on failure.

---

With observability enabled, the development CLI also resolves the pricing file relative to the YAML file and checks the combined rates after applying inline overrides. An orphaned [cache rate](@/docs/yaml-reference.md#usage-fields) fails validation before a provider is constructed.

### Explain model selection {#explain-llms}

```sh
ai-agents-cli validate examples/yaml/reasoning/hierarchical_routing.yaml --explain-llms
```

From the 1.3 checkout, inspect the default response binding, declared router aliases and conditional call sites without loading credentials, constructing providers or contacting model services. For standalone agents, both forms check orchestration references and declared `auto_spawn` children relative to the parent YAML. The Linux repository host uses its own configuration check. They read child YAML without spawning agents. A custom Rust host can supply its own registry; `AgentSpec::validate()` alone does not read child files. A missing standalone binding in the hierarchy or a required local reference is an error; a legacy subsystem can have its own missing-alias behavior.

Look for `process.input[0] [process.detect] -> structured (from process.input[0].config.llm)`. Remove just that local `llm` in a copy: the alias becomes `fast` from `llm.router.process.detect`, even though both names use the same model. This is [selection before the call](@/docs/yaml-reference.md#model-selection-diagnostics), not a retry sequence. Selecting an alias does not activate a feature.

The report describes the file as a standalone configuration. It does not load external skills, simulate state changes, inspect child registries or certify the host's installed providers. It does not check whether the account can access a model or the final request will fit its budget. Compare actual calls with [provider usage](@/docs/evaluation.md#observability-results).

## Task CLI {#development-task-cli}

These commands describe version 1.3, not the 1.1.2 CLI. They run the existing general-purpose task controller; they do not install a coding-specific loop, scheduler or daemon. Configured restart is described below. A selected profile must be enabled, and ordinary chat remains unchanged when autonomy is omitted or disabled.

```sh
cargo run -p ai-agents-cli -- task run agent.yaml "Research the requested topic"
cargo run -p ai-agents-cli -- task run agent.yaml "Research the requested topic" --profile research
cargo run -p ai-agents-cli -- task run agent.yaml "Research the requested topic" --profile research --overrides task-overrides.yaml
cargo run -p ai-agents-cli -- task run agent.yaml "Produce a report" --non-interactive --json
cargo run -p ai-agents-cli -- task list agent.yaml --json
cargo run -p ai-agents-cli -- task show agent.yaml RUN_ID --json
cargo run -p ai-agents-cli -- task cancel agent.yaml RUN_ID --revision REVISION --json
cargo run -p ai-agents-cli -- task resume agent.yaml RUN_ID --revision REVISION
cargo run -p ai-agents-cli -- task cleanup agent.yaml RUN_ID --revision REVISION --json
cargo run -p ai-agents-cli -- task recover agent.yaml RUN_ID --revision REVISION --action resume-prepared --reason "reviewed interrupted preparation" --json
```

`--overrides FILE` loads a strict partial autonomy profile once for this invocation. For example, a file containing `max_llm_calls: 12` inherits the selected profile's other settings. Raw conflicts, invalid resolved declarations and missing configured-persistence prerequisites reject before execution. The configured CLI requires SQLite, a positive agent-wide restoration work timeout and OS time evidence; opaque MCP state needs a Rust component binding. The same typed input reaches execution, where actual bindings and host limits are checked again. An invocation cannot waive an inherited required stage/plan review. This option belongs to the command-line `task run`; the REPL/TUI task command retains its existing syntax.

Run-specific settings remain in the task payload. `list/show/cancel` use the original agent declaration and actor namespace without the override file or provider credentials. Original invocation settings survive supported retained/explicit-host reconstruction; changing the file does not change a paused run. See [Rust invocation settings](@/docs/rust-api.md#invocation-settings-development-only) for payload compatibility and the separate authenticated host controls.

`task run` uses the same YAML/base-directory, providers, tools, MCP, spawner, context and actor preparation as ordinary execution. Add `--context KEY=VALUE` repeatedly, `--context-file PATH`, or `--actor ID` as needed. `--profile ID` selects an existing profile rather than granting capabilities or enabling a disabled one. `--non-interactive` exposes no stdin response endpoint; it does not reject tool-free or no-storage tasks that can complete normally.

The agent must declare an appropriate completion gate. New task count and aggregate time limits are unbounded unless configured or imposed by the host; production hosts should choose ceilings appropriate to their resources. For a minimal protocol demonstration with explicit finite limits, append the following to an otherwise valid provider-configured agent:

```yaml
autonomy:
  enabled: true
  mode: until_complete
  max_turns: 4
  max_llm_calls: 8
  completion: {response_not_empty: true}
```

This deliberately weak demonstration gate proves only that a response exists, not research quality, ticket resolution or report correctness. Real profiles should use the appropriate tool/state/context, artifact/validation or judge evidence. Todo, filesystem and command tools are not universal prerequisites. The `--profile research` example additionally requires that named profile in the agent's `autonomy.profiles` map.

### Interactive decisions and plain REPL

An interactive foreground process retains its original runtime, runner and store while servicing approvals, questions, explicit Continue, capacity, stage/plan review and supported external/observation responses. It displays the exact run/revision/request to which a response applies. Task tool approvals include the retained trigger and arguments as sensitive local review data; do not export them as a redacted event. When the 16 KiB review display would truncate those details, the task frontend rejects approval and modified approval; reject, stop or cancel instead. Free-text questions accept text; choice questions accept declared labels or one-based option numbers, with comma-separated numbers for multiple selection. Enter uses a configured question default only when one exists. EOF is never a default answer, approval or Continue. Approvals accept explicit `yes`/`no` or reviewed argument changes as `{"changes": {...}}`; modified arguments still pass current policy and final admission. Bare `stop` and `cancel` are host controls, not model instructions.

Existing `run` also consumes automatic state/selected-skill task entry in the **plain REPL**:

```sh
cargo run -p ai-agents-cli -- run agent.yaml --plain
cargo run -p ai-agents-cli -- run agent.yaml --plain --stream
```

The TUI also services these workflows through the same foreground driver; use `--plain` for line-oriented interaction. See [task TUI](@/docs/cli.md#development-task-tui) for the terminal controls. Task lifecycle streaming is distinct from provider token streaming, and a dispatch `Final` with a paused task is not task completion.

| REPL command | Meaning |
| --- | --- |
| `/task run OBJECTIVE` | Explicit task using the same configured host |
| `/task run --profile ID OBJECTIVE` | Explicit selection of an enabled profile |
| `/task list` | Current scoped task metadata; during work, only actual foreground participants |
| `/task show RUN` | Bounded default-redacted snapshot |
| `/task dashboard [RUN or #JOB]` | Inspect the current conversation, a run or an authorized investigation (development checkout) |
| `/task resume RUN REV REQUEST ANSWER` | Explicit answer to the exact advertised interaction |
| `/task cancel RUN REV` | Exact-revision cancellation request or retained-pause cleanup |
| `/task stop RUN REV [REASON]` | Stop a safe pause without executing pending work |
| `/task objective RUN REV NEW_OBJECTIVE` | Revise a safe objective boundary, preserving usage and requiring explicit continuation |
| `/task limits RUN REV JSON` | Replace the complete limit object within host ceilings; supply every count/active field explicitly, using `null` only for an intentional unbounded value; never refill consumed counters |

Controls apply while the foreground session retains the run. A plain reply uses the identity of the displayed prompt; explicit `/task resume` never refreshes a stale revision or substitutes a different request. Syntax errors are rejected without invoking a task control. Ordinary callback approval/question input and task typed responses share one stdin reader but not authority. Task control remains available while work is retained even when ordinary convenience commands are disabled.

Ordinary composing parents can wait for independently hosted child tasks. Their questions are serviced before the parent returns; independent child decisions do not overwrite one another. Children already inside a task instead retain the controller's coordinating request, sibling state and single completion owner. Answering a child does not restart the parent or replay completed siblings.

### Task dashboard (development) {#task-dashboard}

Type `/task dashboard` in the interactive CLI, including ordinary chat without an autonomy profile. In the TUI, `F10` toggles the panel. Use `Ctrl+Up/Down` to select a row and `Ctrl+PageUp/PageDown` to scroll. Type `/task dashboard RUN` with a displayed run ID or `/task dashboard #1` for an authorized [repository investigation](#repository-explore). The panel lists observed runs in the current conversation, not the entire stored journal. Keep using `/task show RUN` for its redacted JSON.

**Try two tasks.** Start a selected-file investigation and ask a foreground question. If a task decision opens, hide it with `Esc` before inspecting the investigation in the TUI. `Ctrl+P` restores the original decision and its draft. In plain mode type the inspection command at a task prompt, then answer the original request. Ordinary callback questions still accept literal text; do not use their answer line for commands. Inspection neither approves nor cancels work. A late result waits for idle presentation. Display does not confirm receipt. A superseded, expired or revoked result can disappear entirely; use the existing job controls to check cleanup.

Read these measurements separately:

- **Progress:** the acknowledged revision, pending kind, time and limits describe a run. Historical checks and repair decisions are not proof of the current external state. A cancellation request is not cleanup. A storage binding is not proof that the latest messages were saved.
- **Context:** the last idle history estimate is not provider usage. With request compaction, the last prepared main input includes the actual selected limit and estimated overhead. It is not a prediction for a future prompt. Output counts require a current owner and source; expiry markers are bounded. Inspection does not fetch excerpts or rerun a producer.
- **Usage:** enable [in-memory observations and optional warnings](@/docs/yaml-reference.md#dashboard-usage) to compare the retained conversation window with the selected run or current investigation attempt. An unobserved call is not free. HTTP retries, simulated calls, reported and estimated tokens, cache and reasoning subsets, incomplete coverage and unpriced calls are separate. Do not add the component subtotal to the estimate.
- **Limits:** an authorized shared account includes outstanding admissions. A confirmed correction can change which observations are visible without resetting the account. Reserved, settled and uncertain amounts are not an invoice. Check [permissions](#session-permissions) for the actual environment, remembered command IDs and revocation. Independent reads never inherit foreground write authority.

Protect terminal scrollback. The trusted local TUI can show task labels and historical references that are not part of the plain numeric summary. Neither panel is a durable inbox or a way to reopen another conversation.

### Embedded idle notifications (development) {#embedded-delivery}

A Rust application can supply the original `Arc<RuntimeAgent>` and a [live delivery session](@/docs/rust-api.md#idle-delivery) to `ai_agents_cli::CliRepl::with_delivery(agent, session)?.run()` or `ai_agents_cli::tui::run_tui_with_delivery(agent, config, theme, session)`. The application must install appropriate approval handling, authenticate the terminal operator and keep the independent work host alive through shutdown. Ordinary `run` does not create that host. The [Linux repository option](#repository-explore) additionally requires operator-selected targets and consent.

A plain `[Work]` notice can arrive without another line of input. The TUI shows a temporary overlay outside the conversation transcript; resize if it cannot fit. A pending prompt retains its reply, and the overlay does not select a task or clear the editor. A successful write or complete draw records presentation, **not** an authenticated receipt. Protect terminal scrollback and redirects. Reconnecting the same live host may show an unconfirmed result again; starting another CLI process does not reconnect it.

### Output, cancellation and exit

`--json` emits bounded default-redacted task events followed, on normal delivery, by a safe result record containing run ID, revision, status and counters. Exact local questions and necessary review fields go to stderr, not JSON exports; they may contain sensitive data and should not be captured as diagnostics. Raw checkpoints, native history and owner tokens are not exported. Plain output includes the final response and actual task status. Missing measurements remain unavailable rather than zero or Pass.

If a task fails because a confirmed model reply could not be used for validation, plain output says `Reason: Validation returned an invalid result.` The final JSON record for this failure includes `"stop_reason":"validation_invalid_result"` without the raw reply. A low but valid score follows the task’s configured completion policy instead. If the effect is uncertain, inspect the run before taking further action; do not retry based on exit code `1` alone.

| Exit code for `task run` / `task resume` | Meaning |
| --- | --- |
| `0` | Completed |
| `1` | Failed, Cancelled, Incomplete, LimitReached or RecoveryRequired |
| `2` | Configuration, validation, storage, usage or command I/O error |
| `3` | An exact acknowledged prepared pause was confirmed in a surviving backend; later resume still requires validation and fresh review |

`list`, `show` and `cancel` check the current source-aware namespace and the exact compatible legacy typed namespace without constructing providers or converting stored finite limits. They report command/config/storage success separately from the task's status. A successful remote `cancel` records a request, not remote termination. Its receipt distinguishes `requested`, `acknowledged` and `already_terminal`; store-only callers cannot certify live cleanup. Obtain the exact revision from an authorized observation rather than retrying arbitrary revisions after an error.

Ctrl+C or `/quit` during work requests shutdown and keeps polling the original operation and controls until their actual result or protected failure is returned. Completion can legitimately win a cancellation race. EOF withdraws input delivery; supported stop/fail policies or typed unavailable cleanup handle unserviceable volatile pauses without executing pending work. Broken output also closes ordinary callbacks rather than leaving them waiting. A slow consumer applies bounded backpressure during normal operation; once shutdown begins, display delivery is suppressed/drained so it cannot block execution settlement. Interrupted output may therefore lack a final JSON record; the process reports its actual result through the exit code and a concise stderr diagnostic when available. A second Ctrl+C forces exit with cleanup explicitly unconfirmed. Timeout, drop and process termination never prove rollback or exactly-once external effects.

### Storage and restart limits

No-storage and retained in-memory runs can complete or pause/resume in the same process. `task list/show/cancel` instead open an **existing configured SQLite task journal** through an authorized agent/actor/configuration scope, without constructing providers, reading provider credentials, starting MCP/spawner services, adopting an owner or consuming a pending decision. File/Redis session snapshots are not task journals. A different actor/configuration is not a substitute for the original scope. Storage paths keep their existing interpretation; relative skill/child definitions use the agent YAML's base directory.

The declarative scope includes the normalized agent declaration and loaded skills. Execution verifies the definitions actually prepared by the builder rather than trusting a filename or an independent reread. This namespace is not caller authentication, opaque implementation binding or reconstruction authority. Protect the configuration and database using the host's normal access controls.

For configured restart, set `autonomy.restoration_timeout_ms` to a positive whole-millisecond bound and enable `autonomy.persistence` with file-backed SQLite. The timeout bounds each capture, restoration and review transaction and is conservatively charged in full; it is not a cumulative task limit or a human response timeout. Keep the same compatible YAML, loaded definitions, working directory and actor. See [configured process restart](@/docs/task-autonomy.md#configured-process-restart).

`task resume` requires the exact observed revision. It reconstructs the prepared work, asks for a fresh restoration review, then separately services the original pending question or approval. `run agent.yaml` also uses `resume_on_start` to select one compatible prepared task before new chat. It does not choose among multiple candidates, adopt an owned task or replace saved context with new `--context` input.

`cancel` remains a provider-free request. After an acknowledged cancellation request on a prepared pause, `cleanup` explicitly prepares the configured components and performs typed retirement without model/tool execution. `recover` is for interrupted preparation: it requires the observed revision, an explicit reason, a free process lease and unchanged safe state. `resume-prepared` returns a prepared revision requiring a later resume/review; `cancel-prepared` preserves an existing cancellation request and performs cleanup after reconciliation. A reason or process death alone cannot clear unknown task effects. Cleanup/recovery report command success separately from business completion.

Session `/save`/`/load` does not reconstruct tasks. In-memory journals, arbitrary in-flight stack restoration, automatic abandoned-owner takeover and inferred MCP server state remain unsupported restart paths. Existing invocation deadlines and current automatic policy still apply after human review.

The `eval` command also accepts typed `!task` steps and task assertions through the configured controller. Stock integrations use this CLI directly; domain suites with named Rust adapters use the fixed host route documented by the mocked helper. Report schema 3, foreground participant controls, migration and timeout/cleanup behavior are described in [task evaluation](@/docs/evaluation.md#development-task-evaluation-foundation). Custom host executables can install the same domain bindings with `EvalHost`; the helper's fixed marker is not a plugin loader. See the [task walkthrough](@/docs/task-autonomy.md). These evaluation features do not install default production task reconstruction.

## Eval Options

| Flag | Description |
| ---- | ----------- |
| `-a, --agent <YAML>` | Agent config YAML. Overrides suite `agent`. |
| `-s, --scenarios <FILE>` | Scenario suite YAML or JSONL file. |
| `-o, --output <DIR>` | Output directory. Default: `./eval_results`. |
| `-i, --id <ID>` | Run one scenario ID. Repeatable. |
| `-t, --tags <TAG>` | Run scenarios matching tags. Repeatable. |
| `--tag-mode <MODE>` | Match `all` or `any` selected tags. Default: `any`. |
| `--language <LANG>` | Run only scenarios for a language. Repeatable. |
| `--retries <N>` | Override retry count. |
| `--timeout <MS>` | Override per-turn timeout in milliseconds. |
| `--parallel <N>` | Run up to N scenarios concurrently. Requires `isolation: scenario` and no `env` overlays. |
| `--fail-fast` | Stop after first failed or errored scenario. Runs serially. |
| `--junit` | Write `junit.xml`. |
| `--json` | Print `summary.json` to stdout. |
| `--observability` | Attach a safe default observability overlay when the suite does not define `observability:`. |
| `--dry-config-check` | Validate the suite and referenced agent without selecting scenarios, constructing providers, or writing reports. |
| `--record <FILE>` | Explicitly authorize real LLM calls and append synchronized cassette JSONL records. The destination is opened before provider calls. |
| `--replay <FILE>` | Replay exact alias, model, and request-hash matches from a cassette. A missing match is an error. |
| `--real-llm` | Explicitly authorize real LLM calls even when the suite declares another fixture mode. |

Example:

```sh
cargo run -p ai-agents-cli -- eval \
  --agent examples/yaml/basic/simple_chat.yaml \
  --scenarios examples/eval/mocked/basic/simple_chat_mocked.yaml \
  --output target/eval/mocked/basic/simple_chat_mocked
```

Exit codes: `0` all non-skipped scenarios passed, `1` one or more scenario assertions failed or errored, `2` suite parsing, fixture setup, or runtime setup failed before a useful result was produced.

With observability enabled, inspect `provider_usage` in `eval --json` or `summary.json`. The configured `run` JSON report covers blocking and streaming turns. In a development checkout, `summary.md` groups the same observed calls by Agent and Judge, and separately by Provider and Simulation. Compare `priced` with `calls` before reading an estimate. The [known component subtotal](@/docs/yaml-reference.md#usage-fields) can overlap the estimate. Do not add the two amounts.

### Eval suite shape

A suite can be a YAML file with `name`, optional `agent`, `settings`, `fixtures`, and `scenarios`, or a JSONL file where each row becomes one one-turn scenario. The YAML format is the most expressive form:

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
    tags: [basic, smoke]
    turns:
      - input: Hello
        assert:
          response_not_empty: true
          response_contains: "Hello"
```

The runner supports mocked, replayed, recorded, and real LLM modes, mock tools, a lightweight HTTP mock server, context fixtures, blocking and streaming turns, response/state/context/metadata/tool/facts/relationship/persona/orchestration/observability assertions, composite `all`/`any`/`not` assertions, optional judge assertions, retries, filtering, fail-fast, and report output. See [Evaluation](@/docs/evaluation.md) for use-case guides such as record/replay cassettes and live LLM checks.

Implementation notes:

- Fixed suite and assertion objects reject unknown fields. Empty assertion trees, empty assertion collections, nonnumeric values used with numeric bounds, and filters that select zero scenarios are configuration or assertion failures rather than successful no-op runs.
- A suite cannot authorize its own `real` or `record` mode. Use `--real-llm` or `--record` explicitly; without those flags no real provider is constructed.
- `settings.parallel` and `--parallel` run scenario-isolated suites concurrently. `fail_fast`, `env` overlays, and unsupported isolation modes force serial execution or configuration errors. Attempts without env overrides can run together, while an env-mutating attempt has exclusive process-environment access until restoration completes.
- Suite-level `observability:` is honored. CLI `--observability` creates a safe default overlay under the eval output directory.
- `turn.stream: true` uses the complete runtime event stream and evaluates the authoritative final response content and metadata. Record mode rejects streaming before invoking the provider because atomic stream recording is not implemented.
- `fixtures.mock_server.enabled: true` starts a local HTTP server and injects `mock_server.base_url` into runtime context.
- `settings.redact_outputs: true` stores `[redacted]` for input, response, and string assertion details, and default JSON/JSONL reports omit raw `TurnEvidence` and response metadata.
- `--tag-mode` must be `any` or `all`; invalid values exit with code `2`.

---

## Run Options

| Flag                      | Description                                                  |
| ------------------------- | ------------------------------------------------------------ |
| `--stream`                | Request [streaming](#streaming) on a supporting backend |
| `--show-tools`            | Show tool activity; see [how to interpret it](#example-session) |
| `--show-state`            | Display the current state in the prompt and show transitions |
| `--show-timing`           | Show elapsed time for each LLM response                     |
| `--no-builtins`           | Disable built-in REPL slash commands                         |
| `--welcome <msg>`         | Override the YAML metadata welcome message                   |
| `--hint <text>`           | Add a startup hint (can be repeated)                         |
| `--context <KEY=VALUE>`   | Inject a runtime context value (repeatable, supports dotted paths) |
| `--context-file <PATH>`   | Load runtime context from a JSON file                        |
| `--actor <ID>`            | Set the startup actor for cross-session memory. With `from_context`, [ordinary chat resolves the current ID](@/docs/compatibility.md#turn-preparation) from context. This flag grants no cleanup permission. |
| `--attachment-store NAME=DIR` | CLI binary: bind a matching external image policy to an existing private directory for interactive use. Cannot be combined with `--allow-session-cleanup`. |
| `--allow-session-cleanup` | CLI binary: explicitly authorize `/cleanup` for this trusted local SQLite agent and startup `--actor` only. Requires builtins and excludes repository hosts, task restoration and persistent image sessions. |
| `--plain`                 | Force plain line REPL even on interactive TTY                |
| `--theme <name>`          | Color theme (one-dark, catppuccin-mocha, dracula, tokyo-night, vscode-dark, nord, gruvbox-dark, one-half-light, github-light) |

The local operator must control the configuration, database and startup arguments. An actor ID is not authentication. For a shared service, bind an authenticated host scope rather than allowing users to choose launch arguments. Older binaries may run database-wide cleanup.

### Examples

Basic interactive session:

```sh
ai-agents-cli run agent.yaml
```

Stream tokens with tool visibility:

```sh
ai-agents-cli run agent.yaml --stream --show-tools
```

Full debug mode — see everything:

```sh
ai-agents-cli run agent.yaml --stream --show-tools --show-state --show-timing
```

Override the welcome banner and add hints:

```sh
ai-agents-cli run agent.yaml --welcome "Welcome to the demo!" --hint "Try: hello" --hint "Try: /state"
```

---

## Context Injection

Agents that declare `context.user.type: runtime` need context values at startup.
The CLI provides two ways to inject them.

### Via command-line flags

```sh
# String values
ai-agents-cli run agent.yaml --context user.id=customer_123 --context user.name=Jane

# Numeric and boolean values (auto-detected)
ai-agents-cli run agent.yaml --context user.tier=3 --context user.verified=true

# JSON object value
ai-agents-cli run agent.yaml --context 'player={"id":"p1","name":"Hero"}'
```

### Via JSON file

```sh
ai-agents-cli run agent.yaml --context-file ./test_context.json
```

The JSON file must contain a top-level object:

```json
{
  "user": {
    "id": "customer_123",
    "name": "Jane",
    "language": "ko"
  }
}
```

Both flags can be combined. `--context` values override `--context-file` values when keys conflict.

---

## REPL Commands

Once inside the REPL, these slash commands are available (unless `--no-builtins` is set):

| Command              | Description                                                          |
| -------------------- | -------------------------------------------------------------------- |
| `/help`, `?`         | Show available commands                                              |
| `/reset`             | Clear memory and reset state, keeping the existing context |
| `/new` | Start a [new conversation](#new-conversation) and discard unsaved history (development only) |
| `/session info` | Show the current conversation ID, generation, storage binding and retained message count (development only) |
| `/state`             | Show current state machine state                                     |
| `/history`           | Show state transition history                                        |
| `/info`              | Show agent name, version, skills, spawned agents                     |
| `/memory`, `/mem`    | Show retained conversation estimates and the optional memory budget, not provider usage. Actor facts and relationships are separate estimates. |
| `/context`           | Show all current context values                                      |
| `/context set <key> <value>` | [Set a dotted path](#context-writes) in the plain REPL |
| `/context unset <key>` | Remove a literal top-level key in the plain REPL |
| `/save [name]`       | Save session (parent + all spawned agents). Default name: `default`  |
| `/save self [name]`  | Save parent session only                                             |
| `/save agent <id>`   | Save one spawned agent's session                                     |
| `/load [name]`       | Load session (parent + restore spawned agents)                       |
| `/load self [name]`  | Load parent session only                                             |
| `/load agent <id>`   | Load one spawned agent's session                                     |
| `/sessions`          | List saved sessions                                                  |
| `/sessions --actor <id>` | List sessions for an actor (requires `SessionFiltering`; SQLite among built-ins) |
| `/sessions --tag <tag>` | List sessions matching a tag (requires `SessionFiltering`; SQLite among built-ins) |
| `/cleanup`           | Ordinary session cleanup requires `--allow-session-cleanup` and the original startup actor. Switching actors does not transfer the grant. Persistent images use their own authorized partition. |
| `/delete <name>`     | Delete a saved session                                               |
| `/actor`             | Show current actor ID                                                |
| `/actor set <id>`    | Select an actor for cross-session memory without clearing shared conversation history |
| `/actor facts [cat]` | Show facts for the current actor, optionally filtered by category    |
| `/actor delete`      | Atomically delete current-actor data (requires `ActorDataDeletion`; SQLite among built-ins). If busy, wait for the active turn and that actor’s background writes to finish, then retry. |
| `/facts`             | Show all facts for the current actor                                 |
| `/facts extract [n]` | Extract from up to N recent messages in the current actor’s identifiable conversation span (default: 10) |
| `/relationship`, `/rel` | Show current actor relationship dimensions                       |
| `/relationship events` | Show notable relationship events for the current actor             |
| `/relationship actors` | Show actors with loaded relationship state                         |
| `/relationship set <dimension> <delta> [reason]` | Manually update `agent_to_actor` relationship dimension |
| `/relationship setp <perspective> <dimension> <delta> [reason]` | Manually update `agent_to_actor` or `perceived_actor_to_agent` |
| `/quit`, `/exit`     | Exit the REPL                                                        |

`/quit` and `/exit` always work, even when builtins are disabled.

### Set and remove context values {#context-writes}

**Development checkout.** In a disposable plain session with builtins enabled, try these commands. Use synthetic values because `/context` prints the current context.

```text
/context set preferences null
/context set preferences.color 7
/context
/context set preferences {}
/context set preferences.color 9
/context unset preferences.color
/context
```

The first nested write reports an error and leaves `preferences` null. Replacing the parent with `{}` explicitly discards its old value. The next write prints `Set: preferences.color`. The unset command looks for the literal top-level key `preferences.color`, so the nested color remains 9. To remove the whole object, use `/context unset preferences`.

At startup, the CLI applies `--context-file` entries before `--context` arguments. If the file sets `item` to a string, `--context item.total=42` fails before chat. Supply an object or omit the parent to let the runtime create it. See [Rust context writes](@/docs/rust-api.md#context-writes).

### Start a new conversation {#new-conversation}

**Development checkout only, not the published 1.3 CLI.** In plain mode or the TUI, finish pending work and decisions first. Use `/save` before switching if you want to keep unsaved history. Then type these commands separately:

```text
/session info
/new
/session info
```

The ID and generation change, storage binding reads `no`, and the message count starts at zero. A binding means a named save or load was acknowledged, not that every change is saved or the record still exists. `/sessions` lists stored conversations. `/new` does not save, overwrite or delete them. It clears the TUI's previous conversation view, not your terminal's scrollback.

Unlike `/reset`, `/new` reloads `per_session` sources. This can run configured callbacks or file and HTTP requests. The command does not submit a chat turn. It discards temporary image choices and injected context, including `--context` overrides. If a required runtime key has no default, use a [Rust host that supplies the new values](@/docs/rust-api.md#new-conversation) or restart with the required input. A failed switch leaves the old conversation available.

A new conversation is not a logout. The explicit actor, authorized long-term memory and host limits remain. Use a separate runtime for independent users or registered child agents. Finish or cancel an image draft or pending save before switching.

---

## Attach images during a conversation {#image-drafts}

Use the 1.3 CLI, an interactive input **and** output terminal, enabled builtins and an image-capable OpenAI Chat Completions or Responses model. Add [image limits](@/docs/yaml-reference.md#image-policy) to a trusted agent definition. Start `ai-agents-cli run agent.yaml` as usual, or add `--plain` for a line terminal. The standard interactive host offers the configured default binding only. Repository and task restoration hosts do not automatically receive an image grant. Task controls, questions, approval responses and pipes are not image input.

For a [save and restart walkthrough](@/examples/_index.md#yaml-session), copy `examples/yaml/session/pictures.yaml` and two non-sensitive PNGs into a fresh private directory.

**TUI:** type `@` and press Tab at the insertion point, enter a relative filename and press Enter. Tab in the file prompt lists matching files in the working directory or completes a unique match from the bounded candidate list. A supported terminal may paste a dropped path as a candidate; confirm it before reading. Use Alt+A for a separate image command line while editing, or Ctrl+V if your terminal delivers it to the program. Backspace or Delete removes a neighboring chip. A typed `[Image 1]` is just text. Wait for acquisition to finish or press Esc to cancel. To replace a chip in place use Alt+A and `/replace 1 new.png`. Press Enter in the editor to submit, including an image-only turn.

**Plain or SSH:** paths are on the machine running the CLI. Start in the directory containing the images. For example, after a text exchange:

```text
/attach "before screen.png"
/attach after.png
/attachments
/compose Before: @image:1 After: @image:2 What changed?
```

Use the actual draft numbers. Only `/compose` interprets `@image:N`; place all attached items or `/detach ID` first. Repeated positions count against request limits. A regular question sends the listed originals first, in order, then your literal text. `/send` sends just the images. `/detach all` clears them. An unresolved failure blocks submission until corrected or explicitly dismissed with `/cancel-image`.

**Confirm disclosure.** Inspect the provider origin, model, retention, count and size. Type `/allow-image once CODE` or `/allow-image session CODE` with the fresh displayed code, or `/cancel-image`. Session permission is for this running session and binding, not permission to reselect earlier images. Original metadata can be shared. Retries and tool follow-ups can resend the images and incur charges. Queue or preparation rejection preserves the draft; after acceptance a failed or interrupted call may already have sent data. The CLI does not automatically submit it again.

**Sources.** Static PNG and JPEG files must match their extensions. Use relative regular files below the working directory, without parent traversal or symlinks. On Windows choose a file directly in the working directory. `/paste-image` requests encoded PNG on Linux with `/usr/bin/wl-paste` (Wayland) or `/usr/bin/xclip` (X11). There is no automatic clipboard polling. Where clipboard or terminal bindings are unavailable, use `/attach`.

`/attach-url https://example.org/photo.png` asks for separate permission to download. Confirm with `/fetch-image CODE`. Ordinary links are not fetched by the attachment editor. Acquisition allows public HTTPS on port 443, up to three same-host redirects, a 15-second overall deadline, uncompressed HTTP responses and a cumulative body limit no larger than the remaining original budget or 10 MiB. No arbitrary authentication headers or cookies are attached. Do not paste secrets or signed URLs into a terminal. The provider receives verified bytes, not an instruction to retrieve the URL. Explicit acquisition again can produce a different original.

`/images` shows retained originals and available URL candidates from successful model tool executions (a direct HTTPS link or a JSON `image_url` field). `/attach-url tool:N` selects a candidate for download review, not automatic execution. A tool result or a model suggestion alone never grants access. Existing model-requested network tools still use their own executor and approval policies.

**Reuse.** The default `turn` requires reattachment. With `retention: session`, use `/reuse ID` to add a previous original to the next draft. The existing model can suggest a number from the available positions; ignore it to decline or inspect `/images` if ambiguous. No extra classifier runs on each message. Use `/forget-images` to forget temporary selections and consent. Changing actors, resetting or restoring a session invalidates prior selections. Neither mode embeds originals in `/save`; text and generated descriptions can remain sensitive.

### Keep images across restarts {#saved-images}

Follow the [two-image walkthrough with `pictures.yaml`](@/examples/_index.md#yaml-session) to save two originals and send only the second after restart. Use the [persistent image policy](@/docs/yaml-reference.md#image-policy) with ordinary interactive chat, built-ins and a dedicated single-user SQLite database. The default `turn` and volatile `session` modes never save originals. `store.kind: session` stores originals as separate BLOBs in that database. For `kind: external, name: media`, create an empty private directory outside the model's tool roots and start with:

```sh
ai-agents-cli run agent.yaml --attachment-store media=./data/media
```

Use the same database and directory on every run. Keep the identity file, database and objects together in backups. Treat all of them as sensitive. The host must prevent concurrent replacement of the directory and enforce disk quotas. Do not mix old writers, copied databases, untrusted YAML or unrelated tenants in this local store. `/actor set` is not login.

1. Submit two images as above. Unsubmitted drafts, URL suggestions and cancelled edits are not saved. A committed user message can remain after generation fails.
2. Type `/save review`. Check the target, scope, original count, bytes, lifetime and replacement impact. Type `/save-confirm originals CODE`, `/save-confirm text CODE` or `/save-confirm cancel CODE` using the displayed code. Text-only replacement unlinks the old originals from this save. Errors never select text-only for you. This confirmation does not send anything to a model.
3. Restart, run `/load review` and `/images`. Loading the catalog does not read the originals or call a model. Select `/reuse 2` to load and verify the second original, then submit a new question and confirm the current destination. The CLI never rereads the old source path or URL. If an item is unavailable, attach it again or cancel.

**Saving while editing.** In Plain mode, if you submit A and then attach B, saving includes A but leaves B in `/attachments` for your next question. Finish or cancel any pending download or disclosure decision before saving. In the TUI, finish editing before using `Ctrl+S`; a blocked quick save leaves the draft intact. Loading another session invalidates old selections. Check `/images` for the current numbers after a load.

**Expired images.** `/images` can still show an expired entry. It is not a reuse candidate and does not count against the persistent count or byte limit. Attach and submit a new image to keep working. Review the number excluded before confirming: only live originals and their matching positions are saved. If all originals expired, or an unsaved original was lost, saving originals is blocked. Save text explicitly or cancel; nothing silently changes to text. If the selection changes during confirmation, review again.

**Parents and children.** Plain `/save` includes children; `/save self` and TUI `/save` target the current agent. Versioned child sessions are scoped by parent lineage and child registration ID. Full saves require compatible namespaced storage. Children commit independently before the parent; inspect partial results before retrying. A busy or unconfirmed save is not a reason to repeat the model request. Repository and configured task-restart hosts do not accept this CLI mode.

**Ordinary saves.** Plain `/save` commits the parent manifest before saving children individually. A partial-save warning means some children were not confirmed. Check each child and the parent on a copy before restoring the group; a previous child save may still be present. A slash-key child cannot be identified by a manifest name alone. Use [verified import](@/docs/rust-api.md#verified-legacy-import) before attempting group deletion.

**Older databases.** Back up the database and any external store together before upgrading. Child records from builds without parent lineage are not migrated automatically. Do not overwrite or delete an old group to repair a failed restore. If a versioned child is missing, Plain `/delete` retains the parent unless the store can confirm that exact child version was already unlinked. SQLite records this evidence when unlinking a child. After a partial deletion, retry the same group name on the same database; if the evidence is missing, keep the backup and investigate rather than deleting rows by hand. Use a fresh name for a legacy text session. On a dedicated local SQLite database, Plain `/delete` checks the agent and any children in the saved text manifest; TUI deletion targets the current agent only. Conflicting text and versioned records or an unverifiable target can block deletion. Check the database and agent rather than retrying under a different name.

`/forget-images` releases current selections and consent, not saved copies. `/delete` unlinks a save without expiring other saves in its child partitions. `/cleanup` expires sessions and retries reclamation of expired or unlinked objects in the authorized scope. SQLite requires a valid last save time and positive session TTL; omitted or legacy zero TTL does not expire a session. Shared originals remain while referenced and unexpired. Saving again does not renew an original's lifetime. Active reads can block writes or cleanup; release the selection before retrying. External storage cannot provide atomic `/actor delete`. Neither expiry nor unlinking guarantees physical erasure from files, journals or backups.

## TUI Mode

When running on an interactive terminal, the CLI launches a ratatui-based TUI with an alternate-screen interface.
Use `--plain` to skip the TUI and use the traditional line REPL instead.

### Task TUI {#development-task-tui}

This section describes version 1.3, not the 1.1.2 CLI. The TUI uses the same checked YAML/base-directory, actor scope, configured runtime/runner/store and controller as the plain REPL. `/task run [--profile ID] OBJECTIVE` starts explicit work; ordinary input can enter enabled state/selected-skill tasks without enabling provider token streaming. Omitted or disabled autonomy preserves ordinary chat.

`F10` toggles the task view: run/revision/status, readable objective/profile/stage, optional canonical todos, historical tri-state validation, domain progress/stagnation/replan observations, file or non-file artifact references, cumulative turn/LLM/tool/command usage with finite or unlimited allowances, and stored active-time/wall-expiry facts. An inherited wall expiry remains visible even without a task wall budget. `Ctrl+Up/Down` selects an observed run, and `Ctrl+PageUp/PageDown` scrolls its details. These are observations, not fresh completion proofs or UI-enforced clocks. Missing measurements remain unavailable, not zero or Pass. Authoritative final answers return to chat; hiding the task view does not cancel execution.

Pending decisions use the exact displayed task run/revision/request, or a distinct ordinary callback identity. Questions support declared choices, multiple selection and free text. Other typed decisions present their bound instructions for approval/rejection or argument changes, Continue, capacity revisions, stage/plan review, external signals, observations and installed-host restoration review. Use `PageUp/PageDown` to scroll long review text. `Esc` or the modal Cancel action hides a task decision without answering; `Ctrl+P` restores its draft. Select Use default explicitly when desired. A restoration review is separate from the original pending answer. Configured ordinary approval styles remain effective; they do not auto-approve required task reviews or override automatic policy denial.

The same `/task resume/cancel/stop/objective/limits` exact-target syntax remains available after hiding a modal. `/task list` and `/task show RUN` inspect observed session runs while idle, and actual foreground participants during work; the standalone CLI provides store-only journal management. New chat/run input does not replace retained work. Invalid or stale decisions are rejected without rebinding to a newer request, and actor/session mutations cannot replace a retained task.

The first `Ctrl+C` or `/quit` requests foreground shutdown and keeps polling the original operations. A second explicit quit forces exit with cleanup unconfirmed. Input loss closes ordinary callbacks and follows the task's existing unavailable policy. Cancellation requested, cleanup acknowledged, stored terminal metadata and protected recovery are distinct. Completion may win a cancellation race. Terminal restoration also runs on setup/draw/error paths, but never proves rollback or task cleanup.

Input and ordinary callback queues are bounded (16 and 32); display/control delivery uses bounded queues of 32. Tick/resize are coalesced by the event loop and log hints may be dropped under pressure. Chat history is display-only (up to 256 entries and 32 KiB content), previews and local task details are bounded, and truncation never changes the exact retained result or checkpoint. Local objectives, question/default text and host-selected review context are trusted UI data, not safe log/export payloads. JSON task snapshots retain default redaction. Slow or closed display delivery must not block shutdown settlement.

Session save/load does not reconstruct tasks. Configured `resume_on_start` restores through the same foreground driver, including fresh review before the original decision; embedding Rust hosts can use the configured or lower-level prepared reconstruction APIs. Low-level Rust TUI integrations now pass bounded `tokio::sync::mpsc::Sender` values to app/question/log constructors; modal constructors initialize review scrolling, while direct modal literals must include `review_scroll`.

### Layout

The TUI has four zones:

- **Status bar** (top) - agent name, version, current state, current actor ID, token budget percentage, thinking spinner
- **Chat area** (center) - scrollable message history with role-colored output, hint markers, and log cards
- **Input area** (bottom) - multi-line text input
- **Hint bar** (bottom line) - key bindings and contextual hints

### Side Panels

Toggle side panels with function keys:

| Key  | Panel   | Content |
| ---- | ------- | ------- |
| `F1` | Help    | Key bindings and command reference |
| `F2` | States  | State machine visualization |
| `F3` | Memory  | Token budget breakdown and compression stats |
| `F4` | Context | Current context values |
| `F5` | Tools   | Available tools and last call result |
| `F6` | Persona | Agent persona identity, traits, goals |
| `F7` | Facts   | Live actor facts when `memory.facts` is enabled and an actor is set |
| `F8` | Agents  | Spawned agents and orchestration status |
| `F9` | Relationship | Current actor relationship dimensions and notable events |

Press the same key again to close a panel. Press `Esc` to close all panels.

### Key Bindings

| Key             | Action |
| --------------- | ------ |
| `Enter`         | Send message |
| `Ctrl+C`        | Request shutdown and await settlement; a second quit forces exit with cleanup unconfirmed |
| `Ctrl+L`        | Clear chat display |
| `Ctrl+S`        | Quick save session |
| `PageUp/Down`   | Scroll chat history |
| `Esc`           | Close completion/panels or hide a task decision/display without approval or cancellation |
| `F1` - `F9`     | Toggle side panels |
| `F10`           | Toggle task evidence/todo/validation/artifact view |
| `Ctrl+P`        | Reopen the exact pending decision and draft |
| `PageUp/Down` in modal | Scroll local review text |
| `Ctrl+T`        | Cycle color theme |
| `/`             | Start a slash command (opens completion popup) |

### Chat Display

The chat area renders messages with role-specific styling:

- **You:** - cyan, bold prefix
- **Agent:** - white, bold prefix, continuation lines indented
- System messages - yellow, no prefix (welcome banner, state transitions, errors)
- Hints - italic with `>` prefix, visually distinct from system messages
- Log cards - dim gray, shown when tracing events are captured (see below)

Startup hints defined in `metadata.cli.hints` or via `--hint` are grouped into a single block with `>` markers so they stand out from the conversation.

Agent responses with multiple paragraph breaks are normalized - consecutive blank lines are collapsed to at most one, and trailing whitespace is trimmed.

### Log Rendering

In TUI mode, tracing output is captured and rendered as dim log cards in the chat timeline instead of writing raw text to the terminal.
The default level is WARN. Set `RUST_LOG=info` or `RUST_LOG=debug` for more detail.

### Themes

The TUI ships with 11 color themes. Use `--theme` to select one:

```sh
ai-agents-cli run agent.yaml --theme one-dark
ai-agents-cli run agent.yaml --theme catppuccin-mocha
```

Available themes: `dark` (default), `one-dark`, `catppuccin-mocha`, `dracula`, `tokyo-night`, `vscode-dark`, `nord`, `gruvbox-dark`, `light`, `one-half-light`, `github-light`.

Set a default theme in YAML:

```yaml
metadata:
  cli:
    theme: one-dark
```

Press `Ctrl+T` in the TUI to cycle through themes at runtime.
The `dark` and `light` themes use standard ANSI colors and work on all terminals.
All other themes use exact RGB colors for consistent appearance across modern terminals.

### Command Completion

When you type `/` in the input area, a floating completion popup appears above the input showing all available slash commands with descriptions. Type more characters to filter the list. Use `Up`/`Down` to navigate, `Tab` to fill the selected command, `Enter` to fill and execute, or `Esc` to dismiss.

### Streaming

For a [JSON proposal](@/docs/yaml-reference.md#json-proposals), configure `tool_choice: none` on the primary model. An empty tool grant can still produce a denied request and a follow-up model call on prompt-compatible providers. An explicit choice can delay the first visible text while the runtime checks the decision. See the [ordinary event stream contract](@/docs/rust-api.md#ordinary-stream-inputs).

`--stream` requests streaming; it cannot add streaming to a backend. The `deepseek` and `phind` presets reject direct token streaming and [fallback from a failed stream](@/docs/providers.md#streaming-and-fallback). For blocking chat, omit the flag and make sure `metadata.cli.streaming` is not enabled.

On a streaming text path, provisional tokens appear in the chat area. [Buffered decisions](@/docs/rust-api.md#streaming), including explicit `tool_choice`, can deliver committed text in one chunk. The finalized response becomes the authoritative stored message, replacing the preview when output processing, reflection, or a committed transition changed the text. If the event stream ends without a final response or terminal error, the CLI and TUI report an incomplete-stream error instead of treating provisional content as completed; the TUI also clears its preview and active tool state. Pressing Esc while a turn is active abandons that turn's local display and clears the spinner, preview, and active tool state. It does not cancel the spawned runtime/provider request, but later events from the abandoned turn are ignored and cannot overwrite or clear a newer turn.

### `ask_user` behavior

The CLI installs a question handler for the `ask_user` tool:

- Plain REPL - prints the question and numbered options, then reads from stdin.
- TUI - shows a modal that supports single-choice options, multi-select, free-text input, and configured defaults. Cancel or Esc submits no explicit selection, so the configured default is used when present; otherwise the response is unanswered/unavailable.
- Non-interactive fallback - if stdin is not interactive, the tool uses its configured `default` when present or returns an unavailable-style result.

This is separate from HITL approval. HITL approves risky actions. `ask_user` is for normal clarification or preference questions inside the conversation flow.

### `command` behavior

The CLI installs a `ProcessCommandRunner` for the `command` tool when an agent is built through `ai-agents-cli`.

- The tool runs argv-based processes, not a shell.
- stdin is closed by default.
- output is bounded by policy and tool limits.
- the working directory must match `tool_security.tools.command.working_dirs`.
- exact argv allowlists such as `allowed_commands` are checked before the process starts.

If an agent is loaded by another host that does not install a command runner, the shared executor returns an explicit unavailable result instead of trying to spawn a process.

### Plain Mode Fallback

The plain REPL is used automatically when stdout is not a terminal (piped input, CI).
Force it with `--plain`:

```sh
ai-agents-cli run agent.yaml --plain
echo "hello" | ai-agents-cli run agent.yaml --plain
```

---

## CLI Metadata in YAML

Set CLI defaults in `metadata.cli`. For example, `--stream` enables streaming, but omitting it does not disable streaming enabled by the file.

```yaml
name: DemoAgent
system_prompt: "You are a helpful assistant."
llm:
  provider: openai
  model: gpt-6.1-terra
  protocol: responses
  reasoning_effort: low

metadata:
  cli:
    welcome: "=== Welcome to DemoAgent ==="
    hints:
      - "Try asking about the weather"
      - "Type /help for commands"
    streaming: true
    show_tools: true
    show_state: false
    show_timing: true
    prompt_style: with_state          # "simple" or "with_state"
    disable_builtin_commands: false
```

### Metadata fields

| Field                      | Type       | Description                              |
| -------------------------- | ---------- | ---------------------------------------- |
| `welcome`                  | string     | Banner printed when the REPL starts      |
| `hints`                    | list       | Helpful tips shown after the banner      |
| `streaming`                | bool       | Enable streaming by default              |
| `show_tools`               | bool       | Show tool calls by default               |
| `show_state`               | bool       | Show state transitions by default        |
| `show_timing`              | bool       | Show response times by default           |
| `prompt_style`             | string     | `"simple"` or `"with_state"`             |
| `disable_builtin_commands` | bool       | Disable slash commands except `/quit`    |
| `theme`                    | string     | Color theme name (see Themes section)    |
| `hitl.style`               | string     | CLI approval style: `prompt`, `auto_approve`, or `auto_reject` |
| `hitl.show_context`        | bool       | Show approval arguments in the prompt    |

---

## Example Session

**Illustrative output · `run` with `--plain --stream --show-tools`.** Try the [tools example](@/examples/recipe-use-tools.md). Startup, diagnostics and provisional tool JSON are omitted. A live run sends data to the configured model and can incur charges. The model may also answer without a call.

```text
You > Use the calculator for 24 * 17.
[Tool: Calculator (call_1) requested]
[Tool: Calculator (call_1) ok]
24 * 17 = **408**.
Agent (authoritative final): 24 * 17 = **408**.
```

Streamed text has no `Agent:` prefix. With prompt-based tool selection you may see the model’s proposed JSON before any tool runs. If the preview diverges from the final response, use `Agent (authoritative final):` rather than the preview. Match requests to `ok` or `failed` results by call ID within a batch. Events may be delivered after the batch completes. A request without a result does not establish execution or rejection.

**`Tools used:` is not proof of success.** Streaming lists calls not already displayed; the non-streaming list can include failed or rejected requests. Check [execution assertions](@/docs/test-and-observe.md#choose-the-evidence-that-proves-the-behavior) and the actual file or service state. A delegated reply can identify the participant with `[Delegated to …]`.

**Illustrative prompts · `--show-state`.** Read the current state in the prompt. The CLI shows `[State: working]` if the previous state is unknown, and `[State: idle -> working]` when both states are available.

```text
[idle] You > start a new task
[working] You > done
[idle] You >
```

> **Tip:** In TUI mode, the same commands work as slash commands in the input area.
> Press `F1` for the help panel with all key bindings.

---

## Environment Variables

Check the credential for each configured [provider and endpoint](@/docs/providers.md#overview). Local Ollama uses no key. Compatible servers can use a dedicated variable named by `api_key_env`. Setting a key does not verify model access.

| Provider          | Environment Variable     |
| ----------------- | ------------------------ |
| OpenAI            | `OPENAI_API_KEY`         |
| Anthropic         | `ANTHROPIC_API_KEY`      |
| `anthropic-compatible` | Optional via `api_key_env` |
| Google (Gemini)   | `GOOGLE_API_KEY`         |
| DeepSeek          | `DEEPSEEK_API_KEY`       |
| Groq              | `GROQ_API_KEY`           |
| xAI (Grok)        | `XAI_API_KEY`            |
| Mistral           | `MISTRAL_API_KEY`        |
| Cohere            | `COHERE_API_KEY`         |
| [Phind (legacy)](@/docs/providers.md#phind) | `PHIND_API_KEY` |
| OpenRouter        | `OPENROUTER_API_KEY`     |
| Ollama            | *(none — runs locally)*  |
| Ollama Cloud      | `OLLAMA_API_KEY`         |
| `openai-compatible` | Optional via `api_key_env` |

Example with OpenAI:

```sh
export OPENAI_API_KEY=sk-...
ai-agents-cli run agent.yaml --stream
```

You can also use a `.env` file or your shell's secret manager — the CLI reads standard environment variables through `std::env`.

### Tracing / Logging

The CLI initializes `tracing-subscriber` with `RUST_LOG` support.
In plain mode, logs go to stdout as usual.
In TUI mode, logs are captured via a channel-based layer and rendered as dim cards in the chat area (default level: WARN).

```sh
# Plain mode
RUST_LOG=info ai-agents-cli run agent.yaml --plain

# TUI mode (default WARN, override with RUST_LOG)
RUST_LOG=info ai-agents-cli run agent.yaml
RUST_LOG=ai_agents=debug ai-agents-cli run agent.yaml
```

---

## Next Steps

- **[YAML Reference](@/docs/yaml-reference.md)** — full spec for agent definition files
- **[Rust API](@/docs/rust-api.md)** — embed agents in your own Rust application
- **[LLM Providers](@/docs/providers.md)** — detailed setup for the provider presets
