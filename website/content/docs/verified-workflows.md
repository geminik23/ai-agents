+++
title = "Run the flagship examples"
weight = 30
template = "docs.html"
description = "Manage an order, repair a repository in the Linux CLI, or compare sources. Check the result independently of the model’s answer."
[extra]
group = "run"
lookup = [
  { anchor = "repair-a-repository-in-the-linux-cli", terms = "coding|repair", note = "Inspect a diff and rerun a test on Linux.", priority = 2 },
  { anchor = "manage-an-order", terms = "order|shop", note = "Check the same order ID after approval or rejection.", priority = 2 },
  { anchor = "research-change-the-question-not-the-corpus", terms = "research|corpus", note = "Compare cited sources with a Rust host.", priority = 2 },
]
+++

**Try it yourself · 1.3 checkout.** [Manage a demo order](#manage-an-order), [repair a repository on Linux](#repair-a-repository-in-the-linux-cli) or [compare cited sources with a Rust host](#follow-a-reference-in-the-current-source-checkout). The supplied live configurations send data to a model provider and may incur charges.

**Reproduce a comparison · pinned checkout.** The [scripted repair](#coding-what-happens-after-a-test-fails) and [fixed catalog checks](#research-change-the-question-not-the-corpus) need no model key. The optional live research session is separate.

## Manage an order

Use the **source checkout containing `examples/rust/order-resolution/agent.yaml`**, Python 3.11+ and a configured model. The historical checkout below is only for the recorded Coding and Research comparisons.

```sh
python3 examples/rust/order-resolution/shop_demo.py --session-dir target/order-session
```

The server needs only Python and stores orders in memory. In another terminal at the checkout root, prepare the MCP adapter:

```sh
python3 -m venv target/order-venv
. target/order-venv/bin/activate
python -m pip install -r examples/rust/order-resolution/requirements.txt
export ORDER_SESSION_FILE="$PWD/target/order-session/customer.json"
```

If you started the shop with a different `--session-dir`, use the absolute path it printed for `ORDER_SESSION_FILE`. Keep that session file private. Set `OPENAI_API_KEY` for the supplied model. The conversation and synthetic order details go to OpenAI and can incur charges. With the virtual environment still active, run:

```sh
cargo run -p ai-agents-cli -- run examples/rust/order-resolution/agent.yaml --plain
```

Ask for a catalog, order two different items and inspect the new order. Note its ID, lines and total. Request a replacement, decline that write and ask to read the same ID again. Check that the original lines are still there.

Request a fresh proposal. Approve only the exact change you want. Compare the new lines and total with a fresh read of the same ID, then try a separately reviewed cancellation. If a response is lost, look up the proposal receipt before doing anything else. Don’t resubmit to find out what happened.

A price quote, an approval, and a confirmed order are different results. The demo API updates synthetic inventory. It makes no payments or shipments; stopping the server discards its state.

**Earlier verified conversation (before the Terra migration):** the previous OpenAI configuration placed an $8.50 order, read it back, replaced one item (new total $10.00), then cancelled the same order. Each write went through a separate CLI approval. On the final question the agent made another HTTP GET and reported `Cancelled`. The model and HTTP calls were live; the shop and inventory were synthetic. A separate deterministic regression covers rejection, stale proposals and duplicate submission.

**If stock changes during approval:** the shop rejects the old proposal without applying it. The adapter then reads the current stock and, for an existing order, its current state. The previous quantity and price are not a new offer. If the refresh fails, the agent can report the rejection but not a current availability figure. To exercise this case separately with the real model, run `python examples/rust/order-resolution/tests/live_conversation.py --openai --stale-review` in the adapter environment (paid API call).

## Repair a repository in the Linux CLI

A function merges overlapping ranges. When it sees `(2, 4)` inside `(1, 10)`, it shrinks the existing range instead of keeping the larger end. Ask the agent to reproduce the bug, fix it and prove the repair. You’ll try the same request in two fresh copies, changing one policy between sessions.

**Before you start:** use Linux with the [1.3 CLI and matching source checkout](@/docs/getting-started.md#installation), rustup with Rust 1.97.0 active, and working bubblewrap (`bwrap` with user namespaces). The checkout supplies a sample project and the complete agent YAML. You don’t need Python or the separate examples workspace build for this exercise.

The current YAML uses GPT-6.1 Terra with the [OpenAI Responses API](@/docs/providers.md#openai-responses-development). The recorded comparison below is not a benchmark of that model. Set `OPENAI_API_KEY` in your environment and check that you have access to the model named in the file. Both sessions can send source, conversation and test output to the provider and incur charges, including for completion checks. Use only the disposable projects below.

### Prepare two clean copies

Start in the **1.3 framework root**, not the historical checkout used for the developer regression. Keep the same shell open. Each parenthesized command below changes directory only for that command.

```sh
lab=$(mktemp -d) &&
sample="$PWD/examples/rust/code-agent/repair-eval/fixture" &&
cp -R "$sample" "$lab/ask" &&
cp -R "$sample" "$lab/continue" &&
cp examples/yaml/code-agent/repository.yaml "$lab/ask.yaml" &&
printf 'Lab directory: %s\n' "$lab"
```

If no lab directory is printed, stop and check your working directory. Otherwise, open `ask.yaml` in the printed directory. Under `states.states.repository.autonomy`, add `max_turns` and `max_llm_calls` beside the existing `mode`. Keep the rest of the file, including `validation`, `completion` and `premature_finish`. This is an excerpt showing the indentation:

```yaml
        mode: state_until_exit
        max_turns: 4
        max_llm_calls: 24
```

The original example has no explicit cumulative turn or model-call limit. Without host ceilings those counts are unbounded. These [practice limits](@/docs/configure-autonomy-task.md#set-limits-before-a-live-run) apply to each task, not the entire bill.

Save the file, then make the second configuration:

```sh
cp "$lab/ask.yaml" "$lab/continue.yaml"
```

In `continue.yaml` only, replace `action: ask_user` under `premature_finish` with `action: continue`. Leave `on_unavailable: stop` unchanged. Check both configurations from the directories they will operate on:

```sh
(cd "$lab/ask" && ai-agents-cli validate "$lab/ask.yaml")
(cd "$lab/continue" && ai-agents-cli validate "$lab/continue.yaml")
```

### Ask for guidance after a failed check

```sh
(cd "$lab/ask" && ai-agents-cli run "$lab/ask.yaml" --plain)
```

Check the directory in the sharing prompt. Enter `yes` only if it points to the disposable `ask` copy and you consent to sharing it. At `You >`, enter this request:

```text
Repair the failing acceptance suite by editing only src/lib.rs. The completion criterion is a passing cargo test --locked --offline --test acceptance on the fixed source (expected test: contained_then_overlapping). Use the full suite, not a filter. First reproduce the bug with that command. After the first failure, return a short failure report immediately, without other tools in that turn. When asked to continue, read the file, apply the fix and verify it.
```

Unlike [the tutor](@/docs/configure-autonomy-task.md), this agent uses `run` rather than `task run`. Its `repository` state starts a task from your message. The YAML names the completion check `work`; the CLI’s repository host supplies `repository.receipts`. For this request, an explanation of the failure is not a repair. The host looks for an applied edit and a matching test pass on the current source.

At `Reply >`, review the proposed command, working directory and named test. Approve with `yes` only if they match your request. If the agent reports the failure and tries to finish, look for `Question: Completion is not proven`. Enter `stop` at that question. Look for a `Task` line ending in `Incomplete`. At `You >`, enter `/quit`.

The request asks for a failure report first so you can observe the decision at the end of that turn. `ask_user` applies when the agent tries to finish early, not on every failed command. An edit approval prompt is **not** the guidance question. If an edit appears first, you can enter `stop` there, but that does not demonstrate the guidance policy.

### Allow another work turn

Start the untouched second copy, review the sharing prompt again and enter the **same request** at `You >`:

```sh
(cd "$lab/continue" && ai-agents-cli run "$lab/continue.yaml" --plain)
```

If the same completion check is unmet, `continue` allows another work turn. It does not [approve tools](@/docs/control-execution.md#understand-the-execution-boundary). Review the proposed `src/lib.rs` edit and the later test command separately. Reject unexpected changes with `no`. Look for the `Task` line: `Completed` means the configured checks passed. Once back at `You >`, enter `/quit`.

### Verify the repair yourself

Compare each copy with the original. A difference makes `diff` return 1; inspect the output before running any changed code.

```sh
diff -ru --exclude=target "$sample" "$lab/ask"
diff -ru --exclude=target "$sample" "$lab/continue"
```

If you stopped before any edit, the first comparison should be empty. For a successful repair, expect a change to `src/lib.rs` and unchanged tests. Only after reviewing and trusting the changes, rerun the suite yourself. This command runs directly on your machine, outside the CLI’s review controls.

```sh
(cd "$lab/continue" && cargo test --locked --offline --test acceptance)
```

Look for `contained_then_overlapping ... ok` and all four tests passing. A green result from before the last edit doesn’t verify the current source. Your independent rerun checks the files; it doesn’t retroactively provide evidence to a finished task.

If the tests passed but the task stopped at `LimitReached`, the status alone does not tell you which condition was missing. To diagnose a run, start it with `--results` pointing to a new private directory outside the project. Read the [repository validation entries](@/docs/cli.md#why-a-passing-check-may-not-finish-the-task) for that run: a missing second pass and an answer that failed the relevance check call for different follow-up actions.

Check the `Task` status separately from the test output. A live run can reach `LimitReached` even after a test passes if the completion check still hasn’t accepted the result. An approved edit can also fail to change the file. If the model never tries to finish with the repair unproven, you haven’t observed the policy difference. Use the [developer regression](#coding-what-happens-after-a-test-fails) for a repeatable comparison. Remove the private lab directory when you’re done.

## Prepare the development checkout

The recorded examples below use [this source revision](https://github.com/geminik23/ai-agents/tree/1de67759999a2574fb312fc2040f5793c5e8b59a) for reproducibility. For a first YAML conversation with the installed CLI, use [Getting Started](@/docs/getting-started.md#your-first-agent-cli) instead. The commands here assume a Linux shell, Git, rustup, Rust 1.97.0 and default Cargo target directories. Only the scripted Coding regression below needs Python 3 and working bubblewrap in addition to those prerequisites. The initial checkout, toolchain and dependency downloads can need network access; the mock runs do not need a model service.

```sh
git clone https://github.com/geminik23/ai-agents.git ai-agents-lab
cd ai-agents-lab
git checkout --detach 1de67759999a2574fb312fc2040f5793c5e8b59a
rustup toolchain install 1.97.0 --profile minimal
cargo +1.97.0 update --manifest-path examples/Cargo.toml --workspace
```

Start each command block below **at the root of this checkout**. The examples form a separate Cargo workspace; prepare its local lockfile before using `--locked`. Do not copy another user's build directory, test reports or example database. If you normally override `CARGO_TARGET_DIR`, unset it for these paths or use the corresponding binary locations.

## Coding: what happens after a test fails?

**Developer regression · Linux · no model key.** For a hands-on session, [run the CLI yourself](#repair-a-repository-in-the-linux-cli) instead. To reproduce the recorded comparison, [prepare the development checkout](#prepare-the-development-checkout). The Python test supplies the request, model replies and operator decisions. It drives the standard CLI against a disposable project and checks the actual `test` and `mutation` records in `events.jsonl`. No source goes to an external provider.

```sh
cargo +1.97.0 build --locked -p ai-agents-cli
AI_AGENTS_CLI_BIN="$PWD/target/debug/ai-agents-cli" python3 examples/rust/code-agent/repository/test_session.py RepositorySession.test_failure_policy -v
```

Expect **one passing test with two policy cases**. With `ask_user` the failed check led to a guidance prompt; the fixture stopped there with **zero edits**. With `continue` it obtained new approvals, made **one edit**, and the new test run passed. A green exit from a previous version of a file is not evidence for the current version.

The test checks that only `premature_finish.action` differs between the two generated copies of [repository.yaml](https://github.com/geminik23/ai-agents/blob/1de6775/examples/yaml/code-agent/repository.yaml). These counts describe the scripted decisions, not a guarantee about live model behavior. For additional scenarios, see [repository sessions and private reports](https://github.com/geminik23/ai-agents/blob/1de6775/examples/README.md#work-in-a-repository).

## Research: change the question, not the corpus

**Companion Rust host · synthetic documents · mock models for the checks below.** From the [prepared checkout](#prepare-the-development-checkout), run the actual domain evaluation, then compare the price and SMS questions on the same catalog:

```sh
cargo +1.97.0 run --locked --manifest-path examples/Cargo.toml -p example-custom-llm --bin task-domain-evals -- examples/eval/mocked/autonomy/research_corpus_mocked.yaml target/flagship-research
cargo +1.97.0 test --locked --manifest-path examples/Cargo.toml -p example-custom-llm --test task_live_acceptance contract_active_questions_reach_their_own_judge -- --exact
```

The first run checks two actual catalog reads, their facts and the resulting comparison; expect `1 passed / 1 total`. The second checks that each task’s question reaches its own judge. For the SMS question the fixture reads Birch and Cedar, rejects a claim of a known extra fee and accepts an answer that identifies the fee as unspecified. The read receipts are real; the quality decisions are scripted. Only the catalog is available to the model in this recipe:

```yaml
# Excerpt, not a standalone agent
tools: [research_catalog]
```

See the [corpus recipe](https://github.com/geminik23/ai-agents/blob/1de6775/examples/yaml/autonomy/research_corpus_task.yaml) and [scope of the checks](@/docs/task-autonomy.md#provider-backed-examples).

**Your own request:** start with a configuration check:

```sh
cargo +1.97.0 run --locked --manifest-path examples/Cargo.toml -p example-custom-llm --bin task-domain-live -- --agent examples/yaml/autonomy/research_corpus_task.yaml --dry-config-check
```

The check does **not** construct a provider or run a task. For a live comparison, set `OPENAI_API_KEY`. The model and judge receive the question and synthetic catalog data. Both can incur charges. The application adds no cumulative spending limit. The only search tool reads the local catalog, not the web.

### Compare two questions in fresh sessions

From the same checkout root, start the interactive host:

```sh
cargo +1.97.0 run --locked --manifest-path examples/Cargo.toml -p example-custom-llm --bin task-domain-live -- --agent examples/yaml/autonomy/research_corpus_task.yaml --real-llm
```

At `You >`, enter:

```text
/task run --profile research Compare prices for a 40 USD budget.
```

Check the `Task` line and the answer. Aster costs $20 per month, Birch $40 and Cedar $70. When the prompt returns, enter `/quit`. **Start the same host again** and enter the second question:

```text
/task run --profile research Which services offer SMS, and what fees remain unknown?
```

Look for Cedar and an **unspecified** extra SMS fee. Check the cited source IDs and the task status, then enter `/quit`.

Each task must establish its own reads. In a shared conversation the model may answer from earlier context without calling the catalog again. Those earlier reads don’t count. `Incomplete` with `no_progress` and zero tool attempts means the new task didn’t collect fresh evidence. A normal REPL exit doesn’t mean the task succeeded. If you see `RecoveryRequired`, stop and inspect the run before attempting more work.

### Follow a reference in the current source checkout

**Switch back to the 1.3 checkout root**, not the pinned lab. Use Cargo and the companion Rust host, not the standard CLI alone. First validate the local declaration without constructing a provider:

```sh
cargo run --manifest-path examples/Cargo.toml -p example-custom-llm --bin task-domain-live -- --agent examples/yaml/autonomy/research_corpus_task.yaml --dry-config-check
```

For a live session set `OPENAI_API_KEY`. The question, relevant prior objective, clarifications and synthetic catalog data can go to OpenAI. Model and validation requests can incur charges; this example adds no cumulative spending ceiling. The tool only reads the local catalog.

```sh
cargo run --manifest-path examples/Cargo.toml -p example-custom-llm --bin task-domain-live -- --agent examples/yaml/autonomy/research_corpus_task.yaml --real-llm
```

Unlike the historical checkout above, the current host checks the comparison scope and whether the question depends on an earlier operator constraint before scoring a comparison. A claim about all eligible services needs a fresh read of every catalog entry. For a narrower comparison try `Compare only Aster and Birch by price and notification features.` This can add a paid model request per assessment. The model resolving the reference can receive the previous operator objective and the current clarification if available. Previous answers and reads are not evidence for a new comparison.

At `You >`, enter `/task run --profile research Compare prices for a 40 USD budget.` Keep this session open. After a completed comparison, try `/task run --profile research Of the services within the budget I just gave, which offers SMS, and what fees remain unknown?` Neither service within $40 lists SMS. Cedar’s base price is $70 and its SMS surcharge is unknown. With an $80 budget its base price fits, but you still cannot conclude that the total fits.

**If the follow-up stops with `Incomplete` and `validation_needs_input`**, don’t assume the host recovered the earlier budget. Start a new task with the constraint explicit. This can incur another charge.

**At `You >`**

```text
/task run --profile research Which services with a base price of at most 40 USD per month offer SMS, and what fees remain unknown? Compare all catalog entries.
```

Compare the cited IDs and fields with the catalog and check the task status. Earlier reads do not prove new coverage. Even with explicit constraints a model may not retrieve enough sources or produce a valid comparison. Type `/quit` when finished. See [which reads count](@/docs/task-autonomy.md#provider-backed-examples).
