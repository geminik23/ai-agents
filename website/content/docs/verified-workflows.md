+++
title = "Run the flagship examples"
weight = 15
template = "docs.html"
description = "Manage an order, reproduce a repository repair, or compare sources. Check the order, test result, or cited source behind the model’s answer."
[extra]
learning_guide = true
+++

## Manage an order

Use the **source checkout containing `examples/rust/order-resolution/agent.yaml`**, Python 3.11+ and a configured model. The historical checkout in the next section is only for the recorded Coding and Research comparisons.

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

If you started the shop with a different `--session-dir`, use the absolute path it printed for `ORDER_SESSION_FILE`. Configure the model in the YAML (`OPENAI_API_KEY` for the supplied provider). Start `cargo run -p ai-agents-cli -- run examples/rust/order-resolution/agent.yaml`. Ask for a catalog, order two different items, inspect the new order, replace one line, and cancel it. Approve only the exact changes you want. A price quote, an approval, and a confirmed order are different results. The demo API updates synthetic inventory. It makes no payments or shipments; stopping the server discards its state.

**Verified conversation:** the configured OpenAI model placed an $8.50 order, read it back, replaced one item (new total $10.00), then cancelled the same order. Each write went through a separate CLI approval. On the final question the agent made another HTTP GET and reported `Cancelled`. The model and HTTP calls were live; the shop and inventory were synthetic. A separate deterministic regression covers rejection, stale proposals and duplicate submission.

**If stock changes during approval:** the shop rejects the old proposal without applying it. The adapter then reads the current stock and, for an existing order, its current state. The previous quantity and price are not a new offer. If the refresh fails, the agent can report the rejection but not a current availability figure. To exercise this case separately with the real model, run `python examples/rust/order-resolution/tests/live_conversation.py --openai --stale-review` in the adapter environment (paid API call).

## Prepare the development checkout

The recorded examples below use [this source revision](https://github.com/geminik23/ai-agents/tree/1de67759999a2574fb312fc2040f5793c5e8b59a) for reproducibility. For a first YAML conversation with the installed CLI, use [Getting Started](@/docs/getting-started.md#your-first-agent-cli) instead. The commands here assume a Linux shell, Git, rustup, Rust 1.97.0 and default Cargo target directories. The Coding exercise also needs Python 3 and working bubblewrap. The initial checkout, toolchain and dependency downloads can need network access; the mock runs do not need a model service.

```sh
git clone https://github.com/geminik23/ai-agents.git ai-agents-lab
cd ai-agents-lab
git checkout --detach 1de67759999a2574fb312fc2040f5793c5e8b59a
rustup toolchain install 1.97.0 --profile minimal
cargo +1.97.0 update --manifest-path examples/Cargo.toml --workspace
```

Start each command block below **at the root of this checkout**. The examples form a separate Cargo workspace; prepare its local lockfile before using `--locked`. Do not copy another user's build directory, test reports or example database. If you normally override `CARGO_TARGET_DIR`, unset it for these paths or use the corresponding binary locations.

## Coding: what happens after a test fails?

**Development Linux CLI · loopback model · real edits and tests.** After [preparing the checkout](#prepare-the-development-checkout), run the same failure under both policies. The regression creates a disposable repository, asks the standard CLI to check and repair it, and compares execution records. No source is sent to an external provider.

```sh
cargo +1.97.0 build --locked -p ai-agents-cli
AI_AGENTS_CLI_BIN="$PWD/target/debug/ai-agents-cli" python3 examples/rust/code-agent/repository/test_session.py RepositorySession.test_failure_policy -v
```

Expect **one passing test with two policy cases**. With `ask_user` the failed check led to a guidance prompt; the fixture stopped there with **zero edits**. With `continue` it obtained new approvals, made **one edit**, and the new test run passed. A green exit from a previous version of a file is not evidence for the current version.

**Policy excerpt**, from [repository.yaml](https://github.com/geminik23/ai-agents/blob/1de6775/examples/yaml/code-agent/repository.yaml):

```yaml
premature_finish: {action: ask_user, on_unavailable: stop}
```

**Before a live run:** interactive model use may share source and test output and incur charges. The example has no explicit cumulative turn or model-call limit. Without host ceilings those counts are unbounded. In a copy of the repository YAML, set `max_turns: 4` and `max_llm_calls: 24` beside `mode` under `states.states.repository.autonomy` before changing `premature_finish.action` from `ask_user` to `continue`. These are [example limits, not a spending cap](@/docs/configure-autonomy-task.md#set-limits-before-a-live-run). That change requests another work turn, not approval for an edit or command.

**Your own request:** save the absolute paths to `target/debug/ai-agents-cli` and your bounded YAML copy. From a **trusted project directory**, run that binary with `run /absolute/path/to/repository.yaml`. Ask “Compare two fixes first; don’t edit yet,” then choose one and ask for its tests. Review the proposed actions. This is not a forced read-only permission mode. See the [sample project, provider setup and private session report instructions](https://github.com/geminik23/ai-agents/blob/1de6775/examples/README.md#work-in-a-repository) for setup commands, consent flags and support limits.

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

That command does **not** run the research task. To opt in to provider calls and their cost, configure the recipe's credentials, replace `--dry-config-check` with `--real-llm`, and enter `/task run --profile research Compare prices for a 40 USD budget.` Then try `/task run --profile research Which services offer SMS, and what fees remain unknown?` Check which sources were actually read for each objective. This example searches its local corpus, not the web.
