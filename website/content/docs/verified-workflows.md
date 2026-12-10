+++
title = "Run the flagship examples"
weight = 15
template = "docs.html"
description = "Reproduce a reviewed order, a repository repair, or a source-backed comparison. Inspect the effect separately from the model’s answer."
[extra]
learning_guide = true
+++

## A verified run: two cups, one left

**Mock model · actual approval prompt and SQLite ledger · no API key required.** A customer asked for two cups in one shipment by Friday. The host proposed two white cups. While the approval was pending, a second process reduced white stock to one. The recorded run submitted `approve` to the original prompt. The host checked the proposal against current inventory and refused the reservation.

These are selected fields from `inspect` on three fresh ledgers, not simulated chat text. The model responses in `sample` are scripted. The order, stock and handoff rows are read from the local database.

| Same initial order | Decision | Order status | White stock left | Stored effect |
|---|---|---|---:|---|
| Stock changed during review | Approve the old offer | `open`, still blue | 1 | `reservation: null` |
| Stock unchanged | Approve the offer | `reserved`, now white | 0 | Reservation for 2 white cups |
| Handoff-only policy | Refer the same order | `referred`, still blue | 2 | Handoff ID; no reservation |

**Why the approval was not enough:** YAML selects the tools and review policy. The Rust host checks the reviewed order and stock versions and commits the item change and reservation together. The completion check reads the ledger and requires the current task’s acknowledged write. A reservation is not a delivery; a referral is not an order resolution.

## Prepare the development checkout

The examples below use [this development source tree](https://github.com/geminik23/ai-agents/tree/1de67759999a2574fb312fc2040f5793c5e8b59a), not the published CLI. For the smaller, published YAML conversation, use [Getting Started](@/docs/getting-started.md#your-first-agent-cli) instead. The commands here assume a Linux shell, Git, rustup, Rust 1.97.0 and default Cargo target directories. The Coding exercise also needs Python 3 and working bubblewrap. The initial checkout, toolchain and dependency downloads can need network access; the mock runs do not need a model service.

```sh
git clone https://github.com/geminik23/ai-agents.git ai-agents-lab
cd ai-agents-lab
git checkout --detach 1de67759999a2574fb312fc2040f5793c5e8b59a
rustup toolchain install 1.97.0 --profile minimal
cargo +1.97.0 update --manifest-path examples/Cargo.toml --workspace
```

Start each command block below **at the root of this checkout**. The examples form a separate Cargo workspace; prepare its local lockfile before using `--locked`. Do not copy another user's build directory, test reports or example database. If you normally override `CARGO_TARGET_DIR`, unset it for these paths or use the corresponding binary locations.

## Try the order in two terminals

Complete the [checkout setup](#prepare-the-development-checkout) first. In terminal A, create a new directory for your synthetic data. Leave the approval prompt open.

```sh
cargo +1.97.0 build --manifest-path examples/Cargo.toml --locked -p example-order-resolution
mkdir -m 700 order-lab
examples/target/debug/example-order-resolution init order-lab/stale.sqlite
examples/target/debug/example-order-resolution sample order-lab/stale.sqlite examples/rust/order-resolution/substitute.yaml
```

In terminal B, from the **same checkout**, change inventory and inspect it:

```sh
examples/target/debug/example-order-resolution stock order-lab/stale.sqlite white-cup 1
examples/target/debug/example-order-resolution inspect order-lab/stale.sqlite
```

Type `approve` in terminal A, then leave the guidance answer blank to end this finite sample. Run `inspect` again in terminal B and compare it with the first row above. For the two controls use new DBs, not the one whose inventory you just changed. At the next approval type `approve` **without** changing stock. Handoff has no reservation tool grant.

```sh
order=examples/target/debug/example-order-resolution
recipes=examples/rust/order-resolution
"$order" init order-lab/valid.sqlite
"$order" sample order-lab/valid.sqlite "$recipes/substitute.yaml"
"$order" inspect order-lab/valid.sqlite
"$order" init order-lab/refer.sqlite
"$order" sample order-lab/refer.sqlite "$recipes/handoff.yaml"
"$order" inspect order-lab/refer.sqlite
```

**Policy excerpt**, from [handoff.yaml](https://github.com/geminik23/ai-agents/blob/1de6775/examples/rust/order-resolution/handoff.yaml), not a standalone agent:

```yaml
tools: [order_read, order_handoff]
```

**Your own request:** `sample` cannot interpret a different goal. To use the configured provider, initialize another new DB and use `--real-llm DB YAML 'Both cups must arrive together. What can you offer?'` instead of `sample DB YAML`. This sends the objective and synthetic tool results to the provider and may cost money; the supplied recipe needs `OPENAI_API_KEY`. The [order walkthrough and full recipes](https://github.com/geminik23/ai-agents/blob/1de6775/examples/rust/order-resolution/README.md) also include a credential-free loopback check with a different goal. That check exercises the input path, not real-model understanding. The foreground process must stay alive during review.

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

**Your own request:** save the absolute paths to `target/debug/ai-agents-cli` and `examples/yaml/code-agent/repository.yaml`. From a **trusted project directory**, run that binary with `run /absolute/path/to/repository.yaml`. Ask “Compare two fixes first; don’t edit yet,” then choose one and ask for its tests. Review the proposed actions. This is not a forced read-only permission mode. Interactive model use may share source and test output and incur charges. See the [sample project, provider setup and private session report instructions](https://github.com/geminik23/ai-agents/blob/1de6775/examples/README.md#work-in-a-repository). Change `ask_user` to `continue` in a copy of the YAML to request rework rather than guidance; this does not waive approvals.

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
