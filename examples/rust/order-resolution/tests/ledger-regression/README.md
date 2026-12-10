# Test fixture: stale order approval

Developer regression only. This fixture is not the conversational order agent.

Can an approval reserve two white cups after another buyer has left only one? Try it with two terminal windows on the same local machine. The model responses in `sample` are recorded fixtures; the approval, tool calls, SQLite transactions and completion checks are real. No key or network is needed to run the built sample. This is one synthetic order, not a shop, payment system or shipment tracker.

## Run the stale-approval case

From the development repository root, prepare the [examples workspace lockfile](../../../../README.md#validate-the-rust-examples-workspace) if needed. Build with Rust 1.97.0. Use a new database path in a directory you own; `init` refuses to replace a file. Both windows must use the same path. The commands below assume the default Cargo target directory for the examples workspace.

```sh
cargo +1.97.0 build --manifest-path examples/Cargo.toml -p example-order-resolution --locked
examples/target/debug/example-order-resolution init /tmp/shop-stale.sqlite
examples/target/debug/example-order-resolution sample /tmp/shop-stale.sqlite examples/rust/order-resolution/tests/ledger-regression/substitute.yaml
```

The synthetic date is Thursday, December 10, 2026. The customer needs both cups together by Friday and accepts another colour. The order is for two blue cups, but only one blue cup is available. The proposed shipment contains two white cups. Leave the approval prompt open. In the second terminal:

```sh
examples/target/debug/example-order-resolution stock /tmp/shop-stale.sqlite white-cup 1
examples/target/debug/example-order-resolution inspect /tmp/shop-stale.sqlite
```

Type `approve` in the first terminal. At the guidance prompt, leave the answer blank to end this finite sample. Inspect again: `reservation` is `null`, the order SKU is still `blue-cup`, and the white stock is **1**, not 0 or 2. Approval reviewed a particular proposal; it did not freeze inventory. Reverting the stock count also does not restore the old proposal's validity. `stock` is an operator command, not a model tool.

## Compare policies on fresh databases

| Try | What to do | What to verify with `inspect` |
|---|---|---|
| Valid substitution | `init` a new DB, run `sample DB examples/rust/order-resolution/tests/ledger-regression/substitute.yaml`, and type `approve` without changing stock. | `status: reserved`, `sku: white-cup`, reservation quantity 2 and white stock 0. Reserved does not mean shipped. |
| No approval | Start the same substitution on a new DB and type `reject` or `cancel`. | No reservation, order still open, white stock still 2. Rejection does not count as successful task completion. |
| Human handoff | `init` another DB and run `sample DB examples/rust/order-resolution/tests/ledger-regression/handoff.yaml`. | `status: referred`, a stored `handoff.id`, original order items and stock unchanged. Handoff complete; order unresolved. |

The two policies share the host and initial data, but grant different tools and select different completion checks. The handoff policy cannot reserve stock. The finite offline replay is for the published sample on a new DB; it does not interpret other requests. No real order, key or customer data belongs in these databases.

## Try your own request

With a fresh DB, explicitly select `--real-llm` instead of `sample`. This sends your objective and synthetic tool results to the **provider configured in your selected YAML**, and may incur charges. The supplied recipes use OpenAI and require `OPENAI_API_KEY`. For a local compatible server, use its documented base URL and declare `function_calling: true` only if the actual server supports native functions. Do not put credentials in YAML. To test a different preference, make two blue cups available, then ask for blue only:

```sh
examples/target/debug/example-order-resolution init /tmp/shop-blue.sqlite
examples/target/debug/example-order-resolution stock /tmp/shop-blue.sqlite blue-cup 2
examples/target/debug/example-order-resolution --real-llm /tmp/shop-blue.sqlite examples/rust/order-resolution/tests/ledger-regression/substitute.yaml 'Both cups must be blue and arrive in one shipment by Friday.'
```

The live model chooses a candidate or asks for clarification; no English or Korean keyword selects a colour. Inspect the proposal before approving. The fixture supports whole-order single shipments and catalog arrival dates, not split deliveries or carrier guarantees. Changing the SKU or deadline requires a new proposal and review. The ordered quantity cannot be overridden by editing an approval. Use a new process per objective. The ledger persists, but exiting the foreground host does **not** restore its pending task. If execution was interrupted, inspect the ledger; do not assume rollback or automatically rebook.

## Where to change behavior

- [Substitute](substitute.yaml) and [handoff](handoff.yaml): instructions, allowed tools, approval policy and completion check. Neither is a standalone stock-CLI agent: it needs the companion host.
- [Ledger](src/ledger.rs): order/stock versions, immutable offers, and atomic reservation. A new proposal in the same task supersedes its previous one. The order and SKU versions, not a global counter, determine staleness.
- [Host installer and validator](src/lib.rs): the completion check requests a managed ledger read and matches its outcome against this task's acknowledged write. Neither the model's claim nor an approval alone proves an effect.
- [Tests](tests/): `cargo +1.97.0 test --manifest-path examples/Cargo.toml -p example-order-resolution --locked` exercises the real eval host, terminal processes and transaction races. `python3 examples/rust/order-resolution/tests/ledger-regression/tests/local_provider.py examples/target/debug/example-order-resolution` checks free input and native function requests against a scripted loopback server, not model quality.
