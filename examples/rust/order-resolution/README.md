# Order Resolution Agent

Open a regular CLI conversation with a real model and a local, in-memory demo order API. Ask about products, place a new order, read it back, replace a specific line without changing its quantity, and cancel the order. There is no scripted user mode. Each commit requires a separate human approval. A question, quote or rejection does not change the order.

## Start the shop

From the checkout root, start the dummy API with Python 3.11+. It uses only the standard library; no database, migrations, Docker, model key or package installation is needed for this terminal.

```sh
python3 examples/rust/order-resolution/shop_demo.py --session-dir target/order-session
```

The API binds to loopback and starts with the inventory in `catalog.json`. Use `--catalog FILE` to choose another catalog. Customers can order any available item; the server generates order IDs and keeps the resulting orders, stock and receipts in memory. Restarting the server resets everything. Ctrl-C stops it. No real payments, refunds, shipments or delivery promises are made.

## Talk to the agent

Open a second terminal at the checkout root. Install the MCP SDK in a virtual environment for the CLI adapter. Configure the real model selected in `agent.yaml` (`OPENAI_API_KEY` for the supplied OpenAI provider, or select a local tool-capable provider). Hosted models receive the conversation and synthetic product and order details and may incur charges. Do not paste credentials or session file contents into chat.

```sh
python3 -m venv target/order-venv
. target/order-venv/bin/activate
python -m pip install -r examples/rust/order-resolution/requirements.txt
export ORDER_SESSION_FILE="$PWD/target/order-session/customer.json"
cargo run -p ai-agents-cli -- run examples/rust/order-resolution/agent.yaml
```

Try “What products can I order?”, then pick two items and ask to place an order. Ask “What did I just order?”, “Replace the second item with the other notebook, keeping the quantity”, and “Cancel that order”. Use the names returned by your shop. An ambiguous reference should prompt a question. Check the service-issued ID and the price and quantity shown in each review. Rejecting a replacement leaves the existing order open. Cancelling an accepted order is a different operation with a new review.

`shop` exposes catalog, customer reads, proposals and operation receipts. It cannot apply a proposal. The separately reviewed `order_commit` tool sends the exact server-issued proposal and displayed terms to `/apply`, then makes a separate GET of the same order. Proposals expire after 15 minutes. The single-process server checks the reviewed order and stock versions before applying a proposal, and handles one request at a time. Retrying the same applied proposal returns the original receipt rather than allocating twice. On a lost response, look up the proposal receipt; do not create a second order to find out. A new session must use its own trusted customer configuration. The local service and session files are trusted: the API itself is not a substitute for CLI approval if invoked directly outside the agent.

If a reviewed proposal expires or the shop changes during approval, the adapter receives a rejection and reads the current stock and order scoped to that proposal. It does not automatically prepare or apply a replacement. If the current state cannot be read, the rejection is still known; the old terms are not presented as current facts.

## Verify

With the environment active, `python examples/rust/order-resolution/tests/test_shop.py -v` starts a new in-memory API and checks its HTTP responses and state. The previous SQLite concurrency and rollback regressions remain under `tests/ledger-regression/`; they are not user examples and are never a fallback if a provider or shop connection fails.

To exercise order authorization through the real CLI, MCP and service with only the model replaced, run `python -m unittest discover -s examples/rust/order-resolution/tests -p "test_*.py" -v` from the root. For a separate real-model check with an already installed tool-capable Ollama model, run `python examples/rust/order-resolution/tests/live_conversation.py --ollama MODEL`. That check uses a fresh shop, the local model endpoint only, and tests the same order across all turns. To explicitly test the shipped OpenAI configuration, use `--openai` instead of `--ollama MODEL`. This sends synthetic conversation and order data to OpenAI and may incur charges. Add `--stale-review` to exercise a competing customer's purchase during approval and inspect the resulting explanation instead of running the normal order lifecycle.
