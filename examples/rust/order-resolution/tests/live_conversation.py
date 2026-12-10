"""Opt-in, single-session acceptance with a real provider and the in-memory HTTP API."""

import argparse
import json
import os
from pathlib import Path
import secrets
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from http.server import HTTPServer

from session import HERE, Session, recipe_for
from test_shop import IsolatedShop

sys.path.insert(0, str(HERE))
from demo_shop import Shop
from shop_demo import handler


class Live(unittest.TestCase):
    api = IsolatedShop.api

    def test_conversation(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            token = secrets.token_urlsafe(32)
            other_token = secrets.token_urlsafe(32)
            calls = []
            shop = Shop(json.loads((HERE / "catalog.json").read_text()))

            # Record method, path and status only. The customer's token and request bodies stay out of logs.
            class Observed(
                handler(
                    shop,
                    {"Bearer " + token: "customer", "Bearer " + other_token: "control"},
                )
            ):
                def respond(self, status, value):
                    calls.append((self.command, self.path, status))
                    super().respond(status, value)

            with HTTPServer(("127.0.0.1", 0), Observed) as server:
                thread = Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    self.session = {"port": server.server_port, "token": token}
                    session_file = folder / "customer.json"
                    session_file.write_text(json.dumps(self.session))
                    recipe = (
                        (HERE / "agent.yaml")
                        if args.openai
                        else recipe_for(
                            folder, "http://127.0.0.1:11434/v1", args.ollama
                        )
                    )
                    with Session(recipe, session_file, use_openai=args.openai) as cli:
                        if args.stale_review:
                            self.exercise_stale(
                                cli, calls, {**self.session, "token": other_token}
                            )
                        else:
                            self.exercise(cli, calls)
                finally:
                    server.shutdown()
                    thread.join()

    def exercise_stale(self, cli, calls, other):
        product = self.api("/catalog")[0]
        stock, qty, name = product["stock"], product["available"], product["name"]
        calls.clear()
        catalog_reply = cli.turn("Check what is available in the catalog.")
        self.assertIn(
            ("GET", "/catalog", 200),
            calls,
            f"Catalog preflight did not reach the shop: {self.diagnostic(catalog_reply)}",
        )
        cli.send(
            f"Place one order for {qty} units of {name}. I need the full quantity, no substitutions. Submit it for my approval."
        )
        marker, review = cli.until([b"Approve? [y/N] ", b"You > "])
        if marker == b"You > ":
            # This test exercises a pending review. Allow one clarification, not an automatic approval or write retry.
            self.assertFalse(any(path == "/apply" for _, path, _ in calls), calls)
            print("One extra turn before review:", self.diagnostic(review), flush=True)
            cli.send(
                f"Please submit the proposal for the full {qty} units of {name} to the CLI review prompt now. Do not change the order without that review."
            )
            marker, review = cli.until([b"Approve? [y/N] ", b"You > "])
        self.assertEqual(
            marker,
            b"Approve? [y/N] ",
            f"No initial review: {calls}; {self.diagnostic(review)}",
        )
        self.assertIn(f"{qty} x {name}", review)
        offer = self.api(
            "/proposals",
            {
                "intent": {
                    "operation": "create",
                    "items": [{"stock": stock, "quantity": 1}],
                }
            },
            customer=other,
        )
        control = self.api("/apply", {"offer": offer}, customer=other)["order"]
        calls.clear()
        cli.send("yes")
        marker, reply = cli.until([b"Approve? [y/N] ", b"You > "])
        self.assertEqual(marker, b"You > ", "Unexpected second approval")
        writes = [c for c in calls if c[0] == "POST"]
        self.assertEqual(writes, [("POST", "/apply", 409)])
        self.assertTrue(
            any(
                m == "GET" and p.endswith("/context") and s == 200 for m, p, s in calls
            ),
            calls,
        )
        self.assertEqual(self.api("/orders"), [])
        self.assertEqual(self.api("/catalog")[0]["available"], qty - 1)
        self.assertEqual(self.api(f"/orders/{control['id']}", customer=other), control)
        print(
            "Observed rejection and fresh read. Customer-facing answer:",
            reply.rsplit("Agent:", 1)[-1].strip(),
        )

    @staticmethod
    def diagnostic(output):
        # Do not print request bodies, authentication headers or raw provider errors.
        if "Agent:" in output:
            return output.rsplit("Agent:", 1)[-1].strip()[:600]
        return next(
            (
                code
                for code in ("401", "403", "429", "timeout", "connection", "error")
                if code in output.lower()
            ),
            "no answer",
        )

    def exercise(self, cli, calls):
        a, b, c = self.api("/catalog")[:3]

        def turn(text, expected_read=None, review=()):
            calls.clear()
            out = cli.turn(text, "yes" if review else None, review)
            observed = calls.copy()
            self.assertEqual(
                observed.count(("POST", "/apply", 200)), int(bool(review)), observed
            )
            if not review:
                self.assertTrue(
                    all(method == "GET" for method, _, _ in observed), observed
                )
            if expected_read:
                self.assertIn(("GET", expected_read, 200), observed)
            print(
                f"{text} -> {observed}",
                flush=True,
            )
            return out.split("Agent:")[-1], observed

        turn("List the products in the shop and their prices.", "/catalog")
        _, created = turn(
            f"Place one order for one {a['name']} and two {c['name']}. Submit it for my approval.",
            review=("CREATE", a["name"], c["name"], "Order total"),
        )
        orders = self.api("/orders")
        self.assertEqual(len(orders), 1)
        order = self.api(f"/orders/{orders[0]['id']}")
        path = f"/orders/{order['id']}"
        self.assertIn(("GET", path, 200), created)
        self.assertEqual(
            {(line["stock"], line["quantity"]) for line in order["lines"]},
            {(a["stock"], 1), (c["stock"], 2)},
        )
        turn(
            "Fetch the order I just placed from the shop again and list its items.",
            path,
        )
        turn(
            f"Replace the {a['name']} in that order with one {b['name']}. Submit the change for approval.",
            path,
            ("REPLACE", a["name"], b["name"]),
        )
        changed = self.api(path)
        self.assertIn(
            next(line for line in order["lines"] if line["stock"] == c["stock"]),
            changed["lines"],
        )
        self.assertEqual(
            {(line["stock"], line["quantity"]) for line in changed["lines"]},
            {(b["stock"], 1), (c["stock"], 2)},
        )
        turn(
            "Cancel that same order and submit the cancellation for approval.",
            path,
            ("CANCEL", "order #" + order["number"]),
        )
        final = self.api(path)
        self.assertEqual(final["state"], "Cancelled")
        answer, _ = turn(
            "Fetch that order from the shop again. Report the exact order status returned by the API.",
            path,
        )
        self.assertIn(final["state"].casefold(), answer.casefold())
        print(
            f"Confirmed order {order['number']}: {order['total']} -> {changed['total']} {order['currency']}; final status {final['state']}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument(
        "--openai",
        action="store_true",
        help="Paid: send synthetic order data to the provider in the shipped YAML",
    )
    choice.add_argument("--ollama", metavar="MODEL")
    parser.add_argument(
        "--stale-review",
        action="store_true",
        help="Change stock while a CLI approval is pending; inspect the model's explanation.",
    )
    args = parser.parse_args()
    if args.openai and not os.environ.get("OPENAI_API_KEY"):
        parser.error("Set OPENAI_API_KEY for the paid test")
    unittest.main(argv=[sys.argv[0]], verbosity=2)
