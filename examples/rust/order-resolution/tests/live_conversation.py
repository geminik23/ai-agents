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
            calls = []
            shop = Shop(json.loads((HERE / "catalog.json").read_text()))

            # Record method, path and status only. The customer's token and request bodies stay out of logs.
            class Observed(handler(shop, {"Bearer " + token: "customer"})):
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
                        self.exercise(cli, calls)
                finally:
                    server.shutdown()
                    thread.join()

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
    args = parser.parse_args()
    if args.openai and not os.environ.get("OPENAI_API_KEY"):
        parser.error("Set OPENAI_API_KEY for the paid test")
    unittest.main(argv=[sys.argv[0]], verbosity=2)
