"""Real standard CLI/HITL/MCP + the stateful dummy HTTP API. Only the model is scripted."""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
import unittest
import test_shop
from session import Session, recipe_for


def offer_from(message):
    # MCP content is returned through the framework as tool text.
    text = message["content"]
    pos = text.find("{")
    obj = json.JSONDecoder().raw_decode(text[pos:])[0]
    if "proposal" in obj:
        return obj
    raise AssertionError("Expected shop-issued proposal: " + text[:200])


class CLI(test_shop.IsolatedShop):
    def test_same_order_and_reviews(self):
        stocks = self.api("/catalog")
        a, b, c = [s["stock"] for s in stocks[:3]]
        queue = []
        failures = []

        class Model(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                try:
                    request = json.loads(
                        self.rfile.read(int(self.headers["Content-Length"]))
                    )
                    reply = queue.pop(0)
                    if callable(reply):
                        reply = reply(request["messages"][-1])
                    if isinstance(reply, str):
                        msg = {"role": "assistant", "content": reply}
                    else:
                        name, fn, params = reply
                        msg = {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "type": "function",
                                    "id": "call-" + str(len(queue)),
                                    "function": {
                                        "name": name,
                                        "arguments": json.dumps(
                                            {"function": fn, "params": params}
                                        ),
                                    },
                                }
                            ],
                        }
                    body = json.dumps(
                        {
                            "id": "local",
                            "object": "chat.completion",
                            "model": "test",
                            "created": 1,
                            "choices": [
                                {
                                    "index": 0,
                                    "message": msg,
                                    "finish_reason": "tool_calls"
                                    if "tool_calls" in msg
                                    else "stop",
                                }
                            ],
                            "usage": {
                                "prompt_tokens": 10,
                                "completion_tokens": 10,
                                "total_tokens": 20,
                            },
                        }
                    ).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except Exception as e:
                    failures.append(str(e))
                    self.send_error(400)

        with HTTPServer(("127.0.0.1", 0), Model) as http:
            thread = Thread(target=http.serve_forever, daemon=True)
            thread.start()

            def write(fn, args, decision):
                queue.extend(
                    [
                        ("shop", fn, args),
                        lambda m: (
                            "order_commit",
                            "apply_reviewed_offer",
                            offer_from(m),
                        ),
                    ]
                )
                queue.extend(["Done."] if decision == "yes" else [])

            try:
                recipe = recipe_for(
                    self.directory.parent,
                    f"http://127.0.0.1:{http.server_port}/v1",
                    "fixture",
                )
                with Session(recipe, self.directory / "customer.json") as cli:
                    for action in ("no", "yes"):
                        write(
                            "prepare_order",
                            {
                                "items": [
                                    {"stock": a, "quantity": 1},
                                    {"stock": c, "quantity": 2},
                                ]
                            },
                            action,
                        )
                        cli.turn("Place an order.", action, ["CREATE", "Order total"])
                        self.assertEqual(len(self.api("/orders")), int(action == "yes"))
                    order = self.api(f"/orders/{self.api('/orders')[0]['id']}")
                    path = "/orders/" + str(order["id"])
                    queue.extend(
                        [("shop", "order_details", {"order_id": order["id"]}), "Found."]
                    )
                    cli.turn("What did I just order?")
                    self.assertEqual(self.api(path), order)
                    for action in ("no", "yes"):
                        write(
                            "prepare_replacement",
                            {
                                "order_id": order["id"],
                                "line_id": order["lines"][0]["id"],
                                "stock": b,
                            },
                            action,
                        )
                        cli.turn(
                            "Replace the first item.",
                            action,
                            ["REPLACE", "Order total"],
                        )
                        self.assertEqual(self.api(path) == order, action == "no")
                    changed = self.api(path)
                    self.assertEqual(changed["lines"][0], order["lines"][1])
                    self.assertEqual(changed["lines"][1]["stock"], b)
                    for action in ("no", "yes"):
                        write("prepare_cancellation", {"order_id": order["id"]}, action)
                        cli.turn(
                            "Cancel that order.", action, ["CANCEL", "Order total"]
                        )
                        self.assertEqual(
                            self.api(path)["state"],
                            "Cancelled" if action == "yes" else "Open",
                        )
                self.assertEqual(queue, [])
                self.assertEqual(failures, [])
            finally:
                http.shutdown()
                thread.join()


if __name__ == "__main__":
    unittest.main()
