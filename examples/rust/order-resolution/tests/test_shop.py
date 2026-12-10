"""Exercise the HTTP boundary against a fresh in-memory order API, with no model fixture in the service."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from http.client import HTTPConnection

HERE = Path(__file__).resolve().parents[1]


class IsolatedShop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        d = Path(tmp.name) / "sessions"
        cls.directory = d
        p = subprocess.Popen(
            [sys.executable, str(HERE / "shop_demo.py"), "--session-dir", str(d)],
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )

        def close():
            if p.poll() is None:
                p.send_signal(signal.SIGINT)
                p.wait(timeout=20)

        cls.addClassCleanup(close)
        for _ in range(240):
            if p.poll() is not None:
                raise RuntimeError("Shop startup failed")
            if (d / "control.json").exists():
                break
            time.sleep(0.25)
        cls.session = json.loads((d / "customer.json").read_text())
        cls.other = json.loads((d / "control.json").read_text())

    def api(self, path, data=None, customer=None, status=200):
        customer = customer or self.session
        c = HTTPConnection("127.0.0.1", customer["port"], timeout=8)
        try:
            c.request(
                "POST" if data is not None else "GET",
                path,
                body=json.dumps(data) if data is not None else None,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer " + customer["token"],
                },
            )
            r = c.getresponse()
            raw = r.read()
            self.assertEqual(r.status, status, raw[:500])
            return json.loads(raw)
        finally:
            c.close()


class Shop(IsolatedShop):
    def test_order_lifecycle(self):
        stocks = self.api("/catalog")
        a, b, c = [x["stock"] for x in stocks[:3]]

        def propose(op, **args):
            return self.api("/proposals", {"intent": {"operation": op, **args}})

        def apply(p):
            return self.api("/apply", {"offer": p})

        def create(items):
            return propose(
                "create", items=[{"stock": stock, "quantity": n} for stock, n in items]
            )

        control = apply(create([(c, 1)]))["order"]
        stale = create([(a, 2)])
        p = create([(a, 2), (c, 1)])
        self.assertEqual(
            self.api("/receipts/" + p["proposal"])["state"], "no committed receipt yet"
        )
        self.assertEqual([o["id"] for o in self.api("/orders")], [control["id"]])
        self.assertEqual(self.api(f"/orders/{control['id']}"), control)
        self.api("/apply", {"offer": dict(p, review="another order")}, status=409)
        barrier = Barrier(2)

        def competing_commit():
            barrier.wait(timeout=5)
            return apply(p)

        with ThreadPoolExecutor(max_workers=2) as clients:
            first, second = [clients.submit(competing_commit) for _ in range(2)]
            receipt = first.result(timeout=10)
            self.assertEqual(second.result(timeout=10), receipt)
        order = receipt["order"]
        path = "/orders/" + str(order["id"])
        self.assertEqual(self.api(path), order)
        self.assertEqual(apply(p), receipt)
        self.assertEqual(self.api("/receipts/" + p["proposal"]), receipt)
        conflict = self.api("/apply", {"offer": stale}, status=409)
        self.assertEqual(
            conflict,
            {
                "state": "not_applied",
                "reason": "conditions_changed",
                "proposal": stale["proposal"],
            },
        )
        context_path = f"/proposals/{stale['proposal']}/context"
        context = self.api(context_path)
        self.assertIsNone(context["order"])
        self.assertEqual(context["stock"], [self.api("/catalog")[0]])
        self.assertEqual(context["stock"][0]["available"], stocks[0]["available"] - 2)
        self.api(context_path, customer=self.other, status=404)
        self.assertEqual(len(self.api("/orders")), 2)
        self.assertEqual(self.api("/orders", customer=self.other), [])
        self.api(path, customer=self.other, status=404)
        self.api("/apply", {"offer": p}, customer=self.other, status=404)
        cancel = propose("cancel", order_id=order["id"])
        repl = propose(
            "replace", order_id=order["id"], line_id=order["lines"][0]["id"], stock=b
        )
        self.assertEqual(self.api(path), order)
        changed = apply(repl)["order"]
        self.assertEqual(changed, self.api(path))
        self.assertEqual(changed["lines"][0], order["lines"][1])
        self.assertEqual(changed["lines"][1]["stock"], b)
        self.assertEqual(changed["lines"][1]["quantity"], 2)
        self.assertEqual(
            self.api("/apply", {"offer": cancel}, status=409)["reason"],
            "conditions_changed",
        )
        self.assertEqual(
            self.api(f"/proposals/{cancel['proposal']}/context")["order"], changed
        )
        final = apply(propose("cancel", order_id=order["id"]))["order"]
        self.assertEqual(final, self.api(path))
        self.assertEqual(final["state"], "Cancelled")
        self.assertEqual(self.api("/orders/" + str(control["id"])), control)
        self.assertEqual(self.api("/catalog")[0]["available"], stocks[0]["available"])
        self.assertEqual(self.api("/catalog")[1]["available"], stocks[1]["available"])
        self.api(
            "/proposals",
            {
                "intent": {
                    "operation": "replace",
                    "order_id": order["id"],
                    "line_id": changed["lines"][1]["id"],
                    "stock": a,
                }
            },
            status=409,
        )


if __name__ == "__main__":
    unittest.main()
