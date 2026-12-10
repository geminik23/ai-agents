"""Exercise capability separation and reconciliation without granting the model HTTP access."""

import json
import sys
import unittest
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import orders


class Tools(unittest.IsolatedAsyncioTestCase):
    async def test_parent_capabilities_are_disjoint(self):
        reader = orders.server_for("review", None)
        writer = orders.server_for("commit", None)
        self.assertEqual(
            {t.name for t in await writer.list_tools()}, {"apply_reviewed_offer"}
        )
        self.assertNotIn(
            "apply_reviewed_offer", {t.name for t in await reader.list_tools()}
        )

    async def test_invalidated_review_refreshes_without_retry(self):
        proposal = str(uuid4())
        for available in (True, False):
            calls = []
            current = {"stock": [{"stock": 7, "available": 3}], "order": None}

            def call(method, path, *args):
                calls.append((method, path))
                if method == "POST":
                    return {
                        "state": "not_applied",
                        "reason": "review_expired",
                        "proposal": proposal,
                    }
                if not available:
                    raise TimeoutError()
                return current

            tool = orders.server_for("commit", call)
            content = await tool.call_tool(
                "apply_reviewed_offer",
                {"proposal": proposal, "review": "previous review"},
            )
            result = json.loads(content[0].text)
            self.assertEqual(
                result,
                {
                    "state": "not_applied",
                    "reason": "review_expired",
                    "proposal": proposal,
                    "current": current if available else None,
                },
            )
            self.assertEqual(
                calls, [("POST", "/apply"), ("GET", f"/proposals/{proposal}/context")]
            )

    async def test_lost_response_never_reposts(self):
        proposal = str(uuid4())
        order = {"id": 5, "state": "Cancelled"}
        for observable in [True, False]:
            calls = []

            def call(method, path, *args):
                calls.append((method, path))
                if path == "/apply" or not observable:
                    raise ConnectionResetError()
                if path.startswith("/receipts/"):
                    return {"proposal": proposal, "order": order}
                return order

            tool = orders.server_for("commit", call)
            content = await tool.call_tool(
                "apply_reviewed_offer",
                {"proposal": proposal, "review": "cancel the selected order"},
            )
            data = json.loads(content[0].text)
            self.assertEqual(data["state"], "confirmed" if observable else "unknown")
            self.assertEqual(calls.count(("POST", "/apply")), 1)
            self.assertEqual(calls[1], ("GET", "/receipts/" + proposal))


if __name__ == "__main__":
    unittest.main()
