"""MCP tools for an authenticated customer of the local in-memory demo API."""

import json
import os
import sys
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from uuid import UUID
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field


class Item(BaseModel):
    stock: int = Field(gt=0)
    quantity: int = Field(gt=0, le=1000)


def server_for(role, call):
    mcp = FastMCP("order-" + role)
    if role == "review":

        @mcp.tool()
        def catalog() -> list[dict]:
            """Read the current shop catalog, prices, available units and stock IDs."""
            return call("GET", "/catalog")

        @mcp.tool()
        def recent_orders() -> list[dict]:
            """List summaries for the customer's ten newest orders. Use order_details for current lines and quantities."""
            return call("GET", "/orders")

        @mcp.tool()
        def order_details(order_id: int) -> dict:
            """Read current order state and line IDs from the shop."""
            return call("GET", f"/orders/{order_id}")

        @mcp.tool()
        def prepare_order(items: list[Item]) -> dict:
            """Prepare a quote without placing an order. Pass params.items as a JSON array, even for one item. Each object has two integer fields: stock (the catalog's stock ID, not the SKU or available quantity) and quantity (units requested)."""
            return call(
                "POST",
                "/proposals",
                {
                    "intent": {
                        "operation": "create",
                        "items": [i.model_dump() for i in items],
                    }
                },
            )

        @mcp.tool()
        def prepare_replacement(order_id: int, line_id: int, stock: int) -> dict:
            """Quote replacing one existing line, keeping its quantity. Does not apply it."""
            return call(
                "POST",
                "/proposals",
                {
                    "intent": {
                        "operation": "replace",
                        "order_id": order_id,
                        "line_id": line_id,
                        "stock": stock,
                    }
                },
            )

        @mcp.tool()
        def prepare_cancellation(order_id: int) -> dict:
            """Prepare a proposal to cancel an open order, without cancelling it."""
            return call(
                "POST",
                "/proposals",
                {"intent": {"operation": "cancel", "order_id": order_id}},
            )

        @mcp.tool()
        def check_operation(proposal: UUID) -> dict:
            """Reconcile a previous operation after a lost response. Never resubmits a write."""
            return call("GET", f"/receipts/{proposal}")
    elif role == "commit":

        @mcp.tool()
        def apply_reviewed_offer(proposal: UUID, review: str) -> dict:
            """Submit the exact proposal ID and review text for human approval and verify the resulting order."""
            try:
                try:
                    receipt = call(
                        "POST",
                        "/apply",
                        {"offer": {"proposal": str(proposal), "review": review}},
                    )
                except (OSError, HTTPException, json.JSONDecodeError):
                    # A lost reply may hide a committed order. Only read; never resend the mutation.
                    receipt = call("GET", f"/receipts/{proposal}")
                else:
                    if receipt.get("state") == "not_applied" and receipt.get(
                        "proposal"
                    ) == str(proposal):
                        # A failed refresh must not turn a known rejection into an uncertain write.
                        try:
                            current = call("GET", f"/proposals/{proposal}/context")
                        except (OSError, HTTPException, ValueError):
                            current = None
                        return {**receipt, "current": current}
                if receipt.get("proposal") != str(proposal) or "order" not in receipt:
                    raise HTTPException("No matching committed receipt yet")
                actual = call("GET", f"/orders/{int(receipt['order']['id'])}")
            except (OSError, HTTPException, json.JSONDecodeError):
                return {
                    "state": "unknown",
                    "proposal": str(proposal),
                    "next": "Read the operation receipt and order; do not issue another write.",
                }
            return {
                "state": "confirmed"
                if actual == receipt["order"]
                else "needs reconciliation",
                "receipt": receipt,
                "current": actual,
            }
    else:
        raise ValueError("Unknown capability")
    return mcp


def from_session(role):
    session = json.loads(Path(os.environ["ORDER_SESSION_FILE"]).read_text())

    def call(method, path, data=None):
        conn = HTTPConnection("127.0.0.1", session["port"], timeout=10)
        try:
            conn.request(
                method,
                path,
                body=json.dumps(data) if data is not None else None,
                headers={
                    "Authorization": "Bearer " + session["token"],
                    "Content-Type": "application/json",
                },
            )
            resp = conn.getresponse()
            raw = resp.read(1_000_001)
            if len(raw) > 1_000_000:
                raise ValueError("Order response too large")
            if resp.status >= 500:
                raise HTTPException("Uncertain service response")
            if resp.status != 200:
                if resp.status == 409:
                    conflict = json.loads(raw)
                    if (
                        method == "POST"
                        and path == "/apply"
                        and conflict.get("state") == "not_applied"
                    ):
                        return conflict
                    raise ValueError(conflict.get("error", "Shop declined the request"))
                raise ValueError(
                    f"Shop returned HTTP {resp.status}; verify status before any new write"
                )
            return json.loads(raw)
        finally:
            conn.close()

    return server_for(role, call)


if __name__ == "__main__":
    from_session(sys.argv[1]).run()
