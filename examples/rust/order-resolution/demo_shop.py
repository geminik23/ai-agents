"""Process-local state of the order example. The HTTP server serializes requests."""

from copy import deepcopy
from decimal import Decimal
from itertools import count
from time import monotonic
from uuid import uuid4


def positive(value):
    if type(value) is not int or value < 1:
        raise ValueError("Expected a positive integer")
    return value


class InvalidatedReview(ValueError):
    """The shop declined this exact review before changing the order or stock."""

    def __init__(self, proposal, reason):
        super().__init__(reason)
        self.outcome = {"state": "not_applied", "proposal": proposal, "reason": reason}


class Shop:
    def __init__(self, catalog):
        self.stock = {}
        for key, item in enumerate(catalog, 1):
            price = Decimal(str(item["price"]))
            units = item["stock"]
            if (
                not price.is_finite()
                or price < 0
                or price != price.quantize(Decimal(".01"))
                or type(units) is not int
                or units < 0
            ):
                raise ValueError("Invalid opening price or stock")
            self.stock[key] = dict(
                stock=key,
                name=item["name"],
                sku=item["sku"],
                price=f"{price:.2f}",
                currency="USD",
                available=units,
                version=1,
            )
        self.orders = {}
        self.proposals = {}
        self.order_ids, self.line_ids = count(1), count(1)

    def recent(self, user):
        return [
            {k: order[k] for k in ("id", "number", "state", "total", "currency")}
            for (owner, _), order in reversed(self.orders.items())
            if owner == user
        ][:10]

    def order(self, user, order_id):
        return self.orders[user, positive(order_id)]

    def prepare(self, user, intent):
        op = intent["operation"]
        order = None
        replace_id = None
        release, requested = [], []
        if op == "create":
            requested = intent["items"]
            if not isinstance(requested, list) or not 1 <= len(requested) <= 30:
                raise ValueError("Specify 1 to 30 items")
        elif op in ("replace", "cancel"):
            order = self.order(user, intent["order_id"])
            if order["state"] != "Open":
                raise ValueError("Order is not open")
            if op == "cancel":
                release = order["lines"]
            else:
                replace_id = positive(intent["line_id"])
                release = [line for line in order["lines"] if line["id"] == replace_id]
                if not release:
                    raise KeyError("line")
                if intent["stock"] == release[0]["stock"]:
                    raise ValueError("Choose a different item")
                requested = [
                    {"stock": intent["stock"], "quantity": release[0]["quantity"]}
                ]
        else:
            raise ValueError("Unknown operation")

        additions, delta = [], {}
        for item in requested:
            key, qty = positive(item["stock"]), positive(item["quantity"])
            row = self.stock[key]
            if key in delta or qty > 1000 or qty > row["available"]:
                raise ValueError(
                    "Duplicate item, invalid quantity or insufficient stock"
                )
            additions.append(
                dict(
                    stock=key,
                    name=row["name"],
                    quantity=qty,
                    amount=f"{qty * Decimal(row['price']):.2f}",
                )
            )
            delta[key] = -qty
        for line in release:
            key = line["stock"]
            delta[key] = delta.get(key, 0) + line["quantity"]

        lines = (
            [line for line in order["lines"] if line["id"] != replace_id]
            if order
            else []
        ) + additions
        total = sum((Decimal(line["amount"]) for line in lines), Decimal(0))
        review = [
            op.upper()
            + (
                f" order #{order['number']} (ID {order['id']})"
                if order
                else " new order"
            )
        ]
        if op == "replace":
            review.append(
                f"Replace line {replace_id}: {release[0]['quantity']} x {release[0]['name']}; previous total {order['total']} USD"
            )
        for line in release if op == "cancel" else additions:
            review.append(
                f"{line['quantity']} x {line['name']} ({self.stock[line['stock']]['sku']}): {line['amount']} USD"
            )
        review += [f"Order total: {total:.2f} USD", "No charge, refund or shipment"]
        offer = dict(proposal=str(uuid4()), review="; ".join(review))
        self.proposals[user, offer["proposal"]] = dict(
            offer=offer,
            op=op,
            order_id=order["id"] if order else None,
            revision=order["version"] if order else None,
            versions={k: self.stock[k]["version"] for k in delta},
            delta=delta,
            lines=deepcopy(lines),
            total=f"{total:.2f}",
            expires=monotonic() + 900,
            receipt=None,
        )
        return offer

    def receipt(self, user, proposal):
        return self.proposals[user, proposal]["receipt"] or dict(
            proposal=proposal, state="no committed receipt yet"
        )

    def current_context(self, user, proposal):
        # Resolve IDs from the customer's stored proposal, but never reuse its old values.
        p = self.proposals[user, proposal]
        return {
            "stock": [self.stock[key] for key in p["versions"]],
            "order": self.order(user, p["order_id"])
            if p["order_id"] is not None
            else None,
        }

    def apply(self, user, offer):
        p = self.proposals[user, offer["proposal"]]
        if offer != p["offer"]:
            raise ValueError("Review terms do not match")
        if p["receipt"] is not None:
            return p["receipt"]
        old = self.order(user, p["order_id"]) if p["order_id"] is not None else None
        if monotonic() >= p["expires"]:
            raise InvalidatedReview(offer["proposal"], "review_expired")
        if (old and old["version"] != p["revision"]) or any(
            self.stock[k]["version"] != v for k, v in p["versions"].items()
        ):
            raise InvalidatedReview(offer["proposal"], "conditions_changed")
        order_id = old["id"] if old else next(self.order_ids)
        lines = deepcopy(p["lines"])
        for line in lines:
            if "id" not in line:
                line["id"] = next(self.line_ids)
        order = dict(
            id=order_id,
            number=str(order_id),
            version=old["version"] + 1 if old else 1,
            state="Cancelled" if p["op"] == "cancel" else "Open",
            currency="USD",
            total=p["total"],
            lines=lines,
        )
        # The single request owner commits a verified proposal and its receipt before serving another request.
        for k, change in p["delta"].items():
            self.stock[k]["available"] += change
            self.stock[k]["version"] += 1
        self.orders[user, order_id] = order
        p["receipt"] = dict(proposal=offer["proposal"], order=order)
        return p["receipt"]
