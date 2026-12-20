"""Tool schemas and implementations for the support agent.

Each lookup tool renders its result in one of two styles:
- verbose: what a typical internal API returns, pretty-printed, with fields the agent
  never needs (payment data, warehouse codes, tracking scans, audit logs).
- lean: only the fields a support decision needs, compact JSON.
The facts are identical in both, so the eval can tell whether trimming hurt quality.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from typing import Any

from .data import CUSTOMERS, ORDERS, PRODUCTS, TODAY

SUBMIT_TOOL = "submit_resolution"
ACTIONS = ["refund", "replacement", "cancel", "address_change", "info_only", "deny", "escalate"]

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "lookup_customer",
        "description": "Find a customer by email address. Returns the customer ID and tier.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"email": {"type": "string", "description": "Customer email address"}},
            "required": ["email"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_orders",
        "description": "List a customer's orders, newest first, with status and items.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"customer_id": {"type": "string", "description": "For example C-201"}},
            "required": ["customer_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_order",
        "description": "Get one order: status, dates, items with price paid and final-sale flag, shipping fee, tracking.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"order_id": {"type": "string", "description": "For example O-1001"}},
            "required": ["order_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_product",
        "description": "Get a product's current price and category by SKU.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"sku": {"type": "string"}},
            "required": ["sku"],
            "additionalProperties": False,
        },
    },
    {
        "name": SUBMIT_TOOL,
        "description": ("Record the final resolution. Call exactly once, after looking up the facts. "
                        "refund_amount is the USD amount refunded (null when nothing is refunded)."),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string"},
                "action": {"type": "string", "enum": ACTIONS},
                "refund_amount": {"type": ["number", "null"]},
                "reply_to_customer": {"type": "string"},
            },
            "required": ["order_id", "action", "refund_amount", "reply_to_customer"],
            "additionalProperties": False,
        },
    },
]


class ToolError(Exception):
    """Returned to the model as an is_error tool result."""


def _days_ago(iso_day: str | None) -> int | None:
    return None if iso_day is None else (TODAY - date.fromisoformat(iso_day)).days


def _tracking_scans(order: dict) -> list[dict]:
    """Synthetic carrier scans: realistic bulk for the verbose style."""
    if not order["shipped_on"]:
        return []
    start = date.fromisoformat(order["shipped_on"])
    end = date.fromisoformat(order["last_tracking_update"])
    hubs = ["Reno NV", "Salt Lake City UT", "Denver CO", "Omaha NE", "Chicago IL", "Columbus OH"]
    scans = []
    day = start
    for index in range(max(1, (end - start).days + 1)):
        for leg in ("Arrived at facility", "Departed facility"):
            scans.append({"timestamp": f"{day.isoformat()}T{6 + index % 10:02d}:14:09Z",
                          "event": leg, "location": hubs[index % len(hubs)],
                          "carrier_code": f"SCN-{4400 + index}", "exception": None})
        day = min(day + timedelta(days=1), end)
    return scans


def _verbose_order(order: dict) -> dict:
    customer = CUSTOMERS[order["customer_id"]]
    return {
        **order,
        # Same derived facts as the lean view, so only the bulk differs between styles.
        "ordered_days_ago": _days_ago(order["ordered_on"]),
        "delivered_days_ago": _days_ago(order["delivered_on"]),
        "days_since_tracking_update": _days_ago(order["last_tracking_update"]),
        "lines": [
            {**line, "line_id": f"{order['order_id']}-L{n + 1}", "quantity": 1, "tax_code": "P0000000",
             "warehouse": "RNO-2", "bin_location": f"A{12 + n}-{3 + n}", "weight_kg": 1.4 + n,
             "gift_wrap": False, "promo_codes": [], "upc": f"0845{n}2276{n}19"}
            for n, line in enumerate(order["lines"])
        ],
        "customer": {"id": order["customer_id"], "name": customer["name"], "email": customer["email"],
                     "tier": customer["tier"], "marketing_opt_in": True, "locale": "en-US"},
        "payment": {"method": "card", "brand": "visa", "last4": "4242", "auth_code": "A1B2C3",
                    "captured": True, "currency": "USD", "risk_score": 12},
        "shipping": {"carrier": "TrailPost Ground", "service": "standard", "tracking_number":
                     f"TP{order['order_id'][2:]}88123US", "address": {"line1": "100 Example St",
                     "city": "Springfield", "region": "OR", "postal_code": "97477", "country": "US"},
                     "scans": _tracking_scans(order)},
        "fulfillment": {"warehouse": "RNO-2", "picker_id": "EMP-3318", "packed_at": order["shipped_on"],
                        "box": "M2", "insurance": False},
        "audit_log": [
            {"at": order["ordered_on"], "actor": "system", "event": "order.created"},
            {"at": order["ordered_on"], "actor": "risk-engine", "event": "risk.approved", "score": 12},
            {"at": order["ordered_on"], "actor": "payments", "event": "payment.captured"},
        ],
        "internal_notes": "",
        "schema_version": "orders.v7",
    }


def _lean_order(order: dict) -> dict:
    lean = {
        "order_id": order["order_id"], "customer_id": order["customer_id"],
        "status": order["status"], "ordered_on": order["ordered_on"],
        "ordered_days_ago": _days_ago(order["ordered_on"]),
        "items": [{k: line[k] for k in ("sku", "name", "category", "price_paid", "final_sale")}
                  for line in order["lines"]],
        "shipping_fee": order["shipping_fee"], "total": order["total"],
    }
    if order["delivered_on"]:
        lean["delivered_on"] = order["delivered_on"]
        lean["delivered_days_ago"] = _days_ago(order["delivered_on"])
    elif order["shipped_on"]:
        lean["shipped_on"] = order["shipped_on"]
        lean["last_tracking_update"] = order["last_tracking_update"]
        lean["days_since_tracking_update"] = _days_ago(order["last_tracking_update"])
    return lean


def _customer(email: str, verbose: bool) -> dict:
    for customer_id, customer in CUSTOMERS.items():
        if customer["email"].lower() == email.strip().lower():
            if not verbose:
                return {"customer_id": customer_id, "name": customer["name"], "tier": customer["tier"]}
            return {"customer_id": customer_id, **customer, "phone": "+1-555-0100",
                    "addresses": [{"label": "home", "line1": "100 Example St", "city": "Springfield",
                                   "region": "OR", "postal_code": "97477", "country": "US"}],
                    "lifetime_spend_usd": 2450.0 if customer["tier"] == "gold" else 410.0,
                    "loyalty_points": 380, "marketing": {"email": True, "sms": False},
                    "support_tickets_last_year": 1, "fraud_flags": [], "created_by": "web-signup"}
    raise ToolError(f"No customer with email {email!r}")


def _order(order_id: str) -> dict:
    order = ORDERS.get(order_id.strip().upper())
    if order is None:
        raise ToolError(f"No order {order_id!r}")
    return order


def run_tool(name: str, tool_input: dict, verbose: bool) -> str:
    """Execute a lookup tool and render its result. Raises ToolError for bad input."""
    if name == "lookup_customer":
        result: Any = _customer(tool_input["email"], verbose)
    elif name == "list_orders":
        customer_id = str(tool_input["customer_id"]).strip().upper()
        orders = [o for o in ORDERS.values() if o["customer_id"].upper() == customer_id]
        if not orders:
            raise ToolError(f"No orders for customer {tool_input['customer_id']!r}")
        orders.sort(key=lambda o: o["ordered_on"], reverse=True)
        result = [_verbose_order(o) if verbose else _lean_order(o) for o in orders]
    elif name == "get_order":
        order = _order(tool_input["order_id"])
        result = _verbose_order(order) if verbose else _lean_order(order)
    elif name == "get_product":
        sku = tool_input["sku"].strip().upper()
        if sku not in PRODUCTS:
            raise ToolError(f"No product {sku!r}")
        product_name, category, price = PRODUCTS[sku]
        result = {"sku": sku, "name": product_name, "category": category, "current_price": price}
        if verbose:
            result |= {"msrp": price, "in_stock": True, "stock_by_warehouse": {"RNO-2": 41, "COL-1": 17},
                       "supplier": "PCO-VEND-88", "margin_band": "B", "images": [f"https://img.example.com/{sku}/{i}.jpg" for i in range(6)]}
    else:
        raise ToolError(f"Unknown tool {name!r}")
    if verbose:
        return json.dumps(result, indent=2)
    return json.dumps(result, separators=(",", ":"))
