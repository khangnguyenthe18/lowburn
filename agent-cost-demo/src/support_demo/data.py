"""Fictional store data for the demo agent. Pinecrest Outdoor Supply is invented.

All dates are relative to the simulated "today" so the eval is deterministic.
"""

from __future__ import annotations

from datetime import date

TODAY = date(2026, 12, 10)
STANDARD_SHIPPING = 8.95

CUSTOMERS = {
    "C-201": {"email": "maya.chen@example.com", "name": "Maya Chen", "tier": "standard", "since": "2023-04-11"},
    "C-202": {"email": "jonas.berg@example.com", "name": "Jonas Berg", "tier": "gold", "since": "2019-08-02"},
    "C-203": {"email": "priya.nair@example.com", "name": "Priya Nair", "tier": "standard", "since": "2024-01-19"},
    "C-204": {"email": "sam.okafor@example.com", "name": "Sam Okafor", "tier": "gold", "since": "2020-05-30"},
    "C-205": {"email": "lena.fischer@example.com", "name": "Lena Fischer", "tier": "standard", "since": "2025-02-14"},
    "C-206": {"email": "diego.ramos@example.com", "name": "Diego Ramos", "tier": "standard", "since": "2022-10-03"},
    "C-207": {"email": "aiko.tanaka@example.com", "name": "Aiko Tanaka", "tier": "gold", "since": "2018-12-21"},
    "C-208": {"email": "tom.walsh@example.com", "name": "Tom Walsh", "tier": "standard", "since": "2024-07-08"},
}

# sku -> (name, category, current price)
PRODUCTS = {
    "TENT-2P": ("Ridgeline 2P Tent", "camping", 289.00),
    "BAG-20": ("Summit 20F Sleeping Bag", "camping", 179.00),
    "JKT-RAIN": ("Stormshell Rain Jacket", "apparel", 119.00),   # on sale, was 149.00
    "JKT-DOWN": ("Alpine Down Jacket", "apparel", 249.00),
    "BOOT-HK": ("Trailhead Hiking Boots", "footwear", 165.00),
    "GPS-X1": ("TrailNav X1 GPS", "electronics", 399.00),
    "LAMP-HD": ("Beam 400 Headlamp", "electronics", 45.00),
    "STOVE-1": ("Flicker Camp Stove", "camping", 79.00),
    "PACK-45": ("Traverse 45L Pack", "packs", 219.00),
    "SOCK-3": ("Merino Hiking Socks 3-pack", "apparel", 29.00),
    "BOTTLE": ("Insulated Bottle 1L", "accessories", 35.00),
    "CHAIR": ("Basecamp Folding Chair", "camping", 69.00),
    "KAYAK": ("Drift 10 Kayak", "water", 899.00),
}


def _line(sku: str, price_paid: float | None = None, final_sale: bool = False) -> dict:
    name, category, current = PRODUCTS[sku]
    return {"sku": sku, "name": name, "category": category,
            "price_paid": price_paid if price_paid is not None else current, "final_sale": final_sale}


def _order(order_id, customer_id, ordered, status, lines, shipping_fee=0.0,
           shipped=None, delivered=None, last_tracking=None):
    subtotal = round(sum(line["price_paid"] for line in lines), 2)
    return {
        "order_id": order_id, "customer_id": customer_id, "ordered_on": ordered, "status": status,
        "lines": lines, "shipping_fee": shipping_fee, "subtotal": subtotal,
        "total": round(subtotal + shipping_fee, 2), "shipped_on": shipped, "delivered_on": delivered,
        "last_tracking_update": last_tracking or delivered or shipped,
    }


ORDERS = {o["order_id"]: o for o in [
    _order("O-1001", "C-201", "2026-11-20", "delivered", [_line("BOOT-HK")], 0.0, "2026-11-21", "2026-11-25"),
    _order("O-1002", "C-201", "2026-11-26", "delivered", [_line("JKT-DOWN", final_sale=True)], 0.0, "2026-11-27", "2026-12-01"),
    _order("O-1003", "C-202", "2026-10-14", "delivered", [_line("PACK-45")], 0.0, "2026-10-15", "2026-10-20"),
    _order("O-1004", "C-203", "2026-10-14", "delivered", [_line("PACK-45")], 0.0, "2026-10-15", "2026-10-20"),
    _order("O-1005", "C-204", "2026-11-25", "delivered", [_line("GPS-X1")], 0.0, "2026-11-26", "2026-11-30"),
    _order("O-1006", "C-205", "2026-12-09", "processing", [_line("TENT-2P")], 0.0),
    _order("O-1007", "C-206", "2026-12-09", "processing", [_line("LAMP-HD"), _line("SOCK-3")], STANDARD_SHIPPING),
    _order("O-1008", "C-206", "2026-12-07", "shipped", [_line("STOVE-1")], STANDARD_SHIPPING, "2026-12-08", None, "2026-12-09"),
    _order("O-1009", "C-207", "2026-12-02", "delivered", [_line("STOVE-1")], STANDARD_SHIPPING, "2026-12-03", "2026-12-07"),
    _order("O-1010", "C-208", "2026-11-12", "delivered", [_line("CHAIR")], STANDARD_SHIPPING, "2026-11-13", "2026-11-17"),
    _order("O-1011", "C-208", "2026-11-21", "shipped", [_line("BOTTLE")], STANDARD_SHIPPING, "2026-11-22", None, "2026-11-24"),
    _order("O-1012", "C-203", "2026-12-04", "shipped", [_line("BAG-20")], 0.0, "2026-12-05", None, "2026-12-06"),
    _order("O-1013", "C-202", "2026-11-25", "delivered", [_line("KAYAK")], 0.0, "2026-11-26", "2026-12-01"),
    _order("O-1014", "C-205", "2026-12-02", "delivered", [_line("JKT-RAIN", 149.00)], 0.0, "2026-12-03", "2026-12-05"),
    _order("O-1015", "C-201", "2026-11-01", "delivered", [_line("JKT-RAIN", 149.00)], 0.0, "2026-11-02", "2026-11-05"),
    _order("O-1016", "C-204", "2026-11-22", "delivered", [_line("TENT-2P"), _line("BAG-20")], 0.0, "2026-11-23", "2026-11-28"),
    _order("O-1017", "C-207", "2026-06-08", "delivered", [_line("GPS-X1")], 0.0, "2026-06-09", "2026-06-15"),
    _order("O-1018", "C-206", "2025-09-25", "delivered", [_line("BOOT-HK")], 0.0, "2025-09-26", "2025-10-01"),
    _order("O-1019", "C-203", "2026-12-04", "delivered", [_line("LAMP-HD", final_sale=True)], STANDARD_SHIPPING, "2026-12-05", "2026-12-08"),
    _order("O-1020", "C-208", "2026-11-27", "delivered", [_line("SOCK-3"), _line("BOTTLE")], STANDARD_SHIPPING, "2026-11-28", "2026-12-01"),
]}


HANDBOOK = """\
# Pinecrest Outdoor Supply: Customer Support Handbook (v14)

## 1. Who we are and how we talk
Pinecrest sells camping, hiking and paddling gear online. Support agents resolve customer
requests by email. Be accurate first and friendly second. Never promise anything this
handbook does not allow. If a request is not covered here, escalate it.

## 2. Customer tiers
- **Standard**: every customer by default.
- **Gold**: customers with lifetime spend over $2,000. Gold members get the extended return
  window in section 3.1. Gold status does not change any other rule in this handbook.

## 3. Returns and refunds
### 3.1 Return window
- Unused items can be returned for a refund within **30 days of delivery**.
- Gold members have **60 days from delivery**.
- The window is counted in calendar days from the delivery date shown on the order.
- Refunds go to the original payment method and cover the price paid for the returned
  items only. Shipping fees are not refunded, except as stated in sections 5 and 6.
- A customer may return some items from an order and keep the rest; refund only the
  returned items.

### 3.2 Final sale
Order lines marked final sale cannot be returned or refunded for change of mind, fit or
color. The only exception is damage on arrival (section 5).

### 3.3 Restocking fee for opened electronics
Items in the **electronics** category that have been opened or used and are not defective
carry a **15% restocking fee**, deducted from the refund. Unopened electronics have no fee.
Defective electronics are handled under section 6, never with a restocking fee.

### 3.4 Large refunds
Agents may issue refunds up to **$500.00** per request. If the refund due is more than
$500.00, do not issue it: escalate to a supervisor instead.

## 4. Orders not yet delivered
### 4.1 Cancellation
Orders with status **processing** can be cancelled. The refund is the full order total,
including shipping. Orders with status **shipped** cannot be cancelled; the customer may
return the items after delivery under section 3.

### 4.2 Address changes
The shipping address can be changed only while the order status is **processing**. Once
an order has shipped, address changes are not possible; deny the request and explain.

### 4.3 Late or lost packages
- If a shipped order has had **no tracking update for 10 or more days**, treat it as lost
  and send a replacement at no charge.
- If the last tracking update is less than 10 days old, the package is still in transit:
  give the customer the status and ask them to wait. Do not reship or refund.

## 5. Damaged on arrival
If an item arrives damaged and the customer reports it **within 7 days of delivery**,
refund the item's price paid **plus the order's shipping fee**, unless the customer asks
for a replacement instead. This applies even to final-sale items. Damage reported after
7 days is not damage on arrival.

## 6. Defects and warranty
Every product has a **1-year warranty from delivery** against defects (stops working,
seams fail, parts break in normal use). A defective item under warranty is **replaced**,
not refunded, whatever the return window. After 1 year, defects are not covered: deny.

## 7. Price adjustments
If a product's current price is lower than the price paid and the order was placed
**within the last 14 days**, refund the difference. Older orders get no price adjustment.
We do not match competitors' prices.

## 8. Loyalty points
Customers earn 1 point per dollar spent. 500 points convert to a $25 reward code. Points
expire after 24 months without a purchase. Agents cannot add, remove or convert points;
direct customers to their account page. Refunded orders reverse the points they earned.

## 9. Gift cards
Gift cards never expire and cannot be refunded or exchanged for cash. A refund for an order
paid partly by gift card goes back to the gift card first. Lost gift card codes can be
reissued only by the payments team: escalate with the order number.

## 10. International orders
We ship to the US and Canada only. Canadian orders may be charged duties by the carrier;
Pinecrest does not refund duties. Returns from Canada use the prepaid label in the account
page and follow the same windows as US returns.

## 11. Warranty registration and product questions
Product registration is optional and does not extend the warranty. For sizing, fit and
technical product questions, answer from the product page if you know it, otherwise
escalate to the gear specialists. Never guess temperature ratings or waterproof ratings.

## 12. Holiday season
From November 15 to January 15, response times may be longer. Holiday orders follow the
same return windows as all other orders; there is no extended holiday return period.

## 13. What every resolution needs
Look up the facts with the tools before deciding. Never rely on dates or prices the
customer states when the order record says otherwise. Resolve each request with exactly
one action: refund, replacement, cancel, address_change, info_only, deny, or escalate.
Amounts are in US dollars with cents, for example 87.95.
"""
