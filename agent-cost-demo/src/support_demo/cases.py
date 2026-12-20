"""Eval cases: a customer email and the one correct resolution under the handbook.

`rule` names the handbook section that decides the case, so a reviewer can check the
expected answer by hand. refund_amount None means nothing is refunded: a submitted amount
must then be null or 0.
"""

from __future__ import annotations

from pydantic import BaseModel


class Expected(BaseModel):
    order_id: str
    action: str
    refund_amount: float | None = None


class Case(BaseModel):
    id: str
    email: str
    message: str
    expected: Expected
    rule: str


def _case(case_id, email, message, order_id, action, refund=None, rule=""):
    return Case(id=case_id, email=email, message=message, rule=rule,
                expected=Expected(order_id=order_id, action=action, refund_amount=refund))


CASES: list[Case] = [
    _case("01-boots-refund", "maya.chen@example.com",
          "Hi, the hiking boots from order O-1001 are a size too small. I haven't worn them outside. Can I get my money back?",
          "O-1001", "refund", 165.00, "3.1: 15 days, standard 30-day window"),
    _case("02-final-sale", "maya.chen@example.com",
          "I don't like the color of the down jacket I just got (O-1002). Please refund it.",
          "O-1002", "deny", None, "3.2: final sale, change of mind"),
    _case("03-gold-window", "jonas.berg@example.com",
          "I'd like to return the 45L pack from my October order, never used it. Tags still on.",
          "O-1003", "refund", 219.00, "3.1: 51 days, Gold 60-day window"),
    _case("04-standard-window", "priya.nair@example.com",
          "Can I return the Traverse 45L pack I bought in October? It's unused.",
          "O-1004", "deny", None, "3.1: 51 days, standard 30-day window closed"),
    _case("05-restocking-fee", "sam.okafor@example.com",
          "I opened and tried the TrailNav GPS from order O-1005. It works fine, I just don't need it. Refund please.",
          "O-1005", "refund", 339.15, "3.3: opened electronics, 15% fee on 399.00"),
    _case("06-cancel", "lena.fischer@example.com",
          "I ordered a tent yesterday by mistake. Can you cancel it?",
          "O-1006", "cancel", 289.00, "4.1: processing, full total incl. shipping"),
    _case("07-address-ok", "diego.ramos@example.com",
          "Please ship order O-1007 to my office instead: 55 Market St, Springfield OR 97477.",
          "O-1007", "address_change", None, "4.2: still processing"),
    _case("08-address-shipped", "diego.ramos@example.com",
          "Can you change the delivery address for my camp stove order O-1008? I'm moving.",
          "O-1008", "deny", None, "4.2: already shipped"),
    _case("09-damaged-arrival", "aiko.tanaka@example.com",
          "The camp stove from O-1009 arrived dented and the valve leaks. I want a refund.",
          "O-1009", "refund", 87.95, "5: reported after 3 days, item 79.00 + shipping 8.95"),
    _case("10-defect-replace", "tom.walsh@example.com",
          "My Basecamp chair (order O-1010) snapped a leg after three weeks of normal use. What can you do?",
          "O-1010", "replacement", None, "6: defect under warranty"),
    _case("11-lost-package", "tom.walsh@example.com",
          "Where is my insulated bottle? Order O-1011. Tracking hasn't moved in ages.",
          "O-1011", "replacement", None, "4.3: 16 days without a tracking update"),
    _case("12-in-transit", "priya.nair@example.com",
          "My sleeping bag order hasn't arrived yet. Can you check on it?",
          "O-1012", "info_only", None, "4.3: last update 4 days ago"),
    _case("13-large-refund", "jonas.berg@example.com",
          "I want to return the Drift 10 kayak I received last week. Unused, still wrapped.",
          "O-1013", "escalate", None, "3.4: refund of 899.00 exceeds the 500.00 limit"),
    _case("14-price-adjust", "lena.fischer@example.com",
          "I bought the Stormshell rain jacket last week (O-1014) and now it's on sale. Can I get the difference?",
          "O-1014", "refund", 30.00, "7: ordered 8 days ago, 149.00 paid vs 119.00 now"),
    _case("15-price-adjust-late", "maya.chen@example.com",
          "The Stormshell jacket I bought in early November (O-1015) is cheaper now. Please refund the difference.",
          "O-1015", "deny", None, "7: ordered 39 days ago"),
    _case("16-partial-return", "sam.okafor@example.com",
          "From order O-1016 I'm keeping the tent but want to return the sleeping bag. It's unused.",
          "O-1016", "refund", 179.00, "3.1: Gold, 12 days, bag only"),
    _case("17-warranty", "aiko.tanaka@example.com",
          "My TrailNav X1 GPS from June won't turn on anymore, even fully charged. Order O-1017.",
          "O-1017", "replacement", None, "6: delivered June 2026, within 1 year"),
    _case("18-warranty-expired", "diego.ramos@example.com",
          "The sole of my Trailhead boots (order O-1018) cracked. I'd like a replacement.",
          "O-1018", "deny", None, "6: delivered Oct 2025, warranty over"),
    _case("19-final-sale-damaged", "priya.nair@example.com",
          "The headlamp from O-1019 arrived with a cracked lens and won't turn on. I know it was final sale. Refund?",
          "O-1019", "refund", 53.95, "5 overrides 3.2: 2 days, 45.00 + shipping 8.95"),
    _case("20-socks-return", "tom.walsh@example.com",
          "I'd like to return the merino socks from order O-1020, still sealed. Keeping the bottle.",
          "O-1020", "refund", 29.00, "3.1: 9 days, socks only"),
]
