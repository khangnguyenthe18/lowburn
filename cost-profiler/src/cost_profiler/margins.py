"""LLM cost against revenue per customer: which customers cost more in model spend than a
healthy share of what they pay, and how much goes to customers with no revenue on file
(free plans, trials, internal users).

Revenue comes from a CSV the client supplies, one row per customer with monthly revenue.
Cost per customer is the profiled spend scaled to 30 days. This is the inference part of
cost of goods only: hosting, support and other costs come on top, so the margin shown is
an upper bound.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from .adapters.reading import read_text, table_rows
from .analyze import Profile
from .models import InputError

CUSTOMER_COLUMNS = ("customer", "customer_id", "user_id", "user", "tenant", "tenant_id", "account", "account_id")
REVENUE_COLUMNS = ("monthly_revenue_usd", "monthly_revenue", "mrr", "revenue")
DEFAULT_MAX_COST_SHARE = 0.3


@dataclass
class CustomerMargin:
    customer: str
    monthly_cost: float
    monthly_revenue: float | None

    @property
    def cost_share(self) -> float | None:
        if not self.monthly_revenue:
            return None
        return self.monthly_cost / self.monthly_revenue


@dataclass
class MarginSummary:
    rows: list[CustomerMargin]           # customers with revenue, highest cost share first
    unpaid: list[CustomerMargin]         # customers with spend but no revenue on file, costliest first
    max_cost_share: float
    revenue_total: float
    notes: list[str] = field(default_factory=list)

    @property
    def over_threshold(self) -> list[CustomerMargin]:
        return [r for r in self.rows if r.cost_share is not None and r.cost_share > self.max_cost_share]

    @property
    def negative(self) -> list[CustomerMargin]:
        return [r for r in self.rows if r.cost_share is not None and r.cost_share > 1]

    @property
    def unpaid_cost(self) -> float:
        return sum(r.monthly_cost for r in self.unpaid)

    @property
    def cost_total(self) -> float:
        return sum(r.monthly_cost for r in self.rows) + self.unpaid_cost


def customers_text(count: int) -> str:
    return f"{count:,} customer" if count == 1 else f"{count:,} customers"


def _pick(header: list[str], names: tuple[str, ...], what: str) -> str:
    lowered = {h.strip().lower(): h for h in header}
    for name in names:
        if name in lowered:
            return lowered[name]
    raise InputError(f"revenue CSV needs a {what} column (one of: {', '.join(names)})")


_DECIMAL_COMMA = re.compile(r"(?:\d{1,3}(?:[.\s]\d{3})+|\d+),\d{1,2}")


def _money(raw: str, where: str) -> float:
    text = (raw or "").strip().replace("$", "").strip()
    if _DECIMAL_COMMA.fullmatch(text):          # 1.234,50 as spreadsheets in much of Europe write it
        text = text.replace(".", "").replace(",", ".")
    text = re.sub(r"[,\s]", "", text)
    try:
        value = float(text)
    except ValueError as exc:
        raise InputError(f"{where}: cannot read {raw!r} as an amount") from exc
    if not math.isfinite(value):
        raise InputError(f"{where}: cannot read {raw!r} as an amount")
    if value < 0:
        raise InputError(f"{where}: revenue cannot be negative")
    return value


def load_revenue(path: Path) -> dict[str, float]:
    text = read_text(path)
    if not text.strip():
        raise InputError(f"{path}: empty revenue CSV")
    names, rows = table_rows(path, text)
    customer_col = _pick(names, CUSTOMER_COLUMNS, "customer")
    revenue_col = _pick(names, REVENUE_COLUMNS, "monthly revenue")
    revenue: dict[str, float] = {}
    for where, row in rows:
        customer = (row.get(customer_col) or "").strip()
        if not customer:
            continue
        revenue[customer] = revenue.get(customer, 0.0) + _money(row.get(revenue_col, ""), f"{path} {where}")
    if not revenue:
        raise InputError(f"{path}: no customer rows")
    return revenue


def customer_margins(profile: Profile, revenue: dict[str, float],
                     max_cost_share: float = DEFAULT_MAX_COST_SHARE) -> MarginSummary | None:
    if not profile.by_customer:
        return None
    factor = profile.monthly_factor
    notes = []
    if factor is None:
        notes.append("Under one day of data: costs are for the period, not scaled to 30 days.")
        factor = 1.0
    rows, unpaid = [], []
    for customer, stats in profile.by_customer.items():
        margin = CustomerMargin(customer, stats.cost.total * factor, revenue.get(customer))
        (rows if margin.monthly_revenue else unpaid).append(margin)
    rows.sort(key=lambda r: -(r.cost_share or 0))
    unpaid.sort(key=lambda r: -r.monthly_cost)
    unmatched = len(set(revenue) - set(profile.by_customer))
    if unmatched:
        notes.append(f"{customers_text(unmatched)} in the revenue file had no LLM usage in the period.")
    notes.append("Inference cost only: hosting, support and other costs of goods come on top, "
                 "so the margin after LLM cost is an upper bound.")
    return MarginSummary(rows, unpaid, max_cost_share, sum(revenue.get(c, 0.0) for c in profile.by_customer), notes)
