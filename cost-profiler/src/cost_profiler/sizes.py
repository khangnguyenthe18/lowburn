"""Request sizes per route: input and output tokens per request (median and 95th percentile),
the largest output, and how fast the prompt grows from one call to the next within a task.
Cost spread per route: what a request costs at the median, p90 and p99, and the share of spend
in the costliest 1% and 10% of requests, which says whether a few requests drive the bill.
The costliest requests themselves, with their ids, so they can be looked up in the client's logs.

The output percentiles are the evidence for a max_tokens cap; growth per call shows agents
that resend the whole history each turn. Only per-request rows count: aggregated buckets
have no per-request sizes.
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime

from .analyze import Profile
from .pricing import PricedRecord

NO_ROUTE = "(no route)"
MIN_REQUESTS = 5
MIN_GROWTH_TASKS = 3
MIN_TASK_CALLS = 3
MIN_SPREAD_REQUESTS = 100     # below this a p99 is one or two requests
ALL_ROUTES = "All routes"
TOP_REQUESTS = 10
MIN_COSTLY_REQUESTS = 20      # a top 10 of fewer requests than this is most of the log


@dataclass
class RouteSizes:
    route: str
    requests: int
    input_p50: int
    input_p95: int
    output_p50: int
    output_p95: int
    output_max: int
    growth_per_call: float | None   # median over tasks of (last input - first input) / (calls - 1)
    growth_tasks: int


def percentile(values: list, q: float):
    """Nearest-rank percentile of a non-empty list."""
    ordered = sorted(values)
    return ordered[max(0, min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1))]


def _growth(items: list[PricedRecord]) -> tuple[float | None, int]:
    by_task: dict[str, list[PricedRecord]] = defaultdict(list)
    for item in items:
        if item.record.task_id and item.record.start:
            by_task[item.record.task_id].append(item)
    slopes = []
    for calls in by_task.values():
        if len(calls) < MIN_TASK_CALLS:
            continue
        calls.sort(key=lambda p: p.record.start.timestamp())
        first, last = calls[0].record.total_input_tokens, calls[-1].record.total_input_tokens
        slopes.append((last - first) / (len(calls) - 1))
    if len(slopes) < MIN_GROWTH_TASKS:
        return None, len(slopes)
    return statistics.median(slopes), len(slopes)


@dataclass
class CostSpread:
    route: str
    requests: int
    p50: float
    p90: float
    p99: float
    largest: float
    top1_share: float    # share of the route's spend in its costliest 1% of requests (at least one)
    top10_share: float


def _spread(route: str, costs: list[float]) -> CostSpread:
    ordered = sorted(costs)
    total = sum(ordered)

    def top(share: float) -> float:
        count = max(1, math.ceil(len(ordered) * share))
        return sum(ordered[-count:]) / total if total else 0.0

    return CostSpread(route, len(ordered), percentile(ordered, 0.5), percentile(ordered, 0.9),
                      percentile(ordered, 0.99), ordered[-1], top(0.01), top(0.10))


def cost_spread(profile: Profile) -> list[CostSpread]:
    """All routes first, then each route with at least MIN_SPREAD_REQUESTS single-request rows."""
    groups: dict[str, list[float]] = defaultdict(list)
    for item in profile.priced:
        if item.record.per_request and item.record.requests == 1:
            groups[item.record.route or NO_ROUTE].append(item.cost.total)
    everything = [cost for costs in groups.values() for cost in costs]
    if len(everything) < MIN_SPREAD_REQUESTS:
        return []
    order = {name: index for index, name in enumerate(profile.by_route)}
    routes = sorted((route for route, costs in groups.items() if len(costs) >= MIN_SPREAD_REQUESTS),
                    key=lambda route: order.get(route, len(order)))
    rows = [_spread(route, groups[route]) for route in routes]
    return rows if len(rows) == 1 and len(groups) == 1 else [_spread(ALL_ROUTES, everything), *rows]


@dataclass
class CostlyRequest:
    start: datetime | None
    request_id: str | None
    route: str
    customer: str | None
    model: str
    input_tokens: int
    output_tokens: int
    cost: float
    finish: str | None


def costliest_requests(profile: Profile, count: int = TOP_REQUESTS) -> list[CostlyRequest]:
    """The `count` most expensive single requests, costliest first."""
    items = [p for p in profile.priced if p.record.per_request and p.record.requests == 1]
    if len(items) < MIN_COSTLY_REQUESTS:
        return []
    top = sorted(items, key=lambda p: p.cost.total, reverse=True)[:count]
    return [CostlyRequest(p.record.start, p.record.request_id, p.record.route or NO_ROUTE, p.record.customer,
                          p.record.model, p.record.total_input_tokens, p.record.output_tokens, p.cost.total,
                          p.record.finish) for p in top]


def request_sizes(profile: Profile) -> list[RouteSizes]:
    groups: dict[str, list[PricedRecord]] = defaultdict(list)
    for item in profile.priced:
        if item.record.per_request:
            groups[item.record.route or NO_ROUTE].append(item)
    order = {name: index for index, name in enumerate(profile.by_route)}
    rows = []
    for route, items in groups.items():
        if len(items) < MIN_REQUESTS:
            continue
        inputs = [i.record.total_input_tokens for i in items]
        outputs = [i.record.output_tokens for i in items]
        growth, growth_tasks = _growth(items)
        rows.append(RouteSizes(route, len(items), percentile(inputs, 0.5), percentile(inputs, 0.95),
                               percentile(outputs, 0.5), percentile(outputs, 0.95), max(outputs),
                               growth, growth_tasks))
    return sorted(rows, key=lambda r: order.get(r.route, len(order)))
