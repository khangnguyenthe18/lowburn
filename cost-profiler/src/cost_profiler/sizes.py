"""Request sizes per route: input and output tokens per request (median and 95th percentile),
the largest output, and how fast the prompt grows from one call to the next within a task.

The output percentiles are the evidence for a max_tokens cap; growth per call shows agents
that resend the whole history each turn. Only per-request rows count: aggregated buckets
have no per-request sizes.
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from dataclasses import dataclass

from .analyze import Profile
from .pricing import PricedRecord

NO_ROUTE = "(no route)"
MIN_REQUESTS = 5
MIN_GROWTH_TASKS = 3
MIN_TASK_CALLS = 3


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


def percentile(values: list[int], q: float) -> int:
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
