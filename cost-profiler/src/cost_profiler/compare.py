"""Compare a baseline period with a period after changes: a savings statement.

Totals depend on traffic volume, so the comparison is on a unit cost: cost per completed
task when both periods log task outcomes, cost per request otherwise. Both periods are
priced with the same price table, so a provider's price change never shows up as a saving.

The 95% interval on the relative change uses the delta method on the log of each period's
ratio estimate (cost summed over units divided by successes summed over units), treating
units as independent. It needs per-request rows (or task ids); aggregated exports get a
point estimate only.

A task id found in both periods is the same task run twice, as when an eval runs before and after
a change. Then the two estimates are not independent: a task that is dear in one period is dear in
the other, and what they share says nothing about the change. The interval subtracts that
covariance, which narrows it. With no ids in common the covariance is zero, and with ids that
match by accident it is close to zero, so there is nothing to switch on.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .analyze import Profile, task_outcomes
from .pricing import PricedRecord

Z95 = 1.96
MIN_UNITS_FOR_INTERVAL = 2
FEW_UNITS = 30
PAIRED_NOTE_SHARE = 0.1       # of the smaller period's tasks: fewer in common hardly move the interval

PER_TASK = "cost per completed task"
PER_REQUEST = "cost per request"

SAVED = "saved"
NO_CHANGE = "no measurable change"
COST_UP = "cost went up"
NOT_A_SAVING = "not a saving"   # cost fell, but task success fell by more than the noise
UNKNOWN = "unknown"

QUALITY_HELD = "held"
QUALITY_DROPPED = "dropped"
QUALITY_UNCLEAR = "lower, within noise"
QUALITY_UNKNOWN = "not logged"


@dataclass
class UnitCost:
    """One period's unit cost as the ratio sum(cost) / sum(units)."""

    value: float | None
    units: int            # completed tasks, or requests
    samples: int          # tasks or requests the ratio is built from
    log_se: float | None  # standard error of log(value); None when it cannot be estimated


@dataclass
class Quality:
    before: float | None
    after: float | None
    diff_low: float | None = None
    diff_high: float | None = None
    status: str = QUALITY_UNKNOWN


@dataclass
class SliceChange:
    name: str
    before: UnitCost
    after: UnitCost
    change: float | None
    before_share: float | None
    after_share: float | None


@dataclass
class Comparison:
    metric: str
    before_profile: Profile
    after_profile: Profile
    before: UnitCost
    after: UnitCost
    change: float | None
    low: float | None
    high: float | None
    verdict: str
    quality: Quality
    period_savings: float | None
    monthly_savings: float | None
    paired_tasks: int = 0      # task ids found in both periods
    by_route: list[SliceChange] = field(default_factory=list)
    model_share: list[tuple[str, float | None, float | None]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _ratio(pairs: list[tuple[float, int]]) -> UnitCost:
    """Ratio estimate sum(c)/sum(s) with a delta-method standard error on its log."""
    n = len(pairs)
    total_cost = sum(c for c, _ in pairs)
    total_units = sum(s for _, s in pairs)
    if not total_units:
        return UnitCost(None, 0, n, None)
    value = total_cost / total_units
    if n < MIN_UNITS_FOR_INTERVAL or value <= 0:
        return UnitCost(value, total_units, n, None)
    mean_units = total_units / n
    residual_ss = sum((c - value * s) ** 2 for c, s in pairs)
    variance = residual_ss / (n * (n - 1)) / mean_units ** 2
    return UnitCost(value, total_units, n, math.sqrt(variance) / value)


def _task_pairs(priced: list[PricedRecord]) -> dict[str, tuple[float, int]]:
    return {task: (cost, 1 if ok is True else 0) for task, (cost, ok) in task_outcomes(priced).items()}


def _covariance(before: dict[str, float], after: dict[str, float]) -> float:
    """Of the two periods' means, from the tasks they share. Both hold deviations from their own mean."""
    shared = before.keys() & after.keys()
    if len(shared) < MIN_UNITS_FOR_INTERVAL:
        return 0.0
    product = sum(before[task] * after[task] for task in shared)
    return product / (len(before) * len(after)) * len(shared) / (len(shared) - 1)


def _log_cost_deviations(tasks: dict[str, tuple[float, int]], value: float) -> dict[str, float]:
    """How far each task pulls the log of the unit cost from its value (the delta method's linear term)."""
    mean_cost = sum(cost for cost, _ in tasks.values()) / len(tasks)
    return {task: (cost - value * done) / mean_cost for task, (cost, done) in tasks.items()}


def _paired_covariance(before: Profile, after: Profile, b: UnitCost, a: UnitCost) -> float:
    if not b.value or not a.value:
        return 0.0
    return _covariance(_log_cost_deviations(_task_pairs(before.priced), b.value),
                       _log_cost_deviations(_task_pairs(after.priced), a.value))


def _request_unit_cost(priced: list[PricedRecord]) -> UnitCost:
    if priced and all(item.record.requests == 1 for item in priced):
        return _ratio([(item.cost.total, 1) for item in priced])
    requests = sum(item.record.requests for item in priced)
    cost = sum(item.cost.total for item in priced)
    return UnitCost(cost / requests if requests else None, requests, len(priced), None)


def _has_successes(profile: Profile) -> bool:
    return bool(profile.tasks and profile.tasks.succeeded)


def _unit_cost(metric: str, priced: list[PricedRecord]) -> UnitCost:
    if metric == PER_TASK:
        return _ratio(list(_task_pairs(priced).values()))
    return _request_unit_cost(priced)


def _change(before: UnitCost, after: UnitCost,
            covariance: float = 0.0) -> tuple[float | None, float | None, float | None]:
    if not before.value or after.value is None:
        return None, None, None
    change = after.value / before.value - 1
    if before.log_se is None or after.log_se is None or after.value <= 0:
        return change, None, None
    log_change = math.log(after.value / before.value)
    spread = Z95 * math.sqrt(max(0.0, before.log_se ** 2 + after.log_se ** 2 - 2 * covariance))
    return change, math.exp(log_change - spread) - 1, math.exp(log_change + spread) - 1


def _verdict(change: float | None, low: float | None, high: float | None) -> str:
    if change is None:
        return UNKNOWN
    if low is None or high is None:
        return SAVED if change < 0 else COST_UP if change > 0 else NO_CHANGE
    if high < 0:
        return SAVED
    if low > 0:
        return COST_UP
    return NO_CHANGE


def _success_rate(profile: Profile) -> tuple[float | None, int]:
    tasks = profile.tasks
    known = (tasks.succeeded + tasks.failed) if tasks else 0
    return (tasks.succeeded / known, known) if known else (None, 0)


def _success_deviations(profile: Profile, rate: float) -> dict[str, float]:
    return {task: ok - rate for task, (_, ok) in task_outcomes(profile.priced).items() if ok is not None}


def _quality(before: Profile, after: Profile) -> Quality:
    p_before, n_before = _success_rate(before)
    p_after, n_after = _success_rate(after)
    if p_before is None or p_after is None:
        return Quality(p_before, p_after)
    diff = p_after - p_before
    shared = _covariance(_success_deviations(before, p_before), _success_deviations(after, p_after))
    se = math.sqrt(max(0.0, p_before * (1 - p_before) / n_before + p_after * (1 - p_after) / n_after - 2 * shared))
    low, high = diff - Z95 * se, diff + Z95 * se
    if diff >= 0:
        status = QUALITY_HELD
    elif high < 0:
        status = QUALITY_DROPPED
    else:
        status = QUALITY_UNCLEAR
    return Quality(p_before, p_after, low, high, status)


def _routes(metric: str, before: Profile, after: Profile) -> list[SliceChange]:
    routes = [r for r in before.by_route if r in after.by_route]
    total_before = before.total.cost.total
    total_after = after.total.cost.total
    changes = []
    for route in routes:
        b = _unit_cost(metric, [p for p in before.priced if p.record.route == route])
        a = _unit_cost(metric, [p for p in after.priced if p.record.route == route])
        change, _, _ = _change(b, a)
        changes.append(SliceChange(
            name=route,
            before=b,
            after=a,
            change=change,
            before_share=before.by_route[route].cost.total / total_before if total_before else None,
            after_share=after.by_route[route].cost.total / total_after if total_after else None,
        ))
    return changes


def _model_share(before: Profile, after: Profile) -> list[tuple[str, float | None, float | None]]:
    def share(profile: Profile, model: str) -> float | None:
        total = profile.total.cost.total
        stats = profile.by_model.get(model)
        return stats.cost.total / total if stats and total else (0.0 if total else None)

    models = list(dict.fromkeys([*after.by_model, *before.by_model]))
    return [(model, share(before, model), share(after, model)) for model in models]


def _paired_tasks(before: Profile, after: Profile) -> int:
    return len(task_outcomes(before.priced).keys() & task_outcomes(after.priced).keys())


def _notes(metric: str, before: Profile, after: Profile, b: UnitCost, a: UnitCost, paired: int) -> list[str]:
    notes = ["Both periods are priced with the same list-price table, so provider price changes "
             "are not counted as savings or losses."]
    if metric == PER_REQUEST:
        if before.tasks or after.tasks:
            notes.append("Only one period logs task outcomes, so the comparison falls back to cost "
                         "per request, which cannot see whether answers still succeed.")
        else:
            notes.append("No task outcomes are logged, so this compares cost per request. Fewer, "
                         "cheaper requests are only a saving if the work still gets done: log "
                         "task_id and task_success to measure cost per completed task.")
    if b.log_se is None or a.log_se is None:
        notes.append("No interval: it needs per-request rows or task ids in both periods.")
    elif metric == PER_TASK and paired >= max(MIN_UNITS_FOR_INTERVAL, PAIRED_NOTE_SHARE * min(b.samples, a.samples)):
        notes.append(f"{paired:,} task ids are in both periods, so the interval compares each of those tasks with itself.")
    if b.log_se is not None and a.log_se is not None and min(b.samples, a.samples) < FEW_UNITS:
        notes.append(f"Under {FEW_UNITS} {'tasks' if metric == PER_TASK else 'requests'} in a period: "
                     "the interval is a rough guide.")
    for label, profile in (("before", before), ("after", after)):
        tasks = profile.tasks
        if metric == PER_TASK and tasks and tasks.unknown:
            notes.append(f"{tasks.unknown:,} {label}-period tasks have no outcome; their spend counts, "
                         "but they cannot count as completed.")
        if profile.unpriced:
            names = ", ".join(sorted(profile.unpriced))
            notes.append(f"Not priced in the {label} period: {names}. Their spend is missing.")
    if after.monthly_factor is None:
        notes.append("The after period covers under a day, so no 30-day figure is given.")
    return notes


def compare(before: Profile, after: Profile) -> Comparison:
    metric = PER_TASK if _has_successes(before) and _has_successes(after) else PER_REQUEST
    b = _unit_cost(metric, before.priced)
    a = _unit_cost(metric, after.priced)
    paired = _paired_tasks(before, after) if metric == PER_TASK else 0
    change, low, high = _change(b, a, _paired_covariance(before, after, b, a) if paired else 0.0)
    quality = _quality(before, after)
    verdict = _verdict(change, low, high)
    if verdict == SAVED and quality.status == QUALITY_DROPPED:
        verdict = NOT_A_SAVING

    period_savings = monthly = None
    if b.value is not None and a.value is not None:
        period_savings = (b.value - a.value) * a.units
        if after.monthly_factor is not None:
            monthly = period_savings * after.monthly_factor

    return Comparison(
        metric=metric,
        before_profile=before,
        after_profile=after,
        before=b,
        after=a,
        change=change,
        low=low,
        high=high,
        verdict=verdict,
        quality=quality,
        period_savings=period_savings,
        monthly_savings=monthly,
        paired_tasks=paired,
        by_route=_routes(metric, before, after),
        model_share=_model_share(before, after),
        notes=_notes(metric, before, after, b, a, paired),
    )
