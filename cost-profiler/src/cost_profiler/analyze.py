"""Aggregate priced records into a cost profile."""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime

from .models import UsageRecord
from .pricing import CostBreakdown, PricedRecord, PriceTable, price_record

DAYS_PER_MONTH = 30.0
MIN_DAYS_FOR_SPIKES = 7
SPIKE_MAD_SCALE = 3.0     # robust z-score threshold, using MAD scaled to a standard deviation
SPIKE_MIN_RATIO = 1.5     # and at least this many times the median day
MAD_TO_SD = 1.4826


@dataclass
class Stats:
    """Token and dollar totals for one slice of traffic."""

    requests: int = 0
    uncached_input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    batch_cost: float = 0.0
    cost: CostBreakdown = field(default_factory=CostBreakdown)

    def add(self, priced: PricedRecord) -> None:
        record = priced.record
        self.requests += record.requests
        self.uncached_input_tokens += record.uncached_input_tokens
        self.cache_read_tokens += record.cache_read_tokens
        self.cache_write_tokens += record.cache_write_tokens
        self.output_tokens += record.output_tokens
        self.cost.add(priced.cost)
        if record.batch:
            self.batch_cost += priced.cost.total

    @property
    def input_tokens(self) -> int:
        return self.uncached_input_tokens + self.cache_read_tokens + self.cache_write_tokens

    @property
    def cache_hit_rate(self) -> float | None:
        """Share of all input tokens served from cache."""
        return self.cache_read_tokens / self.input_tokens if self.input_tokens else None

    @property
    def output_cost_share(self) -> float | None:
        total = self.cost.total
        return self.cost.output / total if total else None

    @property
    def cost_per_request(self) -> float | None:
        return self.cost.total / self.requests if self.requests else None


@dataclass
class TaskStats:
    tasks: int = 0
    succeeded: int = 0
    failed: int = 0
    unknown: int = 0
    total_cost: float = 0.0
    failed_cost: float = 0.0

    @property
    def cost_per_task(self) -> float | None:
        return self.total_cost / self.tasks if self.tasks else None

    @property
    def cost_per_completed_task(self) -> float | None:
        """All spend (failed tasks included) divided by tasks that succeeded."""
        if not self.succeeded:
            return None
        return self.total_cost / self.succeeded


@dataclass
class Profile:
    period_start: datetime | None
    period_end: datetime | None
    total: Stats
    by_model: dict[str, Stats]
    by_route: dict[str, Stats]
    by_customer: dict[str, Stats]
    tasks: TaskStats | None
    unpriced: dict[str, int]
    notes: list[str]
    priced: list[PricedRecord]
    price_table: PriceTable

    @property
    def days(self) -> float | None:
        if not self.period_start or not self.period_end:
            return None
        seconds = (self.period_end - self.period_start).total_seconds()
        return seconds / 86400 if seconds > 0 else None

    @property
    def monthly_factor(self) -> float | None:
        """Multiply a period total by this to get a 30-day figure.
        None when the data covers less than a day, where projection is noise."""
        days = self.days
        if days is None or days < 1:
            return None
        return DAYS_PER_MONTH / days

    @property
    def top_customer_decile_share(self) -> float | None:
        """Share of customer-attributed spend from the costliest 10% of customers."""
        if len(self.by_customer) < 10:
            return None
        costs = [stats.cost.total for stats in self.by_customer.values()]  # sorted by spend
        total = sum(costs)
        top = costs[: max(1, len(costs) // 10)]
        return sum(top) / total if total else None


@dataclass
class DaySpend:
    day: date
    cost: float
    ratio_to_median: float
    top_route: str | None
    top_model: str


def daily_spend(profile: Profile) -> dict[date, float]:
    """Spend per calendar day of the records' start times, oldest first. Undated rows are left out."""
    daily: dict[date, float] = defaultdict(float)
    for item in profile.priced:
        if item.record.start is not None:
            daily[item.record.start.date()] += item.cost.total
    return dict(sorted(daily.items()))


def _largest_on(profile: Profile, day: date) -> tuple[str | None, str]:
    routes: Counter = Counter()
    models: Counter = Counter()
    for item in profile.priced:
        if item.record.start is not None and item.record.start.date() == day:
            if item.record.route:
                routes[item.record.route] += item.cost.total
            models[item.price_key] += item.cost.total
    top_route = routes.most_common(1)[0][0] if routes else None
    return top_route, models.most_common(1)[0][0]


def unusual_days(profile: Profile) -> list[DaySpend]:
    """Days whose spend is far above a typical day: over SPIKE_MAD_SCALE robust deviations
    above the median and at least SPIKE_MIN_RATIO times it. Needs a week of dated records."""
    daily = daily_spend(profile)
    if len(daily) < MIN_DAYS_FOR_SPIKES:
        return []
    median = statistics.median(daily.values())
    if median <= 0:
        return []
    mad = statistics.median(abs(v - median) for v in daily.values())
    threshold = max(median * SPIKE_MIN_RATIO, median + SPIKE_MAD_SCALE * MAD_TO_SD * mad)
    spikes = []
    for day, cost in daily.items():
        if cost > threshold:
            top_route, top_model = _largest_on(profile, day)
            spikes.append(DaySpend(day=day, cost=cost, ratio_to_median=cost / median,
                                   top_route=top_route, top_model=top_model))
    return sorted(spikes, key=lambda s: -s.cost)


def _period(records: list[UsageRecord]) -> tuple[datetime | None, datetime | None]:
    starts = [r.start for r in records if r.start]
    ends = [r.end for r in records if r.end]
    if not starts or not ends:
        return None, None
    return min(starts), max(ends)


def task_outcomes(priced: list[PricedRecord]) -> dict[str, tuple[float, bool | None]]:
    """Cost and outcome per task_id. A task's outcome is the last one reported for it."""
    cost_by_task: dict[str, float] = defaultdict(float)
    outcome: dict[str, bool | None] = {}
    for item in priced:
        task_id = item.record.task_id
        if task_id is None:
            continue
        cost_by_task[task_id] += item.cost.total
        if item.record.task_success is not None:
            outcome[task_id] = item.record.task_success
        else:
            outcome.setdefault(task_id, None)
    return {task_id: (cost, outcome[task_id]) for task_id, cost in cost_by_task.items()}


def _task_stats(priced: list[PricedRecord]) -> TaskStats | None:
    tasks = task_outcomes(priced)
    if not tasks:
        return None
    stats = TaskStats(tasks=len(tasks), total_cost=sum(cost for cost, _ in tasks.values()))
    for cost, result in tasks.values():
        if result is True:
            stats.succeeded += 1
        elif result is False:
            stats.failed += 1
            stats.failed_cost += cost
        else:
            stats.unknown += 1
    return stats


def build_profile(records: list[UsageRecord], table: PriceTable) -> Profile:
    total = Stats()
    by_model: dict[str, Stats] = defaultdict(Stats)
    by_route: dict[str, Stats] = defaultdict(Stats)
    by_customer: dict[str, Stats] = defaultdict(Stats)
    unpriced: dict[str, int] = defaultdict(int)
    notes: set[str] = set()
    priced_records: list[PricedRecord] = []

    for record in records:
        priced = price_record(record, table)
        if priced is None:
            unpriced[record.model] += record.requests
            continue
        priced_records.append(priced)
        notes.update(priced.notes)
        total.add(priced)
        by_model[priced.price_key].add(priced)
        if record.route:
            by_route[record.route].add(priced)
        if record.customer:
            by_customer[record.customer].add(priced)
        if record.priority_tier:
            notes.add("Priority Tier rows are priced at list rates; under a commitment they bill "
                      "against the commitment instead, so their cost here is overstated.")
        if record.model.startswith("claude-haiku-5-5") and not record.per_request:
            notes.add("Claude Haiku 5.5 aggregate rows are priced at the up-to-100K-token rate; "
                      "prompts over 100K tokens cost 5x more and need per-request logs to price.")

    kinds = {record.per_request for record in records}
    if kinds == {True, False}:
        notes.add("Inputs mix aggregated exports and per-request logs. If they cover the same "
                  "traffic, every total double counts it: profile them separately.")

    start, end = _period(records)
    return Profile(
        period_start=start,
        period_end=end,
        total=total,
        by_model=dict(sorted(by_model.items(), key=lambda kv: -kv[1].cost.total)),
        by_route=dict(sorted(by_route.items(), key=lambda kv: -kv[1].cost.total)),
        by_customer=dict(sorted(by_customer.items(), key=lambda kv: -kv[1].cost.total)),
        tasks=_task_stats(priced_records),
        unpriced=dict(unpriced),
        notes=sorted(notes),
        priced=priced_records,
        price_table=table,
    )
