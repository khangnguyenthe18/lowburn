"""Aggregate priced records into a cost profile."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime

from .models import UsageRecord
from .pricing import CostBreakdown, PricedRecord, PriceTable, price_record

DAYS_PER_MONTH = 30.0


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


def _period(records: list[UsageRecord]) -> tuple[datetime | None, datetime | None]:
    starts = [r.start for r in records if r.start]
    ends = [r.end for r in records if r.end]
    if not starts or not ends:
        return None, None
    return min(starts), max(ends)


def _task_stats(priced: list[PricedRecord]) -> TaskStats | None:
    cost_by_task: dict[str, float] = defaultdict(float)
    outcome: dict[str, bool | None] = {}
    for item in priced:
        task_id = item.record.task_id
        if task_id is None:
            continue
        cost_by_task[task_id] += item.cost.total
        if item.record.task_success is not None:
            # A task counts as succeeded if its last reported outcome says so.
            outcome[task_id] = item.record.task_success
        else:
            outcome.setdefault(task_id, None)
    if not cost_by_task:
        return None
    stats = TaskStats(tasks=len(cost_by_task), total_cost=sum(cost_by_task.values()))
    for task_id, result in outcome.items():
        if result is True:
            stats.succeeded += 1
        elif result is False:
            stats.failed += 1
            stats.failed_cost += cost_by_task[task_id]
        else:
            stats.unknown += 1
    return stats


def build_profile(records: list[UsageRecord], table: PriceTable) -> Profile:
    total = Stats()
    by_model: dict[str, Stats] = defaultdict(Stats)
    by_route: dict[str, Stats] = defaultdict(Stats)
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
        tasks=_task_stats(priced_records),
        unpriced=dict(unpriced),
        notes=sorted(notes),
        priced=priced_records,
        price_table=table,
    )
