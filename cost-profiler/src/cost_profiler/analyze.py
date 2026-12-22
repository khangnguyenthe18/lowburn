"""Aggregate priced records into a cost profile."""

from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

from .models import InputError, UsageRecord
from .pricing import CostBreakdown, PricedRecord, PriceTable, gateway_of, price_record

DAYS_PER_MONTH = 30.0
MIN_DAYS_FOR_SPIKES = 7
SPIKE_MAD_SCALE = 3.0     # robust z-score threshold, using MAD scaled to a standard deviation
SPIKE_MIN_RATIO = 1.5     # and at least this many times the median day
MAD_TO_SD = 1.4826
CUSTOMER_SPIKE_MIN_SHARE = 0.25   # a customer's excess over their median day, as a share of the median total day
TREND_MIN_DAYS = 10       # whole days a trend needs, after dropping the first and last days
TREND_Z = 1.96


@dataclass
class Stats:
    """Token and dollar totals for one slice of traffic."""

    requests: int = 0
    uncached_input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    batch_cost: float = 0.0
    cost: CostBreakdown = field(default_factory=CostBreakdown)

    def add(self, priced: PricedRecord) -> None:
        record = priced.record
        self.requests += record.requests
        self.uncached_input_tokens += record.uncached_input_tokens
        self.cache_read_tokens += record.cache_read_tokens
        self.cache_write_tokens += record.cache_write_tokens
        self.output_tokens += record.output_tokens
        self.reasoning_tokens += record.reasoning_tokens
        self.cost.add(priced.cost)
        if record.batch:
            self.batch_cost += priced.cost.total

    def include(self, other: Stats) -> None:
        """Add another slice's totals to this one."""
        self.requests += other.requests
        self.uncached_input_tokens += other.uncached_input_tokens
        self.cache_read_tokens += other.cache_read_tokens
        self.cache_write_tokens += other.cache_write_tokens
        self.output_tokens += other.output_tokens
        self.reasoning_tokens += other.reasoning_tokens
        self.batch_cost += other.batch_cost
        self.cost.add(other.cost)

    @property
    def input_tokens(self) -> int:
        return self.uncached_input_tokens + self.cache_read_tokens + self.cache_write_tokens

    @property
    def cache_hit_rate(self) -> float | None:
        """Share of all input tokens served from cache."""
        return self.cache_read_tokens / self.input_tokens if self.input_tokens else None

    @property
    def reasoning_share(self) -> float | None:
        """Share of output tokens spent reasoning, when any were reported."""
        return self.reasoning_tokens / self.output_tokens if self.reasoning_tokens else None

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


NO_LABEL = "(none)"


@dataclass
class Reported:
    """The cost the input itself reported, beside list price for the same priced rows."""

    requests: int
    reported: float
    list_price: float
    share_of_spend: float   # those rows' share of list-price spend

    @property
    def difference(self) -> float | None:
        return self.reported / self.list_price - 1 if self.list_price else None


def reported_cost(profile: Profile) -> Reported | None:
    items = [item for item in profile.priced if item.record.reported_usd is not None]
    if not items:
        return None
    listed = sum(item.cost.total for item in items)
    total = profile.total.cost.total
    return Reported(requests=sum(item.record.requests for item in items),
                    reported=sum(item.record.reported_usd for item in items),
                    list_price=listed, share_of_spend=listed / total if total else 0.0)


def by_label(profile: Profile, key: str) -> dict[str, Stats]:
    """Spend per value of one label, costliest first; records without the label go to (none).
    Raises InputError when no record carries the label, naming the labels that exist."""
    groups: dict[str, Stats] = defaultdict(Stats)
    seen: set[str] = set()
    for item in profile.priced:
        seen.update(item.record.labels)
        groups[item.record.labels.get(key, NO_LABEL)].add(item)
    if key not in seen:
        found = ", ".join(sorted(seen)[:20]) if seen else "none"
        raise InputError(f"--group-by {key}: no record has a label '{key}' (labels found: {found}). Labels come "
                         "from a labels, tags or metadata object, or feature/team/env/... fields in the log.")
    return dict(sorted(groups.items(), key=lambda kv: -kv[1].cost.total))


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
    rule = _spike_threshold(list(daily.values()))
    if rule is None:
        return []
    median, threshold = rule
    spikes = []
    for day, cost in daily.items():
        if cost > threshold:
            top_route, top_model = _largest_on(profile, day)
            spikes.append(DaySpend(day=day, cost=cost, ratio_to_median=cost / median,
                                   top_route=top_route, top_model=top_model))
    return sorted(spikes, key=lambda s: -s.cost)


def _spike_threshold(values: list[float]) -> tuple[float, float] | None:
    """(median, threshold) for the robust spike rule, or None when the median is zero."""
    median = statistics.median(values)
    if median <= 0:
        return None
    mad = statistics.median(abs(v - median) for v in values)
    return median, max(median * SPIKE_MIN_RATIO, median + SPIKE_MAD_SCALE * MAD_TO_SD * mad)


@dataclass
class SliceSpike:
    """A customer's or route's costliest day, far above its own typical day."""

    name: str
    day: date
    cost: float
    median: float           # the slice's median active day
    requests: int
    median_requests: float
    top: str | None         # the largest route (for a customer) or model (for a route) that day

    @property
    def ratio(self) -> float:
        return self.cost / self.median


def _slice_spikes(profile: Profile, name_of: Callable[[UsageRecord], str | None],
                  top_of: Callable[[PricedRecord], str | None]) -> list[SliceSpike]:
    """Each slice's costliest day, when it is far above that slice's own typical day (the
    unusual_days rule over the days the slice had traffic). Needs a week of active days and an
    excess over the slice's median of at least CUSTOMER_SPIKE_MIN_SHARE of a typical day's total
    spend, so tiny slices do not alert. Largest excess first."""
    cost: dict[str, dict[date, float]] = defaultdict(lambda: defaultdict(float))
    calls: dict[str, dict[date, int]] = defaultdict(lambda: defaultdict(int))
    tops: dict[tuple[str, date], Counter] = defaultdict(Counter)
    for item in profile.priced:
        name = name_of(item.record)
        if name is None or item.record.start is None:
            continue
        day = item.record.start.date()
        cost[name][day] += item.cost.total
        calls[name][day] += item.record.requests
        if top := top_of(item):
            tops[(name, day)][top] += item.cost.total
    daily_total = list(daily_spend(profile).values())
    if not daily_total:
        return []
    floor = statistics.median(daily_total) * CUSTOMER_SPIKE_MIN_SHARE
    spikes = []
    for name, daily in cost.items():
        if len(daily) < MIN_DAYS_FOR_SPIKES:
            continue
        rule = _spike_threshold(list(daily.values()))
        if rule is None:
            continue
        median, threshold = rule
        day, spent = max(daily.items(), key=lambda kv: kv[1])
        if spent <= threshold or spent - median < floor:
            continue
        top = tops[(name, day)].most_common(1)
        spikes.append(SliceSpike(name=name, day=day, cost=spent, median=median, requests=calls[name][day],
                                 median_requests=statistics.median(calls[name].values()),
                                 top=top[0][0] if top else None))
    return sorted(spikes, key=lambda s: -(s.cost - s.median))


def customer_spikes(profile: Profile) -> list[SliceSpike]:
    return _slice_spikes(profile, lambda r: r.customer, lambda item: item.record.route)


def route_spikes(profile: Profile) -> list[SliceSpike]:
    return _slice_spikes(profile, lambda r: r.route, lambda item: item.price_key)


@dataclass
class Trend:
    """A straight-line fit to daily spend (Theil-Sen: the median of all pairwise slopes, so a
    spike day barely moves it), with Sen's 95% interval for the slope."""

    days: int
    first_day: date
    last_day: date
    slope: float          # USD per day, per day
    low: float
    high: float
    level: float          # fitted spend on the last whole day
    next_30_days: float   # the fitted line carried 30 days past the last whole day, floored at 0

    @property
    def direction(self) -> str:
        if self.low > 0:
            return "rising"
        if self.high < 0:
            return "falling"
        return "flat"

    @property
    def weekly_change(self) -> float | None:
        """The slope over a week, as a share of the last fitted day."""
        return self.slope * 7 / self.level if self.level > 0 else None


def trend_values(trend: Trend | None) -> dict[date, float]:
    """The fitted spend for each whole day the trend covers; empty without a trend."""
    if trend is None:
        return {}
    return {trend.first_day + timedelta(days=i): trend.level - trend.slope * (trend.days - 1 - i)
            for i in range(trend.days)}


def _sen_interval(slopes: list[float], n: int) -> tuple[float, float]:
    """95% interval for the Theil-Sen slope from Kendall's S variance (no tie correction)."""
    ordered = sorted(slopes)
    count = len(ordered)
    spread = TREND_Z * math.sqrt(n * (n - 1) * (2 * n + 5) / 18)
    lower = round((count - spread) / 2)          # 1-based rank of the lower limit
    upper = round((count + spread) / 2) + 1      # 1-based rank of the upper limit
    return ordered[max(0, lower - 1)], ordered[min(count - 1, upper - 1)]


def spend_trend(profile: Profile) -> Trend | None:
    """The trend in daily spend over whole days. The first and last calendar days are dropped
    because they are usually partial; days with no traffic inside the range count as zero.
    None with fewer than TREND_MIN_DAYS whole days, or when most of them have no traffic: such
    a log is likely sampled or partial, and a line through its zeros says nothing."""
    daily = daily_spend(profile)
    if len(daily) < 3:
        return None
    first, last = min(daily) + timedelta(days=1), max(daily) - timedelta(days=1)
    n = (last - first).days + 1
    if n < TREND_MIN_DAYS:
        return None
    ys = [daily.get(first + timedelta(days=i), 0.0) for i in range(n)]
    if 2 * sum(1 for y in ys if y > 0) < n:
        return None
    slopes = [(ys[j] - ys[i]) / (j - i) for i in range(n) for j in range(i + 1, n)]
    slope = statistics.median(slopes)
    intercept = statistics.median(y - slope * x for x, y in enumerate(ys))
    low, high = _sen_interval(slopes, n)
    last_x = n - 1
    return Trend(
        days=n, first_day=first, last_day=last, slope=slope, low=low, high=high,
        level=intercept + slope * last_x,
        next_30_days=sum(max(0.0, intercept + slope * (last_x + k)) for k in range(1, 31)),
    )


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


NO_ROUTE = "(no route)"


def tasks_by_route(profile: Profile) -> dict[str, TaskStats]:
    """Task statistics per route, costliest first. A task belongs to the route that carried most
    of its cost, so a task that calls several routes is counted once."""
    route_cost: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for item in profile.priced:
        if item.record.task_id is not None:
            route_cost[item.record.task_id][item.record.route or NO_ROUTE] += item.cost.total
    groups: dict[str, list[tuple[float, bool | None]]] = defaultdict(list)
    for task_id, outcome in task_outcomes(profile.priced).items():
        costs = route_cost[task_id]
        groups[max(costs, key=costs.__getitem__)].append(outcome)
    stats = {route: _outcome_stats(outcomes) for route, outcomes in groups.items()}
    return dict(sorted(stats.items(), key=lambda kv: -kv[1].total_cost))


def _task_stats(priced: list[PricedRecord]) -> TaskStats | None:
    tasks = task_outcomes(priced)
    return _outcome_stats(list(tasks.values())) if tasks else None


def _outcome_stats(outcomes: list[tuple[float, bool | None]]) -> TaskStats:
    stats = TaskStats(tasks=len(outcomes), total_cost=sum(cost for cost, _ in outcomes))
    for cost, result in outcomes:
        if result is True:
            stats.succeeded += 1
        elif result is False:
            stats.failed += 1
            stats.failed_cost += cost
        else:
            stats.unknown += 1
    return stats


def _gateway_note(gateway: str, models: list[str]) -> str:
    example = max(set(models), key=models.count)
    return (f"{len(models):,} rows went through {gateway} (from model names like '{example}'). They are priced "
            "at the model maker's list price for the same model; the cloud or router's own bill can differ "
            "(regional endpoints, fees, commitments or discounts).")


def _undated_note(records: list[UsageRecord]) -> str | None:
    undated = sum(1 for record in records if record.start is None)
    if not undated:
        return None
    if undated == len(records):
        return ("No row has a time, so there is no period, no spend per day and no monthly figure. "
                "Log one with each request, in a field like ts.")
    return (f"No time on {undated:,} of {len(records):,} rows: they count in the totals, "
            "not in the period or in spend per day.")


def _repeated_note(priced: list[PricedRecord]) -> str | None:
    """Rows that say the same thing twice: the same request id, model, time and token counts."""
    seen: set[tuple] = set()
    repeats, cost = 0, 0.0
    for item in priced:
        r = item.record
        if r.request_id is None:
            continue
        key = (r.request_id, r.model, r.start, r.uncached_input_tokens, r.cache_read_tokens, r.cache_write_tokens,
               r.output_tokens)
        if key in seen:
            repeats += 1
            cost += item.cost.total
        seen.add(key)
    if not repeats:
        return None
    return (f"Exact repeats of another row (same request id, model, time and token counts): {repeats:,}, worth "
            f"${cost:,.2f}. If the same export was included twice, the totals are too high by that much.")


def _tier_notes(records: list[UsageRecord]) -> list[str]:
    tiers = Counter(record.tier for record in records if record.tier)
    return [f"Requests on OpenAI's {tier} tier ({count:,}) are priced at Standard rates, so what OpenAI billed "
            "for them differs." for tier, count in tiers.items()]


def build_profile(records: list[UsageRecord], table: PriceTable) -> Profile:
    total = Stats()
    by_model: dict[str, Stats] = defaultdict(Stats)
    by_route: dict[str, Stats] = defaultdict(Stats)
    by_customer: dict[str, Stats] = defaultdict(Stats)
    unpriced: dict[str, int] = defaultdict(int)
    notes: set[str] = set()
    priced_records: list[PricedRecord] = []
    gateways: dict[str, list[str]] = defaultdict(list)

    for record in records:
        priced = price_record(record, table)
        if priced is None:
            unpriced[record.model] += record.requests
            continue
        priced_records.append(priced)
        notes.update(priced.notes)
        if gateway := gateway_of(record.model) or ("OpenRouter" if record.labels.get("gateway") == "openrouter" else None):
            gateways[gateway].append(record.model)
        total.add(priced)
        by_model[priced.price_key].add(priced)
        if record.route:
            by_route[record.route].add(priced)
        if record.customer:
            by_customer[record.customer].add(priced)
        if record.priority_tier:
            notes.add("Priority Tier rows are priced at list rates; under a commitment they bill "
                      "against the commitment instead, so their cost here is overstated.")
        if (tier := priced.price.long_context) and not record.per_request:
            notes.add(f"{priced.price_key} aggregate rows are priced at the standard rate; prompts over "
                      f"{tier.threshold_input_tokens:,} tokens bill at the long-context rate "
                      f"({tier.input / priced.price.input:.1f}x input) and need per-request logs to price."
                      if priced.price.input else
                      f"{priced.price_key} aggregate rows are priced at the standard rate; prompts over "
                      f"{tier.threshold_input_tokens:,} tokens need per-request logs to price.")

    notes.update(_gateway_note(gateway, models) for gateway, models in gateways.items())
    notes.update(_tier_notes(records))
    notes.update(note for note in (_undated_note(records), _repeated_note(priced_records)) if note)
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
