"""Turn a profile into savings opportunities, ranked by estimated dollars.

Every estimate is for the profiled period (the report scales to 30 days) and states
its basis. Estimates are ceilings or what-ifs, never promises: free wins must still be
verified from usage after the change, tradeoffs need an eval before shipping.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from .analyze import Profile, Stats
from .pricing import ModelPrice, PricedRecord

FREE = "free"          # lowers cost without lowering quality
TRADEOFF = "tradeoff"  # may change quality; needs an eval first

LOW_CACHE_HIT = 0.5
WEAK_CACHE_REUSE = 1.0   # reads per written token below this: writes rarely pay back
OUTPUT_HEAVY = 0.4
DOMINANT_MODEL = 0.6
TOP_ROUTES = 3


def _cache_action(price: ModelPrice) -> str:
    if price.provider != "google":
        return ("Check for volatile content (timestamps, IDs, unsorted JSON, changing tool "
                "lists) above the cache breakpoint; add a breakpoint on the static prefix.")
    size = f"{price.min_cache_tokens:,}+" if price.min_cache_tokens else "a minimum number of"
    return (f"Gemini caches implicitly, only for prompts of {size} tokens, matching from the "
            "first token: put static content (system instruction, tools, documents) first and "
            "byte-identical, volatile content last, and send requests sharing a prefix close "
            "together in time.")


@dataclass
class Finding:
    key: str
    kind: str
    title: str
    savings: float | None
    basis: str
    action: str


@dataclass
class Assumptions:
    target_cache_hit: float = 0.7


def _write_premium(item: PricedRecord) -> float:
    """What this record paid for cache writes above the plain input price."""
    record, price = item.record, item.price
    weighted_write_rate = (record.cache_write_short_tokens * price.cache_write_short
                           + record.cache_write_long_tokens * price.cache_write_long)
    if not weighted_write_rate:
        return 0.0
    plain_rate = price.input * record.cache_write_tokens
    return item.cost.cache_write * (1 - plain_rate / weighted_write_rate)


def _cacheable(model: str, stats: Stats, profile: Profile, minimum: int | None) -> tuple[Stats, bool]:
    """The traffic that could read a cache, and whether it includes rows of unknown size.

    With no known minimum that is all of it. Otherwise it is per-request rows at or over the
    minimum, plus aggregate rows, whose prompt sizes cannot be checked."""
    if minimum is None:
        return stats, False
    pool, unsized = Stats(), False
    for item in profile.priced:
        if item.price_key != model:
            continue
        record = item.record
        if not record.per_request:
            unsized = True
            pool.add(item)
        elif record.total_input_tokens >= minimum:
            pool.add(item)
    return pool, unsized


def _uncacheable(model: str, profile: Profile, minimum: int) -> Finding:
    longest = max(p.record.total_input_tokens for p in profile.priced if p.price_key == model)
    return Finding(
        key=f"cache-hit:{model}",
        kind=FREE,
        title=f"Caching cannot apply on {model}: every prompt is under {minimum:,} tokens",
        savings=None,
        basis=(f"{model} caches only prompts of {minimum:,}+ input tokens; the longest logged "
               f"prompt was {longest:,}"),
        action=("Look for savings in input size (what tools and retrieval return) and output length "
                "instead. Caching becomes available only if prompts grow past the minimum, with the "
                "static part first."),
    )


def _caching(model: str, stats: Stats, profile: Profile, target: float) -> Finding | None:
    if not stats.input_tokens:
        return None
    price = profile.price_table.models[model]
    minimum = price.min_cache_tokens
    pool, unsized = _cacheable(model, stats, profile, minimum)
    if minimum is not None and not pool.input_tokens:
        return _uncacheable(model, profile, minimum)
    hit = pool.cache_hit_rate
    if hit is None or hit >= min(LOW_CACHE_HIT, target) or not pool.uncached_input_tokens:
        return None
    effective_rate = pool.cost.uncached_input / pool.uncached_input_tokens
    moved = min(pool.uncached_input_tokens, (target - hit) * pool.input_tokens)
    savings = moved * effective_rate * (1 - price.cache_read / price.input)
    basis = (f"if the hit rate rose to {target:.0%} (assumption, --target-cache-hit); "
             f"ignores the extra cache writes needed to get there")
    if minimum is not None:
        basis += (f"; counts only requests of {minimum:,}+ input tokens, the caching minimum "
                  f"({pool.input_tokens / stats.input_tokens:.0%} of this model's input)")
        if unsized:
            basis += "; aggregate rows count as eligible because their prompt sizes are unknown"
    return Finding(
        key=f"cache-hit:{model}",
        kind=FREE,
        title=f"Low cache hit rate on {model} ({stats.cache_hit_rate:.0%})",
        savings=savings,
        basis=basis,
        action=_cache_action(price),
    )


def _cache_writes(model: str, profile: Profile) -> Finding | None:
    items = [p for p in profile.priced if p.price_key == model]
    writes = sum(p.record.cache_write_tokens for p in items)
    reads = sum(p.record.cache_read_tokens for p in items)
    if not writes or reads / writes >= WEAK_CACHE_REUSE:
        return None
    premium = sum(_write_premium(p) for p in items)
    if premium <= 0:
        return None
    return Finding(
        key=f"cache-writes:{model}",
        kind=FREE,
        title=f"Cache writes on {model} are rarely read back ({reads / writes:.2f} reads per written token)",
        savings=premium,
        basis="the write premium paid above plain input price; a ceiling",
        action=("Move the breakpoint to the end of the shared prefix so unique per-request "
                "content is not written; prefer the 5-minute TTL when requests are under 5 minutes apart."),
    )


def _output_heavy(model: str, stats: Stats) -> Finding | None:
    share = stats.output_cost_share
    if share is None or share < OUTPUT_HEAVY:
        return None
    return Finding(
        key=f"output:{model}",
        kind=FREE,
        title=f"Output is {share:.0%} of spend on {model}",
        savings=0.10 * stats.cost.output,
        basis="per 10% fewer output tokens",
        action=("Specify answer format and length in the prompt, set max_tokens per route, "
                "and stop the model restating its inputs."),
    )


def _batch(profile: Profile) -> list[Finding]:
    by_route: dict[str, float] = defaultdict(float)
    unrouted = 0.0
    for item in profile.priced:
        record = item.record
        if record.batch or record.fast:
            continue  # already batched, or fast mode (not batchable)
        if record.route:
            by_route[record.route] += item.cost.total
        else:
            unrouted += item.cost.total
    discount = profile.price_table.batch_discount
    ranked = sorted(by_route.items(), key=lambda kv: -kv[1])[:TOP_ROUTES]
    findings = [
        Finding(
            key=f"batch:{route}",
            kind=FREE,
            title=f"Batch API for '{route}' if no one waits on it",
            savings=cost * discount,
            basis=f"{discount:.0%} off this route's standard-tier spend; only for traffic no user waits on",
            action="Confirm the route is offline work (nightly jobs, evals, backfills), then move it to batches.",
        )
        for route, cost in ranked
        if cost > 0
    ]
    if unrouted > 0:
        # Without a route we cannot tell offline work from interactive work, so no number.
        findings.append(Finding(
            key="batch:unsegmented",
            kind=FREE,
            title="Batch API: some spend has no route, so offline work cannot be found",
            savings=None,
            basis="not estimated: needs traffic split by route, workspace or API key",
            action="Re-export grouped by workspace or API key, or log a route per request, then rerun.",
        ))
    return findings


def _failed_tasks(profile: Profile) -> Finding | None:
    tasks = profile.tasks
    if not tasks or not tasks.failed or tasks.total_cost <= 0:
        return None
    return Finding(
        key="failed-tasks",
        kind=TRADEOFF,
        title=f"{tasks.failed} of {tasks.tasks} tasks failed, costing {tasks.failed_cost / tasks.total_cost:.0%} of task spend",
        savings=tasks.failed_cost,
        basis="spend on tasks that did not complete; a ceiling",
        action="Read failed traces first: a cheaper config that fails more is not cheaper per completed task.",
    )


def _dominant_model(profile: Profile) -> Finding | None:
    total = profile.total.cost.total
    if not total or not profile.by_model:
        return None
    model, stats = next(iter(profile.by_model.items()))
    share = stats.cost.total / total
    if share < DOMINANT_MODEL:
        return None
    return Finding(
        key=f"model-mix:{model}",
        kind=TRADEOFF,
        title=f"{model} carries {share:.0%} of spend",
        savings=None,
        basis="not estimated: depends on eval results",
        action=("With an eval in place, compare cost per completed task at lower effort and on a "
                "smaller model for the simple routes."),
    )


def find_opportunities(profile: Profile, assumptions: Assumptions | None = None) -> list[Finding]:
    assumptions = assumptions or Assumptions()
    findings: list[Finding] = []
    for model, stats in profile.by_model.items():
        for finding in (
            _caching(model, stats, profile, assumptions.target_cache_hit),
            _cache_writes(model, profile),
            _output_heavy(model, stats),
        ):
            if finding:
                findings.append(finding)
    findings.extend(_batch(profile))
    for finding in (_failed_tasks(profile), _dominant_model(profile)):
        if finding:
            findings.append(finding)
    # Free wins before tradeoffs, then by dollars; unestimated last.
    return sorted(findings, key=lambda f: (f.kind != FREE, f.savings is None, -(f.savings or 0)))
