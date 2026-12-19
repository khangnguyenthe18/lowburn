"""Turn a profile into savings opportunities, ranked by estimated dollars.

Every estimate is for the profiled period (the report scales to 30 days) and states
its basis. Estimates are ceilings or what-ifs, never promises: free wins must still be
verified from usage after the change, tradeoffs need an eval before shipping.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime

from .analyze import Profile, Stats
from .models import InputError
from .pricing import ModelPrice, PricedRecord, price_record
from .prompts import block_end, overlap, tokens

FREE = "free"          # lowers cost without lowering quality
TRADEOFF = "tradeoff"  # may change quality; needs an eval first

LOW_CACHE_HIT = 0.5
WEAK_CACHE_REUSE = 1.0   # reads per written token below this: writes rarely pay back
OUTPUT_HEAVY = 0.4
DOMINANT_MODEL = 0.6
TOP_ROUTES = 3
RETRY_WINDOW_SECONDS = 120   # an identical prompt re-sent within this gap counts as a repeat
MIN_REPEATS = 3
MIN_REPEAT_SHARE = 0.01
LOOP_FACTOR = 3              # a task with this many times the route's median calls is a long loop
LOOP_MIN_CALLS = 10
LOOP_MIN_TASKS = 10          # a route needs this many tasks before its median means anything
PREFIX_MIN_REQUESTS = 20     # fingerprinted requests a (model, route) needs before judging its prefix
PREFIX_MIN_BROKEN_SHARE = 0.5
PREFIX_DEFAULT_MIN_TOKENS = 1024
PREFIX_WINDOW_SECONDS = 300  # requests further apart than a typical cache lifetime are not compared
IDENTICAL_WINDOW_SECONDS = 24 * 3600
CHAINED_SHARE = 0.5          # a route where this share of tasks makes several calls is not batchable
CHAINED_MIN_TASKS = 5
MIN_IDENTICAL = 10
MIN_IDENTICAL_SHARE = 0.01


def _cache_action(price: ModelPrice) -> str:
    if price.provider == "openai":
        size = f"{price.min_cache_tokens:,}+" if price.min_cache_tokens else "long enough"
        writes = ("cache writes are billed (1.25x input for 30 minutes, 2.5x for 12 hours), so pick the "
                  "retention that matches how often the prefix repeats" if price.cache_write_short > price.input
                  else "writes cost nothing extra")
        return (f"OpenAI caches prompts of {size} tokens automatically, matching from the first token: keep "
                f"instructions, tools and examples first and byte-identical, volatile content last; "
                f"on this model {writes}.")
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
    # What-if repricing: the same token counts priced on another model, {from: to}.
    reprice: dict[str, str] = field(default_factory=dict)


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


def _chained_routes(profile: Profile) -> set[str]:
    """Routes whose tasks mostly make several calls in a row, each waiting on the last (agents,
    multi-step chains): the Batch API's hours of latency would stall every step."""
    calls: dict[str, int] = defaultdict(int)
    route_of: dict[str, str] = {}
    for item in profile.priced:
        record = item.record
        if record.task_id and record.route and not record.batch:
            calls[record.task_id] += record.requests
            route_of.setdefault(record.task_id, record.route)
    tasks: dict[str, list[int]] = defaultdict(list)
    for task_id, route in route_of.items():
        tasks[route].append(calls[task_id])
    return {route for route, counts in tasks.items()
            if len(counts) >= CHAINED_MIN_TASKS and sum(c > 1 for c in counts) >= CHAINED_SHARE * len(counts)}


def _batch(profile: Profile) -> list[Finding]:
    """Routes to move to the Batch API if no one waits on them. Routes whose tasks chain several
    calls are skipped; spend without a route gets an unestimated note instead."""
    chained = _chained_routes(profile)
    by_route: dict[str, float] = defaultdict(float)
    unrouted = 0.0
    for item in profile.priced:
        record = item.record
        if record.batch or record.fast:
            continue  # already batched, or fast mode (not batchable)
        if record.route in chained:
            continue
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


def _close_in_time(earlier: datetime | None, later: datetime | None) -> bool:
    if earlier is None or later is None:
        return True  # undated rows: identical prompts in one task are still suspect
    return abs(later.timestamp() - earlier.timestamp()) <= RETRY_WINDOW_SECONDS


def _same_prompt(a: PricedRecord, b: PricedRecord) -> bool:
    """Same model and same prompt: by fingerprint when both rows have one, else by size."""
    ra, rb = a.record, b.record
    if ra.model != rb.model:
        return False
    if ra.prompt_blocks and rb.prompt_blocks:
        return ra.prompt_bytes == rb.prompt_bytes and ra.prompt_blocks == rb.prompt_blocks
    return bool(rb.total_input_tokens) and ra.total_input_tokens == rb.total_input_tokens


def _repeat_calls(profile: Profile) -> Finding | None:
    """Calls in one task that re-send a prompt of exactly the same size, on the same model,
    shortly after an earlier one. Agent turns grow the prompt, so an identical size usually
    means the app re-ran a call (a parse failure, a timeout retry, a duplicate submit)."""
    by_task: dict[str, list[PricedRecord]] = defaultdict(list)
    for item in profile.priced:
        if item.record.task_id and item.record.per_request:
            by_task[item.record.task_id].append(item)
    repeats, cost, tasks_hit = 0, 0.0, set()
    for task_id, items in by_task.items():
        items.sort(key=lambda p: (p.record.start is None,
                                  p.record.start.timestamp() if p.record.start else 0.0))
        seen: list[PricedRecord] = []
        for item in items:
            record = item.record
            if any(_same_prompt(prev, item) and _close_in_time(prev.record.start, record.start)
                   for prev in seen):
                repeats += 1
                cost += item.cost.total
                tasks_hit.add(task_id)
            seen.append(item)
    total = profile.total.cost.total
    if not repeats or not total or (repeats < MIN_REPEATS and cost / total < MIN_REPEAT_SHARE):
        return None
    return Finding(
        key="repeat-calls",
        kind=FREE,
        title=f"{repeats:,} calls in {len(tasks_hit):,} tasks re-sent an identical prompt",
        savings=cost,
        basis=(f"spend on calls whose prompt matched an earlier call in the same task, same model, "
               f"within {RETRY_WINDOW_SECONDS}s (matched on the prompt fingerprint when prompts are "
               f"logged, else on identical input size); a ceiling, since some may be deliberate sampling"),
        action=("Find why calls are re-run: unparseable output (use structured outputs), client "
                "timeouts shorter than the model needs, or retries on errors that will not clear."),
    )


def _long_loops(profile: Profile) -> list[Finding]:
    """Tasks that made far more calls than is usual for their route."""
    calls: dict[str, int] = defaultdict(int)
    cost: dict[str, float] = defaultdict(float)
    route_of: dict[str, str] = {}
    for item in profile.priced:
        record = item.record
        if not record.task_id or not record.route:
            continue
        calls[record.task_id] += record.requests
        cost[record.task_id] += item.cost.total
        route_of.setdefault(record.task_id, record.route)
    tasks_by_route: dict[str, list[str]] = defaultdict(list)
    for task_id, route in route_of.items():
        tasks_by_route[route].append(task_id)
    findings = []
    for route, tasks in tasks_by_route.items():
        if len(tasks) < LOOP_MIN_TASKS:
            continue
        median_calls = statistics.median(calls[t] for t in tasks)
        median_cost = statistics.median(cost[t] for t in tasks)
        limit = max(LOOP_MIN_CALLS, LOOP_FACTOR * median_calls)
        long_tasks = [t for t in tasks if calls[t] >= limit]
        excess = sum(max(0.0, cost[t] - median_cost) for t in long_tasks)
        if not long_tasks or excess <= 0:
            continue
        findings.append(Finding(
            key=f"long-loops:{route}",
            kind=TRADEOFF,
            title=(f"{len(long_tasks):,} tasks on '{route}' made {LOOP_FACTOR}x+ the usual calls "
                   f"(median {median_calls:g}, these {min(calls[t] for t in long_tasks)}+)"),
            savings=excess,
            basis="their spend above the route's median task cost; a ceiling",
            action=("Read those traces for repeated tool calls, missing stop conditions or errors "
                    "the agent keeps retrying. Cap steps per task only with an eval: a cap can cut "
                    "tasks that needed the extra steps."),
        ))
    return findings


def _by_time(items: list[PricedRecord]) -> list[PricedRecord]:
    return sorted(items, key=lambda p: (p.record.start is None,
                                        p.record.start.timestamp() if p.record.start else 0.0))


def _within(earlier: datetime | None, later: datetime | None, seconds: float) -> bool:
    if earlier is None or later is None:
        return True
    return abs(later.timestamp() - earlier.timestamp()) <= seconds


def _fingerprinted(profile: Profile) -> list[PricedRecord]:
    return [p for p in profile.priced if p.record.per_request and p.record.prompt_blocks]


def _best_overlap(item: PricedRecord, candidates: list[PricedRecord]):
    rec = item.record
    best = None
    for other in candidates:
        o = overlap(other.record.prompt_bytes or 0, other.record.prompt_blocks, rec.prompt_bytes or 0, rec.prompt_blocks)
        if best is None or o.shared_prefix + o.rematched > best.shared_prefix + best.rematched:
            best = o
    return best


def _prefix_action(price: ModelPrice, repeated_tokens: int) -> str:
    common = ("Something in that part changes on every call: a timestamp, a request or user id, a "
              "counter, or JSON whose keys come out in a different order. Move it below the static "
              f"content, or drop it, so the ~{repeated_tokens:,} tokens that repeat form one unchanged prefix")
    if price.provider == "google":
        return common + "; Gemini then caches it implicitly."
    if price.provider == "anthropic":
        return common + "; then put a cache breakpoint (cache_control) at its end."
    return common + "; the provider's prefix cache can then match it."


def _volatile_prefix(profile: Profile) -> list[Finding]:
    """Routes whose prompts differ early, then agree again: a small changing piece near the top
    keeps the provider from caching a large repeated part."""
    groups: dict[tuple[str, str | None], list[PricedRecord]] = defaultdict(list)
    for item in _fingerprinted(profile):
        groups[(item.record.model, item.record.route)].append(item)
    findings = []
    for (model, route), items in groups.items():
        price = profile.price_table.models.get(model)
        if price is None or len(items) < PREFIX_MIN_REQUESTS:
            continue
        min_bytes = (price.min_cache_tokens or PREFIX_DEFAULT_MIN_TOKENS) * 4
        items = _by_time(items)
        last_in_task: dict[str, PricedRecord] = {}
        compared, broken = 0, []
        for prev, item in zip(items, items[1:]):
            rec = item.record
            candidates = [c for c in (prev, last_in_task.get(rec.task_id or "")) if c is not None
                          and _within(c.record.start, rec.start, PREFIX_WINDOW_SECONDS)]
            if rec.task_id:
                last_in_task[rec.task_id] = item
            best = _best_overlap(item, candidates)
            if best is None:
                continue
            compared += 1
            if not best.identical and best.shared_prefix < min_bytes and best.rematched >= min_bytes:
                broken.append((item, best))
        if compared < PREFIX_MIN_REQUESTS - 1 or len(broken) < PREFIX_MIN_BROKEN_SHARE * compared:
            continue
        ratio = 1 - price.cache_read / price.input if price.input else 0.0
        savings = sum(item.cost.uncached_input * min(1.0, o.rematched / (item.record.prompt_bytes or 1)) * ratio
                      for item, o in broken)
        start = statistics.median_low(o.shared_prefix for _, o in broken)
        end = block_end(start)
        repeated = tokens(statistics.median(o.rematched for _, o in broken))
        where = f"route '{route}' on {model}" if route else model
        findings.append(Finding(
            key=f"volatile-prefix:{model}:{route or ''}",
            kind=FREE,
            title=f"Prompts on {where} change near the start, so the cache cannot reuse them",
            savings=savings,
            basis=(f"in {len(broken):,} of {compared:,} consecutive requests the prompts differ between about token "
                   f"{tokens(start):,} and {tokens(end):,}, then match again for ~{repeated:,} tokens; savings if "
                   f"that repeated part were read from cache; overlaps the cache-hit estimate; prompt tokens "
                   f"estimated as bytes/4"),
            action=_prefix_action(price, repeated),
        ))
    return findings


def _identical_prompts(profile: Profile) -> Finding | None:
    """Requests whose whole prompt was already sent, on the same model, by another task: an
    application-level response cache could answer them without a model call."""
    last_seen: dict[tuple, PricedRecord] = {}
    repeats, cost = 0, 0.0
    by_route: dict[str, int] = defaultdict(int)
    for item in _by_time(_fingerprinted(profile)):
        rec = item.record
        key = (rec.model, rec.prompt_bytes, rec.prompt_blocks)
        prev = last_seen.get(key)
        last_seen[key] = item
        if prev is None or not _within(prev.record.start, rec.start, IDENTICAL_WINDOW_SECONDS):
            continue
        if rec.task_id and rec.task_id == prev.record.task_id:
            continue  # a re-run inside one task: counted by repeat-calls
        repeats += 1
        cost += item.cost.total
        by_route[rec.route or "(no route)"] += 1
    total = profile.total.cost.total
    if repeats < MIN_IDENTICAL or not total or cost / total < MIN_IDENTICAL_SHARE:
        return None
    top_route, top_count = max(by_route.items(), key=lambda kv: kv[1])
    return Finding(
        key="identical-prompts",
        kind=TRADEOFF,
        title=f"{repeats:,} requests repeated a prompt that was already answered",
        savings=cost,
        basis=(f"spend on requests whose whole prompt and model matched an earlier request from another "
               f"task within 24 hours (most on '{top_route}', {top_count:,}); a ceiling: it assumes every "
               f"repeat could reuse the stored answer"),
        action=("Where the answer depends only on the prompt (classification, extraction, FAQ), store "
                "responses keyed on a hash of model and prompt, expiring as fast as the answer goes stale. "
                "Sample some repeats first: if tools, sampling or live data make answers differ on "
                "purpose, a cache changes behaviour."),
    )


def _reprice(profile: Profile, source: str, target: str) -> Finding | None:
    """The same token counts priced on another model: a what-if, never a recommendation."""
    table = profile.price_table
    if table.lookup(target) is None:
        raise InputError(f"--reprice: no price entry for '{target}'")
    found = table.lookup(source)
    if found is None:
        raise InputError(f"--reprice: no price entry for '{source}'")
    source_key = found[0]
    target_provider = table.lookup(target)[1].provider
    current = repriced = 0.0
    for item in profile.priced:
        if item.price_key != source_key:
            continue
        moved = item.record.model_copy(update={"model": target, "provider": target_provider})
        priced = price_record(moved, table)
        current += item.cost.total
        repriced += priced.cost.total if priced else 0.0
    if not current:
        return None
    savings = current - repriced
    direction = "less" if savings >= 0 else "more"
    return Finding(
        key=f"reprice:{source_key}->{target}",
        kind=TRADEOFF,
        title=f"The same tokens on {target} would cost {abs(savings) / current:.0%} {direction} than on {source_key}",
        savings=savings if savings > 0 else None,
        basis=("same token counts at list prices; another model tokenizes, reasons and answers "
               "differently, so real counts and success rates will differ"),
        action=(f"Run {target} against {source_key} on an eval of real traffic and compare cost "
                "per completed task before moving any route."),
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
    findings.extend(_long_loops(profile))
    findings.extend(_volatile_prefix(profile))
    candidates = [_repeat_calls(profile), _identical_prompts(profile), _failed_tasks(profile),
                  _dominant_model(profile)]
    candidates += [_reprice(profile, src, dst) for src, dst in assumptions.reprice.items()]
    findings.extend(finding for finding in candidates if finding)
    # Free wins before tradeoffs, then by dollars; unestimated last.
    return sorted(findings, key=lambda f: (f.kind != FREE, f.savings is None, -(f.savings or 0)))
