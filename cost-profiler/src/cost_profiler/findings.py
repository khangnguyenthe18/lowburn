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

from .analyze import NO_ROUTE, Profile, Stats
from .flame import INPUT_PARTS, OUTPUT_PARTS, Where
from .models import InputError
from .pricing import ModelPrice, PricedRecord, crosses_long_context, price_record, standard_rate_cost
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
REASONING_HEAVY = 0.5        # reasoning tokens over this share of output tokens
REASONING_MIN_REQUESTS = 10
REASONING_MIN_SHARE = 0.01   # and the reasoning cost over this share of all spend
REASONING_CUT = 0.5          # what-if: reasoning tokens halved
LONG_CONTEXT_NEAR = 0.25     # prompts at most this far over the threshold count as trimmable
GROWTH_MIN_CALLS = 3         # a task needs this many calls before its history means anything
GROWTH_MIN_TASKS = 5
GROWTH_MIN_SHARE = 0.2       # carried history over this share of the route's input spend
GROWTH_MIN_SPEND = 0.01      # and over this share of all spend
GROWTH_CUT = 0.5             # what-if: carried history halved
SMALL_MIN_REQUESTS = 20      # per-request rows a (model, route) needs for the right-sizing check
NEWER_MIN_SHARE = 0.01       # a model needs this share of all spend before its newer model is priced
# Cache lifetimes the provider sells (short, long), in seconds. Each cache hit restarts the
# lifetime. Anthropic: 5 minutes and 1 hour (prompt caching docs).
CACHE_DURATIONS = {"anthropic": (300.0, 3600.0)}
# Models whose 5-minute cache Anthropic's cost guide shows kept warm by pre-warming requests.
KEEP_WARM_MODELS = ("claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-1", "claude-fable-5-2")
DURATION_MIN_TURNS = 20      # turns that follow an earlier turn of the same task, per (model, route)
DURATION_MIN_SHARE = 0.02    # and the saving at least this share of the group's cache-side cost
SMALL_INPUT = 8_000          # median prompt at most this many tokens
SMALL_OUTPUT = 200           # and median answer (output minus reasoning) at most this many
SMALL_MIN_SHARE = 0.01       # and the group at least this share of all spend
STOP_MIN = 5                 # responses that ended badly before a route is flagged
STOP_MIN_SHARE = 0.01        # and their share of the route's requests


def _openai_billed_writes(price: ModelPrice) -> bool:
    """GPT-5.6 and later bill cache writes above the input rate and take explicit breakpoints."""
    return price.provider == "openai" and price.cache_write_short > price.input


OPENAI_EXPLICIT = ("set prompt_cache_options.mode to \"explicit\" and put a prompt_cache_breakpoint at the end "
                   "of the static content: implicit caching writes through to the end of the request, so a "
                   "prefix followed by changing content is not reused without one")


def _cache_action(price: ModelPrice) -> str:
    if price.provider == "openai":
        size = f"{price.min_cache_tokens:,}+" if price.min_cache_tokens else "long enough"
        base = (f"OpenAI caches prompts of {size} tokens, matching from the first token: keep instructions, "
                f"tools and examples first and byte-identical, volatile content last")
        if not _openai_billed_writes(price):
            return base + "; on this model caching is automatic and writes cost nothing extra."
        return (base + f"; on this model {OPENAI_EXPLICIT}. Writes are billed (1.25x input for 30 minutes, "
                "2.5x for 12 hours), so pick the retention that matches how often the prefix repeats.")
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
    # The part of the spend it is about, when that is a route, a model or a kind of token.
    where: Where | None = None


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


def _read_discount(price: ModelPrice) -> float:
    """Share of the input price a cache read saves."""
    return 1 - price.cache_read / price.input if price.input else 0.0


def _cacheable(model: str, stats: Stats, profile: Profile,
               minimum: int | None) -> tuple[Stats, bool, list[PricedRecord]]:
    """The traffic that could read a cache, whether it includes rows of unknown size, and its records.

    With no known minimum that is all of it. Otherwise it is per-request rows at or over the
    minimum, plus aggregate rows, whose prompt sizes cannot be checked."""
    items = [p for p in profile.priced if p.price_key == model]
    if minimum is None:
        return stats, False, items
    pool, unsized, eligible = Stats(), False, []
    for item in items:
        record = item.record
        if not record.per_request or record.total_input_tokens >= minimum:
            unsized = unsized or not record.per_request
            pool.add(item)
            eligible.append(item)
    return pool, unsized, eligible


def _uncacheable(model: str, profile: Profile, minimum: int) -> Finding:
    longest = max(p.record.total_input_tokens for p in profile.priced if p.price_key == model)
    return Finding(
        key=f"cache-hit:{model}",
        where=Where(model=model, parts=("input",)),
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
    pool, unsized, items = _cacheable(model, stats, profile, minimum)
    if minimum is not None and not pool.input_tokens:
        return _uncacheable(model, profile, minimum)
    hit = pool.cache_hit_rate
    paid = pool.cost.uncached_input
    if hit is None or hit >= min(LOW_CACHE_HIT, target) or not pool.uncached_input_tokens or not paid:
        return None
    # The read discount at each record's own rates, weighted by what it paid for uncached input,
    # so a period across a price change uses the rates that were billed.
    discount = sum(p.cost.uncached_input * _read_discount(p.price) for p in items) / paid
    if discount <= 0:
        return None
    moved = min(pool.uncached_input_tokens, (target - hit) * pool.input_tokens)
    savings = moved * (paid / pool.uncached_input_tokens) * discount
    basis = (f"if the hit rate rose to {target:.0%} (assumption, --target-cache-hit); "
             f"ignores the extra cache writes needed to get there")
    if minimum is not None:
        basis += (f"; counts only requests of {minimum:,}+ input tokens, the caching minimum "
                  f"({pool.input_tokens / stats.input_tokens:.0%} of this model's input)")
        if unsized:
            basis += "; aggregate rows count as eligible because their prompt sizes are unknown"
    return Finding(
        key=f"cache-hit:{model}",
        where=Where(model=model, parts=("input",)),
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
    price = profile.price_table.models[model]
    if price.provider == "openai":
        action = ("Set prompt_cache_options.mode to \"explicit\" and place prompt_cache_breakpoint only after "
                  "content that is sent again (shared instructions, a document that gets follow-up questions): "
                  "content after the last breakpoint is not written, and a request with no breakpoint writes "
                  "nothing. Use 30-minute retention unless the prefix returns hours later.")
    else:
        action = ("Move the breakpoint to the end of the shared prefix so unique per-request "
                  "content is not written; prefer the 5-minute TTL when requests are under 5 minutes apart.")
    return Finding(
        key=f"cache-writes:{model}",
        where=Where(model=model, parts=("write",)),
        kind=FREE,
        title=f"Cache writes on {model} are rarely read back ({reads / writes:.2f} reads per written token)",
        savings=premium,
        basis="the write premium paid above plain input price; a ceiling",
        action=action,
    )


def _output_heavy(model: str, stats: Stats) -> Finding | None:
    share = stats.output_cost_share
    if share is None or share < OUTPUT_HEAVY:
        return None
    return Finding(
        key=f"output:{model}",
        where=Where(model=model, parts=OUTPUT_PARTS),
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
            where=Where(route=route),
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
            where=Where(route=NO_ROUTE),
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
        where=Where(model=model),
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


def _resent(calls: list[PricedRecord]) -> list[PricedRecord]:
    """The calls of one task that send an earlier call's prompt again soon after it: the same model with the
    same fingerprint or, where one of the two has none, the same input size. Each prompt is looked up, not
    compared with every earlier one, since a long agent session has thousands of calls."""
    calls = sorted(calls, key=lambda p: (p.record.start is None,
                                         p.record.start.timestamp() if p.record.start else 0.0))
    by_fingerprint: dict[tuple, datetime | None] = {}     # when each prompt was last sent
    by_size: dict[tuple, datetime | None] = {}
    by_size_only: dict[tuple, datetime | None] = {}       # calls without a fingerprint
    resent = []
    for call in calls:
        record = call.record
        size = (record.model, record.total_input_tokens)
        places = []
        if record.prompt_blocks:
            fingerprint = (record.model, record.prompt_bytes, record.prompt_blocks)
            places.append((by_fingerprint, fingerprint))
        if record.total_input_tokens:
            places.append((by_size_only if record.prompt_blocks else by_size, size))
        if any(key in sent and _close_in_time(sent[key], record.start) for sent, key in places):
            resent.append(call)
        by_size[size] = record.start
        if record.prompt_blocks:
            by_fingerprint[fingerprint] = record.start
        else:
            by_size_only[size] = record.start
    return resent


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
        for item in _resent(items):
            repeats += 1
            cost += item.cost.total
            tasks_hit.add(task_id)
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
            where=Where(route=route),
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
    if _openai_billed_writes(price):
        return common + f"; then {OPENAI_EXPLICIT}."
    return common + "; the provider's prefix cache can then match it."


def _volatile_prefix(profile: Profile) -> list[Finding]:
    """Routes whose prompts differ early, then agree again: a small changing piece near the top
    keeps the provider from caching a large repeated part."""
    groups: dict[tuple[str, str | None], list[PricedRecord]] = defaultdict(list)
    for item in _fingerprinted(profile):
        groups[(item.price_key, item.record.route)].append(item)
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
        savings = sum(item.cost.uncached_input * min(1.0, o.rematched / (item.record.prompt_bytes or 1))
                      * _read_discount(item.price) for item, o in broken)
        start = statistics.median_low(o.shared_prefix for _, o in broken)
        end = block_end(start)
        repeated = tokens(statistics.median(o.rematched for _, o in broken))
        where = f"route '{route}' on {model}" if route else model
        findings.append(Finding(
            key=f"volatile-prefix:{model}:{route or ''}",
            where=Where(route=route or NO_ROUTE, model=model, parts=("input", "write")),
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


def _effort_action(price: ModelPrice) -> str:
    setting = {
        "openai": "a lower reasoning.effort",
        "anthropic": "a lower output_config.effort",
        "google": "a lower thinking setting in thinkingConfig",
    }.get(price.provider, "a lower reasoning or thinking setting")
    return (f"Try {setting} on this route and compare success and cost per completed task on an eval "
            "of real traffic; keep the higher setting only where it changes answers.")


def _reasoning(profile: Profile) -> list[Finding]:
    """(model, route) groups whose output is mostly reasoning: the thinking setting is the lever."""
    groups: dict[tuple[str, str], list[PricedRecord]] = defaultdict(list)
    for item in profile.priced:
        groups[(item.price_key, item.record.route or NO_ROUTE)].append(item)
    total = profile.total.cost.total
    findings = []
    for (model, route), items in groups.items():
        output = sum(p.record.output_tokens for p in items)
        reasoning = sum(p.record.reasoning_tokens for p in items)
        requests = sum(p.record.requests for p in items)
        if not output or reasoning / output < REASONING_HEAVY or requests < REASONING_MIN_REQUESTS:
            continue
        cost = sum(p.cost.output * p.record.reasoning_tokens / p.record.output_tokens
                   for p in items if p.record.reasoning_tokens)
        if not total or cost / total < REASONING_MIN_SHARE:
            continue
        per_request = [p for p in items if p.record.per_request and p.record.output_tokens]
        typical = ""
        if per_request:
            thought = statistics.median(p.record.reasoning_tokens for p in per_request)
            answer = statistics.median(p.record.output_tokens - p.record.reasoning_tokens for p in per_request)
            typical = f"; the median request reasons for {thought:,.0f} tokens to write {answer:,.0f}"
        findings.append(Finding(
            key=f"reasoning:{model}:{route}",
            where=Where(route=route, model=model, parts=("reasoning",)),
            kind=TRADEOFF,
            title=f"Reasoning is {reasoning / output:.0%} of output on route '{route}' ({model})",
            savings=cost * REASONING_CUT,
            basis=(f"if reasoning tokens were halved (assumption); they are billed at the output rate and "
                   f"cost {cost / total:.0%} of all spend{typical}"),
            action=_effort_action(profile.price_table.models[model]),
        ))
    return findings


def _long_context(profile: Profile) -> list[Finding]:
    """Requests whose prompt went over the long-context threshold, which bills every token of the
    request at the higher rate."""
    over: dict[str, list[PricedRecord]] = defaultdict(list)
    for item in profile.priced:
        if crosses_long_context(item.record, item.price):
            over[item.price_key].append(item)
    findings = []
    for model, items in over.items():
        threshold = profile.price_table.models[model].long_context.threshold_input_tokens
        paid = sum(p.cost.total for p in items)
        standard = sum(standard_rate_cost(p, profile.price_table) for p in items)
        near = [p for p in items if p.record.total_input_tokens <= threshold * (1 + LONG_CONTEXT_NEAR)]
        near_premium = sum(p.cost.total - standard_rate_cost(p, profile.price_table) for p in near)
        noun = "request" if len(items) == 1 else "requests"
        findings.append(Finding(
            key=f"long-context:{model}",
            where=Where(model=model),
            kind=TRADEOFF,
            title=f"{len(items):,} {noun} on {model} went over the {threshold:,}-token long-context rate",
            savings=near_premium if near_premium > 0 else None,
            basis=(f"a prompt over {threshold:,} tokens bills the whole request at the higher rate; these "
                   f"requests cost {f'{paid / standard:.1f}x' if standard else 'more than'} what standard rates would charge. The estimate "
                   f"counts the {len(near):,} within {LONG_CONTEXT_NEAR:.0%} of the threshold, which would "
                   f"need at most a fifth of the prompt cut; per-request rows only"),
            action=("Keep prompts under the threshold: drop stale turns and used tool results, retrieve "
                    "fewer or shorter chunks, or split a long document across calls. Check answers on an "
                    "eval, since cutting context can remove facts the model needed."),
        ))
    return findings


def _input_cost(item: PricedRecord) -> float:
    cost = item.cost
    return cost.uncached_input + cost.cache_read + cost.cache_write


def _context_growth(profile: Profile) -> list[Finding]:
    """Routes whose tasks re-send a growing history: each call's input above the task's first
    call is history carried forward, paid again on every later call."""
    tasks: dict[str, dict[str, list[PricedRecord]]] = defaultdict(lambda: defaultdict(list))
    route_input: dict[str, float] = defaultdict(float)
    for item in profile.priced:
        record = item.record
        if not record.per_request or not record.route:
            continue
        route_input[record.route] += _input_cost(item)
        if record.task_id:
            tasks[record.route][record.task_id].append(item)
    total = profile.total.cost.total
    findings = []
    for route, by_task in tasks.items():
        long_tasks = [_by_time(calls) for calls in by_task.values() if len(calls) >= GROWTH_MIN_CALLS]
        if len(long_tasks) < GROWTH_MIN_TASKS or not route_input[route] or not total:
            continue
        carried = 0.0
        for calls in long_tasks:
            first = calls[0].record.total_input_tokens
            for call in calls[1:]:
                size = call.record.total_input_tokens
                if size > first:
                    carried += _input_cost(call) * (size - first) / size
        share = carried / route_input[route]
        if share < GROWTH_MIN_SHARE or carried / total < GROWTH_MIN_SPEND:
            continue
        start = statistics.median(calls[0].record.total_input_tokens for calls in long_tasks)
        end = statistics.median(calls[-1].record.total_input_tokens for calls in long_tasks)
        findings.append(Finding(
            key=f"context-growth:{route}",
            where=Where(route=route, parts=INPUT_PARTS),
            kind=TRADEOFF,
            title=(f"Context on route '{route}' grows from ~{start:,.0f} to ~{end:,.0f} tokens within a task; "
                   f"history carried from earlier calls is {share:.0%} of its input spend"),
            savings=carried * GROWTH_CUT,
            basis=(f"if the carried history were halved (assumption); history is each call's input above the "
                   f"task's first call, priced at what those tokens paid (cache reads included), over "
                   f"{len(long_tasks):,} tasks of {GROWTH_MIN_CALLS}+ calls; overlaps the long-loop and cache-hit estimates"),
            action=("Drop or shorten tool results once they have been used, summarize older turns (server-side "
                    "compaction where the provider offers it), and cap the history each call carries. Keep "
                    "what remains append-only so the prefix cache still matches, and compare cost per "
                    "completed task on an eval."),
        ))
    return findings


def _smallest(model: str, profile: Profile) -> str:
    seen = {model}
    while (step := profile.price_table.models[model].smaller) and step not in seen:
        seen.add(step)
        model = step
    return model


_TOKEN_FIELDS = ("uncached_input_tokens", "cache_read_tokens", "cache_write_short_tokens",
                 "cache_write_long_tokens", "output_tokens", "reasoning_tokens")


def _repriced_total(items: list[PricedRecord], target: str, profile: Profile, factor: float = 1.0) -> float:
    """The same records priced on `target`, every token count times `factor` (a tokenizer that
    splits the same text finer), so long-context thresholds are crossed where they would be."""
    provider = profile.price_table.models[target].provider
    total = 0.0
    for item in items:
        update = {"model": target, "provider": provider}
        if factor != 1.0:
            update |= {name: round(getattr(item.record, name) * factor) for name in _TOKEN_FIELDS}
        moved = price_record(item.record.model_copy(update=update), profile.price_table)
        total += moved.cost.total if moved else 0.0
    return total


def _smaller_model(profile: Profile) -> list[Finding]:
    """Routes whose calls are short in and out on a model that has a cheaper tier: the shape of
    classification, extraction and routing, where a smaller model is most worth testing."""
    groups: dict[tuple[str, str], list[PricedRecord]] = defaultdict(list)
    for item in profile.priced:
        if item.record.per_request and item.record.route:
            groups[(item.price_key, item.record.route)].append(item)
    total = profile.total.cost.total
    findings = []
    for (model, route), items in groups.items():
        smaller = profile.price_table.models[model].smaller
        if not smaller or len(items) < SMALL_MIN_REQUESTS or not total:
            continue
        spend = sum(p.cost.total for p in items)
        output = sum(p.record.output_tokens for p in items)
        reasoning = sum(p.record.reasoning_tokens for p in items)
        if spend / total < SMALL_MIN_SHARE or (output and reasoning / output >= REASONING_HEAVY):
            continue
        prompt = statistics.median(p.record.total_input_tokens for p in items)
        answer = statistics.median(p.record.output_tokens - p.record.reasoning_tokens for p in items)
        if prompt > SMALL_INPUT or answer > SMALL_OUTPUT:
            continue
        repriced = _repriced_total(items, smaller, profile)
        if repriced >= spend:
            continue
        smallest = _smallest(model, profile)
        then = f"; if it holds, try {smallest} next" if smallest != smaller else ""
        findings.append(Finding(
            key=f"smaller-model:{model}:{route}",
            where=Where(route=route, model=model),
            kind=TRADEOFF,
            title=(f"Route '{route}' makes short calls on {model}: the same tokens on {smaller} "
                   f"would cost {(spend - repriced) / spend:.0%} less"),
            savings=spend - repriced,
            basis=(f"median {prompt:,.0f} tokens in and {answer:,.0f} out over {len(items):,} requests, the shape of "
                   "classification, extraction and routing calls; same token counts at list prices, though "
                   "another model tokenizes and answers differently"),
            action=(f"Run {smaller} on a sample of this route's real traffic and compare accuracy and cost per "
                    f"completed task with {model}{then}. Move the route only if the eval holds."),
        ))
    return findings


def _newer_model(profile: Profile) -> list[Finding]:
    """Models with a newer model in the same line that costs less for the same requests, after
    allowing for a tokenizer that counts the same text as more tokens."""
    total = profile.total.cost.total
    groups: dict[str, list[PricedRecord]] = defaultdict(list)
    for item in profile.priced:
        groups[item.price_key].append(item)
    findings = []
    for model, items in groups.items():
        price = profile.price_table.models[model]
        newer = price.newer
        spend = sum(p.cost.total for p in items)
        if not newer or not total or spend / total < NEWER_MIN_SHARE:
            continue
        factor = price.newer_token_factor
        same_tokens = _repriced_total(items, newer, profile)
        expected = _repriced_total(items, newer, profile, factor)
        if not same_tokens or expected >= spend:
            continue
        headroom = spend / same_tokens - 1
        if factor != 1.0:
            tokens_note = (f"with {factor:g}x the token counts: {newer}'s tokenizer counts the same text as about "
                           f"{factor - 1:.0%} more tokens; at equal counts it would save "
                           f"{(spend - same_tokens) / spend:.0%}")
        else:
            tokens_note = "at the same token counts (the same tokenizer)"
        findings.append(Finding(
            key=f"newer-model:{model}",
            where=Where(model=model),
            kind=TRADEOFF,
            title=f"{newer}, the newer model in the same line, would cost about {(spend - expected) / spend:.0%} "
                  f"less than {model}",
            savings=spend - expected,
            basis=(f"this period's {model} requests priced on {newer} at list prices, {tokens_note}. It stops "
                   f"saving once total tokens for the same requests rise {headroom:.0%} over today's "
                   f"(more reasoning, longer answers or more turns)"),
            action=(f"Run your eval on {newer} with real traffic, following the provider's migration guide"
                    + (" (newer Claude models think by default, take no sampling parameters and reject prefill)"
                       if price.provider == "anthropic" else "")
                    + ", and compare cost per completed task, not per token. Move once the eval holds."),
        ))
    return findings


def _session_turns(items: list[PricedRecord]) -> list[list[PricedRecord]]:
    """Each task's dated calls in time order."""
    tasks: dict[str, list[PricedRecord]] = defaultdict(list)
    for item in items:
        if item.record.task_id and item.record.start and item.record.per_request:
            tasks[item.record.task_id].append(item)
    return [sorted(calls, key=lambda p: p.record.start.timestamp()) for calls in tasks.values()]


def _cached_prefix(item: PricedRecord) -> int:
    record = item.record
    return record.cache_read_tokens + record.cache_write_short_tokens + record.cache_write_long_tokens


def _duration_cost(sessions: list[list[PricedRecord]], lifetime: float, long: bool) -> float:
    """Cache-side cost of the sessions with one cache duration: a turn within `lifetime` of the
    previous turn reads the part both cached and writes the rest; a later one writes it all.
    First turns keep the reads they had (another task's cache) and write the rest. Each turn is
    priced at its own day's rates."""
    def rates(item: PricedRecord) -> tuple[float, float]:
        price = item.price
        return price.cache_read, price.cache_write_long if long else price.cache_write_short

    cost = 0.0
    for turns in sessions:
        first = turns[0].record
        read, write = rates(turns[0])
        cost += first.cache_read_tokens * read + (_cached_prefix(turns[0]) - first.cache_read_tokens) * write
        for prev, item in zip(turns, turns[1:]):
            read, write = rates(item)
            prefix = _cached_prefix(item)
            gap = item.record.start.timestamp() - prev.record.start.timestamp()
            if gap <= lifetime:
                reused = min(prefix, _cached_prefix(prev))
                cost += reused * read + (prefix - reused) * write
            else:
                cost += prefix * write
    return cost / 1e6


def _cache_duration(profile: Profile) -> list[Finding]:
    """Routes whose cache duration does not fit the pauses between turns: the 5-minute cache
    expiring while a person reads and replies, or the 1-hour cache bought for turns seconds apart."""
    groups: dict[tuple[str, str], list[PricedRecord]] = defaultdict(list)
    for item in profile.priced:
        if item.price.provider in CACHE_DURATIONS and _cached_prefix(item):
            groups[(item.price_key, item.record.route or NO_ROUTE)].append(item)
    findings = []
    for (model, route), items in groups.items():
        sessions = [turns for turns in _session_turns(items) if len(turns) > 1]
        gaps = [b.record.start.timestamp() - a.record.start.timestamp()
                for turns in sessions for a, b in zip(turns, turns[1:])]
        if len(gaps) < DURATION_MIN_TURNS:
            continue
        price = profile.price_table.models[model]
        short, long_ = CACHE_DURATIONS[price.provider]
        short_cost = _duration_cost(sessions, short, long=False)
        long_cost = _duration_cost(sessions, long_, long=True)
        long_now = (sum(p.record.cache_write_long_tokens for p in items)
                    > sum(p.record.cache_write_short_tokens for p in items))
        current, other = (long_cost, short_cost) if long_now else (short_cost, long_cost)
        if current - other < DURATION_MIN_SHARE * current:
            continue
        paused = sum(1 for g in gaps if short < g <= long_)
        over = sum(1 for g in gaps if g > long_)
        pauses = (f"of {len(gaps):,} turns that followed an earlier turn of the same task, {paused:,} "
                  f"({paused / len(gaps):.0%}) came 5 minutes to an hour later and {over:,} over an hour later")
        where = f"'{route}' on {model}"
        if long_now:
            title = f"{where} pays for the 1-hour cache, but its turns come within 5 minutes"
            action = ("Drop \"ttl\": \"1h\" from this route's cache_control: 1-hour writes cost 2x the input "
                      "price and 5-minute writes 1.25x, and each read restarts the 5-minute lifetime.")
        else:
            title = f"The 5-minute cache on {where} expires between turns; the 1-hour duration would cost less"
            action = ("Set cache_control to {\"type\": \"ephemeral\", \"ttl\": \"1h\"} on this route, from the "
                      "first turn of a conversation (switching mid-conversation writes the prompt once more).")
            if model in KEEP_WARM_MODELS:
                action += (" When only a few turns pause, a pre-warming request that keeps the 5-minute cache "
                           "alive can cost less still on this model: Anthropic's cost guide compares the two.")
        findings.append(Finding(
            key=f"cache-duration:{model}:{route}",
            where=Where(route=route, model=model, parts=INPUT_PARTS),
            kind=FREE,
            title=title,
            savings=current - other,
            basis=(f"{pauses}; each turn re-priced with both durations: within the lifetime it reads the "
                   f"prefix the previous turn cached and writes the rest, after it writes the whole prefix "
                   f"(1.25x input for 5 minutes, 2x for 1 hour, base rates); first turns of a task are "
                   f"priced the same under both"),
            action=action,
        ))
    return findings


_STOPS = {
    "truncated": ("were cut off at the output limit",
                  "Raise the output limit on this route (max_tokens; max_output_tokens on the OpenAI Responses "
                  "API, maxOutputTokens on Gemini) above its longest complete answer (see Request sizes), or ask "
                  "for a shorter answer; with a reasoning model, leave room for the reasoning or lower the effort."),
    "context_full": ("ran out of context window",
                     "Trim what each call carries (old turns, used tool results) or compact the history before "
                     "it reaches the window."),
    "blocked": ("ended in a refusal or content filter",
                "Read those requests: if they are legitimate, reword the instructions that trip the filter; if "
                "they are abuse, reject them before the model call."),
    "failed": ("ended in an error or were interrupted",
               "Check client timeouts, cancelled streams and malformed tool calls; these requests produced no "
               "usable answer."),
}


def _stopped_early(profile: Profile) -> list[Finding]:
    """Responses that ended without a usable answer, per route: paid for, then retried or thrown away."""
    groups: dict[tuple[str, str], list[PricedRecord]] = defaultdict(list)
    requests: dict[str, int] = defaultdict(int)
    for item in profile.priced:
        route = item.record.route or NO_ROUTE
        requests[route] += item.record.requests
        if item.record.finish in _STOPS:
            groups[(item.record.finish, route)].append(item)
    findings = []
    for (finish, route), items in groups.items():
        count = sum(p.record.requests for p in items)
        if count < STOP_MIN or count / requests[route] < STOP_MIN_SHARE:
            continue
        what, action = _STOPS[finish]
        basis = (f"spend on those responses, {count / requests[route]:.0%} of the route's requests; paid for nothing "
                 "if the app retries or discards them, so a ceiling")
        output = sum(p.record.output_tokens for p in items)
        reasoning = sum(p.record.reasoning_tokens for p in items)
        if finish == "truncated" and output and reasoning / output >= REASONING_HEAVY:
            basis += (f"; {reasoning / output:.0%} of their output was reasoning, so the limit ran out while "
                      "the model was still thinking")
        findings.append(Finding(
            key=f"stopped:{finish}:{route}",
            where=Where(route=route),
            kind=FREE,
            title=f"{count:,} responses on route '{route}' {what}",
            savings=sum(p.cost.total for p in items),
            basis=basis,
            action=action,
        ))
    return findings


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
        where=Where(model=source_key),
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
    findings.extend(_long_context(profile))
    findings.extend(_reasoning(profile))
    findings.extend(_context_growth(profile))
    findings.extend(_smaller_model(profile))
    findings.extend(_newer_model(profile))
    findings.extend(_cache_duration(profile))
    findings.extend(_stopped_early(profile))
    candidates = [_repeat_calls(profile), _identical_prompts(profile), _failed_tasks(profile),
                  _dominant_model(profile)]
    candidates += [_reprice(profile, src, dst) for src, dst in assumptions.reprice.items()]
    findings.extend(finding for finding in candidates if finding)
    # Free wins before tradeoffs, then by dollars; unestimated last.
    return sorted(findings, key=lambda f: (f.kind != FREE, f.savings is None, -(f.savings or 0)))
