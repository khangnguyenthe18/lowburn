"""Render a profile and its findings as Markdown or JSON."""

from __future__ import annotations

import json
from typing import Any

from .analyze import (DaySpend, Profile, Reported, Stats, TaskStats, Trend, reported_cost, spend_trend,
                      tasks_by_route, unusual_days)
from .findings import FREE, Finding
from .margins import MarginSummary, customers_text
from .pricing import stale_price_note
from .sizes import CostlyRequest, CostSpread, RouteSizes, costliest_requests, cost_spread, request_sizes

TOP_CUSTOMERS = 10
MAX_ROWS = 50     # in a table by model, route or label; ids inside the names can make thousands of them


def _usd(value: float | None) -> str:
    if value is None:
        return "n/a"
    sign, value = ("-" if value < 0 else ""), abs(value)
    if value >= 100:
        return f"{sign}${value:,.0f}"
    if value >= 1:
        return f"{sign}${value:,.2f}"
    return f"{sign}${value:.4f}"


def md_cell(value: object) -> str:
    """Text for a Markdown table cell: a '|' or a line break in a route, customer or label name
    from a log would otherwise split the row."""
    return str(value).replace("|", "\\|").replace("\r\n", " ").replace("\n", " ").replace("\r", " ")


def md_row(cells: list) -> str:
    return "| " + " | ".join(md_cell(cell) for cell in cells) + " |"


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _tokens(value: int) -> str:
    for unit, size in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if value >= size:
            return f"{value / size:.1f}{unit}"
    return str(value)


def _monthly(profile: Profile, value: float | None) -> float | None:
    factor = profile.monthly_factor
    return None if value is None or factor is None else value * factor


def listed(rows: dict[str, Stats]) -> list[tuple[str, Stats]]:
    """The rows of a breakdown, costliest first, with everything past MAX_ROWS added up in the last one."""
    items = list(rows.items())
    if len(items) <= MAX_ROWS + 1:
        return items
    rest = Stats()
    for _, stats in items[MAX_ROWS:]:
        rest.include(stats)
    return [*items[:MAX_ROWS], (f"{len(items) - MAX_ROWS:,} more", rest)]


def per_route(intro: str, rows: list) -> tuple[str, list]:
    """What to say above a table with a row per route, and its rows: the costliest routes when there are many."""
    if len(rows) <= MAX_ROWS:
        return intro, rows
    return f"{intro} Only the costliest routes are listed.", rows[:MAX_ROWS]


def _stats_table(title: str, rows: dict[str, Stats], total: float) -> list[str]:
    lines = [
        f"| {title} | Spend | Share | Requests | Input | Cache hit | Output | Output $ share |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, stats in listed(rows):
        share = stats.cost.total / total if total else None
        lines.append(
            f"| {md_cell(name)} | {_usd(stats.cost.total)} | {_pct(share)} | {stats.requests:,} | "
            f"{_tokens(stats.input_tokens)} | {_pct(stats.cache_hit_rate)} | "
            f"{_tokens(stats.output_tokens)} | {_pct(stats.output_cost_share)} |"
        )
    return lines


def _period_text(profile: Profile) -> str:
    if not (profile.period_start and profile.period_end):
        return "unknown (no timestamps)"
    period = f"{profile.period_start:%Y-%m-%d %H:%M} to {profile.period_end:%Y-%m-%d %H:%M} UTC"
    days = profile.days
    if days and days >= 1:
        period += f" ({days:.1f} days)"
    elif days:
        period += f" ({days * 24:.1f} hours)"
    return period


TREND_CAVEAT = "A straight-line fit to whole days; launches, migrations and seasonal swings break it."


def trend_text(profile: Profile, trend: Trend | None) -> str | None:
    """One sentence on the daily-spend trend, or None when there are too few whole days."""
    if trend is None:
        return None
    span = f"{trend.days} whole days ({trend.first_day.isoformat()} to {trend.last_day.isoformat()})"
    if trend.direction == "flat":
        return f"No clear trend in daily spend over {span}: the 95% interval of the slope spans zero."
    verb = "rose" if trend.direction == "rising" else "fell"
    weekly = trend.weekly_change
    pace = f" about {abs(weekly):.0%} a week" if weekly is not None else ""
    flat = _monthly(profile, profile.total.cost.total)
    against = f" against {_usd(flat)} at the period's average" if flat is not None else ""
    return (f"Daily spend {verb}{pace} over {span}; carried forward, the next 30 days would cost "
            f"{_usd(trend.next_30_days)}{against}.")


def trend_dict(trend: Trend | None) -> dict[str, Any] | None:
    if trend is None:
        return None
    return {"direction": trend.direction, "days": trend.days, "first_day": trend.first_day.isoformat(),
            "last_day": trend.last_day.isoformat(), "slope_usd_per_day": trend.slope,
            "slope_low": trend.low, "slope_high": trend.high, "weekly_change": trend.weekly_change,
            "next_30_days_usd": trend.next_30_days}


REPORTED_MATCH = 0.02   # a reported cost this close to list price "matches"


def reported_text(reported: Reported | None) -> str | None:
    if reported is None:
        return None
    difference = reported.difference
    if difference is None:
        verdict = "while list price is $0 for them"
    elif abs(difference) <= REPORTED_MATCH:
        verdict = f"within {REPORTED_MATCH:.0%} of list price"
    else:
        verdict = f"{abs(difference):.0%} {'above' if difference > 0 else 'below'} list price"
    return (f"The input reports its own cost for {reported.requests:,} requests ({_pct(reported.share_of_spend)} "
            f"of list-price spend): {_usd(reported.reported)} against {_usd(reported.list_price)} at list price, "
            f"{verdict}. Gaps come from discounts, gateway fees, bring-your-own-key billing, tokens the export "
            "leaves out, or price changes; totals in this report stay at list price.")


def reported_dict(reported: Reported | None) -> dict[str, Any] | None:
    if reported is None:
        return None
    return {"requests": reported.requests, "reported_usd": reported.reported,
            "list_price_usd": reported.list_price, "share_of_spend": reported.share_of_spend,
            "difference": reported.difference}


def _summary(profile: Profile) -> list[str]:
    total = profile.total
    period = _period_text(profile)
    monthly = _monthly(profile, total.cost.total)
    batch_share = total.batch_cost / total.cost.total if total.cost.total else None
    lines = [
        "## Summary",
        "",
        f"- **Period:** {period}",
        f"- **Spend in period (list price):** {_usd(total.cost.total)}",
        f"- **30-day projection:** {_usd(monthly) if monthly is not None else 'n/a (under one day of data)'}",
        *_trend_line(profile),
        *_reported_line(profile),
        f"- **Requests:** {total.requests:,} (avg {_usd(total.cost_per_request)} each)",
        f"- **Cache hit rate:** {_pct(total.cache_hit_rate)} of {_tokens(total.input_tokens)} input tokens",
        f"- **Already on batch tier:** {_pct(batch_share)} of spend",
        "",
        "| Cost component | Spend | Share |",
        "|---|---:|---:|",
    ]
    cost = total.cost
    for label, value in (
        ("Uncached input", cost.uncached_input),
        ("Cache writes", cost.cache_write),
        ("Cache reads", cost.cache_read),
        ("Output", cost.output),
        ("Web search", cost.web_search),
    ):
        share = value / cost.total if cost.total else None
        lines.append(f"| {label} | {_usd(value)} | {_pct(share)} |")
    return lines


def _reported_line(profile: Profile) -> list[str]:
    text = reported_text(reported_cost(profile))
    return [f"- **Reported by the source:** {text}"] if text else []


def _trend_line(profile: Profile) -> list[str]:
    text = trend_text(profile, spend_trend(profile))
    return [f"- **Trend:** {text} {TREND_CAVEAT}"] if text else []


def _customers(profile: Profile) -> list[str]:
    if not profile.by_customer:
        return []
    count = len(profile.by_customer)
    top = dict(list(profile.by_customer.items())[:TOP_CUSTOMERS])
    attributed = sum(stats.cost.total for stats in profile.by_customer.values())
    lines = ["", "## Spend by customer", "",
             f"- **Customers:** {count:,}; {_pct(attributed / profile.total.cost.total if profile.total.cost.total else None)} "
             "of spend is attributed to one"]
    decile = profile.top_customer_decile_share
    if decile is not None:
        lines.append(f"- **Costliest 10% of customers:** {_pct(decile)} of attributed spend")
    lines += ["", *_stats_table(f"Customer (top {min(count, TOP_CUSTOMERS)})", top,
                                profile.total.cost.total)]
    return lines


def _margins(m: MarginSummary | None) -> list[str]:
    if m is None:
        return []
    paid_cost = sum(r.monthly_cost for r in m.rows)
    lines = ["", "## Customer margin", "",
             f"- **Revenue on file:** {_usd(m.revenue_total)} a month from {customers_text(len(m.rows))} with usage; "
             f"their LLM cost is {_usd(paid_cost)} per 30 days "
             f"({_pct(paid_cost / m.revenue_total if m.revenue_total else None)} of that revenue)",
             f"- **LLM cost over {m.max_cost_share:.0%} of revenue:** {customers_text(len(m.over_threshold))}; "
             f"**costing more than they pay:** {customers_text(len(m.negative))}"]
    if m.unpaid:
        lines.append(f"- **No revenue (none on file, or $0):** {customers_text(len(m.unpaid))} cost {_usd(m.unpaid_cost)} per 30 days "
                     f"({_pct(m.unpaid_cost / m.cost_total if m.cost_total else None)} of customer-attributed spend)")
    if m.rows:
        lines += ["", "| Customer | LLM cost / 30 days | Revenue / month | LLM cost share |", "|---|---:|---:|---:|"]
        lines += [f"| {md_cell(r.customer)} | {_usd(r.monthly_cost)} | {_usd(r.monthly_revenue)} | {_pct(r.cost_share)} |"
                  for r in m.rows[:TOP_CUSTOMERS]]
    if m.unpaid:
        lines += ["", "| Customer with no revenue | LLM cost / 30 days |", "|---|---:|"]
        lines += [f"| {md_cell(r.customer)} | {_usd(r.monthly_cost)} |" for r in m.unpaid[:5]]
    lines += [""] + [f"- {note}" for note in m.notes]
    return lines


def _unusual_days(spikes: list[DaySpend]) -> list[str]:
    if not spikes:
        return []
    lines = ["## Unusual days", "",
             "Days far above a typical day (over 3 robust deviations above the median day, "
             "and at least 1.5x it). Check whether each was planned traffic.", "",
             "| Day | Spend | x median day | Largest route | Largest model |",
             "|---|---:|---:|---|---|"]
    for spike in spikes:
        lines.append(f"| {spike.day.isoformat()} | {_usd(spike.cost)} | {spike.ratio_to_median:.1f}x | "
                     f"{md_cell(spike.top_route or '-')} | {md_cell(spike.top_model)} |")
    return lines + [""]


SIZES_INTRO = "Tokens per request, per route."
SIZES_NOTE = ('Output p95 and the largest output are the evidence for a max_tokens cap: a cap a little above p95 stops runaway answers without cutting normal ones; check the truncation rate after. Input growth per call is the median rise in prompt tokens from one call to the next in a task; large growth means the whole history is resent each turn, so cache it or trim it.')


def growth_text(row: RouteSizes) -> str:
    return "n/a" if row.growth_per_call is None else f"{row.growth_per_call:+,.0f}"


def _sizes(rows: list[RouteSizes]) -> list[str]:
    if not rows:
        return []
    intro, rows = per_route(SIZES_INTRO, rows)
    lines = ["## Request sizes", "", intro, "",
             "| Route | Requests | Input p50 | Input p95 | Output p50 | Output p95 | Output max | Input growth per call |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    lines += [f"| {md_cell(r.route)} | {r.requests:,} | {r.input_p50:,} | {r.input_p95:,} | {r.output_p50:,} | "
              f"{r.output_p95:,} | {r.output_max:,} | {growth_text(r)} |" for r in rows]
    return lines + ["", f"- {SIZES_NOTE}", ""]


SPREAD_INTRO = "What one request costs, per route."
SPREAD_NOTE = ("When the costliest 1% of requests carry a large share of spend, start there: look up those "
               "requests for very long prompts, runaway output, or loops, and cap or route them.")
SPREAD_HEADERS = ["Route", "Requests", "Median", "p90", "p99", "Largest", "Costliest 1% of requests",
                  "Costliest 10%"]


def spread_rows(rows: list[CostSpread]) -> list[list[str]]:
    return [[r.route, f"{r.requests:,}", _usd(r.p50), _usd(r.p90), _usd(r.p99), _usd(r.largest),
             f"{_pct(r.top1_share)} of spend", f"{_pct(r.top10_share)} of spend"] for r in rows]


def _spread(rows: list[CostSpread]) -> list[str]:
    if not rows:
        return []
    intro, rows = per_route(SPREAD_INTRO, rows)
    lines = ["## Cost per request", "", intro, "",
             "| " + " | ".join(SPREAD_HEADERS) + " |", "|---|" + "---:|" * (len(SPREAD_HEADERS) - 1)]
    lines += [md_row(row) for row in spread_rows(rows)]
    return lines + ["", f"- {SPREAD_NOTE}", ""]


COSTLY_HEADERS = ["When (UTC)", "Request id", "Route", "Customer", "Model", "Input", "Output", "Cost", "Ended"]
COSTLY_INTRO = "The most expensive single requests, to look up in your own logs by id, time and route."


def costly_rows(rows: list[CostlyRequest]) -> list[list[str]]:
    return [[r.start.strftime("%Y-%m-%d %H:%M:%S") if r.start else "-", r.request_id or "-", r.route,
             r.customer or "-", r.model, f"{r.input_tokens:,}", f"{r.output_tokens:,}", _usd(r.cost),
             r.finish or "-"] for r in rows]


def _costly(rows: list[CostlyRequest]) -> list[str]:
    if not rows:
        return []
    lines = ["## Costliest requests", "", COSTLY_INTRO, "",
             "| " + " | ".join(COSTLY_HEADERS) + " |", "|---|---|---|---|---|---:|---:|---:|---|"]
    lines += [md_row(row) for row in costly_rows(rows)]
    return lines + [""]


def _tasks(profile: Profile) -> list[str]:
    tasks = profile.tasks
    if not tasks:
        return []
    return [
        "## Cost per task",
        "",
        f"- **Tasks:** {tasks.tasks:,} ({tasks.succeeded:,} succeeded, {tasks.failed:,} failed, "
        f"{tasks.unknown:,} without an outcome)",
        f"- **Cost per task:** {_usd(tasks.cost_per_task)}",
        f"- **Cost per completed task:** {_usd(tasks.cost_per_completed_task)} "
        "(all task spend, failures included, divided by successes)",
        "",
        *_task_routes(profile),
    ]


TASK_ROUTE_INTRO = "A task belongs to the route that carried most of its cost."
TASK_ROUTE_HEADERS = ["Route", "Tasks", "Succeeded", "Failed", "Cost per task", "Cost per completed task",
                      "Share of task spend"]


def task_route_rows(profile: Profile) -> list[list[str]]:
    """One row per route with tasks; empty when tasks run on one route only."""
    routes = tasks_by_route(profile)
    if len(routes) < 2:
        return []
    total = sum(stats.total_cost for stats in routes.values())
    return [[route, f"{s.tasks:,}", f"{s.succeeded:,}", f"{s.failed:,}", _usd(s.cost_per_task),
             _usd(s.cost_per_completed_task) if s.cost_per_completed_task is not None else "n/a",
             _pct(s.total_cost / total if total else None)] for route, s in routes.items()]


def _task_routes(profile: Profile) -> list[str]:
    rows = task_route_rows(profile)
    if not rows:
        return []
    intro, rows = per_route(TASK_ROUTE_INTRO, rows)
    lines = [f"**Per route.** {intro}", "",
             "| " + " | ".join(TASK_ROUTE_HEADERS) + " |", "|---|" + "---:|" * (len(TASK_ROUTE_HEADERS) - 1)]
    return lines + [md_row(row) for row in rows] + [""]


def _task_dict(tasks: TaskStats) -> dict[str, Any]:
    return {"tasks": tasks.tasks, "succeeded": tasks.succeeded, "failed": tasks.failed,
            "unknown": tasks.unknown, "total_cost_usd": tasks.total_cost,
            "failed_cost_usd": tasks.failed_cost, "cost_per_task_usd": tasks.cost_per_task,
            "cost_per_completed_task_usd": tasks.cost_per_completed_task}


def _findings(profile: Profile, findings: list[Finding]) -> list[str]:
    label = "30-day estimate" if profile.monthly_factor else "Estimate (period)"
    lines = [
        "## Opportunities",
        "",
        "Free wins first, then tradeoffs; each group by estimated dollars. Estimates are "
        "ceilings or what-ifs (see Basis), to be confirmed from usage after each change.",
        "",
        f"| # | Type | Opportunity | {label} | Basis | Next step |",
        "|---|---|---|---:|---|---|",
    ]
    if not findings:
        lines.append("| - | - | No opportunities crossed the thresholds | - | - | - |")
    for index, finding in enumerate(findings, start=1):
        value = finding.savings
        if value is not None and profile.monthly_factor:
            value *= profile.monthly_factor
        kind = "Free" if finding.kind == FREE else "Needs eval"
        lines.append(
            md_row([index, kind, finding.title, _usd(value), finding.basis, finding.action])
        )
    return lines


def _caveats(profile: Profile, findings: list[Finding]) -> list[str]:
    table = profile.price_table
    lines = [
        "## Notes",
        "",
        f"- Prices: list prices checked {table.verified_on.isoformat()} "
        f"({', '.join(table.sources)}). Negotiated discounts and credits are not applied.",
    ]
    stale = stale_price_note(table)
    if stale:
        lines.append(f"- **Prices may be out of date:** {stale}")
    for model, requests in sorted(profile.unpriced.items()):
        noun = "request" if requests == 1 else "requests"
        lines.append(f"- **Not priced:** `{model}` ({requests:,} {noun}) has no price entry; "
                     "add it with --pricing. Its spend is missing from every total above.")
    lines.extend(f"- {note}" for note in profile.notes)
    return lines


def render_markdown(profile: Profile, findings: list[Finding], title: str = "LLM cost profile",
                    margins: MarginSummary | None = None, groups: dict[str, dict[str, Stats]] | None = None) -> str:
    sections = [
        [f"# {title}", ""],
        _summary(profile),
        ["", "## Spend by model", ""],
        _stats_table("Model", profile.by_model, profile.total.cost.total),
    ]
    if profile.by_route:
        sections += [
            ["", "## Spend by route / workspace / project", ""],
            _stats_table("Route", profile.by_route, profile.total.cost.total),
        ]
    for key, rows in (groups or {}).items():
        sections += [["", f"## Spend by {key}", ""], _stats_table(key[:1].upper() + key[1:], rows, profile.total.cost.total)]
    sections += [_customers(profile), _margins(margins), [""], _tasks(profile), _sizes(request_sizes(profile)),
                 _spread(cost_spread(profile)), _costly(costliest_requests(profile)),
                 _unusual_days(unusual_days(profile)),
                 _findings(profile, findings), [""], _caveats(profile, findings)]
    return "\n".join(line for section in sections for line in section) + "\n"


def _stats_dict(stats: Stats) -> dict[str, Any]:
    return {
        "spend_usd": stats.cost.total,
        "requests": stats.requests,
        "uncached_input_tokens": stats.uncached_input_tokens,
        "cache_read_tokens": stats.cache_read_tokens,
        "cache_write_tokens": stats.cache_write_tokens,
        "output_tokens": stats.output_tokens,
        "reasoning_tokens": stats.reasoning_tokens,
        "cache_hit_rate": stats.cache_hit_rate,
        "output_cost_share": stats.output_cost_share,
        "cost_usd": {
            "uncached_input": stats.cost.uncached_input,
            "cache_write": stats.cost.cache_write,
            "cache_read": stats.cost.cache_read,
            "output": stats.cost.output,
            "web_search": stats.cost.web_search,
        },
    }


def _margins_dict(m: MarginSummary | None) -> dict[str, Any] | None:
    if m is None:
        return None
    return {
        "max_cost_share": m.max_cost_share,
        "revenue_monthly_usd": m.revenue_total,
        "over_threshold": len(m.over_threshold),
        "negative": len(m.negative),
        "unpaid_cost_30d_usd": m.unpaid_cost,
        "customers": [{"customer": r.customer, "llm_cost_30d_usd": r.monthly_cost,
                       "monthly_revenue_usd": r.monthly_revenue, "llm_cost_share": r.cost_share}
                      for r in m.rows + m.unpaid],
        "notes": m.notes,
    }


def render_json(profile: Profile, findings: list[Finding], margins: MarginSummary | None = None,
                groups: dict[str, dict[str, Stats]] | None = None) -> str:
    tasks = profile.tasks
    doc = {
        "period": {
            "start": profile.period_start.isoformat() if profile.period_start else None,
            "end": profile.period_end.isoformat() if profile.period_end else None,
            "days": profile.days,
            "monthly_factor": profile.monthly_factor,
        },
        "total": _stats_dict(profile.total),
        "by_model": {k: _stats_dict(v) for k, v in profile.by_model.items()},
        "by_route": {k: _stats_dict(v) for k, v in profile.by_route.items()},
        "by_customer": {k: _stats_dict(v) for k, v in profile.by_customer.items()},
        "by_label": {key: {k: _stats_dict(v) for k, v in rows.items()} for key, rows in (groups or {}).items()},
        "top_customer_decile_share": profile.top_customer_decile_share,
        "trend": trend_dict(spend_trend(profile)),
        "reported_cost": reported_dict(reported_cost(profile)),
        "customer_margins": _margins_dict(margins),
        "request_sizes": [
            {"route": r.route, "requests": r.requests, "input_p50": r.input_p50, "input_p95": r.input_p95,
             "output_p50": r.output_p50, "output_p95": r.output_p95, "output_max": r.output_max,
             "input_growth_per_call": r.growth_per_call, "growth_tasks": r.growth_tasks}
            for r in request_sizes(profile)
        ],
        "cost_spread": [
            {"route": r.route, "requests": r.requests, "p50_usd": r.p50, "p90_usd": r.p90, "p99_usd": r.p99,
             "largest_usd": r.largest, "top1_share": r.top1_share, "top10_share": r.top10_share}
            for r in cost_spread(profile)
        ],
        "costliest_requests": [
            {"time": r.start.isoformat() if r.start else None, "request_id": r.request_id, "route": r.route,
             "customer": r.customer, "model": r.model, "input_tokens": r.input_tokens,
             "output_tokens": r.output_tokens, "cost_usd": r.cost, "finish": r.finish}
            for r in costliest_requests(profile)
        ],
        "unusual_days": [
            {"day": d.day.isoformat(), "spend_usd": d.cost, "ratio_to_median": d.ratio_to_median,
             "top_route": d.top_route, "top_model": d.top_model}
            for d in unusual_days(profile)
        ],
        "tasks": None if not tasks else _task_dict(tasks),
        "tasks_by_route": {route: _task_dict(stats) for route, stats in tasks_by_route(profile).items()},
        "opportunities": [
            {"key": f.key, "kind": f.kind, "title": f.title, "period_savings_usd": f.savings,
             "basis": f.basis, "action": f.action}
            for f in findings
        ],
        "unpriced_models": profile.unpriced,
        "notes": profile.notes,
        "prices_verified_on": profile.price_table.verified_on.isoformat(),
    }
    return json.dumps(doc, indent=2)
