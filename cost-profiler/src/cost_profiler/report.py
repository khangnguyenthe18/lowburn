"""Render a profile and its findings as Markdown or JSON."""

from __future__ import annotations

import json
from typing import Any

from .analyze import Profile, Stats
from .findings import FREE, Finding


def _usd(value: float | None) -> str:
    if value is None:
        return "n/a"
    if abs(value) >= 100:
        return f"${value:,.0f}"
    if abs(value) >= 1:
        return f"${value:,.2f}"
    return f"${value:.4f}"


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


def _stats_table(title: str, rows: dict[str, Stats], total: float) -> list[str]:
    lines = [
        f"| {title} | Spend | Share | Requests | Input | Cache hit | Output | Output $ share |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, stats in rows.items():
        share = stats.cost.total / total if total else None
        lines.append(
            f"| {name} | {_usd(stats.cost.total)} | {_pct(share)} | {stats.requests:,} | "
            f"{_tokens(stats.input_tokens)} | {_pct(stats.cache_hit_rate)} | "
            f"{_tokens(stats.output_tokens)} | {_pct(stats.output_cost_share)} |"
        )
    return lines


def _summary(profile: Profile) -> list[str]:
    total = profile.total
    period = "unknown (no timestamps)"
    if profile.period_start and profile.period_end:
        period = f"{profile.period_start:%Y-%m-%d %H:%M} to {profile.period_end:%Y-%m-%d %H:%M} UTC"
        if profile.days:
            period += f" ({profile.days:.1f} days)"
    monthly = _monthly(profile, total.cost.total)
    batch_share = total.batch_cost / total.cost.total if total.cost.total else None
    lines = [
        "## Summary",
        "",
        f"- **Period:** {period}",
        f"- **Spend in period (list price):** {_usd(total.cost.total)}",
        f"- **30-day projection:** {_usd(monthly) if monthly is not None else 'n/a (under one day of data)'}",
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
    ]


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
            f"| {index} | {kind} | {finding.title} | {_usd(value)} | {finding.basis} | {finding.action} |"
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
    for model, requests in sorted(profile.unpriced.items()):
        noun = "request" if requests == 1 else "requests"
        lines.append(f"- **Not priced:** `{model}` ({requests:,} {noun}) has no price entry; "
                     "add it with --pricing. Its spend is missing from every total above.")
    lines.extend(f"- {note}" for note in profile.notes)
    return lines


def render_markdown(profile: Profile, findings: list[Finding], title: str = "LLM cost profile") -> str:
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
    sections += [[""], _tasks(profile), _findings(profile, findings), [""], _caveats(profile, findings)]
    return "\n".join(line for section in sections for line in section) + "\n"


def _stats_dict(stats: Stats) -> dict[str, Any]:
    return {
        "spend_usd": stats.cost.total,
        "requests": stats.requests,
        "uncached_input_tokens": stats.uncached_input_tokens,
        "cache_read_tokens": stats.cache_read_tokens,
        "cache_write_tokens": stats.cache_write_tokens,
        "output_tokens": stats.output_tokens,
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


def render_json(profile: Profile, findings: list[Finding]) -> str:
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
        "tasks": None if not tasks else {
            "tasks": tasks.tasks, "succeeded": tasks.succeeded, "failed": tasks.failed,
            "unknown": tasks.unknown, "total_cost_usd": tasks.total_cost,
            "failed_cost_usd": tasks.failed_cost, "cost_per_task_usd": tasks.cost_per_task,
            "cost_per_completed_task_usd": tasks.cost_per_completed_task,
        },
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
