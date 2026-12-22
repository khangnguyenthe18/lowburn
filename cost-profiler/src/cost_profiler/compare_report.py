"""Render a before/after comparison as a Markdown savings statement or JSON."""

from __future__ import annotations

import json
from typing import Any

from .compare import (
    COST_UP,
    NO_CHANGE,
    PER_TASK,
    QUALITY_DROPPED,
    SAVED,
    Comparison,
    UnitCost,
)
from .drivers import BOTH, NEW, RouteChange, SpendChange, spend_change
from .report import _pct, _period_text, _tokens, _usd, md_cell, md_row

TOP_DRIVERS = 8

METRIC_TEXT = {
    PER_TASK: "cost per completed task (all task spend, failures included, divided by tasks that succeeded)",
    "cost per request": "cost per request (all spend divided by requests)",
}


def _signed(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.0%}"


def _verdict_text(c: Comparison) -> str:
    interval = c.low is not None
    if c.quality.status == QUALITY_DROPPED:
        if c.change is not None and c.change > 0:
            return "Worse on both counts: cost went up and task success fell by more than the noise."
        return ("Not a saving: task success fell by more than the noise, so the cheaper period "
                "did less of the work.")
    if c.verdict == SAVED:
        return ("Saved: the whole 95% interval is below zero." if interval
                else "Lower, but without an interval (see Notes).")
    if c.verdict == NO_CHANGE:
        return "No measurable change: the 95% interval includes zero."
    if c.verdict == COST_UP:
        return ("Cost went up: the whole 95% interval is above zero." if interval
                else "Higher, but without an interval (see Notes).")
    return "Cannot compare: one period has no completed units."


def _units(c: Comparison, unit: UnitCost) -> str:
    noun = "completed tasks" if c.metric == PER_TASK else "requests"
    return f"{unit.units:,} {noun}"


def signed_usd(value: float) -> str:
    text = _usd(abs(value))
    if text == _usd(0):
        return "$0"
    return f"-{text}" if value < 0 else f"+{text}"


def _per_request_tokens(stats) -> int:
    return round(stats.input_tokens / stats.requests) if stats.requests else 0


def driver_detail(r: RouteChange) -> str:
    """What changed inside a route's requests, in tokens."""
    if r.status == NEW:
        return "new route"
    if r.status != BOTH:
        return "no longer called"
    b, a = r.before, r.after
    parts = [f"input {_tokens(_per_request_tokens(b))} -> {_tokens(_per_request_tokens(a))} per request",
             f"cache hit {_pct(b.cache_hit_rate)} -> {_pct(a.cache_hit_rate)}",
             f"output {_tokens(round(b.output_tokens / b.requests))} -> {_tokens(round(a.output_tokens / a.requests))}"]
    return "; ".join(parts)


def spend_change_summary(sc: SpendChange) -> str:
    relative = f", {sc.relative:+.0%}" if sc.relative is not None else ""
    return (f"Spend {sc.basis}: {_usd(sc.spend_before)} before, {_usd(sc.spend_after)} after "
            f"({signed_usd(sc.change)}{relative}). More or fewer requests account for {signed_usd(sc.volume)}; "
            f"cost per request for {signed_usd(sc.unit)}.")


def largest_driver_text(sc: SpendChange) -> str | None:
    if not sc.routes or not sc.routes[0].total:
        return None
    r = sc.routes[0]
    if r.status != BOTH:
        return f"route '{r.route}' ({signed_usd(r.total)}, {driver_detail(r)})"
    main = r.main_component
    mostly = f", mostly {main[0]}" if main and r.unit else ""
    return (f"route '{r.route}' ({signed_usd(r.total)}: {signed_usd(r.volume)} from volume, "
            f"{signed_usd(r.unit)} from cost per request{mostly})")


DRIVER_HEADERS = ["Route", "Requests", "Cost per request", "From volume", "From cost per request",
                  "Largest part of the cost-per-request change", "Inside the requests"]
DRIVER_METHOD = ("Volume is (requests after - requests before) x cost per request before; cost per request is "
                 "requests after x the change in cost per request. The two add up to the route's change. Both "
                 "periods use the same price table, so list-price changes are not among the drivers.")


def driver_rows(sc: SpendChange) -> list[list[str]]:
    """The largest TOP_DRIVERS routes, then one row for the rest."""
    rows = []
    for r in sc.routes[:TOP_DRIVERS]:
        unit_before = _usd(r.before.cost_per_request) if r.before.requests else "-"
        unit_after = _usd(r.after.cost_per_request) if r.after.requests else "-"
        main = r.main_component
        rows.append([r.route, f"{r.requests_before:,.0f} -> {r.requests_after:,.0f}", f"{unit_before} -> {unit_after}",
                     signed_usd(r.volume), signed_usd(r.unit), f"{main[0]} {signed_usd(main[1])}" if main else "-",
                     driver_detail(r)])
    rest = sc.routes[TOP_DRIVERS:]
    if rest:
        rows.append([f"{len(rest)} other routes", "", "", signed_usd(sum(r.volume for r in rest)),
                     signed_usd(sum(r.unit for r in rest)), "", ""])
    return rows


def _spend_change_lines(sc: SpendChange | None) -> list[str]:
    if sc is None or not sc.routes:
        return []
    head = [f"Requests {sc.basis}" if h == "Requests" else h for h in DRIVER_HEADERS]
    lines = ["", "## What changed spend", "", spend_change_summary(sc), "",
             "| " + " | ".join(head) + " |", "|---|---:|---:|---:|---:|---|---|"]
    lines += [md_row(row) for row in driver_rows(sc)]
    return lines + ["", DRIVER_METHOD]


def spend_change_dict(sc: SpendChange | None) -> dict[str, Any] | None:
    if sc is None:
        return None

    def route(r: RouteChange) -> dict[str, Any]:
        return {"route": r.route, "status": r.status, "requests_before": r.requests_before,
                "requests_after": r.requests_after, "cost_per_request_before_usd": r.before.cost_per_request,
                "cost_per_request_after_usd": r.after.cost_per_request, "volume_usd": r.volume,
                "cost_per_request_effect_usd": r.unit, "components_usd": r.components,
                "cache_hit_before": r.before.cache_hit_rate, "cache_hit_after": r.after.cache_hit_rate}

    return {"basis": sc.basis, "before_usd": sc.spend_before, "after_usd": sc.spend_after,
            "change_usd": sc.change, "volume_usd": sc.volume, "cost_per_request_effect_usd": sc.unit,
            "routes": [route(r) for r in sc.routes]}


def render_compare_markdown(c: Comparison, title: str = "Savings statement") -> str:
    q = c.quality
    interval = (f" (95% interval {_signed(c.low)} to {_signed(c.high)})"
                if c.low is not None else "")
    quality = "not logged"
    if q.before is not None and q.after is not None:
        quality = f"{_pct(q.before)} before, {_pct(q.after)} after ({q.status})"
    lines = [
        f"# {title}",
        "",
        "## Result",
        "",
        f"- **Measured on:** {METRIC_TEXT[c.metric]}",
        f"- **Before:** {_usd(c.before.value)} over {_units(c, c.before)}; "
        f"{_period_text(c.before_profile)}",
        f"- **After:** {_usd(c.after.value)} over {_units(c, c.after)}; "
        f"{_period_text(c.after_profile)}",
        f"- **Change:** {_signed(c.change)}{interval}",
        f"- **Verdict:** {_verdict_text(c)}",
        f"- **Task success:** {quality}",
    ]
    if c.period_savings is not None and c.quality.status != QUALITY_DROPPED:
        label, sign = ("Saved", 1) if c.period_savings >= 0 else ("Extra cost", -1)
        monthly = f"; {_usd(sign * c.monthly_savings)} per 30 days" if c.monthly_savings is not None else ""
        lines.append(f"- **{label} at the after period's volume:** {_usd(sign * c.period_savings)} in the "
                     f"period{monthly} (before unit cost minus after unit cost, times after units)")
    lines += _spend_change_lines(spend_change(c.before_profile, c.after_profile))
    if c.by_route:
        lines += [
            "",
            "## By route",
            "",
            "| Route | Before | After | Change | Share of spend before | Share after |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for row in c.by_route:
            lines.append(f"| {md_cell(row.name)} | {_usd(row.before.value)} | {_usd(row.after.value)} | "
                         f"{_signed(row.change)} | {_pct(row.before_share)} | {_pct(row.after_share)} |")
    lines += [
        "",
        "## Model mix (share of spend)",
        "",
        "| Model | Before | After |",
        "|---|---:|---:|",
    ]
    for model, before, after in c.model_share:
        lines.append(f"| {md_cell(model)} | {_pct(before)} | {_pct(after)} |")
    lines += ["", "## Notes", ""]
    lines += [f"- {note}" for note in c.notes]
    return "\n".join(lines) + "\n"


def _unit_dict(unit: UnitCost) -> dict[str, Any]:
    return {"value_usd": unit.value, "units": unit.units, "samples": unit.samples,
            "log_standard_error": unit.log_se}


def render_compare_json(c: Comparison) -> str:
    doc = {
        "metric": c.metric,
        "before": _unit_dict(c.before),
        "after": _unit_dict(c.after),
        "change": c.change,
        "interval_95": None if c.low is None else [c.low, c.high],
        "paired_tasks": c.paired_tasks,
        "verdict": c.verdict,
        "quality": {
            "success_rate_before": c.quality.before,
            "success_rate_after": c.quality.after,
            "difference_interval_95": (None if c.quality.diff_low is None
                                       else [c.quality.diff_low, c.quality.diff_high]),
            "status": c.quality.status,
        },
        "period_savings_usd": c.period_savings,
        "monthly_savings_usd": c.monthly_savings,
        "by_route": [
            {"route": r.name, "before": _unit_dict(r.before), "after": _unit_dict(r.after),
             "change": r.change, "share_before": r.before_share, "share_after": r.after_share}
            for r in c.by_route
        ],
        "model_share": [{"model": m, "before": b, "after": a} for m, b, a in c.model_share],
        "spend_change": spend_change_dict(spend_change(c.before_profile, c.after_profile)),
        "notes": c.notes,
    }
    return json.dumps(doc, indent=2)
