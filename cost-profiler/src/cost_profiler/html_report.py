"""Render a profile and its findings as one self-contained HTML page (see html_page.py).

The cover carries the totals and the flame graph of all spend. Every finding then shows where in that same
graph it sits. Bars are drawn inside the tables that hold their numbers, so no value is only a picture.
"""

from __future__ import annotations

import re
import statistics
from datetime import date, timedelta

from .analyze import (DaySpend, Profile, Stats, Trend, daily_spend, reported_cost, spend_trend, trend_values,
                      unusual_days)
from .findings import FREE, Finding
from .flame import PART_NAMES, Frame, Spend, flame, spend_by_part, spend_within
from .flame_html import draw, spot
from .html_page import Section, _e, figures, notes_list, page, table
from .margins import MarginSummary, customers_text
from .pricing import stale_price_note
from .report import (COSTLY_HEADERS, COSTLY_INTRO, SIZES_INTRO, SIZES_NOTE, SPREAD_HEADERS, SPREAD_INTRO, SPREAD_NOTE,
                     TASK_ROUTE_HEADERS, TASK_ROUTE_INTRO, TOP_CUSTOMERS, TREND_CAVEAT, _monthly, _pct, _period_text,
                     _tokens, _usd, costly_rows, growth_text, listed, per_route, reported_text, spread_rows,
                     task_route_rows, trend_text)
from .sizes import costliest_requests, cost_spread, request_sizes

FOOTER = "Made with cost-profiler. Totals are at list price from the token counts in the input."
PLOT_TOP = 86          # percent of the plot's height the tallest day fills; labels stand above it
MAX_GRAPH_ROWS = 40


def _summary(profile: Profile) -> str:
    total = profile.total
    monthly = _monthly(profile, total.cost.total)
    items = [("Spend in period, list price", _usd(total.cost.total)),
             ("30-day projection", _usd(monthly) if monthly is not None else "n/a")]
    if profile.tasks and profile.tasks.cost_per_completed_task is not None:
        items.append(("Cost per completed task", _usd(profile.tasks.cost_per_completed_task)))
    items += [("Requests", f"{total.requests:,}"), ("Cache hit rate", _pct(total.cache_hit_rate))]
    reported = reported_text(reported_cost(profile))
    return figures(items) + (f'<p class="aside">{_e(reported)}</p>' if reported else "")


def _share(part: float, whole: float) -> str:
    share = part / whole if whole else 0.0
    return "under 1%" if 0 < share < 0.005 else _pct(share)


# What to change ----------------------------------------------------------------------------

def _spot(finding: Finding, root: Frame, spend: Spend, factor: float, unit: str) -> str:
    """Where in the flame graph the finding sits, and what that part of it costs."""
    where = finding.where
    if where is None or root.cost <= 0:
        return '<div class="spot">Across every route and model.</div>'
    names = [name for name in (where.route, where.model) if name]
    if where.parts:
        names.append(" and ".join(PART_NAMES[part].lower() for part in where.parts))
    cost = spend_within(spend, where)
    text = f"{', '.join(names)}: {_usd(cost * factor)} {unit}, {_share(cost, root.cost)} of spend"
    return f'<div class="spot">{spot(root, where, text)}{_e(text)}</div>'


def _finding(finding: Finding, root: Frame, spend: Spend, factor: float, unit: str) -> str:
    value = (f"{_e(_usd(finding.savings * factor))}<small>{unit}</small>" if finding.savings is not None
             else "n/a<small>no saving</small>")
    return (f'<li><div class="opp-value">{value}</div><div><h4>{_e(finding.title)}</h4>'
            f"<p><strong>Basis:</strong> {_e(finding.basis)}</p>"
            f"<p><strong>Next step:</strong> {_e(finding.action)}</p></div>{_spot(finding, root, spend, factor, unit)}</li>")


def _opportunities(profile: Profile, findings: list[Finding], root: Frame, spend: Spend) -> Section:
    factor = profile.monthly_factor or 1.0
    unit = "per 30 days" if profile.monthly_factor else "in this period"
    if not findings:
        return Section("change", "What to change", "<p>No opportunity crossed the thresholds.</p>")
    body = ("<p>Estimates are ceilings or what-ifs, each with its basis, to be confirmed from usage after each change. "
            "They can overlap, so they are not added up.</p>")
    for heading, group in (("Free wins", [f for f in findings if f.kind == FREE]),
                           ("Needs an eval first", [f for f in findings if f.kind != FREE])):
        if group:
            items = "".join(_finding(f, root, spend, factor, unit) for f in group)
            body += f'<h3>{heading}</h3><ol class="opps">{items}</ol>'
    return Section("change", "What to change", body)


# Where it went -----------------------------------------------------------------------------

def _graph_table(spend: Spend) -> str:
    """The flame graph's numbers, one row per route and model."""
    rows = sorted(((sum(parts.values()), route, model, parts) for (route, model), parts in spend.items()),
                  key=lambda row: -row[0])
    used = [part for part in PART_NAMES if any(parts[part] > 0 for *_, parts in rows)]
    cells = [[route, model, _usd(cost), *(_usd(parts[part]) for part in used)] for cost, route, model, parts in rows]
    more = (f"<p>The {MAX_GRAPH_ROWS} costliest of {len(cells):,}.</p>" if len(cells) > MAX_GRAPH_ROWS else "")
    head = ["Route", "Model", "Spend", *(PART_NAMES[part] for part in used)]
    return (f"<details><summary>The flame graph as a table</summary>{more}"
            f"{table(head, cells[:MAX_GRAPH_ROWS], frozenset({1}))}</details>")


def _components(profile: Profile, spend: Spend) -> Section:
    cost = profile.total.cost
    parts = [("Uncached input", cost.uncached_input), ("Cache writes", cost.cache_write),
             ("Cache reads", cost.cache_read), ("Output", cost.output)]
    if cost.web_search > 0:
        parts.append(("Web search", cost.web_search))
    rows = [[label, _usd(value), _pct(value / cost.total if cost.total else None)] for label, value in parts]
    return Section("paid-for", "What the money paid for",
                   table(["Cost component", "Spend", "Share"], rows, bars=[value for _, value in parts])
                   + (_graph_table(spend) if spend else ""), "Token types")


def _breakdown(anchor: str, heading: str, column: str, rows: dict[str, Stats], total: float, intro: str = "",
               short: str = "") -> Section | None:
    if not rows:
        return None
    shown = listed(rows)
    head = [column, "Spend", "Share", "Requests", "Input", "Cache hit", "Output", "Output $ share"]
    cells = [[name, _usd(s.cost.total), _pct(s.cost.total / total if total else None), f"{s.requests:,}",
              _tokens(s.input_tokens), _pct(s.cache_hit_rate), _tokens(s.output_tokens), _pct(s.output_cost_share)]
             for name, s in shown]
    # The row that adds up the rest has no bar: it would dwarf the routes above it.
    bars = [s.cost.total if name in rows else 0.0 for name, s in shown]
    return Section(anchor, heading, intro + table(head, cells, bars=bars), short)


def _labels(groups: dict[str, dict[str, Stats]] | None, total: float) -> list[Section | None]:
    return [_breakdown(f"by-{index}-{re.sub(r'[^a-z0-9]+', '-', key.lower()).strip('-')}", f"Spend by {key}",
                       key[:1].upper() + key[1:], rows, total)
            for index, (key, rows) in enumerate((groups or {}).items(), start=1)]


# Spend per day -----------------------------------------------------------------------------

def _daily_chart(daily: dict[date, float], spikes: list[DaySpend], trend: Trend | None = None) -> str:
    """One bar per calendar day, empty days included. The drawing stretches to the page's width, so its
    text is laid over it in HTML and stays the size of text."""
    if len(daily) < 2:
        return ""
    spike_days = {spike.day: spike for spike in spikes}
    median = statistics.median(daily.values())   # of days with traffic, as the unusual-day multiples
    first, last = min(daily), max(daily)
    daily = {first + timedelta(days=i): daily.get(first + timedelta(days=i), 0.0)
             for i in range((last - first).days + 1)}
    count = len(daily)
    scale = PLOT_TOP / (max(daily.values()) or 1)
    marks, words = [], []
    for index, (day, cost) in enumerate(daily.items()):
        spike = spike_days.get(day)
        tip = f"{day.isoformat()}: {_usd(cost)}" + (f" ({spike.ratio_to_median:.1f}x the median day)" if spike else "")
        height = max(0.6, cost * scale) if cost > 0 else 0
        marks.append(f'<g{" class=" + chr(34) + "odd" + chr(34) if spike else ""}><title>{_e(tip)}</title>'
                     f'<rect class="day" x="{index + 0.06:.2f}" y="{100 - height:.2f}" width="0.88" height="{height:.2f}"/>'
                     f'<rect class="hit" x="{index}" y="0" width="1" height="100"/></g>')
        if spike:
            words.append(f'<span class="times" style="left:{100 * (index + 0.5) / count:.2f}%;bottom:{height:.2f}%">'
                         f"{spike.ratio_to_median:.1f}x</span>")
    level = 100 - median * scale
    line = (f'<line class="median" x1="0" y1="{level:.2f}" x2="{count}" y2="{level:.2f}" '
            'vector-effect="non-scaling-stroke"/>')
    drawn = trend is not None and trend.direction != "flat" and trend.first_day in daily and trend.last_day in daily
    if drawn:
        fitted, days = trend_values(trend), list(daily)
        points = " ".join(f"{days.index(day) + 0.5},{100 - max(0.0, fitted[day]) * scale:.2f}"
                          for day in (trend.first_day, trend.last_day))
        line += (f'<g><title>{_e(f"Trend: {_usd(fitted[trend.first_day])} to {_usd(fitted[trend.last_day])} a day")}</title>'
                 f'<polyline class="trend" points="{points}" vector-effect="non-scaling-stroke"/></g>')
    keys = ('<span><span class="key"></span>Day</span>'
            f'<span><span class="key dashes"></span>Median day, {_e(_usd(median))}</span>')
    if spikes:
        keys += '<span><span class="key ink"></span>Unusual day, with its multiple of the median day</span>'
    if drawn:
        keys += '<span><span class="key line"></span>Trend over whole days</span>'
    return (f'<figure class="days"><div class="plot"><svg viewBox="0 0 {count} 100" preserveAspectRatio="none" role="img" '
            f'aria-label="Spend per day, {count} days">{"".join(marks)}{line}</svg>{"".join(words)}</div>'
            f'<p class="ends"><span>{first.isoformat()}</span><span>{last.isoformat()}</span></p>'
            f'<div class="legend">{keys}</div></figure>')


def _daily(profile: Profile) -> Section | None:
    spikes, trend = unusual_days(profile), spend_trend(profile)
    chart = _daily_chart(daily_spend(profile), spikes, trend)
    if not chart:
        return None
    trend_line = trend_text(profile, trend)
    text = f"<p>{_e(trend_line)} {_e(TREND_CAVEAT)}</p>" if trend_line else ""
    if not spikes:
        return Section("days", "Spend per day", text + chart)
    text += ("<p>Unusual days are over 3 robust deviations above the median day and at least 1.5x it. "
             "Check whether each was planned traffic.</p>")
    return Section("days", "Spend per day", text + chart + table(
        ["Day", "Spend", "x median day", "Largest route", "Largest model"],
        [[s.day.isoformat(), _usd(s.cost), f"{s.ratio_to_median:.1f}x", s.top_route or "-", s.top_model] for s in spikes],
        text=frozenset({3, 4})))


# Customers, tasks and requests -------------------------------------------------------------

def _customers(profile: Profile) -> Section | None:
    if not profile.by_customer:
        return None
    total = profile.total.cost.total
    count = len(profile.by_customer)
    attributed = sum(s.cost.total for s in profile.by_customer.values())
    intro = (f"<p>{count:,} customers; {_e(_pct(attributed / total if total else None))} of spend is "
             "attributed to one.")
    decile = profile.top_customer_decile_share
    if decile is not None:
        intro += f" The costliest 10% of customers account for {_e(_pct(decile))} of attributed spend."
    intro += f" Showing the top {min(count, TOP_CUSTOMERS)}.</p>"
    top = dict(list(profile.by_customer.items())[:TOP_CUSTOMERS])
    return _breakdown("customers", "Spend by customer", "Customer", top, total, intro)


def _margins(m: MarginSummary | None) -> Section | None:
    if m is None:
        return None
    paid_cost = sum(r.monthly_cost for r in m.rows)
    share = _pct(paid_cost / m.revenue_total if m.revenue_total else None)
    intro = (f"<p>{_e(_usd(m.revenue_total))} a month of revenue on file from {customers_text(len(m.rows))} with usage; "
             f"their LLM cost is {_e(_usd(paid_cost))} per 30 days, {_e(share)} of that revenue. "
             f"LLM calls take over {m.max_cost_share:.0%} of revenue for {customers_text(len(m.over_threshold))} and "
             f"more than all of it for {customers_text(len(m.negative))}.")
    if m.unpaid:
        intro += (f" {customers_text(len(m.unpaid))} with no revenue (none on file, or $0) cost {_e(_usd(m.unpaid_cost))} per 30 days.")
    intro += "</p>"
    rows = [[r.customer, _usd(r.monthly_cost), _usd(r.monthly_revenue), _pct(r.cost_share)] for r in m.rows[:TOP_CUSTOMERS]]
    rows_table = table(["Customer", "LLM cost / 30 days", "Revenue / month", "LLM cost share"], rows) if rows else ""
    unpaid = ""
    if m.unpaid:
        unpaid = "<h3>No revenue (none on file, or $0)</h3>" + table(
            ["Customer", "LLM cost / 30 days"], [[r.customer, _usd(r.monthly_cost)] for r in m.unpaid[:5]])
    return Section("margin", "Customer margin", intro + rows_table + unpaid + notes_list(m.notes))


def _tasks(profile: Profile) -> Section | None:
    tasks = profile.tasks
    if not tasks:
        return None
    rows = [["Tasks", f"{tasks.tasks:,}"], ["Succeeded", f"{tasks.succeeded:,}"], ["Failed", f"{tasks.failed:,}"],
            ["Without an outcome", f"{tasks.unknown:,}"], ["Cost per task", _usd(tasks.cost_per_task)],
            ["Cost per completed task", _usd(tasks.cost_per_completed_task)]]
    route_intro, route_rows = per_route(TASK_ROUTE_INTRO, task_route_rows(profile))
    by_route = f"<h3>Per route</h3><p>{route_intro}</p>{table(TASK_ROUTE_HEADERS, route_rows)}" if route_rows else ""
    return Section("tasks", "Cost per task",
                   "<p>Cost per completed task is all task spend, failures included, divided by the tasks that "
                   f"succeeded.</p>{table(['Measure', 'Value'], rows)}{by_route}")


def _sizes(profile: Profile) -> Section | None:
    intro, rows = per_route(SIZES_INTRO, request_sizes(profile))
    if not rows:
        return None
    cells = [[r.route, f"{r.requests:,}", f"{r.input_p50:,}", f"{r.input_p95:,}", f"{r.output_p50:,}",
              f"{r.output_p95:,}", f"{r.output_max:,}", growth_text(r)] for r in rows]
    return Section("sizes", "Request sizes", f"<p>{intro}</p>" + table(
        ["Route", "Requests", "Input p50", "Input p95", "Output p50", "Output p95", "Output max",
         "Input growth per call"], cells) + notes_list([SIZES_NOTE]))


def _spread(profile: Profile) -> Section | None:
    intro, rows = per_route(SPREAD_INTRO, cost_spread(profile))
    if not rows:
        return None
    return Section("spread", "Cost per request", f"<p>{intro}</p>"
                   + table(SPREAD_HEADERS, spread_rows(rows)) + notes_list([SPREAD_NOTE]))


def _costly(profile: Profile) -> Section | None:
    rows = costliest_requests(profile)
    if not rows:
        return None
    return Section("costliest", "Costliest requests",
                   f"<p>{_e(COSTLY_INTRO)}</p>{table(COSTLY_HEADERS, costly_rows(rows), frozenset({1, 2, 3, 4, 8}))}")


def _notes(profile: Profile, today: date | None) -> Section:
    prices = profile.price_table
    notes = [f"Prices: list prices checked {prices.verified_on.isoformat()} ({', '.join(prices.sources)}). "
             "Negotiated discounts and credits are not applied."]
    stale = stale_price_note(prices, today)
    if stale:
        notes.append(stale)
    for model, requests in sorted(profile.unpriced.items()):
        noun = "request" if requests == 1 else "requests"
        notes.append(f"Not priced: {model} ({requests:,} {noun}) has no price entry; add it with --pricing. "
                     "Its spend is missing from every total above.")
    return Section("notes", "Notes", notes_list([*notes, *profile.notes]))


def render_html(profile: Profile, findings: list[Finding], title: str = "LLM cost profile", *,
                notice: str | None = None, home: tuple[str, str] | None = None,
                web_fonts: bool = False, description: str | None = None,
                canonical: str | None = None, margins: MarginSummary | None = None,
                groups: dict[str, dict[str, Stats]] | None = None, today: date | None = None) -> str:
    """notice, home, web_fonts, description and canonical: see html_page.page. today: the date to judge the
    age of the price table by, for a page that must come out the same whenever it is built."""
    total = profile.total.cost.total
    spend = spend_by_part(profile.priced)
    root = flame(spend)
    sections = [
        _opportunities(profile, findings, root, spend),
        _daily(profile),
        _components(profile, spend),
        _breakdown("models", "Spend by model", "Model", profile.by_model, total),
        _breakdown("routes", "Spend by route, workspace or project", "Route", profile.by_route, total,
                   short="Spend by route"),
        *_labels(groups, total),
        _customers(profile),
        _margins(margins),
        _tasks(profile),
        _sizes(profile),
        _spread(profile),
        _costly(profile),
        _notes(profile, today),
    ]
    graph = draw(root, "Flame graph of all spend, by route, model and token type")
    return page(title, _period_text(profile), _summary(profile), graph, sections, FOOTER, notice=notice, home=home,
                web_fonts=web_fonts, description=description, canonical=canonical)
