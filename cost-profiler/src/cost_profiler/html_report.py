"""Render a profile and its findings as one self-contained HTML page.

Inline CSS and SVG, no scripts, no requests to other hosts (unless web_fonts is set), so the
file can be emailed, opened offline or printed to PDF. Every piece of input text (model,
route and customer names, titles) is escaped. Each chart has a table with the same numbers
beside it, and each bar carries a <title> with its exact value for hover.

Colors are Lowburn's three: ink #0A070A, paper #FDFBFD, blue #154BCE, and mixes of them.
"""

from __future__ import annotations

import statistics
from datetime import date, timedelta
from html import escape
from typing import Any

from .analyze import (DaySpend, Profile, Stats, Trend, daily_spend, reported_cost, spend_trend, trend_values,
                      unusual_days)
from .findings import FREE, Finding
from .margins import MarginSummary, customers_text
from .report import (SIZES_NOTE, TOP_CUSTOMERS, TREND_CAVEAT, _monthly, _pct, _period_text, _tokens, _usd,
                     COSTLY_HEADERS, COSTLY_INTRO, SPREAD_HEADERS, SPREAD_NOTE, TASK_ROUTE_HEADERS, costly_rows,
                     growth_text, reported_text, spread_rows,
                     task_route_rows, trend_text)
from .pricing import stale_price_note
from .sizes import costliest_requests, cost_spread, request_sizes

FONT_LINK = ('<link rel="stylesheet" href="https://fonts.googleapis.com/css2?'
             'family=IBM+Plex+Sans+Condensed:wght@600;700&amp;family=IBM+Plex+Sans:wght@400;600&amp;display=swap">')
NAME_CHARS = 30

CSS = """
:root {
  --ink: #0a070a; --paper: #fdfbfd; --blue: #154bce;
  --tint: #f2f0f2; --ink-2: #555255; --rule: #e0dee0; --blue-line: #c3cff1;
  --display: "IBM Plex Sans Condensed", "Arial Narrow", sans-serif;
  --text: "IBM Plex Sans", "Segoe UI", system-ui, sans-serif;
  color-scheme: light;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--paper); color: var(--ink); font: 400 1rem/1.55 var(--text); }
.page { max-width: 62rem; margin: 0 auto; padding: 2.5rem clamp(1rem, 4vw, 2.5rem) 4rem;
         overflow-wrap: break-word; }
h1, h2, h3 { font-family: var(--display); font-weight: 700; line-height: 1.15; margin: 0; }
h1 { font-size: clamp(2rem, 5vw, 2.75rem); }
h2 { font-size: 1.5rem; margin-bottom: 0.75rem; }
h3 { font-size: 1.1rem; margin: 1.75rem 0 0.4rem; }
p { margin: 0 0 0.75rem; max-width: 70ch; }
a { color: var(--blue); }
.meta { color: var(--ink-2); margin-top: 0.5rem; }
.home { display: inline-block; margin-bottom: 1.5rem; font-weight: 600; }
.notice { border-left: 6px solid var(--blue); background: var(--tint); padding: 0.9rem 1.1rem;
          margin: 1.5rem 0 0; max-width: none; }
header { padding-bottom: 1.5rem; border-bottom: 1px solid var(--rule); }
section { padding: 2rem 0; border-bottom: 1px solid var(--rule); }
section:last-of-type { border-bottom: 0; }
.figures { display: grid; grid-template-columns: repeat(auto-fill, minmax(10.5rem, 1fr));
           border-top: 1px solid var(--rule); border-left: 1px solid var(--rule); margin: 0; }
.figures div { padding: 1rem 1.1rem; border-right: 1px solid var(--rule); border-bottom: 1px solid var(--rule); }
.figures dt { color: var(--ink-2); font-size: 0.9rem; }
.figures dd { margin: 0.2rem 0 0; font: 700 1.75rem/1.1 var(--display); }
.figures .lead { border-top: 6px solid var(--blue); }
.figures .lead dd { color: var(--blue); }
.chart { margin: 0.5rem 0 1.25rem; }
.chart svg { width: 100%; height: auto; display: block; }
.chart text { font-family: var(--text); fill: var(--ink); }
.chart .muted { fill: var(--ink-2); }
.legend { color: var(--ink-2); font-size: 0.9rem; display: flex; gap: 1.25rem; flex-wrap: wrap; margin: 0.4rem 0 0; }
.key { display: inline-block; width: 0.8rem; height: 0.8rem; border-radius: 2px; vertical-align: -0.05rem;
       margin-right: 0.35rem; }
.key.line { height: 2px; border-radius: 0; background: #0a070a; vertical-align: 0.2rem; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 0.92rem; font-variant-numeric: tabular-nums; }
th, td { padding: 0.45rem 0.6rem; border-bottom: 1px solid var(--rule); text-align: right; white-space: nowrap; }
th { font-weight: 600; color: var(--ink-2); border-bottom-color: var(--ink); }
th:first-child, td:first-child { text-align: left; white-space: normal; overflow-wrap: anywhere; min-width: 9rem; }
th.text, td.text { text-align: left; }
ol.opps { list-style: none; counter-reset: opp; padding: 0; margin: 0; }
ol.opps li { counter-increment: opp; display: grid; grid-template-columns: 2.25rem 1fr auto; gap: 0.25rem 1rem;
             padding: 1rem 0; border-top: 1px solid var(--rule); }
ol.opps li::before { content: counter(opp); font: 700 1.25rem/1.2 var(--display); color: var(--ink-2); }
.opp-title { font-weight: 600; }
.opp-value { font: 700 1.35rem/1.2 var(--display); text-align: right; }
.opp-value small { display: block; font: 400 0.8rem/1.3 var(--text); color: var(--ink-2); }
.opp-body { grid-column: 2 / 4; color: var(--ink-2); font-size: 0.95rem; }
.opp-body p { margin: 0.25rem 0 0; }
.tag { display: inline-block; font-size: 0.8rem; font-weight: 600; padding: 0.05rem 0.55rem; border-radius: 999px;
       margin-right: 0.5rem; vertical-align: 0.1rem; }
.tag.free { background: var(--blue); color: var(--paper); }
.tag.eval { border: 1px solid var(--ink); color: var(--ink); }
.notes li { margin-bottom: 0.4rem; color: var(--ink-2); }
footer { color: var(--ink-2); font-size: 0.9rem; padding-top: 1.5rem; }
@media screen and (max-width: 36rem) {
  .chart { overflow-x: auto; }
  .chart svg { min-width: 34rem; }
}
@media (max-width: 36rem) {
  ol.opps li { grid-template-columns: 1.75rem 1fr; }
  .opp-value { grid-column: 2; text-align: left; }
  .opp-body { grid-column: 2; }
}
@media print {
  * { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
  @page { margin: 14mm; }
  .page { padding: 0; max-width: none; }
  .home { display: none; }
  section { break-inside: avoid-page; }
  .scroll { overflow: visible; }
}
"""


def _e(value: Any) -> str:
    return escape(str(value), quote=True)


def _short(name: str) -> str:
    return name if len(name) <= NAME_CHARS else name[: NAME_CHARS - 1] + "\u2026"


def _bar_path(x: float, y: float, width: float, height: float, radius: float = 4.0) -> str:
    """A bar anchored at x with only its data end rounded."""
    r = min(radius, width / 2, height / 2)
    right = x + width
    return (f"M{x:.1f},{y:.1f} H{right - r:.1f} A{r:.1f},{r:.1f} 0 0 1 {right:.1f},{y + r:.1f} "
            f"V{y + height - r:.1f} A{r:.1f},{r:.1f} 0 0 1 {right - r:.1f},{y + height:.1f} H{x:.1f} Z")


def _bars(rows: list[tuple[str, float]], total: float, label: str) -> str:
    """Horizontal bars in one hue, longest first, each labelled with its spend and share."""
    rows = [(name, value) for name, value in rows if value > 0]
    if not rows or total <= 0:
        return ""
    width, name_w, value_w, row_h, bar_h = 760, 230, 150, 30, 14
    plot = width - name_w - value_w
    top = max(value for _, value in rows)
    height = row_h * len(rows)
    marks = []
    for index, (name, value) in enumerate(rows):
        y = index * row_h
        bar_w = max(2.0, plot * value / top)
        share = value / total
        tip = f"{name}: {_usd(value)} ({_pct(share)} of spend)"
        marks.append(
            f'<g><title>{_e(tip)}</title>'
            f'<text x="{name_w - 12}" y="{y + row_h / 2 + 5:.1f}" text-anchor="end" font-size="14">{_e(_short(name))}</text>'
            f'<path d="{_bar_path(name_w, y + (row_h - bar_h) / 2, bar_w, bar_h)}" fill="#154bce"/>'
            f'<text x="{name_w + bar_w + 8:.1f}" y="{y + row_h / 2 + 5:.1f}" font-size="14">'
            f'{_e(_usd(value))} <tspan class="muted">{_e(_pct(share))}</tspan></text>'
            f'<rect x="0" y="{y}" width="{width}" height="{row_h}" fill="transparent"/></g>'
        )
    return (f'<figure class="chart"><svg viewBox="0 0 {width} {height}" role="img" aria-label="{_e(label)}">'
            f'<line x1="{name_w}" y1="0" x2="{name_w}" y2="{height}" stroke="#555255" stroke-width="1"/>'
            f'{"".join(marks)}</svg></figure>')


def _daily_chart(daily: dict[date, float], spikes: list[DaySpend], trend: Trend | None = None) -> str:
    if len(daily) < 2:
        return ""
    spike_days = {spike.day: spike for spike in spikes}
    median = statistics.median(daily.values())   # of days with traffic, as the unusual-day multiples
    first, last = min(daily), max(daily)
    daily = {first + timedelta(days=i): daily.get(first + timedelta(days=i), 0.0)
             for i in range((last - first).days + 1)}   # one slot per calendar day, empty ones included
    width, height, left, bottom, top_pad = 760, 200, 8, 26, 26
    plot_w, plot_h = width - 2 * left, height - bottom - top_pad
    slot = plot_w / len(daily)
    bar_w = max(1.0, slot - 2)
    peak = max(daily.values()) or 1
    base = top_pad + plot_h
    marks = []
    for index, (day, cost) in enumerate(daily.items()):
        x = left + index * slot + (slot - bar_w) / 2
        bar_h = max(1.0, plot_h * cost / peak) if cost > 0 else 0
        spike = spike_days.get(day)
        color = "#0a070a" if spike else "#154bce"
        tip = f"{day.isoformat()}: {_usd(cost)}" + (f" ({spike.ratio_to_median:.1f}x the median day)" if spike else "")
        r = min(4.0, bar_w / 2, bar_h / 2)
        path = (f"M{x:.1f},{base:.1f} V{base - bar_h + r:.1f} A{r:.1f},{r:.1f} 0 0 1 {x + r:.1f},{base - bar_h:.1f} "
                f"H{x + bar_w - r:.1f} A{r:.1f},{r:.1f} 0 0 1 {x + bar_w:.1f},{base - bar_h + r:.1f} V{base:.1f} Z")
        mark = f'<g><title>{_e(tip)}</title><path d="{path}" fill="{color}"/>'
        if spike:
            mark += (f'<text x="{x + bar_w / 2:.1f}" y="{base - bar_h - 7:.1f}" text-anchor="middle" '
                     f'font-size="13" font-weight="600">{spike.ratio_to_median:.1f}x</text>')
        mark += (f'<rect x="{left + index * slot:.1f}" y="{top_pad}" width="{slot:.1f}" height="{plot_h}" '
                 f'fill="transparent"/></g>')
        marks.append(mark)
    median_y = base - plot_h * median / peak
    days = list(daily)
    trend_mark = ""
    fitted = trend_values(trend) if trend is not None and trend.direction != "flat" else {}
    if trend is not None and trend.first_day in daily and trend.last_day in daily and fitted:
        def point(day: date) -> str:
            x = left + days.index(day) * slot + slot / 2
            y = base - plot_h * max(0.0, fitted[day]) / peak
            return f"{x:.1f},{y:.1f}"
        trend_mark = (f'<g><title>{_e(f"Trend: {_usd(fitted[trend.first_day])} to {_usd(fitted[trend.last_day])} a day")}</title>'
                      f'<polyline points="{point(trend.first_day)} {point(trend.last_day)}" fill="none" '
                      f'stroke="#0a070a" stroke-width="2"/></g>')
    axis = (f'<line x1="{left}" y1="{base}" x2="{width - left}" y2="{base}" stroke="#555255" stroke-width="1"/>'
            f'<line x1="{left}" y1="{median_y:.1f}" x2="{width - left}" y2="{median_y:.1f}" stroke="#555255" '
            f'stroke-width="1" stroke-dasharray="4 4"/>'
            f'<text x="{width - left}" y="{median_y - 6:.1f}" text-anchor="end" font-size="13" class="muted">'
            f'median day {_e(_usd(median))}</text>'
            f'<text x="{left}" y="{height - 6}" font-size="13" class="muted">{days[0].isoformat()}</text>'
            f'<text x="{width - left}" y="{height - 6}" text-anchor="end" font-size="13" class="muted">'
            f'{days[-1].isoformat()}</text>')
    legend = '<p class="legend"><span><span class="key" style="background:#154bce"></span>Day</span>'
    if spikes:
        legend += '<span><span class="key" style="background:#0a070a"></span>Unusual day, labelled with its multiple of the median day</span>'
    if trend_mark:
        legend += '<span><span class="key line"></span>Trend over whole days</span>'
    legend += "</p>"
    return (f'<figure class="chart"><svg viewBox="0 0 {width} {height}" role="img" '
            f'aria-label="Spend per day, {len(daily)} days">{axis}{"".join(marks)}{trend_mark}</svg>{legend}</figure>')


def _table(head: list[str], rows: list[list[str]], text: frozenset[int] = frozenset()) -> str:
    """Numbers align right; the first column and the columns in `text` hold words and align left."""
    def cls(index: int) -> str:
        return ' class="text"' if index in text else ""
    header = "".join(f"<th scope=\"col\"{cls(i)}>{_e(h)}</th>" for i, h in enumerate(head))
    body = "".join("<tr>" + "".join(f"<td{cls(i)}>{_e(cell)}</td>" for i, cell in enumerate(row)) + "</tr>"
                   for row in rows)
    return f'<div class="scroll"><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>'


def _stats_rows(rows: dict[str, Stats], total: float) -> list[list[str]]:
    return [[name, _usd(s.cost.total), _pct(s.cost.total / total if total else None), f"{s.requests:,}",
             _tokens(s.input_tokens), _pct(s.cache_hit_rate), _tokens(s.output_tokens), _pct(s.output_cost_share)]
            for name, s in rows.items()]


def _breakdown(heading: str, column: str, rows: dict[str, Stats], total: float, intro: str = "") -> str:
    if not rows:
        return ""
    chart = _bars([(name, s.cost.total) for name, s in rows.items()], total, f"Spend by {column.lower()}")
    head = [column, "Spend", "Share", "Requests", "Input", "Cache hit", "Output", "Output $ share"]
    return (f"<section><h2>{_e(heading)}</h2>{intro}{chart}{_table(head, _stats_rows(rows, total))}</section>")


def _figures(profile: Profile) -> str:
    total = profile.total
    monthly = _monthly(profile, total.cost.total)
    items = [("lead", "Spend in period, list price", _usd(total.cost.total)),
             ("", "30-day projection", _usd(monthly) if monthly is not None else "n/a")]
    if profile.tasks and profile.tasks.cost_per_completed_task is not None:
        items.append(("", "Cost per completed task", _usd(profile.tasks.cost_per_completed_task)))
    items += [("", "Requests", f"{total.requests:,}"),
              ("", "Cache hit rate", _pct(total.cache_hit_rate))]
    cells = "".join(f'<div class="{cls}"><dt>{_e(label)}</dt><dd>{_e(value)}</dd></div>' for cls, label, value in items)
    return f'<dl class="figures">{cells}</dl>'


def _reported(profile: Profile) -> str:
    text = reported_text(reported_cost(profile))
    return f"<p>{_e(text)}</p>" if text else ""


def _components(profile: Profile) -> str:
    cost = profile.total.cost
    parts = [("Uncached input", cost.uncached_input), ("Cache writes", cost.cache_write),
             ("Cache reads", cost.cache_read), ("Output", cost.output), ("Web search", cost.web_search)]
    rows = [[label, _usd(value), _pct(value / cost.total if cost.total else None)] for label, value in parts]
    return ("<h2>What the money paid for</h2>"
            + _bars(sorted(parts, key=lambda p: -p[1]), cost.total, "Spend by cost component")
            + _table(["Cost component", "Spend", "Share"], rows))


def _opportunities(profile: Profile, findings: list[Finding]) -> str:
    monthly = profile.monthly_factor
    unit = "per 30 days" if monthly else "in this period"
    intro = ("<p>Free wins first, then changes that need an eval; each group by estimated dollars. "
             "Estimates are ceilings or what-ifs (see the basis under each), to be confirmed from usage "
             "after each change. They can overlap, so they are not added up.</p>")
    if not findings:
        return f"<section><h2>What to change</h2>{intro}<p>No opportunity crossed the thresholds.</p></section>"
    items = []
    for finding in findings:
        value = finding.savings
        if value is not None and monthly:
            value *= monthly
        tag = ('<span class="tag free">Free win</span>' if finding.kind == FREE
               else '<span class="tag eval">Needs an eval</span>')
        shown = f"{_e(_usd(value))}<small>{unit}</small>" if value is not None else "n/a<small>no saving</small>"
        items.append(
            f'<li><div class="opp-title">{tag}{_e(finding.title)}</div><div class="opp-value">{shown}</div>'
            f'<div class="opp-body"><p><strong>Basis:</strong> {_e(finding.basis)}</p>'
            f'<p><strong>Next step:</strong> {_e(finding.action)}</p></div></li>'
        )
    return f'<section><h2>What to change</h2>{intro}<ol class="opps">{"".join(items)}</ol></section>'


def _daily(profile: Profile) -> str:
    daily = daily_spend(profile)
    spikes = unusual_days(profile)
    trend = spend_trend(profile)
    chart = _daily_chart(daily, spikes, trend)
    if not chart:
        return ""
    trend_line = trend_text(profile, trend)
    text = f"<p>{_e(trend_line)} {_e(TREND_CAVEAT)}</p>" if trend_line else ""
    if spikes:
        text += ("<p>Unusual days are over 3 robust deviations above the median day and at least 1.5x it. "
                 "Check whether each was planned traffic.</p>")
    table = ""
    if spikes:
        table = _table(["Day", "Spend", "x median day", "Largest route", "Largest model"],
                       [[s.day.isoformat(), _usd(s.cost), f"{s.ratio_to_median:.1f}x", s.top_route or "-", s.top_model]
                        for s in spikes])
    return f"<section><h2>Spend per day</h2>{text}{chart}{table}</section>"


def _customers(profile: Profile) -> str:
    if not profile.by_customer:
        return ""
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
    return _breakdown("Spend by customer", "Customer", top, total, intro)


def _margins(m: MarginSummary | None) -> str:
    if m is None:
        return ""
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
    table = _table(["Customer", "LLM cost / 30 days", "Revenue / month", "LLM cost share"], rows) if rows else ""
    unpaid = ""
    if m.unpaid:
        unpaid = "<h3>No revenue (none on file, or $0)</h3>" + _table(
            ["Customer", "LLM cost / 30 days"], [[r.customer, _usd(r.monthly_cost)] for r in m.unpaid[:5]])
    notes = "".join(f"<li>{_e(n)}</li>" for n in m.notes)
    return f'<section><h2>Customer margin</h2>{intro}{table}{unpaid}<ul class="notes">{notes}</ul></section>'


def _tasks(profile: Profile) -> str:
    tasks = profile.tasks
    if not tasks:
        return ""
    rows = [["Tasks", f"{tasks.tasks:,}"], ["Succeeded", f"{tasks.succeeded:,}"], ["Failed", f"{tasks.failed:,}"],
            ["Without an outcome", f"{tasks.unknown:,}"], ["Cost per task", _usd(tasks.cost_per_task)],
            ["Cost per completed task", _usd(tasks.cost_per_completed_task)]]
    route_rows = task_route_rows(profile)
    per_route = (f"<h3>Per route</h3><p>A task belongs to the route that carried most of its cost.</p>"
                 f"{_table(TASK_ROUTE_HEADERS, route_rows)}") if route_rows else ""
    return ("<section><h2>Cost per task</h2><p>Cost per completed task is all task spend, failures included, "
            f"divided by the tasks that succeeded.</p>{_table(['Measure', 'Value'], rows)}{per_route}</section>")


def _sizes(profile: Profile) -> str:
    rows = request_sizes(profile)
    if not rows:
        return ""
    cells = [[r.route, f"{r.requests:,}", f"{r.input_p50:,}", f"{r.input_p95:,}", f"{r.output_p50:,}",
              f"{r.output_p95:,}", f"{r.output_max:,}", growth_text(r)] for r in rows]
    table = _table(["Route", "Requests", "Input p50", "Input p95", "Output p50", "Output p95", "Output max",
                    "Input growth per call"], cells)
    return f"<section><h2>Request sizes</h2><p>Tokens per request, per route.</p>{table}<ul class=\"notes\"><li>{_e(SIZES_NOTE)}</li></ul></section>"


def _spread(profile: Profile) -> str:
    rows = cost_spread(profile)
    if not rows:
        return ""
    return (f"<section><h2>Cost per request</h2><p>What one request costs, per route.</p>"
            f"{_table(SPREAD_HEADERS, spread_rows(rows))}<ul class=\"notes\"><li>{_e(SPREAD_NOTE)}</li></ul></section>")


def _costly(profile: Profile) -> str:
    rows = costliest_requests(profile)
    if not rows:
        return ""
    return (f"<section><h2>Costliest requests</h2><p>{_e(COSTLY_INTRO)}</p>"
            f"{_table(COSTLY_HEADERS, costly_rows(rows), frozenset({1, 2, 3, 4, 8}))}</section>")


def _notes(profile: Profile) -> str:
    table = profile.price_table
    notes = [f"Prices: list prices checked {table.verified_on.isoformat()} ({', '.join(table.sources)}). "
             "Negotiated discounts and credits are not applied."]
    stale = stale_price_note(table)
    if stale:
        notes.append(stale)
    for model, requests in sorted(profile.unpriced.items()):
        noun = "request" if requests == 1 else "requests"
        notes.append(f"Not priced: {model} ({requests:,} {noun}) has no price entry; add it with --pricing. "
                     "Its spend is missing from every total above.")
    notes += profile.notes
    items = "".join(f"<li>{_e(note)}</li>" for note in notes)
    return f'<section><h2>Notes</h2><ul class="notes">{items}</ul></section>'


def render_html(profile: Profile, findings: list[Finding], title: str = "LLM cost profile", *,
                notice: str | None = None, home: tuple[str, str] | None = None,
                web_fonts: bool = False, description: str | None = None,
                canonical: str | None = None, margins: MarginSummary | None = None,
                groups: dict[str, dict[str, Stats]] | None = None) -> str:
    """notice: a line shown in a box under the title (for example, that the data is synthetic).
    home: (href, text) for a link above the title. web_fonts: load IBM Plex from Google Fonts.
    description and canonical: the page's meta description and canonical URL, for publishing."""
    total = profile.total.cost.total
    head_extra = FONT_LINK if web_fonts else ""
    if description:
        head_extra += f'<meta name="description" content="{_e(description)}">'
    if canonical:
        head_extra += f'<link rel="canonical" href="{_e(canonical)}">'
    home_link = f'<a class="home" href="{_e(home[0])}">{_e(home[1])}</a>' if home else ""
    notice_box = f'<p class="notice">{_e(notice)}</p>' if notice else ""
    body = [
        f'<header>{home_link}<h1>{_e(title)}</h1><p class="meta">{_e(_period_text(profile))}</p>{notice_box}</header>',
        f"<section><h2>Summary</h2>{_figures(profile)}{_reported(profile)}</section>",
        _opportunities(profile, findings),
        f"<section>{_components(profile)}</section>",
        _daily(profile),
        _breakdown("Spend by model", "Model", profile.by_model, total),
        _breakdown("Spend by route, workspace or project", "Route", profile.by_route, total),
        *[_breakdown(f"Spend by {key}", key[:1].upper() + key[1:], rows, total) for key, rows in (groups or {}).items()],
        _customers(profile),
        _margins(margins),
        _tasks(profile),
        _sizes(profile),
        _spread(profile),
        _costly(profile),
        _notes(profile),
    ]
    return (
        "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        f"<title>{_e(title)}</title>{head_extra}<style>{CSS}</style></head>"
        f"<body><main class=\"page\">{''.join(body)}"
        "<footer>Made with cost-profiler. Totals are at list price from the token counts in the input.</footer>"
        "</main></body></html>\n"
    )
