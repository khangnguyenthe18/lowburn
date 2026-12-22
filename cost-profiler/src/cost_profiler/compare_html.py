"""Render a before/after comparison as one self-contained HTML page: a savings statement to hand to a client
(see html_page.py). The cover carries the verdict and what one completed task pays for now, at the scale of
what it paid before: money no longer spent is the empty part of the graph, and a bracket spans money added."""

from __future__ import annotations

import math

from .analyze import Profile
from .compare import COST_UP, NO_CHANGE, PER_TASK, QUALITY_DROPPED, SAVED, Comparison
from .compare_report import (
    DRIVER_HEADERS,
    DRIVER_METHOD,
    METRIC_TEXT,
    TOP_DRIVERS,
    _signed,
    _units,
    _verdict_text,
    driver_rows,
    signed_usd,
    spend_change_summary,
)
from .drivers import SpendChange, spend_change
from .flame import Frame, flame, spend_by_part
from .flame_html import draw
from .html_page import Section, _e, figures, minus, notes_list, page, table
from .report import _pct, _period_text, _usd

FOOTER = ("Made with cost-profiler. Both periods are priced at the same list prices from the token counts "
          "in the input.")
TICK_EDGE = 0.05     # axis labels closer than this to either end would stick out of a phone's screen
MOVE_WIDTH = 30      # percent of the drawing the longest bar takes on each side of zero, leaving room for its label


def _unit(c: Comparison) -> str:
    return "completed task" if c.metric == PER_TASK else "request"


def _ticks(lo: float, hi: float) -> list[float]:
    """Round percentages across [lo, hi], at most eight of them."""
    step = next((s for s in (0.05, 0.1, 0.2, 0.25, 0.5, 1.0) if (hi - lo) / s <= 8), 2.0)
    first = math.ceil(lo / step)
    return [i * step for i in range(first, math.floor(hi / step) + 1)]


def render_interval(change: float, low: float | None, high: float | None) -> str:
    """The change on an axis that always shows zero, with its 95% interval as a band around it."""
    lo = min(0.0, change, low if low is not None else change)
    hi = max(0.0, change, high if high is not None else change)
    margin = max((hi - lo) * 0.22, 0.06)      # room for the labels at the band's ends
    lo, hi = lo - margin, hi + margin

    def at(value: float) -> str:
        return f"{100 * (value - lo) / (hi - lo):.2f}%"

    ticks = "".join(f'<span class="tick" style="left:{at(v)}">{_e(minus(f"{v:+.0%}") if abs(v) > 1e-9 else "0")}</span>'
                    for v in _ticks(lo, hi) if TICK_EDGE <= (v - lo) / (hi - lo) <= 1 - TICK_EDGE)
    label, band = f"Change {_signed(change)}", ""
    if low is not None and high is not None:
        label += f", 95% interval {_signed(low)} to {_signed(high)}"
        band = (f'<span class="band" style="left:{at(low)};width:{100 * (high - low) / (hi - lo):.2f}%"></span>'
                f'<span class="end low" style="left:{at(low)}">{_e(minus(_signed(low)))}</span>'
                f'<span class="end" style="left:{at(high)}">{_e(minus(_signed(high)))}</span>')
    return (f'<figure class="interval" role="img" aria-label="{_e(label)}"><span class="axis"></span>'
            f'<span class="zero" style="left:{at(0.0)}"></span>{band}'
            f'<span class="point" style="left:{at(change)}"></span>'
            f'<span class="is" style="left:{at(change)}">{_e(minus(_signed(change)))}</span>{ticks}</figure>')


def _move(route: str, value: float, scale: float, zero: float, kind: str, what: str, basis: str) -> str:
    """One bar from the zero line: to the left when spend fell."""
    if not value:
        return ""
    length = abs(value) * scale
    left, label = (zero - length, zero - length) if value < 0 else (zero, zero + length)
    side = ' class="left"' if value < 0 else ""
    return (f'<div class="move {kind}" title="{_e(f"{route}: {signed_usd(value)} {basis} from {what}")}">'
            f'<i style="left:{left:.2f}%;width:{length:.2f}%"></i>'
            f'<span{side} style="left:{label:.2f}%">{_e(minus(signed_usd(value)))}</span></div>')


def _driver_chart(sc: SpendChange) -> str:
    """Two bars per route on a shared zero line: the change from volume and from cost per request."""
    routes = [r for r in sc.routes[:TOP_DRIVERS] if r.volume or r.unit]
    if not routes:
        return ""
    fell = any(r.volume < 0 or r.unit < 0 for r in routes)
    zero = 50.0 if fell else 0.0
    scale = (MOVE_WIDTH if fell else 2 * MOVE_WIDTH) / max(max(abs(r.volume), abs(r.unit)) for r in routes)
    rows = "".join(f'<li><span class="name">{_e(r.route)}</span><div>'
                   f'{_move(r.route, r.volume, scale, zero, "volume", "volume", sc.basis)}'
                   f'{_move(r.route, r.unit, scale, zero, "unit", "cost per request", sc.basis)}</div></li>' for r in routes)
    return ('<figure aria-label="Change in spend by route, from volume and from cost per request" style="margin:0">'
            '<div class="legend"><span><span class="key"></span>From volume (more or fewer requests)</span>'
            '<span><span class="key ink"></span>From cost per request</span></div>'
            f'<ul class="moves" style="--zero:{zero:g}%">{rows}</ul></figure>')


def _summary(c: Comparison) -> str:
    q = c.quality
    saved = c.verdict == SAVED and q.status != QUALITY_DROPPED
    items = [("Change in cost per " + _unit(c), _signed(c.change)),
             ("Before", _usd(c.before.value)), ("After", _usd(c.after.value))]
    if q.before is not None and q.after is not None:
        items.append((f"Task success (before: {_pct(q.before)})", _pct(q.after)))
    if c.monthly_savings is not None and q.status != QUALITY_DROPPED:
        label = "Saved per 30 days" if c.monthly_savings >= 0 else "Extra cost per 30 days"
        items.append((label, _usd(abs(c.monthly_savings))))
    return f'<p class="verdict{" saved" if saved else ""}">{_e(_verdict_text(c))}</p>{figures(items)}'


def _graph(c: Comparison, profile: Profile, value: float | None) -> Frame | None:
    """What one completed task (or request) paid for: the spend the metric counts, scaled to it."""
    items = [p for p in profile.priced if p.record.task_id is not None] if c.metric == PER_TASK else profile.priced
    root = flame(spend_by_part(items), f"One {_unit(c)}")
    return root.scaled(value / root.cost) if value and root.cost > 0 else None


def _difference(c: Comparison) -> str | None:
    """What the graph says about the money that went, or the money that was added."""
    if c.change is None or abs(c.change) < 0.005:      # it would say 0%
        return None
    if c.change < 0 and c.quality.status == QUALITY_DROPPED:
        return "Cheaper, but fewer tasks were completed."
    size = f"{abs(c.change):.0%}"
    if c.verdict in (SAVED, COST_UP):
        return f"{size} {'less' if c.change < 0 else 'more'} per {_unit(c)}."
    return f"{size} {'lower' if c.change < 0 else 'higher'} per {_unit(c)}, within the noise."


def _result(c: Comparison) -> Section:
    chart = render_interval(c.change, c.low, c.high) if c.change is not None else ""
    detail = (f"Measured on {METRIC_TEXT[c.metric]}. Before: {_usd(c.before.value)} over {_units(c, c.before)}. "
              f"After: {_usd(c.after.value)} over {_units(c, c.after)}.")
    if c.verdict == NO_CHANGE:
        detail += " The interval includes zero, so the data cannot tell this change from noise."
    return Section("result", "Result", f"{chart}<p>{_e(detail)}</p>")


def _paid_for(c: Comparison, before: Frame | None, after: Frame | None) -> Section | None:
    if before is None or after is None:
        return None
    widest = max(before.cost, after.cost)
    graphs = "".join(f"<h3>{when}: {_e(_usd(root.cost))}</h3>"
                     + draw(root, f"{when}: cost of one {_unit(c)}, by route, model and token type", before=widest, on_paper=True)
                     for when, root in (("Before", before), ("After", after)))
    return Section("paid-for", f"What one {_unit(c)} pays for", f"<p>Both at the same scale: width is money.</p>{graphs}",
                   "What it pays for")


def _drivers(sc: SpendChange | None) -> Section | None:
    if sc is None or not sc.routes:
        return None
    head = [f"Requests {sc.basis}" if h == "Requests" else h for h in DRIVER_HEADERS]
    rows = [[cell.replace(" -> ", " to ") for cell in row] for row in driver_rows(sc)]
    return Section("drivers", "What changed spend", f"<p>{_e(spend_change_summary(sc))}</p>{_driver_chart(sc)}"
                   + table(head, rows, prose=frozenset({5, 6})) + notes_list([DRIVER_METHOD]))


def _routes(c: Comparison) -> Section | None:
    if not c.by_route:
        return None
    rows = [[r.name, _usd(r.before.value), _usd(r.after.value), _signed(r.change), _pct(r.before_share),
             _pct(r.after_share)] for r in c.by_route]
    return Section("routes", "By route", f"<p>The cost per {_unit(c)} of each route present in both periods.</p>"
                   + table(["Route", "Before", "After", "Change", "Share of spend before", "Share after"], rows))


def _models(c: Comparison) -> Section:
    rows = [[model, _pct(before), _pct(after)] for model, before, after in c.model_share]
    return Section("models", "Model mix", "<p>Share of spend.</p>" + table(["Model", "Before", "After"], rows))


def render_compare_html(c: Comparison, title: str = "Savings statement", *, notice: str | None = None,
                        home: tuple[str, str] | None = None, web_fonts: bool = False,
                        description: str | None = None, canonical: str | None = None) -> str:
    """notice, home, web_fonts, description and canonical: see html_page.page."""
    before, after = _graph(c, c.before_profile, c.before.value), _graph(c, c.after_profile, c.after.value)
    cover = (draw(after, f"What one {_unit(c)} costs now, against what it cost before",
                  before=before.cost if before else None, difference=_difference(c)) if after else "")
    periods = f"Before: {_period_text(c.before_profile)}. After: {_period_text(c.after_profile)}."
    sections = [_result(c), _paid_for(c, before, after), _drivers(spend_change(c.before_profile, c.after_profile)),
                _routes(c), _models(c), Section("notes", "Notes", notes_list(c.notes))]
    return page(title, periods, _summary(c), cover, sections, FOOTER, notice=notice, home=home, web_fonts=web_fonts,
                description=description, canonical=canonical)
