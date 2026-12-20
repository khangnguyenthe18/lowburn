"""Render a before/after comparison as one self-contained HTML page: a savings statement to hand
to a client, with the verdict, its 95% interval, why spend changed, and the route and model detail.
Uses the report page's styles, so both read as one product."""

from __future__ import annotations

import math

from .compare import NO_CHANGE, PER_TASK, QUALITY_DROPPED, SAVED, Comparison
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
from .html_report import CSS, FONT_LINK, _bar_path, _e, _short, _table
from .report import _pct, _period_text, _usd

VOLUME_COLOR, UNIT_COLOR = "#154bce", "#0a070a"
EXTRA_CSS = """
.verdict { font: 700 1.35rem/1.3 var(--display); margin: 1rem 0 0.5rem; max-width: 60ch; }
.verdict.saved { color: var(--blue); }
.key.volume { background: #154bce; }
.key.unit { background: #0a070a; }
"""


def _ticks(lo: float, hi: float) -> list[float]:
    """Round percentages across [lo, hi], at most eight of them."""
    step = next((s for s in (0.05, 0.1, 0.2, 0.25, 0.5, 1.0) if (hi - lo) / s <= 8), 2.0)
    first = math.ceil(lo / step)
    return [i * step for i in range(first, math.floor(hi / step) + 1)]


def _interval_chart(change: float, low: float | None, high: float | None) -> str:
    """The change on an axis that always shows zero, with its 95% interval as a band around it."""
    lo = min(0.0, change, low if low is not None else change)
    hi = max(0.0, change, high if high is not None else change)
    margin = max((hi - lo) * 0.18, 0.05)
    lo, hi = lo - margin, hi + margin
    width, pad, axis_y, band_y = 760, 24, 64, 34
    halo = 'paint-order="stroke" stroke="#fdfbfd" stroke-width="5" stroke-linejoin="round"'

    def x(value: float) -> float:
        return pad + (value - lo) / (hi - lo) * (width - 2 * pad)

    ticks = [f'<line x1="{x(v):.1f}" y1="{axis_y}" x2="{x(v):.1f}" y2="{axis_y + 5}" stroke="#555255"/>'
             f'<text x="{x(v):.1f}" y="{axis_y + 20}" text-anchor="middle" font-size="13" class="muted">'
             f'{_e(f"{v:+.0%}" if abs(v) > 1e-9 else "0")}</text>' for v in _ticks(lo, hi)]
    marks = []
    if low is not None and high is not None:
        marks.append(f'<rect x="{x(low):.1f}" y="{band_y - 4}" width="{max(2.0, x(high) - x(low)):.1f}" height="8" '
                     f'rx="4" fill="#c3cff1"><title>{_e(f"95% interval {_signed(low)} to {_signed(high)}")}</title></rect>'
                     f'<text x="{x(low) - 8:.1f}" y="{band_y + 5}" text-anchor="end" font-size="13" {halo}>'
                     f'{_e(_signed(low))}</text>'
                     f'<text x="{x(high) + 8:.1f}" y="{band_y + 5}" font-size="13" {halo}>{_e(_signed(high))}</text>')
    marks.append(f'<circle cx="{x(change):.1f}" cy="{band_y}" r="7" fill="#154bce" stroke="#fdfbfd" stroke-width="2">'
                 f'<title>{_e(f"Change {_signed(change)}")}</title></circle>'
                 f'<text x="{x(change):.1f}" y="{band_y - 14}" text-anchor="middle" font-size="15" font-weight="600" '
                 f'{halo}>{_e(_signed(change))}</text>')
    label = (f"Change {_signed(change)}" + (f", 95% interval {_signed(low)} to {_signed(high)}" if low is not None else ""))
    return (f'<figure class="chart"><svg viewBox="0 0 {width} {axis_y + 28}" role="img" aria-label="{_e(label)}">'
            f'<line x1="{pad}" y1="{axis_y}" x2="{width - pad}" y2="{axis_y}" stroke="#555255"/>'
            f'<line x1="{x(0):.1f}" y1="8" x2="{x(0):.1f}" y2="{axis_y}" stroke="#555255" stroke-dasharray="3 3"/>'
            f'{"".join(ticks)}{"".join(marks)}</svg></figure>')


def _driver_chart(sc: SpendChange) -> str:
    """Two bars per route on a shared zero line: the change from volume and from cost per request."""
    routes = [r for r in sc.routes[:TOP_DRIVERS] if r.volume or r.unit]
    if not routes:
        return ""
    width, name_w, value_w, bar_h, gap, row_h = 760, 180, 90, 12, 4, 44
    top = max(max(abs(r.volume), abs(r.unit)) for r in routes) or 1.0
    has_negative = any(r.volume < 0 or r.unit < 0 for r in routes)
    plot = width - name_w - 2 * value_w
    zero = name_w + value_w + (plot / 2 if has_negative else 0)
    scale = (plot / 2 if has_negative else plot) / top
    marks = []
    for index, r in enumerate(routes):
        y = index * row_h + 6
        marks.append(f'<text x="{name_w - 12}" y="{y + bar_h + 6}" text-anchor="end" font-size="14">{_e(_short(r.route))}</text>')
        for offset, value, color, what in ((0, r.volume, VOLUME_COLOR, "volume"),
                                           (bar_h + gap, r.unit, UNIT_COLOR, "cost per request")):
            if not value:
                continue
            length = max(2.0, abs(value) * scale)
            by = y + offset
            # Negative bars are drawn as positive ones and mirrored about the zero line.
            mirror = f' transform="translate({2 * zero:.1f},0) scale(-1,1)"' if value < 0 else ""
            label_x, anchor = (zero + length + 6, "start") if value > 0 else (zero - length - 6, "end")
            marks.append(f'<g><title>{_e(f"{r.route}: {signed_usd(value)} {sc.basis} from {what}")}</title>'
                         f'<path d="{_bar_path(zero, by, length, bar_h)}" fill="{color}"{mirror}/>'
                         f'<text x="{label_x:.1f}" y="{by + bar_h - 1}" text-anchor="{anchor}" font-size="12">'
                         f'{_e(signed_usd(value))}</text>'
                         f'<rect x="0" y="{by - 1}" width="{width}" height="{bar_h + 2}" fill="transparent"/></g>')
    height = len(routes) * row_h
    legend = ('<p class="legend"><span><span class="key volume"></span>From volume (more or fewer requests)</span>'
              '<span><span class="key unit"></span>From cost per request</span></p>')
    return (f'<figure class="chart">{legend}<svg viewBox="0 0 {width} {height}" role="img" '
            f'aria-label="Change in spend by route, from volume and from cost per request">'
            f'<line x1="{zero:.1f}" y1="0" x2="{zero:.1f}" y2="{height}" stroke="#555255"/>'
            f'{"".join(marks)}</svg></figure>')


def _figures(c: Comparison) -> str:
    q = c.quality
    items = [("lead", "Change in " + ("cost per completed task" if c.metric == PER_TASK else "cost per request"),
              _signed(c.change)),
             ("", "Before", f"{_usd(c.before.value)}"), ("", "After", f"{_usd(c.after.value)}")]
    if q.before is not None and q.after is not None:
        items.append(("", f"Task success (before: {_pct(q.before)})", _pct(q.after)))
    if c.monthly_savings is not None and q.status != QUALITY_DROPPED:
        label = "Saved per 30 days" if c.monthly_savings >= 0 else "Extra cost per 30 days"
        items.append(("", label, _usd(abs(c.monthly_savings))))
    cells = "".join(f'<div class="{cls}"><dt>{_e(label)}</dt><dd>{_e(value)}</dd></div>' for cls, label, value in items)
    return f'<dl class="figures">{cells}</dl>'


def _result(c: Comparison) -> str:
    saved = c.verdict == SAVED and c.quality.status != QUALITY_DROPPED
    chart = _interval_chart(c.change, c.low, c.high) if c.change is not None else ""
    detail = (f"Measured on {METRIC_TEXT[c.metric]}. Before: {_usd(c.before.value)} over {_units(c, c.before)}. "
              f"After: {_usd(c.after.value)} over {_units(c, c.after)}.")
    if c.verdict == NO_CHANGE:
        detail += " The interval includes zero, so the data cannot tell this change from noise."
    return (f"<section><h2>Result</h2>{_figures(c)}"
            f'<p class="verdict{" saved" if saved else ""}">{_e(_verdict_text(c))}</p>{chart}<p>{_e(detail)}</p></section>')


def _drivers(sc: SpendChange | None) -> str:
    if sc is None or not sc.routes:
        return ""
    head = [f"Requests {sc.basis}" if h == "Requests" else h for h in DRIVER_HEADERS]
    return (f"<section><h2>What changed spend</h2><p>{_e(spend_change_summary(sc))}</p>{_driver_chart(sc)}"
            f'{_table(head, driver_rows(sc), frozenset({5, 6}))}<ul class="notes"><li>{_e(DRIVER_METHOD)}</li></ul></section>')


def _routes(c: Comparison) -> str:
    if not c.by_route:
        return ""
    noun = "cost per completed task" if c.metric == PER_TASK else "cost per request"
    rows = [[r.name, _usd(r.before.value), _usd(r.after.value), _signed(r.change), _pct(r.before_share),
             _pct(r.after_share)] for r in c.by_route]
    return (f"<section><h2>By route</h2><p>The {noun} of each route present in both periods.</p>"
            f"{_table(['Route', 'Before', 'After', 'Change', 'Share of spend before', 'Share after'], rows)}</section>")


def _models(c: Comparison) -> str:
    rows = [[model, _pct(before), _pct(after)] for model, before, after in c.model_share]
    return f"<section><h2>Model mix</h2><p>Share of spend.</p>{_table(['Model', 'Before', 'After'], rows)}</section>"


def render_compare_html(c: Comparison, title: str = "Savings statement", *, notice: str | None = None,
                        home: tuple[str, str] | None = None, web_fonts: bool = False,
                        description: str | None = None, canonical: str | None = None) -> str:
    """notice, home, web_fonts, description and canonical work as in html_report.render_html."""
    head_extra = FONT_LINK if web_fonts else ""
    if description:
        head_extra += f'<meta name="description" content="{_e(description)}">'
    if canonical:
        head_extra += f'<link rel="canonical" href="{_e(canonical)}">'
    home_link = f'<a class="home" href="{_e(home[0])}">{_e(home[1])}</a>' if home else ""
    notice_box = f'<p class="notice">{_e(notice)}</p>' if notice else ""
    periods = f"Before: {_period_text(c.before_profile)}. After: {_period_text(c.after_profile)}."
    notes = "".join(f"<li>{_e(note)}</li>" for note in c.notes)
    body = [
        f'<header>{home_link}<h1>{_e(title)}</h1><p class="meta">{_e(periods)}</p>{notice_box}</header>',
        _result(c),
        _drivers(spend_change(c.before_profile, c.after_profile)),
        _routes(c),
        _models(c),
        f'<section><h2>Notes</h2><ul class="notes">{notes}</ul></section>',
    ]
    return (
        "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        f"<title>{_e(title)}</title>{head_extra}<style>{CSS}{EXTRA_CSS}</style></head>"
        f"<body><main class=\"page\">{''.join(body)}"
        "<footer>Made with cost-profiler. Both periods are priced at the same list prices from the token counts "
        "in the input.</footer></main></body></html>\n"
    )
