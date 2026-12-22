"""The page every HTML output shares: a dark cover with the flame graph, whose base is the white page
below it, then the sections with a list of them at the side.

One self-contained file: inline CSS, no scripts, no requests to other hosts unless web_fonts is set, so it
can be emailed, opened offline or printed. Every piece of input text goes through _e.

Colors are Lowburn's three, ink #0A070A, paper #FDFBFD and blue #154BCE, with two lighter steps of the blue
for the lower frames of a flame graph. Corners are square and nothing floats: a frame's width is money, and
nothing else on the page should look like a frame.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from html import escape
from typing import Any

FONT_LINK = ('<link rel="stylesheet" href="https://fonts.googleapis.com/css2?'
             'family=Archivo:wdth,wght@62..125,100..900&amp;display=swap">')

# Lowburn's mark: a flame graph of four frames, which is also an L and a cost going down the stairs. The base
# takes the text color, so it works on ink and on paper. The site's build and favicon use the same shape.
MARK = ('<svg class="mark" viewBox="0 0 24 23" aria-hidden="true"><path d="M0 18h24v5H0z" fill="currentColor"/>'
        '<path d="M0 12h16v5H0z" fill="#a9cfff"/><path d="M0 6h10v5H0z" fill="#4c8df6"/>'
        '<path d="M0 0h5v5H0z" fill="#154bce"/></svg>')

# These two blocks are also part of the site's stylesheet (site-src/build.py), which draws the same graphs.
FLAME_CSS = """
.flame { margin: clamp(1.8rem, 4vw, 2.8rem) 0 0; }
.stack { display: flex; align-items: flex-end; }
.stack ol { list-style: none; margin: 0; padding: 0; display: flex; align-items: flex-end; }
.stack > ol { flex: none; }
.stack li { display: flex; flex-direction: column-reverse; flex: none; }
.f { display: flex; justify-content: space-between; align-items: center; gap: 0.4rem; height: 2.5rem;
     margin: 0 2px 2px 0; overflow: hidden; white-space: nowrap; font-size: 0.85rem; font-stretch: 84%;
     font-weight: 600; container-type: inline-size; }
.f b { font-weight: inherit; padding-left: 0.6rem; min-width: 0; overflow: hidden; text-overflow: ellipsis; }
.f i { font-style: normal; font-variant-numeric: tabular-nums; padding-right: 0.6rem; }
.total > .f { background: var(--paper); color: var(--ink); height: 3.4rem; margin: 0; font-size: 1.1rem;
              font-stretch: 100%; font-weight: 700; }
.total > .f b { padding-left: 1rem; white-space: normal; line-height: 1.1; } .total > .f i { padding-right: 1rem; }
.route > .f { background: var(--blue-3); color: var(--ink); }
.model > .f { background: var(--blue-2); color: var(--ink); }
.part > .f { background: var(--blue); color: var(--paper); }
@container (max-width: 6.2rem) { .f i { display: none; } }
@container (max-width: 3rem) { .f b { visibility: hidden; } }
.cut { flex: 1; align-self: stretch; min-width: 0; display: flex; align-items: flex-end; overflow: hidden;
       container-type: inline-size;
       background: repeating-linear-gradient(135deg, #6d696d 0 1px, transparent 1px 10px); }
.cut p { background: var(--ink); width: 100%; margin: 0; padding: 0.9rem 0 1rem 1.2rem; font-weight: 700;
         font-stretch: 110%; font-size: clamp(1rem, 2vw, 1.5rem); line-height: 1.18; letter-spacing: -0.015em; }
@container (max-width: 9rem) { .cut p { visibility: hidden; } }
.grew { margin: 0; max-width: none; text-align: right; font-weight: 700; font-stretch: 110%; line-height: 1.18;
        font-size: clamp(1rem, 2vw, 1.5rem); letter-spacing: -0.015em; }
.grew i { display: block; min-width: 6px; height: 0.6rem; margin: 0.5rem 0 0.35rem auto; border: solid;
          border-width: 2px 2px 0; }
.on-paper { margin: 0.5rem 0 1.4rem; }
.on-paper .total > .f { background: var(--ink); color: var(--paper); }
.on-paper .cut { background: repeating-linear-gradient(135deg, #a5a1a5 0 1px, transparent 1px 10px); }
.on-paper .total > .f, .on-paper .f { height: 2.3rem; font-size: 0.85rem; }
.mini { margin: 0.25rem 0 0.5rem; }
.mini ol { list-style: none; margin: 0; padding: 0; display: flex; align-items: flex-end; }
.mini li { display: flex; flex-direction: column-reverse; flex: none; }
.mini i { display: block; height: 0.6rem; margin: 0 1px 1px 0; background: var(--dim); }
.mini .on > i { background: var(--blue); }
.mini .total > i { height: 3px; margin: 0; background: var(--ink); }
"""

INTERVAL_CSS = """
.interval { position: relative; height: 6.4rem; margin: 2.6rem 0 1.6rem; }
.interval > * { position: absolute; }
.interval .axis { left: 0; right: 0; bottom: 1.8rem; border-top: 1px solid var(--ink-2); }
.interval .zero { top: 0; bottom: 1.8rem; border-left: 2px solid var(--ink); }
.interval .band { top: 1.75rem; height: 1rem; background: var(--blue-3); min-width: 2px; }
.interval .point { top: 1.35rem; height: 1.8rem; width: 6px; margin-left: -3px; background: var(--blue); }
.interval .is { top: -0.35rem; transform: translateX(-50%); font-weight: 750; font-size: 1.2rem; background: var(--paper);
                padding: 0 0.25rem; }
.interval .end { top: 1.6rem; font-size: 0.9rem; padding: 0 0.5rem; } .interval .low { transform: translateX(-100%); }
.interval .tick { bottom: 0; transform: translateX(-50%); font-size: 0.85rem; color: var(--ink-2); }
"""

CSS = """
:root {
  --ink: #0a070a; --paper: #fdfbfd; --blue: #154bce; --blue-2: #4c8df6; --blue-3: #a9cfff;
  --ink-2: #565256; --rule: #dddadd; --dim: #d5d2d5; --on-ink-2: #c6c2c6;
  --face: Archivo, "Segoe UI", "Helvetica Neue", Arial, sans-serif;
  color-scheme: light; accent-color: var(--blue);
}
* { box-sizing: border-box; }
html { scroll-padding-top: 1.5rem; -webkit-text-size-adjust: 100%; }
body { margin: 0; background: var(--paper); color: var(--ink); font: 400 1rem/1.55 var(--face); }
::selection { background: var(--blue); color: var(--paper); }
:focus-visible { outline: 3px solid var(--blue-2); outline-offset: 3px; }
.wrap { max-width: 78rem; margin: 0 auto; padding: 0 clamp(1rem, 3.4vw, 2.5rem); overflow-wrap: break-word; }
h1, h2, h3 { margin: 0; text-wrap: balance; }
h1 { font-weight: 800; font-stretch: 125%; font-size: clamp(1.9rem, 4.4vw, 3.4rem); line-height: 1.02;
     letter-spacing: -0.035em; max-width: 24ch; }
h2 { font-weight: 750; font-stretch: 116%; font-size: 1.55rem; line-height: 1.15; letter-spacing: -0.02em;
     margin-bottom: 0.9rem; }
h3 { font-weight: 700; font-size: 1.1rem; line-height: 1.3; margin: 2rem 0 0.5rem; }
p { margin: 0 0 0.8rem; max-width: 70ch; text-wrap: pretty; }
a { color: var(--blue); text-underline-offset: 0.2em; }
.vh { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }

.cover { background: var(--ink); color: var(--paper); padding-top: 1.4rem; }
.home { display: inline-flex; align-items: center; gap: 0.6rem; color: inherit; text-decoration: none;
        font-weight: 800; font-stretch: 125%; font-size: 1.15rem; letter-spacing: -0.02em; margin-bottom: 2.4rem; }
.mark { width: 1.35rem; height: auto; flex: none; }
.cover:not(:has(.home)) { padding-top: clamp(2rem, 5vw, 3.2rem); }
.meta { color: var(--on-ink-2); margin: 0.8rem 0 0; }
.notice { border: 1px solid #6d696d; padding: 0.7rem 0.9rem; margin: 1.2rem 0 0; font-size: 0.95rem; }
.verdict { font-weight: 700; font-stretch: 108%; font-size: 1.35rem; line-height: 1.25; margin: 1.6rem 0 0; }
.figures { display: flex; flex-wrap: wrap; align-items: flex-end; gap: 1.2rem 2.75rem; margin: 1.8rem 0 0; }
.figures div { display: flex; flex-direction: column-reverse; }
.figures dt { color: var(--on-ink-2); font-size: 0.92rem; }
.figures dd { margin: 0; font-weight: 700; font-stretch: 108%; font-size: 1.6rem; line-height: 1.15;
              letter-spacing: -0.02em; font-variant-numeric: tabular-nums; }
.figures .lead dd { font-weight: 800; font-stretch: 120%; font-size: clamp(2.2rem, 5vw, 3.2rem); line-height: 1; }
.cover .aside { color: var(--on-ink-2); margin: 1.2rem 0 0; font-size: 0.95rem; }
""" + FLAME_CSS + INTERVAL_CSS + """
.sheet { display: grid; gap: 0 4rem; padding-top: 1.2rem; padding-bottom: 2rem; }
.sheet > div { min-width: 0; }
.toc { font-size: 0.95rem; padding: 0.6rem 0 0; }
.toc ol { list-style: none; margin: 0; padding: 0; display: flex; flex-wrap: wrap; gap: 0.2rem 1.2rem; }
.toc a { color: var(--ink-2); text-decoration: none; display: inline-block; padding: 0.2rem 0; }
.toc a:hover { color: var(--blue); text-decoration: underline; }
section { padding: 2.6rem 0 0.6rem; }
@media screen and (min-width: 66rem) {
  .sheet { grid-template-columns: 11rem minmax(0, 1fr); padding-top: 2.6rem; }
  .toc { position: sticky; top: 1.5rem; align-self: start; padding: 0.25rem 0 0; }
  .toc ol { display: block; }
  .sheet section:first-child { padding-top: 0; }
}

.scroll { overflow-x: auto; margin: 0.4rem 0 1rem; }
table { border-collapse: collapse; width: 100%; font-size: 0.92rem; font-variant-numeric: tabular-nums; }
th, td { padding: 0.5rem 0.75rem; border-bottom: 1px solid var(--rule); text-align: right; white-space: nowrap; }
th { font-weight: 600; color: var(--ink-2); border-bottom-color: var(--ink); vertical-align: bottom;
     white-space: normal; line-height: 1.3; text-wrap: balance; }
th:first-child, td:first-child { text-align: left; white-space: normal; overflow-wrap: anywhere; min-width: 9rem;
                                 padding-left: 0; }
th:last-child, td:last-child { padding-right: 0; }
th.text, td.text { text-align: left; }
td.prose { white-space: normal; min-width: 10rem; text-wrap: pretty; }
tbody tr:hover { background: #f3f1f3; }
.bar { min-width: 12rem; width: 32%; }
td.bar { background: linear-gradient(var(--blue), var(--blue)) no-repeat 0.75rem 50% / calc(var(--w) * 0.55) 0.7rem; }
details { margin: 0.6rem 0 1rem; }
summary { cursor: pointer; font-weight: 600; color: var(--blue); }

.opps { list-style: none; padding: 0; margin: 0 0 1rem; }
.opps > li { display: grid; grid-template-columns: 7.5rem minmax(0, 1fr) 15rem; gap: 0.3rem 1.8rem; padding: 1.15rem 0;
           border-top: 1px solid var(--rule); }
.opps h4 { margin: 0 0 0.35rem; font-size: 1.05rem; font-weight: 650; line-height: 1.35; text-wrap: pretty; }
.opps p { margin: 0.3rem 0 0; color: var(--ink-2); font-size: 0.95rem; }
.opps strong { color: var(--ink); font-weight: 600; }
.opp-value { font-weight: 750; font-stretch: 110%; font-size: 1.4rem; line-height: 1.2; letter-spacing: -0.02em; }
.opp-value small { display: block; font-weight: 400; font-stretch: 100%; font-size: 0.85rem; letter-spacing: 0;
                   color: var(--ink-2); }
.spot { font-size: 0.85rem; line-height: 1.4; color: var(--ink-2); }
.days { margin: 1.4rem 0 1.2rem; }
.plot { position: relative; height: 12rem; border-bottom: 1px solid var(--ink); }
.plot svg { position: absolute; inset: 0; width: 100%; height: 100%; }
.day { fill: var(--blue); } .odd .day { fill: var(--ink); }
.plot g:hover .day { fill: var(--blue-2); }
.hit { fill: transparent; }
.median { stroke: var(--ink-2); stroke-dasharray: 4 4; } .trend { stroke: var(--ink); stroke-width: 2; fill: none; }
.plot span { position: absolute; font-size: 0.85rem; line-height: 1; white-space: nowrap; }
.times { transform: translate(-50%, -0.35rem); font-weight: 700; }
.ends { display: flex; justify-content: space-between; margin: 0.4rem 0 0; max-width: none; font-size: 0.85rem;
        color: var(--ink-2); }
.legend { display: flex; flex-wrap: wrap; gap: 0.2rem 1.4rem; margin: 0.6rem 0 0; font-size: 0.9rem; color: var(--ink-2); }
.key { display: inline-block; width: 0.8rem; height: 0.8rem; margin-right: 0.4rem; vertical-align: -0.08rem;
       background: var(--blue); }
.key.ink { background: var(--ink); } .key.line { height: 2px; background: var(--ink); vertical-align: 0.25rem; }
.key.dashes { width: 1.2rem; height: 0; background: none; border-top: 1px dashed var(--ink-2); vertical-align: 0.25rem; }

.moves { list-style: none; margin: 1rem 0 1.2rem; padding: 0; }
.moves li { display: grid; grid-template-columns: 11rem minmax(0, 1fr); gap: 0.2rem 1.2rem; padding: 0.55rem 0;
            border-top: 1px solid var(--rule); }
.moves .name { overflow-wrap: anywhere; }
.move { position: relative; height: 1.35rem; }
.move::before { content: ""; position: absolute; left: var(--zero); top: 0; bottom: 0; border-left: 1px solid var(--ink-2); }
.move i { position: absolute; top: 0.3rem; height: 0.75rem; background: var(--blue); min-width: 2px; }
.move.unit i { background: var(--ink); }
.move span { position: absolute; top: 0; font-size: 0.85rem; padding: 0 0.4rem; white-space: nowrap; }
.move .left { transform: translateX(-100%); }

.notes { padding-left: 1.1rem; max-width: 80ch; }
.notes li { margin-bottom: 0.45rem; color: var(--ink-2); }
footer { border-top: 1px solid var(--rule); padding-top: 1.2rem; padding-bottom: 2.5rem; color: var(--ink-2); font-size: 0.9rem; }
@media (max-width: 52rem) {
  .opps > li { grid-template-columns: minmax(0, 1fr); }
  .opp-value small { display: inline; margin-left: 0.5rem; }
  .spot { max-width: 24rem; margin-top: 0.4rem; }
}
@media (max-width: 40rem) {
  td.prose { min-width: 15rem; }     /* the table scrolls here, so its rows can be low */
  th { white-space: nowrap; }
  .total > .f { height: 3rem; font-size: 1rem; }
  .moves li { grid-template-columns: minmax(0, 1fr); }
  .cut p { padding-left: 0.8rem; }
}
@media print {
  * { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
  @page { margin: 14mm; }
  .wrap { padding: 0; max-width: none; }
  .cover { background: none; color: var(--ink); padding-top: 0; }
  .cover .home, .toc, details:not([open]) { display: none; }
  .meta, .figures dt, .cover .aside { color: var(--ink-2); }
  .total > .f { background: var(--ink); color: var(--paper); }
  .cut p { background: var(--paper); }
  .sheet { display: block; }
  section { padding-top: 1.6rem; }
  .opps > li, tr, figure, .moves li { break-inside: avoid; }
  h2, h3 { break-after: avoid; }
  .scroll { overflow: visible; }
  table { font-size: 0.78rem; }
  th, td { white-space: normal; padding: 0.35rem 0.4rem; }
  th:first-child, td:first-child { min-width: 7.5rem; } td.prose { min-width: 0; }
  .bar { min-width: 6rem; }
}
"""


def _e(value: Any) -> str:
    return escape(str(value), quote=True)


@dataclass(frozen=True)
class Section:
    anchor: str
    heading: str
    body: str
    short: str = ""      # its name in the list of sections, when the heading is long

    def html(self) -> str:
        return f'<section id="{self.anchor}"><h2>{_e(self.heading)}</h2>{self.body}</section>'


def table(head: list[str], rows: list[list[str]], text: frozenset[int] = frozenset(),
          prose: frozenset[int] = frozenset(), bars: list[float] | None = None) -> str:
    """Numbers align right; the first column and the columns in `text` and `prose` hold words and align
    left, and those in `prose` are long enough to wrap. `bars` gives one value per row to draw in the
    second column, against the largest of them."""
    top = max(bars, default=0.0) if bars else 0.0

    def cls(index: int) -> str:
        name = "text prose" if index in prose else "text" if index in text else "bar" if bars and index == 1 else ""
        return f' class="{name}"' if name else ""

    def cell(row: int, index: int, value: str) -> str:
        width = f' style="--w:{100 * max(0.0, bars[row]) / top:.1f}%"' if bars and index == 1 and top > 0 else ""
        return f"<td{cls(index)}{width}>{_e(value)}</td>"

    header = "".join(f'<th scope="col"{cls(i)}>{_e(h)}</th>' for i, h in enumerate(head))
    body = "".join("<tr>" + "".join(cell(r, i, value) for i, value in enumerate(row)) + "</tr>"
                   for r, row in enumerate(rows))
    return f'<div class="scroll"><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>'


def minus(text: str) -> str:
    """A signed number with a real minus sign, which is as wide as the plus."""
    return f"\u2212{text[1:]}" if text[:1] == "-" and text[1:2] else text


def notes_list(notes: Iterable[str]) -> str:
    return f'<ul class="notes">{"".join(f"<li>{_e(note)}</li>" for note in notes)}</ul>'


def figures(items: list[tuple[str, str]]) -> str:
    """The numbers to read first, as (label, value); the first is the largest."""
    cells = "".join(f'<div{" class=" + chr(34) + "lead" + chr(34) if i == 0 else ""}><dt>{_e(label)}</dt>'
                    f"<dd>{_e(minus(value))}</dd></div>" for i, (label, value) in enumerate(items))
    return f'<dl class="figures">{cells}</dl>'


def page(title: str, meta: str, summary: str, graph: str, sections: Iterable[Section | None], footer: str, *,
         notice: str | None = None, home: tuple[str, str] | None = None, web_fonts: bool = False,
         description: str | None = None, canonical: str | None = None) -> str:
    """notice: a line in a box under the title (for example, that the data is synthetic). home: (href,
    text) for a link above the title. web_fonts: load Archivo from Google Fonts. description and
    canonical: the page's meta description and canonical URL, for publishing."""
    shown = [section for section in sections if section is not None]
    head = FONT_LINK if web_fonts else ""
    if description:
        head += f'<meta name="description" content="{_e(description)}">'
    if canonical:
        head += f'<link rel="canonical" href="{_e(canonical)}">'
    home_link = f'<a class="home" href="{_e(home[0])}">{MARK}{_e(home[1])}</a>' if home else ""
    notice_box = f'<p class="notice">{_e(notice)}</p>' if notice else ""
    contents = "".join(f'<li><a href="#{s.anchor}">{_e(s.short or s.heading)}</a></li>' for s in shown)
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{_e(title)}</title>{head}<style>{CSS}</style></head><body><main>"
        f'<div class="cover"><div class="wrap">{home_link}<h1>{_e(title)}</h1><p class="meta">{_e(meta)}</p>{notice_box}'
        f'<h2 class="vh">Summary</h2>{summary}{graph}</div></div>'
        f'<div class="wrap sheet"><nav class="toc" aria-label="Sections"><ol>{contents}</ol></nav>'
        f'<div>{"".join(section.html() for section in shown)}</div></div></main>'
        f'<footer><div class="wrap">{_e(footer)}</div></footer></body></html>\n'
    )
