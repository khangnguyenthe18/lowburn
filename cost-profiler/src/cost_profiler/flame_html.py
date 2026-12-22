"""Draw a flame graph as nested lists whose widths are percentages: it scales to any screen, prints, needs
no script, and a screen reader hears it as the list it is."""

from __future__ import annotations

from .flame import Frame, Where
from .html_page import _e
from .report import _pct, _usd

MIN_SHARE = 0.0015        # of all spend: anything narrower would be under two pixels
MINI_MIN_SHARE = 0.006


def _width(cost: float, whole: float) -> str:
    return f"{100 * cost / whole:.3f}".rstrip("0").rstrip(".")


def _path(frame: Frame) -> str:
    """The frame's place in the graph, for its tooltip: route, model, token type."""
    names = [name for name in (frame.route, frame.model) if name and name != frame.name]
    return ", ".join([*names, frame.name])


def _frame(frame: Frame, parent: float, whole: float) -> str:
    kids = "".join(_frame(child, frame.cost, whole) for child in frame.children if child.cost >= MIN_SHARE * whole)
    tip = f"{_path(frame)}: {_usd(frame.cost)}" + ("" if frame.level == "total" else f" ({_pct(frame.cost / whole)})")
    return (f'<li class="{frame.level}" style="width:{_width(frame.cost, parent)}%"><span class="f" title="{_e(tip)}">'
            f"<b>{_e(frame.name)}</b><i>{_e(_usd(frame.cost))}</i></span>{f'<ol>{kids}</ol>' if kids else ''}</li>")


def draw(root: Frame, label: str, *, before: float | None = None, difference: str | None = None,
         on_paper: bool = False) -> str:
    """The whole graph. before: an earlier cost of the same thing. When it was higher, the graph is drawn at
    its scale, and the width left over is money no longer spent. When it was lower, a bracket spans the
    part of the graph that was added. `difference` is written there."""
    if root.cost <= 0:
        return ""
    whole = max(before or root.cost, root.cost)
    cut = grew = ""
    if difference and whole > root.cost:
        cut = f'<div class="cut"><p>{_e(difference)}</p></div>'
    elif difference and before and before < root.cost:
        grew = f'<p class="grew">{_e(difference)}<i style="width:{_width(root.cost - before, root.cost)}%"></i></p>'
    return (f'<figure class="flame{" on-paper" if on_paper else ""}" aria-label="{_e(label)}">{grew}<div class="stack">'
            f'<ol style="width:{_width(root.cost, whole)}%">{_frame(root, root.cost, root.cost)}</ol>{cut}</div></figure>')


def _mini(frame: Frame, parent: float, whole: float, where: Where) -> str:
    kids = "".join(_mini(child, frame.cost, whole, where) for child in frame.children if child.cost >= MINI_MIN_SHARE * whole)
    on = " on" if frame.level != "total" and frame.lit(where) else ""
    return (f'<li class="{frame.level}{on}" style="width:{_width(frame.cost, parent)}%"><i></i>'
            f"{f'<ol>{kids}</ol>' if kids else ''}</li>")


def spot(root: Frame, where: Where, label: str) -> str:
    """A small copy of the graph with only the frames within `where` lit."""
    return (f'<div class="mini" role="img" aria-label="{_e(label)}"><ol>'
            f"{_mini(root, root.cost, root.cost, where)}</ol></div>")
