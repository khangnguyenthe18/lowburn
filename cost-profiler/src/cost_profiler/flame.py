"""Spend as a flame graph: all spend at the base, on it the routes, on each route its models, and at the
tips what the tokens were. A frame's width is its cost.

flame_html.py draws the tree. folded() writes the spend as folded stacks, the format flame graph tools
read (speedscope, flamegraph.pl).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field, replace

from .analyze import NO_ROUTE
from .pricing import PricedRecord

PART_NAMES = {"input": "Input", "write": "Cache writes", "read": "Cache reads", "reasoning": "Reasoning",
              "output": "Output", "search": "Web search"}
INPUT_PARTS = ("input", "write", "read")
OUTPUT_PARTS = ("reasoning", "output")
MAX_ROUTES = 8     # the rest are one frame
MAX_MODELS = 5     # per route, likewise
_MICRO = 1_000_000


@dataclass(frozen=True)
class Where:
    """The part of the spend something is about. An empty field means all of them."""

    route: str | None = None
    model: str | None = None
    parts: tuple[str, ...] = ()


@dataclass(frozen=True)
class Frame:
    name: str
    cost: float
    level: str                      # total, route, model or part
    route: str | None = None
    model: str | None = None
    part: str | None = None
    children: tuple[Frame, ...] = field(default=())

    def lit(self, where: Where) -> bool:
        """Whether this whole frame is within `where`."""
        return ((where.route is None or self.route == where.route)
                and (where.model is None or self.model == where.model)
                and (not where.parts or self.part in where.parts))

    def scaled(self, factor: float) -> Frame:
        return replace(self, cost=self.cost * factor, children=tuple(c.scaled(factor) for c in self.children))


def _parts(item: PricedRecord) -> dict[str, float]:
    """One request's cost by what the tokens were. Reasoning is billed inside output."""
    cost, record = item.cost, item.record
    reasoning = cost.output * record.reasoning_tokens / record.output_tokens if record.output_tokens else 0.0
    return {"input": cost.uncached_input, "write": cost.cache_write, "read": cost.cache_read,
            "reasoning": reasoning, "output": cost.output - reasoning, "search": cost.web_search}


def _fold(frames: list[Frame], limit: int, noun: str) -> tuple[Frame, ...]:
    """Costliest first, with everything past `limit` in one frame."""
    frames = sorted((f for f in frames if f.cost > 0), key=lambda f: -f.cost)
    if len(frames) <= limit + 1:
        return tuple(frames)
    rest = frames[limit:]
    return (*frames[:limit], replace(rest[0], name=f"{len(rest)} more {noun}", cost=sum(f.cost for f in rest),
                                     route=None, model=None, children=()))


Spend = dict[tuple[str, str], dict[str, float]]      # (route, model): cost by part


def spend_by_part(items: Iterable[PricedRecord]) -> Spend:
    """What each route spent on each model, by what the tokens were."""
    costs: Spend = defaultdict(lambda: dict.fromkeys(PART_NAMES, 0.0))
    for item in items:
        group = costs[item.record.route or NO_ROUTE, item.price_key]
        for part, cost in _parts(item).items():
            group[part] += cost
    return dict(costs)


def spend_within(spend: Spend, where: Where) -> float:
    return sum(cost for (route, model), parts in spend.items()
               if where.route in (None, route) and where.model in (None, model)
               for part, cost in parts.items() if not where.parts or part in where.parts)


def flame(spend: Spend, name: str = "All spend") -> Frame:
    """The spend as a tree. Without routes in the log, models stand on the total."""
    routes: dict[str, list[Frame]] = defaultdict(list)
    for (route, model), parts in spend.items():
        tips = tuple(Frame(PART_NAMES[part], cost, "part", route, model, part) for part, cost in parts.items() if cost > 0)
        routes[route].append(Frame(model, sum(parts.values()), "model", route, model, None, tips))
    if set(routes) == {NO_ROUTE}:
        children = _fold(routes[NO_ROUTE], MAX_ROUTES, "models")
    else:
        children = _fold([Frame(route, sum(m.cost for m in models), "route", route, None, None,
                                _fold(models, MAX_MODELS, "models")) for route, models in routes.items()],
                         MAX_ROUTES, "routes")
    return Frame(name, sum(sum(parts.values()) for parts in spend.values()), "total", children=children)


def folded(spend: Spend) -> str:
    """Folded stacks: one line per route, model and token type, joined by semicolons, then its cost in
    millionths of a dollar, as whole numbers. Nothing is grouped; costs under one millionth are left out."""
    with_routes = any(route != NO_ROUTE for route, _ in spend)
    lines = []
    for (route, model), parts in sorted(spend.items(), key=lambda entry: -sum(entry[1].values())):
        names = [" ".join(name.replace(";", ",").split()) for name in ((route, model) if with_routes else (model,))]
        for part, cost in parts.items():
            micros = round(cost * _MICRO)
            if micros > 0:
                lines.append(f"{';'.join([*names, PART_NAMES[part]])} {micros}")
    return "\n".join(lines) + "\n" if lines else ""
