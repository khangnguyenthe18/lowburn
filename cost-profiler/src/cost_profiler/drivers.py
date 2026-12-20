"""Why spend changed between two periods: a route-by-route split of the change into volume
(more or fewer requests) and cost per request, with cost per request split by cost component.

For a route with n requests at u dollars each, before (0) and after (1):
    volume effect = (n1 - n0) * u0        unit effect = n1 * (u1 - u0)
which add up to n1*u1 - n0*u0 exactly. A route only in the after period is all volume ("new");
one only in the before period is all negative volume ("gone"). Both periods are put on a 30-day
basis first, so periods of different length compare; both are priced with the same table, so
list-price changes do not show up as drivers.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from .analyze import NO_ROUTE, Profile, Stats

COMPONENTS = (("uncached_input", "uncached input"), ("cache_write", "cache writes"),
              ("cache_read", "cache reads"), ("output", "output"), ("web_search", "web search"))
BOTH, NEW, GONE = "both", "new", "gone"


@dataclass
class RouteChange:
    route: str
    status: str
    before: Stats
    after: Stats
    requests_before: float      # on the common basis (per 30 days, or per period)
    requests_after: float
    volume: float               # USD on the common basis
    unit: float
    components: dict[str, float] = field(default_factory=dict)   # parts of `unit`, by component

    @property
    def total(self) -> float:
        return self.volume + self.unit

    @property
    def main_component(self) -> tuple[str, float] | None:
        if not self.components:
            return None
        name, value = max(self.components.items(), key=lambda kv: abs(kv[1]))
        return (name, value) if value else None


@dataclass
class SpendChange:
    basis: str                  # "per 30 days" or "per period"
    spend_before: float
    spend_after: float
    routes: list[RouteChange]   # largest absolute effect first

    @property
    def change(self) -> float:
        return self.spend_after - self.spend_before

    @property
    def relative(self) -> float | None:
        return self.change / self.spend_before if self.spend_before else None

    @property
    def volume(self) -> float:
        return sum(r.volume for r in self.routes)

    @property
    def unit(self) -> float:
        return sum(r.unit for r in self.routes)


def _by_route(profile: Profile) -> dict[str, Stats]:
    groups: dict[str, Stats] = defaultdict(Stats)
    for item in profile.priced:
        groups[item.record.route or NO_ROUTE].add(item)
    return groups


def _per_request(stats: Stats, component: str) -> float:
    return getattr(stats.cost, component) / stats.requests if stats.requests else 0.0


def _route_change(route: str, before: Stats | None, after: Stats | None, f0: float, f1: float) -> RouteChange:
    b, a = before or Stats(), after or Stats()
    n0, n1 = b.requests * f0, a.requests * f1
    if not b.requests:
        return RouteChange(route, NEW, b, a, n0, n1, volume=a.cost.total * f1, unit=0.0)
    if not a.requests:
        return RouteChange(route, GONE, b, a, n0, n1, volume=-b.cost.total * f0, unit=0.0)
    components = {label: n1 * (_per_request(a, key) - _per_request(b, key)) for key, label in COMPONENTS}
    return RouteChange(route, BOTH, b, a, n0, n1, volume=(n1 - n0) * (b.cost_per_request or 0.0),
                       unit=sum(components.values()), components=components)


def spend_change(before: Profile, after: Profile) -> SpendChange | None:
    """None when neither period has priced spend, or when only one covers a day or more: a
    period under a day has no 30-day figure, and its total cannot be set against a longer one's."""
    if not before.priced and not after.priced:
        return None
    f0, f1 = before.monthly_factor, after.monthly_factor
    basis = "per 30 days"
    if (f0 is None) != (f1 is None):
        return None
    if f0 is None or f1 is None:
        f0 = f1 = 1.0
        basis = "per period"
    b_routes, a_routes = _by_route(before), _by_route(after)
    routes = [_route_change(route, b_routes.get(route), a_routes.get(route), f0, f1)
              for route in dict.fromkeys([*a_routes, *b_routes])]
    routes.sort(key=lambda r: -abs(r.total))
    return SpendChange(basis=basis, spend_before=before.total.cost.total * f0,
                       spend_after=after.total.cost.total * f1, routes=routes)
