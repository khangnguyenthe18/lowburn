"""Checks for monitoring: budgets, regressions against a locked baseline, spend spikes and
pricing gaps. Each check returns alerts at one of three levels; the command line exits
non-zero on critical alerts so it can run from cron or CI.

Budgets are judged on the 30-day projection of the checked period (its spend per day times
30), against thresholds of the budget (default 50%, 80% and 100%).
"""

from __future__ import annotations

import json
import math
import tomllib
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from .analyze import Profile, SliceSpike, Stats, customer_spikes, route_spikes, spend_trend, unusual_days
from .compare import (
    COST_UP,
    QUALITY_DROPPED,
    QUALITY_UNCLEAR,
    SAVED,
    Comparison,
    compare,
)
from .compare_report import largest_driver_text, spend_change_summary
from .drivers import spend_change
from .models import InputError
from .pricing import STALE_PRICE_DAYS, stale_price_note
from .report import _pct, _period_text, _usd, md_row, trend_dict, trend_text

CRITICAL, WARNING, INFO = "critical", "warning", "info"
LEVEL_ORDER = {CRITICAL: 0, WARNING: 1, INFO: 2}


@dataclass
class Alert:
    level: str
    check: str
    message: str


@dataclass
class Settings:
    monthly_budget: float | None = None
    route_budgets: dict[str, float] = field(default_factory=dict)
    customer_budgets: dict[str, float] = field(default_factory=dict)
    alert_at: tuple[float, ...] = (0.5, 0.8, 1.0)
    max_regression: float = 0.10       # cost per unit may rise this much before a warning
    stale_price_days: int = STALE_PRICE_DAYS   # warn when the price table is older than this


def _positive(value: Any, where: str) -> float:
    if (not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value)
            or value <= 0):
        raise InputError(f"{where} must be a positive number, got {value!r}")
    return float(value)


_KNOWN_KEYS = {
    "": {"budget", "checks"},
    "budget": {"monthly_usd", "alert_at", "routes", "customers"},
    "checks": {"max_regression", "stale_price_days"},
}


def _table(doc: dict, name: str, where: str) -> dict:
    """A TOML table; an unknown key is an error, so a typo cannot switch a check off unseen."""
    value = doc.get(name, {}) if name else doc
    if not isinstance(value, dict):
        raise InputError(f"{where}: '{name}' must be a table, like [{name}]")
    if name in _KNOWN_KEYS and (unknown := sorted(set(value) - _KNOWN_KEYS[name])):
        allowed = ", ".join(sorted(_KNOWN_KEYS[name]))
        raise InputError(f"{where}: unknown key {', '.join(map(repr, unknown))} in "
                         f"{('[' + name + ']') if name else 'the file'}; expected {allowed}")
    return value


def load_settings(path: Path) -> Settings:
    """Read a TOML file:

        [budget]
        monthly_usd = 5000
        alert_at = [0.5, 0.8, 1.0]
        [budget.routes]
        support-agent = 3000
        [budget.customers]
        acct-01 = 200
        [checks]
        max_regression = 0.10
        stale_price_days = 60
    """
    try:
        doc = tomllib.loads(path.read_text("utf-8"))
    except OSError as exc:
        raise InputError(f"{path}: cannot read file: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise InputError(f"{path}: invalid TOML: {exc}") from exc
    _table(doc, "", str(path))
    budget = _table(doc, "budget", str(path))
    checks = _table(doc, "checks", str(path))
    settings = Settings()
    if "monthly_usd" in budget:
        settings.monthly_budget = _positive(budget["monthly_usd"], "budget.monthly_usd")
    settings.route_budgets = {k: _positive(v, f"budget.routes.{k}")
                              for k, v in _table(budget, "routes", f"{path} [budget]").items()}
    settings.customer_budgets = {k: _positive(v, f"budget.customers.{k}")
                                 for k, v in _table(budget, "customers", f"{path} [budget]").items()}
    if "alert_at" in budget:
        levels = budget["alert_at"]
        if not isinstance(levels, list) or not levels:
            raise InputError("budget.alert_at must be a non-empty list of fractions, like [0.5, 0.8, 1.0]")
        settings.alert_at = tuple(sorted(_positive(v, "budget.alert_at") for v in levels))
    if "max_regression" in checks:
        settings.max_regression = _positive(checks["max_regression"], "checks.max_regression")
    if "stale_price_days" in checks:
        settings.stale_price_days = int(_positive(checks["stale_price_days"], "checks.stale_price_days"))
    return settings


def _budget_level(ratio: float, alert_at: tuple[float, ...]) -> str | None:
    crossed = [level for level in alert_at if ratio >= level]
    if not crossed:
        return None
    if crossed[-1] == alert_at[-1]:
        return CRITICAL
    if len(alert_at) > 1 and crossed[-1] == alert_at[-2]:
        return WARNING
    return INFO


def _budget_alerts(profile: Profile, settings: Settings) -> list[Alert]:
    factor = profile.monthly_factor
    wanted = settings.monthly_budget or settings.route_budgets or settings.customer_budgets
    if not wanted:
        return []
    if factor is None:
        return [Alert(INFO, "budget", "Budgets not checked: the data covers under one day, too little to project a month.")]
    targets: list[tuple[str, Stats | None, float]] = []
    if settings.monthly_budget:
        targets.append(("total", profile.total, settings.monthly_budget))
    targets += [(f"route '{name}'", profile.by_route.get(name), budget) for name, budget in settings.route_budgets.items()]
    targets += [(f"customer '{name}'", profile.by_customer.get(name), budget)
                for name, budget in settings.customer_budgets.items()]
    alerts = []
    for name, stats, budget in targets:
        projected = (stats.cost.total if stats else 0.0) * factor
        ratio = projected / budget
        level = _budget_level(ratio, settings.alert_at)
        if level:
            alerts.append(Alert(level, "budget", f"Spend on {name} projects to {_usd(projected)} per 30 days, "
                                                 f"{_pct(ratio)} of its {_usd(budget)} budget."))
    if settings.monthly_budget:
        alerts += _trend_alert(profile, settings.monthly_budget * settings.alert_at[-1], factor)
    return alerts


def _trend_alert(profile: Profile, limit: float, factor: float) -> list[Alert]:
    """A warning when spend is rising and its trend passes the total budget's top alert level,
    while the flat projection has not yet: the budget alert would otherwise come too late."""
    trend = spend_trend(profile)
    if trend is None or trend.direction != "rising" or trend.next_30_days < limit:
        return []
    if profile.total.cost.total * factor >= limit:
        return []
    return [Alert(WARNING, "trend", f"{trend_text(profile, trend)} That passes the total budget's "
                                    f"{_usd(limit)} alert level; the flat projection does not yet.")]


def _interval(c: Comparison) -> str:
    return "" if c.low is None else f" (95% interval {c.low:+.0%} to {c.high:+.0%})"


def _regression_alerts(c: Comparison, settings: Settings) -> list[Alert]:
    alerts = []
    if c.change is None:
        return [Alert(WARNING, "baseline", f"Could not compare with the baseline on {c.metric}; see the notes of `compare`.")]
    what = f"{c.metric.capitalize()} is {_usd(c.after.value)} against {_usd(c.before.value)} in the baseline"
    if c.quality.status == QUALITY_DROPPED:
        alerts.append(Alert(CRITICAL, "quality", f"Task success fell from {_pct(c.quality.before)} to "
                                                 f"{_pct(c.quality.after)}, more than the noise."))
    elif c.quality.status == QUALITY_UNCLEAR:
        alerts.append(Alert(WARNING, "quality", f"Task success is lower ({_pct(c.quality.before)} to "
                                                f"{_pct(c.quality.after)}), within the noise so far."))
    has_interval = c.low is not None
    if c.verdict == COST_UP and has_interval:
        alerts.append(Alert(CRITICAL, "baseline", f"{what}: {c.change:+.0%}{_interval(c)}."))
    elif c.change > settings.max_regression:
        why = "not yet beyond the noise" if has_interval else "no interval, so the noise is unknown"
        alerts.append(Alert(WARNING, "baseline", f"{what}: {c.change:+.0%}{_interval(c)}, above the "
                                                 f"{settings.max_regression:.0%} allowed; {why}."))
    elif c.verdict == SAVED:
        held = "a saving held" if has_interval else "lower, but without an interval"
        alerts.append(Alert(INFO, "baseline", f"{what}: {c.change:+.0%}{_interval(c)}, {held}."))
    for route in c.by_route:
        if route.change is not None and route.change > settings.max_regression:
            alerts.append(Alert(WARNING, "route", f"Route '{route.name}': {c.metric} {route.change:+.0%} "
                                                  f"against the baseline ({_usd(route.before.value)} to "
                                                  f"{_usd(route.after.value)})."))
    new_models = sorted(set(c.after_profile.by_model) - set(c.before_profile.by_model))
    for model in new_models:
        share = c.after_profile.by_model[model].cost.total / c.after_profile.total.cost.total \
            if c.after_profile.total.cost.total else None
        alerts.append(Alert(INFO, "models", f"{model} carries {_pct(share)} of spend and was not in the baseline."))
    return alerts


MAX_CUSTOMER_SPIKES = 5
CUSTOMERS_PER_SPIKE_DAY = 3


_SLICES = (  # (check name, noun, "their/its", what the top value is)
    ("customer-spike", "Customer", "their", "largest route"),
    ("route-spike", "Route", "its", "largest model"),
)


def _slice_spike_alert(spike: SliceSpike, check: str, noun: str, owner: str, top_label: str) -> Alert:
    volume = spike.requests / spike.median_requests if spike.median_requests else None
    mix = (f" ({volume:.1f}x), so cost per request was about {spike.ratio / volume:.1f}x usual" if volume else "")
    return Alert(WARNING, check,
                 f"{noun} '{spike.name}' spent {_usd(spike.cost)} on {spike.day.isoformat()}, "
                 f"{spike.ratio:.1f}x {owner} median day ({_usd(spike.median)}), with {spike.requests:,} requests "
                 f"against a median of {spike.median_requests:,.0f}{mix}; {top_label} {spike.top or '-'}. "
                 "Hidden in the daily total. Check for a runaway loop, abuse, or a large legitimate job.")


def _spike_alerts(profile: Profile) -> list[Alert]:
    """Unusual days for total spend, naming the customers and routes far above their own usual day;
    then customer and route spikes on other days, which the total hides."""
    days = unusual_days(profile)
    found = (customer_spikes(profile), route_spikes(profile))
    by_day: list[dict[date, list[SliceSpike]]] = [{}, {}]
    for index, spikes in enumerate(found):
        for spike in spikes:
            by_day[index].setdefault(spike.day, []).append(spike)
    alerts = []
    for d in days:
        message = (f"{d.day.isoformat()} spent {_usd(d.cost)}, {d.ratio_to_median:.1f}x the median day; largest "
                   f"route {d.top_route or '-'}, largest model {d.top_model}.")
        for index, (_, noun, _, _) in enumerate(_SLICES):
            drivers = by_day[index].pop(d.day, [])[:CUSTOMERS_PER_SPIKE_DAY]
            if drivers:
                message += f" {noun}s far above their usual day: " + ", ".join(
                    f"{s.name} ({_usd(s.cost)}, {s.ratio:.1f}x)" for s in drivers) + "."
        alerts.append(Alert(WARNING, "spike", message))
    for index, (check, noun, owner, top_label) in enumerate(_SLICES):
        hidden = sorted((s for spikes in by_day[index].values() for s in spikes), key=lambda s: -(s.cost - s.median))
        alerts += [_slice_spike_alert(s, check, noun, owner, top_label) for s in hidden[:MAX_CUSTOMER_SPIKES]]
    return alerts


def _data_alerts(profile: Profile, settings: Settings, today: date) -> list[Alert]:
    alerts = _spike_alerts(profile)
    alerts += [Alert(WARNING, "pricing", f"{model} ({count:,} requests) has no price entry, so its spend is "
                                         "missing from every total. Add it with --pricing.")
               for model, count in sorted(profile.unpriced.items())]
    stale = stale_price_note(profile.price_table, today, settings.stale_price_days)
    if stale:
        alerts.append(Alert(WARNING, "pricing", stale))
    alerts += [Alert(WARNING, "pricing", note) for note in profile.notes if "list prices changed after" in note]
    return alerts


def _spend_change_alert(baseline: Profile, current: Profile) -> list[Alert]:
    sc = spend_change(baseline, current)
    if sc is None:
        return []
    driver = largest_driver_text(sc)
    largest = f" Largest driver: {driver}." if driver else ""
    return [Alert(INFO, "spend-change", spend_change_summary(sc) + largest)]


def run_checks(current: Profile, settings: Settings, baseline: Profile | None = None,
               today: date | None = None) -> tuple[list[Alert], Comparison | None]:
    today = today or date.today()
    alerts = _budget_alerts(current, settings)
    comparison = compare(baseline, current) if baseline is not None else None
    if comparison is not None:
        alerts += _regression_alerts(comparison, settings)
        alerts += _spend_change_alert(baseline, current)
    alerts += _data_alerts(current, settings, today)
    return sorted(alerts, key=lambda a: LEVEL_ORDER[a.level]), comparison


def _counts(alerts: list[Alert]) -> dict[str, int]:
    return {level: sum(1 for a in alerts if a.level == level) for level in LEVEL_ORDER}


def render_check_markdown(profile: Profile, alerts: list[Alert], title: str = "Cost check") -> str:
    counts = _counts(alerts)
    status = "OK" if not counts[CRITICAL] and not counts[WARNING] else "ACTION NEEDED" if counts[CRITICAL] else "REVIEW"
    monthly = profile.total.cost.total * profile.monthly_factor if profile.monthly_factor else None
    lines = [f"# {title}", "",
             f"**{status}:** {counts[CRITICAL]} critical, {counts[WARNING]} warning, {counts[INFO]} info", "",
             f"- **Period:** {_period_text(profile)}",
             f"- **Spend in period:** {_usd(profile.total.cost.total)}; 30-day projection "
             f"{_usd(monthly) if monthly is not None else 'n/a'}", ""]
    if not alerts:
        return "\n".join(lines + ["No alerts."]) + "\n"
    lines += ["| Level | Check | Finding |", "|---|---|---|"]
    lines += [md_row([a.level, a.check, a.message]) for a in alerts]
    return "\n".join(lines) + "\n"


def render_check_json(profile: Profile, alerts: list[Alert]) -> str:
    return json.dumps({
        "counts": _counts(alerts),
        "spend_usd": profile.total.cost.total,
        "monthly_projection_usd": profile.total.cost.total * profile.monthly_factor if profile.monthly_factor else None,
        "trend": trend_dict(spend_trend(profile)),
        "alerts": [{"level": a.level, "check": a.check, "message": a.message} for a in alerts],
    }, indent=2)


_ANNOTATION = {CRITICAL: "error", WARNING: "warning", INFO: "notice"}


def _escape_data(text: str) -> str:
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _escape_property(text: str) -> str:
    return _escape_data(text).replace(":", "%3A").replace(",", "%2C")


def render_check_github(alerts: list[Alert], title: str = "Cost check") -> str:
    """One GitHub Actions workflow command per alert (error, warning or notice), so alerts show
    as annotations on the run. With no alerts, one notice says so."""
    if not alerts:
        return f"::notice title={_escape_property(title)}::No alerts.\n"
    return "".join(f"::{_ANNOTATION[a.level]} title={_escape_property(f'{title}: {a.check}')}::"
                   f"{_escape_data(a.message)}\n" for a in alerts)


def exit_code(alerts: list[Alert], fail_on: str) -> int:
    if fail_on == "never":
        return 0
    worst = {CRITICAL} if fail_on == CRITICAL else {CRITICAL, WARNING}
    return 1 if any(a.level in worst for a in alerts) else 0
