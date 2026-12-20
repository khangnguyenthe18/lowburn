"""Write the report's tables as CSV files for spreadsheets: breakdown.csv (spend by model,
route and customer), daily.csv, opportunities.csv, and customers.csv when revenue was given.
Files are UTF-8 with a byte-order mark so Excel opens names with accents correctly."""

from __future__ import annotations

import csv
from pathlib import Path

from .analyze import Profile, Stats, daily_spend, spend_trend, trend_values, unusual_days
from .findings import FREE, Finding
from .margins import MarginSummary
from .models import InputError


_FORMULA_START = ("=", "+", "-", "@", "\t", "\r")


def _safe(cell: object) -> object:
    """Text that a spreadsheet would run as a formula (=, +, -, @, tab or return first) gets a
    leading apostrophe; names come from the client's logs, so they are not trusted. Numbers stay."""
    if isinstance(cell, str) and cell.startswith(_FORMULA_START):
        return "'" + cell
    return cell


def _write(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows([_safe(cell) for cell in row] for row in rows)


def _stats_row(dimension: str, name: str, stats: Stats, total: float) -> list:
    return [dimension, name, round(stats.cost.total, 6), round(stats.cost.total / total, 6) if total else "",
            stats.requests, stats.input_tokens, stats.uncached_input_tokens, stats.cache_read_tokens,
            stats.cache_write_tokens, stats.output_tokens,
            "" if stats.cache_hit_rate is None else round(stats.cache_hit_rate, 6), stats.reasoning_tokens]


def write_csvs(directory: Path, profile: Profile, findings: list[Finding],
               margins: MarginSummary | None = None, groups: dict[str, dict[str, Stats]] | None = None) -> list[Path]:
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise InputError(f"{directory}: cannot create folder: {exc}") from exc
    total = profile.total.cost.total
    written = []

    rows = [_stats_row("total", "all", profile.total, total)]
    for dimension, breakdown in (("model", profile.by_model), ("route", profile.by_route), ("customer", profile.by_customer)):
        rows += [_stats_row(dimension, name, stats, total) for name, stats in breakdown.items()]
    for key, label_rows in (groups or {}).items():
        rows += [_stats_row(f"label:{key}", name, stats, total) for name, stats in label_rows.items()]
    path = directory / "breakdown.csv"
    _write(path, ["dimension", "name", "spend_usd", "share_of_spend", "requests", "input_tokens",
                  "uncached_input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens",
                  "cache_hit_rate", "reasoning_tokens"], rows)
    written.append(path)

    spikes = {s.day: s for s in unusual_days(profile)}
    fitted = trend_values(spend_trend(profile))
    path = directory / "daily.csv"
    _write(path, ["day", "spend_usd", "unusual", "x_median_day", "trend_usd"],
           [[day.isoformat(), round(cost, 6), day in spikes,
             round(spikes[day].ratio_to_median, 3) if day in spikes else "",
             round(fitted[day], 6) if day in fitted else ""]
            for day, cost in daily_spend(profile).items()])
    written.append(path)

    factor = profile.monthly_factor
    path = directory / "opportunities.csv"
    _write(path, ["rank", "type", "opportunity", "estimate_usd", "estimate_period", "basis", "next_step"],
           [[rank, "free" if f.kind == FREE else "needs eval", f.title,
             "" if f.savings is None else round(f.savings * (factor or 1), 2),
             "30 days" if factor else "profiled period", f.basis, f.action]
            for rank, f in enumerate(findings, start=1)])
    written.append(path)

    if margins:
        path = directory / "customers.csv"
        _write(path, ["customer", "llm_cost_30d_usd", "monthly_revenue_usd", "llm_cost_share_of_revenue"],
               [[r.customer, round(r.monthly_cost, 4), "" if r.monthly_revenue is None else r.monthly_revenue,
                 "" if r.cost_share is None else round(r.cost_share, 4)]
                for r in margins.rows + margins.unpaid])
        written.append(path)
    return written
