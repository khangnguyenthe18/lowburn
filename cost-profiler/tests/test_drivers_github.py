"""Why spend changed between periods, route spikes, and GitHub Actions output for check."""

import json
from datetime import UTC, date, datetime, timedelta

import pytest

from cost_profiler.analyze import build_profile, route_spikes
from cost_profiler.cli import main
from cost_profiler.compare import compare
from cost_profiler.compare_report import render_compare_json, render_compare_markdown
from cost_profiler.drivers import BOTH, GONE, NEW, spend_change
from cost_profiler.models import UsageRecord
from cost_profiler.monitor import CRITICAL, INFO, WARNING, Alert, Settings, render_check_github, run_checks

T0 = datetime(2026, 12, 1, 9, tzinfo=UTC)
TODAY = date(2026, 12, 19)
OPUS_INPUT = 250_000          # input tokens that cost $1 on claude-opus-5-5


def _calls(route, count, dollars, *, output=0, day=None):
    at = T0 + timedelta(days=day) if day is not None else None
    return [UsageRecord(provider="anthropic", model="claude-opus-5-5", route=route, per_request=True,
                        start=at, end=at, uncached_input_tokens=int(dollars * OPUS_INPUT), output_tokens=output)
            for _ in range(count)]


# What changed spend ------------------------------------------------------------------------

def _periods(table):
    before = build_profile(_calls("a", 10, 1.0) + _calls("gone", 1, 2.0), table)
    after = build_profile(_calls("a", 20, 1.5) + _calls("new", 1, 3.0), table)
    return before, after


def test_change_splits_into_volume_and_cost_per_request_per_route(table):
    sc = spend_change(*_periods(table))
    assert sc.basis == "per period"
    assert (sc.spend_before, sc.spend_after, sc.change) == (pytest.approx(12.0), pytest.approx(33.0), pytest.approx(21.0))
    routes = {r.route: r for r in sc.routes}
    a = routes["a"]
    assert a.status == BOTH and (a.requests_before, a.requests_after) == (10, 20)
    assert (a.volume, a.unit) == (pytest.approx(10.0), pytest.approx(10.0))
    assert a.main_component == ("uncached input", pytest.approx(10.0))
    assert (routes["new"].status, routes["new"].volume) == (NEW, pytest.approx(3.0))
    assert (routes["gone"].status, routes["gone"].volume) == (GONE, pytest.approx(-2.0))
    assert sum(r.total for r in sc.routes) == pytest.approx(sc.change)
    assert [r.route for r in sc.routes] == ["a", "new", "gone"]


def test_dated_periods_compare_per_30_days(table):
    before = build_profile([r for day in range(11) for r in _calls("a", 2, 1.0, day=day)], table)
    after = build_profile([r for day in range(6) for r in _calls("a", 2, 1.0, day=day)], table)
    sc = spend_change(before, after)
    assert sc.basis == "per 30 days"
    assert sc.spend_before == pytest.approx(before.total.cost.total * before.monthly_factor)
    assert sc.spend_after == pytest.approx(after.total.cost.total * after.monthly_factor)


def test_compare_reports_what_changed_spend(table):
    comparison = compare(*_periods(table))
    markdown = render_compare_markdown(comparison)
    assert ("Spend per period: $12.00 before, $33.00 after (+$21.00, +175%). More or fewer requests account for "
            "+$11.00; cost per request for +$10.00.") in markdown
    assert "| a | 10 -> 20 | $1.00 -> $1.50 | +$10.00 | +$10.00 | uncached input +$10.00 |" in markdown
    assert "| new | 0 -> 1 | - -> $3.00 | +$3.00 | +$0.0000 | - | new route |" in markdown
    doc = json.loads(render_compare_json(comparison))["spend_change"]
    assert [r["status"] for r in doc["routes"]] == [BOTH, NEW, GONE] and doc["change_usd"] == pytest.approx(21.0)


def test_check_with_a_baseline_names_the_largest_driver(table):
    before, after = _periods(table)
    alerts, _ = run_checks(after, Settings(), before, today=TODAY)
    [alert] = [a for a in alerts if a.check == "spend-change"]
    assert alert.level == INFO
    assert alert.message.endswith("Largest driver: route 'a' (+$20.00: +$10.00 from volume, +$10.00 from cost per "
                                  "request, mostly uncached input).")


def test_no_priced_spend_no_change(table):
    empty = build_profile([], table)
    assert spend_change(empty, empty) is None


# Route spikes ------------------------------------------------------------------------------

def _route_days(table, spike_dollars):
    rows = []
    for day in range(10):
        rows += _calls("chat", 1, 10.0, day=day)
        rows += _calls("agent", 3, spike_dollars / 3, day=day) if day == 4 else _calls("agent", 1, 1.0, day=day)
    return build_profile(rows, table)


def test_a_route_spike_hidden_in_the_total_gets_its_own_alert(table):
    [spike] = route_spikes(_route_days(table, 6))
    assert (spike.name, spike.day, spike.top) == ("agent", date(2026, 12, 5), "claude-opus-5-5")
    alerts, _ = run_checks(_route_days(table, 6), Settings(), today=TODAY)
    [alert] = [a for a in alerts if a.check == "route-spike"]
    assert alert.message.startswith("Route 'agent' spent $6.00 on 2026-12-05, 6.0x its median day ($1.00), with 3 "
                                    "requests against a median of 1 (3.0x)")
    assert "largest model claude-opus-5-5" in alert.message


def test_routes_behind_an_unusual_day_are_named_in_its_alert(table):
    alerts, _ = run_checks(_route_days(table, 20), Settings(), today=TODAY)
    [spike] = [a for a in alerts if a.check == "spike"]
    assert spike.message.endswith("Routes far above their usual day: agent ($20.00, 20.0x).")
    assert not [a for a in alerts if a.check == "route-spike"]


# GitHub Actions ----------------------------------------------------------------------------

def test_alerts_become_escaped_annotations():
    text = render_check_github([Alert(CRITICAL, "budget", "121% of budget"),
                                Alert(WARNING, "spike", "line one\nline two"),
                                Alert(INFO, "a,b", "fine")], title="Cost: check")
    assert text.splitlines() == ["::error title=Cost%3A check%3A budget::121%25 of budget",
                                 "::warning title=Cost%3A check%3A spike::line one%0Aline two",
                                 "::notice title=Cost%3A check%3A a%2Cb::fine"]
    assert render_check_github([]) == "::notice title=Cost check::No alerts.\n"


def _log(tmp_path):
    path = tmp_path / "log.jsonl"
    path.write_text("\n".join(json.dumps({"model": "claude-opus-5-5", "uncached_input_tokens": 2_500_000,
                                          "ts": f"2026-12-{day:02d}T10:00:00Z"}) for day in range(1, 11)))
    return path


def test_cli_github_writes_annotations_and_the_job_summary(tmp_path, capsys, monkeypatch):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    assert main(["check", str(_log(tmp_path)), "--budget", "100", "--github"]) == 1
    out = capsys.readouterr().out
    assert out.startswith("::error title=Cost check%3A budget::Spend on total projects to")
    assert summary.read_text(encoding="utf-8").startswith("# Cost check\n\n**ACTION NEEDED:** 1 critical")


def test_cli_github_without_actions_and_bad_combinations(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    assert main(["check", str(_log(tmp_path)), "--github"]) == 0
    assert "::" in capsys.readouterr().out
    assert main(["check", str(_log(tmp_path)), "--github", "--json"]) == 2
    assert "leave out --json and -o" in capsys.readouterr().err
