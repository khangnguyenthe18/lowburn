import json
from datetime import UTC, date, datetime, timedelta

import pytest

from cost_profiler.adapters import detect_format, load_file
from cost_profiler.analyze import build_profile
from cost_profiler.baseline import render_baseline
from cost_profiler.cli import main
from cost_profiler.models import InputError
from cost_profiler.monitor import (
    CRITICAL,
    INFO,
    WARNING,
    Settings,
    _budget_level,
    exit_code,
    load_settings,
    render_check_json,
    render_check_markdown,
    run_checks,
)

T0 = datetime(2026, 12, 1, tzinfo=UTC)
PER_DOLLAR = 50_000  # claude-opus-5-5 output: 50K tokens = $1
TODAY = date(2026, 12, 19)


def _tasks(make_record, n, dollars, *, failures=0, route="support", prefix="t", model="claude-opus-5-5",
           hours=6, customer=None):
    """n one-request tasks spread `hours` apart; the first `failures` fail."""
    return [make_record(model=model, output_tokens=int(dollars[i % len(dollars)] * PER_DOLLAR),
                        task_id=f"{prefix}{i}", task_success=i >= failures, route=route, customer=customer,
                        start=T0 + timedelta(hours=i * hours), end=T0 + timedelta(hours=i * hours),
                        per_request=True)
            for i in range(n)]


def _levels(alerts, check=None):
    return [a.level for a in alerts if check is None or a.check == check]


# Baseline file --------------------------------------------------------------------------

def test_baseline_round_trip_keeps_every_record(tmp_path, make_record):
    records = _tasks(make_record, 5, [1.0], customer="acme") + [
        make_record(requests=40, uncached_input_tokens=900, batch=True, route="nightly")]
    path = tmp_path / "baseline.json"
    path.write_text(render_baseline(records, ["calls.jsonl"], label="before"), encoding="utf-8")
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["label"] == "before" and doc["sources"] == ["calls.jsonl"]
    assert detect_format(path, path.read_text(encoding="utf-8")) == "baseline"
    assert load_file(path) == records


def test_baseline_with_unknown_version_is_rejected(tmp_path):
    path = tmp_path / "b.json"
    path.write_text(json.dumps({"cost_profiler_baseline": 99, "records": []}))
    with pytest.raises(InputError, match="version"):
        load_file(path)


def test_compare_accepts_a_baseline_file(tmp_path, make_record, capsys):
    before = tmp_path / "before.json"
    before.write_text(render_baseline(_tasks(make_record, 40, [0.9, 1.0, 1.1]), ["x"]), encoding="utf-8")
    after = tmp_path / "after.jsonl"
    after.write_text("".join(
        json.dumps({"ts": (T0 + timedelta(hours=i)).isoformat(), "model": "claude-opus-5-5", "task_id": f"a{i}",
                    "task_success": True, "output_tokens": int(0.6 * PER_DOLLAR)}) + "\n" for i in range(40)))
    assert main(["compare", "--before", str(before), "--after", str(after)]) == 0
    assert "Saved: the whole 95% interval is below zero." in capsys.readouterr().out


# Budgets --------------------------------------------------------------------------------

@pytest.mark.parametrize("ratio, level", [(0.4, None), (0.6, INFO), (0.9, WARNING), (1.0, CRITICAL), (1.7, CRITICAL)])
def test_budget_levels(ratio, level):
    assert _budget_level(ratio, (0.5, 0.8, 1.0)) == level


def test_single_threshold_is_critical():
    assert _budget_level(1.2, (1.0,)) == CRITICAL and _budget_level(0.9, (1.0,)) is None


def test_total_route_and_customer_budgets(table, make_record):
    # 20 tasks x $1 over 114 hours (4.75 days): 30-day projection = 20 / 4.75 x 30 = $126.3
    profile = build_profile(_tasks(make_record, 20, [1.0], customer="acme"), table)
    settings = Settings(monthly_budget=100, route_budgets={"support": 200, "missing": 50},
                        customer_budgets={"acme": 140})
    alerts, _ = run_checks(profile, settings, today=TODAY)
    budget = [a for a in alerts if a.check == "budget"]
    assert [a.level for a in budget] == [CRITICAL, WARNING, INFO]
    assert "total projects to $126 per 30 days, 126% of its $100 budget" in budget[0].message
    assert "customer 'acme'" in budget[1].message and "route 'support'" in budget[2].message


def test_budgets_need_a_day_of_data(table, make_record):
    profile = build_profile(_tasks(make_record, 3, [1.0], hours=1), table)
    alerts, _ = run_checks(profile, Settings(monthly_budget=1), today=TODAY)
    assert [(a.level, a.check) for a in alerts] == [(INFO, "budget")]


# Baseline regressions -------------------------------------------------------------------

def test_cost_up_beyond_noise_is_critical(table, make_record):
    before = build_profile(_tasks(make_record, 40, [0.9, 1.0, 1.1]), table)
    after = build_profile(_tasks(make_record, 40, [1.4, 1.5, 1.6], prefix="a"), table)
    alerts, comparison = run_checks(after, Settings(), before, today=TODAY)
    assert comparison.change == pytest.approx(0.5, abs=0.01)
    assert _levels(alerts, "baseline") == [CRITICAL]
    assert "+50% (95% interval" in [a for a in alerts if a.check == "baseline"][0].message


def test_task_success_drop_is_critical_and_saving_is_info(table, make_record):
    before = build_profile(_tasks(make_record, 40, [1.0]), table)
    after = build_profile(_tasks(make_record, 40, [0.5], failures=12, prefix="a"), table)
    alerts, _ = run_checks(after, Settings(), before, today=TODAY)
    assert _levels(alerts, "quality") == [CRITICAL]
    held = build_profile(_tasks(make_record, 40, [0.55, 0.6, 0.65], prefix="h"), table)
    alerts, _ = run_checks(held, Settings(), before, today=TODAY)
    assert [(a.level, a.check) for a in alerts] == [(INFO, "baseline"), (INFO, "spend-change")]
    assert "a saving held" in alerts[0].message and alerts[1].message.startswith("Spend per ")


def test_small_rise_without_interval_warns_and_new_model_is_reported(table, make_record):
    before = build_profile(_tasks(make_record, 1, [1.0]), table)  # one task: no interval
    after = build_profile(_tasks(make_record, 1, [1.2], prefix="a")
                          + [make_record(model="claude-sonnet-5-5", output_tokens=1000)], table)
    alerts, _ = run_checks(after, Settings(max_regression=0.1), before, today=TODAY)
    assert (WARNING, "baseline") in [(a.level, a.check) for a in alerts]
    assert any(a.check == "models" and "claude-sonnet-5-5" in a.message for a in alerts)


# Data and pricing -----------------------------------------------------------------------

def test_stale_price_table_and_unpriced_models_warn(table, make_record):
    profile = build_profile(_tasks(make_record, 2, [1.0]) + [make_record(model="mystery-1", output_tokens=5)], table)
    stale_day = table.verified_on + timedelta(days=61)
    alerts, _ = run_checks(profile, Settings(), today=stale_day)
    messages = [a.message for a in alerts if a.check == "pricing"]
    assert any("mystery-1" in m for m in messages)
    assert any("checked 61 days ago" in m for m in messages)
    alerts, _ = run_checks(profile, Settings(), today=table.verified_on + timedelta(days=10))
    assert not any("days ago" in a.message for a in alerts)


def test_rendering_and_exit_codes(table, make_record):
    profile = build_profile(_tasks(make_record, 20, [1.0]), table)
    alerts, _ = run_checks(profile, Settings(monthly_budget=150), today=TODAY)  # 84%: warning
    text = render_check_markdown(profile, alerts)
    assert "**REVIEW:** 0 critical, 1 warning, 0 info" in text
    assert json.loads(render_check_json(profile, alerts))["counts"] == {"critical": 0, "warning": 1, "info": 0}
    assert exit_code(alerts, "critical") == 0 and exit_code(alerts, "warning") == 1
    assert exit_code([], "warning") == 0 and exit_code(alerts, "never") == 0
    assert "No alerts." in render_check_markdown(profile, [])


# Settings file --------------------------------------------------------------------------

def test_load_settings_from_toml(tmp_path):
    path = tmp_path / "lowburn.toml"
    path.write_text('[budget]\nmonthly_usd = 5000\nalert_at = [1.0, 0.75]\n'
                    '[budget.routes]\n"support-agent" = 3000\n[budget.customers]\nacct-01 = 200\n'
                    '[checks]\nmax_regression = 0.05\nstale_price_days = 30\n')
    settings = load_settings(path)
    assert settings.monthly_budget == 5000 and settings.alert_at == (0.75, 1.0)
    assert settings.route_budgets == {"support-agent": 3000} and settings.customer_budgets == {"acct-01": 200}
    assert settings.max_regression == 0.05 and settings.stale_price_days == 30


@pytest.mark.parametrize("body, message", [
    ("[budget]\nmonthly_usd = -5\n", "budget.monthly_usd"),
    ("[budget]\nalert_at = []\n", "alert_at"),
    ("[budget\n", "invalid TOML"),
])
def test_bad_settings_are_input_errors(tmp_path, body, message):
    path = tmp_path / "bad.toml"
    path.write_text(body)
    with pytest.raises(InputError, match=message):
        load_settings(path)


def test_cli_baseline_and_check(tmp_path, examples, capsys):
    base = tmp_path / "base.json"
    assert main(["baseline", str(examples / "sample_requests.jsonl"), "-o", str(base)]) == 0
    assert main(["check", str(examples / "sample_requests.jsonl"), "--baseline", str(base)]) == 0
    capsys.readouterr()
    assert main(["check", str(examples / "sample_requests.jsonl"), "--budget", "180"]) == 1
    assert "of its $180 budget" in capsys.readouterr().out
    assert main(["check", str(examples / "sample_requests.jsonl"), "--budget", "180", "--fail-on", "never"]) == 0
    assert main(["check", str(examples / "sample_requests.jsonl"), "--budget", "-1"]) == 2
