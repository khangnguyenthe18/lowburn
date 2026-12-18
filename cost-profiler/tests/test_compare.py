import json
import math
from datetime import UTC, datetime, timedelta

import pytest

from cost_profiler.analyze import build_profile
from cost_profiler.cli import main
from cost_profiler.compare import (
    COST_UP,
    NO_CHANGE,
    PER_REQUEST,
    PER_TASK,
    QUALITY_DROPPED,
    QUALITY_HELD,
    SAVED,
    _ratio,
    compare,
)
from cost_profiler.compare_report import render_compare_json, render_compare_markdown

T0 = datetime(2026, 12, 1, tzinfo=UTC)
PER_DOLLAR = 50_000  # claude-opus-5-5 output is $20 per million: 50K output tokens = $1


def _tasks(make_record, n, dollars, *, failures=0, route="support", start=T0, prefix="t"):
    """n one-request tasks; cost cycles through `dollars`; the first `failures` fail."""
    records = []
    for i in range(n):
        cost = dollars[i % len(dollars)]
        records.append(make_record(
            output_tokens=int(cost * PER_DOLLAR), task_id=f"{prefix}{i}", task_success=i >= failures,
            route=route, start=start + timedelta(hours=i), end=start + timedelta(hours=i),
        ))
    return records


def test_ratio_standard_error_matches_hand_calculation():
    unit = _ratio([(1.0, 1), (3.0, 1)])
    # R = 2; residuals -1, +1; var = 2 / (2 * 1) / 1 = 1; se(log R) = 1 / 2
    assert unit.value == pytest.approx(2.0)
    assert unit.log_se == pytest.approx(0.5)


def test_ratio_without_successes_has_no_value():
    unit = _ratio([(1.0, 0), (2.0, 0)])
    assert unit.value is None and unit.units == 0


def test_clear_saving_with_interval_below_zero(table, make_record):
    before = build_profile(_tasks(make_record, 40, [0.9, 1.0, 1.1]), table)
    after = build_profile(_tasks(make_record, 40, [0.55, 0.6, 0.65], prefix="a"), table)
    result = compare(before, after)
    assert result.metric == PER_TASK
    assert result.change == pytest.approx(-0.4, abs=0.01)
    assert result.high < 0 and result.low < result.change < result.high
    assert result.verdict == SAVED
    assert result.quality.status == QUALITY_HELD
    # (1.00 - 0.60) per completed task x 40 completed tasks after
    assert result.period_savings == pytest.approx(16, rel=0.02)
    assert result.monthly_savings == pytest.approx(16 * 30 / (39 / 24), rel=0.02)


def test_same_distribution_is_no_measurable_change(table, make_record):
    before = build_profile(_tasks(make_record, 40, [0.5, 1.0, 1.5]), table)
    after = build_profile(_tasks(make_record, 40, [1.5, 1.0, 0.5], prefix="a"), table)
    result = compare(before, after)
    assert result.low < 0 < result.high
    assert result.verdict == NO_CHANGE


def test_higher_cost_is_reported_as_cost_up(table, make_record):
    before = build_profile(_tasks(make_record, 40, [0.95, 1.0, 1.05]), table)
    after = build_profile(_tasks(make_record, 40, [1.45, 1.5, 1.55], prefix="a"), table)
    assert compare(before, after).verdict == COST_UP


def test_cheaper_but_failing_is_not_a_saving(table, make_record):
    before = build_profile(_tasks(make_record, 60, [1.0]), table)
    after = build_profile(_tasks(make_record, 60, [0.5], failures=20, prefix="a"), table)
    result = compare(before, after)
    assert result.quality.status == QUALITY_DROPPED
    text = render_compare_markdown(result)
    assert "Not a saving" in text
    assert "Saved at the after period's volume" not in text


def test_failures_raise_cost_per_completed_task(table, make_record):
    before = build_profile(_tasks(make_record, 10, [1.0]), table)
    after = build_profile(_tasks(make_record, 10, [1.0], failures=5, prefix="a"), table)
    # Same spend per task, half the tasks complete: twice the cost per completed task.
    assert compare(before, after).change == pytest.approx(1.0)


def test_falls_back_to_cost_per_request_without_tasks(table, make_record):
    before = build_profile([make_record(output_tokens=PER_DOLLAR) for _ in range(5)], table)
    after = build_profile([make_record(output_tokens=PER_DOLLAR // 2) for _ in range(5)], table)
    result = compare(before, after)
    assert result.metric == PER_REQUEST
    assert result.change == pytest.approx(-0.5)
    assert any("No task outcomes are logged" in note for note in result.notes)
    assert any(f"Under {30}" in note for note in result.notes)


def test_aggregated_rows_get_a_point_estimate_only(table, make_record):
    before = build_profile([make_record(output_tokens=10 * PER_DOLLAR, requests=10)], table)
    after = build_profile([make_record(output_tokens=8 * PER_DOLLAR, requests=10)], table)
    result = compare(before, after)
    assert result.change == pytest.approx(-0.2)
    assert result.low is None and result.verdict == SAVED
    assert any("No interval" in note for note in result.notes)
    assert "without an interval" in render_compare_markdown(result)


def test_routes_and_model_mix(table, make_record):
    before = build_profile(
        _tasks(make_record, 20, [1.0], route="support")
        + _tasks(make_record, 20, [2.0], route="summary", prefix="s"), table)
    after = build_profile(
        _tasks(make_record, 20, [0.5], route="support", prefix="a")
        + _tasks(make_record, 20, [2.0], route="summary", prefix="b")
        + [make_record(model="claude-haiku-5-5", output_tokens=1000, route="new-route")], table)
    result = compare(before, after)
    routes = {row.name: row for row in result.by_route}
    assert set(routes) == {"support", "summary"}  # only routes present in both periods
    assert routes["support"].change == pytest.approx(-0.5)
    assert routes["summary"].change == pytest.approx(0.0)
    models = {model: (b, a) for model, b, a in result.model_share}
    assert models["claude-haiku-5-5"][0] == 0.0
    assert models["claude-opus-5-5"][0] == pytest.approx(1.0)


def test_json_rendering_round_trips(table, make_record):
    before = build_profile(_tasks(make_record, 40, [0.9, 1.0, 1.1]), table)
    after = build_profile(_tasks(make_record, 40, [0.6], prefix="a"), table)
    doc = json.loads(render_compare_json(compare(before, after)))
    assert doc["metric"] == PER_TASK
    assert doc["verdict"] == SAVED
    assert len(doc["interval_95"]) == 2
    assert math.isclose(doc["after"]["value_usd"], 0.6, rel_tol=0.01)


def test_cli_compare(tmp_path, capsys):
    def write(name, costs):
        path = tmp_path / name
        lines = [json.dumps({
            "ts": f"2026-12-0{1 + i % 3}T10:00:00Z", "model": "claude-opus-5-5", "route": "support",
            "task_id": f"{name}-{i}", "task_success": True,
            "usage": {"input_tokens": 1000, "output_tokens": int(c * PER_DOLLAR)},
        }) for i, c in enumerate(costs)]
        path.write_text("\n".join(lines), encoding="utf-8")
        return path

    before = write("before.jsonl", [1.0, 1.1, 0.9] * 10)
    after = write("after.jsonl", [0.7, 0.8, 0.6] * 10)
    assert main(["compare", "--before", str(before), "--after", str(after)]) == 0
    text = capsys.readouterr().out
    assert "## Result" in text and "Saved: the whole 95% interval is below zero." in text
    assert main(["compare", "--before", str(before), "--after", str(after), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == SAVED


def test_cli_compare_requires_both_periods(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["compare", "--before", str(tmp_path / "x.jsonl")])
    assert exc.value.code == 2
