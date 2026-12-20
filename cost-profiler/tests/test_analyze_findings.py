from datetime import UTC, datetime, timedelta

import pytest

from cost_profiler.analyze import build_profile
from cost_profiler.findings import FREE, TRADEOFF, Assumptions, find_opportunities

M = 1_000_000
T0 = datetime(2026, 12, 1, tzinfo=UTC)


def _keys(findings):
    return [f.key for f in findings]


def test_totals_hit_rate_and_breakdown(table, make_record):
    records = [
        make_record(uncached_input_tokens=3 * M, cache_read_tokens=M, output_tokens=M, requests=10),
        make_record(model="claude-haiku-5-5", uncached_input_tokens=M, requests=5),
    ]
    profile = build_profile(records, table)
    assert profile.total.requests == 15
    assert profile.total.cache_hit_rate == pytest.approx(1 / 5)
    assert list(profile.by_model) == ["claude-opus-5-5", "claude-haiku-5-5"]  # sorted by spend
    assert profile.by_model["claude-opus-5-5"].cost.total == pytest.approx(12 + 0.2 + 20)


def test_monthly_factor_needs_a_full_day(table, make_record):
    week = build_profile([make_record(start=T0, end=T0 + timedelta(days=7), output_tokens=M)], table)
    assert week.monthly_factor == pytest.approx(30 / 7)
    hour = build_profile([make_record(start=T0, end=T0 + timedelta(hours=1))], table)
    assert hour.monthly_factor is None
    undated = build_profile([make_record()], table)
    assert undated.days is None and undated.monthly_factor is None


def test_unpriced_models_are_counted_not_guessed(table, make_record):
    profile = build_profile([make_record(model="mistral-large-3", provider="mistral", requests=4,
                                         output_tokens=M)], table)
    assert profile.unpriced == {"mistral-large-3": 4}
    assert profile.total.cost.total == 0


def test_cost_per_completed_task_includes_failures(table, make_record):
    records = [
        make_record(task_id="a", output_tokens=M),                       # $20
        make_record(task_id="a", output_tokens=M, task_success=True),    # $20
        make_record(task_id="b", output_tokens=M, task_success=False),   # $20
        make_record(task_id="c", output_tokens=M),                       # $20, no outcome
        make_record(output_tokens=M),                                    # not a task
    ]
    tasks = build_profile(records, table).tasks
    assert (tasks.tasks, tasks.succeeded, tasks.failed, tasks.unknown) == (3, 1, 1, 1)
    assert tasks.total_cost == pytest.approx(80)
    assert tasks.failed_cost == pytest.approx(20)
    assert tasks.cost_per_completed_task == pytest.approx(80)


def test_no_task_ids_means_no_task_stats(table, make_record):
    assert build_profile([make_record(output_tokens=1)], table).tasks is None


def test_notes_for_priority_tier_and_haiku_aggregates(table, make_record):
    profile = build_profile([
        make_record(priority_tier=True, output_tokens=1),
        make_record(model="claude-haiku-5-5", output_tokens=1),
    ], table)
    assert any("Priority Tier" in n for n in profile.notes)
    [note] = [n for n in profile.notes if "aggregate rows" in n]
    assert note.startswith("claude-haiku-5-5 aggregate rows are priced at the standard rate; prompts over 100,000")
    assert "(5.0x input)" in note
    gpt = build_profile([make_record(provider="openai", model="gpt-5.4", uncached_input_tokens=10)], table)
    assert any(n.startswith("gpt-5.4 aggregate rows") and "272,000" in n for n in gpt.notes)
    per_request = build_profile([make_record(model="claude-haiku-5-5", output_tokens=1, per_request=True)], table)
    assert not any("aggregate rows" in n for n in per_request.notes)


def test_low_cache_hit_estimate(table, make_record):
    profile = build_profile([make_record(uncached_input_tokens=10 * M)], table)
    finding = next(f for f in find_opportunities(profile, Assumptions(target_cache_hit=0.7))
                   if f.key.startswith("cache-hit"))
    # 7M tokens move from $4/M to $0.20/M.
    assert finding.savings == pytest.approx(7 * (4 - 0.2))
    assert finding.kind == FREE


def test_healthy_cache_gives_no_cache_finding(table, make_record):
    profile = build_profile([make_record(uncached_input_tokens=M, cache_read_tokens=9 * M,
                                         cache_write_short_tokens=M // 10)], table)
    assert not [k for k in _keys(find_opportunities(profile)) if k.startswith("cache")]


def test_unread_cache_writes_report_the_premium(table, make_record):
    profile = build_profile([make_record(cache_write_short_tokens=M, cache_write_long_tokens=M)], table)
    finding = next(f for f in find_opportunities(profile) if f.key.startswith("cache-writes"))
    assert finding.savings == pytest.approx((5 - 4) + (8 - 4))


def test_batch_ignores_batched_and_fast_traffic(table, make_record):
    profile = build_profile([
        make_record(route="nightly", output_tokens=M),
        make_record(route="done", output_tokens=M, batch=True),
        make_record(route="live", output_tokens=M, fast=True),
    ], table)
    batch = [f for f in find_opportunities(profile) if f.key.startswith("batch")]
    assert _keys(batch) == ["batch:nightly"]
    assert batch[0].savings == pytest.approx(10)


def test_unrouted_traffic_gets_no_batch_dollar_figure(table, make_record):
    profile = build_profile([make_record(output_tokens=10 * M)], table)
    [batch] = [f for f in find_opportunities(profile) if f.key.startswith("batch")]
    assert batch.key == "batch:unsegmented"
    assert batch.savings is None


def test_mixing_aggregates_and_request_logs_warns(table, make_record):
    profile = build_profile([make_record(per_request=True), make_record(per_request=False)], table)
    assert any("double count" in n for n in profile.notes)
    single = build_profile([make_record(per_request=True)], table)
    assert not any("double count" in n for n in single.notes)


def test_output_heavy_and_failed_tasks_and_ordering(table, make_record):
    profile = build_profile([
        make_record(task_id="x", task_success=False, output_tokens=M, uncached_input_tokens=M),
        make_record(task_id="y", task_success=True, output_tokens=M),
    ], table)
    findings = find_opportunities(profile)
    keys = _keys(findings)
    assert "output:claude-opus-5-5" in keys
    assert "failed-tasks" in keys
    assert keys[-1] == "model-mix:claude-opus-5-5"  # unestimated tradeoff sorts last
    kinds = [f.kind for f in findings]
    assert kinds == sorted(kinds, key=lambda k: k != FREE)  # all free before any tradeoff
    assert TRADEOFF in kinds


def test_empty_profile_has_no_findings(table):
    assert find_opportunities(build_profile([], table)) == []
