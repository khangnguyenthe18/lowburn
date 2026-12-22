import json
import random
import time
from datetime import UTC, datetime, timedelta

import pytest

from cost_profiler.adapters.request_log import parse_row
from cost_profiler.analyze import build_profile, unusual_days
from cost_profiler.cli import main
from cost_profiler.findings import (
    FREE,
    RETRY_WINDOW_SECONDS,
    TRADEOFF,
    Assumptions,
    _long_loops,
    _repeat_calls,
    _resent,
    find_opportunities,
)
from cost_profiler.models import InputError
from cost_profiler.report import render_json, render_markdown

T0 = datetime(2026, 12, 1, tzinfo=UTC)
M = 1_000_000


# Customers ------------------------------------------------------------------------------

@pytest.mark.parametrize("key", ["customer", "customer_id", "user", "user_id", "end_user", "tenant", "tenant_id"])
def test_request_log_reads_customer_from_common_keys(key):
    record = parse_row({"model": "claude-opus-5-5", key: "acme", "usage": {"input_tokens": 1}})
    assert record.customer == "acme"


def test_blank_customer_is_none():
    assert parse_row({"model": "claude-opus-5-5", "user_id": "", "usage": {"input_tokens": 1}}).customer is None


def test_spend_by_customer_and_top_decile(table, make_record):
    # Customer c0 costs $10, the other 19 cost $1 each: top 10% (2 customers) = 11 / 29.
    records = [make_record(customer="c0", output_tokens=M // 2)]
    records += [make_record(customer=f"c{i}", output_tokens=M // 20) for i in range(1, 20)]
    profile = build_profile(records, table)
    assert list(profile.by_customer)[0] == "c0"
    assert profile.top_customer_decile_share == pytest.approx(11 / 29)
    text = render_markdown(profile, [])
    assert "## Spend by customer" in text and "Customer (top 10)" in text


def test_decile_needs_ten_customers(table, make_record):
    profile = build_profile([make_record(customer=f"c{i}", output_tokens=1) for i in range(9)], table)
    assert profile.top_customer_decile_share is None


# Unusual days ---------------------------------------------------------------------------

def _daily(make_record, dollars_by_day):
    return [make_record(output_tokens=int(d * 50_000), start=T0 + timedelta(days=i),
                        end=T0 + timedelta(days=i), route="search")
            for i, d in enumerate(dollars_by_day)]


def test_spike_day_is_flagged(table, make_record):
    profile = build_profile(_daily(make_record, [10, 11, 9, 10, 12, 10, 50, 10, 9, 11]), table)
    spikes = unusual_days(profile)
    assert [s.day for s in spikes] == [(T0 + timedelta(days=6)).date()]
    assert spikes[0].ratio_to_median == pytest.approx(5.0)
    assert spikes[0].top_route == "search"
    assert "## Unusual days" in render_markdown(profile, [])
    assert json.loads(render_json(profile, []))["unusual_days"][0]["spend_usd"] == pytest.approx(50)


def test_no_spikes_under_a_week_or_on_flat_traffic(table, make_record):
    assert unusual_days(build_profile(_daily(make_record, [10, 50, 10, 10, 10, 10]), table)) == []
    assert unusual_days(build_profile(_daily(make_record, [10, 12, 9, 11, 10, 13, 9, 10]), table)) == []


# Repeat calls ---------------------------------------------------------------------------

def _call(make_record, task, seconds, prompt, out=1000):
    at = T0 + timedelta(seconds=seconds)
    return make_record(task_id=task, uncached_input_tokens=prompt, output_tokens=out, start=at, end=at,
                       per_request=True)


def test_identical_prompts_in_a_task_are_repeats(table, make_record):
    records = [
        _call(make_record, "a", 0, 5000), _call(make_record, "a", 10, 5000), _call(make_record, "a", 20, 5000),
        _call(make_record, "b", 0, 5000), _call(make_record, "b", 30, 5000),
    ]
    finding = _repeat_calls(build_profile(records, table))
    assert finding.kind == FREE
    assert finding.title.startswith("3 calls in 2 tasks")
    one_call = build_profile(records[:1], table).total.cost.total
    assert finding.savings == pytest.approx(3 * one_call)


def test_growing_prompts_and_slow_resends_are_not_repeats(table, make_record):
    growing = [_call(make_record, "a", i * 5, 5000 + i * 800) for i in range(6)]
    slow = [_call(make_record, "b", 0, 5000), _call(make_record, "b", 600, 5000)]
    assert _repeat_calls(build_profile(growing + slow, table)) is None


# Long loops -----------------------------------------------------------------------------

def test_task_far_above_route_median_is_a_long_loop(table, make_record):
    records = []
    for task in range(11):
        records += [make_record(task_id=f"t{task}", route="agent", uncached_input_tokens=1000 + i)
                    for i in range(3)]
    records += [make_record(task_id="runaway", route="agent", uncached_input_tokens=1000 + i)
                for i in range(15)]
    findings = _long_loops(build_profile(records, table))
    assert len(findings) == 1
    loop = findings[0]
    assert loop.kind == TRADEOFF and loop.key == "long-loops:agent"
    assert "median 3" in loop.title and "these 15+" in loop.title
    assert loop.savings > 0


def test_routes_with_few_tasks_are_skipped(table, make_record):
    records = [make_record(task_id=f"t{i}", route="agent", requests=1) for i in range(5)]
    records += [make_record(task_id="big", route="agent", uncached_input_tokens=i + 1) for i in range(30)]
    assert _long_loops(build_profile(records, table)) == []


# Reprice --------------------------------------------------------------------------------

def test_reprice_shows_cheaper_model_as_tradeoff(table, make_record):
    profile = build_profile([make_record(uncached_input_tokens=M, output_tokens=M)], table)
    findings = find_opportunities(profile, Assumptions(reprice={"claude-opus-5-5": "claude-haiku-5-5"}))
    repriced = [f for f in findings if f.key.startswith("reprice:")]
    assert len(repriced) == 1
    assert repriced[0].kind == TRADEOFF
    assert repriced[0].savings > 0 and "less than on claude-opus-5-5" in repriced[0].title


def test_reprice_to_dearer_model_has_no_savings(table, make_record):
    profile = build_profile([make_record(model="claude-haiku-5-5", output_tokens=M)], table)
    finding = [f for f in find_opportunities(profile, Assumptions(reprice={"claude-haiku-5-5": "claude-opus-5-5"}))
               if f.key.startswith("reprice:")][0]
    assert finding.savings is None and "more than" in finding.title


def test_reprice_unknown_model_is_an_input_error(table, make_record):
    profile = build_profile([make_record(output_tokens=M)], table)
    with pytest.raises(InputError):
        find_opportunities(profile, Assumptions(reprice={"claude-opus-5-5": "no-such-model"}))


def test_cli_reprice_flag(examples, capsys):
    assert main(["report", str(examples / "requests.jsonl"),
                 "--reprice", "claude-opus-5-5=claude-sonnet-5-5"]) == 0
    assert "The same tokens on claude-sonnet-5-5" in capsys.readouterr().out
    assert main(["report", str(examples / "requests.jsonl"), "--reprice", "nonsense"]) == 2


# Repeated prompts are looked up, not compared pairwise -----------------------------------------

def _resent_by_comparing_all(calls):
    """What _resent must find, written the slow and obvious way."""
    def same_prompt(a, b):
        if a.model != b.model:
            return False
        if a.prompt_blocks and b.prompt_blocks:
            return (a.prompt_bytes, a.prompt_blocks) == (b.prompt_bytes, b.prompt_blocks)
        return bool(b.total_input_tokens) and a.total_input_tokens == b.total_input_tokens

    def close(a, b):
        return a.start is None or b.start is None or abs((b.start - a.start).total_seconds()) <= RETRY_WINDOW_SECONDS

    calls = sorted(calls, key=lambda p: (p.record.start is None, p.record.start.timestamp() if p.record.start else 0.0))
    return [item for i, item in enumerate(calls)
            if any(same_prompt(e.record, item.record) and close(e.record, item.record) for e in calls[:i])]


def test_resent_prompts_are_the_ones_a_full_comparison_finds(table, make_record):
    rng = random.Random(7)
    found = 0
    for _ in range(300):
        records = [make_record(
            model=rng.choice(["claude-opus-5-5", "claude-sonnet-5-5"]), task_id="t",
            start=None if rng.random() < 0.15 else T0 + timedelta(seconds=rng.randint(0, 400)),
            uncached_input_tokens=(tokens := rng.choice([0, 100, 200])), prompt_bytes=tokens * 4 or None,
            prompt_blocks=rng.choice([(), ("a", "b"), ("a", "c")]),
        ) for _ in range(rng.randint(2, 14))]
        priced = build_profile(records, table).priced
        resent = _resent(priced)
        assert [id(item) for item in resent] == [id(item) for item in _resent_by_comparing_all(priced)]
        found += len(resent)
    assert found > 100      # the cases above do contain repeats


def test_one_long_task_does_not_slow_the_report_down(table, make_record):
    """Comparing every pair of these calls takes minutes."""
    records = [make_record(task_id="session", start=T0 + timedelta(seconds=i), uncached_input_tokens=1000 + i) for i in range(30_000)]
    profile = build_profile(records, table)
    started = time.perf_counter()
    assert _repeat_calls(profile) is None
    assert time.perf_counter() - started < 10
