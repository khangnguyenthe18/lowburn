"""The HTML savings statement and the cost-per-request spread."""

import json
import re

import pytest

from cost_profiler.analyze import build_profile
from cost_profiler.cli import main
from cost_profiler.compare import compare
from cost_profiler.compare_html import _ticks, render_compare_html
from cost_profiler.compare_report import render_compare_markdown
from cost_profiler.html_report import render_html
from cost_profiler.models import UsageRecord
from cost_profiler.report import render_json, render_markdown
from cost_profiler.sizes import ALL_ROUTES, cost_spread

OPUS_INPUT = 250_000          # input tokens that cost $1 on claude-opus-5-5


def _task(name, dollars, success=True, route="agent"):
    return UsageRecord(provider="anthropic", model="claude-opus-5-5", route=route, task_id=name, task_success=success,
                       per_request=True, uncached_input_tokens=int(dollars * OPUS_INPUT))


def _period(prefix, base, count=40, failures=0, route="agent"):
    return [_task(f"{prefix}{i}", base * (1 + 0.1 * (i % 5)), success=i >= failures, route=route) for i in range(count)]


# Savings statement page --------------------------------------------------------------------

def test_a_saving_reads_as_saved_with_its_interval_and_drivers(table):
    c = compare(build_profile(_period("b", 1.0), table), build_profile(_period("a", 0.6), table))
    page = render_compare_html(c, title="Statement <for> Acme", notice="Synthetic data.", home=("./", "Lowburn"),
                               canonical="https://example.com/s?a=1&b=2")
    assert page.startswith("<!DOCTYPE html>") and "<title>Statement &lt;for&gt; Acme</title>" in page
    assert '<p class="verdict saved">Saved: the whole 95% interval is below zero.</p>' in page
    assert 'aria-label="Change -40%, 95% interval' in page
    assert "<h2>What changed spend</h2>" in page and 'aria-label="Change in spend by route' in page
    assert "From cost per request" in page and "<h2>By route</h2>" in page and "<h2>Model mix</h2>" in page
    assert '<p class="notice">Synthetic data.</p>' in page and 'href="https://example.com/s?a=1&amp;b=2"' in page
    # The cost-per-request bar runs left from the zero line, and its label stands left of it.
    assert re.search(r'<div class="move unit" [^>]*><i style="left:20.00%;width:30.00%"></i><span class="left"', page)


def test_cost_up_with_worse_success_is_worse_on_both_counts(table):
    c = compare(build_profile(_period("b", 1.0), table), build_profile(_period("a", 1.5, failures=15), table))
    text = "Worse on both counts: cost went up and task success fell by more than the noise."
    assert text in render_compare_markdown(c) and text in render_compare_html(c)
    assert '<p class="verdict">' in render_compare_html(c)


@pytest.mark.parametrize("lo,hi", [(-0.6, 0.05), (-0.05, 1.3), (-2.5, 0.1)])
def test_axis_ticks_are_round_and_few(lo, hi):
    ticks = _ticks(lo, hi)
    assert 2 <= len(ticks) <= 9 and all(lo <= t <= hi for t in ticks) and 0 in [round(t, 9) for t in ticks]


def test_cli_compare_html(tmp_path, table):
    before, after = tmp_path / "before.jsonl", tmp_path / "after.jsonl"
    for path, base in ((before, 1.0), (after, 0.6)):
        path.write_text("\n".join(json.dumps({"model": "claude-opus-5-5", "task_id": f"t{i}", "task_success": True,
                                              "uncached_input_tokens": int(base * OPUS_INPUT)}) for i in range(5)))
    out = tmp_path / "statement.html"
    assert main(["compare", "--before", str(before), "--after", str(after), "--html", "-o", str(out)]) == 0
    assert "<h1>Savings statement</h1>" in out.read_text(encoding="utf-8")


# Cost per request spread -------------------------------------------------------------------

def _requests(dollars, route="chat"):
    return [UsageRecord(provider="anthropic", model="claude-opus-5-5", route=route, per_request=True,
                        uncached_input_tokens=int(d * OPUS_INPUT)) for d in dollars]


def test_spread_percentiles_and_top_shares(table):
    [row] = cost_spread(build_profile(_requests(range(1, 101)), table))
    assert row.route == "chat" and row.requests == 100
    assert (row.p50, row.p90, row.p99, row.largest) == (pytest.approx(50), pytest.approx(90), pytest.approx(99),
                                                        pytest.approx(100))
    assert row.top1_share == pytest.approx(100 / 5050)
    assert row.top10_share == pytest.approx(sum(range(91, 101)) / 5050)


def test_spread_needs_enough_requests_and_lists_all_routes_first(table):
    assert cost_spread(build_profile(_requests([1.0] * 99), table)) == []
    rows = cost_spread(build_profile(_requests([1.0] * 120) + _requests([2.0] * 40, route="rare"), table))
    assert [r.route for r in rows] == [ALL_ROUTES, "chat"]
    aggregate = UsageRecord(provider="anthropic", model="claude-opus-5-5", requests=500, uncached_input_tokens=OPUS_INPUT)
    assert cost_spread(build_profile([aggregate], table)) == []


def test_spread_in_every_output(table):
    profile = build_profile(_requests(range(1, 101)), table)
    assert "| chat | 100 | $50.00 | $90.00 | $99.00 | $100 | 2% of spend | 19% of spend |" in render_markdown(profile, [])
    assert json.loads(render_json(profile, []))["cost_spread"][0]["p99_usd"] == pytest.approx(99)
    assert "<h2>Cost per request</h2>" in render_html(profile, [])


def test_pages_stay_inside_a_phone_screen(table):
    """Long words (URLs in the price note) wrap, and tables scroll sideways inside their own box."""
    page = render_html(build_profile(_requests([1.0]), table), [])
    assert "overflow-wrap: break-word" in page and ".scroll { overflow-x: auto;" in page
    assert page.count("<table>") == page.count('<div class="scroll"><table>') > 0
