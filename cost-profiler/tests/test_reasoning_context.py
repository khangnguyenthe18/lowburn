"""Reasoning tokens, OpenAI cache writes, long-context and context-growth findings, spend trend."""

import csv
import json
from datetime import UTC, date, datetime, timedelta

import pytest

from cost_profiler.adapters.langfuse import observation_record
from cost_profiler.adapters.litellm import row_record
from cost_profiler.adapters.otel import span_record
from cost_profiler.adapters.request_log import parse_row
from cost_profiler.analyze import build_profile, spend_trend, trend_values
from cost_profiler.csv_export import write_csvs
from cost_profiler.findings import TRADEOFF, find_opportunities
from cost_profiler.html_report import render_html
from cost_profiler.models import InputError, UsageRecord
from cost_profiler.monitor import WARNING, Settings, run_checks
from cost_profiler.pricing import crosses_long_context, price_record, standard_rate_cost
from cost_profiler.report import render_json, render_markdown

T0 = datetime(2026, 11, 2, 12, tzinfo=UTC)
TODAY = date(2026, 12, 19)


def _find(profile, prefix):
    return [f for f in find_opportunities(profile) if f.key.startswith(prefix)]


# Usage parsing -----------------------------------------------------------------------------

def test_openai_responses_reasoning_and_cache_writes_by_retention():
    record = parse_row({"model": "gpt-6.2-sol", "usage": {
        "input_tokens": 10_000,
        "input_tokens_details": {"cached_tokens": 2_000, "cache_write_tokens": 5_000,
                                 "cache_write_tokens_details": {"ttl_30m_tokens": 3_000, "ttl_12h_tokens": 2_000}},
        "output_tokens": 1_200, "output_tokens_details": {"reasoning_tokens": 900}}})
    assert record.provider == "openai"
    assert (record.uncached_input_tokens, record.cache_read_tokens) == (3_000, 2_000)
    assert (record.cache_write_short_tokens, record.cache_write_long_tokens) == (3_000, 2_000)
    assert (record.output_tokens, record.reasoning_tokens) == (1_200, 900)


def test_openai_writes_without_retention_count_as_30_minute_writes():
    record = parse_row({"model": "gpt-6.2-sol", "usage": {
        "input_tokens": 4_000, "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 3_000},
        "output_tokens": 10}})
    assert (record.uncached_input_tokens, record.cache_write_short_tokens, record.cache_write_long_tokens) == (1_000, 3_000, 0)
    # gpt-6.2-sol bills 30-minute writes at $2.50/M and plain input at $2/M
    cost = price_record(record, _table()).cost
    assert cost.cache_write == pytest.approx(3_000 * 2.5 / 1e6)
    assert cost.uncached_input == pytest.approx(1_000 * 2.0 / 1e6)


def test_openai_chat_reasoning_and_writes():
    record = parse_row({"model": "gpt-6.2-sol", "usage": {
        "prompt_tokens": 3_000, "prompt_tokens_details": {"cached_tokens": 1_000, "cache_write_tokens": 1_500},
        "completion_tokens": 800, "completion_tokens_details": {"reasoning_tokens": 600}}})
    assert (record.uncached_input_tokens, record.cache_read_tokens, record.cache_write_short_tokens) == (500, 1_000, 1_500)
    assert record.reasoning_tokens == 600


def test_older_openai_usage_without_details_is_unchanged():
    record = parse_row({"model": "gpt-4o", "usage": {"prompt_tokens": 100, "completion_tokens": 20}})
    assert (record.uncached_input_tokens, record.cache_write_tokens, record.reasoning_tokens) == (100, 0, 0)


def test_anthropic_thinking_tokens():
    record = parse_row({"model": "claude-opus-5-5", "usage": {
        "input_tokens": 25, "output_tokens": 348, "output_tokens_details": {"thinking_tokens": 312}}})
    assert (record.output_tokens, record.reasoning_tokens) == (348, 312)


def test_gemini_thoughts_are_reasoning_and_output():
    record = parse_row({"model": "gemini-3-pro", "usage": {
        "promptTokenCount": 100, "candidatesTokenCount": 40, "thoughtsTokenCount": 160}})
    assert (record.output_tokens, record.reasoning_tokens) == (200, 160)


def test_flat_reasoning_column_and_its_check():
    record = parse_row({"model": "claude-opus-5-5", "output_tokens": "500", "reasoning_tokens": "300"})
    assert record.reasoning_tokens == 300
    with pytest.raises(ValueError, match="reasoning is part of the output count"):
        parse_row({"model": "claude-opus-5-5", "output_tokens": "100", "reasoning_tokens": "300"})


def test_flat_csv_with_too_many_reasoning_tokens_names_the_line(tmp_path):
    from cost_profiler.adapters import load_file
    path = tmp_path / "log.csv"
    path.write_text("model,output_tokens,reasoning_tokens\nclaude-opus-5-5,100,50\nclaude-opus-5-5,100,300\n")
    with pytest.raises(InputError, match="line 3"):
        load_file(path, "requests")


def test_otel_reasoning_attribute_is_read_and_capped_at_output():
    def span(output, reasoning):
        return {"traceId": "t", "startTimeUnixNano": "1764000000000000000", "attributes": [
            {"key": "gen_ai.request.model", "value": {"stringValue": "gpt-6.2-sol"}},
            {"key": "gen_ai.provider.name", "value": {"stringValue": "openai"}},
            {"key": "gen_ai.usage.input_tokens", "value": {"intValue": "100"}},
            {"key": "gen_ai.usage.output_tokens", "value": {"intValue": str(output)}},
            {"key": "gen_ai.usage.reasoning.output_tokens", "value": {"intValue": str(reasoning)}}]}
    assert span_record(span(50, 30), {}).reasoning_tokens == 30
    assert span_record(span(50, 80), {}).reasoning_tokens == 50


def test_litellm_reasoning_tokens():
    record = row_record({"model": "gpt-6.2-sol", "custom_llm_provider": "openai", "startTime": "2026-12-01T00:00:00Z",
                         "metadata": {"usage_object": {"prompt_tokens": 100, "completion_tokens": 70,
                                                       "completion_tokens_details": {"reasoning_tokens": 50}}}})
    assert (record.output_tokens, record.reasoning_tokens) == (70, 50)


def test_langfuse_reasoning_bucket():
    record = observation_record({"type": "GENERATION", "traceId": "t", "model": "gpt-6.2-sol",
                                 "startTime": "2026-12-01T00:00:00Z",
                                 "usageDetails": {"input": 100, "output": 20, "output_reasoning_tokens": 60}})
    assert (record.output_tokens, record.reasoning_tokens) == (80, 60)


# Reasoning finding -------------------------------------------------------------------------

def _table():
    from cost_profiler.pricing import load_price_table
    return load_price_table()


def _reasoning_rows(n, output, reasoning, *, model="gpt-6.2-sol", provider="openai", route="qa"):
    return [UsageRecord(provider=provider, model=model, route=route, start=T0 + timedelta(minutes=i),
                        end=T0 + timedelta(minutes=i), uncached_input_tokens=1_000, output_tokens=output,
                        reasoning_tokens=reasoning, per_request=True) for i in range(n)]


def test_reasoning_heavy_route_is_a_tradeoff_with_half_its_reasoning_cost(table):
    profile = build_profile(_reasoning_rows(20, 4_000, 3_200), table)
    [finding] = _find(profile, "reasoning:")
    assert finding.kind == TRADEOFF
    assert finding.title == "Reasoning is 80% of output on route 'qa' (gpt-6.2-sol)"
    # 20 x 3,200 reasoning tokens at $10/M, halved
    assert finding.savings == pytest.approx(20 * 3_200 * 10 / 1e6 * 0.5)
    assert "reasons for 3,200 tokens to write 800" in finding.basis
    assert "reasoning.effort" in finding.action


def test_reasoning_action_names_the_provider_setting(table):
    profile = build_profile(_reasoning_rows(20, 4_000, 3_000, model="claude-opus-5-5", provider="anthropic"), table)
    assert "output_config.effort" in _find(profile, "reasoning:")[0].action


@pytest.mark.parametrize("n,reasoning", [(20, 1_500), (9, 3_200)])
def test_reasoning_under_half_or_too_few_requests_is_not_reported(table, n, reasoning):
    assert not _find(build_profile(_reasoning_rows(n, 4_000, reasoning), table), "reasoning:")


def test_profile_and_json_carry_reasoning_tokens(table):
    profile = build_profile(_reasoning_rows(10, 100, 60), table)
    assert profile.total.reasoning_tokens == 600 and profile.total.reasoning_share == pytest.approx(0.6)
    assert json.loads(render_json(profile, []))["total"]["reasoning_tokens"] == 600


# Long context ------------------------------------------------------------------------------

def _sol(input_tokens, *, per_request=True, start=T0):
    return UsageRecord(provider="openai", model="gpt-6.2-sol", uncached_input_tokens=input_tokens,
                       output_tokens=1_000, per_request=per_request, start=start, end=start)


def test_standard_rate_cost_prices_below_the_long_context_tier(table):
    item = price_record(_sol(300_000), table)
    assert crosses_long_context(item.record, item.price)
    assert item.cost.total == pytest.approx(300_000 * 4 / 1e6 + 1_000 * 15 / 1e6)
    assert standard_rate_cost(item, table) == pytest.approx(300_000 * 2 / 1e6 + 1_000 * 10 / 1e6)
    assert not crosses_long_context(_sol(300_000, per_request=False), item.price)


def test_long_context_finding_counts_only_prompts_near_the_threshold(table):
    profile = build_profile([_sol(300_000), _sol(320_000), _sol(600_000), _sol(100_000)], table)
    [finding] = _find(profile, "long-context:")
    assert finding.title == "3 requests on gpt-6.2-sol went over the 272,000-token long-context rate"
    premium = sum(n * 2 / 1e6 + 1_000 * 5 / 1e6 for n in (300_000, 320_000))
    assert finding.savings == pytest.approx(premium)
    assert "counts the 2 within 25%" in finding.basis and finding.kind == TRADEOFF


def test_long_context_far_over_the_threshold_has_no_estimate(table):
    [finding] = _find(build_profile([_sol(600_000)], table), "long-context:")
    assert finding.savings is None and finding.title.startswith("1 request on")


def test_aggregate_rows_never_cross_the_long_context_threshold(table):
    assert not _find(build_profile([_sol(900_000, per_request=False)], table), "long-context:")


# Context growth ----------------------------------------------------------------------------

def _agent_tasks(n_tasks, growth, *, calls=5, route="agent"):
    rows = []
    for task in range(n_tasks):
        for call in range(calls):
            at = T0 + timedelta(hours=task, seconds=30 * call)
            rows.append(UsageRecord(provider="anthropic", model="claude-opus-5-5", route=route, task_id=f"t{task}",
                                    start=at, end=at, uncached_input_tokens=5_000 + growth * call,
                                    output_tokens=300, per_request=True))
    return rows


def test_growing_history_is_reported_with_half_its_cost(table):
    profile = build_profile(_agent_tasks(6, 4_000), table)
    [finding] = _find(profile, "context-growth:")
    assert finding.kind == TRADEOFF
    assert "grows from ~5,000 to ~21,000 tokens" in finding.title
    # carried tokens per task: 4k + 8k + 12k + 16k = 40k at $4/M, six tasks, halved
    assert finding.savings == pytest.approx(6 * 40_000 * 4 / 1e6 * 0.5)
    assert "over 6 tasks of 3+ calls" in finding.basis


@pytest.mark.parametrize("tasks,growth", [(6, 100), (4, 4_000)])
def test_small_growth_or_few_tasks_is_not_reported(table, tasks, growth):
    assert not _find(build_profile(_agent_tasks(tasks, growth), table), "context-growth:")


# Spend trend -------------------------------------------------------------------------------

def _daily(costs, *, model="claude-opus-5-5"):
    """One record a day at noon costing costs[i] dollars of Opus input ($4/M)."""
    return [UsageRecord(provider="anthropic", model=model, start=T0 + timedelta(days=i), end=T0 + timedelta(days=i),
                        uncached_input_tokens=round(cost * 1e6 / 4), per_request=True)
            for i, cost in enumerate(costs)]


RISING = [10 + 0.5 * i + (1 if i % 3 == 0 else -1) for i in range(21)]


def test_rising_trend_with_interval(table):
    trend = spend_trend(build_profile(_daily(RISING), table))
    assert trend.direction == "rising" and trend.days == 19
    assert trend.low > 0 and trend.low <= trend.slope <= trend.high
    assert trend.slope == pytest.approx(0.5, abs=0.1)
    values = trend_values(trend)
    assert len(values) == 19 and values[trend.last_day] == pytest.approx(trend.level)


def test_spike_does_not_make_a_trend_and_short_data_has_none(table):
    flat = [10.0] * 21
    flat[9] = 60.0
    assert spend_trend(build_profile(_daily(flat), table)).direction == "flat"
    assert spend_trend(build_profile(_daily([10.0] * 11), table)) is None


def test_trend_appears_in_markdown_json_csv_and_html(table, tmp_path):
    profile = build_profile(_daily(RISING), table)
    text = render_markdown(profile, [])
    assert "- **Trend:** Daily spend rose about" in text and "a week over 19 whole days" in text
    assert json.loads(render_json(profile, []))["trend"]["direction"] == "rising"
    write_csvs(tmp_path, profile, [])
    with open(tmp_path / "daily.csv", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["trend_usd"] == "" and rows[1]["trend_usd"] != ""
    page = render_html(profile, [])
    assert "<polyline" in page and "Trend over whole days" in page
    flat_page = render_html(build_profile(_daily([10.0] * 21), table), [])
    assert "<polyline" not in flat_page and "No clear trend" in flat_page


def test_check_warns_when_the_trend_passes_the_budget_before_the_average_does(table):
    profile = build_profile(_daily(RISING), table)
    flat_projection = profile.total.cost.total * profile.monthly_factor
    trend = spend_trend(profile)
    budget = (flat_projection + trend.next_30_days) / 2   # between the two projections
    alerts, _ = run_checks(profile, Settings(monthly_budget=budget, alert_at=(1.0,)), today=TODAY)
    [alert] = [a for a in alerts if a.check == "trend"]
    assert alert.level == WARNING and "Daily spend rose" in alert.message
    # once the flat projection is over the budget, the budget alert says it and the trend stays quiet
    alerts, _ = run_checks(profile, Settings(monthly_budget=flat_projection * 0.9, alert_at=(1.0,)), today=TODAY)
    assert not [a for a in alerts if a.check == "trend"]
