"""Gemini support: usage parsing, prices, dated price changes and caching advice."""

import json
from datetime import UTC, datetime

import pytest

from cost_profiler.adapters import load_file
from cost_profiler.adapters.request_log import parse_row
from cost_profiler.adapters.usage_shapes import gemini_tokens
from cost_profiler.analyze import build_profile
from cost_profiler.findings import find_opportunities
from cost_profiler.pricing import price_record

M = 1_000_000

SDK_USAGE = {  # GenerateContentResponseUsageMetadata.model_dump(exclude_none=True)
    "prompt_token_count": 5000,
    "cached_content_token_count": 4096,
    "candidates_token_count": 200,
    "thoughts_token_count": 300,
    "total_token_count": 5500,
}


def test_sdk_usage_splits_cached_and_counts_thinking_as_output():
    record = parse_row({"model": "gemini-4-hydrogen", "usage": SDK_USAGE})
    assert record.provider == "google"
    assert record.uncached_input_tokens == 5000 - 4096
    assert record.cache_read_tokens == 4096
    assert record.cache_write_tokens == 0
    assert record.output_tokens == 200 + 300
    assert record.per_request


def test_rest_camel_case_and_resource_name():
    usage = {"promptTokenCount": 1200, "candidatesTokenCount": 40, "totalTokenCount": 1240}
    record = parse_row({"model": "models/gemini-3.8-flash", "usage": json.dumps(usage)})
    assert record.provider == "google"
    assert record.model == "gemini-3.8-flash"
    assert (record.uncached_input_tokens, record.cache_read_tokens, record.output_tokens) == (1200, 0, 40)


def test_tool_use_prompt_tokens_are_billed_as_input():
    tokens = gemini_tokens({"prompt_token_count": 100, "tool_use_prompt_token_count": 50,
                            "cached_content_token_count": 20})
    assert tokens["uncached_input_tokens"] == 130
    assert tokens["cache_read_tokens"] == 20


def test_missing_and_null_fields_count_as_zero():
    tokens = gemini_tokens({"prompt_token_count": 10, "candidates_token_count": None})
    assert tokens == {"uncached_input_tokens": 10, "cache_read_tokens": 0, "output_tokens": 0,
                      "reasoning_tokens": 0}


@pytest.mark.parametrize("given", ["gemini", "Google", "google-ai"])
def test_provider_aliases(given):
    record = parse_row({"model": "gemini-4-neon", "provider": given, "usage": SDK_USAGE})
    assert record.provider == "google"


def test_provider_guessed_from_model_for_flat_rows():
    record = parse_row({"model": "gemini-3.1-flash-lite", "uncached_input_tokens": 10})
    assert record.provider == "google"
    assert record.uncached_input_tokens == 10


def test_anthropic_and_openai_rows_unchanged():
    claude = parse_row({"model": "claude-opus-5-5", "usage": {"input_tokens": 7, "output_tokens": 3}})
    openai = parse_row({"model": "gpt-5.1", "usage": {"prompt_tokens": 9, "completion_tokens": 1}})
    assert (claude.provider, claude.uncached_input_tokens) == ("anthropic", 7)
    assert (openai.provider, openai.uncached_input_tokens) == ("openai", 9)


def test_hydrogen_price_with_cache_read(table):
    priced = price_record(parse_row({"model": "gemini-4-hydrogen", "usage": SDK_USAGE}), table)
    assert priced.price_key == "gemini-4-hydrogen"
    assert priced.cost.uncached_input == pytest.approx(904 * 1.50 / M)
    assert priced.cost.cache_read == pytest.approx(4096 * 0.075 / M)
    assert priced.cost.cache_write == 0
    assert priced.cost.output == pytest.approx(500 * 7.50 / M)


def test_pro_preview_long_context_tier(table):
    small = parse_row({"model": "gemini-3.1-pro-preview", "usage": {"prompt_token_count": 200_000}})
    large = parse_row({"model": "gemini-3.1-pro-preview-customtools",
                       "usage": {"prompt_token_count": 200_001}})
    assert price_record(small, table).cost.uncached_input == pytest.approx(200_000 * 2.0 / M)
    assert price_record(large, table).cost.uncached_input == pytest.approx(200_001 * 4.0 / M)


def test_batch_discount_applies(table):
    record = parse_row({"model": "gemini-3.8-flash", "batch": "true", "usage": {"prompt_token_count": M}})
    assert price_record(record, table).cost.total == pytest.approx(0.75 * 0.5)


def test_traffic_after_an_announced_change_uses_the_new_rates(table):
    before = parse_row({"model": "gemini-3.8-flash", "ts": "2026-12-31T23:00:00Z", "usage": SDK_USAGE})
    after = parse_row({"model": "gemini-3.8-flash", "ts": "2027-01-01T08:00:00Z", "usage": SDK_USAGE})
    undated = parse_row({"model": "gemini-3.8-flash", "usage": SDK_USAGE})
    old, new = price_record(before, table), price_record(after, table)
    assert old.notes == [] and new.notes == [] and price_record(undated, table).notes == []
    assert new.cost.total == pytest.approx(2 * old.cost.total)   # input, cache reads and output all double
    assert new.price.input == 1.5 and old.price.input == 0.75


def test_note_when_traffic_is_after_a_change_with_no_new_rates(table):
    listed = table.models["gemini-3.8-flash"].model_copy(update={"changes": []})
    bare = table.model_copy(update={"models": {**table.models, "gemini-3.8-flash": listed}})
    after = parse_row({"model": "gemini-3.8-flash", "ts": "2027-01-01T08:00:00Z", "usage": SDK_USAGE})
    note = price_record(after, bare).notes
    assert len(note) == 1 and "2026-12-31" in note[0]


def test_models_without_a_change_date_never_get_the_note(table, make_record):
    record = make_record(model="gemini-3.1-flash-lite", provider="google", output_tokens=10,
                         start=datetime(2030, 1, 1, tzinfo=UTC), end=datetime(2030, 1, 1, tzinfo=UTC))
    assert price_record(record, table).notes == []


def test_low_cache_finding_gives_gemini_advice(table, make_record):
    records = [make_record(model="gemini-4-hydrogen", provider="google", uncached_input_tokens=10 * M,
                           output_tokens=M // 10, requests=100)]
    finding = next(f for f in find_opportunities(build_profile(records, table))
                   if f.key == "cache-hit:gemini-4-hydrogen")
    assert "4,096" in finding.action
    assert "breakpoint" not in finding.action
    # Moving 70% of input to cache reads at 95% off.
    assert finding.savings == pytest.approx(7 * 1.50 * (1 - 0.075 / 1.50))


def test_low_cache_finding_keeps_claude_advice(table, make_record):
    records = [make_record(uncached_input_tokens=10 * M, requests=100)]
    finding = next(f for f in find_opportunities(build_profile(records, table))
                   if f.key == "cache-hit:claude-opus-5-5")
    assert "breakpoint" in finding.action


def test_jsonl_log_of_gemini_calls_loads(tmp_path):
    path = tmp_path / "calls.jsonl"
    rows = [{"ts": "2026-12-16T10:00:00Z", "model": "gemini-4-hydrogen", "provider": "google",
             "route": "free-wins", "task_id": "t1", "task_success": True, "usage": SDK_USAGE}] * 2
    path.write_text("\n".join(json.dumps(r) for r in rows), "utf-8")
    records = load_file(path)
    assert len(records) == 2
    assert {r.provider for r in records} == {"google"}
    assert records[0].cache_read_tokens == 4096


# Caching minimum: requests under it cannot read the cache, so they earn no estimate.


def _requests(make_record, model, *prompt_sizes):
    return [make_record(model=model, provider="google", uncached_input_tokens=size, output_tokens=100,
                        requests=1, per_request=True) for size in prompt_sizes]


def _cache_finding(table, records, model="gemini-4-hydrogen"):
    findings = find_opportunities(build_profile(records, table))
    return next((f for f in findings if f.key == f"cache-hit:{model}"), None)


def test_gemini_minimums_in_price_table(table):
    assert table.lookup("gemini-4-hydrogen")[1].min_cache_tokens == 4096
    assert table.lookup("gemini-3.1-flash-lite")[1].min_cache_tokens == 4096
    assert table.lookup("gemini-2.5-flash-lite")[1].min_cache_tokens == 2048
    assert table.lookup("claude-opus-5-5")[1].min_cache_tokens is None


def test_no_estimate_when_every_prompt_is_under_the_minimum(table, make_record):
    finding = _cache_finding(table, _requests(make_record, "gemini-4-hydrogen", 1900, 3019, 4095))
    assert finding.savings is None
    assert "cannot apply" in finding.title and "4,096" in finding.title
    assert "4,095" in finding.basis  # the longest prompt


def test_estimate_counts_only_prompts_at_or_over_the_minimum(table, make_record):
    records = _requests(make_record, "gemini-4-hydrogen", 2000, 4096, 10_000)
    finding = _cache_finding(table, records)
    eligible = 4096 + 10_000
    assert finding.savings == pytest.approx(0.7 * eligible * 1.50 / M * (1 - 0.075 / 1.50))
    assert "4,096+" in finding.basis and f"{eligible / 16_096:.0%}" in finding.basis
    assert "aggregate" not in finding.basis


def test_cached_eligible_traffic_raises_no_finding(table, make_record):
    records = _requests(make_record, "gemini-4-hydrogen", 2000)
    records.append(make_record(model="gemini-4-hydrogen", provider="google", uncached_input_tokens=1000,
                               cache_read_tokens=9000, requests=1, per_request=True))
    assert _cache_finding(table, records) is None


def test_aggregate_rows_keep_an_estimate_with_a_caveat(table, make_record):
    records = [make_record(model="gemini-4-hydrogen", provider="google", uncached_input_tokens=10 * M,
                           requests=100)]
    finding = _cache_finding(table, records)
    assert finding.savings == pytest.approx(7 * 1.50 * (1 - 0.075 / 1.50))
    assert "aggregate rows count as eligible" in finding.basis


def test_gemini_2_5_uses_its_own_minimum(table, make_record):
    finding = _cache_finding(table, _requests(make_record, "gemini-2.5-flash-lite", 3000),
                             model="gemini-2.5-flash-lite")
    assert finding.savings is not None and finding.savings > 0
    assert "2,048+" in finding.action


def test_override_without_a_minimum_falls_back_to_all_traffic(table, make_record):
    price = table.models["gemini-4-hydrogen"].model_copy(update={"min_cache_tokens": None})
    custom = table.model_copy(update={"models": {**table.models, "gemini-4-hydrogen": price}})
    finding = _cache_finding(custom, _requests(make_record, "gemini-4-hydrogen", 1000))
    assert finding.savings == pytest.approx(0.7 * 1000 * 1.50 / M * (1 - 0.075 / 1.50))
    assert "a minimum number of" in finding.action


def test_claude_estimate_is_unchanged_by_prompt_size(table, make_record):
    records = [make_record(uncached_input_tokens=1000, requests=1, per_request=True)]
    finding = _cache_finding(table, records, model="claude-opus-5-5")
    assert finding.savings == pytest.approx(0.7 * 1000 * 4.0 / M * (1 - 0.20 / 4.0))
    assert "caching minimum" not in finding.basis
