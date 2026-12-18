import json

import pytest

from cost_profiler.models import InputError
from cost_profiler.pricing import load_price_table, price_record

M = 1_000_000


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("claude-opus-5-5", "claude-opus-5-5"),
        ("claude-opus-5", "claude-opus-5"),
        ("claude-haiku-4-5-20251001", "claude-haiku-4-5"),
        ("claude-opus-4-8", "claude-opus-4-8"),
        ("claude-opus-4-20250514", "claude-opus-4"),
        ("claude-opus-4-5@20251101", "claude-opus-4-5"),
    ],
)
def test_lookup_resolves_exact_and_suffixed_ids(table, model, expected):
    key, _ = table.lookup(model)
    assert key == expected


@pytest.mark.parametrize("model", ["gpt-5.1", "claude-opus-45", "", "anthropic.claude-opus-5-5"])
def test_lookup_rejects_unknown_or_non_boundary_ids(table, model):
    assert table.lookup(model) is None


def test_every_token_type_priced_at_list_rate(table, make_record):
    record = make_record(uncached_input_tokens=M, cache_read_tokens=M, cache_write_short_tokens=M,
                         cache_write_long_tokens=M, output_tokens=M)
    cost = price_record(record, table).cost
    assert cost.uncached_input == pytest.approx(4.0)
    assert cost.cache_read == pytest.approx(0.20)
    assert cost.cache_write == pytest.approx(5.0 + 8.0)
    assert cost.output == pytest.approx(20.0)
    assert cost.total == pytest.approx(37.2)


def test_batch_halves_every_component(table, make_record):
    record = make_record(uncached_input_tokens=M, cache_read_tokens=M, output_tokens=M, batch=True)
    assert price_record(record, table).cost.total == pytest.approx((4.0 + 0.2 + 20.0) / 2)


def test_fast_mode_scales_input_side_and_output(table, make_record):
    record = make_record(uncached_input_tokens=M, cache_read_tokens=M, output_tokens=M, fast=True)
    cost = price_record(record, table).cost
    assert cost.uncached_input == pytest.approx(8.0)
    assert cost.cache_read == pytest.approx(0.40)
    assert cost.output == pytest.approx(40.0)


def test_fast_mode_without_price_falls_back_with_note(table, make_record):
    record = make_record(model="claude-sonnet-5-5", output_tokens=M, fast=True)
    priced = price_record(record, table)
    assert priced.cost.output == pytest.approx(10.0)
    assert any("fast-mode" in note for note in priced.notes)


def test_us_only_multiplier_applies_only_where_listed(table, make_record):
    newer = price_record(make_record(output_tokens=M, us_only=True), table)
    older = price_record(make_record(model="claude-haiku-4-5", output_tokens=M, us_only=True), table)
    assert newer.cost.output == pytest.approx(22.0)
    assert older.cost.output == pytest.approx(5.0)


@pytest.mark.parametrize(
    ("tokens", "per_request", "expected_rate"),
    [
        (150_000, True, 0.50),   # over the threshold: long-context rate
        (100_000, True, 0.10),   # exactly at the threshold is not "over"
        (150_000, False, 0.10),  # aggregates cannot be split, base rate
    ],
)
def test_haiku_5_5_long_context_pricing(table, make_record, tokens, per_request, expected_rate):
    record = make_record(model="claude-haiku-5-5", uncached_input_tokens=tokens, per_request=per_request)
    assert price_record(record, table).cost.uncached_input == pytest.approx(tokens * expected_rate / M)


def test_long_context_counts_cache_tokens_toward_threshold(table, make_record):
    record = make_record(model="claude-haiku-5-5", uncached_input_tokens=10_000,
                         cache_read_tokens=95_000, per_request=True)
    assert price_record(record, table).cost.cache_read == pytest.approx(95_000 * 0.05 / M)


def test_web_search_charged_per_thousand(table, make_record):
    assert price_record(make_record(web_search_requests=1000), table).cost.web_search == pytest.approx(10.0)


def test_unknown_model_is_not_priced(table, make_record):
    assert price_record(make_record(model="mystery-1"), table) is None


def test_user_pricing_file_adds_models(tmp_path, make_record):
    path = tmp_path / "prices.json"
    path.write_text(json.dumps({
        "verified_on": "2026-12-16", "sources": ["test"],
        "models": {"gpt-test": {"provider": "openai", "input": 1, "cache_write_short": 1,
                                "cache_write_long": 1, "cache_read": 0.1, "output": 2}},
    }))
    merged = load_price_table(path)
    assert merged.lookup("gpt-test") is not None
    assert merged.lookup("claude-opus-5-5") is not None


def test_invalid_pricing_file_raises_input_error(tmp_path):
    path = tmp_path / "prices.json"
    path.write_text('{"models": {}}')
    with pytest.raises(InputError, match="invalid pricing file"):
        load_price_table(path)
