"""Cache duration fit, newer models in the same line, the costliest requests and request ids."""

import json
from datetime import UTC, datetime, timedelta

import pytest

from cost_profiler.adapters.langfuse import observation_record
from cost_profiler.adapters.litellm import row_record
from cost_profiler.adapters.openrouter import generation_record
from cost_profiler.adapters.otel import span_record
from cost_profiler.adapters.request_log import MAX_ID_LENGTH, parse_row
from cost_profiler.analyze import build_profile
from cost_profiler.findings import _repriced_total, find_opportunities
from cost_profiler.html_report import render_html
from cost_profiler.models import InputError, UsageRecord
from cost_profiler.pricing import load_price_table
from cost_profiler.report import render_json, render_markdown
from cost_profiler.sizes import costliest_requests

T0 = datetime(2026, 12, 1, 9, tzinfo=UTC)


def _find(profile, prefix):
    return [f for f in find_opportunities(profile) if f.key.startswith(prefix)]


# Cache duration ----------------------------------------------------------------------------

def _sessions(gap, *, long_ttl=False, expired=True, model="claude-opus-5-5", tasks=10, turns=4, prefix=10_000):
    """`tasks` conversations of `turns` turns, `gap` apart. As logged: a turn writes the whole prefix
    when the cache had expired (`expired`), else reads it."""
    write_field = "cache_write_long_tokens" if long_ttl else "cache_write_short_tokens"
    records = []
    for task in range(tasks):
        start = T0 + timedelta(hours=6 * task)
        for turn in range(turns):
            fresh = turn > 0 and not expired
            records.append(UsageRecord(provider="anthropic", model=model, route="chat", task_id=f"t{task}",
                                       start=start + turn * gap, per_request=True, output_tokens=100,
                                       cache_read_tokens=prefix if fresh else 0,
                                       **{write_field: 0 if fresh else prefix}))
    return records


def test_pauses_past_five_minutes_recommend_the_one_hour_cache(table):
    [finding] = _find(build_profile(_sessions(timedelta(minutes=10)), table), "cache-duration:")
    # 5 minutes: every turn writes 10K at $5/M = $0.05, 40 turns = $2.00. 1 hour: first turns
    # write at $8/M ($0.08 x 10), later turns read at $0.20/M ($0.002 x 30) = $0.86.
    assert finding.kind == "free" and finding.savings == pytest.approx(2.00 - 0.86)
    assert finding.key == "cache-duration:claude-opus-5-5:chat" and "1-hour duration would cost less" in finding.title
    assert "30 (100%) came 5 minutes to an hour later and 0 over an hour later" in finding.basis
    assert '"ttl": "1h"' in finding.action and "pre-warming" in finding.action   # Opus 5.5 can keep it warm


def test_keep_warm_advice_only_on_models_the_guide_covers(table):
    [finding] = _find(build_profile(_sessions(timedelta(minutes=10), model="claude-opus-4-8"), table),
                      "cache-duration:")
    assert "pre-warming" not in finding.action


def test_one_hour_cache_on_turns_seconds_apart_recommends_dropping_it(table):
    [finding] = _find(build_profile(_sessions(timedelta(seconds=30), long_ttl=True, expired=False), table),
                      "cache-duration:")
    assert finding.savings == pytest.approx(0.86 - 0.56) and "pays for the 1-hour cache" in finding.title
    assert 'Drop "ttl": "1h"' in finding.action


@pytest.mark.parametrize("records", [
    _sessions(timedelta(seconds=30), expired=False),             # 5 minutes already fits
    _sessions(timedelta(hours=2)),                               # both durations expire; 1 hour writes cost more
    _sessions(timedelta(minutes=10), tasks=6),                   # 18 later turns: too few to judge
    _sessions(timedelta(minutes=10), model="gpt-6.2-sol"),       # no known durations for this provider
])
def test_no_duration_finding(records, table):
    assert not _find(build_profile(records, table), "cache-duration:")


def test_turns_without_time_or_task_are_ignored(table):
    records = [r.model_copy(update={"task_id": None}) for r in _sessions(timedelta(minutes=10))]
    assert not _find(build_profile(records, table), "cache-duration:")


# Newer model in the same line --------------------------------------------------------------

def _calls(model, count=100, uncached=10_000, output=500):
    return [UsageRecord(provider="anthropic", model=model, route="r", per_request=True,
                        uncached_input_tokens=uncached, output_tokens=output) for _ in range(count)]


def test_haiku_4_5_moves_to_haiku_5_5_with_the_tokenizer_allowance(table):
    [finding] = _find(build_profile(_calls("claude-haiku-4-5"), table), "newer-model:")
    # Each call: $0.0125 on Haiku 4.5; on Haiku 5.5 with 1.3x tokens, 13K x $0.10/M + 650 x $0.50/M.
    assert finding.savings == pytest.approx(100 * (0.0125 - 0.001625))
    assert finding.kind == "tradeoff" and "claude-haiku-5-5" in finding.title and "87% less" in finding.title
    assert "1.3x the token counts" in finding.basis and "save 90%" in finding.basis and "900%" in finding.basis


def test_same_tokenizer_states_so(table):
    [finding] = _find(build_profile(_calls("claude-opus-4-8"), table), "newer-model:")
    assert "20% less" in finding.title and "same tokenizer" in finding.basis


def test_cheaper_list_price_eaten_by_more_tokens_is_not_a_saving(table):
    # Opus 4.6 to 5.5: 20% cheaper per token, ~30% more tokens for the same text.
    assert not _find(build_profile(_calls("claude-opus-4-6"), table), "newer-model:")


def test_newer_model_needs_a_share_of_spend(table):
    records = _calls("claude-haiku-4-5", count=1) + _calls("claude-opus-5-5", count=200, uncached=50_000)
    assert not _find(build_profile(records, table), "newer-model:")


def test_more_tokens_can_cross_the_long_context_rate(table):
    profile = build_profile(_calls("claude-haiku-4-5", count=1, uncached=90_000, output=0), table)
    # 117,000 tokens on Haiku 5.5 are over its 100K threshold: $0.50/M instead of $0.10/M.
    assert _repriced_total(profile.priced, "claude-haiku-5-5", profile, 1.3) == pytest.approx(117_000 * 0.5 / 1e6)


def test_every_newer_link_is_priced_and_in_the_same_line(table):
    for key, price in table.models.items():
        if price.newer:
            newer = table.models[price.newer]
            assert newer.provider == price.provider and newer.input <= price.input, key
            assert key.split("-")[1] == price.newer.split("-")[1], key   # opus -> opus, haiku -> haiku


def test_newer_pointing_at_an_unpriced_model_is_rejected(tmp_path):
    path = tmp_path / "prices.json"
    path.write_text(json.dumps({"verified_on": "2026-12-19", "sources": ["mine"], "models": {
        "my-old": {"provider": "acme", "input": 2, "cache_write_short": 2, "cache_write_long": 2, "cache_read": 1,
                   "output": 8, "newer": "my-new"}}}))
    with pytest.raises(InputError, match="'newer' names a model with no price entry: my-old -> my-new"):
        load_price_table(path)


# Costliest requests ------------------------------------------------------------------------

def _priced_requests(count=25):
    return [UsageRecord(provider="anthropic", model="claude-opus-5-5", route="chat", per_request=True,
                        request_id=f"msg_{n:03d}", customer="acct|1", start=T0 + timedelta(minutes=n),
                        uncached_input_tokens=1_000 * (n + 1), output_tokens=10) for n in range(count)]


def test_costliest_requests_are_the_top_ten_costliest_first(table):
    rows = costliest_requests(build_profile(_priced_requests(), table))
    assert [r.request_id for r in rows] == [f"msg_{n:03d}" for n in range(24, 14, -1)]
    assert rows[0].input_tokens == 25_000 and rows[0].route == "chat" and rows[0].start == T0 + timedelta(minutes=24)


def test_costliest_requests_need_enough_single_requests(table):
    assert costliest_requests(build_profile(_priced_requests(19), table)) == []
    bucket = UsageRecord(provider="anthropic", model="claude-opus-5-5", requests=500, uncached_input_tokens=10**8)
    rows = costliest_requests(build_profile(_priced_requests() + [bucket], table))
    assert all(r.request_id for r in rows)   # an aggregate row is not a request


def test_costliest_requests_in_every_output(table):
    profile = build_profile(_priced_requests(), table)
    markdown = render_markdown(profile, [])
    assert "## Costliest requests" in markdown
    assert "| 2026-12-01 09:24:00 | msg_024 | chat | acct\\|1 | claude-opus-5-5 | 25,000 | 10 |" in markdown
    data = json.loads(render_json(profile, []))["costliest_requests"]
    assert data[0]["request_id"] == "msg_024" and data[0]["time"] == "2026-12-01T09:24:00+00:00"
    assert "<h2>Costliest requests</h2>" in render_html(profile, []) and "msg_024" in render_html(profile, [])


# Request ids from each source --------------------------------------------------------------

def test_request_log_reads_the_first_id_it_knows():
    base = {"model": "claude-opus-5-5", "usage": {"input_tokens": 5, "output_tokens": 1}}
    assert parse_row({**base, "id": "msg_1"}).request_id == "msg_1"
    assert parse_row({**base, "id": "row-7", "request_id": "req-7"}).request_id == "req-7"
    assert parse_row({**base, "responseId": "abc"}).request_id == "abc"
    assert parse_row({**base, "id": 42}).request_id == "42"
    assert parse_row({**base, "id": True}).request_id is None and parse_row(base).request_id is None
    assert len(parse_row({**base, "id": "x" * 500}).request_id) == MAX_ID_LENGTH


def test_importers_read_request_ids():
    gen = generation_record({"id": "gen-1", "model": "anthropic/claude-sonnet-4.5", "tokens_prompt": 5,
                             "tokens_completion": 1})
    assert gen.request_id == "gen-1"
    lite = row_record({"request_id": "r1", "spend": 0.1, "model": "claude-opus-5-5", "prompt_tokens": 5,
                       "completion_tokens": 1, "startTime": "2026-12-01T00:00:00Z"})
    assert lite.request_id == "r1"
    obs = observation_record({"id": "obs-1", "type": "GENERATION", "model": "claude-opus-5-5", "traceId": "t",
                              "startTime": "2026-12-01T00:00:00Z", "usageDetails": {"input": 5}})
    assert obs.request_id == "obs-1"
    attrs = [{"key": "gen_ai.request.model", "value": {"stringValue": "claude-opus-5-5"}},
             {"key": "gen_ai.usage.input_tokens", "value": {"intValue": "5"}}]
    span = {"traceId": "t", "spanId": "s9", "startTimeUnixNano": "1764547200000000000", "attributes": attrs}
    assert span_record(span, {}).request_id == "s9"
    with_response = {**span, "attributes": attrs + [{"key": "gen_ai.response.id", "value": {"stringValue": "msg_9"}}]}
    assert span_record(with_response, {}).request_id == "msg_9"
