"""Gateway model names, OpenRouter imports and reported cost, tasks per route, customer spikes."""

import json
from datetime import UTC, date, datetime, timedelta

import pytest

from cost_profiler.adapters import detect_format, load_file
from cost_profiler.adapters.litellm import row_record
from cost_profiler.adapters.openrouter import generation_record
from cost_profiler.adapters.request_log import parse_row
from cost_profiler.analyze import build_profile, customer_spikes, reported_cost, tasks_by_route
from cost_profiler.html_report import render_html
from cost_profiler.models import UsageRecord
from cost_profiler.monitor import Settings, run_checks
from cost_profiler.pricing import canonical_model, gateway_of
from cost_profiler.report import render_json, render_markdown

T0 = datetime(2026, 12, 1, 9, tzinfo=UTC)
TODAY = date(2026, 12, 19)


# Model names through clouds and routers ----------------------------------------------------

@pytest.mark.parametrize("raw,key,gateway", [
    ("us.anthropic.claude-sonnet-4-5-20250929-v1:0", "claude-sonnet-4-5", "Amazon Bedrock"),
    ("global.anthropic.claude-opus-4-6-v1", "claude-opus-4-6", "Amazon Bedrock"),
    ("anthropic.claude-haiku-4-5-20251001-v1:0", "claude-haiku-4-5", "Amazon Bedrock"),
    ("arn:aws:bedrock:us-east-1:123456789012:inference-profile/eu.anthropic.claude-opus-4-5-20251101-v1:0",
     "claude-opus-4-5", "Amazon Bedrock"),
    ("bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0", "claude-sonnet-4-5", "Amazon Bedrock"),
    ("claude-opus-4-5@20251101", "claude-opus-4-5", "Google Vertex AI"),
    ("publishers/anthropic/models/claude-sonnet-4-5@20250929", "claude-sonnet-4-5", "Google Vertex AI"),
    ("projects/p/locations/global/publishers/google/models/gemini-3.1-pro-preview", "gemini-3.1-pro-preview",
     "Google Vertex AI"),
    ("vertex_ai/claude-opus-4-5@20251101", "claude-opus-4-5", "Google Vertex AI"),
    ("openrouter/anthropic/claude-opus-4.5:nitro", "claude-opus-4-5", "OpenRouter"),
    ("anthropic/claude-sonnet-4.5", "claude-sonnet-4-5", None),
    ("openai/gpt-4o-2024-11-20", "gpt-4o", None),
    ("GPT-4o", "gpt-4o", None),
])
def test_gateway_names_resolve_to_the_model_price(table, raw, key, gateway):
    assert table.lookup(raw)[0] == key
    assert gateway_of(raw) == gateway


@pytest.mark.parametrize("raw", ["google/gemini-2.5-flash-lite:free", "ft:gpt-4o-2024-08-06:org::abc",
                                 "acme.claude-opus-5-5", "azure/my-deployment"])
def test_names_that_are_not_a_listed_model_stay_unpriced(table, raw):
    assert table.lookup(raw) is None


def test_canonical_model_keeps_plain_names():
    assert canonical_model("claude-opus-5-5") == "claude-opus-5-5"
    assert canonical_model("gemini-3.1-flash-lite") == "gemini-3.1-flash-lite"


def test_gateway_rows_are_priced_grouped_and_noted(table):
    rows = [UsageRecord(provider="anthropic", model=model, uncached_input_tokens=1_000_000)
            for model in ("us.anthropic.claude-opus-5-5-v1:0", "us.anthropic.claude-opus-5-5-v1:0", "claude-opus-5-5")]
    profile = build_profile(rows, table)
    assert list(profile.by_model) == ["claude-opus-5-5"] and profile.total.cost.total == pytest.approx(12.0)
    [note] = [n for n in profile.notes if "Amazon Bedrock" in n]
    assert note.startswith("2 rows went through Amazon Bedrock (from model names like 'us.anthropic.claude-opus-5-5-v1:0')")


def test_haiku_aggregate_note_follows_the_matched_price(table):
    rows = [UsageRecord(provider="anthropic", model="anthropic.claude-haiku-5-5-v1:0", uncached_input_tokens=1_000)]
    assert any("Claude Haiku 5.5 aggregate rows" in note for note in build_profile(rows, table).notes)


# OpenRouter generation stats ---------------------------------------------------------------

GENERATION = {"id": "gen-1", "model": "anthropic/claude-sonnet-4.5", "created_at": "2026-12-01T10:00:00.433273+00:00",
              "tokens_prompt": 11_800, "tokens_completion": 590, "native_tokens_prompt": 12_000,
              "native_tokens_cached": 10_000, "native_tokens_completion": 600, "native_tokens_reasoning": 200,
              "total_cost": 0.0153, "is_byok": False, "finish_reason": "stop", "native_finish_reason": "end_turn",
              "external_user": "acct-9", "session_id": "s-1", "provider_name": "Anthropic", "api_type": "completions",
              "cancelled": False}


def test_generation_record_maps_native_counts_and_charge():
    record = generation_record({"data": GENERATION})
    assert (record.uncached_input_tokens, record.cache_read_tokens, record.output_tokens, record.reasoning_tokens) == (
        2_000, 10_000, 600, 200)
    assert record.customer == "acct-9" and record.task_id == "s-1" and record.finish == "complete"
    assert record.labels == {"gateway": "openrouter", "provider_name": "Anthropic", "api_type": "completions"}
    assert record.reported_usd == pytest.approx(0.0153) and record.provider == "anthropic" and record.per_request


@pytest.mark.parametrize("changes,reported,finish", [
    ({"is_byok": True, "upstream_inference_cost": 0.01}, 0.0253, "complete"),
    ({"is_byok": True}, None, "complete"),                                   # BYOK charge unknown
    ({"total_cost": None, "usage": 0.02}, 0.02, "complete"),
    ({"cancelled": True}, 0.0153, "failed"),
    ({"finish_reason": "length", "native_finish_reason": "max_tokens"}, 0.0153, "truncated"),
])
def test_generation_record_edge_cases(changes, reported, finish):
    record = generation_record({**GENERATION, **changes})
    assert record.reported_usd == (pytest.approx(reported) if reported is not None else None)
    assert record.finish == finish


def test_generation_record_falls_back_to_normalized_counts():
    row = {**GENERATION, "native_tokens_prompt": None, "native_tokens_completion": None, "native_tokens_cached": None}
    record = generation_record(row)
    assert (record.uncached_input_tokens, record.output_tokens) == (11_800, 590)


@pytest.mark.parametrize("content", [
    "\n".join(json.dumps({"data": GENERATION}) for _ in range(2)),
    json.dumps({"data": GENERATION}, indent=2),
    json.dumps([GENERATION, GENERATION]),
])
def test_openrouter_files_are_detected_and_loaded(tmp_path, content):
    path = tmp_path / "generations.json"
    path.write_text(content)
    assert detect_format(path, content) == "openrouter"
    assert all(r.model == "anthropic/claude-sonnet-4.5" for r in load_file(path))


# Reported cost -----------------------------------------------------------------------------

def test_request_log_and_litellm_keep_the_reported_cost():
    usage = {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.002}
    assert parse_row({"model": "anthropic/claude-sonnet-4.5", "usage": usage}).reported_usd == pytest.approx(0.002)
    byok = {**usage, "is_byok": True, "cost_details": {"upstream_inference_cost": 0.003}}
    assert parse_row({"model": "m", "usage": byok}).reported_usd == pytest.approx(0.005)
    assert parse_row({"model": "m", "usage": {**usage, "is_byok": True}}).reported_usd is None
    assert parse_row({"model": "m", "input_tokens": 1, "cost_usd": "0.5"}).reported_usd == pytest.approx(0.5)
    assert parse_row({"model": "m", "input_tokens": 1, "cost_usd": -1}).reported_usd is None
    litellm = row_record({"request_id": "r", "model": "gpt-4o", "spend": 0.04, "prompt_tokens": 10,
                          "completion_tokens": 2, "startTime": "2026-12-01T00:00:00Z"})
    assert litellm.reported_usd == pytest.approx(0.04)


def _reported_profile(table, reported):
    rows = [UsageRecord(provider="anthropic", model="claude-opus-5-5", uncached_input_tokens=1_000_000,
                        reported_usd=reported),
            UsageRecord(provider="anthropic", model="claude-opus-5-5", uncached_input_tokens=1_000_000)]
    return build_profile(rows, table)


@pytest.mark.parametrize("reported,verdict", [(4.05, "within 2% of list price"), (3.0, "25% below list price"),
                                              (5.0, "25% above list price")])
def test_reported_cost_is_compared_with_list_price(table, reported, verdict):
    profile = _reported_profile(table, reported)
    summary = reported_cost(profile)
    assert (summary.requests, summary.list_price, summary.share_of_spend) == (1, pytest.approx(4.0), pytest.approx(0.5))
    markdown = render_markdown(profile, [])
    assert "**Reported by the source:** The input reports its own cost for 1 requests (50% of list-price spend)" in markdown
    assert verdict in markdown and verdict in render_html(profile, [])
    assert json.loads(render_json(profile, []))["reported_cost"]["reported_usd"] == pytest.approx(reported)


def test_no_reported_cost_no_line(table):
    profile = build_profile([UsageRecord(provider="anthropic", model="claude-opus-5-5", uncached_input_tokens=1)], table)
    assert reported_cost(profile) is None and "Reported by the source" not in render_markdown(profile, [])


# Tasks per route ---------------------------------------------------------------------------

def _task_rows(table):
    def row(route, task, dollars, success=None):
        return UsageRecord(provider="anthropic", model="claude-opus-5-5", route=route, task_id=task,
                           task_success=success, uncached_input_tokens=int(dollars * 250_000))
    return build_profile([row("a", "t1", 3), row("b", "t1", 1, True), row("b", "t2", 2, False),
                          row("b", "t3", 3, True)], table)


def test_a_task_belongs_to_the_route_that_carried_most_of_its_cost(table):
    routes = tasks_by_route(_task_rows(table))
    assert list(routes) == ["b", "a"]
    assert (routes["b"].tasks, routes["b"].succeeded, routes["b"].failed) == (2, 1, 1)
    assert routes["b"].total_cost == pytest.approx(5.0) and routes["a"].total_cost == pytest.approx(4.0)
    assert routes["b"].cost_per_completed_task == pytest.approx(5.0)


def test_tasks_per_route_in_every_output(table):
    profile = _task_rows(table)
    markdown = render_markdown(profile, [])
    assert "| b | 2 | 1 | 1 | $2.50 | $5.00 | 56% |" in markdown
    assert json.loads(render_json(profile, []))["tasks_by_route"]["a"]["cost_per_completed_task_usd"] == pytest.approx(4.0)
    assert "<h3>Per route</h3>" in render_html(profile, [])


def test_one_route_gets_no_per_route_table(table):
    rows = [UsageRecord(provider="anthropic", model="claude-opus-5-5", route="a", task_id="t", task_success=True,
                        uncached_input_tokens=1_000)]
    assert "Per route" not in render_markdown(build_profile(rows, table), [])


# Customer spikes ---------------------------------------------------------------------------

def _customer_days(table, spike_dollars, *, days=10, spike_calls=3):
    rows = []
    for day in range(days):
        at = T0 + timedelta(days=day)
        rows.append(UsageRecord(provider="anthropic", model="claude-opus-5-5", customer="big", start=at, end=at,
                                route="chat", uncached_input_tokens=2_500_000))        # $10 a day
        if day == 4:
            rows += [UsageRecord(provider="anthropic", model="claude-opus-5-5", customer="small", start=at, end=at,
                                 route="agent", uncached_input_tokens=int(spike_dollars / spike_calls * 250_000))
                     for _ in range(spike_calls)]
        else:
            rows.append(UsageRecord(provider="anthropic", model="claude-opus-5-5", customer="small", start=at,
                                    end=at, route="chat", uncached_input_tokens=250_000))  # $1 a day
    return build_profile(rows, table)


def test_a_spike_hidden_in_the_daily_total_gets_its_own_alert(table):
    profile = _customer_days(table, 6)
    [spike] = customer_spikes(profile)
    assert (spike.customer, spike.day, spike.requests, spike.top_route) == ("small", date(2026, 12, 5), 3, "agent")
    assert spike.ratio == pytest.approx(6.0)
    alerts, _ = run_checks(profile, Settings(), today=TODAY)
    [alert] = [a for a in alerts if a.check == "customer-spike"]
    assert alert.message.startswith("Customer 'small' spent $6.00 on 2026-12-05, 6.0x their median day ($1.00), with "
                                    "3 requests against a median of 1 (3.0x), so cost per request was about 2.0x usual")
    assert not [a for a in alerts if a.check == "spike"]


def test_customers_behind_an_unusual_day_are_named_in_its_alert(table):
    alerts, _ = run_checks(_customer_days(table, 20), Settings(), today=TODAY)
    [spike] = [a for a in alerts if a.check == "spike"]
    assert spike.message.endswith("Customers far above their usual day: small ($20.00, 20.0x).")
    assert not [a for a in alerts if a.check == "customer-spike"]


@pytest.mark.parametrize("dollars,days", [(3, 10), (6, 6)])
def test_small_or_short_lived_customer_jumps_do_not_alert(table, dollars, days):
    assert not customer_spikes(_customer_days(table, dollars, days=days))
