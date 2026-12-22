"""Right-sizing to a smaller model, responses that ended early, and labels for showback."""

import csv
import json
from datetime import UTC, datetime, timedelta

import pytest

from cost_profiler.adapters.langfuse import observation_record
from cost_profiler.adapters.litellm import row_record
from cost_profiler.adapters.otel import span_record
from cost_profiler.adapters.request_log import labels_of, parse_row
from cost_profiler.analyze import NO_LABEL, build_profile, by_label
from cost_profiler.baseline import load, render_baseline
from cost_profiler.cli import main
from cost_profiler.csv_export import write_csvs
from cost_profiler.findings import FREE, TRADEOFF, find_opportunities
from cost_profiler.finish import from_response, normalize, worst
from cost_profiler.html_report import render_html
from cost_profiler.models import InputError, UsageRecord
from cost_profiler.pricing import load_price_table
from cost_profiler.report import render_json, render_markdown

T0 = datetime(2026, 12, 1, 9, tzinfo=UTC)


def _find(profile, prefix):
    return [f for f in find_opportunities(profile) if f.key.startswith(prefix)]


# How responses ended -----------------------------------------------------------------------

@pytest.mark.parametrize("raw,expected", [
    ("end_turn", "complete"), ("tool_use", "complete"), ("stop", "complete"), ("STOP", "complete"),
    ("max_tokens", "truncated"), ("length", "truncated"), ("MAX_TOKENS", "truncated"),
    ("max_output_tokens", "truncated"), ("model_context_window_exceeded", "context_full"),
    ("refusal", "blocked"), ("content_filter", "blocked"), ("SAFETY", "blocked"), ("PROHIBITED_CONTENT", "blocked"),
    ("error", "failed"), ("interrupted", "failed"), ("MALFORMED_FUNCTION_CALL", "failed"),
    ("something_new", None), (None, None), ("", None),
])
def test_normalize(raw, expected):
    assert normalize(raw) == expected


def test_from_response_reads_each_provider_shape():
    assert from_response({"stop_reason": "max_tokens"}) == "truncated"
    assert from_response({"finish_reason": "length"}) == "truncated"
    assert from_response({"choices": [{"finish_reason": "content_filter"}]}) == "blocked"
    assert from_response({"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}) == "truncated"
    assert from_response({"status": "completed"}) == "complete"
    assert from_response({"status": "failed"}) == "failed"
    assert from_response({"candidates": [{"finishReason": "SAFETY"}]}) == "blocked"
    assert from_response({}) is None
    assert worst(["stop", "length", "stop"]) == "truncated" and worst([None]) is None


def test_request_log_otel_and_baseline_keep_the_finish(tmp_path):
    record = parse_row({"model": "claude-opus-5-5", "stop_reason": "refusal",
                        "usage": {"input_tokens": 10, "output_tokens": 5}})
    assert record.finish == "blocked"
    span = {"traceId": "t", "startTimeUnixNano": "1764000000000000000", "attributes": [
        {"key": "gen_ai.request.model", "value": {"stringValue": "gpt-6.2-sol"}},
        {"key": "gen_ai.usage.input_tokens", "value": {"intValue": "10"}},
        {"key": "gen_ai.response.finish_reasons", "value": {"arrayValue": {"values": [
            {"stringValue": "stop"}, {"stringValue": "length"}]}}}]}
    assert span_record(span, {"service.name": "api"}).finish == "truncated"
    path = tmp_path / "base.json"
    path.write_text(render_baseline([record], ["log.jsonl"]))
    assert load(path, path.read_text())[0].finish == "blocked"


def _stopped_rows(n_bad, n_ok, finish, *, route="qa", reasoning=0):
    rows = []
    for i in range(n_bad + n_ok):
        bad = i < n_bad
        rows.append(UsageRecord(provider="openai", model="gpt-6.2-sol", route=route, per_request=True,
                                start=T0 + timedelta(minutes=i), end=T0 + timedelta(minutes=i),
                                uncached_input_tokens=1_000, output_tokens=4_000 if bad else 500,
                                reasoning_tokens=reasoning if bad else 0,
                                finish=finish if bad else "complete"))
    return rows


def test_truncated_responses_are_a_free_win_worth_their_spend(table):
    profile = build_profile(_stopped_rows(6, 94, "truncated", reasoning=4_000), table)
    [finding] = _find(profile, "stopped:truncated")
    assert finding.kind == FREE
    assert finding.title == "6 responses on route 'qa' were cut off at the output limit"
    assert finding.savings == pytest.approx(6 * (1_000 * 2 + 4_000 * 10) / 1e6)
    assert "6% of the route's requests" in finding.basis
    assert "still thinking" in finding.basis and "max_tokens" in finding.action


@pytest.mark.parametrize("bad,ok", [(4, 10), (5, 995)])
def test_too_few_stopped_responses_are_not_reported(table, bad, ok):
    assert not _find(build_profile(_stopped_rows(bad, ok, "blocked"), table), "stopped:")


def test_blocked_and_context_full_have_their_own_advice(table):
    profile = build_profile(_stopped_rows(5, 20, "blocked") + _stopped_rows(5, 20, "context_full", route="agent"), table)
    keys = {f.key: f for f in _find(profile, "stopped:")}
    assert "refusal or content filter" in keys["stopped:blocked:qa"].title
    assert "ran out of context window" in keys["stopped:context_full:agent"].title


# Right-sizing ------------------------------------------------------------------------------

def _calls(n, input_tokens, output_tokens, *, model="claude-opus-5-5", route="triage", reasoning=0):
    return [UsageRecord(provider="anthropic", model=model, route=route, per_request=True,
                        start=T0 + timedelta(minutes=i), end=T0 + timedelta(minutes=i),
                        uncached_input_tokens=input_tokens, output_tokens=output_tokens, reasoning_tokens=reasoning)
            for i in range(n)]


def test_short_calls_on_a_large_model_suggest_its_smaller_tier(table):
    profile = build_profile(_calls(30, 1_500, 40), table)
    [finding] = _find(profile, "smaller-model:")
    assert finding.kind == TRADEOFF
    assert finding.title == ("Route 'triage' makes short calls on claude-opus-5-5: the same tokens on "
                             "claude-sonnet-5-6 would cost 50% less")
    assert finding.savings == pytest.approx(30 * (1_500 * 2 + 40 * 10) / 1e6)
    assert "median 1,500 tokens in and 40 out over 30 requests" in finding.basis
    assert "try claude-haiku-5-5 next" in finding.action


@pytest.mark.parametrize("kwargs", [
    {"n": 10, "input_tokens": 1_500, "output_tokens": 40},          # too few requests
    {"n": 30, "input_tokens": 20_000, "output_tokens": 40},         # long prompts
    {"n": 30, "input_tokens": 1_500, "output_tokens": 900},         # long answers
    {"n": 30, "input_tokens": 1_500, "output_tokens": 2_000, "reasoning": 1_900},  # hard problems
    {"n": 30, "input_tokens": 1_500, "output_tokens": 40, "model": "claude-haiku-5-5"},  # smallest tier
])
def test_right_sizing_skips_what_does_not_fit(table, kwargs):
    assert not _find(build_profile(_calls(**kwargs), table), "smaller-model:")


def test_every_smaller_tier_is_priced_and_cheaper(table):
    for key, price in table.models.items():
        if price.smaller:
            smaller = table.models[price.smaller]
            assert smaller.provider == price.provider and smaller.input < price.input, key


def test_smaller_pointing_at_an_unpriced_model_is_rejected(tmp_path):
    path = tmp_path / "prices.json"
    path.write_text(json.dumps({"verified_on": "2026-12-19", "sources": ["mine"], "models": {
        "my-big": {"provider": "acme", "input": 2, "cache_write_short": 2, "cache_write_long": 2, "cache_read": 1,
                   "output": 8, "smaller": "my-small"}}}))
    with pytest.raises(InputError, match="my-big -> my-small"):
        load_price_table(path)


# Labels ------------------------------------------------------------------------------------

def test_labels_from_objects_and_known_fields():
    row = {"model": "m", "metadata": {"team": "ops", "nested": {"a": 1}, "attempt": 2},
           "tags": {"env": "staging"}, "labels": {"team": "support"}, "feature": "search", "prompt": "hi"}
    assert labels_of(row) == {"team": "support", "attempt": "2", "env": "staging", "feature": "search"}
    assert labels_of({"model": "m", "labels": '{"team": "a"}'}) == {"team": "a"}


def test_importers_carry_labels():
    span = {"traceId": "t", "startTimeUnixNano": "1764000000000000000", "attributes": [
        {"key": "gen_ai.request.model", "value": {"stringValue": "gpt-6.2-sol"}},
        {"key": "gen_ai.usage.input_tokens", "value": {"intValue": "10"}}]}
    assert span_record(span, {"service.name": "api", "deployment.environment.name": "prod"}).labels == {
        "service.name": "api", "deployment.environment.name": "prod"}
    litellm = row_record({"model": "gpt-6.2-sol", "custom_llm_provider": "openai", "startTime": "2026-12-01T00:00:00Z",
                          "prompt_tokens": 10, "completion_tokens": 2,
                          "metadata": {"spend_logs_metadata": {"route": "r", "feature": "chat"}}})
    assert litellm.labels == {"feature": "chat"}
    langfuse = observation_record({"type": "GENERATION", "traceId": "t", "model": "gpt-6.2-sol",
                                   "startTime": "2026-12-01T00:00:00Z", "usageDetails": {"input": 10},
                                   "metadata": {"feature": "qa"}, "environment": "production"})
    assert langfuse.labels == {"feature": "qa", "environment": "production"}


def _labelled(table):
    rows = []
    for i, team in enumerate(["support", "support", "legal", None]):
        rows.append(UsageRecord(provider="anthropic", model="claude-opus-5-5", uncached_input_tokens=1_000_000 * (i + 1),
                                labels={"team": team} if team else {}))
    return build_profile(rows, table)


def test_by_label_groups_spend_and_names_unlabelled_rows(table):
    groups = by_label(_labelled(table), "team")
    assert list(groups) == [NO_LABEL, "support", "legal"]   # $16, then $4 + $8 and $12 (a tie keeps first-seen order)
    assert groups[NO_LABEL].cost.total == pytest.approx(16.0) and groups["support"].cost.total == pytest.approx(12.0)
    with pytest.raises(InputError, match="labels found: team"):
        by_label(_labelled(table), "feature")


def test_label_breakdown_in_every_output(table, tmp_path):
    profile = _labelled(table)
    groups = {"team": by_label(profile, "team")}
    assert "## Spend by team" in render_markdown(profile, [], groups=groups)
    assert json.loads(render_json(profile, [], groups=groups))["by_label"]["team"]["legal"]["requests"] == 1
    assert "Spend by team" in render_html(profile, [], groups=groups)
    write_csvs(tmp_path, profile, [], groups=groups)
    with open(tmp_path / "breakdown.csv", encoding="utf-8-sig") as handle:
        assert {"label:team"} <= {row["dimension"] for row in csv.DictReader(handle)}


def test_cli_group_by(tmp_path, capsys):
    log = tmp_path / "log.jsonl"
    log.write_text("\n".join(json.dumps({"model": "claude-opus-5-5", "feature": f, "input_tokens": 10,
                                         "uncached_input_tokens": 1000}) for f in ("a", "b", "a")))
    assert main(["report", str(log), "--group-by", "feature"]) == 0
    assert "## Spend by feature" in capsys.readouterr().out
    assert main(["report", str(log), "--group-by", "team"]) == 2
    assert "no record has a label 'team'" in capsys.readouterr().err
