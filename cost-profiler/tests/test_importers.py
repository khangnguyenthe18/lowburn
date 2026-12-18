import json

import pytest

from cost_profiler.adapters import detect_format, load_file
from cost_profiler.cli import main
from cost_profiler.models import InputError


def _attr(key, value):
    if isinstance(value, bool):
        return {"key": key, "value": {"boolValue": value}}
    if isinstance(value, int):
        return {"key": key, "value": {"intValue": str(value)}}  # OTLP JSON: 64-bit ints as strings
    return {"key": key, "value": {"stringValue": value}}


def _span(trace, attrs, span_id="s1", start_ns=1_765_000_000_000_000_000):
    return {"traceId": trace, "spanId": span_id, "startTimeUnixNano": str(start_ns),
            "attributes": [_attr(k, v) for k, v in attrs.items()]}


CHAT = {
    "gen_ai.operation.name": "chat",
    "gen_ai.provider.name": "anthropic",
    "gen_ai.request.model": "claude-opus-5-5",
    "gen_ai.response.model": "claude-opus-5-5",
    "gen_ai.usage.input_tokens": 10_000,           # includes cached tokens, per the conventions
    "gen_ai.usage.cache_read.input_tokens": 8_000,
    "gen_ai.usage.cache_write.input_tokens": 1_000,
    "gen_ai.usage.output_tokens": 500,
    "enduser.id": "acme",
}


def _otlp(*spans, service="support-bot"):
    return {"resourceSpans": [{
        "resource": {"attributes": [_attr("service.name", service)]},
        "scopeSpans": [{"scope": {"name": "test"}, "spans": list(spans)}],
    }]}


# OpenTelemetry ------------------------------------------------------------------------

def test_otel_inference_span_maps_tokens_route_task_and_customer(tmp_path):
    agent = {**CHAT, "gen_ai.operation.name": "invoke_agent"}  # repeats child usage: skipped
    plain = _span("t1", {"http.method": "POST"}, span_id="s3")  # no usage: skipped
    path = tmp_path / "traces.json"
    path.write_text(json.dumps(_otlp(_span("t1", CHAT), _span("t1", agent, span_id="s2"), plain)))
    assert detect_format(path, path.read_text()) == "otel"
    [record] = load_file(path)
    assert (record.uncached_input_tokens, record.cache_read_tokens,
            record.cache_write_short_tokens, record.output_tokens) == (1_000, 8_000, 1_000, 500)
    assert record.provider == "anthropic" and record.model == "claude-opus-5-5"
    assert (record.route, record.task_id, record.customer) == ("support-bot", "t1", "acme")
    assert record.per_request and record.start.year == 2025


def test_otel_agent_name_wins_over_service_and_gemini_provider_maps(tmp_path):
    attrs = {"gen_ai.provider.name": "gcp.gemini", "gen_ai.request.model": "models/gemini-3.6-flash",
             "gen_ai.agent.name": "triage", "gen_ai.usage.input_tokens": 100,
             "gen_ai.usage.output_tokens": 10}
    path = tmp_path / "collector.jsonl"
    lines = [json.dumps(_otlp(_span("t1", attrs))), json.dumps(_otlp(_span("t2", attrs)))]
    path.write_text("\n".join(lines))
    assert detect_format(path, path.read_text()) == "otel"
    records = load_file(path)
    assert [r.task_id for r in records] == ["t1", "t2"]
    assert records[0].provider == "google" and records[0].model == "gemini-3.6-flash"
    assert records[0].route == "triage" and records[0].uncached_input_tokens == 100


def test_otel_span_without_model_is_an_input_error(tmp_path):
    attrs = {k: v for k, v in CHAT.items() if "model" not in k}
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(_otlp(_span("t1", attrs))))
    with pytest.raises(InputError, match="gen_ai.response.model"):
        load_file(path, "otel")


# LiteLLM ------------------------------------------------------------------------------

LITELLM_ROW = {
    "request_id": "chatcmpl-1",
    "call_type": "acompletion",
    "model": "claude-opus-5-5",
    "custom_llm_provider": "anthropic",
    "spend": 0.123,
    "prompt_tokens": 2000,
    "completion_tokens": 100,
    "startTime": "2026-12-01T10:00:00Z",
    "session_id": "sess-1",
    "end_user": "acme",
    "cache_hit": "False",
    "metadata": {
        "user_api_key_alias": "support-key",
        "usage_object": {"prompt_tokens": 2000, "completion_tokens": 100,
                         "prompt_tokens_details": {"cached_tokens": 1500},
                         "cache_creation_input_tokens": 200},
        "spend_logs_metadata": {"route": "support", "task_id": "ticket-9", "task_success": True},
    },
}


def test_litellm_rows_map_tokens_and_skip_response_cache_hits(tmp_path):
    cached = {**LITELLM_ROW, "request_id": "chatcmpl-2", "cache_hit": True}
    path = tmp_path / "spend_logs.json"
    path.write_text(json.dumps([LITELLM_ROW, cached]))
    assert detect_format(path, path.read_text()) == "litellm"
    [record] = load_file(path)
    assert (record.uncached_input_tokens, record.cache_read_tokens,
            record.cache_write_short_tokens, record.output_tokens) == (300, 1500, 200, 100)
    assert (record.route, record.task_id, record.task_success, record.customer) == (
        "support", "ticket-9", True, "acme")
    assert record.per_request and not record.batch


def test_litellm_fallbacks_metadata_as_string_and_batch_rows(tmp_path):
    plain = {"request_id": "r1", "model": "gemini-3.6-flash", "custom_llm_provider": "gemini",
             "spend": 0.0, "prompt_tokens": 40, "completion_tokens": 5, "session_id": "s9",
             "metadata": json.dumps({"user_api_key_alias": "batch-key"})}
    batch = {"request_id": "r2_batch_cost", "call_type": "aretrieve_batch", "model": "gemini-3.6-flash",
             "spend": 0.0003, "prompt_tokens": 14, "completion_tokens": 256,
             "metadata": {"batch_successful_requests": 2, "batch_failed_requests": 1}}
    path = tmp_path / "spend.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in (plain, batch)))
    assert detect_format(path, path.read_text()) == "litellm"
    first, second = load_file(path)
    assert first.provider == "google" and first.route == "batch-key" and first.task_id == "s9"
    assert first.uncached_input_tokens == 40
    assert second.batch and second.requests == 3 and not second.per_request


# Langfuse -----------------------------------------------------------------------------

def _generation(trace, usage, **extra):
    return {"id": f"obs-{trace}", "traceId": trace, "type": "GENERATION", "startTime": "2026-12-01T10:00:00Z",
            "model": "claude-opus-5-5", "name": "llm-call", "traceName": "support-agent",
            "userId": "acme", "usageDetails": usage, **extra}


def test_langfuse_buckets_are_summed_not_subtracted(tmp_path):
    usage = {"input": 86, "input_cached_tokens": 17817, "cache_creation_input_tokens": 50,
             "output": 188, "output_reasoning_tokens": 40, "total": 18181}
    page = {"data": [_generation("t1", usage),
                     {"id": "span", "traceId": "t1", "type": "SPAN", "startTime": "2026-12-01T10:00:00Z"}],
            "meta": {"cursor": None}}
    path = tmp_path / "observations.json"
    path.write_text(json.dumps(page))
    assert detect_format(path, path.read_text()) == "langfuse"
    [record] = load_file(path)
    assert (record.uncached_input_tokens, record.cache_read_tokens,
            record.cache_write_short_tokens, record.output_tokens) == (86, 17817, 50, 228)
    assert (record.route, record.task_id, record.customer) == ("support-agent", "t1", "acme")


def test_langfuse_blob_export_snake_case_lines(tmp_path):
    row = {"id": "o1", "trace_id": "t7", "type": "GENERATION", "start_time": "2026-12-02T08:00:00Z",
           "provided_model_name": "gemini-3.6-flash", "name": "summarize",
           "usage_details": {"input": 1000, "output": 50}}
    path = tmp_path / "observations.jsonl"
    path.write_text(json.dumps(row) + "\n" + json.dumps({**row, "id": "o2", "trace_id": "t8"}))
    assert detect_format(path, path.read_text()) == "langfuse"
    records = load_file(path)
    assert [r.task_id for r in records] == ["t7", "t8"]
    assert records[0].provider == "google" and records[0].route == "summarize"


def test_langfuse_generation_without_model_is_an_input_error(tmp_path):
    path = tmp_path / "obs.json"
    path.write_text(json.dumps({"data": [_generation("t1", {"input": 1}, model=None)]}))
    with pytest.raises(InputError, match="no model"):
        load_file(path)


# Detection and CLI --------------------------------------------------------------------

def test_existing_formats_still_detected(examples):
    for name, expected in (("anthropic_usage.json", "anthropic-usage"), ("requests.jsonl", "requests")):
        path = examples / name
        assert detect_format(path, path.read_text("utf-8-sig")) == expected


def test_cli_reports_from_an_otel_file(tmp_path, capsys):
    path = tmp_path / "traces.json"
    path.write_text(json.dumps(_otlp(_span("t1", CHAT))))
    assert main(["report", str(path)]) == 0
    out = capsys.readouterr().out
    assert "## Spend by customer" in out and "acme" in out
