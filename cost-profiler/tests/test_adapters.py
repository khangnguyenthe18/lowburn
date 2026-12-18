import json

import pytest

from cost_profiler.adapters import detect_format, load_file
from cost_profiler.adapters.request_log import parse_bool, parse_row
from cost_profiler.models import UNKNOWN_MODEL, InputError

ANTHROPIC_ROW = {
    "starting_at": "2026-09-03T00:00:00Z",
    "ending_at": "2026-09-04T00:00:00Z",
    "group": {"model": "claude-sonnet-5", "service_tier": None, "speed": None, "inference_geo": None},
    "usage": {
        "uncached_input_tokens": 1284500,
        "cache_creation": {"ephemeral_1h_input_tokens": 0, "ephemeral_5m_input_tokens": 215300},
        "cache_read_input_tokens": 3200000,
        "output_tokens": 891000,
        "total_tokens": 5590800,
        "server_tool_use": {"web_search_requests": 12},
        "requests": 4210,
    },
}

OPENAI_RESULT = {
    "object": "organization.usage.completions.result",
    "input_tokens": 1000, "input_cached_tokens": 400, "input_cache_write_tokens": 100,
    "input_cache_write_30m_tokens": 75, "input_cache_write_12h_tokens": 25,
    "input_uncached_tokens": 500, "output_tokens": 500, "num_model_requests": 5,
    "model": "gpt-5.1", "batch": True, "project_id": "proj_1",
}


def _write(tmp_path, name, content):
    path = tmp_path / name
    path.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")
    return path


def test_anthropic_analytics_row_maps_every_field(tmp_path):
    path = _write(tmp_path, "a.json", {"data": [ANTHROPIC_ROW], "has_more": False})
    [record] = load_file(path)
    assert record.provider == "anthropic"
    assert record.model == "claude-sonnet-5"
    assert record.uncached_input_tokens == 1284500
    assert record.cache_write_short_tokens == 215300
    assert record.cache_read_tokens == 3200000
    assert record.output_tokens == 891000
    assert record.requests == 4210
    assert record.web_search_requests == 12
    assert record.start.isoformat() == "2026-09-03T00:00:00+00:00"
    assert not record.per_request


def test_anthropic_tiers_speed_geo_and_missing_model(tmp_path):
    row = json.loads(json.dumps(ANTHROPIC_ROW))
    row["group"] = {"model": None, "service_tier": "batch", "speed": "fast", "inference_geo": "us"}
    [record] = load_file(_write(tmp_path, "a.json", {"data": [row]}))
    assert record.model == UNKNOWN_MODEL
    assert record.batch and record.fast and record.us_only


def test_anthropic_accepts_list_of_pages(tmp_path):
    pages = [{"data": [ANTHROPIC_ROW], "has_more": True}, {"data": [ANTHROPIC_ROW], "has_more": False}]
    assert len(load_file(_write(tmp_path, "a.json", pages))) == 2


def test_openai_usage_result_uses_reported_uncached(tmp_path):
    page = {"object": "page", "data": [{"object": "bucket", "start_time": 1730419200,
                                         "end_time": 1730505600, "results": [OPENAI_RESULT]}]}
    [record] = load_file(_write(tmp_path, "o.json", page))
    assert record.provider == "openai"
    assert record.uncached_input_tokens == 500
    assert record.cache_read_tokens == 400
    assert (record.cache_write_short_tokens, record.cache_write_long_tokens) == (75, 25)
    assert record.requests == 5 and record.batch and record.route == "proj_1"


def test_openai_derives_uncached_and_short_writes_when_absent(tmp_path):
    result = {"input_tokens": 1000, "input_cached_tokens": 400, "input_cache_write_tokens": 100,
              "input_cache_write_12h_tokens": 25, "output_tokens": 1, "num_model_requests": 1}
    page = {"data": [{"start_time": 0, "end_time": 86400, "results": [result]}]}
    [record] = load_file(_write(tmp_path, "o.json", page), "openai-usage")
    assert record.cache_write_short_tokens == 75
    assert record.uncached_input_tokens == 1000 - 400 - 100
    assert record.model == UNKNOWN_MODEL


def test_request_log_anthropic_usage_with_ttl_split():
    record = parse_row({"model": "claude-opus-5-5", "usage": {
        "input_tokens": 10, "cache_creation_input_tokens": 30, "cache_read_input_tokens": 50,
        "cache_creation": {"ephemeral_5m_input_tokens": 20, "ephemeral_1h_input_tokens": 10},
        "output_tokens": 7, "speed": "fast"}})
    assert record.uncached_input_tokens == 10
    assert (record.cache_write_short_tokens, record.cache_write_long_tokens) == (20, 10)
    assert record.cache_read_tokens == 50
    assert record.fast and record.per_request and record.requests == 1


def test_request_log_anthropic_usage_without_ttl_split_counts_as_short():
    record = parse_row({"model": "claude-opus-5-5", "usage": {
        "input_tokens": 1, "cache_creation_input_tokens": 30, "output_tokens": 1}})
    assert record.cache_write_short_tokens == 30


def test_request_log_openai_chat_usage():
    record = parse_row({"model": "gpt-5.1", "usage": {
        "prompt_tokens": 6000, "completion_tokens": 300, "prompt_tokens_details": {"cached_tokens": 4000}}})
    assert record.provider == "openai"
    assert (record.uncached_input_tokens, record.cache_read_tokens, record.output_tokens) == (2000, 4000, 300)


def test_request_log_openai_responses_usage():
    record = parse_row({"model": "gpt-5.1", "provider": "openai", "usage": {
        "input_tokens": 900, "output_tokens": 50, "input_tokens_details": {"cached_tokens": 600}}})
    assert (record.uncached_input_tokens, record.cache_read_tokens) == (300, 600)


def test_request_log_csv_flat_columns(tmp_path):
    csv_text = (
        "model,route,task_id,task_success,batch,uncached_input_tokens,cache_read_tokens,output_tokens,requests\n"
        "claude-opus-5-5,agent,t1,yes,false,1000,500,20,1\n"
        "claude-opus-5-5,agent,t1,,true,10,0,2,3\n"
    )
    first, second = load_file(_write(tmp_path, "log.csv", csv_text))
    assert first.task_success is True and first.cache_read_tokens == 500 and first.per_request
    assert second.batch and second.requests == 3 and not second.per_request
    assert second.task_success is None


def test_request_log_reports_bad_line_number(tmp_path):
    path = _write(tmp_path, "log.jsonl", '{"model": "claude-opus-5-5", "usage": {}}\n{not json}\n')
    with pytest.raises(InputError, match="line 2"):
        load_file(path)


def test_request_log_requires_model(tmp_path):
    with pytest.raises(InputError, match="missing 'model'"):
        load_file(_write(tmp_path, "log.jsonl", '{"usage": {"input_tokens": 1}}\n'))


def test_request_log_rejects_negative_tokens(tmp_path):
    with pytest.raises(InputError):
        load_file(_write(tmp_path, "log.jsonl", '{"model": "m", "output_tokens": -5}\n'))


@pytest.mark.parametrize(("raw", "expected"), [("Yes", True), ("0", False), ("", None), (None, None), (True, True)])
def test_parse_bool(raw, expected):
    assert parse_bool(raw) is expected


def test_parse_bool_rejects_garbage():
    with pytest.raises(ValueError):
        parse_bool("maybe")


def test_detect_format(tmp_path):
    anthropic = {"data": [ANTHROPIC_ROW]}
    openai = {"data": [{"results": []}]}
    assert detect_format(tmp_path / "x.json", json.dumps(anthropic)) == "anthropic-usage"
    assert detect_format(tmp_path / "x.json", json.dumps(openai)) == "openai-usage"
    assert detect_format(tmp_path / "x.csv", "model\n") == "requests"
    assert detect_format(tmp_path / "x.json", '{"model": "a"}\n{"model": "b"}') == "requests"
    with pytest.raises(InputError, match="cannot tell"):
        detect_format(tmp_path / "x.json", '{"something": 1}')


def test_empty_and_missing_files(tmp_path):
    with pytest.raises(InputError, match="empty"):
        load_file(_write(tmp_path, "e.json", "  \n"))
    with pytest.raises(InputError, match="cannot read"):
        load_file(tmp_path / "nope.json")


def test_unknown_format_name(tmp_path):
    with pytest.raises(InputError, match="unknown format"):
        load_file(_write(tmp_path, "a.json", "{}"), "langfuse")
