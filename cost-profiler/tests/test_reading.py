"""Logs as people really have them: compressed, oddly encoded, cut off, mixed with other lines, wrapped
in envelopes, or exported by a framework."""

import gzip
import json
from datetime import UTC, datetime

import pytest

from cost_profiler.adapters import detect_format, load_file
from cost_profiler.adapters.reading import expand_paths, likely_time, parse_time
from cost_profiler.adapters.request_log import parse_row
from cost_profiler.analyze import build_profile
from cost_profiler.cli import main
from cost_profiler.margins import load_revenue
from cost_profiler.models import InputError, UsageRecord
from cost_profiler.pricing import load_price_table

ROW = {"model": "claude-opus-5-6", "ts": "2026-12-20T10:00:00Z", "usage": {"input_tokens": 5, "output_tokens": 2}}
TEN = datetime(2026, 12, 20, 10, tzinfo=UTC)


def _file(tmp_path, name, content, encoding="utf-8"):
    path = tmp_path / name
    path.write_bytes(content if isinstance(content, bytes) else content.encode(encoding))
    return path


def _lines(*rows):
    return "".join(json.dumps(row) + "\n" for row in rows)


def _counts(record):
    return (record.uncached_input_tokens, record.cache_read_tokens, record.cache_write_short_tokens,
            record.output_tokens, record.reasoning_tokens)


# Times --------------------------------------------------------------------------------------

@pytest.mark.parametrize("value", [
    1797760800, 1797760800.0, 1797760800_000, 1797760800_000_000, 1797760800_000_000_000,
    "1797760800", "1797760800000", "2026-12-20T10:00:00Z", "2026-12-20T17:00:00+07:00", "2026-12-20 10:00:00+00",
    "2026-12-20 10:00:00.000000000 +0000 UTC", "Sun, 20 Dec 2026 10:00:00 GMT",
    {"$date": "2026-12-20T10:00:00Z"}, {"$date": {"$numberLong": "1797760800000"}},
])
def test_every_way_logs_write_the_same_moment(value):
    assert parse_time(value) == TEN
    assert parse_row({**ROW, "ts": value}).start == TEN


@pytest.mark.parametrize("value", ["2026-12-20 10:00:00", "2026-12-20 10:00:00 UTC", "2026-12-20T10:00"])
def test_times_without_a_zone_are_utc(value):
    assert parse_row({**ROW, "ts": value}).start == TEN


@pytest.mark.parametrize("value", ["yesterday", "12/20/2026 10:00", True, float("nan"), 1e30, {"x": 1}])
def test_a_time_that_cannot_be_read_says_so(value):
    with pytest.raises(ValueError, match="cannot read .* as a time"):
        parse_time(value)


@pytest.mark.parametrize("field", ["created", "time", "@timestamp", "start_time", "startTime", "createTime", "date"])
def test_other_time_fields_are_used_when_they_hold_a_time(field):
    row = {key: value for key, value in ROW.items() if key != "ts"}
    assert parse_row({**row, field: "2026-12-20T10:00:00Z"}).start == TEN
    assert parse_row({**row, field: 1.27}).start is None            # a duration, not a time
    assert parse_row({**row, field: True}).start is None
    assert parse_row({**ROW, field: "2020-01-01"}).start == TEN      # ts wins


def test_likely_time_ignores_what_is_not_a_time():
    assert likely_time("soon") is None and likely_time(30) is None and likely_time(None) is None


# Files --------------------------------------------------------------------------------------

def test_gzip_is_read_as_the_file_inside(tmp_path):
    path = _file(tmp_path, "calls.jsonl.gz", gzip.compress(_lines(ROW, ROW).encode()))
    assert len(load_file(path)) == 2
    table = _file(tmp_path, "calls.csv.gz", gzip.compress(b"model,input_tokens,output_tokens\nclaude-opus-5-6,5,2\n"))
    assert _counts(load_file(table)[0]) == (5, 0, 0, 2, 0)


def test_damaged_gzip_is_an_input_error(tmp_path):
    with pytest.raises(InputError, match="damaged gzip"):
        load_file(_file(tmp_path, "calls.jsonl.gz", gzip.compress(_lines(ROW).encode())[:-9]))


@pytest.mark.parametrize("encoding", ["utf-16", "utf-8-sig"])
def test_files_written_by_powershell(tmp_path, encoding):
    [record] = load_file(_file(tmp_path, "calls.jsonl", _lines({**ROW, "route": "café"}).replace("\n", "\r\n"), encoding))
    assert record.route == "café"


def test_other_encodings_and_binary_files_say_what_is_wrong(tmp_path):
    latin = json.dumps({**ROW, "route": "café"}, ensure_ascii=False)
    with pytest.raises(InputError, match="not UTF-8 text .* save it as UTF-8"):
        load_file(_file(tmp_path, "calls.jsonl", latin, "latin-1"))
    with pytest.raises(InputError, match="zip archive"):
        load_file(_file(tmp_path, "calls.xlsx", b"PK\x03\x04rest"))
    with pytest.raises(InputError, match="Parquet"):
        load_file(_file(tmp_path, "calls.parquet", b"PAR1rest"))


def test_folders_and_patterns_give_each_log_once(tmp_path):
    day = tmp_path / "2026" / "12"
    day.mkdir(parents=True)
    first = _file(tmp_path, "a.jsonl", _lines(ROW))
    second = _file(day, "b.jsonl.gz", gzip.compress(_lines(ROW).encode()))
    _file(tmp_path, "readme.md", "not a log")
    assert expand_paths([tmp_path]) == sorted([first, second])
    assert expand_paths([tmp_path / "*.jsonl", first, tmp_path]) == [first, second]
    assert expand_paths([tmp_path / "missing.jsonl"]) == [tmp_path / "missing.jsonl"]   # load_file explains


def test_folders_and_patterns_with_nothing_in_them(tmp_path):
    with pytest.raises(InputError, match="no log files in this folder"):
        expand_paths([tmp_path])
    with pytest.raises(InputError, match="no file matches"):
        expand_paths([tmp_path / "*.jsonl"])


# JSON --------------------------------------------------------------------------------------

def test_line_separators_inside_a_prompt_do_not_cut_the_line(tmp_path):
    row = json.dumps({**ROW, "prompt": "one\u2028two\x85three\u2029four"}, ensure_ascii=False)
    assert len(load_file(_file(tmp_path, "calls.jsonl", row + "\n" + row + "\n"))) == 2


def test_a_half_written_last_line_is_left_out_and_noted(tmp_path):
    notes = []
    path = _file(tmp_path, "calls.jsonl", _lines(ROW, ROW) + json.dumps(ROW)[:30])
    assert len(load_file(path, notes=notes)) == 2
    assert notes == ["calls.jsonl: the last line is cut off, so it was left out."]


def test_a_broken_line_inside_the_file_is_still_an_error(tmp_path):
    with pytest.raises(InputError, match="line 2: invalid JSON"):
        load_file(_file(tmp_path, "calls.jsonl", _lines(ROW) + '{"model": \n' + _lines(ROW)))
    with pytest.raises(InputError, match="line 1: invalid JSON"):
        load_file(_file(tmp_path, "calls.jsonl", '{"model": '))


def test_lines_from_something_else_are_left_out_and_counted(tmp_path):
    notes = []
    text = "INFO: started\n" + _lines(ROW) + "INFO: reloading\n" + _lines(ROW)
    assert len(load_file(_file(tmp_path, "app.log", text), notes=notes)) == 2
    assert notes == ["app.log: 2 lines are not JSON and were left out (first: line 1)."]
    with pytest.raises(InputError, match="no JSON objects found"):
        load_file(_file(tmp_path, "app.log", "INFO: started\n"))


def test_objects_printed_over_several_lines(tmp_path):
    text = "\n".join(json.dumps(row, indent=2) for row in (ROW, ROW, ROW))
    assert len(load_file(_file(tmp_path, "jq.json", text))) == 3


def test_one_saved_response_and_an_object_holding_a_list(tmp_path):
    response = {"id": "chatcmpl-1", "object": "chat.completion", "created": 1797760800, "model": "gpt-6.2-sol",
                "usage": {"prompt_tokens": 100, "completion_tokens": 7}}
    path = _file(tmp_path, "one.json", json.dumps(response, indent=2))
    [record] = load_file(path)
    assert (record.start, record.request_id, record.output_tokens) == (TEN, "chatcmpl-1", 7)
    listed = _file(tmp_path, "list.json", json.dumps({"object": "list", "data": [response, response]}))
    assert detect_format(listed, listed.read_text()) == "requests" and len(load_file(listed)) == 2


# CSV ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("sep", [",", ";", "\t", "|"])
def test_csv_separators(tmp_path, sep):
    text = "model,ts,input_tokens,output_tokens\nclaude-opus-5-6,2026-12-20T10:00:00Z,5,2\n".replace(",", sep)
    [record] = load_file(_file(tmp_path, "calls.csv", text))
    assert (_counts(record), record.start) == ((5, 0, 0, 2, 0), TEN)


def test_csv_with_spreadsheet_headings_blank_rows_and_an_unknown_suffix(tmp_path):
    text = "Model,Input Tokens,Output Tokens,Date\nclaude-opus-5-6,5,2,2026-12-20\n,,,\n"
    path = _file(tmp_path, "export", text)
    assert detect_format(path, text) == "requests"
    [record] = load_file(path)
    assert _counts(record) == (5, 0, 0, 2, 0) and record.start.date() == TEN.date()


def test_csv_with_flattened_columns_and_a_long_prompt(tmp_path):
    text = ("model,usage.prompt_tokens,usage.prompt_tokens_details.cached_tokens,usage.completion_tokens,prompt\n"
            f'gpt-6.2-sol,100,40,7,"{"long " * 50_000}"\n')
    [record] = load_file(_file(tmp_path, "flat.csv", text))
    assert _counts(record) == (60, 40, 0, 7, 0) and record.prompt_bytes == 250_000


def test_csv_without_a_model_column_names_what_it_has(tmp_path):
    with pytest.raises(InputError, match="'model' column; found name, spend"):
        load_file(_file(tmp_path, "x.csv", "name,spend\na,1\n"))


# Token columns -----------------------------------------------------------------------------

@pytest.mark.parametrize(("row", "expected"), [
    ({"model": "gpt-6.2-sol", "prompt_tokens": 100, "completion_tokens": 5, "cached_tokens": 40}, (60, 40, 0, 5, 0)),
    ({"model": "gpt-6.2-sol", "input_tokens": "100", "output_tokens": "5", "reasoning_tokens": "3"}, (100, 0, 0, 5, 3)),
    ({"model": "claude-opus-5-6", "input_tokens": 100, "output_tokens": 5, "cache_read_input_tokens": 900,
      "cache_creation_input_tokens": 50}, (100, 900, 50, 5, 0)),
    ({"model": "claude-opus-5-6", "prompt_tokens": 1000, "completion_tokens": 5, "cached_tokens": 900}, (100, 900, 0, 5, 0)),
    ({"model": "claude-opus-5-6", "input_tokens": 100, "cache_read_tokens": 900, "output_tokens": 5}, (100, 900, 0, 5, 0)),
    ({"model": "gemini-3.8-flash", "prompt_token_count": 100, "candidates_token_count": 5, "thoughts_token_count": 3,
      "cached_content_token_count": 40}, (60, 40, 0, 8, 3)),
    ({"model": "gpt-6.2-sol", "input_uncached_tokens": 60, "input_cached_tokens": 40, "input_tokens": 100,
      "output_tokens": 5}, (60, 40, 0, 5, 0)),
    ({"model": "gpt-6.2-sol", "prompt_tokens": 10, "cached_tokens": 40}, (0, 40, 0, 0, 0)),
])
def test_token_columns_are_read_as_their_provider_means_them(row, expected):
    assert _counts(parse_row(row)) == expected


def test_openai_usage_columns_count_grouped_requests():
    record = parse_row({"model": "gpt-6.2-sol", "input_tokens": 900, "output_tokens": 5, "num_model_requests": "12"})
    assert record.requests == 12 and not record.per_request


# Frameworks --------------------------------------------------------------------------------

@pytest.mark.parametrize(("model", "usage", "expected"), [
    ("gpt-6.2-sol", {"inputTokens": 100, "inputTokenDetails": {"noCacheTokens": 50, "cacheReadTokens": 40, "cacheWriteTokens": 10},
                     "outputTokens": 9, "outputTokenDetails": {"textTokens": 5, "reasoningTokens": 4}, "totalTokens": 109},
     (50, 40, 10, 9, 4)),
    ("claude-opus-5-6", {"inputTokens": 1000, "inputTokenDetails": {"cacheReadTokens": 900}, "outputTokens": 9,
                         "raw": {"input_tokens": 60, "cache_read_input_tokens": 900, "cache_creation_input_tokens": 40,
                                 "output_tokens": 9}}, (60, 900, 40, 9, 0)),
    ("claude-opus-5-6", {"inputTokens": 100, "cachedInputTokens": 900, "outputTokens": 9}, (100, 900, 0, 9, 0)),
    ("gpt-6.2-sol", {"inputTokens": 1000, "cachedInputTokens": 900, "outputTokens": 9, "reasoningTokens": 4}, (100, 900, 0, 9, 4)),
    ("gpt-6.2-sol", {"promptTokens": 100, "completionTokens": 9}, (100, 0, 0, 9, 0)),
])
def test_ai_sdk_usage(model, usage, expected):
    record = parse_row({"model": model, "usage": usage, "finishReason": "tool-calls"})
    assert _counts(record) == expected and record.finish == "complete"
    assert record.provider == ("anthropic" if model.startswith("claude") else "openai")


def test_langchain_message():
    record = parse_row({"content": "hi", "response_metadata": {"model_name": "claude-opus-5-6", "stop_reason": "max_tokens"},
                        "usage_metadata": {"input_tokens": 1000, "output_tokens": 9, "total_tokens": 1009,
                                           "input_token_details": {"cache_read": 900, "cache_creation": 40},
                                           "output_token_details": {"reasoning": 4}}})
    assert _counts(record) == (60, 900, 40, 9, 4)
    assert (record.model, record.provider, record.finish) == ("claude-opus-5-6", "anthropic", "truncated")


# Envelopes ---------------------------------------------------------------------------------

def test_request_and_response_logged_together():
    record = parse_row({"ts": "2026-12-20T10:00:00Z", "route": "support", "request": {"model": "gpt-6.2", "messages": ["hi"]},
                        "response": {"id": "chatcmpl-9", "model": "gpt-6.2-sol", "created": 1,
                                     "usage": {"prompt_tokens": 100, "completion_tokens": 7}}})
    assert (record.model, record.route, record.start, record.request_id) == ("gpt-6.2-sol", "support", TEN, "chatcmpl-9")
    assert record.prompt_bytes == len('["hi"]') and not record.batch


OPENAI_BATCH = {"id": "batch_req_1", "custom_id": "ticket-1", "error": None, "response": {
    "status_code": 200, "request_id": "req_1", "body": {"id": "resp_1", "model": "gpt-6.2-sol", "created_at": 1797760800,
                                                        "usage": {"input_tokens": 100, "output_tokens": 7,
                                                                  "input_tokens_details": {"cached_tokens": 40}}}}}
CLAUDE_BATCH = {"custom_id": "ticket-1", "result": {"type": "succeeded", "message": {
    "id": "msg_1", "model": "claude-opus-5-6", "stop_reason": "end_turn",
    "usage": {"input_tokens": 60, "cache_read_input_tokens": 40, "output_tokens": 7, "service_tier": "batch"}}}}
GEMINI_BATCH = {"key": "ticket-1", "response": {
    "responseId": "r1", "modelVersion": "gemini-3.8-flash", "candidates": [{"finishReason": "STOP"}],
    "usageMetadata": {"promptTokenCount": 100, "cachedContentTokenCount": 40, "candidatesTokenCount": 7}}}


@pytest.mark.parametrize(("line", "model"), [(OPENAI_BATCH, "gpt-6.2-sol"), (CLAUDE_BATCH, "claude-opus-5-6"),
                                             (GEMINI_BATCH, "gemini-3.8-flash")])
def test_batch_results_are_priced_at_the_batch_rate(tmp_path, line, model):
    notes = []
    failed = ({"custom_id": "ticket-2", "result": {"type": "expired"}} if line is CLAUDE_BATCH
              else {"custom_id": "ticket-2", "response": None, "error": {"code": "server_error"}})
    [record] = load_file(_file(tmp_path, "batch.jsonl", _lines(line, failed)), notes=notes)
    assert record.batch and record.model == model and _counts(record)[:4] == (60, 40, 0, 7)
    assert notes == ["batch.jsonl: left out 1 of 2 rows, with no model and no tokens (first: line 2).",
                     "batch.jsonl: priced 1 of 2 rows at the batch rate, as batch results."]


def test_batch_rows_keep_the_callers_own_id():
    assert parse_row(OPENAI_BATCH).request_id == "ticket-1" and parse_row(CLAUDE_BATCH).finish == "complete"


def test_an_apps_own_envelope_is_not_a_batch():
    row = {"response": GEMINI_BATCH["response"], "ts": "2026-12-20T10:00:00Z"}
    assert not parse_row(row).batch and parse_row(row).model == "gemini-3.8-flash"


# What a report says about the data -----------------------------------------------------------

def test_mixed_app_logs_keep_the_model_calls(tmp_path):
    notes = []
    path = _file(tmp_path, "app.jsonl", _lines({"event": "http", "path": "/"}, ROW, {"model": "claude-opus-5-6", "error": "529"}))
    assert len(load_file(path, notes=notes)) == 2
    assert notes == ["app.jsonl: left out 1 of 3 rows, with no model and no tokens (first: line 1).",
                     "app.jsonl: counted 1 of 3 rows as $0, with no token counts to price (first: line 3)."]


def test_files_with_nothing_to_price_say_what_they_have(tmp_path):
    with pytest.raises(InputError, match="no model calls found.*line 1 has event, path"):
        load_file(_file(tmp_path, "app.jsonl", _lines({"event": "http", "path": "/"})))
    with pytest.raises(InputError, match="no row has token counts.*line 1 has model, latency"):
        load_file(_file(tmp_path, "app.jsonl", _lines({"model": "gpt-6.2-sol", "latency": 3})))


def _record(**fields):
    return UsageRecord(**{"provider": "openai", "model": "gpt-6.2-sol", "uncached_input_tokens": 100_000, "start": TEN,
                          "per_request": True, **fields})


def test_profile_notes_rows_without_time_repeats_and_unpriced_tiers():
    table = load_price_table(None)
    notes = build_profile([_record(request_id="a"), _record(request_id="a"), _record(request_id="b", start=None),
                           _record(request_id="c", tier="flex")], table).notes
    assert "No time on 1 of 4 rows: they count in the totals, not in the period or in spend per day." in notes
    assert any(note.startswith("Exact repeats of another row") and "1, worth $0.20" in note for note in notes)
    assert any(note.startswith("Requests on OpenAI's flex tier (1)") for note in notes)
    assert any(note.startswith("No row has a time") for note in build_profile([_record(start=None)], table).notes)
    assert build_profile([_record(request_id="a"), _record(request_id="b"), _record(), _record()], table).notes == []


def test_service_tiers():
    usage = {"input_tokens": 1, "output_tokens": 1}
    assert parse_row({"model": "claude-opus-5-6", "usage": {**usage, "service_tier": "batch"}}).batch
    assert parse_row({"model": "claude-opus-5-6", "usage": {**usage, "service_tier": "priority"}}).priority_tier
    openai = {"model": "gpt-6.2-sol", "usage": {"prompt_tokens": 1}}
    assert parse_row({**openai, "service_tier": "flex"}).tier == "flex"
    assert parse_row({**openai, "service_tier": "default"}).tier is None


def test_cli_prints_and_reports_what_was_left_out(tmp_path, capsys):
    _file(tmp_path, "calls.jsonl", _lines(ROW) + '{"model": "cl')
    assert main(["report", str(tmp_path)]) == 0
    captured = capsys.readouterr()
    assert "note: calls.jsonl: the last line is cut off" in captured.err
    assert "calls.jsonl: the last line is cut off, so it was left out." in captured.out


def test_statement_says_what_each_period_left_out(tmp_path, capsys):
    before = _file(tmp_path, "before.jsonl", _lines(ROW, ROW) + '{"model": "cl')
    after = _file(tmp_path, "after.jsonl", _lines({"event": "http"}, {**ROW, "service_tier": "flex", "model": "gpt-6.2-sol"}))
    assert main(["compare", "--before", str(before), "--after", str(after)]) == 0
    out = capsys.readouterr().out
    assert "- Before: before.jsonl: the last line is cut off, so it was left out." in out
    assert "- After: after.jsonl: left out 1 of 2 rows, with no model and no tokens (first: line 1)." in out
    assert "- After: Requests on OpenAI's flex tier (1) are priced at Standard rates" in out


def test_a_note_that_holds_for_both_periods_is_said_once(tmp_path, capsys):
    paths = [_file(tmp_path, f"{name}.jsonl", _lines({key: value for key, value in ROW.items() if key != "ts"}))
             for name in ("before", "after")]
    assert main(["compare", "--before", str(paths[0]), "--after", str(paths[1])]) == 0
    out = capsys.readouterr().out
    assert out.count("No row has a time") == 1 and "Before: No row" not in out


@pytest.mark.parametrize("count", [float("nan"), float("inf"), "many"])
def test_a_token_count_that_is_not_a_number_names_the_line(tmp_path, count):
    path = _file(tmp_path, "calls.jsonl", _lines(ROW, {**ROW, "usage": {"input_tokens": count}}))
    with pytest.raises(InputError, match="line 2: "):
        load_file(path)


@pytest.mark.parametrize(("cell", "expected"), [("1234.5", 1234.5), ('"$1,234.50"', 1234.5), ('"1.234,50"', 1234.5),
                                                ('"12,5"', 12.5), ('"1,234"', 1234.0), ("1 234", 1234.0)])
def test_revenue_amounts_in_either_notation(tmp_path, cell, expected):
    assert load_revenue(_file(tmp_path, "r.csv", f"customer;mrr\nacme;{cell}\n")) == {"acme": expected}
