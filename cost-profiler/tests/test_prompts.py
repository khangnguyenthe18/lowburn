import json
from datetime import UTC, datetime, timedelta

import pytest

from cost_profiler.adapters import load_file
from cost_profiler.adapters.langfuse import observation_record
from cost_profiler.adapters.litellm import row_record
from cost_profiler.adapters.otel import span_record
from cost_profiler.adapters.request_log import parse_row
from cost_profiler.analyze import build_profile
from cost_profiler.baseline import render_baseline
from cost_profiler.findings import FREE, TRADEOFF, find_opportunities
from cost_profiler.prompts import (
    block_bounds,
    block_end,
    fingerprint,
    fingerprint_field,
    overlap,
    parse_fingerprint_field,
    prompt_fields,
    prompt_text,
)
from cost_profiler.report import render_json, render_markdown
from cost_profiler.sizes import percentile, request_sizes

T0 = datetime(2026, 12, 1, tzinfo=UTC)
STATIC = "".join(f"Rule {n}: answer politely and cite the policy section that applies.\n" for n in range(700))  # ~47 KB


# Fingerprints ---------------------------------------------------------------------------

def test_block_bounds_double_in_size():
    assert block_bounds(0) == []
    assert block_bounds(100) == [(0, 100)]
    assert block_bounds(1000) == [(0, 256), (256, 512), (512, 1000)]
    assert block_bounds(1024)[-1] == (512, 1024)
    # doubling stops at 4 KB blocks
    assert block_bounds(20000)[5:] == [(4096, 8192), (8192, 12288), (12288, 16384), (16384, 20000)]
    assert block_end(0) == 256 and block_end(256) == 512 and block_end(9000) == 12288


def test_fingerprint_is_stable_and_counts_utf8_bytes():
    size, blocks = fingerprint("Xin chào")  # "à" is 2 bytes
    assert size == 9 and len(blocks) == 1 and len(blocks[0]) == 8
    assert fingerprint("Xin chào") == (size, blocks)
    assert fingerprint("Xin chao") != (size, blocks)


def test_fingerprint_field_round_trip_and_rejects_bad_values():
    text = STATIC[:3000]
    assert parse_fingerprint_field(fingerprint_field(text)) == fingerprint(text)
    assert parse_fingerprint_field("3000:abc") is None        # wrong number of blocks
    assert parse_fingerprint_field("lots:abc") is None
    assert parse_fingerprint_field(42) is None


def test_prompt_text_puts_system_first_and_skips_empty_parts():
    messages = [{"role": "user", "content": "hi"}]
    assert prompt_text("Be brief.", messages) == 'Be brief.\n[{"role":"user","content":"hi"}]'
    assert prompt_text(None, messages) == '[{"role":"user","content":"hi"}]'
    assert prompt_text(None, [], {}, "", "{}") is None
    assert prompt_fields(None) == {}
    assert prompt_fields(None, logged_fingerprint=fingerprint_field("abc")) == {
        "prompt_bytes": 3, "prompt_blocks": fingerprint("abc")[1]}


def test_overlap_finds_a_changing_piece_in_front_of_repeated_content():
    a = fingerprint("Time: 10:01\n" + STATIC)
    b = fingerprint("Time: 10:02\n" + STATIC)
    o = overlap(*a, *b)
    assert o.shared_prefix == 0 and not o.identical
    assert o.rematched == a[0] - 256  # everything after the first block matches again
    same = overlap(*a, *a)
    assert same.identical and same.shared_prefix == a[0]
    tail = overlap(*fingerprint(STATIC + "Time: 10:01"), *fingerprint(STATIC + "Time: 10:02"))
    assert tail.shared_prefix >= 32768 and tail.rematched == 0


# Adapters -------------------------------------------------------------------------------

def test_request_log_reads_prompt_text_or_logged_fingerprint():
    base = {"ts": "2026-12-01T00:00:00Z", "model": "claude-opus-5-5", "input_tokens": 10}
    with_text = parse_row(base | {"system": "Be brief.", "messages": [{"role": "user", "content": "hi"}]})
    assert (with_text.prompt_bytes, with_text.prompt_blocks) == fingerprint(
        prompt_text("Be brief.", [{"role": "user", "content": "hi"}]))
    logged = parse_row(base | {"prompt_fp": fingerprint_field("hello")})
    assert logged.prompt_bytes == 5
    assert parse_row(base).prompt_bytes is None and parse_row(base).prompt_blocks == ()


def test_litellm_langfuse_and_otel_read_prompts():
    messages = [{"role": "user", "content": "hi"}]
    lite = row_record({"request_id": "r1", "spend": 0.1, "model": "claude-opus-5-5", "prompt_tokens": 5,
                       "completion_tokens": 1, "startTime": "2026-12-01T00:00:00Z",
                       "proxy_server_request": {"model": "x", "messages": messages}})
    assert lite.prompt_bytes == len(prompt_text(messages).encode())
    empty = row_record({"request_id": "r2", "spend": 0.1, "model": "claude-opus-5-5", "prompt_tokens": 5,
                        "proxy_server_request": {}, "messages": {}})
    assert empty.prompt_bytes is None
    obs = observation_record({"type": "GENERATION", "model": "claude-opus-5-5", "traceId": "t",
                              "startTime": "2026-12-01T00:00:00Z", "usageDetails": {"input": 5},
                              "input": messages})
    assert obs.prompt_bytes == len(prompt_text(messages).encode())
    span = span_record({"traceId": "t", "startTimeUnixNano": "1764547200000000000", "attributes": [
        {"key": "gen_ai.operation.name", "value": {"stringValue": "chat"}},
        {"key": "gen_ai.request.model", "value": {"stringValue": "claude-opus-5-5"}},
        {"key": "gen_ai.usage.input_tokens", "value": {"intValue": "5"}},
        {"key": "gen_ai.system_instructions", "value": {"stringValue": "[{\"type\":\"text\",\"content\":\"Be brief\"}]"}},
        {"key": "gen_ai.input.messages", "value": {"stringValue": json.dumps(messages)}},
    ]}, {})
    assert span.prompt_bytes and len(span.prompt_blocks) == 1


def test_baseline_never_keeps_fingerprints(make_record):
    record = make_record(prompt_bytes=5, prompt_blocks=fingerprint("hello")[1], output_tokens=3)
    assert "prompt" not in render_baseline([record], ["x"])


# Findings -------------------------------------------------------------------------------

def _calls(make_record, texts, *, route="support", tasks=None, gap=60):
    records = []
    for i, text in enumerate(texts):
        size, blocks = fingerprint(text)
        records.append(make_record(
            route=route, task_id=(tasks[i] if tasks else f"t{i}"), per_request=True,
            uncached_input_tokens=size // 4, output_tokens=100, prompt_bytes=size, prompt_blocks=blocks,
            start=T0 + timedelta(seconds=i * gap), end=T0 + timedelta(seconds=i * gap)))
    return records


def test_volatile_prefix_is_a_free_win(table, make_record):
    texts = [f"Current time: 2026-12-01T10:{i:02d}:00Z\n{STATIC}Question {i}" for i in range(30)]
    profile = build_profile(_calls(make_record, texts), table)
    found = [f for f in find_opportunities(profile) if f.key.startswith("volatile-prefix")]
    assert len(found) == 1
    finding = found[0]
    assert finding.kind == FREE and finding.savings > 0
    assert "route 'support' on claude-opus-5-5" in finding.title
    assert "between about token 0 and 64" in finding.basis
    assert "cache_control" in finding.action
    # each prompt is ~12K tokens at $4/M, about 99% of it would be read at $0.20/M instead
    per_call = profile.total.cost.uncached_input / 30
    assert finding.savings == pytest.approx(29 * per_call * 0.95 * (1 - 0.2 / 4), rel=0.06)


def test_stable_prefix_raises_no_prefix_finding(table, make_record):
    texts = [f"{STATIC}Current time: 2026-12-01T10:{i:02d}:00Z\nQuestion {i}" for i in range(30)]
    profile = build_profile(_calls(make_record, texts), table)
    assert not [f for f in find_opportunities(profile) if f.key.startswith("volatile-prefix")]


def test_distinct_prompts_raise_no_prefix_finding(table, make_record):
    texts = [f"Summarize document {i}:\n" + (f"word{i} " * 3000) for i in range(30)]
    profile = build_profile(_calls(make_record, texts), table)
    assert not [f for f in find_opportunities(profile) if f.key.startswith("volatile-prefix")]


def test_identical_prompts_across_tasks_are_a_tradeoff(table, make_record):
    texts = ["Classify this ticket: printer is on fire"] * 12 + [f"Classify this ticket: case {i}" for i in range(5)]
    profile = build_profile(_calls(make_record, texts, route="triage"), table)
    found = [f for f in find_opportunities(profile) if f.key == "identical-prompts"]
    assert len(found) == 1 and found[0].kind == TRADEOFF
    assert found[0].title.startswith("11 requests")
    assert "most on 'triage', 11" in found[0].basis


def test_identical_prompts_ignore_reruns_inside_one_task(table, make_record):
    texts = ["Same prompt"] * 12
    profile = build_profile(_calls(make_record, texts, tasks=["one"] * 12), table)
    keys = [f.key for f in find_opportunities(profile)]
    assert "identical-prompts" not in keys and "repeat-calls" in keys


def test_repeat_calls_use_fingerprints_when_present(table, make_record):
    # same size, different text: not a re-run once fingerprints are known
    texts = [f"Step {i}: " + "x" * 2000 for i in range(5)]
    profile = build_profile(_calls(make_record, texts, tasks=["one"] * 5, gap=10), table)
    assert "repeat-calls" not in [f.key for f in find_opportunities(profile)]


# Request sizes --------------------------------------------------------------------------

def test_percentile_nearest_rank():
    assert percentile([5], 0.95) == 5
    assert percentile(list(range(1, 101)), 0.5) == 50
    assert percentile(list(range(1, 101)), 0.95) == 95


def test_request_sizes_and_growth(table, make_record):
    records = []
    for task in range(4):
        for call in range(5):  # input grows by 1,000 tokens a call
            records.append(make_record(route="agent", task_id=f"a{task}", per_request=True,
                                       uncached_input_tokens=2000 + 1000 * call, output_tokens=100 + call,
                                       start=T0 + timedelta(minutes=task * 10 + call)))
    records += [make_record(route="tiny", per_request=True, output_tokens=5) for _ in range(3)]  # too few rows
    profile = build_profile(records, table)
    [agent] = request_sizes(profile)
    assert agent.route == "agent" and agent.requests == 20
    assert agent.input_p50 == 4000 and agent.input_p95 == 6000 and agent.output_max == 104
    assert agent.growth_per_call == 1000 and agent.growth_tasks == 4
    markdown = render_markdown(profile, [])
    assert "## Request sizes" in markdown and "| agent | 20 | 4,000 | 6,000 |" in markdown and "+1,000 |" in markdown
    assert json.loads(render_json(profile, []))["request_sizes"][0]["input_growth_per_call"] == 1000


def test_request_sizes_from_a_request_log(tmp_path, table):
    log = tmp_path / "calls.jsonl"
    log.write_text("".join(json.dumps({"ts": f"2026-12-01T00:0{i}:00Z", "model": "claude-opus-5-5", "route": "r",
                                       "input_tokens": 100 * (i + 1), "output_tokens": 10,
                                       "system": "Be brief.", "messages": [{"role": "user", "content": f"q{i}"}]}) + "\n"
                           for i in range(6)), encoding="utf-8")
    records = load_file(log)
    assert all(r.prompt_bytes for r in records)
    [row] = request_sizes(build_profile(records, table))
    assert row.requests == 6 and row.growth_per_call is None
