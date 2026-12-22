"""The Gemini arms, agent loop, fake client and --provider gemini runs. No network."""

import importlib
import importlib.util
import json
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest
from google.genai import errors, types

from cost_profiler.adapters import load_file
from cost_profiler.pricing import load_price_table
from support_demo.budget import Ledger
from support_demo.cases import CASES
from support_demo.compare import summarize
from support_demo.gemini_agent import TRANSPORT_ERRORS, make_gemini_client, run_gemini_task
from support_demo.gemini_arms import (
    FUNCTION_DECLARATIONS, GEMINI_ARMS, build_gemini_request, first_user_content,
)
from support_demo.gemini_fake import FakeGeminiClient
from support_demo.run import main
from support_demo.tools import SUBMIT_TOOL, TOOL_SCHEMAS

TABLE = load_price_table()
CASE = CASES[0]
ARM = GEMINI_ARMS["free-wins"]
USAGE = {"prompt_token_count": 1000, "candidates_token_count": 50, "thoughts_token_count": 50}
M = 1_000_000


def _ledger(tmp_path, cap=20.0):
    return Ledger(tmp_path / "ledger.json", cap, TABLE)


def _clock(second):
    return lambda: datetime(2026, 12, 16, 9, 30, second)


class Scripted:
    """Gemini-shaped client whose responses come from a list; items may be exceptions."""

    def __init__(self, *responses):
        self._responses = list(responses)
        self.requests = []
        self.models = SimpleNamespace(generate_content=self.generate_content)

    def generate_content(self, **request):
        self.requests.append(request)
        item = self._responses.pop(0) if len(self._responses) > 1 else self._responses[0]
        if isinstance(item, Exception):
            raise item
        return item


def _call(name, args, call_id="fc_1"):
    return SimpleNamespace(function_call=SimpleNamespace(id=call_id, name=name, args=args),
                           text=None, thought_signature=b"sig")


def _response(finish="STOP", *parts, usage=None):
    content = SimpleNamespace(role="model", parts=list(parts))
    return SimpleNamespace(candidates=[SimpleNamespace(content=content, finish_reason=finish)],
                           usage_metadata=dict(usage or USAGE), prompt_feedback=None, response_id="r1")


SUBMIT = _call(SUBMIT_TOOL, {"order_id": "O-1001", "action": "refund", "refund_amount": 165.0,
                             "reply_to_customer": "Refund on its way."}, "fc_2")


def _api_error(cls, code, status):
    return cls(code, {"error": {"code": code, "message": "boom", "status": status}})


# Arms and requests


def test_function_declarations_mirror_the_tools_in_gemini_schema():
    assert [d["name"] for d in FUNCTION_DECLARATIONS] == [t["name"] for t in TOOL_SCHEMAS]
    text = json.dumps(FUNCTION_DECLARATIONS)
    assert "additionalProperties" not in text and "strict" not in text
    submit = next(d for d in FUNCTION_DECLARATIONS if d["name"] == SUBMIT_TOOL)
    assert submit["parameters_json_schema"]["properties"]["refund_amount"] == {
        "anyOf": [{"type": "number"}, {"type": "null"}]}
    assert submit["parameters_json_schema"]["required"] == [
        "order_id", "action", "refund_amount", "reply_to_customer"]


def test_requests_validate_against_the_real_sdk_types():
    for arm in GEMINI_ARMS.values():
        request = build_gemini_request(arm, [first_user_content(arm, CASE)], _clock(1))
        config = types.GenerateContentConfig.model_validate(request["config"])
        assert config.automatic_function_calling.disable is True
        assert config.thinking_config.thinking_level.value == arm.thinking_level.upper()
        assert config.tools[0].function_declarations[0].parameters_json_schema
        types.Content.model_validate(request["contents"][0])


def test_function_response_turn_validates_against_sdk_types():
    from support_demo.gemini_agent import _function_responses
    turn = _function_responses([SimpleNamespace(id="fc_1", name="get_order", args={"order_id": "O-1001"})], False)
    content = types.Content.model_validate(turn)
    assert content.role == "user"
    assert content.parts[0].function_response.id == "fc_1"
    assert "O-1001" in content.parts[0].function_response.response["output"]


def test_baseline_system_instruction_changes_every_second():
    arm = GEMINI_ARMS["baseline"]
    first = build_gemini_request(arm, [], _clock(1))["config"]["system_instruction"]
    second = build_gemini_request(arm, [], _clock(2))["config"]["system_instruction"]
    assert first != second and first.startswith("Current date and time:")


@pytest.mark.parametrize("name", ["free-wins", "thinking-medium", "thinking-low", "flash"])
def test_fixed_arms_keep_a_byte_stable_prefix(name):
    arm = GEMINI_ARMS[name]
    first = build_gemini_request(arm, [], _clock(1))["config"]
    second = build_gemini_request(arm, [], _clock(59))["config"]
    assert first["system_instruction"] == second["system_instruction"]
    assert "2026-12-10" in first_user_content(arm, CASE)["parts"][0]["text"]


def test_request_holds_a_snapshot_of_contents():
    contents = [first_user_content(ARM, CASE)]
    request = build_gemini_request(ARM, contents, _clock(1))
    contents.append({"role": "user", "parts": [{"text": "later"}]})
    assert len(request["contents"]) == 1


# The loop


def test_fake_client_happy_path_keeps_model_turns_unchanged(tmp_path):
    client = FakeGeminiClient(CASES)
    result = run_gemini_task(client, GEMINI_ARMS["baseline"], CASE, 1, _ledger(tmp_path))
    assert result.error is None and result.submission["action"] == CASE.expected.action
    assert len(result.calls) == 2
    second = client.requests[1]["contents"]
    model_turn, tool_turn = second[1], second[2]
    assert model_turn.parts[0].thought_signature == b"fake-signature"  # the SDK object, untouched
    response = tool_turn["parts"][0]["function_response"]
    assert tool_turn["role"] == "user" and response["id"] == model_turn.parts[0].function_call.id
    assert "\n  " in response["response"]["output"]  # baseline: verbose, pretty-printed records


def test_lean_tools_on_free_wins(tmp_path):
    client = FakeGeminiClient(CASES)
    run_gemini_task(client, ARM, CASE, 1, _ledger(tmp_path))
    output = client.requests[1]["contents"][2]["parts"][0]["function_response"]["response"]["output"]
    assert "\n" not in output and "audit_log" not in output


def test_tool_errors_go_back_to_the_model(tmp_path):
    client = Scripted(_response("STOP", _call("get_order", {"order_id": "O-9999"})), _response("STOP", SUBMIT))
    result = run_gemini_task(client, ARM, CASE, 1, _ledger(tmp_path))
    assert result.submission is not None
    sent = client.requests[1]["contents"][2]["parts"][0]["function_response"]["response"]
    assert "error" in sent and "O-9999" in sent["error"]


@pytest.mark.parametrize("finish, parts, error", [
    ("MAX_TOKENS", [], "hit max_tokens"),
    ("SAFETY", [], "blocked: safety"),
    ("STOP", [SimpleNamespace(function_call=None, text="Let me think.")], "ended without submitting a resolution"),
    ("MALFORMED_FUNCTION_CALL", [], "finish_reason malformed_function_call"),
    (types.FinishReason.RECITATION, [], "blocked: recitation"),
])
def test_stop_conditions_end_the_task_and_log_the_call(tmp_path, finish, parts, error):
    result = run_gemini_task(Scripted(_response(finish, *parts)), ARM, CASE, 1, _ledger(tmp_path))
    assert result.error == error and result.stop is None
    assert len(result.calls) == 1 and result.calls[0].cost_usd > 0


def test_blocked_prompt_without_candidates(tmp_path):
    response = SimpleNamespace(candidates=None, usage_metadata=dict(USAGE), response_id="r1",
                               prompt_feedback=SimpleNamespace(block_reason=types.BlockedReason.SAFETY))
    result = run_gemini_task(Scripted(response), ARM, CASE, 1, _ledger(tmp_path))
    assert result.error == "prompt blocked: safety"
    assert len(result.calls) == 1


def test_turn_limit(tmp_path):
    arm = ARM.model_copy(update={"max_turns": 3})
    client = Scripted(_response("STOP", _call("get_order", {"order_id": "O-1001"})))
    result = run_gemini_task(client, arm, CASE, 1, _ledger(tmp_path))
    assert result.error == "no resolution within 3 turns" and len(result.calls) == 3


@pytest.mark.parametrize("exc, stop, error", [
    (_api_error(errors.ClientError, 400, "INVALID_ARGUMENT"), "fatal", "400 INVALID_ARGUMENT: boom"),
    (_api_error(errors.ClientError, 403, "PERMISSION_DENIED"), "fatal", "403 PERMISSION_DENIED: boom"),
    (_api_error(errors.ClientError, 429, "RESOURCE_EXHAUSTED"), "rate_limit", "rate limited after SDK retries (quota?)"),
    (_api_error(errors.ServerError, 503, "UNAVAILABLE"), None, "API error 503"),
    # A timeout from each HTTP library installed: google-genai 3 uses httpx2, 2.x httpx.
    *[(importlib.import_module(name).ConnectTimeout("slow"), None, "connection error: ConnectTimeout")
      for name in ("httpx2", "httpx") if importlib.util.find_spec(name)],
])
def test_api_errors(tmp_path, exc, stop, error):
    ledger = _ledger(tmp_path)
    result = run_gemini_task(Scripted(exc), ARM, CASE, 1, ledger)
    assert (result.stop, result.error) == (stop, error)
    assert result.calls == [] and ledger.spent == 0 and ledger.remaining == pytest.approx(20.0)


def test_budget_cap_stops_before_calling(tmp_path):
    client = Scripted(_response("STOP", SUBMIT))
    result = run_gemini_task(client, ARM, CASE, 1, _ledger(tmp_path, cap=0.01))
    assert result.stop == "budget" and client.requests == []


def test_cost_from_real_sdk_usage_object(tmp_path):
    usage = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=5000, cached_content_token_count=4096, candidates_token_count=200,
        thoughts_token_count=300, total_token_count=5500)
    response = _response(types.FinishReason.STOP, SUBMIT)
    response.usage_metadata = usage
    result = run_gemini_task(Scripted(response), ARM, CASE, 1, _ledger(tmp_path))
    expected = (904 * 1.50 + 4096 * 0.075 + 500 * 7.50) / M
    assert result.calls[0].cost_usd == pytest.approx(expected)
    assert result.calls[0].stop_reason == "stop"
    assert result.calls[0].usage["cached_content_token_count"] == 4096


def test_ledger_prices_gemini_usage(tmp_path):
    ledger = _ledger(tmp_path)
    assert ledger.cost_of("gemini-4-hydrogen", USAGE, provider="google") == pytest.approx(
        (1000 * 1.50 + 100 * 7.50) / M)


def test_fake_client_caches_only_prefixes_over_the_minimum():
    client = FakeGeminiClient(CASES)
    big = {"system_instruction": "x" * 20_000, "tools": []}
    small = {"system_instruction": "y" * 100, "tools": []}
    contents = [first_user_content(ARM, CASE)]
    assert "cached_content_token_count" not in client.generate_content(model="m", contents=contents, config=big).usage_metadata
    assert client.generate_content(model="m", contents=contents, config=big).usage_metadata["cached_content_token_count"] >= 4096
    client.generate_content(model="m", contents=contents, config=small)
    assert "cached_content_token_count" not in client.generate_content(model="m", contents=contents, config=small).usage_metadata


# The real client


def test_real_client_needs_a_key_in_the_environment(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="GEMINI_API_KEY"):
        make_gemini_client()


def test_real_client_is_built_without_network(monkeypatch):
    from google import genai
    monkeypatch.setenv("GEMINI_API_KEY", "placeholder-not-a-real-key")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    assert isinstance(make_gemini_client(), genai.Client)


# Runs and the comparison table


def test_gemini_dry_run_end_to_end(tmp_path, capsys):
    runs = tmp_path / "runs"
    assert main(["--provider", "gemini", "--dry-run", "--runs-dir", str(runs), "--limit", "3"]) == 0
    run_dir = next(p for p in runs.iterdir() if p.is_dir())
    records = load_file(run_dir / "calls.jsonl")
    assert len(records) == 3 * 3 * 2 and {r.provider for r in records} == {"google"}
    assert {r.route for r in records} == {"baseline", "free-wins", "thinking-medium"}
    summary = (run_dir / "summary.md").read_text("utf-8")
    rows = [line.split("|")[1].strip() for line in summary.splitlines() if line.startswith("| ")][1:]
    assert rows == ["baseline", "free-wins", "thinking-medium"]
    assert "gemini" in capsys.readouterr().out


def test_gemini_rejects_claude_arm_names(tmp_path):
    with pytest.raises(SystemExit, match="unknown arms"):
        main(["--provider", "gemini", "--dry-run", "--runs-dir", str(tmp_path), "--arms", "effort-medium"])


def _write_run(run_dir, provider, usage):
    run_dir.mkdir()
    call = {"ts": "2026-12-16T10:00:00+00:00", "model": "gemini-4-hydrogen" if provider == "google" else "claude-opus-5-5",
            "provider": provider, "route": "free-wins", "task_id": "free-wins/c/r1", "task_success": True, "usage": usage}
    task = {"arm": "free-wins", "case_id": "c", "repeat": 1, "passed": True, "reasons": [], "error": None,
            "calls": 1, "cost_usd": 0.01, "reply_words": 10, "submission": {}}
    (run_dir / "calls.jsonl").write_text(json.dumps(call) + "\n", "utf-8")
    (run_dir / "tasks.jsonl").write_text(json.dumps(task) + "\n", "utf-8")
    return run_dir


def test_compare_reads_gemini_cache_hits(tmp_path):
    run = _write_run(tmp_path / "g", "google", {"prompt_token_count": 5000, "cached_content_token_count": 4000,
                                                "candidates_token_count": 100, "thoughts_token_count": 20})
    row = next(line for line in summarize([run]).splitlines() if line.startswith("| free-wins"))
    cells = [c.strip() for c in row.split("|")]
    assert cells[7:10] == ["5,000", "80%", "120"]


def test_compare_refuses_to_merge_providers(tmp_path):
    gemini = _write_run(tmp_path / "g", "google", USAGE)
    claude = _write_run(tmp_path / "c", "anthropic", {"input_tokens": 10, "output_tokens": 5})
    assert "mix providers" in summarize([gemini, claude])


def test_transport_errors_cover_the_sdk_http_library():
    import google.genai._api_client as api_client
    libraries = [lib for lib in (getattr(api_client, "httpx2", None), getattr(api_client, "httpx", None)) if lib]
    assert libraries and all(lib.TransportError in TRANSPORT_ERRORS for lib in libraries)
