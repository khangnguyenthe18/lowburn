import itertools
import json
from datetime import datetime, timedelta
from types import SimpleNamespace

import anthropic
import httpx2
import pytest

from cost_profiler.adapters import load_file
from cost_profiler.pricing import load_price_table
from support_demo.agent import run_task
from support_demo.arms import ARMS
from support_demo.budget import Ledger
from support_demo.cases import CASES
from support_demo.fake import FakeClient
from support_demo.run import main

TABLE = load_price_table()
CASE = CASES[0]
USAGE = {"input_tokens": 100, "output_tokens": 10}


def _ledger(tmp_path, cap=20.0):
    return Ledger(tmp_path / "ledger.json", cap, TABLE)


class Scripted:
    """Client whose responses come from a list; each item is a response or an exception."""

    def __init__(self, *responses):
        self._responses = list(responses)
        self.requests = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.requests.append(request)
        item = self._responses.pop(0) if len(self._responses) > 1 else self._responses[0]
        if isinstance(item, Exception):
            raise item
        return item


def _response(stop_reason, *blocks):
    return SimpleNamespace(content=list(blocks), stop_reason=stop_reason, model="claude-opus-5-5",
                           usage=dict(USAGE), _request_id="req_1")


def _tool(name, tool_input, block_id="toolu_1"):
    return SimpleNamespace(type="tool_use", id=block_id, name=name, input=tool_input)


TEXT = SimpleNamespace(type="text", text="Let me think about that.")
HTTP_REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


def _status_error(cls, status):
    return cls("boom", response=httpx2.Response(status, request=HTTP_REQUEST), body=None)


def test_fake_client_solves_case_and_logs_usage(tmp_path):
    ledger = _ledger(tmp_path)
    result = run_task(FakeClient(CASES), ARMS["free-wins"], CASE, 1, ledger)
    assert result.error is None and result.stop is None
    assert result.submission["order_id"] == CASE.expected.order_id
    assert len(result.calls) == 2
    assert result.cost_usd == pytest.approx(ledger.spent)


def test_tool_results_go_back_and_errors_are_flagged(tmp_path):
    client = Scripted(
        _response("tool_use", _tool("get_order", {"order_id": "O-9999"})),
        _response("tool_use", _tool("submit_resolution", {"order_id": "O-1001", "action": "refund",
                                                          "refund_amount": 165.0, "reply_to_customer": "ok"}, "toolu_2")),
    )
    result = run_task(client, ARMS["free-wins"], CASE, 1, _ledger(tmp_path))
    assert result.submission["action"] == "refund"
    sent_back = client.requests[1]["messages"][-1]["content"][0]
    assert sent_back["tool_use_id"] == "toolu_1" and sent_back["is_error"] is True


@pytest.mark.parametrize(("response", "error"), [
    (_response("end_turn", TEXT), "ended without submitting"),
    (_response("refusal"), "refusal"),
    (_response("max_tokens", TEXT), "max_tokens"),
])
def test_unsuccessful_endings(tmp_path, response, error):
    result = run_task(Scripted(response), ARMS["free-wins"], CASE, 1, _ledger(tmp_path))
    assert error in result.error
    assert result.submission is None and len(result.calls) == 1


def test_turn_limit(tmp_path):
    loop = _response("tool_use", _tool("get_order", {"order_id": "O-1001"}))
    result = run_task(Scripted(loop), ARMS["free-wins"], CASE, 1, _ledger(tmp_path))
    assert "within 8 turns" in result.error and len(result.calls) == 8


def test_budget_stop_keeps_paid_calls(tmp_path):
    ledger = _ledger(tmp_path, cap=0.40)
    loop = _response("tool_use", _tool("get_order", {"order_id": "O-1001"}))
    loop.usage = {"input_tokens": 1000, "output_tokens": 15_000}   # $0.304 actually spent
    # After that call, a second worst case (16K output = $0.32) no longer fits under $0.40.
    result = run_task(Scripted(loop), ARMS["free-wins"], CASE, 1, ledger)
    assert result.stop == "budget"
    assert len(result.calls) == 1 and ledger.spent > 0


@pytest.mark.parametrize(("exc", "stop", "error"), [
    (_status_error(anthropic.BadRequestError, 400), "fatal", "BadRequestError"),
    (_status_error(anthropic.AuthenticationError, 401), "fatal", "AuthenticationError"),
    (_status_error(anthropic.RateLimitError, 429), None, "rate limited"),
    (_status_error(anthropic.InternalServerError, 500), None, "API error 500"),
    (anthropic.APIConnectionError(request=HTTP_REQUEST), None, "connection error"),
    (anthropic.APITimeoutError(request=HTTP_REQUEST), None, "connection error"),
])
def test_api_errors(tmp_path, exc, stop, error):
    ledger = _ledger(tmp_path)
    result = run_task(Scripted(exc), ARMS["free-wins"], CASE, 1, ledger)
    assert result.stop == stop
    assert error in result.error
    assert ledger.spent == 0 and ledger.remaining == pytest.approx(ledger.cap)  # reservation released


def test_dry_run_end_to_end(tmp_path, capsys):
    runs = tmp_path / "runs"
    assert main(["--dry-run", "--runs-dir", str(runs), "--workers", "3"]) == 0
    [run_dir] = [d for d in runs.iterdir() if d.is_dir()]
    tasks = [json.loads(l) for l in (run_dir / "tasks.jsonl").read_text().splitlines()]
    assert len(tasks) == 3 * len(CASES) and all(t["passed"] for t in tasks)
    records = load_file(run_dir / "calls.jsonl")   # cost-profiler reads the call log
    assert {r.route for r in records} == {"baseline", "free-wins", "effort-medium"}
    summary = (run_dir / "summary.md").read_text()
    assert "| baseline |" in summary and "| free-wins |" in summary
    assert (runs / "ledger.dry-run.json").exists() and not (runs / "ledger.json").exists()


def test_baseline_never_reads_cache_and_free_wins_does(tmp_path):
    ticks = itertools.count()
    clock = lambda: datetime(2026, 12, 16, 9, 0, 0) + timedelta(seconds=next(ticks))  # noqa: E731
    client, ledger = FakeClient(CASES), _ledger(tmp_path)
    reads = {}
    for name in ("baseline", "free-wins"):
        results = [run_task(client, ARMS[name], case, 1, ledger, now=clock) for case in CASES[:4]]
        reads[name] = sum(c.usage["cache_read_input_tokens"] for r in results for c in r.calls)
    assert reads["baseline"] == 0
    assert reads["free-wins"] > 0


def test_budget_cap_stops_run_with_exit_3(tmp_path, capsys):
    runs = tmp_path / "runs"
    code = main(["--dry-run", "--runs-dir", str(runs), "--budget", "0.5", "--workers", "2"])
    assert code == 3
    ledger = json.loads((runs / "ledger.dry-run.json").read_text())
    assert ledger["spent_usd"] <= 0.5
    [run_dir] = [d for d in runs.iterdir() if d.is_dir()]
    calls = (run_dir / "calls.jsonl").read_text().splitlines()
    assert len(calls) == ledger["calls"]   # every paid call is logged


def test_unknown_arm_or_case(tmp_path):
    with pytest.raises(SystemExit):
        main(["--dry-run", "--runs-dir", str(tmp_path), "--arms", "nope"])
    with pytest.raises(SystemExit):
        main(["--dry-run", "--runs-dir", str(tmp_path), "--cases", "99-nope"])
