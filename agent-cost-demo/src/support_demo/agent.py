"""The support agent: a manual tool-use loop that records the usage of every call.

The loop is append-only (assistant content goes back unchanged), stops at the first
submit_resolution call, and gives up after the arm's turn limit.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Callable

import anthropic

from .arms import Arm, build_request, first_user_message
from .budget import BudgetExceeded, Ledger
from .cases import Case
from .tools import SUBMIT_TOOL, ToolError, run_tool


class FatalAPIError(RuntimeError):
    """An error every later call would repeat (bad request, auth): stop the whole run."""


@dataclass
class CallLog:
    ts: str
    model: str
    usage: dict[str, Any]
    stop_reason: str | None
    cost_usd: float
    request_id: str | None
    fallback_ran: bool


@dataclass
class TaskResult:
    arm: str
    case_id: str
    repeat: int
    submission: dict[str, Any] | None = None
    error: str | None = None
    # Set when the whole run must stop after this task: "budget" or "fatal".
    stop: str | None = None
    calls: list[CallLog] = field(default_factory=list)

    @property
    def cost_usd(self) -> float:
        return sum(call.cost_usd for call in self.calls)


def _usage_dict(usage: Any) -> dict[str, Any]:
    if isinstance(usage, dict):
        return usage
    return usage.model_dump(exclude_none=True)


def _fallback_ran(usage: dict[str, Any]) -> bool:
    return any(item.get("type") == "fallback_message" for item in usage.get("iterations") or [])


def _tool_results(tool_uses: list[Any], verbose: bool) -> list[dict[str, Any]]:
    results = []
    for block in tool_uses:
        try:
            content, is_error = run_tool(block.name, dict(block.input), verbose), False
        except (ToolError, KeyError, AttributeError) as exc:
            content, is_error = f"Error: {exc}", True
        result = {"type": "tool_result", "tool_use_id": block.id, "content": content}
        if is_error:
            result["is_error"] = True
        results.append(result)
    return results


def _call(client: Any, request: dict[str, Any], ledger: Ledger, arm: Arm) -> tuple[Any, dict, float]:
    """One API call under the budget: returns (response, usage, cost).

    Raises BudgetExceeded before calling when the worst case would pass the cap, and
    FatalAPIError for errors every later call would repeat. Other API errors propagate."""
    request_chars = len(json.dumps(request, default=str))
    reservation = ledger.reserve(ledger.worst_case(arm.model, request_chars, arm.max_tokens))
    try:
        response = client.beta.messages.create(**request)
    except (anthropic.BadRequestError, anthropic.AuthenticationError,
            anthropic.PermissionDeniedError, anthropic.NotFoundError) as exc:
        ledger.release(reservation)
        raise FatalAPIError(f"{type(exc).__name__}: {exc}") from exc
    except Exception:
        ledger.release(reservation)
        raise
    try:
        usage = _usage_dict(response.usage)
        cost = ledger.cost_of(response.model, usage)
    except Exception:
        ledger.commit(reservation, reservation.amount)   # the call was made: count its worst case
        raise
    ledger.commit(reservation, cost)
    return response, usage, cost


def run_task(client: Any, arm: Arm, case: Case, repeat: int, ledger: Ledger,
             now: Callable[[], datetime] = datetime.now) -> TaskResult:
    result = TaskResult(arm=arm.name, case_id=case.id, repeat=repeat)
    messages: list[dict[str, Any]] = [first_user_message(arm, case)]

    for _ in range(arm.max_turns):
        request = build_request(arm, messages, now)
        try:
            response, usage, cost = _call(client, request, ledger, arm)
        except BudgetExceeded as exc:
            result.error, result.stop = f"budget cap: {exc}", "budget"
            return result
        except FatalAPIError as exc:
            result.error, result.stop = str(exc), "fatal"
            return result
        except anthropic.RateLimitError:
            result.error = "rate limited after SDK retries"
            return result
        except anthropic.APIStatusError as exc:
            result.error = f"API error {exc.status_code}"
            return result
        except anthropic.APIConnectionError as exc:  # includes timeouts
            result.error = f"connection error: {type(exc).__name__}"
            return result

        result.calls.append(CallLog(
            ts=datetime.now(UTC).isoformat(), model=response.model, usage=usage,
            stop_reason=response.stop_reason, cost_usd=cost,
            request_id=getattr(response, "_request_id", None), fallback_ran=_fallback_ran(usage)))

        if response.stop_reason == "refusal":
            result.error = "refusal"
            return result
        if response.stop_reason == "max_tokens":
            result.error = "hit max_tokens"
            return result

        tool_uses = [block for block in response.content if block.type == "tool_use"]
        submit = next((block for block in tool_uses if block.name == SUBMIT_TOOL), None)
        if submit is not None:
            result.submission = dict(submit.input)
            return result

        messages.append({"role": "assistant", "content": response.content})
        if response.stop_reason == "pause_turn":
            continue
        if not tool_uses:
            result.error = "ended without submitting a resolution"
            return result
        messages.append({"role": "user", "content": _tool_results(tool_uses, arm.verbose_tools)})

    result.error = f"no resolution within {arm.max_turns} turns"
    return result
