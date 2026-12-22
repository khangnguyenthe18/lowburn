"""The support agent on Gemini: agent.py's manual tool loop in Gemini's API shape.

The loop is append-only: each model turn goes back as the SDK returned it, so thought
signatures survive, which Gemini 3 and later need for multi-turn function calling. It
stops at the first submit_resolution call and gives up after the arm's turn limit.
"""

from __future__ import annotations

import importlib
import json
import os
from datetime import UTC, datetime
from typing import Any, Callable

from google.genai import errors

from .agent import CallLog, FatalAPIError, TaskResult
from .budget import BudgetExceeded, Ledger
from .cases import Case
from .gemini_arms import GeminiArm, build_gemini_request, first_user_content
from .tools import SUBMIT_TOOL, ToolError, run_tool

PROVIDER = "google"


def _transport_errors() -> tuple[type[Exception], ...]:
    """Connection and timeout errors of the HTTP libraries google-genai may send with: httpx2
    from version 3 on, httpx before it (and in 3 when the caller passes an httpx client)."""
    found = []
    for name in ("httpx2", "httpx"):
        try:
            found.append(importlib.import_module(name).TransportError)
        except ImportError:
            continue
    return tuple(found)


TRANSPORT_ERRORS = _transport_errors()
REQUEST_TIMEOUT_MS = 120_000
# Free-tier per-minute limits are low: back off up to a minute before giving up.
RETRY_ATTEMPTS = 6
RETRY_INITIAL_DELAY_S = 5.0
RETRY_MAX_DELAY_S = 60.0

_FATAL_CODES = {400, 401, 403, 404}  # bad request, bad key, no access, unknown model
_BLOCKED = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION", "LANGUAGE"}
_KEY_VARS = ("GEMINI_API_KEY", "GOOGLE_API_KEY")


def make_gemini_client() -> Any:
    """A real client. The key comes from the environment, never from code or arguments."""
    if not any(os.environ.get(name) for name in _KEY_VARS):
        raise SystemExit("no Gemini key in the environment: set GEMINI_API_KEY "
                         "(Google AI Studio > Get API key), then open a new terminal")
    from google import genai
    from google.genai import types

    return genai.Client(http_options=types.HttpOptions(
        timeout=REQUEST_TIMEOUT_MS,
        retry_options=types.HttpRetryOptions(
            attempts=RETRY_ATTEMPTS, initial_delay=RETRY_INITIAL_DELAY_S, max_delay=RETRY_MAX_DELAY_S),
    ))


def _jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json", exclude_none=True)
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    if hasattr(value, "__dict__"):
        return vars(value)
    return str(value)


def _usage_dict(usage: Any) -> dict[str, Any]:
    if usage is None:
        return {}
    if isinstance(usage, dict):
        return usage
    return usage.model_dump(mode="json", exclude_none=True)


def _name(value: Any) -> str | None:
    """Enum member or plain string -> its name, e.g. FinishReason.STOP -> 'STOP'."""
    if value is None:
        return None
    return str(getattr(value, "value", value))


def _function_calls(candidate: Any) -> list[Any]:
    content = getattr(candidate, "content", None)
    parts = getattr(content, "parts", None) or []
    return [part.function_call for part in parts if getattr(part, "function_call", None)]


def _function_responses(calls: list[Any], verbose: bool) -> dict[str, Any]:
    parts = []
    for call in calls:
        try:
            payload = {"output": run_tool(call.name, dict(call.args or {}), verbose)}
        except (ToolError, KeyError, AttributeError, TypeError) as exc:
            payload = {"error": str(exc)}
        response: dict[str, Any] = {"name": call.name, "response": payload}
        if getattr(call, "id", None):
            response["id"] = call.id
        parts.append({"function_response": response})
    return {"role": "user", "parts": parts}


def _call(client: Any, request: dict[str, Any], ledger: Ledger, arm: GeminiArm) -> tuple[Any, dict, float]:
    """One API call under the budget: returns (response, usage, cost).

    Raises BudgetExceeded before calling when the worst case would pass the cap, and
    FatalAPIError for errors every later call would repeat. Other API errors propagate."""
    request_chars = len(json.dumps(request, default=_jsonable))
    reservation = ledger.reserve(ledger.worst_case(arm.model, request_chars, arm.max_output_tokens))
    try:
        response = client.models.generate_content(**request)
    except errors.ClientError as exc:
        ledger.release(reservation)
        if exc.code in _FATAL_CODES:
            raise FatalAPIError(f"{exc.code} {exc.status}: {exc.message}") from exc
        raise
    except Exception:
        ledger.release(reservation)
        raise
    try:
        usage = _usage_dict(getattr(response, "usage_metadata", None))
        cost = ledger.cost_of(arm.model, usage, provider=PROVIDER)
    except Exception:
        ledger.commit(reservation, reservation.amount)   # the call was made: count its worst case
        raise
    ledger.commit(reservation, cost)
    return response, usage, cost


def run_gemini_task(client: Any, arm: GeminiArm, case: Case, repeat: int, ledger: Ledger,
                    now: Callable[[], datetime] = datetime.now) -> TaskResult:
    result = TaskResult(arm=arm.name, case_id=case.id, repeat=repeat)
    contents: list[Any] = [first_user_content(arm, case)]

    for _ in range(arm.max_turns):
        request = build_gemini_request(arm, contents, now)
        try:
            response, usage, cost = _call(client, request, ledger, arm)
        except BudgetExceeded as exc:
            result.error, result.stop = f"budget cap: {exc}", "budget"
            return result
        except FatalAPIError as exc:
            result.error, result.stop = str(exc), "fatal"
            return result
        except errors.APIError as exc:
            if exc.code == 429:  # still limited after the SDK's retries: usually a daily quota
                result.error, result.stop = "rate limited after SDK retries (quota?)", "rate_limit"
            else:
                result.error = f"API error {exc.code}"
            return result
        except TRANSPORT_ERRORS as exc:  # includes timeouts
            result.error = f"connection error: {type(exc).__name__}"
            return result

        candidates = getattr(response, "candidates", None) or []
        candidate = candidates[0] if candidates else None
        finish = _name(getattr(candidate, "finish_reason", None))
        result.calls.append(CallLog(
            ts=datetime.now(UTC).isoformat(), model=arm.model, usage=usage,
            stop_reason=finish.lower() if finish else None, cost_usd=cost,
            request_id=getattr(response, "response_id", None), fallback_ran=False))

        if candidate is None:
            reason = _name(getattr(getattr(response, "prompt_feedback", None), "block_reason", None))
            result.error = f"prompt blocked: {reason.lower() if reason else 'no candidates'}"
            return result
        if finish in _BLOCKED:
            result.error = f"blocked: {finish.lower()}"
            return result
        if finish == "MAX_TOKENS":
            result.error = "hit max_tokens"
            return result

        calls = _function_calls(candidate)
        submit = next((call for call in calls if call.name == SUBMIT_TOOL), None)
        if submit is not None:
            result.submission = dict(submit.args or {})
            return result
        if not calls:
            ended = finish in (None, "STOP")
            result.error = "ended without submitting a resolution" if ended else f"finish_reason {finish.lower()}"
            return result
        contents.append(candidate.content)
        contents.append(_function_responses(calls, arm.verbose_tools))

    result.error = f"no resolution within {arm.max_turns} turns"
    return result
