"""Normalize how a response ended across providers.

Sources (checked 2026-12-19; Anthropic and AI SDK 2026-12-22):
  Anthropic Messages  stop_reason: end_turn, max_tokens, stop_sequence, tool_use, pause_turn,
                      refusal, model_context_window_exceeded, schema_enforcement_failed (the output
                      did not match the schema and has to be thrown away; beta also: compaction)
  AI SDK              finishReason: stop, length, content-filter, tool-calls, error, interrupted, other
  OpenAI Chat         choices[].finish_reason: stop, length, tool_calls, content_filter, function_call
  OpenAI Responses    status incomplete with incomplete_details.reason: max_output_tokens,
                      max_messages, content_filter, steered, reasoning_deadline_exceeded;
                      status failed or cancelled
  Gemini              candidates[].finishReason: STOP, MAX_TOKENS, SAFETY, RECITATION, LANGUAGE,
                      BLOCKLIST, PROHIBITED_CONTENT, SPII, MALFORMED_FUNCTION_CALL, ... CONTINUATION
  OpenTelemetry       gen_ai.response.finish_reasons (string[]); `error` and `interrupted` when the
                      generation ended abnormally
"""

from __future__ import annotations

from typing import Any

from .models import Finish

_COMPLETE = {"end_turn", "stop", "stop_sequence", "tool_use", "tool_calls", "function_call", "pause_turn",
             "compaction", "steered", "continuation", "completed"}
_TRUNCATED = {"max_tokens", "length", "max_output_tokens", "max_messages", "reasoning_deadline_exceeded"}
_CONTEXT_FULL = {"model_context_window_exceeded"}
_BLOCKED = {"refusal", "content_filter", "safety", "recitation", "language", "blocklist", "prohibited_content",
            "spii", "image_safety", "image_prohibited_content", "image_recitation", "escalation",
            "pup_limited_disabled"}
_FAILED = {"error", "interrupted", "failed", "cancelled", "malformed_function_call", "malformed_response",
           "unexpected_tool_call", "too_many_tool_calls", "missing_thought_signature", "schema_enforcement_failed"}
# When several choices disagree, the worst outcome wins.
_SEVERITY: dict[str, int] = {"complete": 0, "failed": 1, "truncated": 2, "context_full": 3, "blocked": 4}


def normalize(value: Any) -> Finish | None:
    """One provider reason (any case) to a Finish, or None when it is missing or unknown."""
    if value in (None, ""):
        return None
    reason = str(value).strip().lower().replace("-", "_")
    for names, finish in ((_TRUNCATED, "truncated"), (_CONTEXT_FULL, "context_full"), (_BLOCKED, "blocked"),
                          (_FAILED, "failed"), (_COMPLETE, "complete")):
        if reason in names:
            return finish  # type: ignore[return-value]
    return None


def worst(values: list[Any]) -> Finish | None:
    found = [f for f in (normalize(v) for v in values) if f is not None]
    return max(found, key=lambda f: _SEVERITY[f]) if found else None


def _first(items: Any, *keys: str) -> Any:
    if isinstance(items, list) and items and isinstance(items[0], dict):
        for key in keys:
            if items[0].get(key) not in (None, ""):
                return items[0][key]
    return None


def from_response(row: dict) -> Finish | None:
    """How a logged response ended: a flat stop_reason / finish_reason, OpenAI choices, a Responses
    status with incomplete_details, or Gemini candidates."""
    for key in ("stop_reason", "finish_reason", "finishReason"):
        if row.get(key) not in (None, ""):
            return normalize(row[key])
    details = row.get("incomplete_details")
    if isinstance(details, dict) and details.get("reason"):
        return normalize(details["reason"])
    status = row.get("status")
    if status in ("incomplete", "failed", "cancelled"):
        return "failed" if status != "incomplete" else None
    choice = _first(row.get("choices"), "finish_reason")
    if choice is not None:
        return normalize(choice)
    candidate = _first(row.get("candidates"), "finishReason", "finish_reason")
    if candidate is not None:
        return normalize(candidate)
    return normalize(status) if status == "completed" else None
