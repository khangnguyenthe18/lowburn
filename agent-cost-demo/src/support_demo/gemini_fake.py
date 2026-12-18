"""A stand-in for the Gemini client: exercises the whole pipeline without spending.

It solves each case with one get_order call and one correct submit_resolution, and
reports usage estimated from the request size, with a crude model of implicit caching:
a request reads its system instruction + tools prefix from cache when the same prefix
was seen before and is at least the 4,096-token minimum.
"""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace
from typing import Any

from .cases import Case
from .tools import SUBMIT_TOOL

_CHARS_PER_TOKEN = 4
MIN_CACHE_TOKENS = 4096


def _plain(value: Any) -> Any:
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    if hasattr(value, "__dict__"):
        return vars(value)
    return str(value)


def _tokens(value: Any) -> int:
    return len(json.dumps(value, default=_plain)) // _CHARS_PER_TOKEN


def _role(content: Any) -> str | None:
    return content.get("role") if isinstance(content, dict) else getattr(content, "role", None)


class FakeGeminiClient:
    def __init__(self, cases: list[Case], output_tokens: int = 250, thoughts_tokens: int = 150):
        self._cases = cases
        self._output_tokens = output_tokens
        self._thoughts_tokens = thoughts_tokens
        self._seen_prefixes: set[str] = set()
        self._lock = threading.Lock()
        self._counter = 0
        self.requests: list[dict[str, Any]] = []
        self.models = SimpleNamespace(generate_content=self.generate_content)

    def _case_for(self, contents: list[Any]) -> Case:
        first = json.dumps(contents[0], default=_plain)
        for case in self._cases:
            if json.dumps(case.message)[1:-1] in first:
                return case
        raise ValueError("fake client: unknown case")

    def _usage(self, model: str, contents: list[Any], config: dict[str, Any]) -> dict[str, Any]:
        prefix = json.dumps([model, config["system_instruction"], config["tools"]], default=_plain)
        prefix_tokens = len(prefix) // _CHARS_PER_TOKEN
        with self._lock:
            seen = prefix in self._seen_prefixes
            self._seen_prefixes.add(prefix)
        usage = {"prompt_token_count": _tokens([config["system_instruction"], config["tools"], contents]),
                 "candidates_token_count": self._output_tokens,
                 "thoughts_token_count": self._thoughts_tokens}
        if seen and prefix_tokens >= MIN_CACHE_TOKENS:
            usage["cached_content_token_count"] = prefix_tokens
        return usage

    def generate_content(self, *, model: str, contents: list[Any], config: dict[str, Any]) -> SimpleNamespace:
        self.requests.append({"model": model, "contents": list(contents), "config": config})
        case = self._case_for(contents)
        turns_done = sum(1 for item in contents if _role(item) == "model")
        with self._lock:
            self._counter += 1
            call_id = f"fc_fake_{self._counter}"
        if turns_done == 0:
            call = SimpleNamespace(id=call_id, name="get_order", args={"order_id": case.expected.order_id})
        else:
            call = SimpleNamespace(id=call_id, name=SUBMIT_TOOL, args={
                "order_id": case.expected.order_id, "action": case.expected.action,
                "refund_amount": case.expected.refund_amount, "reply_to_customer": "Done."})
        part = SimpleNamespace(function_call=call, text=None, thought_signature=b"fake-signature")
        candidate = SimpleNamespace(content=SimpleNamespace(role="model", parts=[part]), finish_reason="STOP")
        return SimpleNamespace(candidates=[candidate], usage_metadata=self._usage(model, contents, config),
                               prompt_feedback=None, response_id="resp_fake", model_version=model)
