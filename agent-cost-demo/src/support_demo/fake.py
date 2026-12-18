"""A stand-in for the Anthropic client: exercises the whole pipeline without spending.

It solves each case with one get_order call and one correct submit_resolution, and
reports token usage estimated from the request size, with a crude cache simulation:
a request whose tools + system prefix was seen before reads it from cache.
"""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace
from typing import Any

from .cases import Case
from .tools import SUBMIT_TOOL

_CHARS_PER_TOKEN = 4


def _tokens(value: Any) -> int:
    return len(json.dumps(value, default=str)) // _CHARS_PER_TOKEN


class FakeClient:
    def __init__(self, cases: list[Case], output_tokens: int = 250):
        self._cases = cases
        self._output_tokens = output_tokens
        self._seen_prefixes: set[str] = set()
        self._lock = threading.Lock()
        self._counter = 0
        self.requests: list[dict[str, Any]] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def _case_for(self, request: dict[str, Any]) -> Case:
        first = json.dumps(request["messages"][0]["content"], default=str)
        for case in self._cases:
            if json.dumps(case.message)[1:-1] in first:
                return case
        raise ValueError("fake client: unknown case")

    def _usage(self, request: dict[str, Any]) -> dict[str, Any]:
        prefix = json.dumps([request["tools"], request["system"]], default=str)
        prefix_tokens = len(prefix) // _CHARS_PER_TOKEN
        total = _tokens([request["tools"], request["system"], request["messages"]])
        with self._lock:
            seen = prefix in self._seen_prefixes
            self._seen_prefixes.add(prefix)
        cached = "cache_control" in request
        read = prefix_tokens if seen and cached else 0
        write = 0 if seen or not cached else prefix_tokens
        return {"input_tokens": max(0, total - read - write), "cache_creation_input_tokens": write,
                "cache_read_input_tokens": read, "output_tokens": self._output_tokens}

    def create(self, **request: Any) -> SimpleNamespace:
        self.requests.append(request)
        case = self._case_for(request)
        turns_done = sum(1 for m in request["messages"] if m["role"] == "assistant")
        with self._lock:
            self._counter += 1
            block_id = f"toolu_fake_{self._counter}"
        if turns_done == 0:
            block = SimpleNamespace(type="tool_use", id=block_id, name="get_order",
                                    input={"order_id": case.expected.order_id})
        else:
            block = SimpleNamespace(type="tool_use", id=block_id, name=SUBMIT_TOOL, input={
                "order_id": case.expected.order_id, "action": case.expected.action,
                "refund_amount": case.expected.refund_amount, "reply_to_customer": "Done."})
        return SimpleNamespace(content=[block], stop_reason="tool_use", model=request["model"],
                               usage=self._usage(request), _request_id="req_fake")
