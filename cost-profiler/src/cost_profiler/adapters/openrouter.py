"""OpenRouter generation stats: the `data` object GET /api/v1/generation?id=... returns, saved
one per line, as a JSON array, or as whole responses ({"data": {...}}).

Tokens are the provider's own counts (native_tokens_prompt, native_tokens_cached,
native_tokens_completion, native_tokens_reasoning), falling back to OpenRouter's normalized
tokens_prompt / tokens_completion when a native count is missing. Cached tokens are part of
the prompt count. The stats carry no cache-write count, so writes are priced as plain input,
which understates models that charge more for writes.

model keeps OpenRouter's name (anthropic/claude-sonnet-4.5); price lookup unwraps it.
customer = external_user (the `user` sent with the request); task id = session_id;
cancelled generations count as failed. Labels: gateway=openrouter, provider_name, api_type,
app_id. OpenRouter's charge (total_cost, plus upstream_inference_cost for bring-your-own-key
requests) is kept as the reported cost and compared with list price; it is not used for pricing.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from ..finish import worst
from ..models import InputError, UsageRecord
from .reading import Rows, json_rows, parse_time
from .request_log import request_id_of, scalar_labels

_VENDORS = {"anthropic": "anthropic", "openai": "openai", "google": "google"}


def _data(row: Any) -> dict | None:
    if isinstance(row, dict) and isinstance(row.get("data"), dict):
        row = row["data"]
    return row if isinstance(row, dict) else None


def is_generation(row: Any) -> bool:
    data = _data(row)
    return data is not None and "native_tokens_prompt" in data and "model" in data


def _count(data: dict, *keys: str) -> int:
    for key in keys:
        if data.get(key) not in (None, ""):
            return max(0, int(float(data[key])))
    return 0


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def reported_charge(data: dict) -> float | None:
    """What OpenRouter charged: total_cost, plus the upstream provider's charge when the request
    used the caller's own key (is_byok), when that estimate is present."""
    charge = _number(data.get("total_cost"))
    if charge is None:
        charge = _number(data.get("usage"))
    if charge is None:
        return None
    if data.get("is_byok") is True:
        upstream = _number(data.get("upstream_inference_cost"))
        charge = None if upstream is None else charge + upstream
    # A negative charge is a credit or adjustment, not a request's cost: left out of the comparison.
    return charge if charge is not None and charge >= 0 else None


def generation_record(row: dict) -> UsageRecord:
    data = _data(row)
    if data is None:
        raise TypeError("each record must be a JSON object")
    model = str(data.get("model") or "")
    if not model:
        raise KeyError("missing 'model'")
    prompt = _count(data, "native_tokens_prompt", "tokens_prompt")
    cached = min(prompt, _count(data, "native_tokens_cached"))
    output = _count(data, "native_tokens_completion", "tokens_completion")
    when = parse_time(data.get("created_at"))
    finish = "failed" if data.get("cancelled") is True else worst(
        [data.get("finish_reason"), data.get("native_finish_reason")])
    labels = scalar_labels({"gateway": "openrouter", "provider_name": data.get("provider_name"),
                            "api_type": data.get("api_type"), "app_id": data.get("app_id")})
    return UsageRecord(
        provider=_VENDORS.get(model.split("/", 1)[0].lower(), "unknown") if "/" in model else "unknown",
        model=model,
        start=when,
        end=when,
        uncached_input_tokens=prompt - cached,
        cache_read_tokens=cached,
        output_tokens=output,
        reasoning_tokens=min(output, _count(data, "native_tokens_reasoning")),
        per_request=True,
        customer=str(data["external_user"]) if data.get("external_user") else None,
        task_id=str(data["session_id"]) if data.get("session_id") else None,
        request_id=request_id_of(data, ("id",)),
        finish=finish,
        labels=labels,
        reported_usd=reported_charge(data),
    )


def _rows(path: Path, text: str, notes: list[str]) -> Rows:
    """One saved response or row as a whole JSON object, else a JSON array or JSON Lines."""
    try:
        doc = json.loads(text)
    except json.JSONDecodeError:
        return json_rows(path, text, notes)
    if isinstance(doc, dict):
        return [("item 1", doc)]
    if isinstance(doc, list):
        return [(f"item {index + 1}", item) for index, item in enumerate(doc)]
    raise InputError("expected OpenRouter generation objects")


def load(path: Path, text: str, notes: list[str]) -> list[UsageRecord]:
    records = []
    for where, row in _rows(path, text, notes):
        try:
            records.append(generation_record(row))
        except (KeyError, TypeError, ValueError, ValidationError) as exc:
            raise InputError(f"{path} {where}: {exc}") from exc
    return records
