"""Langfuse observations: GET /api/public/v2/observations responses ({"data": [...]} pages,
one or a JSON list of them, requested with fields=core,basic,model,usage,trace_context), a
JSON array of observations, or the blob-storage export (snake_case, one per line).

Only GENERATION observations are read. Langfuse stores usage_details as non-overlapping
buckets: `input` excludes cached input, `output` excludes reasoning, so the buckets are summed:
cache reads are keys naming cache_read or cached, cache writes are keys naming
cache_creation or cache_write, every other input* key is uncached input and every
output* key is output; output keys naming reasoning or thinking are also the reasoning count. Langfuse's own cost figures are ignored; tokens are re-priced.
traceId becomes the task id, traceName (else the observation name) the route, userId the
customer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from ..models import InputError, UsageRecord
from ..prompts import prompt_fields
from .request_log import _guess_provider, _time, request_id_of, scalar_labels

GENERATION = "GENERATION"


def _get(obs: dict, camel: str, snake: str) -> Any:
    return obs.get(camel, obs.get(snake))


def is_observation(item: Any) -> bool:
    return (isinstance(item, dict) and "type" in item
            and ("traceId" in item or "trace_id" in item))


def observations(doc: Any) -> list[dict] | None:
    """The observations in a parsed document, or None if it is not a Langfuse export."""
    pages = doc if isinstance(doc, list) and doc and all(
        isinstance(p, dict) and "data" in p for p in doc) else [doc]
    found: list[dict] = []
    for page in pages:
        if isinstance(page, dict) and isinstance(page.get("data"), list):
            items = page["data"]
        elif isinstance(page, list):
            items = page
        else:
            return None
        if items and not is_observation(items[0]):
            return None
        found.extend(items)
    return found


_LONG_WRITE = ("1h", "12h")   # Anthropic's 1-hour and OpenAI's 12-hour cache writes


def _buckets(usage: dict) -> dict[str, int]:
    """Langfuse usage_details keys are disjoint: each token is counted under one key."""
    uncached = read = short_write = long_write = output = reasoning = 0
    for key, raw in usage.items():
        if key == "total" or raw in (None, ""):
            continue
        value = int(float(raw))
        name = key.lower()
        if "cache_read" in name or "cached" in name:
            read += value
        elif "cache_creation" in name or "cache_write" in name:
            if any(mark in name for mark in _LONG_WRITE):
                long_write += value
            else:
                short_write += value
        elif name.startswith("input"):
            uncached += value
        elif name.startswith("output") or "reasoning" in name or "thinking" in name:
            output += value
            if "reasoning" in name or "thinking" in name:
                reasoning += value
    return {"uncached_input_tokens": uncached, "cache_read_tokens": read,
            "cache_write_short_tokens": short_write, "cache_write_long_tokens": long_write,
            "output_tokens": output, "reasoning_tokens": reasoning}


def observation_record(obs: dict) -> UsageRecord | None:
    if obs.get("type") != GENERATION:
        return None
    model = obs.get("model") or obs.get("provided_model_name")
    if not model:
        raise KeyError("generation has no model")
    usage = _get(obs, "usageDetails", "usage_details") or {}
    if isinstance(usage, str):
        usage = json.loads(usage) if usage.strip() else {}
    provider = _guess_provider({"model": model}, None)
    when = _time({"ts": _get(obs, "startTime", "start_time")})
    route = _get(obs, "traceName", "trace_name") or obs.get("name")
    customer = _get(obs, "userId", "user_id")
    return UsageRecord(
        provider=provider,
        model=str(model).removeprefix("models/"),
        start=when,
        end=when,
        per_request=True,
        route=str(route) if route else None,
        task_id=_get(obs, "traceId", "trace_id") or None,
        customer=str(customer) if customer else None,
        request_id=request_id_of(obs, ("id",)),
        labels=scalar_labels({**(obs.get("metadata") if isinstance(obs.get("metadata"), dict) else {}),
                              **({"environment": obs["environment"]} if obs.get("environment") else {})}),
        **_buckets(usage),
        **prompt_fields(obs.get("input")),
    )


def _documents(text: str) -> list[tuple[str, Any]]:
    try:
        return [("document", json.loads(text))]
    except json.JSONDecodeError:
        pass
    rows = []
    for number, line in enumerate(text.splitlines(), start=1):
        if line.strip():
            try:
                rows.append((f"line {number}", json.loads(line)))
            except json.JSONDecodeError as exc:
                raise InputError(f"line {number}: invalid JSON: {exc}") from exc
    return [("lines", [row for _, row in rows])] if rows else []


def load(path: Path, text: str) -> list[UsageRecord]:
    records = []
    for where, doc in _documents(text):
        items = observations(doc)
        if items is None:
            raise InputError(f"{path} {where}: expected Langfuse observations")
        for index, obs in enumerate(items, start=1):
            try:
                record = observation_record(obs)
            except (KeyError, TypeError, ValueError, ValidationError) as exc:
                raise InputError(f"{path} {where} observation {index}: {exc}") from exc
            if record:
                records.append(record)
    return records
