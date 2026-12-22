"""LiteLLM proxy spend logs: rows of LiteLLM_SpendLogs, as GET /spend/logs returns them
(a JSON array) or as exported one row per line.

Tokens come from metadata.usage_object when present (OpenAI-shaped, so prompt_tokens
includes cached tokens), else from the row's prompt_tokens and completion_tokens. Cache
reads (prompt_tokens_details.cached_tokens or cache_read_input_tokens) and cache writes
(cache_creation_input_tokens or prompt_tokens_details.cache_creation_tokens) are subtracted
from prompt_tokens, which LiteLLM documents as including both; reasoning tokens come from
completion_tokens_details.reasoning_tokens. Rows are re-priced from tokens with the bundled
list prices; LiteLLM's own spend figure is kept as the reported cost and compared with them.

Rows served from LiteLLM's response cache (cache_hit true) reached no provider and are
skipped. Batch cost rows (call_type aretrieve_batch) are priced at the batch rate.
route = spend_logs_metadata.route, else the key alias, else the team alias or id;
task id = spend_logs_metadata.task_id, else session_id; customer = end_user.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from ..models import InputError, UsageRecord
from ..prompts import prompt_fields
from .reading import json_rows, parse_time
from .request_log import parse_bool, request_id_of, scalar_labels
from .usage_shapes import provider_from_model, to_int

_PROVIDERS = {"gemini": "google", "vertex_ai": "google", "vertex_ai_beta": "google",
              "anthropic": "anthropic", "openai": "openai", "azure": "azure"}


_SPEND_LOG_FIELDS = ("call_type", "prompt_tokens", "total_tokens", "startTime", "api_key")


def is_spend_log_row(row: Any) -> bool:
    """A LiteLLM spend-log row: request_id and spend, plus at least one more of its own fields,
    so a custom request log that happens to have request_id and spend is not taken for one."""
    return (isinstance(row, dict) and "request_id" in row and "spend" in row
            and any(key in row for key in _SPEND_LOG_FIELDS))


def _dict(value: Any) -> dict:
    if isinstance(value, str):
        value = json.loads(value) if value.strip() else {}
    return value if isinstance(value, dict) else {}


def _provider(row: dict) -> str:
    raw = str(row.get("custom_llm_provider") or "").lower()
    if raw:
        return _PROVIDERS.get(raw, raw)
    return provider_from_model(str(row.get("model", "")))


def _prompt(row: dict) -> dict:
    """The request body, stored only when store_prompts_in_spend_logs is on."""
    body = _dict(row.get("proxy_server_request"))
    if body:
        system = body.get("system") if body.get("system") is not None else body.get("instructions")
        return prompt_fields(system, body.get("messages") if body.get("messages") is not None else body.get("input"))
    return prompt_fields(row.get("messages"))


def _spend(value: Any) -> float | None:
    try:
        spend = float(value)
    except (TypeError, ValueError):
        return None
    return spend if spend >= 0 else None


def row_record(row: dict) -> UsageRecord | None:
    if parse_bool(row.get("cache_hit")) is True:
        return None
    metadata = _dict(row.get("metadata"))
    usage = _dict(metadata.get("usage_object")) or row
    prompt = to_int(usage.get("prompt_tokens"))
    details = _dict(usage.get("prompt_tokens_details"))
    cache_read = to_int(details.get("cached_tokens")) or to_int(usage.get("cache_read_input_tokens"))
    cache_write = (to_int(usage.get("cache_creation_input_tokens"))
                   or to_int(details.get("cache_creation_tokens")))
    output = to_int(usage.get("completion_tokens"))
    reasoning = to_int(_dict(usage.get("completion_tokens_details")).get("reasoning_tokens"))
    custom = _dict(metadata.get("spend_logs_metadata"))
    route = (custom.get("route") or metadata.get("user_api_key_alias")
             or metadata.get("user_api_key_team_alias") or row.get("team_id"))
    task_id = custom.get("task_id") or row.get("session_id")
    batch = row.get("call_type") == "aretrieve_batch"
    requests = 1
    if batch:
        requests = (to_int(metadata.get("batch_successful_requests"))
                    + to_int(metadata.get("batch_failed_requests"))) or 1
    provider = _provider(row)
    model = str(row.get("model") or row.get("model_group") or "")
    if not model:
        raise KeyError("missing 'model'")
    when = parse_time(row.get("startTime"))
    return UsageRecord(
        provider=provider,
        model=model.removeprefix("models/") if provider == "google" else model,
        start=when,
        end=when,
        uncached_input_tokens=max(0, prompt - cache_read - cache_write),
        cache_read_tokens=cache_read,
        cache_write_short_tokens=cache_write,
        output_tokens=output,
        reasoning_tokens=min(output, reasoning),
        requests=requests,
        batch=batch,
        per_request=requests == 1 and not batch,
        route=str(route) if route else None,
        task_id=str(task_id) if task_id else None,
        task_success=parse_bool(custom.get("task_success")),
        labels=scalar_labels({k: v for k, v in custom.items() if k not in ("route", "task_id", "task_success")}),
        customer=str(row["end_user"]) if row.get("end_user") else None,
        request_id=request_id_of(row, ("request_id",)),
        reported_usd=_spend(row.get("spend")),
        **_prompt(row),
    )


def load(path: Path, text: str, notes: list[str]) -> list[UsageRecord]:
    records = []
    for where, row in json_rows(path, text, notes):
        try:
            record = row_record(row)
        except (KeyError, TypeError, ValueError, ValidationError) as exc:
            raise InputError(f"{path} {where}: {exc}") from exc
        if record:
            records.append(record)
    return records
