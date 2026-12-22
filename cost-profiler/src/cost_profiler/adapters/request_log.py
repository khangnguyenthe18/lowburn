"""Per-request logs written by the application itself: JSON Lines, a JSON array, or CSV.

Each record needs `model` and its token counts, as a raw `usage` object or as columns. Optional:
`provider`, a time (`ts`, `timestamp`, `created_at` and the names in LIKELY_TIME_KEYS), `route`,
`task_id`, `task_success`, `customer` (or `customer_id`, `user`, `user_id`, `end_user`, `tenant`,
`tenant_id`), a request id (`request_id`, `custom_id`, `response_id`, `responseId`, `generation_id`
or `id`: the provider's msg_/chatcmpl-/resp_ id or the app's own), `batch`, `speed`,
`inference_geo`, how the response ended (`stop_reason`, `finish_reason`, `choices`, `status` +
`incomplete_details`, or `candidates`; see finish.py), labels: a `labels`, `tags` or `metadata`
object, or the top-level fields in LABEL_KEYS, and a reported cost (`usage.cost` from OpenRouter
usage accounting, or `cost_usd`), compared with list price but never used for pricing. OpenRouter
chat responses use the OpenAI Chat usage shape.

The response may be logged as it came, inside the row's own `response` field, or as a line of an
OpenAI, Claude or Gemini batch results file (priced at the batch rate): see unwrap().

Raw usage shapes understood:
  Anthropic Messages:   input_tokens (uncached), cache_creation_input_tokens,
                        cache_creation.{ephemeral_5m,ephemeral_1h}_input_tokens,
                        cache_read_input_tokens, output_tokens, server_tool_use,
                        output_tokens_details.thinking_tokens (part of output_tokens)
  OpenAI Chat:          prompt_tokens, completion_tokens, prompt_tokens_details.{cached_tokens,
                        cache_write_tokens}, completion_tokens_details.reasoning_tokens
  OpenAI Responses:     input_tokens, output_tokens, input_tokens_details.{cached_tokens,
                        cache_write_tokens, cache_write_tokens_details.{ttl_30m,ttl_12h}_tokens},
                        output_tokens_details.reasoning_tokens
                        (input_tokens includes cache reads and writes; writes with no
                        retention breakdown count as 30-minute writes)
  Gemini usage_metadata: prompt_token_count (cached tokens included), cached_content_token_count,
                        candidates_token_count, thoughts_token_count (billed as output),
                        tool_use_prompt_token_count; snake_case (Python SDK) or camelCase (REST)
  AI SDK (Vercel):      inputTokens (all input), inputTokenDetails.{cacheReadTokens,
                        cacheWriteTokens}, outputTokens, outputTokenDetails.reasoningTokens, and
                        the provider's own usage in `raw`; also promptTokens / completionTokens
  LangChain usage_metadata: input_tokens (all input), input_token_details.{cache_read,
                        cache_creation}, output_tokens, output_token_details.reasoning
Token counts in columns of their own go by the same names (see flat_tokens).
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from ..finish import from_response
from ..models import InputError, UsageRecord
from ..prompts import prompt_fields
from .reading import TABLE_SUFFIXES, Rows, columns, json_rows, likely_time, parse_time, suffix_of, table_rows
from .usage_shapes import (
    TOKEN_COLUMNS,
    flat_tokens,
    has_token_columns,
    provider_from_model,
    shape_provider,
    to_int,
    tokens_of,
)

_GOOGLE_ALIASES = {"google", "gemini", "google-ai", "googleai"}
_MODEL_KEYS = ("model", "model_name", "modelVersion", "model_version", "modelId", "model_id")
_USAGE_KEYS = ("usage", "usage_metadata", "usageMetadata", "token_usage")
_TIME_KEYS = ("ts", "timestamp", "created_at")
# Read when they hold a plausible time; the same names can mean a duration, a flag or a number of days.
LIKELY_TIME_KEYS = ("createdAt", "created", "time", "@timestamp", "start_time", "startTime", "createTime",
                    "create_time", "datetime", "date")
_CUSTOMER_KEYS = ("customer", "customer_id", "user", "user_id", "end_user", "tenant", "tenant_id")
_REQUEST_ID_KEYS = ("request_id", "custom_id", "response_id", "responseId", "generation_id", "id")
_WRAPPERS = ("response", "result", "request", "response_metadata")
_LIST_KEYS = ("data", "requests", "responses", "calls", "logs", "records", "rows", "items", "results", "events")
_REQUEST_COUNT_KEYS = ("requests", "num_model_requests")
MAX_ID_LENGTH = 200
LABEL_KEYS = ("feature", "team", "env", "environment", "project", "app", "service", "workflow",
              "experiment", "variant", "version", "prompt_version", "region")
MAX_LABELS = 50
MAX_LABEL_LENGTH = 200
MAX_FIELDS_NAMED = 12
_COLUMNS = frozenset((*_MODEL_KEYS, *TOKEN_COLUMNS, *_TIME_KEYS, *LIKELY_TIME_KEYS, *_CUSTOMER_KEYS, *_REQUEST_ID_KEYS,
                      *_REQUEST_COUNT_KEYS, *LABEL_KEYS, "provider", "route", "task_id", "task_success", "batch",
                      "service_tier", "speed", "inference_geo", "stop_reason", "finish_reason", "cost_usd"))
_TRUE = {"true", "1", "yes", "y", "success", "ok", "pass"}
_FALSE = {"false", "0", "no", "n", "fail", "failed", "error"}


# Rows --------------------------------------------------------------------------------------

def nest(row: dict) -> dict:
    """Columns named usage.prompt_tokens, as pandas and log search tools flatten JSON, back into objects."""
    if not any("." in name for name in row):
        return row
    nested: dict = {}
    for name, value in row.items():
        *parents, leaf = name.split(".")
        target = nested
        for parent in parents:
            child = target.setdefault(parent, {})
            if not isinstance(child, dict):
                break
            target = child
        else:
            if value not in (None, ""):
                target[leaf] = value
    return nested


def _column(name: str) -> str:
    """A spreadsheet heading as the field it names: "Input Tokens" is input_tokens."""
    plain = name.lower().replace(" ", "_")
    return plain if name not in _COLUMNS and plain in _COLUMNS else name


def _body(message: Any) -> dict:
    """A logged request or response, without the HTTP layer around it if there is one."""
    if not isinstance(message, dict):
        return {}
    return message["body"] if isinstance(message.get("body"), dict) else message


def unwrap(row: dict) -> tuple[dict, bool]:
    """The model's response out of what is wrapped around it, and whether it came from a batch.

    OpenAI batch output    {"custom_id", "response": {"status_code", "body": {...}}, "error"}
    Claude batch results   {"custom_id", "result": {"type": "succeeded", "message": {...}}}
    Gemini batch output    {"key", "response": {...}}
    An app's own log       {"ts", "route", "request": {...}, "response": {...}}
    A LangChain message    {"usage_metadata", "response_metadata": {"model_name", ...}}

    The row's own fields win over the response's, and those over the request's, so the app's route,
    time and ids are kept and the prompt is found where it was logged."""
    if not any(name in row for name in _WRAPPERS):
        return row, False
    result = row.get("result") if "custom_id" in row else None
    if isinstance(result, dict):
        inner, batch = _body(result.get("message")), True
    else:
        inner = _body(row.get("response"))
        batch = bool(inner) and ("custom_id" in row or ("key" in row and "usageMetadata" in inner))
    outer = {name: value for name, value in row.items() if name not in _WRAPPERS and value is not None}
    return {**_body(row.get("request")), **_body(row.get("response_metadata")), **inner, **outer}, batch


def _present(row: dict, keys: tuple[str, ...]) -> Any:
    for key in keys:                    # a plain loop: this runs several times per row
        value = row.get(key)
        if value is not None and value != "" and value != {}:
            return value
    return None


def _usage(row: dict) -> dict | None:
    usage = _present(row, _USAGE_KEYS)
    if isinstance(usage, str):
        usage = json.loads(usage) if usage.strip() else None
    return usage if isinstance(usage, dict) else None


def _is_call(row: dict) -> bool:
    """Whether a row records a model call at all: it names a model or carries token counts."""
    return _present(row, _MODEL_KEYS) is not None or _present(row, _USAGE_KEYS) is not None or has_token_columns(row)


def holds_calls(doc: Any) -> bool:
    """Whether a parsed JSON document is one response, or an object with a list of them inside."""
    return isinstance(doc, dict) and (_is_call(unwrap(doc)[0]) or _inner_list(doc) is not None)


def _inner_list(doc: dict) -> list | None:
    for key in _LIST_KEYS:
        items = doc.get(key)
        if isinstance(items, list) and items and isinstance(items[0], dict) and _is_call(unwrap(items[0])[0]):
            return items
    return None


def is_table(path: Path, text: str) -> bool:
    """A CSV file, by its suffix or by a first line that names a model column."""
    if suffix_of(path) in TABLE_SUFFIXES:
        return True
    return not text.lstrip().startswith(("{", "[")) and _names_model(columns(text))


def _names_model(names: list[str]) -> bool:
    return any(_column(name).split(".")[-1] in _MODEL_KEYS for name in names)


def _table(path: Path, text: str) -> Rows:
    names, rows = table_rows(path, text)
    if not _names_model(names):
        raise InputError(f"{path}: CSV needs a header row with at least a 'model' column; found {_fields(names)}")
    renamed = {name: _column(name) for name in names}
    return [(where, nest({renamed[name]: value for name, value in row.items()})) for where, row in rows]


def _rows(path: Path, text: str, notes: list[str]) -> Rows:
    if is_table(path, text):
        return _table(path, text)
    try:
        doc = json.loads(text)
    except json.JSONDecodeError:
        doc = None
    if isinstance(doc, dict):
        if not _is_call(unwrap(doc)[0]) and (items := _inner_list(doc)) is not None:
            return [(f"item {index}", item) for index, item in enumerate(items, start=1)]
        return [("line 1", doc)]
    return json_rows(path, text, notes)


def _fields(names: Any) -> str:
    named = [str(name) for name in names if str(name)]
    more = len(named) - MAX_FIELDS_NAMED
    return ", ".join(named[:MAX_FIELDS_NAMED]) + (f" and {more} more" if more > 0 else "") if named else "nothing"


def load(path: Path, text: str, notes: list[str]) -> list[UsageRecord]:
    records: list[UsageRecord] = []
    other: list[str] = []         # rows that are not model calls: app logs mix them in
    uncounted: list[str] = []     # calls with no token counts: failed, or logged without usage
    batch_lines = 0
    rows = _rows(path, text, notes)
    for where, row in rows:
        if not isinstance(row, dict):
            raise InputError(f"{path} {where}: each record must be a JSON object")
        inner, batch = unwrap(row)
        if not _is_call(inner):
            other.append(where)
            continue
        try:
            record = _record(inner, batch)
        except (KeyError, TypeError, ValueError, ValidationError) as exc:
            raise InputError(f"{path} {where}: {exc}") from exc
        records.append(record)
        batch_lines += batch
        if not (record.total_input_tokens or record.output_tokens) and not _usage(inner) and not has_token_columns(inner):
            uncounted.append(where)
    if rows and not records:
        raise InputError(f"{path}: no model calls found. A row needs a model and its token counts; "
                         f"{rows[0][0]} has {_fields(rows[0][1])}")
    if records and len(uncounted) == len(records):
        raise InputError(f"{path}: no row has token counts, so nothing can be priced. Log the response's usage "
                         f"object, or columns like input_tokens and output_tokens; {rows[0][0]} has {_fields(rows[0][1])}")
    notes.extend(_reading_notes(path.name, len(rows), other, uncounted, batch_lines))
    return records


def _reading_notes(name: str, rows: int, other: list[str], uncounted: list[str], batch_lines: int) -> list[str]:
    notes = []
    if other:
        notes.append(f"{name}: left out {len(other):,} of {rows:,} rows, with no model and no tokens "
                     f"(first: {other[0]}).")
    if uncounted:
        notes.append(f"{name}: counted {len(uncounted):,} of {rows:,} rows as $0, with no token counts to price "
                     f"(first: {uncounted[0]}).")
    if batch_lines:
        notes.append(f"{name}: priced {batch_lines:,} of {rows:,} rows at the batch rate, as batch results.")
    return notes


# Fields ------------------------------------------------------------------------------------

def parse_bool(value: Any) -> bool | None:
    if value is None or isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text == "":
        return None
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    raise ValueError(f"cannot read {value!r} as true/false")


def _time(row: dict) -> datetime | None:
    raw = next((row[key] for key in _TIME_KEYS if row.get(key)), None)
    if raw is not None:
        return parse_time(raw)
    return next((when for key in LIKELY_TIME_KEYS if (when := likely_time(row.get(key)))), None)


def _text(value: Any) -> str | None:
    return None if value in (None, "") else str(value)


def scalar_labels(source: Any) -> dict[str, str]:
    """String, number and boolean values of a dict as labels; anything nested is skipped."""
    if not isinstance(source, dict):
        return {}
    labels = {}
    for key, value in source.items():
        if isinstance(value, (str, int, float, bool)) and str(value).strip():
            labels[str(key)[:MAX_LABEL_LENGTH]] = str(value)[:MAX_LABEL_LENGTH]
        if len(labels) >= MAX_LABELS:
            break
    return labels


def labels_of(row: dict) -> dict[str, str]:
    """Labels from `metadata`, `tags` and `labels` objects (later ones win), then the
    top-level fields in LABEL_KEYS."""
    labels: dict[str, str] = {}
    for key in ("metadata", "tags", "labels"):
        value = row.get(key)
        if isinstance(value, str) and value.strip().startswith("{"):
            value = json.loads(value)
        labels.update(scalar_labels(value))
    labels.update(scalar_labels({key: row[key] for key in LABEL_KEYS if key in row}))
    return dict(list(labels.items())[:MAX_LABELS])


def customer_of(row: dict) -> str | None:
    for key in _CUSTOMER_KEYS:
        if row.get(key) not in (None, ""):
            return str(row[key])
    return None


def request_id_of(row: dict, keys: tuple[str, ...] = _REQUEST_ID_KEYS) -> str | None:
    """The first scalar id among `keys`, cut to MAX_ID_LENGTH characters."""
    for key in keys:
        value = row.get(key)
        if isinstance(value, (str, int)) and not isinstance(value, bool) and str(value).strip():
            return str(value).strip()[:MAX_ID_LENGTH]
    return None


def _provider(row: dict, model: str, usage: dict) -> str:
    if row.get("provider"):
        provider = str(row["provider"]).lower()
        return "google" if provider in _GOOGLE_ALIASES else provider
    return shape_provider(usage) or provider_from_model(model)


def _prompt(row: dict) -> dict:
    """Prompt text if the log has it (Anthropic system + messages, OpenAI instructions + input,
    Gemini contents, or a plain prompt), else a logged fingerprint in `prompt_fp`."""
    system = row.get("system") if row.get("system") is not None else row.get("instructions")
    body = next((row[key] for key in ("messages", "input", "contents", "prompt") if row.get(key) is not None), None)
    return prompt_fields(system, body, logged_fingerprint=row.get("prompt_fp"))


def money(value: Any) -> float | None:
    """A non-negative USD amount from a number or numeric string, else None."""
    if isinstance(value, bool) or value in (None, ""):
        return None
    try:
        amount = float(value)
    except (TypeError, ValueError):
        return None
    return amount if math.isfinite(amount) and amount >= 0 else None


def reported_cost(row: dict, usage: dict) -> float | None:
    """Cost the log reports: usage.cost (OpenRouter usage accounting, plus
    cost_details.upstream_inference_cost when the caller's own key was used), else cost_usd."""
    if money(usage.get("cost")) is not None:
        cost = money(usage["cost"])
        if usage.get("is_byok") is True:
            upstream = money((usage.get("cost_details") or {}).get("upstream_inference_cost"))
            return None if upstream is None else cost + upstream
        return cost
    return money(row.get("cost_usd"))


def parse_row(row: dict) -> UsageRecord:
    """One logged request, with the response unwrapped first."""
    if not isinstance(row, dict):
        raise TypeError("each record must be a JSON object")
    return _record(*unwrap(row))


def _tier(row: dict, usage: dict) -> str:
    """The processing tier that served the request: batch, priority, flex ... Standard is ''."""
    tier = str(usage.get("service_tier") or row.get("service_tier") or "").lower()
    return "" if tier in ("standard", "standard_only", "default", "auto") else tier


def _record(row: dict, batch: bool = False) -> UsageRecord:
    model = _present(row, _MODEL_KEYS)
    if model is None:
        raise ValueError("missing 'model'")
    model, usage = str(model), _usage(row) or {}
    provider = _provider(row, model, usage)
    if provider == "google":
        model = model.removeprefix("models/")  # REST resource names: models/gemini-...
    tokens = tokens_of(provider, usage) if usage else flat_tokens(row, provider)
    tier = _tier(row, usage)
    count = _present(row, _REQUEST_COUNT_KEYS)
    requests = 1 if count is None else to_int(count)
    when = _time(row)
    return UsageRecord(
        provider=provider,
        model=model,
        start=when,
        end=when,
        requests=requests,
        batch=batch or tier == "batch" or bool(parse_bool(row.get("batch"))),
        fast=(row.get("speed") or usage.get("speed")) == "fast",
        us_only=(row.get("inference_geo") or usage.get("inference_geo")) == "us",
        priority_tier=provider == "anthropic" and tier == "priority",
        tier=tier if provider == "openai" and tier not in ("", "batch") else None,
        per_request=requests == 1,
        route=_text(row.get("route")),
        task_id=_text(row.get("task_id")),
        task_success=parse_bool(row.get("task_success")),
        customer=customer_of(row),
        request_id=request_id_of(row),
        finish=from_response(row),
        labels=labels_of(row),
        reported_usd=reported_cost(row, usage),
        **tokens,
        **_prompt(row),
    )
