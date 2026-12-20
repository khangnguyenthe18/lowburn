"""Per-request logs written by the application itself: JSON Lines, a JSON array, or CSV.

Each record needs `model` and either a raw provider `usage` object or the flat token
columns of UsageRecord. Optional: `provider`, `ts`/`timestamp`, `route`, `task_id`,
`task_success`, `customer` (or `customer_id`, `user`, `user_id`, `end_user`, `tenant`,
`tenant_id`), a request id (`request_id`, `response_id`, `responseId`, `generation_id` or
`id`: the provider's msg_/chatcmpl-/resp_ id or the app's own), `batch`, `speed`, `inference_geo`, how the response ended (`stop_reason`,
`finish_reason`, `choices`, `status` + `incomplete_details`, or `candidates`; see finish.py),
labels: a `labels`, `tags` or `metadata` object, or the top-level fields in LABEL_KEYS, and a
reported cost (`usage.cost` from OpenRouter usage accounting, or `cost_usd`), compared with list
price but never used for pricing. OpenRouter chat responses use the OpenAI Chat usage shape.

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
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from ..finish import from_response
from ..models import InputError, UsageRecord
from ..prompts import prompt_fields

_FLAT_TOKEN_FIELDS = (
    "uncached_input_tokens",
    "cache_read_tokens",
    "cache_write_short_tokens",
    "cache_write_long_tokens",
    "output_tokens",
    "reasoning_tokens",
    "requests",
    "web_search_requests",
)
_GOOGLE_ALIASES = {"google", "gemini", "google-ai", "googleai"}
_CUSTOMER_KEYS = ("customer", "customer_id", "user", "user_id", "end_user", "tenant", "tenant_id")
_REQUEST_ID_KEYS = ("request_id", "response_id", "responseId", "generation_id", "id")
MAX_ID_LENGTH = 200
LABEL_KEYS = ("feature", "team", "env", "environment", "project", "app", "service", "workflow",
              "experiment", "variant", "version", "prompt_version", "region")
MAX_LABELS = 50
MAX_LABEL_LENGTH = 200
_TRUE = {"true", "1", "yes", "y", "success", "ok", "pass"}
_FALSE = {"false", "0", "no", "n", "fail", "failed", "error"}


def load(path: Path, text: str) -> list[UsageRecord]:
    if path.suffix.lower() == ".csv":
        rows = _csv_rows(text)
    else:
        rows = _json_rows(text)
    records = []
    for where, row in rows:
        try:
            records.append(parse_row(row))
        except (KeyError, TypeError, ValueError, ValidationError) as exc:
            raise InputError(f"{path} {where}: {exc}") from exc
    return records


def _csv_rows(text: str) -> list[tuple[str, dict]]:
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames or "model" not in reader.fieldnames:
        raise InputError("CSV needs a header row with at least a 'model' column")
    return [(f"line {index + 2}", row) for index, row in enumerate(reader)]


def _json_rows(text: str) -> list[tuple[str, dict]]:
    stripped = text.lstrip()
    if stripped.startswith("["):
        try:
            items = json.loads(text)
        except json.JSONDecodeError as exc:
            raise InputError(f"invalid JSON array: {exc}") from exc
        return [(f"item {index + 1}", item) for index, item in enumerate(items)]
    rows = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append((f"line {number}", json.loads(line)))
        except json.JSONDecodeError as exc:
            raise InputError(f"line {number}: invalid JSON: {exc}") from exc
    return rows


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


def _int(value: Any) -> int:
    if value is None or value == "":
        return 0
    return int(float(value))


def _time(row: dict) -> datetime | None:
    raw = row.get("ts") or row.get("timestamp") or row.get("created_at")
    if raw in (None, ""):
        return None
    if isinstance(raw, (int, float)):
        return datetime.fromtimestamp(raw, tz=UTC)
    return datetime.fromisoformat(str(raw).replace("Z", "+00:00"))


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


def _is_gemini_usage(usage: dict) -> bool:
    return "prompt_token_count" in usage or "promptTokenCount" in usage


_OPENAI_MODEL = re.compile(r"^(?:gpt-|chatgpt-|codex-|o\d+(?:-|$))")


def usage_shape(usage: dict) -> str | None:
    """Which provider's field names the usage object uses, whatever the row says the provider
    was: a gateway can put one provider's model behind another's response format."""
    if _is_gemini_usage(usage):
        return "google"
    if "prompt_tokens" in usage or "completion_tokens" in usage or "input_tokens_details" in usage:
        return "openai"
    if "reasoning_tokens" in (usage.get("output_tokens_details") or {}):
        return "openai"       # Responses API; Anthropic names the breakdown thinking_tokens
    if any(key in usage for key in ("cache_creation_input_tokens", "cache_read_input_tokens", "cache_creation")):
        return "anthropic"
    return None


def provider_from_model(model: str) -> str:
    """The provider a bare model name belongs to, or 'unknown'."""
    name = model.strip().lower().removeprefix("models/")
    if name.startswith("claude"):
        return "anthropic"
    if name.startswith("gemini"):
        return "google"
    if _OPENAI_MODEL.match(name):
        return "openai"
    return "unknown"


def _guess_provider(row: dict, usage: dict | None) -> str:
    if row.get("provider"):
        provider = str(row["provider"]).lower()
        return "google" if provider in _GOOGLE_ALIASES else provider
    if usage and (shape := usage_shape(usage)):
        return shape
    return provider_from_model(str(row.get("model", "")))


def anthropic_tokens(usage: dict) -> dict[str, int]:
    creation = usage.get("cache_creation") or {}
    if creation:
        short = _int(creation.get("ephemeral_5m_input_tokens"))
        long_ = _int(creation.get("ephemeral_1h_input_tokens"))
    else:
        short, long_ = _int(usage.get("cache_creation_input_tokens")), 0
    server_tools = usage.get("server_tool_use") or {}
    output = _int(usage.get("output_tokens"))
    return {
        "uncached_input_tokens": _int(usage.get("input_tokens")),
        "cache_read_tokens": _int(usage.get("cache_read_input_tokens")),
        "cache_write_short_tokens": short,
        "cache_write_long_tokens": long_,
        "output_tokens": output,
        "reasoning_tokens": min(output, _int((usage.get("output_tokens_details") or {}).get("thinking_tokens"))),
        "web_search_requests": _int(server_tools.get("web_search_requests")),
    }


def _openai_writes(details: dict) -> tuple[int, int]:
    """Cache writes as (30-minute, 12-hour) tokens. Writes without a retention breakdown are
    counted as 30-minute writes, the cheaper rate."""
    written = _int(details.get("cache_write_tokens"))
    retention = details.get("cache_write_tokens_details") or {}
    long_ = min(written, _int(retention.get("ttl_12h_tokens")))
    return written - long_, long_


def openai_tokens(usage: dict) -> dict[str, int]:
    if "prompt_tokens" in usage:  # Chat Completions
        total_in = _int(usage.get("prompt_tokens"))
        in_details = usage.get("prompt_tokens_details") or {}
        output = _int(usage.get("completion_tokens"))
        out_details = usage.get("completion_tokens_details") or {}
    else:  # Responses API
        total_in = _int(usage.get("input_tokens"))
        in_details = usage.get("input_tokens_details") or {}
        output = _int(usage.get("output_tokens"))
        out_details = usage.get("output_tokens_details") or {}
    cached = _int(in_details.get("cached_tokens"))
    short, long_ = _openai_writes(in_details)
    return {
        "uncached_input_tokens": max(0, total_in - cached - short - long_),
        "cache_read_tokens": cached,
        "cache_write_short_tokens": short,
        "cache_write_long_tokens": long_,
        "output_tokens": output,
        "reasoning_tokens": min(output, _int(out_details.get("reasoning_tokens"))),
    }


def gemini_tokens(usage: dict) -> dict[str, int]:
    """Gemini counts cached tokens inside prompt_token_count and bills thinking as output.
    Implicit caching reports no cache writes, so none are recorded."""
    def field(snake: str, camel: str) -> int:
        return _int(usage.get(snake, usage.get(camel)))

    prompt = field("prompt_token_count", "promptTokenCount")
    tool_prompt = field("tool_use_prompt_token_count", "toolUsePromptTokenCount")
    cached = field("cached_content_token_count", "cachedContentTokenCount")
    thoughts = field("thoughts_token_count", "thoughtsTokenCount")
    return {
        "uncached_input_tokens": max(0, prompt + tool_prompt - cached),
        "cache_read_tokens": cached,
        "output_tokens": field("candidates_token_count", "candidatesTokenCount") + thoughts,
        "reasoning_tokens": thoughts,
    }


def _usage_tokens(provider: str, usage: dict) -> dict[str, int]:
    """Token counts read by the usage object's own field names, falling back to the provider."""
    shape = usage_shape(usage) or provider
    if shape == "google":
        return gemini_tokens(usage)
    if shape == "openai":
        return openai_tokens(usage)
    return anthropic_tokens(usage)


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


def reported_cost(row: dict, usage: dict | None) -> float | None:
    """Cost the log reports: usage.cost (OpenRouter usage accounting, plus
    cost_details.upstream_inference_cost when the caller's own key was used), else cost_usd."""
    if usage and money(usage.get("cost")) is not None:
        cost = money(usage["cost"])
        if usage.get("is_byok") is True:
            upstream = money((usage.get("cost_details") or {}).get("upstream_inference_cost"))
            return None if upstream is None else cost + upstream
        return cost
    return money(row.get("cost_usd"))


def parse_row(row: dict) -> UsageRecord:
    if not isinstance(row, dict):
        raise TypeError("each record must be a JSON object")
    if not row.get("model"):
        raise KeyError("missing 'model'")
    usage = row.get("usage")
    if isinstance(usage, str):
        usage = json.loads(usage) if usage.strip() else None
    provider = _guess_provider(row, usage)
    model = str(row["model"])
    if provider == "google":
        model = model.removeprefix("models/")  # REST resource names: models/gemini-...

    if usage:
        tokens = _usage_tokens(provider, usage)
        speed = row.get("speed") or usage.get("speed")
        geo = row.get("inference_geo") or usage.get("inference_geo")
    else:
        tokens = {name: _int(row.get(name)) for name in _FLAT_TOKEN_FIELDS if name in row}
        speed, geo = row.get("speed"), row.get("inference_geo")

    requests = _int(row.get("requests")) if row.get("requests") not in (None, "") else 1
    tokens.pop("requests", None)
    return UsageRecord(
        provider=provider,
        model=model,
        start=_time(row),
        end=_time(row),
        requests=requests,
        batch=bool(parse_bool(row.get("batch"))),
        fast=speed == "fast",
        us_only=geo == "us",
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
