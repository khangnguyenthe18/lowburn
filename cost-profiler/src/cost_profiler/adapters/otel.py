"""OpenTelemetry traces in OTLP JSON, using the GenAI semantic conventions.

Accepts one ExportTraceServiceRequest ({"resourceSpans": [...]}) or JSON Lines of them, as
the collector's file exporter writes. A span counts when it carries gen_ai.usage.* token
counts and is an inference call (gen_ai.operation.name chat, text_completion or
generate_content, or no operation name). Agent and tool spans are skipped, because the
conventions allow the same tokens to be reported again on parent spans.

Token mapping: gen_ai.usage.input_tokens includes cached tokens, so cache reads and cache
writes are subtracted from it; gen_ai.usage.output_tokens already includes reasoning tokens,
which gen_ai.usage.reasoning.output_tokens breaks out.
traceId becomes the task id, gen_ai.agent.name (else the resource's service.name) the
route, and enduser.id or user.id the customer.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from ..models import InputError, UsageRecord
from ..finish import worst
from ..prompts import prompt_fields
from .request_log import request_id_of, scalar_labels

INFERENCE_OPERATIONS = {"chat", "text_completion", "generate_content"}
_PROVIDERS = {"gcp.gemini": "google", "gcp.vertex_ai": "google", "gcp.gen_ai": "google",
              "anthropic": "anthropic", "openai": "openai"}
_CACHE_READ = ("gen_ai.usage.cache_read.input_tokens",)
_CACHE_WRITE = ("gen_ai.usage.cache_write.input_tokens", "gen_ai.usage.cache_creation.input_tokens")


def _value(raw: dict) -> Any:
    for kind in ("stringValue", "boolValue", "doubleValue"):
        if kind in raw:
            return raw[kind]
    if "intValue" in raw:
        return int(raw["intValue"])  # OTLP JSON encodes 64-bit ints as strings
    if "arrayValue" in raw:
        return [_value(v) for v in raw["arrayValue"].get("values", [])]
    return None


def _attributes(items: list | None) -> dict[str, Any]:
    return {item["key"]: _value(item.get("value", {})) for item in items or [] if "key" in item}


def _int(attrs: dict, *keys: str) -> int:
    for key in keys:
        if attrs.get(key) not in (None, ""):
            return int(attrs[key])
    return 0


def _time(nanos: Any) -> datetime | None:
    if nanos in (None, "", 0, "0"):
        return None
    return datetime.fromtimestamp(int(nanos) / 1e9, tz=UTC)


def is_otlp(doc: Any) -> bool:
    return isinstance(doc, dict) and "resourceSpans" in doc


def _documents(text: str) -> list[tuple[str, dict]]:
    stripped = text.strip()
    try:
        return [("document", json.loads(stripped))]
    except json.JSONDecodeError:
        pass
    docs = []
    for number, line in enumerate(text.splitlines(), start=1):
        if line.strip():
            try:
                docs.append((f"line {number}", json.loads(line)))
            except json.JSONDecodeError as exc:
                raise InputError(f"line {number}: invalid JSON: {exc}") from exc
    return docs


def _finish(reasons: Any):
    """gen_ai.response.finish_reasons holds one reason per choice; the worst one wins."""
    return worst(reasons if isinstance(reasons, list) else [reasons])


def span_record(span: dict, resource: dict[str, Any]) -> UsageRecord | None:
    attrs = _attributes(span.get("attributes"))
    if "gen_ai.usage.input_tokens" not in attrs and "gen_ai.usage.output_tokens" not in attrs:
        return None
    operation = attrs.get("gen_ai.operation.name")
    if operation is not None and operation not in INFERENCE_OPERATIONS:
        return None
    model = attrs.get("gen_ai.response.model") or attrs.get("gen_ai.request.model")
    if not model:
        raise ValueError("span has token usage but no gen_ai.response.model or gen_ai.request.model")
    raw_provider = str(attrs.get("gen_ai.provider.name") or attrs.get("gen_ai.system") or "unknown")
    cache_read = _int(attrs, *_CACHE_READ)
    cache_write = _int(attrs, *_CACHE_WRITE)
    total_input = _int(attrs, "gen_ai.usage.input_tokens")
    output = _int(attrs, "gen_ai.usage.output_tokens")
    start = _time(span.get("startTimeUnixNano"))
    end = _time(span.get("endTimeUnixNano")) or start
    route = attrs.get("gen_ai.agent.name") or resource.get("service.name")
    customer = attrs.get("enduser.id") or attrs.get("user.id")
    return UsageRecord(
        provider=_PROVIDERS.get(raw_provider, raw_provider),
        model=str(model).removeprefix("models/"),
        start=start,
        end=end,
        uncached_input_tokens=max(0, total_input - cache_read - cache_write),
        cache_read_tokens=cache_read,
        cache_write_short_tokens=cache_write,
        output_tokens=output,
        reasoning_tokens=min(output, _int(attrs, "gen_ai.usage.reasoning.output_tokens")),
        per_request=True,
        route=str(route) if route else None,
        task_id=span.get("traceId") or None,
        customer=str(customer) if customer else None,
        request_id=request_id_of({"response": attrs.get("gen_ai.response.id"), "span": span.get("spanId")},
                                 ("response", "span")),
        finish=_finish(attrs.get("gen_ai.response.finish_reasons")),
        labels=scalar_labels(resource),
        # Opt-in content attributes; absent unless the app records prompts.
        **prompt_fields(attrs.get("gen_ai.system_instructions"), attrs.get("gen_ai.input.messages")),
    )


def load(path: Path, text: str) -> list[UsageRecord]:
    records: list[UsageRecord] = []
    for where, doc in _documents(text):
        if not is_otlp(doc):
            raise InputError(f"{path} {where}: expected an OTLP JSON object with 'resourceSpans'")
        for resource_spans in doc["resourceSpans"]:
            resource = _attributes((resource_spans.get("resource") or {}).get("attributes"))
            for scope in resource_spans.get("scopeSpans", []):
                for span in scope.get("spans", []):
                    try:
                        record = span_record(span, resource)
                    except (TypeError, ValueError, ValidationError) as exc:
                        raise InputError(f"{path} {where} span {span.get('spanId', '?')}: {exc}") from exc
                    if record:
                        records.append(record)
    return records
