"""Anthropic Usage and Cost Analytics API: GET /v1/organizations/analytics/usage.

Row shape (docs, analytics-usage-cost-2026-08-24):
  {"starting_at", "ending_at", "group": {"model", "service_tier", "speed", "inference_geo", ...},
   "usage": {"uncached_input_tokens", "cache_creation": {"ephemeral_5m_input_tokens",
             "ephemeral_1h_input_tokens"}, "cache_read_input_tokens", "output_tokens",
             "server_tool_use": {"web_search_requests"}, "requests"}}
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from ..models import UNKNOWN_MODEL, InputError, UsageRecord


def _int(value: Any) -> int:
    return int(value or 0)


def _time(value: Any) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(str(value).replace("Z", "+00:00"))


def load_page(page: dict, where: str) -> list[UsageRecord]:
    rows = page.get("data")
    if not isinstance(rows, list):
        raise InputError(f"{where}: missing 'data' list")
    records = []
    for index, row in enumerate(rows):
        try:
            records.append(_row_to_record(row))
        except (KeyError, TypeError, ValueError) as exc:
            raise InputError(f"{where} row {index + 1}: {exc}") from exc
    return records


def _row_to_record(row: dict) -> UsageRecord:
    group = row.get("group") or {}
    usage = row["usage"]
    creation = usage.get("cache_creation") or {}
    server_tools = usage.get("server_tool_use") or {}
    tier = group.get("service_tier")
    return UsageRecord(
        provider="anthropic",
        model=group.get("model") or UNKNOWN_MODEL,
        start=_time(row.get("starting_at")),
        end=_time(row.get("ending_at")),
        uncached_input_tokens=_int(usage.get("uncached_input_tokens")),
        cache_read_tokens=_int(usage.get("cache_read_input_tokens")),
        cache_write_short_tokens=_int(creation.get("ephemeral_5m_input_tokens")),
        cache_write_long_tokens=_int(creation.get("ephemeral_1h_input_tokens")),
        output_tokens=_int(usage.get("output_tokens")),
        requests=_int(usage.get("requests")),
        web_search_requests=_int(server_tools.get("web_search_requests")),
        batch=tier == "batch",
        priority_tier=tier == "priority",
        fast=group.get("speed") == "fast",
        us_only=group.get("inference_geo") == "us",
        route=group.get("workspace_id") or group.get("api_key_id"),
    )
