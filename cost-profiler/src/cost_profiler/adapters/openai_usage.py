"""OpenAI organization usage API: GET /v1/organization/usage/completions.

Page shape: {"data": [{"start_time", "end_time", "results": [{"input_tokens",
"input_cached_tokens", "input_cache_write_tokens", "input_cache_write_30m_tokens",
"input_cache_write_12h_tokens", "input_uncached_tokens", "output_tokens",
"num_model_requests", "model", "batch", "project_id", "api_key_id"}]}]}

`input_tokens` includes cached and cache-write tokens, so uncached input is derived
when `input_uncached_tokens` is absent.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from ..models import UNKNOWN_MODEL, InputError, UsageRecord


def _int(value: Any) -> int:
    return int(value or 0)


def _time(value: Any) -> datetime | None:
    if value is None:
        return None
    return datetime.fromtimestamp(int(value), tz=UTC)


def load_page(page: dict, where: str) -> list[UsageRecord]:
    buckets = page.get("data")
    if not isinstance(buckets, list):
        raise InputError(f"{where}: missing 'data' list")
    records = []
    for b_index, bucket in enumerate(buckets):
        for r_index, result in enumerate(bucket.get("results") or []):
            try:
                records.append(_result_to_record(bucket, result))
            except (KeyError, TypeError, ValueError) as exc:
                raise InputError(f"{where} bucket {b_index + 1} result {r_index + 1}: {exc}") from exc
    return records


def split_cache_writes(result: dict) -> tuple[int, int]:
    """Return (short, long) cache-write tokens: 30-minute and 12-hour retention."""
    total = _int(result.get("input_cache_write_tokens"))
    long_ = _int(result.get("input_cache_write_12h_tokens"))
    short = result.get("input_cache_write_30m_tokens")
    short = _int(short) if short is not None else max(0, total - long_)
    return short, long_


def _result_to_record(bucket: dict, result: dict) -> UsageRecord:
    cached = _int(result.get("input_cached_tokens"))
    write_short, write_long = split_cache_writes(result)
    uncached = result.get("input_uncached_tokens")
    if uncached is None:
        uncached = _int(result.get("input_tokens")) - cached - write_short - write_long
    return UsageRecord(
        provider="openai",
        model=result.get("model") or UNKNOWN_MODEL,
        start=_time(bucket.get("start_time")),
        end=_time(bucket.get("end_time")),
        uncached_input_tokens=max(0, _int(uncached)),
        cache_read_tokens=cached,
        cache_write_short_tokens=write_short,
        cache_write_long_tokens=write_long,
        output_tokens=_int(result.get("output_tokens")),
        requests=_int(result.get("num_model_requests")),
        batch=bool(result.get("batch")),
        route=result.get("project_id") or result.get("api_key_id"),
    )
