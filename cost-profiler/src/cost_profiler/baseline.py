"""A locked baseline: the usage records of a reference period, saved to one JSON file so later
periods can be compared with it after the raw logs are gone.

Only token counts, timestamps and labels (model, route, task id and outcome, customer) are
kept: never prompt text, nor prompt fingerprints. Prices are not stored either. When a baseline is compared or checked,
both periods are priced with the same, current table, so a saving reflects a change in usage,
not a change in a provider's prices.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .models import InputError, UsageRecord

FORMAT_KEY = "cost_profiler_baseline"
VERSION = 1
_NOT_STORED = {"prompt_bytes", "prompt_blocks"}  # fingerprints are only used within one period


def render_baseline(records: list[UsageRecord], sources: list[str], label: str | None = None,
                    created: datetime | None = None) -> str:
    starts = [r.start for r in records if r.start]
    doc = {
        FORMAT_KEY: VERSION,
        "label": label,
        "created": (created or datetime.now(UTC)).isoformat(timespec="seconds"),
        "sources": sources,
        "period": {"start": min(starts).isoformat() if starts else None,
                   "end": max(starts).isoformat() if starts else None},
        "records": [record.model_dump(mode="json", exclude=_NOT_STORED, exclude_defaults=True)
                    for record in records],
    }
    return json.dumps(doc, separators=(",", ":")) + "\n"


def is_baseline(doc: Any) -> bool:
    return isinstance(doc, dict) and FORMAT_KEY in doc


def load(path: Path, text: str, notes: list[str] | None = None) -> list[UsageRecord]:
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        raise InputError(f"{path}: invalid JSON: {exc}") from exc
    if not is_baseline(doc):
        raise InputError(f"{path}: not a cost-profiler baseline file")
    if doc[FORMAT_KEY] != VERSION:
        raise InputError(f"{path}: baseline version {doc[FORMAT_KEY]!r} is not supported (expected {VERSION})")
    records = []
    for index, row in enumerate(doc.get("records") or [], start=1):
        try:
            records.append(UsageRecord.model_validate(row))
        except ValidationError as exc:
            raise InputError(f"{path} record {index}: {exc}") from exc
    return records
