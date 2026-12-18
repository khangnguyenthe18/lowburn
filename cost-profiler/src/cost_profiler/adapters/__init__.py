"""Input adapters: each turns one export format into a list of UsageRecord."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..models import InputError, UsageRecord
from . import anthropic_usage, openai_usage, request_log

FORMATS = ("auto", "anthropic-usage", "openai-usage", "requests")


def _pages(doc: Any) -> list[dict]:
    """Accept one API page or a JSON list of pages (several paginated responses saved together)."""
    if isinstance(doc, dict):
        return [doc]
    if isinstance(doc, list) and all(isinstance(page, dict) and "data" in page for page in doc):
        return doc
    return []


def detect_format(path: Path, text: str) -> str:
    if path.suffix.lower() in (".csv", ".jsonl", ".ndjson"):
        return "requests"
    try:
        doc = json.loads(text)
    except json.JSONDecodeError:
        return "requests"  # not one JSON document: treat as JSON Lines
    for page in _pages(doc):
        rows = page.get("data")
        if not isinstance(rows, list) or not rows:
            continue
        first = rows[0]
        if isinstance(first, dict) and "usage" in first and "group" in first:
            return "anthropic-usage"
        if isinstance(first, dict) and "results" in first:
            return "openai-usage"
    if isinstance(doc, list):
        return "requests"  # JSON array of request records
    raise InputError(f"{path}: cannot tell the export format; pass --format explicitly")


def load_file(path: Path, fmt: str = "auto") -> list[UsageRecord]:
    if fmt not in FORMATS:
        raise InputError(f"unknown format {fmt!r}; choose one of {', '.join(FORMATS)}")
    try:
        text = path.read_text("utf-8-sig")
    except OSError as exc:
        raise InputError(f"{path}: cannot read file: {exc}") from exc
    if not text.strip():
        raise InputError(f"{path}: file is empty")

    if fmt == "auto":
        fmt = detect_format(path, text)
    if fmt == "requests":
        return request_log.load(path, text)

    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        raise InputError(f"{path}: invalid JSON: {exc}") from exc
    pages = _pages(doc)
    if not pages:
        raise InputError(f"{path}: expected an API response object or a list of them")
    loader = anthropic_usage.load_page if fmt == "anthropic-usage" else openai_usage.load_page
    records: list[UsageRecord] = []
    for index, page in enumerate(pages):
        records.extend(loader(page, f"{path} page {index + 1}"))
    return records
