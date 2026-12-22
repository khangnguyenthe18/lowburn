"""Input adapters: each turns one export format into a list of UsageRecord."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .. import baseline
from ..models import InputError, UsageRecord
from . import anthropic_usage, langfuse, litellm, openai_usage, openrouter, otel, request_log
from .reading import read_text, suffix_of

FORMATS = ("auto", "anthropic-usage", "openai-usage", "requests", "otel", "litellm", "langfuse", "openrouter",
           "baseline")
_LINE_LOADERS = {
    "requests": request_log.load,
    "otel": otel.load,
    "litellm": litellm.load,
    "langfuse": langfuse.load,
    "openrouter": openrouter.load,
    "baseline": baseline.load,
}


def _pages(doc: Any) -> list[dict]:
    """Accept one API page or a JSON list of pages (several paginated responses saved together)."""
    if isinstance(doc, dict):
        return [doc]
    if isinstance(doc, list) and all(isinstance(page, dict) and "data" in page for page in doc):
        return doc
    return []


def _row_format(row: Any) -> str | None:
    """The format one JSON object belongs to, when it is unmistakable."""
    if otel.is_otlp(row):
        return "otel"
    if litellm.is_spend_log_row(row):
        return "litellm"
    if langfuse.is_observation(row):
        return "langfuse"
    if openrouter.is_generation(row):
        return "openrouter"
    return None


def _first_line(text: str) -> Any:
    """The first line that is a JSON object; a log can open with a line from something else."""
    for line in text.split("\n"):
        if line.lstrip().startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                return None
    return None


def detect_format(path: Path, text: str) -> str:
    if request_log.is_table(path, text):
        return "requests"
    try:
        doc = json.loads(text)
    except json.JSONDecodeError:
        # JSON Lines: one object per line, from an app log or a tool's export
        return _row_format(_first_line(text)) or "requests"
    if suffix_of(path) in (".jsonl", ".ndjson"):
        return _row_format(doc) or "requests"  # a one-line JSON Lines file
    if baseline.is_baseline(doc):
        return "baseline"
    if openrouter.is_generation(doc) or (isinstance(doc, list) and doc and openrouter.is_generation(doc[0])):
        return "openrouter"
    if otel.is_otlp(doc):
        return "otel"
    if isinstance(doc, list) and doc and litellm.is_spend_log_row(doc[0]):
        return "litellm"
    if langfuse.observations(doc):
        return "langfuse"
    for page in _pages(doc):
        rows = page.get("data")
        if not isinstance(rows, list) or not rows:
            continue
        first = rows[0]
        if isinstance(first, dict) and "usage" in first and "group" in first:
            return "anthropic-usage"
        if isinstance(first, dict) and "results" in first:
            return "openai-usage"
    if isinstance(doc, list) or request_log.holds_calls(doc):
        return "requests"  # an array of request records, one response, or an object with a list of them
    raise InputError(f"{path}: cannot tell the export format; pass --format explicitly")


def load_file(path: Path | str, fmt: str = "auto", notes: list[str] | None = None) -> list[UsageRecord]:
    """The usage rows of one file. What was left out while reading is described in `notes`."""
    path = Path(path)
    if fmt not in FORMATS:
        raise InputError(f"unknown format {fmt!r}; choose one of {', '.join(FORMATS)}")
    notes = [] if notes is None else notes
    text = read_text(path)
    if not text.strip():
        raise InputError(f"{path}: file is empty")

    if fmt == "auto":
        fmt = detect_format(path, text)
    if fmt in _LINE_LOADERS:
        return _LINE_LOADERS[fmt](path, text, notes)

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
