"""Reading log files the way they are really saved: compressed, written as UTF-16 by Windows
PowerShell, cut off in the middle of the last line, printed over several lines by jq, separated by
semicolons, and dated in seconds, milliseconds or text.

What cannot be read is an InputError that names the file and the place. What can safely be left out
(a half-written last line, a line that is not JSON) goes into `notes`, which the command line prints
and the report lists, so nothing disappears without a word.
"""

from __future__ import annotations

import codecs
import csv
import glob
import gzip
import io
import json
import re
import zlib
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

from ..models import InputError

Rows = list[tuple[str, Any]]     # (where in the file, the parsed row)

LOG_SUFFIXES = (".jsonl", ".ndjson", ".json", ".csv", ".tsv", ".log")
TABLE_SUFFIXES = (".csv", ".tsv")
_GZIP = b"\x1f\x8b"
_UNREADABLE = {
    b"PK\x03\x04": "a zip archive or an Excel workbook: unpack it, or save the sheet as CSV",
    b"PAR1": "a Parquet file: export it as JSON Lines or CSV",
    b"SQLite format 3": "a SQLite database: export the table as JSON Lines or CSV",
}
_DELIMITERS = ",;\t|"
_CSV_FIELD_LIMIT = 2**31 - 1     # a logged prompt can be far longer than csv's default of 128 KB
_SPACE = re.compile(r"\s*")


# Files -------------------------------------------------------------------------------------

def suffix_of(path: Path) -> str:
    """The suffix in lower case, looking through .gz: calls.jsonl.gz is .jsonl."""
    suffixes = [s.lower() for s in path.suffixes]
    if suffixes and suffixes[-1] == ".gz":
        suffixes.pop()
    return suffixes[-1] if suffixes else ""


def expand_paths(paths: list[Path]) -> list[Path]:
    """Folders to the logs inside them and patterns to the files they match, each file once.

    PowerShell and cmd pass `logs/*.jsonl` on as it is, so patterns are matched here."""
    found: list[Path] = []
    for path in paths:
        if path.is_dir():
            inside = sorted(p for p in path.rglob("*") if p.is_file() and suffix_of(p) in LOG_SUFFIXES)
            if not inside:
                raise InputError(f"{path}: no log files in this folder (looked for {', '.join(LOG_SUFFIXES)}, "
                                 "also with .gz)")
            found.extend(inside)
        elif not path.exists() and glob.has_magic(str(path)):
            matches = sorted(p for p in map(Path, glob.glob(str(path), recursive=True)) if p.is_file())
            if not matches:
                raise InputError(f"{path}: no file matches this pattern")
            found.extend(matches)
        else:
            found.append(path)
    return list({p.resolve(): p for p in found}.values())


def read_text(path: Path) -> str:
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise InputError(f"{path}: cannot read file: {exc}") from exc
    if data.startswith(_GZIP):
        try:
            data = gzip.decompress(data)
        except (OSError, EOFError, zlib.error) as exc:
            raise InputError(f"{path}: damaged gzip file: {exc}") from exc
    for magic, what in _UNREADABLE.items():
        if data.startswith(magic):
            raise InputError(f"{path}: this is {what}")
    utf16 = data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
    try:
        text = data.decode("utf-16" if utf16 else "utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InputError(f"{path}: not UTF-8 text (first bad byte at {exc.start:,}); "
                         "save it as UTF-8 and try again") from exc
    return text.replace("\r\n", "\n").replace("\r", "\n")


# JSON --------------------------------------------------------------------------------------

def _several_objects(text: str) -> Rows | None:
    """JSON values one after another over many lines, as jq prints them; None if it is not that."""
    decoder, rows = json.JSONDecoder(), []
    position = _SPACE.match(text, 0).end()
    while position < len(text):
        try:
            value, position = decoder.raw_decode(text, position)
        except json.JSONDecodeError:
            return None
        rows.append((f"object {len(rows) + 1}", value))
        position = _SPACE.match(text, position).end()
    return rows


def _count(number: int, singular: str, plural: str) -> str:
    return f"{number:,} {singular if number == 1 else plural}"


def json_rows(path: Path, text: str, notes: list[str]) -> Rows:
    """A JSON array, JSON Lines, or objects printed one after another.

    Lines end at a newline only. str.splitlines() also cuts at U+2028 and U+0085, which JSON allows
    inside a string, so a prompt containing one would be torn in two."""
    if text.lstrip().startswith("["):
        try:
            return [(f"item {index}", item) for index, item in enumerate(json.loads(text), start=1)]
        except json.JSONDecodeError as exc:
            raise InputError(f"{path}: invalid JSON array: {exc}") from exc
    lines = text.split("\n")
    rows: Rows = []
    not_json: list[int] = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            rows.append((f"line {number}", json.loads(line)))
        except json.JSONDecodeError as exc:
            if not line.lstrip().startswith(("{", "[")):
                not_json.append(number)           # a log line from something else, not a usage row
            elif not rows and (several := _several_objects(text)):
                return several
            elif rows and number == len(lines):   # no newline after it: still being written, or cut off
                notes.append(f"{path.name}: the last line is cut off, so it was left out.")
            else:
                raise InputError(f"{path} line {number}: invalid JSON: {exc}") from exc
    if not rows:
        raise InputError(f"{path}: no JSON objects found (line {not_json[0] if not_json else 1} is not JSON)")
    if not_json:
        notes.append(f"{path.name}: {_count(len(not_json), 'line is', 'lines are')} not JSON and "
                     f"{'was' if len(not_json) == 1 else 'were'} left out (first: line {not_json[0]:,}).")
    return rows


# CSV ---------------------------------------------------------------------------------------

def _delimiter(header: str) -> str:
    """The separator that splits the header into the most columns; a comma when none does."""
    return max(_DELIMITERS, key=header.count)


def columns(text: str) -> list[str]:
    """The names in a CSV header, or the words of a first line that is something else."""
    header = text.lstrip("\n").split("\n", 1)[0]
    try:
        return [name.strip() for name in next(csv.reader([header], delimiter=_delimiter(header)), [])]
    except csv.Error:
        return []


def table_rows(path: Path, text: str) -> tuple[list[str], Rows]:
    """Column names and rows of a CSV file separated by commas, semicolons, tabs or bars."""
    header = text.lstrip("\n").split("\n", 1)[0]
    limit = csv.field_size_limit(_CSV_FIELD_LIMIT)
    try:
        reader = csv.DictReader(io.StringIO(text), delimiter=_delimiter(header), restkey="")
        names = [(name or "").strip() for name in reader.fieldnames or []]
        reader.fieldnames = names
        rows = []
        for row in reader:
            row.pop("", None)                     # cells past the last named column
            if any(value not in (None, "") for value in row.values()):
                rows.append((f"line {reader.line_num}", row))
    except csv.Error as exc:
        raise InputError(f"{path}: cannot read the CSV: {exc}") from exc
    finally:
        csv.field_size_limit(limit)
    return names, rows


# Times -------------------------------------------------------------------------------------

_EPOCH_UNITS = ((1e17, 1e9), (1e14, 1e6), (1e11, 1e3))    # from this size on: ns, µs, ms; below: seconds
_EPOCH_TEXT = re.compile(r"\d{10,}(?:\.\d+)?|\d{9}\.\d+")
_SPACED_OFFSET = re.compile(r"\s+([+-]\d\d:?\d\d)$")
EARLIEST_EPOCH = 1e9                                       # September 2001: anything less is not a log time


def _from_epoch(value: float) -> datetime:
    unit = next((per_second for size, per_second in _EPOCH_UNITS if abs(value) >= size), 1.0)
    try:
        return datetime.fromtimestamp(value / unit, tz=UTC)
    except (OSError, OverflowError, ValueError) as exc:
        raise ValueError(f"cannot read {value!r} as a time") from exc


def parse_time(value: Any) -> datetime | None:
    """A time in any form logs use: seconds, milliseconds, microseconds or nanoseconds since 1970 (told
    apart by size, as a number or as text), ISO 8601, "2026-12-20 10:00:00 UTC", or an email-style date.
    A date from a MongoDB export ({"$date": ...}) is read too."""
    if isinstance(value, dict) and "$date" in value:
        value = value["$date"]
        value = value.get("$numberLong") if isinstance(value, dict) else value
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return _from_epoch(value)
    text = str(value).strip()
    if _EPOCH_TEXT.fullmatch(text):
        return _from_epoch(float(text))
    iso = _SPACED_OFFSET.sub(r"\1", text.removesuffix(" UTC")).replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(iso)
    except ValueError:
        pass
    try:
        return parsedate_to_datetime(text)
    except (ValueError, TypeError, IndexError) as exc:
        raise ValueError(f"cannot read {value!r} as a time; use ISO 8601 (2026-12-20T10:00:00Z) "
                         "or seconds since 1970") from exc


def likely_time(value: Any) -> datetime | None:
    """parse_time for a field whose name may mean something else (`time` can be a duration): None
    when it is not a plausible point in time."""
    if isinstance(value, bool) or (isinstance(value, (int, float)) and value < EARLIEST_EPOCH):
        return None
    try:
        return parse_time(value)
    except ValueError:
        return None
