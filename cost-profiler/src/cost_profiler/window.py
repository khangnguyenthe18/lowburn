"""Keep only the records inside a window of whole UTC days, for running on a rolling log.

--since and --until take dates (YYYY-MM-DD) and include both days. --last N keeps the N days
ending on the newest record's day, so a log exported with a lag still gives N full days.
Records with no time cannot be placed in a window and are left out, with a count.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

from .models import InputError, UsageRecord


@dataclass
class Window:
    since: date | None = None
    until: date | None = None
    last: int | None = None

    @property
    def active(self) -> bool:
        return self.since is not None or self.until is not None or self.last is not None


def parse_day(value: str | None, flag: str) -> date | None:
    if value is None:
        return None
    try:
        return date.fromisoformat(value.strip())
    except ValueError:
        raise InputError(f"{flag} expects a date like 2026-12-01, got {value!r}") from None


def make_window(since: str | None, until: str | None, last: int | None) -> Window:
    window = Window(parse_day(since, "--since"), parse_day(until, "--until"), last)
    if last is not None and (window.since or window.until):
        raise InputError("--last cannot be combined with --since or --until")
    if last is not None and last < 1:
        raise InputError("--last expects a number of days, 1 or more")
    if window.since and window.until and window.since > window.until:
        raise InputError(f"--since {window.since} is after --until {window.until}")
    return window


def _day(moment: datetime) -> date:
    return (moment if moment.tzinfo else moment.replace(tzinfo=UTC)).astimezone(UTC).date()


def apply_window(records: list[UsageRecord], window: Window) -> tuple[list[UsageRecord], int]:
    """The records whose start falls in the window, and how many had no time."""
    if not window.active:
        return records, 0
    dated = [r for r in records if r.start is not None]
    undated = len(records) - len(dated)
    since, until = window.since, window.until
    if window.last is not None and dated:
        until = max(_day(r.start) for r in dated)
        since = until - timedelta(days=window.last - 1)
    kept = [r for r in dated if (since is None or _day(r.start) >= since) and (until is None or _day(r.start) <= until)]
    if not kept:
        span = f"{since or 'the start'} to {until or 'the end'}"
        raise InputError(f"no dated usage rows from {span}" + (f" ({undated:,} rows have no time)" if undated else ""))
    return kept, undated
