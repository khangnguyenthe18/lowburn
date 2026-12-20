"""Send check results to Slack (an incoming webhook) or to any other webhook as JSON.

The webhook URLs are secrets, so they come only from environment variables, never from the
command line or a config file, and they are never printed. Only https URLs are accepted, and
redirects are refused, so the alerts cannot be sent anywhere but the configured host.

Delivery has a timeout per attempt and retries with exponential backoff on network errors,
HTTP 429 (waiting as long as Retry-After asks, up to a cap) and 5xx; any other HTTP error is
final. Slack: POST {"text": ...} with &, < and > escaped (Slack's message formatting rules).
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit

from .analyze import Profile
from .models import InputError
from .monitor import CRITICAL, INFO, LEVEL_ORDER, WARNING, Alert, render_check_json
from .report import _period_text, _usd

SLACK_ENV = "COST_PROFILER_SLACK_WEBHOOK"
WEBHOOK_ENV = "COST_PROFILER_WEBHOOK_URL"
CHANNELS = {"slack": SLACK_ENV, "webhook": WEBHOOK_ENV}
ALWAYS = "always"
TIMEOUT_SECONDS = 10.0
ATTEMPTS = 3
BACKOFF_SECONDS = 1.0          # waits 1 s, then 2 s
MAX_WAIT_SECONDS = 30.0        # cap on any single wait, Retry-After included
SLACK_TEXT_LIMIT = 3_000       # well under Slack's limits for one message's text
TAIL_ROOM = 60                 # kept free for the "... and N more alerts" line
USER_AGENT = "cost-profiler"


class DeliveryError(Exception):
    """The notification could not be delivered; the message never contains the URL."""


def should_send(alerts: list[Alert], notify_on: str) -> bool:
    if notify_on == ALWAYS:
        return True
    return any(LEVEL_ORDER[a.level] <= LEVEL_ORDER[notify_on] for a in alerts)


def slack_escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def slack_text(profile: Profile, alerts: list[Alert], title: str, notify_on: str,
               limit: int = SLACK_TEXT_LIMIT) -> str:
    """A title line with the counts, the period and spend, then one line per alert at or above
    `notify_on`, most severe first, cut to `limit` characters with a count of what was left out."""
    counts = {level: sum(1 for a in alerts if a.level == level) for level in (CRITICAL, WARNING, INFO)}
    floor = INFO if notify_on == ALWAYS else notify_on
    shown = sorted((a for a in alerts if LEVEL_ORDER[a.level] <= LEVEL_ORDER[floor]),
                   key=lambda a: LEVEL_ORDER[a.level])
    head = (f"*{slack_escape(title)}*: {counts[CRITICAL]} critical, {counts[WARNING]} warning, {counts[INFO]} info\n"
            f"{slack_escape(_period_text(profile))}; spend {_usd(profile.total.cost.total)}")
    if not alerts:
        return head + "\nNo alerts."
    lines = [head]
    used = len(head)
    for index, alert in enumerate(shown):
        line = f"\u2022 [{alert.level}] {slack_escape(alert.check)}: {slack_escape(alert.message)}"
        rest = len(shown) - index
        if used + 1 + len(line) + 1 + TAIL_ROOM > limit:
            lines.append(f"\u2026 and {rest} more alert{'s' if rest > 1 else ''} (see the full check output)")
            break
        lines.append(line)
        used += len(line) + 1
    return "\n".join(lines)


def webhook_payload(profile: Profile, alerts: list[Alert], title: str) -> dict:
    return {"title": title, "period": _period_text(profile), **json.loads(render_check_json(profile, alerts))}


def webhook_url(env_name: str) -> str:
    url = os.environ.get(env_name, "").strip()
    if not url:
        raise InputError(f"set {env_name} to the webhook URL (it is read only from the environment)")
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname:
        raise InputError(f"{env_name} must be an https:// URL")
    return url


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
        return None   # a 3xx becomes an HTTPError: the payload goes only to the configured host


_OPENER = urllib.request.build_opener(_NoRedirect)


def _retry_after(headers, now: Callable[[], datetime] = lambda: datetime.now(UTC)) -> float | None:  # noqa: ANN001
    """Seconds to wait from a Retry-After header: a number of seconds, or an HTTP date."""
    value = headers.get("Retry-After") if headers else None
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - now()).total_seconds())


def post_json(url: str, payload: dict, *, opener: Callable = _OPENER.open,
              sleep: Callable[[float], None] = time.sleep, attempts: int = ATTEMPTS,
              timeout: float = TIMEOUT_SECONDS) -> None:
    body = json.dumps(payload).encode("utf-8")
    for attempt in range(1, attempts + 1):
        request = urllib.request.Request(url, data=body, method="POST",
                                         headers={"Content-Type": "application/json", "User-Agent": USER_AGENT})
        backoff = BACKOFF_SECONDS * 2 ** (attempt - 1)
        try:
            with opener(request, timeout=timeout) as response:
                response.read()
            return
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read(200).decode("utf-8", "replace").strip() if exc.fp else ""
            finally:
                exc.close()
            reason = f"HTTP {exc.code}" + (f" ({detail})" if detail else "")
            if not (exc.code == 429 or exc.code >= 500) or attempt == attempts:
                raise DeliveryError(reason) from None
            wait = _retry_after(exc.headers) if exc.code in (429, 503) else None
            sleep(min(MAX_WAIT_SECONDS, backoff if wait is None else wait))
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempt == attempts:
                reason = getattr(exc, "reason", exc)
                raise DeliveryError(f"no response after {attempts} attempts ({reason})") from None
            sleep(min(MAX_WAIT_SECONDS, backoff))


def notify(channel: str, profile: Profile, alerts: list[Alert], title: str, notify_on: str,
           post: Callable[[str, dict], None] | None = None) -> bool:
    """Send to one channel ('slack' or 'webhook'); False when nothing met `notify_on`."""
    if not should_send(alerts, notify_on):
        return False
    url = webhook_url(CHANNELS[channel])
    if channel == "slack":
        payload = {"text": slack_text(profile, alerts, title, notify_on)}
    else:
        payload = webhook_payload(profile, alerts, title)
    (post or post_json)(url, payload)
    return True
