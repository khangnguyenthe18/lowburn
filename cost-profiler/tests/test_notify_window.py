"""Notifications for check (Slack and a JSON webhook) and the --since/--until/--last window."""

import io
import json
import urllib.error
from datetime import UTC, date, datetime, timedelta

import pytest

from cost_profiler import notify as notify_module
from cost_profiler.analyze import build_profile
from cost_profiler.cli import main
from cost_profiler.models import InputError, UsageRecord
from cost_profiler.monitor import CRITICAL, INFO, WARNING, Alert
from cost_profiler.notify import (
    MAX_WAIT_SECONDS,
    SLACK_ENV,
    WEBHOOK_ENV,
    DeliveryError,
    _NoRedirect,
    notify,
    post_json,
    should_send,
    slack_escape,
    slack_text,
    webhook_payload,
    webhook_url,
)
from cost_profiler.window import Window, apply_window, make_window

URL = "https://hooks.example.com/services/T0/B0/secret"
ALERTS = [Alert(INFO, "baseline", "Compared with the baseline"),
          Alert(CRITICAL, "budget", "Projected $6,000 > budget $5,000 <total>"),
          Alert(WARNING, "spike", "2026-12-02 spent 3x the median day & more")]


@pytest.fixture
def profile(table):
    return build_profile([UsageRecord(provider="anthropic", model="claude-opus-5-5", uncached_input_tokens=250_000,
                                      start=datetime(2026, 12, 1, tzinfo=UTC), per_request=True)], table)


# What gets sent ----------------------------------------------------------------------------

def test_should_send_by_level():
    assert should_send(ALERTS, CRITICAL) and should_send(ALERTS, INFO)
    assert not should_send([Alert(INFO, "x", "y")], WARNING)
    assert not should_send([], INFO) and should_send([], "always")


def test_slack_text_escapes_orders_and_filters(profile):
    text = slack_text(profile, ALERTS, "Check <prod> & co", WARNING)
    assert text.startswith("*Check &lt;prod&gt; &amp; co*: 1 critical, 1 warning, 1 info\n")
    lines = text.splitlines()
    assert lines[2] == "\u2022 [critical] budget: Projected $6,000 &gt; budget $5,000 &lt;total&gt;"
    assert lines[3] == "\u2022 [warning] spike: 2026-12-02 spent 3x the median day &amp; more"
    assert len(lines) == 4   # the info alert is below --notify-on warning
    assert slack_escape("a<b>&c") == "a&lt;b&gt;&amp;c"


def test_slack_text_is_cut_to_the_limit_with_a_count(profile):
    alerts = [Alert(WARNING, "spike", f"day {n} " + "x" * 80) for n in range(100)]
    text = slack_text(profile, alerts, "Cost check", WARNING, limit=1_000)
    assert len(text) <= 1_000 and text.splitlines()[-1].startswith("\u2026 and ")
    shown = sum(1 for line in text.splitlines() if line.startswith("\u2022"))
    assert text.splitlines()[-1] == f"\u2026 and {100 - shown} more alerts (see the full check output)"


def test_always_posts_a_quiet_run(profile):
    assert slack_text(profile, [], "Cost check", "always").endswith("No alerts.")


def test_webhook_payload_is_the_check_json(profile):
    payload = webhook_payload(profile, ALERTS, "Cost check")
    assert payload["title"] == "Cost check" and payload["counts"] == {CRITICAL: 1, WARNING: 1, INFO: 1}
    assert payload["alerts"][1]["check"] == "budget" and "period" in payload


def test_webhook_url_comes_from_the_environment_and_must_be_https(monkeypatch):
    monkeypatch.delenv(SLACK_ENV, raising=False)
    with pytest.raises(InputError, match=f"set {SLACK_ENV}"):
        webhook_url(SLACK_ENV)
    monkeypatch.setenv(SLACK_ENV, "http://hooks.example.com/x")
    with pytest.raises(InputError, match="must be an https:// URL") as exc:
        webhook_url(SLACK_ENV)
    assert "hooks.example.com" not in str(exc.value)
    monkeypatch.setenv(SLACK_ENV, f"  {URL} ")
    assert webhook_url(SLACK_ENV) == URL


def test_notify_sends_nothing_below_the_level(profile, monkeypatch):
    monkeypatch.delenv(SLACK_ENV, raising=False)   # not even looked up
    assert notify("slack", profile, [Alert(INFO, "x", "y")], "t", WARNING, post=lambda *a: 1 / 0) is False


def test_notify_posts_to_each_channel(profile, monkeypatch):
    monkeypatch.setenv(SLACK_ENV, URL)
    monkeypatch.setenv(WEBHOOK_ENV, "https://example.com/hook")
    sent = []
    assert notify("slack", profile, ALERTS, "Cost check", WARNING, post=lambda u, p: sent.append((u, p)))
    assert notify("webhook", profile, ALERTS, "Cost check", WARNING, post=lambda u, p: sent.append((u, p)))
    assert sent[0][0] == URL and set(sent[0][1]) == {"text"}
    assert sent[1][0] == "https://example.com/hook" and sent[1][1]["counts"][CRITICAL] == 1


# Delivery ----------------------------------------------------------------------------------

class _Response:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return b"ok"


def _http_error(code, body=b"", headers=None):
    return urllib.error.HTTPError(URL, code, "error", headers or {}, io.BytesIO(body))


def _opener(outcomes, seen):
    def opener(request, timeout):
        seen.append((request, timeout))
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return _Response()
    return opener


def test_post_sends_json_with_a_timeout():
    seen, waits = [], []
    post_json(URL, {"text": "hi"}, opener=_opener([None], seen), sleep=waits.append)
    request, timeout = seen[0]
    assert request.get_method() == "POST" and json.loads(request.data) == {"text": "hi"}
    assert request.get_header("Content-type") == "application/json" and timeout == 10.0 and waits == []


def test_post_retries_server_errors_with_backoff():
    seen, waits = [], []
    post_json(URL, {}, opener=_opener([_http_error(500), _http_error(503), None], seen), sleep=waits.append)
    assert len(seen) == 3 and waits == [1.0, 2.0]


def test_post_waits_as_long_as_retry_after_asks_up_to_a_cap():
    waits = []
    post_json(URL, {}, opener=_opener([_http_error(429, headers={"Retry-After": "5"}), None], []), sleep=waits.append)
    post_json(URL, {}, opener=_opener([_http_error(429, headers={"Retry-After": "600"}), None], []), sleep=waits.append)
    post_json(URL, {}, opener=_opener([_http_error(429, headers={"Retry-After": "soon"}), None], []),
              sleep=waits.append)
    assert waits == [5.0, MAX_WAIT_SECONDS, 1.0]


def test_client_errors_are_final_and_never_show_the_url():
    seen = []
    with pytest.raises(DeliveryError) as exc:
        post_json(URL, {}, opener=_opener([_http_error(404, b"no_service")], seen), sleep=lambda s: None)
    assert len(seen) == 1 and str(exc.value) == "HTTP 404 (no_service)" and "secret" not in str(exc.value)


def test_network_errors_give_up_after_the_last_attempt():
    seen, waits = [], []
    failures = [urllib.error.URLError("timed out"), TimeoutError("read timed out"), urllib.error.URLError("refused")]
    with pytest.raises(DeliveryError, match="no response after 3 attempts \\(refused\\)"):
        post_json(URL, {}, opener=_opener(failures, seen), sleep=waits.append)
    assert len(seen) == 3 and waits == [1.0, 2.0]


def test_redirects_are_refused():
    assert _NoRedirect().redirect_request(None, None, 302, "Found", {}, "http://elsewhere.example/") is None


# The check command -------------------------------------------------------------------------

def _log(tmp_path, days=10, budget_breaking=False):
    path = tmp_path / "log.jsonl"
    rows = [{"ts": f"2026-12-{day:02d}T12:00:00Z", "model": "claude-opus-5-5", "route": "r",
             "usage": {"input_tokens": 250_000 * (40 if budget_breaking else 1), "output_tokens": 10}}
            for day in range(1, days + 1)]
    path.write_text("\n".join(json.dumps(r) for r in rows))
    return path


def test_check_needs_the_url_before_it_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv(SLACK_ENV, raising=False)
    assert main(["check", str(_log(tmp_path)), "--notify", "slack"]) == 2
    assert f"set {SLACK_ENV}" in capsys.readouterr().err


def test_check_posts_and_reports_delivery_failure(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(SLACK_ENV, URL)
    sent = []
    monkeypatch.setattr(notify_module, "post_json", lambda url, payload: sent.append(payload))
    log = _log(tmp_path, budget_breaking=True)
    assert main(["check", str(log), "--budget", "10", "--notify", "slack", "--fail-on", "never"]) == 0
    assert "[critical] budget" in sent[0]["text"] and "sent the result to slack" in capsys.readouterr().err

    def fail(url, payload):
        raise DeliveryError("HTTP 404 (no_service)")
    monkeypatch.setattr(notify_module, "post_json", fail)
    assert main(["check", str(log), "--budget", "10", "--notify", "slack", "--fail-on", "never"]) == 3
    assert "could not send the result to slack: HTTP 404 (no_service)" in capsys.readouterr().err
    assert main(["check", str(log), "--budget", "10", "--notify", "slack"]) == 1   # the critical alert wins


def test_quiet_check_sends_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv(WEBHOOK_ENV, URL)
    monkeypatch.setattr(notify_module, "post_json", lambda url, payload: 1 / 0)
    assert main(["check", str(_log(tmp_path)), "--notify", "webhook"]) == 0


# Window ------------------------------------------------------------------------------------

def _dated(*days):
    return [UsageRecord(provider="anthropic", model="claude-opus-5-5", start=datetime(2026, 12, d, 23, 59, tzinfo=UTC))
            for d in days]


def test_window_bounds_are_whole_days_and_inclusive():
    kept, undated = apply_window(_dated(1, 2, 3, 4), make_window("2026-12-02", "2026-12-03", None))
    assert [r.start.day for r in kept] == [2, 3] and undated == 0


def test_last_days_end_on_the_newest_record():
    records = _dated(1, 5, 8, 9) + [UsageRecord(provider="anthropic", model="claude-opus-5-5")]
    kept, undated = apply_window(records, make_window(None, None, 3))
    assert [r.start.day for r in kept] == [8, 9] and undated == 1


def test_no_window_keeps_everything():
    records = _dated(1) + [UsageRecord(provider="anthropic", model="claude-opus-5-5")]
    assert apply_window(records, Window()) == (records, 0)


@pytest.mark.parametrize("since,until,last,message", [
    ("12/01/2026", None, None, "--since expects a date like 2026-12-01"),
    ("2026-12-05", "2026-12-01", None, "is after --until"),
    ("2026-12-01", None, 7, "cannot be combined"),
    (None, None, 0, "1 or more"),
])
def test_bad_windows_are_rejected(since, until, last, message):
    with pytest.raises(InputError, match=message):
        make_window(since, until, last)


def test_an_empty_window_is_an_error():
    with pytest.raises(InputError, match="no dated usage rows from 2027-01-01 to the end"):
        apply_window(_dated(1), make_window("2027-01-01", None, None))


def test_report_reads_only_the_window(tmp_path, capsys):
    log = _log(tmp_path)
    with log.open("a") as handle:
        handle.write("\n" + json.dumps({"model": "claude-opus-5-5", "usage": {"input_tokens": 5}}))
    assert main(["report", str(log), "--since", "2026-12-03", "--until", "2026-12-04", "--json"]) == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert data["total"]["requests"] == 2
    assert data["period"]["start"].startswith("2026-12-03") and data["period"]["end"].startswith("2026-12-04")
    assert "left out 1 rows with no time" in captured.err
    assert main(["report", str(log), "--last", "3", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["total"]["requests"] == 3   # Dec 8-10; the undated row is out
    assert main(["baseline", str(log), "--last", "2"]) == 0
    assert json.loads(capsys.readouterr().out)
    assert main(["check", str(log), "--since", "2027-01-01"]) == 2
    assert "no dated usage rows from 2027-01-01" in capsys.readouterr().err


# Real HTTP, on a local server ---------------------------------------------------------------

def _serve(responses):
    """A local server answering each POST with the next (status, headers, body); records bodies."""
    import http.server
    import threading

    received = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            status, headers, body = responses.pop(0)
            self.send_response(status)
            for key, value in headers.items():
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/hook", received


def test_real_post_retries_429_then_succeeds():
    server, url, received = _serve([(429, {"Retry-After": "0"}, b"rate_limited"), (200, {}, b"ok")])
    try:
        post_json(url, {"text": "hi"}, sleep=lambda s: None)
    finally:
        server.shutdown()
    assert received == [{"text": "hi"}, {"text": "hi"}]


def test_real_redirect_is_not_followed():
    server, url, received = _serve([(302, {"Location": "http://127.0.0.1:9/elsewhere"}, b"")])
    try:
        with pytest.raises(DeliveryError, match="HTTP 302"):
            post_json(url, {"text": "hi"}, sleep=lambda s: None)
    finally:
        server.shutdown()
    assert len(received) == 1


def test_real_client_error_body_is_reported():
    server, url, _ = _serve([(404, {}, b"no_service")])
    try:
        with pytest.raises(DeliveryError, match=r"HTTP 404 \(no_service\)"):
            post_json(url, {}, sleep=lambda s: None)
    finally:
        server.shutdown()
