"""Fixes from a code review: price matching, verdicts, usage shapes, time zones, untrusted text in
CSV and Markdown, non-finite numbers, zero prices, adapters, trends, output files and retries."""

import csv
import json
from datetime import UTC, date, datetime, timedelta, timezone

import pytest

from cost_profiler.adapters.langfuse import observation_record
from cost_profiler.adapters.litellm import is_spend_log_row
from cost_profiler.adapters.openrouter import reported_charge
from cost_profiler.adapters.otel import span_record
from cost_profiler.adapters.request_log import money, parse_row
from cost_profiler.analyze import build_profile, spend_trend
from cost_profiler.cli import main
from cost_profiler.compare import NOT_A_SAVING, SAVED, compare
from cost_profiler.compare_report import render_compare_json, render_compare_markdown
from cost_profiler.csv_export import write_csvs
from cost_profiler.drivers import spend_change
from cost_profiler.findings import find_opportunities
from cost_profiler.html_report import _daily_chart
from cost_profiler.margins import load_revenue
from cost_profiler.models import InputError, UsageRecord
from cost_profiler.monitor import Settings, load_settings, render_check_markdown, run_checks
from cost_profiler.notify import _retry_after, post_json
from cost_profiler.pricing import PriceTable, load_price_table, price_record
from cost_profiler.report import _usd, md_cell, render_markdown

M = 1_000_000


def _at(day: int, hour: int = 12, month: int = 12) -> datetime:
    return datetime(2026, month, day, hour, tzinfo=UTC)


# Price matching ----------------------------------------------------------------------------

@pytest.mark.parametrize("model", ["gpt-4.1-nano", "gpt-4o-realtime-preview", "gpt-4o-audio-preview",
                                   "gpt-5.4-codex", "gemini-3.6-flash-lite", "claude-opus-4-5-thinking"])
def test_variants_of_a_priced_model_are_not_priced_as_it(table, model):
    assert table.lookup(model) is None


@pytest.mark.parametrize(("model", "key"), [
    ("gpt-4o-2024-08-06", "gpt-4o"), ("gpt-4.1-mini-2025-04-14", "gpt-4.1-mini"),
    ("claude-haiku-4-5-20251001", "claude-haiku-4-5"), ("claude-opus-4-5@20251101", "claude-opus-4-5"),
    ("gemini-3.1-flash-lite-001", "gemini-3.1-flash-lite"), ("claude-opus-4-1-latest", "claude-opus-4-1"),
    ("gemini-3.1-pro-preview-customtools", "gemini-3.1-pro-preview"),
])
def test_dated_and_versioned_ids_still_resolve(table, model, key):
    assert table.lookup(model)[0] == key


def test_an_override_keeps_the_older_check_date(table, tmp_path):
    path = tmp_path / "mine.json"
    path.write_text(json.dumps({"verified_on": "2027-06-01", "sources": ["mine"], "models": {
        "acme-1": {"provider": "acme", "input": 1, "cache_write_short": 1, "cache_write_long": 1,
                   "cache_read": 0.1, "output": 2}}}))
    assert load_price_table(path).verified_on == table.verified_on


def _with(table: PriceTable, name: str, **update) -> PriceTable:
    price = table.models["claude-opus-5-5"].model_copy(update=update)
    return table.model_copy(update={"models": {**table.models, name: price}})


def test_zero_prices_never_divide_by_zero(table):
    free = _with(table, "free-model", input=0.0)
    priced = price_record(UsageRecord(provider="anthropic", model="free-model", fast=True,
                                      uncached_input_tokens=10, output_tokens=10), free)
    assert priced.cost.uncached_input == 0 and any("zero standard rate" in n for n in priced.notes)
    records = [UsageRecord(provider="anthropic", model="free-model", start=_at(d), per_request=True,
                           uncached_input_tokens=5_000, task_id=f"t{d}") for d in range(1, 20)]
    find_opportunities(build_profile(records, free))   # no ZeroDivisionError


def test_a_change_spanning_row_gets_a_note(table):
    row = UsageRecord(provider="google", model="gemini-3.8-flash", start=_at(31, 0), end=_at(2, 0, month=1) + timedelta(days=365),
                      uncached_input_tokens=M)
    priced = price_record(row, table)
    assert priced.price.input == 0.75 and any("span a price change" in n for n in priced.notes)


# Verdicts and dollars ----------------------------------------------------------------------

def _tasks(cost_tokens: int, successes: int, n: int = 60, day: int = 1) -> list[UsageRecord]:
    return [UsageRecord(provider="anthropic", model="claude-opus-5-5", start=_at(day + i % 10), per_request=True,
                        uncached_input_tokens=cost_tokens + (i % 7) * 100, task_id=f"d{day}-t{i}",
                        task_success=i < successes) for i in range(n)]


def test_cheaper_but_worse_is_not_a_saving_in_json_and_check(table):
    before, after = build_profile(_tasks(20_000, 60), table), build_profile(_tasks(5_000, 40, day=11), table)
    c = compare(before, after)
    assert c.verdict == NOT_A_SAVING and json.loads(render_compare_json(c))["verdict"] == "not a saving"
    alerts, _ = run_checks(after, Settings(), before, today=date(2026, 12, 20))
    assert any(a.check == "quality" and a.level == "critical" for a in alerts)
    assert not any("a saving held" in a.message for a in alerts)
    assert compare(before, build_profile(_tasks(10_000, 60, day=11), table)).verdict == SAVED


def test_negative_dollars_and_extra_cost(table):
    assert _usd(-150.0) == "-$150" and _usd(-1.5) == "-$1.50" and _usd(-0.01) == "-$0.0100"
    c = compare(build_profile(_tasks(10_000, 60), table), build_profile(_tasks(20_000, 60, day=11), table))
    text = render_compare_markdown(c)
    assert "**Extra cost at the after period's volume:**" in text and "$-" not in text


# Usage shapes and providers ----------------------------------------------------------------

def test_responses_api_without_provider_keeps_reasoning():
    r = parse_row({"model": "gpt-5.4", "usage": {"input_tokens": 100, "output_tokens": 50,
                                                 "output_tokens_details": {"reasoning_tokens": 30}}})
    assert (r.provider, r.uncached_input_tokens, r.output_tokens, r.reasoning_tokens) == ("openai", 100, 50, 30)


@pytest.mark.parametrize("model", ["o3", "o4-mini", "gpt-6.2-sol", "chatgpt-4o-latest"])
def test_openai_model_names_are_recognised(model):
    assert parse_row({"model": model, "usage": {"input_tokens": 1, "output_tokens": 1}}).provider == "openai"


def test_gateway_format_wins_over_the_provider_column():
    r = parse_row({"model": "claude-opus-5-5", "provider": "anthropic",
                   "usage": {"prompt_tokens": 100, "completion_tokens": 50,
                             "prompt_tokens_details": {"cached_tokens": 40}}})
    assert (r.uncached_input_tokens, r.cache_read_tokens, r.output_tokens) == (60, 40, 50)
    plain = parse_row({"model": "claude-opus-5-5", "usage": {"input_tokens": 7, "output_tokens": 3,
                                                             "cache_read_input_tokens": 5}})
    assert (plain.provider, plain.uncached_input_tokens, plain.cache_read_tokens) == ("anthropic", 7, 5)


# Time zones --------------------------------------------------------------------------------

def test_times_are_utc_and_naive_times_mix_with_aware_ones(table):
    plus7 = timezone(timedelta(hours=7))
    early, late = datetime(2026, 12, 2, 3, tzinfo=plus7), datetime(2026, 12, 3, 10)
    rows = [UsageRecord(provider="anthropic", model="claude-opus-5-5", start=early, end=early,
                        per_request=True, uncached_input_tokens=10),
            UsageRecord(provider="anthropic", model="claude-opus-5-5", start=late, end=late,
                        per_request=True, uncached_input_tokens=10)]
    assert rows[0].start == datetime(2026, 12, 1, 20, tzinfo=UTC) and rows[1].start.tzinfo == UTC
    text = render_markdown(build_profile(rows, table), [])
    assert "2026-12-01 20:00 to 2026-12-03 10:00 UTC" in text


# Untrusted text ----------------------------------------------------------------------------

def test_csv_cells_cannot_run_as_formulas(table, tmp_path):
    rows = [UsageRecord(provider="anthropic", model="claude-opus-5-5", route=route, customer="+cmd|' /C calc'!A0",
                        uncached_input_tokens=10) for route in ("=HYPERLINK(\"http://x\")", "@SUM(1)", "plain")]
    write_csvs(tmp_path, build_profile(rows, table), [])
    with (tmp_path / "breakdown.csv").open(encoding="utf-8-sig") as handle:
        names = [row["name"] for row in csv.DictReader(handle)]
    assert "'=HYPERLINK(\"http://x\")" in names and "'@SUM(1)" in names and "plain" in names
    assert "'+cmd|' /C calc'!A0" in names


def test_markdown_cells_escape_pipes_and_line_breaks(table):
    assert md_cell("a|b\nc") == "a\\|b c"
    rows = [UsageRecord(provider="anthropic", model="claude-opus-5-5", route="search|rerank\nv2",
                        uncached_input_tokens=10)]
    text = render_markdown(build_profile(rows, table), [])
    assert "| search\\|rerank v2 |" in text


# Settings and money ------------------------------------------------------------------------

@pytest.mark.parametrize(("body", "message"), [
    ("[budget]\nmonthly_usd = nan\n", "must be a positive number"),
    ("[budget]\nmonthly_usd = inf\n", "must be a positive number"),
    ("[budget.routes]\nsearch = -inf\n", "must be a positive number"),
    ("[budget]\nmonthly_budget = 100\n", "unknown key 'monthly_budget' in \\[budget\\]"),
    ("[checks]\nmax_regresion = 0.1\n", "unknown key 'max_regresion'"),
    ("budgets = 1\n", "unknown key 'budgets' in the file"),
    ("budget = 5\n", "'budget' must be a table"),
    ("[budget]\nroutes = 3\n", "'routes' must be a table"),
])
def test_settings_reject_bad_numbers_typos_and_shapes(tmp_path, body, message):
    path = tmp_path / "c.toml"
    path.write_text(body)
    with pytest.raises(InputError, match=message):
        load_settings(path)


def test_non_finite_amounts_are_rejected(tmp_path):
    path = tmp_path / "revenue.csv"
    path.write_text("customer,monthly_revenue_usd\nacct-1,nan\n")
    with pytest.raises(InputError, match="cannot read 'nan'"):
        load_revenue(path)
    assert money("inf") is None and money("nan") is None and money("2.5") == 2.5


def test_negative_openrouter_charge_is_left_out():
    assert reported_charge({"total_cost": -0.02}) is None
    assert reported_charge({"total_cost": 0.02, "is_byok": True, "upstream_inference_cost": -0.05}) is None
    assert reported_charge({"total_cost": 0.02}) == 0.02


# Spend change, trend and chart -------------------------------------------------------------

def test_spend_change_needs_both_periods_on_one_basis(table):
    long = build_profile([UsageRecord(provider="anthropic", model="claude-opus-5-5", start=_at(d), end=_at(d),
                                      uncached_input_tokens=M, route="r") for d in range(1, 15)], table)
    short = build_profile([UsageRecord(provider="anthropic", model="claude-opus-5-5", start=_at(20, 9), end=_at(20, 15),
                                       uncached_input_tokens=M, route="r")], table)
    assert spend_change(long, short) is None
    assert spend_change(short, short).basis == "per period" and spend_change(long, long).basis == "per 30 days"


def _daily(table, days):
    return build_profile([UsageRecord(provider="anthropic", model="claude-opus-5-5", start=_at(1) + timedelta(days=d),
                                      uncached_input_tokens=M) for d in days], table)


def test_no_trend_when_most_days_are_empty(table):
    assert spend_trend(_daily(table, [0, 4, 8, 12, 16, 20])) is None
    assert spend_trend(_daily(table, range(14))) is not None


def test_chart_has_a_slot_for_every_calendar_day():
    chart = _daily_chart({date(2026, 12, 1): 1.0, date(2026, 12, 4): 2.0}, [])
    assert chart.count("<title>") == 4 and "2026-12-02: $0.0000" in chart


# Adapters ----------------------------------------------------------------------------------

def test_langfuse_reasoning_and_long_cache_writes():
    record = observation_record({"type": "GENERATION", "traceId": "t", "model": "claude-opus-5-5",
                                 "usageDetails": {"input": 10, "output": 5, "reasoning_tokens": 3,
                                                  "input_cache_creation_1h": 100, "input_cache_creation": 20}})
    assert (record.output_tokens, record.reasoning_tokens) == (8, 3)
    assert (record.cache_write_long_tokens, record.cache_write_short_tokens) == (100, 20)


def test_litellm_detection_needs_more_than_two_fields():
    assert not is_spend_log_row({"request_id": "r1", "spend": 0.1, "model": "x"})
    assert is_spend_log_row({"request_id": "r1", "spend": 0.1, "call_type": "acompletion"})


def test_otel_keeps_the_end_time_and_limits_labels():
    span = {"traceId": "t", "spanId": "s", "startTimeUnixNano": "1796000000000000000",
            "endTimeUnixNano": "1796000004000000000",
            "attributes": [{"key": "gen_ai.request.model", "value": {"stringValue": "claude-opus-5-5"}},
                           {"key": "gen_ai.usage.input_tokens", "value": {"intValue": "10"}}]}
    resource = {f"k{i}": "v" * 500 for i in range(80)}
    record = span_record(span, resource)
    assert (record.end - record.start).total_seconds() == pytest.approx(4)
    assert len(record.labels) == 50 and all(len(v) == 200 for v in record.labels.values())


# Findings wording --------------------------------------------------------------------------

def test_newer_model_advice_names_claude_only_for_claude(table):
    gemini = _with(table, "acme-old", provider="google", newer="gemini-4-hydrogen", input=10.0, output=50.0)
    rows = [UsageRecord(provider="google", model="acme-old", uncached_input_tokens=M, output_tokens=M)]
    [finding] = [f for f in find_opportunities(build_profile(rows, gemini)) if f.key.startswith("newer-model")]
    assert "Claude" not in finding.action and finding.action.startswith("Run your eval on gemini-4-hydrogen")


# CLI and delivery --------------------------------------------------------------------------

def test_unwritable_output_is_an_error_not_a_crash(tmp_path, capsys):
    log = tmp_path / "log.jsonl"
    log.write_text(json.dumps({"model": "claude-opus-5-5", "usage": {"input_tokens": 5, "output_tokens": 1}}))
    assert main(["report", str(log), "-o", str(tmp_path / "missing" / "out.md")]) == 2
    assert "cannot write file" in capsys.readouterr().err


def test_retry_after_as_an_http_date():
    now = lambda: datetime(2026, 12, 20, 12, 0, 0, tzinfo=UTC)  # noqa: E731
    assert _retry_after({"Retry-After": "Sun, 20 Dec 2026 12:00:20 GMT"}, now) == pytest.approx(20)
    assert _retry_after({"Retry-After": "Sun, 20 Dec 2026 11:00:00 GMT"}, now) == 0
    assert _retry_after({"Retry-After": "soon"}, now) is None


def test_503_honours_retry_after(monkeypatch):
    import io
    import urllib.error
    calls, waits = [], []

    class Ok:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b""

    def opener(request, timeout):
        calls.append(1)
        if len(calls) == 1:
            raise urllib.error.HTTPError("https://x", 503, "busy", {"Retry-After": "7"}, io.BytesIO(b""))
        return Ok()
    post_json("https://x", {}, opener=opener, sleep=waits.append)
    assert waits == [7.0]


def test_check_markdown_escapes_alert_text(table):
    profile = build_profile([UsageRecord(provider="anthropic", model="claude-opus-5-5", uncached_input_tokens=1)], table)
    from cost_profiler.monitor import Alert
    text = render_check_markdown(profile, [Alert("warning", "route", "Route 'a|b' rose")])
    assert "| warning | route | Route 'a\\|b' rose |" in text


# Dated price changes -----------------------------------------------------------------------

def _acme(table: PriceTable, **update) -> PriceTable:
    from cost_profiler.pricing import ModelPrice
    fields = {"provider": "acme", "input": 1.0, "cache_write_short": 1.0, "cache_write_long": 1.0,
              "cache_read": 0.1, "output": 2.0}
    fields.update(update)
    return table.model_copy(update={"models": {**table.models, "acme-1": ModelPrice.model_validate(fields)}})


def _acme_row(day: date) -> UsageRecord:
    at = datetime(day.year, day.month, day.day, 12, tzinfo=UTC)
    return UsageRecord(provider="acme", model="acme-1", start=at, end=at, uncached_input_tokens=M)


def test_an_older_change_does_not_hide_a_newer_announced_one(table):
    priced = _acme(table, valid_until="2027-06-30",
                   changes=[{"from": "2027-01-01", "input": 2.0, "cache_write_short": 2.0,
                             "cache_write_long": 2.0, "cache_read": 0.2, "output": 4.0}])
    february, july = price_record(_acme_row(date(2027, 2, 1)), priced), price_record(_acme_row(date(2027, 7, 1)), priced)
    assert february.cost.total == pytest.approx(2.0) and february.notes == []
    assert july.cost.total == pytest.approx(2.0) and any("2027-06-30" in n for n in july.notes)
    newer = _acme(table, valid_until="2027-06-30",
                  changes=[{"from": "2027-01-01", "input": 2.0, "cache_write_short": 2.0, "cache_write_long": 2.0,
                            "cache_read": 0.2, "output": 4.0},
                           {"from": "2027-07-01", "input": 3.0, "cache_write_short": 3.0, "cache_write_long": 3.0,
                            "cache_read": 0.3, "output": 6.0}])
    later = price_record(_acme_row(date(2027, 7, 1)), newer)
    assert later.cost.total == pytest.approx(3.0) and later.notes == []


def test_changes_must_be_in_order_and_alone(table):
    from cost_profiler.pricing import ModelPrice
    rates = {"input": 1.0, "cache_write_short": 1.0, "cache_write_long": 1.0, "cache_read": 0.1, "output": 2.0}
    with pytest.raises(ValueError, match="date order"):
        ModelPrice.model_validate({"provider": "acme", **rates, "changes": [{"from": "2027-02-01", **rates},
                                                                           {"from": "2027-01-01", **rates}]})
    with pytest.raises(ValueError, match="long_context or fast"):
        ModelPrice.model_validate({"provider": "acme", **rates, "fast": {"input": 2.0, "output": 4.0},
                                   "changes": [{"from": "2027-01-01", **rates}]})


def test_findings_use_the_rates_in_force_on_each_record(table, examples):
    """The sample log priced with today's rates as a dated change from 2020 must give the same
    findings as the plain table: no finding may fall back to a model's original rates."""
    from cost_profiler.adapters import load_file
    from cost_profiler.pricing import TokenRates
    records = load_file(examples / "sample_requests.jsonl")
    models = dict(table.models)
    for key, price in table.models.items():
        if price.long_context or price.fast or price.changes:
            continue
        rates = {name: getattr(price, name) for name in TokenRates.model_fields}
        stale = {"input": price.input * 3, "cache_write_short": price.cache_write_short * 3,
                 "cache_write_long": price.cache_write_long * 3, "cache_read": price.input * 2.9,
                 "output": price.output * 3}
        models[key] = price.model_copy(update={**stale, "changes": [_change("2020-01-01", rates)]})
    dated = table.model_copy(update={"models": models})
    plain = {(f.key, round(f.savings or 0, 6)) for f in find_opportunities(build_profile(records, table))}
    shifted = {(f.key, round(f.savings or 0, 6)) for f in find_opportunities(build_profile(records, dated))}
    assert plain == shifted
    assert any(key.startswith(("cache-hit", "volatile-prefix", "cache-duration")) for key, _ in plain)


def _change(day: str, rates: dict):
    from cost_profiler.pricing import PriceChange
    return PriceChange.model_validate({"from": day, **rates})


def test_gemini_helium_has_the_caching_minimum(table):
    assert table.models["gemini-helium"].min_cache_tokens == 4096
