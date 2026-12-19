import re
from datetime import UTC, datetime, timedelta

import pytest

from cost_profiler.analyze import build_profile, daily_spend
from cost_profiler.cli import main
from cost_profiler.findings import find_opportunities
from cost_profiler.html_report import render_html

T0 = datetime(2026, 12, 1, tzinfo=UTC)
EVIL = '<script>alert("x")</script>'


def _profile(table, make_record, days=10, spike_day=6):
    records = []
    for day in range(days):
        dollars = 50 if day == spike_day else 10
        at = T0 + timedelta(days=day)
        records.append(make_record(output_tokens=dollars * 50_000, start=at, end=at, route="search",
                                   customer=EVIL if day == 0 else f"c{day}", task_id=f"t{day}",
                                   task_success=day != 3))
    return build_profile(records, table)


def test_page_is_self_contained_and_escapes_input_text(table, make_record):
    profile = _profile(table, make_record)
    page = render_html(profile, find_opportunities(profile), title=f"Report {EVIL}", notice=EVIL,
                       home=("https://example.com/?a=1&b=2", "Back"))
    assert page.startswith("<!DOCTYPE html>")
    assert EVIL not in page and "&lt;script&gt;" in page
    assert "<script" not in page and "<link" not in page and " src=" not in page
    assert 'href="https://example.com/?a=1&amp;b=2"' in page


def test_sections_charts_and_tables(table, make_record):
    profile = _profile(table, make_record)
    page = render_html(profile, find_opportunities(profile))
    for heading in ("Summary", "What to change", "What the money paid for", "Spend per day",
                    "Spend by model", "Spend by route, workspace or project", "Spend by customer",
                    "Cost per task", "Notes"):
        assert f"<h2>{heading}</h2>" in page
    assert page.count("<svg") == page.count("</svg>") >= 4
    assert page.count("<table>") >= 5
    assert "Cost per completed task" in page
    # The spike day is drawn in ink and labelled with its multiple of the median day.
    assert 'fill="#0a070a"' in page and ">5.0x</text>" in page
    # Every bar has an exact value for hover.
    assert re.search(r"<title>2026-12-07: \$50\.00 \(5\.0x the median day\)</title>", page)


def test_minimal_profile_without_dates_routes_or_tasks(table, make_record):
    profile = build_profile([make_record(output_tokens=1000)], table)
    page = render_html(profile, [])
    assert "<h2>Spend per day</h2>" not in page
    assert "<h2>Spend by customer</h2>" not in page and "<h2>Cost per task</h2>" not in page
    assert "No opportunity crossed the thresholds." in page


def test_web_fonts_are_opt_in(table, make_record):
    profile = build_profile([make_record(output_tokens=1000)], table)
    assert "fonts.googleapis.com/css2" in render_html(profile, [], web_fonts=True)


def test_daily_spend_sums_by_day_in_order(table, make_record):
    profile = _profile(table, make_record, days=3, spike_day=1)
    assert list(daily_spend(profile).values()) == pytest.approx([10, 50, 10])


def test_cli_html_output(examples, tmp_path, capsys):
    out = tmp_path / "report.html"
    assert main(["report", str(examples / "requests.jsonl"), "--html", "-o", str(out)]) == 0
    assert out.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")
    with pytest.raises(SystemExit) as exc:
        main(["report", str(examples / "requests.jsonl"), "--html", "--json"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit):
        main(["compare", "--before", "a", "--after", "b", "--html", "--json"])
    assert main(["compare", "--before", "missing-a", "--after", "missing-b", "--html"]) == 2


def test_description_and_canonical_are_escaped(table, make_record):
    profile = build_profile([make_record(output_tokens=1000)], table)
    page = render_html(profile, [], description='Costs "and" <more>', canonical="https://example.com/a?b=1&c=2")
    assert '<meta name="description" content="Costs &quot;and&quot; &lt;more&gt;">' in page
    assert '<link rel="canonical" href="https://example.com/a?b=1&amp;c=2">' in page
