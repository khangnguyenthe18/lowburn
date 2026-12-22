import json
import re
from datetime import UTC, datetime, timedelta

import pytest

from cost_profiler.analyze import build_profile, daily_spend
from cost_profiler.cli import main
from cost_profiler.findings import find_opportunities
from cost_profiler.html_report import render_html
from cost_profiler.report import MAX_ROWS, render_json, render_markdown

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
        assert re.search(rf"<h2[^>]*>{re.escape(heading)}</h2>", page), heading
    assert page.count('class="flame"') == 1 and page.count("<svg") == page.count("</svg>") == 1
    assert page.count("<table>") >= 5
    # Every section is in the list of sections, and every link there has a target.
    anchors = re.findall(r'<a href="#([^"]+)">', page)
    assert len(anchors) == len(set(anchors)) == page.count("<section ")
    assert all(f'<section id="{anchor}">' in page for anchor in anchors)
    assert "Cost per completed task" in page
    # The spike day is drawn in ink and labelled with its multiple of the median day.
    assert page.count('<g class="odd">') == 1 and ">5.0x</span>" in page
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


# Names with an id in them make one route per request ------------------------------------------

def _many_routes(table, make_record, routes, calls=5):
    """Route r0 is the costliest, then r1, and so on."""
    return build_profile([make_record(route=f"r{i}", task_id=f"t{i}-{n}", output_tokens=2000 - i, per_request=True,
                                      start=T0 + timedelta(minutes=n))
                          for i in range(routes) for n in range(calls)], table)


def test_long_breakdowns_end_in_one_row_for_the_rest(table, make_record):
    profile = _many_routes(table, make_record, 200)
    rest = sum(stats.cost.total for stats in list(profile.by_route.values())[MAX_ROWS:])
    share = f"{rest / profile.total.cost.total:.0%}"
    page, text = render_html(profile, []), render_markdown(profile, [])
    routes = page.split('id="routes"')[1].split("</section>")[0]
    assert routes.count("<tr>") == 1 + MAX_ROWS + 1
    assert f"<td>r{MAX_ROWS - 1}</td>" in routes and f"<td>r{MAX_ROWS}</td>" not in routes
    assert re.search(rf"<td>150 more</td><td class=.bar. style=.--w:0.0%.>\$[\d.,]+</td><td>{share}</td><td>750</td>", routes)
    assert re.search(rf"^\| 150 more \| \$[\d.,]+ \| {share} \| 750 \|", text, re.M)
    for heading in ("Per route", "Request sizes"):
        assert "Only the costliest routes are listed." in page.split(f">{heading}<")[-1][:400], heading
    assert text.count("Only the costliest routes are listed.") == 2
    assert text.count("\n| r49 |") == 3 and "\n| r50 |" not in text       # spend, tasks and sizes
    assert len(json.loads(render_json(profile, []))["by_route"]) == 200       # the data keeps every row


@pytest.mark.parametrize("routes", [1, 2, MAX_ROWS, MAX_ROWS + 1])
def test_short_breakdowns_list_every_row(table, make_record, routes):
    page = render_html(profile := _many_routes(table, make_record, routes), [])
    assert " more</td>" not in page
    assert all(f"<td>{name}</td>" in page for name in profile.by_route)
