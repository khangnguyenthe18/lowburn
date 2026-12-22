"""The flame graph: its numbers, its drawing in reports and statements, and the folded-stack output."""

import re
from datetime import UTC, datetime

import pytest

from cost_profiler.analyze import build_profile
from cost_profiler.cli import main
from cost_profiler.compare import compare
from cost_profiler.compare_html import render_compare_html
from cost_profiler.findings import find_opportunities
from cost_profiler.flame import MAX_ROUTES, Frame, Where, flame, folded, spend_by_part, spend_within
from cost_profiler.flame_html import draw, spot
from cost_profiler.html_page import figures, minus, table as html_table
from cost_profiler.html_report import render_html
from cost_profiler.models import UsageRecord

IN = 250_000      # tokens that cost $1 on claude-opus-5-5: input at $4, output at $20 per million
OUT = 50_000


def _spend(table, *records):
    return spend_by_part(build_profile(list(records), table).priced)


def _widths(html):
    return [float(width) for width in re.findall(r"width:([\d.]+)%", html)]


# The tree ----------------------------------------------------------------------------------

def test_frames_add_up_from_token_types_to_the_total(table, make_record):
    records = [make_record(route="agent", uncached_input_tokens=3 * IN, output_tokens=2 * OUT, reasoning_tokens=OUT // 2),
               make_record(route="agent", model="claude-haiku-5-5", output_tokens=1000),
               make_record(route="triage", uncached_input_tokens=IN)]
    profile = build_profile(records, table)
    root = flame(spend_by_part(profile.priced))
    assert root.cost == pytest.approx(profile.total.cost.total) and root.level == "total"
    assert [route.name for route in root.children] == ["agent", "triage"]      # costliest first

    def check(frame):
        if frame.children:
            assert sum(child.cost for child in frame.children) == pytest.approx(frame.cost)
        for child in frame.children:
            check(child)
    check(root)
    opus = root.children[0].children[0]
    assert {tip.name: round(tip.cost, 6) for tip in opus.children} == {"Input": 3.0, "Reasoning": 0.5, "Output": 1.5}


def test_without_routes_models_stand_on_the_total(table, make_record):
    root = flame(_spend(table, make_record(output_tokens=OUT), make_record(model="claude-haiku-5-5", output_tokens=OUT)))
    assert [(f.level, f.name) for f in root.children] == [("model", "claude-opus-5-5"), ("model", "claude-haiku-5-5")]


def test_routes_past_the_limit_become_one_frame(table, make_record):
    records = [make_record(route=f"r{i:02}", output_tokens=OUT * (20 - i)) for i in range(MAX_ROUTES + 3)]
    root = flame(_spend(table, *records))
    assert [f.name for f in root.children][-1] == "3 more routes" and len(root.children) == MAX_ROUTES + 1
    assert root.children[-1].cost == pytest.approx(12 + 11 + 10) and root.children[-1].children == ()
    # One route past the limit is shown as itself: a frame named "1 more routes" would say less.
    assert [f.name for f in flame(_spend(table, *records[:MAX_ROUTES + 1])).children][-1] == f"r{MAX_ROUTES:02}"


def test_spend_within_counts_each_dollar_once(table, make_record):
    spend = _spend(table, make_record(route="a", uncached_input_tokens=IN, output_tokens=OUT),
                   make_record(route="b", uncached_input_tokens=2 * IN))
    assert spend_within(spend, Where()) == pytest.approx(4)
    assert spend_within(spend, Where(route="a")) == pytest.approx(2)
    assert spend_within(spend, Where(model="claude-opus-5-5", parts=("input", "write"))) == pytest.approx(3)
    assert spend_within(spend, Where(route="missing")) == 0


# Drawing -----------------------------------------------------------------------------------

def test_widths_are_shares_of_the_parent(table, make_record):
    root = flame(_spend(table, make_record(route="a", uncached_input_tokens=3 * IN), make_record(route="b", output_tokens=OUT)))
    page = draw(root, "All of it")
    assert _widths(page) == [100, 100, 75, 100, 100, 25, 100, 100]
    assert 'title="a, claude-opus-5-5, Input: $3.00 (75%)"' in page and 'aria-label="All of it"' in page
    assert "cut" not in page and "grew" not in page
    assert draw(Frame("Nothing", 0.0, "total"), "Empty") == ""


def test_a_smaller_cost_leaves_the_rest_of_the_width_empty(table, make_record):
    root = flame(_spend(table, make_record(route="a", output_tokens=OUT)))
    page = draw(root, "Now", before=4.0, difference="75% less <now>")
    assert _widths(page)[0] == 25 and '<div class="cut"><p>75% less &lt;now&gt;</p></div>' in page and "grew" not in page
    assert _widths(draw(root, "Now", before=4.0))[0] == 25 and "cut" not in draw(root, "Now", before=4.0)


def test_a_bracket_spans_what_was_added_to_a_larger_cost(table, make_record):
    root = flame(_spend(table, make_record(route="a", output_tokens=OUT)))
    page = draw(root, "Now", before=0.8, difference="25% more <now>")
    assert '<p class="grew">25% more &lt;now&gt;<i style="width:20%"></i></p>' in page
    assert '<ol style="width:100%">' in page and "cut" not in page
    assert "grew" not in draw(root, "Now", before=0.8) and "grew" not in draw(root, "Now", before=1.0, difference="0%")


def test_only_the_part_a_finding_is_about_is_lit(table, make_record):
    root = flame(_spend(table, make_record(route="a", uncached_input_tokens=IN, output_tokens=OUT), make_record(route="b", output_tokens=OUT)))
    assert spot(root, Where(route="a"), "a").count(" on\"") == 4            # the route, its model and both token types
    assert spot(root, Where(route="a", parts=("input",)), "a").count(" on\"") == 1
    assert spot(root, Where(route="missing"), "x").count(" on\"") == 0


def test_every_finding_shows_its_place_and_what_it_costs(table, make_record):
    at = datetime(2026, 12, 1, tzinfo=UTC)
    records = [make_record(route="<agent>", start=at, end=at, uncached_input_tokens=50_000, output_tokens=500, per_request=True)
               for _ in range(60)]
    profile = build_profile(records, table)
    findings = find_opportunities(profile)
    page = render_html(profile, findings)
    assert findings and page.count('class="mini"') == sum(f.where is not None for f in findings) > 0
    assert "<agent>" not in page and "&lt;agent&gt;" in page
    assert "claude-opus-5-5, input: $12.00 in this period, 95% of spend" in page


# Statement ---------------------------------------------------------------------------------

def _period(name, tokens, tasks=40, **fields):
    return [UsageRecord(provider="anthropic", model="claude-opus-5-5", route="agent", per_request=True,
                        uncached_input_tokens=tokens + 1000 * (i % 5), **{k: f(name, i) for k, f in fields.items()})
            for i in range(tasks)]


TASKS = {"task_id": lambda name, i: f"{name}{i}", "task_success": lambda name, i: True}


def test_the_cover_shows_what_is_no_longer_spent(table):
    before, after = (build_profile(_period(n, tokens, **TASKS), table) for n, tokens in (("b", IN), ("a", IN // 2)))
    page = render_compare_html(compare(before, after))
    assert '<div class="cut"><p>50% less per completed task.</p></div>' in page
    assert "<h2>What one completed task pays for</h2>" in page and "<h3>Before: $1.01</h3>" in page
    assert page.count('class="flame"') == 1 and page.count('class="flame on-paper"') == 2


def test_the_cover_shows_how_much_was_added_when_the_cost_rose(table):
    before, after = (build_profile(_period(n, tokens, **TASKS), table) for n, tokens in (("b", IN), ("a", 2 * IN)))
    page = render_compare_html(compare(before, after))
    assert '<div class="cut">' not in page and re.search(r'<p class="grew">99% more per completed task\.<i style="width:49\.\d+%">', page)


def test_a_change_within_the_noise_is_not_called_less_or_more(table):
    small = IN // 10
    periods = {name: build_profile(_period(name, tokens, **TASKS), table)
               for name, tokens in (("b", small), ("a", small + 300), ("same", small + 10))}

    def cover(before, after):
        return render_compare_html(compare(periods[before], periods[after])).split("<section", 1)[0]
    for before, after, word in (("b", "a", "higher"), ("a", "b", "lower")):
        assert f"1% {word} per completed task, within the noise." in cover(before, after)
    assert "per completed task." not in cover("b", "same") and "within the noise" not in cover("b", "same")


def test_a_cheaper_period_that_completes_less_is_not_called_a_saving(table):
    failing = TASKS | {"task_success": lambda name, i: i >= 30}
    before = build_profile(_period("b", IN, **TASKS), table)
    after = build_profile(_period("a", IN // 10, **failing), table)
    page = render_compare_html(compare(before, after))
    assert "Cheaper, but fewer tasks were completed." in page and " less per completed task." not in page


def test_without_tasks_the_statement_is_about_one_request(table):
    before, after = (build_profile(_period(n, tokens), table) for n, tokens in (("b", IN), ("a", IN // 2)))
    page = render_compare_html(compare(before, after))
    assert "50% less per request." in page and "<h2>What one request pays for</h2>" in page


# Page parts --------------------------------------------------------------------------------

def test_bars_are_drawn_against_the_largest_value():
    html = html_table(["Name", "Spend"], [["a", "$4"], ["b", "$1"], ["c", "$0"]], bars=[4.0, 1.0, 0.0])
    assert re.findall(r"--w:([\d.]+)%", html) == ["100.0", "25.0", "0.0"] and '<th scope="col" class="bar">Spend</th>' in html
    assert "--w" not in html_table(["Name", "Spend"], [["a", "$0"]], bars=[0.0])
    assert "bar" not in html_table(["Name", "Spend"], [["a", "$4"]])


def test_signed_numbers_get_a_real_minus():
    assert minus("-33%") == "\u221233%" and minus("+4%") == "+4%" and minus("-") == "-" and minus("") == ""
    assert '<div class="lead"><dt>Change</dt><dd>\u221233%</dd></div>' in figures([("Change", "-33%"), ("Before", "$2")])


# Folded stacks -----------------------------------------------------------------------------

def test_folded_stacks_list_everything_in_millionths_of_a_dollar(table, make_record):
    records = [make_record(route=f"r;{i}\tx", uncached_input_tokens=IN) for i in range(MAX_ROUTES + 4)]
    lines = folded(_spend(table, *records, make_record(route="agent", uncached_input_tokens=2 * IN, output_tokens=1))).splitlines()
    assert lines[:2] == ["agent;claude-opus-5-5;Input 2000000", "agent;claude-opus-5-5;Output 20"]
    assert len(lines) == 2 + len(records) and "r,0 x;claude-opus-5-5;Input 1000000" in lines    # nothing grouped
    assert folded(_spend(table, make_record(uncached_input_tokens=IN))) == "claude-opus-5-5;Input 1000000\n"
    assert folded({}) == ""


def test_cli_folded(examples, tmp_path, capsys):
    out = tmp_path / "spend.folded"
    assert main(["report", str(examples / "requests.jsonl"), "--folded", "-o", str(out)]) == 0
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines and all(re.fullmatch(r"[^;]+(;[^;]+){1,2} \d+", line) for line in lines)
    with pytest.raises(SystemExit) as exc:
        main(["report", str(examples / "requests.jsonl"), "--folded", "--html"])
    assert exc.value.code == 2
