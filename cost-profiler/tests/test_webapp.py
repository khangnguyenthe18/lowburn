"""What the site's in-browser profiler calls: the command line's results, read once, in both formats."""

import json

import pytest

from cost_profiler.analyze import build_profile
from cost_profiler.cli import main
from cost_profiler.webapp import run, telling_labels


def _log(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    return str(path)


def _row(tokens=1000, **fields):
    return {"model": "claude-opus-5-5", "uncached_input_tokens": tokens, **fields}


def test_report_matches_the_command_line(tmp_path):
    log = _log(tmp_path / "log.jsonl", [_row(route="a"), _row(route="b", tokens=5000)])
    result = run(["report", log, "--title", "Mine"])
    for name, flags in (("html", ["--html"]), ("markdown", [])):
        out = tmp_path / name
        assert main(["report", log, "--title", "Mine", *flags, "-o", str(out)]) == 0
        assert out.read_text(encoding="utf-8").strip() == result[name].strip()


def test_compare_returns_a_statement(tmp_path):
    before = _log(tmp_path / "before.jsonl", [_row(tokens=2000 + i) for i in range(30)])
    after = _log(tmp_path / "after.jsonl", [_row(tokens=1000 + i) for i in range(30)])
    result = run(["compare", "--before", before, "--after", after])
    assert "<h1>Savings statement</h1>" in result["html"] and result["markdown"].startswith("# Savings statement")


def test_bad_input_is_returned_not_raised(tmp_path):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    result = run(["report", str(empty)])
    assert set(result) == {"error"} and result["error"]


def test_labels_that_split_the_spend_get_a_breakdown(tmp_path):
    rows = [_row(team="search" if i % 2 else "chat", labels={"only": "one", "trace": f"t{i}"}) for i in range(20)]
    page = run(["report", _log(tmp_path / "log.jsonl", rows)])["html"]
    assert "<h2>Spend by team</h2>" in page and "Spend by only" not in page and "Spend by trace" not in page
    # Asking for a label is still possible, and then only that one is shown.
    page = run(["report", _log(tmp_path / "log.jsonl", rows), "--group-by", "only"])["html"]
    assert "<h2>Spend by only</h2>" in page and "Spend by team" not in page


@pytest.mark.parametrize("labelled,expected", [(6, ["env"]), (2, [])])
def test_a_label_on_little_of_the_spend_is_left_out(table, make_record, labelled, expected):
    records = [make_record(output_tokens=1000, labels={"env": f"e{i % 2}"} if i < labelled else {}) for i in range(10)]
    assert telling_labels(build_profile(records, table)) == expected
