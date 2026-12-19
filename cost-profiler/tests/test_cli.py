import json

from cost_profiler.cli import main


def test_markdown_report_from_examples(examples, tmp_path, capsys):
    out = tmp_path / "report.md"
    code = main(["report", str(examples / "anthropic_usage.json"), str(examples / "requests.jsonl"),
                 "-o", str(out)])
    assert code == 0
    text = out.read_text(encoding="utf-8")
    for heading in ("## Summary", "## Spend by model", "## Cost per task", "## Opportunities", "## Notes"):
        assert heading in text
    assert "| gpt-5.1 |" in text and "Not priced" not in text  # OpenAI rows are priced
    assert "30-day projection:** $" in text


def test_json_report_parses(examples, capsys):
    assert main(["report", str(examples / "anthropic_usage.json"), "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["total"]["spend_usd"] > 0
    assert doc["opportunities"]
    assert doc["period"]["days"] == 2


def test_missing_file_exits_2(tmp_path, capsys):
    assert main(["report", str(tmp_path / "missing.json")]) == 2
    assert "cannot read" in capsys.readouterr().err


def test_invalid_target_cache_hit_exits_2(examples, capsys):
    assert main(["report", str(examples / "requests.jsonl"), "--target-cache-hit", "1.5"]) == 2


def test_file_with_no_rows_exits_2(tmp_path, capsys):
    path = tmp_path / "empty.json"
    path.write_text('{"data": [], "has_more": false}', encoding="utf-8")
    assert main(["report", str(path), "--format", "anthropic-usage"]) == 2
    assert "no usage rows" in capsys.readouterr().err
