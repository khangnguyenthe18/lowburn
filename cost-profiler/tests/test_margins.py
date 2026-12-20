import csv
import json
from datetime import UTC, datetime, timedelta

import pytest

from cost_profiler.analyze import build_profile
from cost_profiler.cli import main
from cost_profiler.csv_export import write_csvs
from cost_profiler.findings import find_opportunities
from cost_profiler.html_report import render_html
from cost_profiler.margins import customer_margins, customers_text, load_revenue
from cost_profiler.models import InputError
from cost_profiler.report import render_json, render_markdown

T0 = datetime(2026, 12, 1, tzinfo=UTC)
PER_DOLLAR = 50_000  # claude-opus-5-5 output: 50K tokens = $1


def _usage(make_record, spend: dict[str, float], days: int = 10):
    """Each customer's spend spread over `days` days, one request a day."""
    rows = []
    for customer, dollars in spend.items():
        for day in range(days):
            rows.append(make_record(customer=customer, output_tokens=int(dollars / days * PER_DOLLAR),
                                    start=T0 + timedelta(days=day), end=T0 + timedelta(days=day)))
    return rows


def _revenue(tmp_path, body: str):
    path = tmp_path / "revenue.csv"
    path.write_text(body, encoding="utf-8")
    return path


def test_load_revenue_accepts_common_headers_and_money_formats(tmp_path):
    path = _revenue(tmp_path, "\ufeffAccount_ID,MRR\nacme,\"$1,200.50\"\nbeta,49\nacme,10\n,99\n")
    assert load_revenue(path) == {"acme": 1210.5, "beta": 49.0}


@pytest.mark.parametrize("body, message", [
    ("name,amount\nacme,5\n", "customer column"),
    ("customer,notes\nacme,5\n", "monthly revenue column"),
    ("customer,revenue\nacme,lots\n", "line 2"),
    ("customer,revenue\nacme,-5\n", "negative"),
    ("customer,revenue\n", "no customer rows"),
    ("", "empty"),
])
def test_bad_revenue_files_are_input_errors(tmp_path, body, message):
    with pytest.raises(InputError, match=message):
        load_revenue(_revenue(tmp_path, body))


def test_margins_rank_by_cost_share_and_split_unpaid(table, make_record):
    profile = build_profile(_usage(make_record, {"big": 6.0, "small": 4.5, "free": 1.5}), table)
    factor = profile.monthly_factor
    summary = customer_margins(profile, {"big": 100.0, "small": 10.0, "gone": 5.0}, max_cost_share=0.3)
    assert [r.customer for r in summary.rows] == ["small", "big"]
    small, big = summary.rows
    # 10 daily requests span 9 days: 30-day factor 30/9; small costs $15 on $10, big $20 on $100
    assert factor == pytest.approx(30 / 9)
    assert small.monthly_cost == pytest.approx(15.0) and small.cost_share == pytest.approx(1.5)
    assert big.cost_share == pytest.approx(0.2)
    assert [r.customer for r in summary.over_threshold] == ["small"]
    assert [r.customer for r in summary.negative] == ["small"]
    assert [r.customer for r in summary.unpaid] == ["free"]
    assert summary.unpaid_cost == pytest.approx(1.5 * factor)
    assert summary.revenue_total == 110.0
    assert "1 customer in the revenue file had no LLM usage" in summary.notes[0]


def test_margins_need_customer_ids(table, make_record):
    assert customer_margins(build_profile([make_record(output_tokens=10)], table), {"a": 1.0}) is None


def test_customers_text_plural():
    assert customers_text(1) == "1 customer" and customers_text(0) == "0 customers"
    assert customers_text(1200) == "1,200 customers"


def test_reports_show_the_margin_section(table, make_record):
    profile = build_profile(_usage(make_record, {"big": 6.0, "small": 4.5, "free": 1.5}), table)
    summary = customer_margins(profile, {"big": 100.0, "small": 10.0})
    findings = find_opportunities(profile)
    markdown = render_markdown(profile, findings, margins=summary)
    assert "## Customer margin" in markdown
    assert "**No revenue (none on file, or $0):** 1 customer cost" in markdown
    assert "| small |" in markdown and "| free |" in markdown
    assert "## Customer margin" not in render_markdown(profile, findings)
    data = json.loads(render_json(profile, findings, summary))["customer_margins"]
    assert data["negative"] == 1 and len(data["customers"]) == 3
    assert json.loads(render_json(profile, findings))["customer_margins"] is None
    html = render_html(profile, findings, "t", margins=summary)
    assert "<h2>Customer margin</h2>" in html and "No revenue (none on file, or $0)" in html


def test_write_csvs(tmp_path, table, make_record):
    profile = build_profile(_usage(make_record, {"Đà Nẵng shop": 9.0, "small": 3.0}), table)
    summary = customer_margins(profile, {"small": 10.0})
    written = write_csvs(tmp_path / "out", profile, find_opportunities(profile), summary)
    assert [p.name for p in written] == ["breakdown.csv", "daily.csv", "opportunities.csv", "customers.csv"]
    raw = (tmp_path / "out" / "breakdown.csv").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")  # BOM so Excel reads UTF-8
    with (tmp_path / "out" / "breakdown.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["dimension"] == "total"
    assert {r["name"] for r in rows if r["dimension"] == "customer"} == {"Đà Nẵng shop", "small"}
    total = float(rows[0]["spend_usd"])
    assert total == pytest.approx(12.0, rel=0.01)
    with (tmp_path / "out" / "daily.csv").open(encoding="utf-8-sig", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 10
    with (tmp_path / "out" / "customers.csv").open(encoding="utf-8-sig", newline="") as handle:
        customers = list(csv.DictReader(handle))
    assert customers[0]["customer"] == "small" and customers[1]["monthly_revenue_usd"] == ""
    assert len(write_csvs(tmp_path / "plain", profile, [])) == 3


def test_cli_revenue_and_csv(tmp_path, examples, capsys):
    out = tmp_path / "csv"
    assert main(["report", str(examples / "sample_requests.jsonl"), "--revenue",
                 str(examples / "sample_revenue.csv"), "--csv-dir", str(out)]) == 0
    text = capsys.readouterr().out
    assert "## Customer margin" in text and "**No revenue (none on file, or $0):** 6 customers" in text
    assert (out / "customers.csv").exists()
    assert main(["report", str(examples / "sample_requests.jsonl"), "--revenue",
                 str(examples / "sample_revenue.csv"), "--max-cost-share", "0"]) == 2


def test_cli_revenue_without_customer_ids_fails(tmp_path, capsys):
    log = tmp_path / "calls.jsonl"
    log.write_text(json.dumps({"ts": "2026-12-01T00:00:00Z", "model": "claude-opus-5-5", "output_tokens": 10}) + "\n")
    revenue = _revenue(tmp_path, "customer,revenue\nacme,5\n")
    assert main(["report", str(log), "--revenue", str(revenue)]) == 2
    assert "needs customer ids" in capsys.readouterr().err
