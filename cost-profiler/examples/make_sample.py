"""Write a synthetic request log for demos: examples/sample_requests.jsonl.

Every row is made up, from a fixed seed, so the output is the same on every run. It describes
an imaginary helpdesk product with three LLM routes over 14 days:

  support-agent   multi-turn agent on claude-opus-5-5; a 7,000-token static prefix that only
                  some tasks cache; a few calls re-sent after a parse failure; a few tasks that
                  loop far longer than usual; on 2026-12-02 four tasks loop 40 times on a
                  failing tool
  ticket-triage   one short classification call per ticket, also on claude-opus-5-5
  nightly-digest  one long summary per account at 02:00 UTC on claude-sonnet-5-5

Usage:
  python examples/make_sample.py                         # writes examples/sample_requests.jsonl
  python examples/make_sample.py --site ../site/sample-report.html   # also renders the page
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

SEED = 7
START = datetime(2026, 11, 23, tzinfo=UTC)   # a Monday
DAYS = 14
INCIDENT_DAY = datetime(2026, 12, 2, tzinfo=UTC)
ACCOUNTS = [f"acct-{n:02d}" for n in range(1, 31)]
WEIGHTS = [1 / (rank ** 1.1) for rank in range(1, len(ACCOUNTS) + 1)]   # a few big accounts
OPUS, SONNET = "claude-opus-5-5", "claude-sonnet-5-5"
PREFIX = 7_000          # system prompt and tool definitions
TURN_GROWTH = 900       # each turn adds the last reply and tool results
NOTICE = ("Synthetic data. This report was generated from a made-up request log "
          "(cost-profiler/examples/make_sample.py) to show the report format. No client data is in it, "
          "and none of its numbers are measured results.")


def _row(at: datetime, model: str, route: str, customer: str, uncached: int, output: int,
         cache_read: int = 0, cache_write: int = 0, task_id: str | None = None,
         success: bool | None = None) -> dict:
    row = {"ts": at.strftime("%Y-%m-%dT%H:%M:%SZ"), "model": model, "route": route, "customer": customer}
    if task_id:
        row["task_id"] = task_id
    if success is not None:
        row["task_success"] = success
    row["usage"] = {"input_tokens": uncached, "cache_creation_input_tokens": cache_write,
                    "cache_read_input_tokens": cache_read, "output_tokens": output}
    return row


def _support_task(rng: random.Random, at: datetime, task_id: str, customer: str,
                  turns: int, looping: bool) -> list[dict]:
    cached = rng.random() < 0.2
    rows = []
    for turn in range(turns):
        context = TURN_GROWTH * turn + rng.randint(200, 600)
        if cached:
            write, read = (PREFIX, 0) if turn == 0 else (0, PREFIX)
        else:
            write, read = 0, 0
        uncached = context + (PREFIX if not cached else 0)
        output = rng.randint(250, 700)
        rows.append(_row(at, OPUS, "support-agent", customer, uncached, output, read, write, task_id))
        if not looping and rng.random() < 0.05:   # unparseable reply: the same prompt sent again
            at += timedelta(seconds=rng.randint(3, 20))
            rows.append(_row(at, OPUS, "support-agent", customer, uncached, rng.randint(250, 700),
                             read, 0, task_id))
        at += timedelta(seconds=rng.randint(4, 40))
    success = rng.random() < (0.3 if looping else 0.93)
    rows[-1]["task_success"] = success
    return rows


def _support_day(rng: random.Random, day: datetime, counter: list[int]) -> list[dict]:
    weekend = day.weekday() >= 5
    tasks = rng.randint(10, 14) if weekend else rng.randint(20, 26)
    rows = []
    for _ in range(tasks):
        counter[0] += 1
        at = day + timedelta(hours=rng.uniform(7, 21))
        customer = rng.choices(ACCOUNTS, WEIGHTS)[0]
        looping = rng.random() < 0.03
        turns = rng.randint(18, 26) if looping else rng.choice([2, 3, 3, 4, 4, 4, 5, 5, 6])
        rows += _support_task(rng, at, f"T{counter[0]:05d}", customer, turns, looping)
    if day == INCIDENT_DAY:   # a tool kept failing and four tasks retried it for 40 turns
        for _ in range(4):
            counter[0] += 1
            at = day + timedelta(hours=rng.uniform(13, 15))
            rows += _support_task(rng, at, f"T{counter[0]:05d}", rng.choices(ACCOUNTS, WEIGHTS)[0], 40, True)
    return rows


def _triage_day(rng: random.Random, day: datetime) -> list[dict]:
    tickets = rng.randint(30, 40) if day.weekday() >= 5 else rng.randint(70, 90)
    return [_row(day + timedelta(hours=rng.uniform(6, 22)), OPUS, "ticket-triage",
                 rng.choices(ACCOUNTS, WEIGHTS)[0], rng.randint(1_400, 2_200), rng.randint(20, 60))
            for _ in range(tickets)]


def _digest_day(rng: random.Random, day: datetime) -> list[dict]:
    return [_row(day + timedelta(hours=2, minutes=index), SONNET, "nightly-digest", account,
                 rng.randint(9_000, 15_000), rng.randint(700, 1_100))
            for index, account in enumerate(ACCOUNTS)]


def generate(seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    counter = [0]
    rows: list[dict] = []
    for offset in range(DAYS):
        day = START + timedelta(days=offset)
        rows += _support_day(rng, day, counter) + _triage_day(rng, day) + _digest_day(rng, day)
    return sorted(rows, key=lambda row: row["ts"])


def render_site_page(log: Path, page: Path) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from cost_profiler.adapters import load_file
    from cost_profiler.analyze import build_profile
    from cost_profiler.findings import Assumptions, find_opportunities
    from cost_profiler.html_report import render_html
    from cost_profiler.pricing import load_price_table

    profile = build_profile(load_file(log), load_price_table(None))
    findings = find_opportunities(profile, Assumptions(reprice={OPUS: SONNET}))
    page.write_text(render_html(profile, findings, title="Sample report: a helpdesk product's LLM spend",
                                notice=NOTICE, home=("./", "Lowburn"), web_fonts=True,
                                description=("A sample LLM cost report on synthetic data: spend by model, route, "
                                             "customer and day, cost per completed task, and ranked savings."),
                                canonical="https://khangnguyenthe18.github.io/lowburn/sample-report.html"),
                    encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-o", "--output", type=Path, default=Path(__file__).with_name("sample_requests.jsonl"))
    parser.add_argument("--site", type=Path, help="also render the HTML report to this path")
    args = parser.parse_args()
    rows = generate()
    args.output.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows), encoding="utf-8")
    print(f"wrote {len(rows):,} rows to {args.output}", file=sys.stderr)
    if args.site:
        render_site_page(args.output, args.site)
        print(f"wrote {args.site}", file=sys.stderr)


if __name__ == "__main__":
    main()
