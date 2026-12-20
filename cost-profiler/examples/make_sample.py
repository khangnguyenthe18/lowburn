"""Write a synthetic request log for demos: examples/sample_requests.jsonl.

Every row is made up, from a fixed seed, so the output is the same on every run. It describes
an imaginary helpdesk product with five LLM routes over 14 days:

  support-agent   multi-turn agent on claude-opus-5-5; a 7,000-token static prefix that only
                  some tasks cache; a few calls re-sent after a parse failure; a few tasks that
                  loop far longer than usual; on 2026-12-02 four tasks loop 40 times on a
                  failing tool
  ticket-triage   one short classification call per ticket, also on claude-opus-5-5; about 30% of
                  tickets are recurring monitoring alerts whose text is identical
  nightly-digest  one long summary per account at 02:00 UTC on claude-sonnet-5-5; its prompt opens
                  with the time it was generated, in front of 8,000 tokens of fixed instructions
  doc-qa          questions about uploaded contracts on gpt-6.2-sol (OpenAI Responses usage), launched
                  on the first day and growing; prompts of 40K-330K tokens, about one in ten over the
                  272K long-context threshold; most output is reasoning, and about one first answer
                  in eight runs out of output tokens while still reasoning (status incomplete) and is
                  asked again. Each document session is a task, and its outcome is the user's thumbs
                  up or down on the last answer
  account-chat    the in-app assistant customers chat with, still on claude-haiku-4-5; a 6,000-token
                  prompt cached with the default 5-minute duration, and people who stop to read or
                  check something, so about a third of turns come 5 to 40 minutes after the last and
                  write the whole conversation to the cache again

Every row carries a `team` label (support, reporting, legal) for the spend-by-team breakdown, and a
request id (msg_... for Claude, resp_... for OpenAI) as the provider would return it.

Rows of the last two routes carry a prompt fingerprint (`prompt_fp`), as an app that does not
log prompt text would: block hashes of the synthetic prompt, never the text.

Usage:
  python examples/make_sample.py                         # writes sample_requests.jsonl and sample_revenue.csv
  python examples/make_sample.py --site ../site/sample-report.html   # also renders the page
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cost_profiler.prompts import fingerprint_field  # noqa: E402

SEED = 7
START = datetime(2026, 11, 23, tzinfo=UTC)   # a Monday
DAYS = 14
INCIDENT_DAY = datetime(2026, 12, 2, tzinfo=UTC)
ACCOUNTS = [f"acct-{n:02d}" for n in range(1, 31)]
WEIGHTS = [1 / (rank ** 1.1) for rank in range(1, len(ACCOUNTS) + 1)]   # a few big accounts
OPUS, SONNET, SOL, HAIKU = "claude-opus-5-5", "claude-sonnet-5-5", "gpt-6.2-sol", "claude-haiku-4-5"
TEAMS = {"support-agent": "support", "ticket-triage": "support", "nightly-digest": "reporting", "doc-qa": "legal",
         "account-chat": "support"}
CHAT_PROMPT = 6_000     # assistant instructions and help-center excerpts
DOC_MAX_OUTPUT = 4_000     # max_output_tokens on doc-qa
DOC_TRUNCATED_SHARE = 0.12
PREFIX = 7_000          # system prompt and tool definitions
TURN_GROWTH = 900       # each turn adds the last reply and tool results
DIGEST_STATIC_TOKENS = 8_000
TRIAGE_STATIC_TOKENS = 1_200
ALERTS = ["Disk usage above 90% on db-primary", "Nightly backup job failed with exit code 2",
          "TLS certificate for api expires in 7 days", "Login failures rising for SSO users",
          "Webhook deliveries timing out"]
ALERT_SHARE = 0.3
WORDS = ("account invoice refund order shipping plan seat usage export report error login "
         "webhook policy customer ticket summary update billing renewal").split()
NOTICE = ("Synthetic data. This report was generated from a made-up request log "
          "(cost-profiler/examples/make_sample.py) to show the report format. No client data is in it, "
          "and none of its numbers are measured results.")


def _text(seed: str, tokens: int) -> str:
    """Made-up words, about 4 bytes per token, the same for the same seed."""
    rng = random.Random(seed)
    words, size = [], 0
    while size < tokens * 4:
        word = rng.choice(WORDS)
        words.append(word)
        size += len(word) + 1
    return " ".join(words)


DIGEST_STATIC = _text("digest-instructions", DIGEST_STATIC_TOKENS)
TRIAGE_STATIC = _text("triage-instructions", TRIAGE_STATIC_TOKENS)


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


def _triage_day(rng: random.Random, day: datetime, prompt_rng: random.Random) -> list[dict]:
    tickets = rng.randint(30, 40) if day.weekday() >= 5 else rng.randint(70, 90)
    rows = []
    for index in range(tickets):
        row = _row(day + timedelta(hours=rng.uniform(6, 22)), OPUS, "ticket-triage",
                   rng.choices(ACCOUNTS, WEIGHTS)[0], rng.randint(1_400, 2_200), rng.randint(20, 60))
        if prompt_rng.random() < ALERT_SHARE:   # a recurring alert: the same prompt every time
            alert = prompt_rng.randrange(len(ALERTS))
            ticket = ALERTS[alert]
            row["usage"]["input_tokens"] = TRIAGE_STATIC_TOKENS + 12 + alert
        else:
            ticket = _text(f"ticket-{day:%m%d}-{index}", row["usage"]["input_tokens"] - TRIAGE_STATIC_TOKENS)
        row["prompt_fp"] = fingerprint_field(f"{TRIAGE_STATIC}\nTicket: {ticket}")
        rows.append(row)
    return rows


def _digest_day(rng: random.Random, day: datetime) -> list[dict]:
    rows = []
    for index, account in enumerate(ACCOUNTS):
        at = day + timedelta(hours=2, minutes=index)
        row = _row(at, SONNET, "nightly-digest", account, rng.randint(9_000, 15_000), rng.randint(700, 1_100))
        data = _text(f"{account}-{day:%m%d}", row["usage"]["input_tokens"] - DIGEST_STATIC_TOKENS)
        row["prompt_fp"] = fingerprint_field(f"Report generated {at:%Y-%m-%d %H:%M} UTC\n{DIGEST_STATIC}\n{data}")
        rows.append(row)
    return rows


def _openai_row(at: datetime, customer: str, total_in: int, cached: int, written: int,
                reasoning: int, answer: int) -> dict:
    """A Responses API usage object: input_tokens includes cache reads and writes."""
    return {"ts": at.strftime("%Y-%m-%dT%H:%M:%SZ"), "model": SOL, "route": "doc-qa", "customer": customer,
            "usage": {"input_tokens": total_in,
                      "input_tokens_details": {"cached_tokens": cached, "cache_write_tokens": written},
                      "output_tokens": reasoning + answer,
                      "output_tokens_details": {"reasoning_tokens": reasoning}}}


def _doc_qa_day(rng: random.Random, day: datetime, offset: int) -> list[dict]:
    """A new feature ramping up: 3 questions on the first day, one more each day after."""
    rows, questions = [], 3 + offset
    while questions > 0:
        session = f"Q{offset:02d}{questions:02d}"
        at = day + timedelta(hours=rng.uniform(8, 20))
        customer = rng.choices(ACCOUNTS, WEIGHTS)[0]
        size = rng.random()
        document = (rng.randint(275_000, 330_000) if size < 0.1 else rng.randint(180_000, 270_000)
                    if size < 0.3 else rng.randint(40_000, 180_000))
        history = 0
        for turn in range(min(questions, rng.choice([1, 2, 2, 3]))):
            question = rng.randint(300, 900)
            total_in = document + history + question
            cached, written = (0, document) if turn == 0 else (document, 0)
            if turn == 0 and rng.random() < DOC_TRUNCATED_SHARE:   # ran out while reasoning; asked again
                rows.append(_openai_row(at, customer, total_in, 0, document, DOC_MAX_OUTPUT, 0))
                rows[-1].update(task_id=session, status="incomplete",
                                incomplete_details={"reason": "max_output_tokens"})
                at += timedelta(seconds=rng.randint(20, 60))
                cached, written = document, 0
            reasoning, answer = rng.randint(1_800, 3_400), rng.randint(250, 600)
            rows.append(_openai_row(at, customer, total_in, cached, written, reasoning, answer))
            rows[-1]["task_id"] = session
            history += question + answer
            at += timedelta(seconds=rng.randint(60, 600))
            questions -= 1
        rows[-1]["task_success"] = rng.random() < 0.9
    return rows


def _chat_pause(rng: random.Random) -> timedelta:
    """Time until the customer's next message: usually a minute or two, often a longer stop."""
    draw = rng.random()
    if draw < 0.6:
        return timedelta(seconds=rng.randint(20, 240))
    if draw < 0.93:
        return timedelta(minutes=rng.uniform(5.5, 40))
    return timedelta(hours=rng.uniform(1.5, 5))


def _chat_day(rng: random.Random, day: datetime, counter: list[int]) -> list[dict]:
    chats = rng.randint(12, 18) if day.weekday() >= 5 else rng.randint(30, 40)
    rows = []
    for _ in range(chats):
        counter[0] += 1
        task_id, customer = f"C{counter[0]:05d}", rng.choices(ACCOUNTS, WEIGHTS)[0]
        at = day + timedelta(hours=rng.uniform(8, 21))
        cached, last_at = 0, None
        for _turn in range(rng.randint(3, 9)):
            message, answer = rng.randint(40, 220), rng.randint(150, 400)
            prompt = (CHAT_PROMPT if not cached else cached) + message
            fresh = last_at is not None and at - last_at <= timedelta(minutes=5)
            read = cached if fresh else 0
            if at < day + timedelta(days=1):   # a chat still open at midnight stops there
                rows.append(_row(at, HAIKU, "account-chat", customer, 20, answer, read, prompt - read - 20, task_id))
            cached, last_at = prompt + answer, at
            at += _chat_pause(rng)
        rows[-1]["task_success"] = rng.random() < 0.85
    return rows


def revenue_rows() -> list[tuple[str, int]]:
    """Made-up monthly plans: one enterprise account, a few teams, many small plans, and six
    free accounts that have no revenue row at all."""
    plans = {1: 999, 2: 199, 3: 49}
    plans.update({n: 199 for n in range(4, 11)})
    plans.update({n: 49 for n in range(11, 25)})
    return [(f"acct-{n:02d}", price) for n, price in sorted(plans.items())]


def generate(seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    prompt_rng = random.Random(seed + 1)   # separate, so prompts do not shift the other numbers
    doc_rng = random.Random(seed + 2)      # likewise for the doc-qa route
    chat_rng = random.Random(seed + 3)     # and for account-chat
    counter, chats = [0], [0]
    rows: list[dict] = []
    for offset in range(DAYS):
        day = START + timedelta(days=offset)
        rows += _support_day(rng, day, counter) + _triage_day(rng, day, prompt_rng) + _digest_day(rng, day)
        rows += _doc_qa_day(doc_rng, day, offset) + _chat_day(chat_rng, day, chats)
    for row in rows:
        row["labels"] = {"team": TEAMS[row["route"]]}
    rows.sort(key=lambda row: row["ts"])
    for number, row in enumerate(rows, start=1):
        row["request_id"] = f"{'resp' if row['model'] == SOL else 'msg'}_{number:06d}"
    return rows


def render_site_page(log: Path, page: Path) -> None:
    from cost_profiler.adapters import load_file
    from cost_profiler.analyze import build_profile, by_label
    from cost_profiler.findings import Assumptions, find_opportunities
    from cost_profiler.html_report import render_html
    from cost_profiler.margins import customer_margins, load_revenue
    from cost_profiler.pricing import load_price_table

    profile = build_profile(load_file(log), load_price_table(None))
    findings = find_opportunities(profile, Assumptions(reprice={OPUS: SONNET}))
    margins = customer_margins(profile, load_revenue(log.with_name("sample_revenue.csv")))
    html = render_html(profile, findings, title="Sample report: a helpdesk product's LLM spend",
                                notice=NOTICE, home=("./", "Lowburn"), web_fonts=True,
                                description=("A sample LLM cost report on synthetic data: spend by model, route, "
                                             "customer and day, cost per completed task, and ranked savings."),
                                canonical="https://khangnguyenthe18.github.io/lowburn/sample-report.html",
                                margins=margins, groups={"team": by_label(profile, "team")})
    page.write_text(html.replace("<title>", SITE_ICON + "<title>", 1), encoding="utf-8")


SITE_ICON = '<link rel="icon" href="favicon.svg" type="image/svg+xml">'  # the site's icon, on the site's copy only


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-o", "--output", type=Path, default=Path(__file__).with_name("sample_requests.jsonl"))
    parser.add_argument("--site", type=Path, help="also render the HTML report to this path")
    args = parser.parse_args()
    rows = generate()
    args.output.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows), encoding="utf-8")
    print(f"wrote {len(rows):,} rows to {args.output}", file=sys.stderr)
    revenue = args.output.with_name("sample_revenue.csv")
    revenue.write_text("customer,monthly_revenue_usd\n" + "".join(f"{c},{v}\n" for c, v in revenue_rows()),
                       encoding="utf-8")
    print(f"wrote {revenue}", file=sys.stderr)
    if args.site:
        render_site_page(args.output, args.site)
        print(f"wrote {args.site}", file=sys.stderr)


if __name__ == "__main__":
    main()
