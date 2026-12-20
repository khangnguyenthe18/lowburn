# Cutting an agent's LLM bill without losing quality: a measured example

A small customer-support agent, run on a fixed 20-case eval in three configurations.
Every API call is logged, priced at list rates, and graded by code. The question is
simple: **what does each change do to cost per completed task, and does quality hold?**

Results: see [RESULTS.md](RESULTS.md) (written after the measured runs).

## The agent

A support agent for an invented outdoor store. It reads a customer email, looks up the
customer and order with tools, applies a ~1,600-word policy handbook, and records one
resolution (refund, replacement, cancel, address change, deny, escalate, or info only)
with the refund amount and a reply. It runs on `claude-opus-5-5` through the Messages API,
with a hand-written tool loop capped at 8 turns.

## The eval

20 emails, each with one correct resolution under the handbook (`src/support_demo/cases.py`
names the handbook rule behind each). A case passes when the order ID, the action and,
where it matters, the refund amount (to the cent) are all right. No LLM judge.
Cost per completed task = all spend, failed tasks included, divided by passed tasks.

## The configurations

| Arm | What it is |
|---|---|
| `baseline` | Three mistakes common in production. **Caching is on but never hits**: the system prompt starts with the current time to the second, so every request writes the cache (at 1.25x the input price) and none reads it. **Tool results are full internal records**, pretty-printed: payment data, warehouse codes, carrier scans, audit logs. **The reply instruction asks for a thorough email.** |
| `free-wins` | Same model and effort, mistakes fixed: a byte-stable system prompt with a cache breakpoint, today's date (day only) moved into the user turn, tool results trimmed to the fields a decision needs, replies capped at 80 words. These should not lower quality; the eval checks. |
| `effort-medium` | `free-wins` at effort `medium` instead of `high`. A tradeoff: kept only if the eval holds. |

Two more arms are defined but not in the default run: `effort-low` and `sonnet-5-5`.

The trimmed tool results carry exactly the same decision facts as the full ones; a test
checks that, so the comparison isolates the bulk.

## Run it

```bash
pip install -e ../cost-profiler -e ".[dev]"
python -m pytest                                   # no API calls
python -m support_demo.run --dry-run               # whole pipeline with a fake client, no spend
```

Measured runs need Claude API credentials: `ant auth login` (or set `ANTHROPIC_API_KEY`).

```bash
python -m support_demo.run --cases 01-boots-refund,09-damaged-arrival   # smoke test, cents
python -m support_demo.run --repeats 2                                  # the experiment
python -m support_demo.compare runs/<run> [runs/<run> ...] -o RESULTS.md
cost-profiler report runs/<run>/calls.jsonl                             # full cost profile
```

**Spend cap.** `--budget` (default $20) is enforced before every call: each call reserves
its worst case (full `max_tokens` of output plus an input estimate at the highest input
rate), and the reservation is replaced by the actual cost. Spend is kept in
`runs/ledger.json`, so the cap covers all runs together; a later run can lower it but not
raise it. Every paid call is logged, including calls in a task the cap cut short. A model
missing from the price table is reserved and charged at the table's highest rate of each kind.
If a response cannot be priced, the call is charged its full reservation. The ledger is written
to a temporary file and then swapped in, so a crash never leaves it half-written; run one paid
run at a time, since two processes would each keep their own count. Dry runs keep a separate
`runs/ledger.dry-run.json` that starts from zero on every dry run.

**Other safeguards.** 120-second request timeout, SDK retries with backoff (3), server-side
refusal fallback (`server-side-fallback-2026-07-01`, `fallbacks: "default"`), an 8-turn limit
per task, and a stop on errors every later call would repeat (bad request, auth).

## On Gemini

The same eval, handbook and tools run on the Gemini Developer API with `--provider gemini`
(default model `gemini-4-hydrogen`, which has a free tier).

```bash
setx GEMINI_API_KEY "<key from Google AI Studio>"    # then open a new terminal
python -m support_demo.run --provider gemini --dry-run
python -m support_demo.run --provider gemini --cases 01-boots-refund,09-damaged-arrival
```

| Arm | What it is |
|---|---|
| `baseline` | The same three mistakes as on Claude. |
| `free-wins` | The same three fixes. Gemini has no cache breakpoint: caching is implicit. |
| `thinking-medium` | `free-wins` at thinking level `medium` instead of `high`. A tradeoff. |

Also defined: `thinking-low`, and `flash` (`gemini-3.8-flash`).

Differences that change the numbers:

- **Caching only applies at 4,096+ tokens.** Gemini 4 and 3 models cache implicitly, from
  the first token, and only prompts at least that long. This agent's static prefix
  (instructions, handbook, tools) is about 1,900 tokens, so most requests cannot be cached
  at all, and the volatile timestamp costs little here. That is a finding, not a bug: on
  Gemini the free wins on this workload are input and output hygiene.
- **No server-side refusal fallback.** Blocked responses (`SAFETY`, `RECITATION`, ...) fail the task.
- **Thinking tokens are output.** `thoughts_token_count` is billed at the output rate and
  counted in the table's output column.
- **Free tier.** Requests on a free-tier key are billed nothing, and Google may use them to
  improve its products; use synthetic data only. The table still shows paid-tier list
  prices, and they count against `--budget`. Per-minute limits are low, so the default is
  one worker and the SDK retries 429s with backoff up to a minute; a run stops when a 429
  persists (usually a daily quota).
- **Price changes.** `gemini-3.8-flash` prices double on 2027-01-01, and Gemini 4 cache writes
  cost 1.25x input from 2027-01-12. Re-check `cost-profiler`'s price table before then.

Safeguards are the same as on Claude: the shared `--budget` ledger, a 120-second timeout,
an 8-turn limit, and a stop on errors every later call would repeat (400, 401, 403, 404).

## Files

| Path | What |
|---|---|
| `src/support_demo/data.py` | Store data and the handbook |
| `src/support_demo/tools.py` | Tool schemas, verbose and lean result rendering |
| `src/support_demo/arms.py` | The configurations and how each builds its requests |
| `src/support_demo/agent.py` | The tool loop and per-call logging |
| `src/support_demo/budget.py` | The spend cap |
| `src/support_demo/cases.py`, `grade.py` | The eval |
| `src/support_demo/run.py`, `compare.py` | Running and summarizing |
| `src/support_demo/gemini_arms.py`, `gemini_agent.py`, `gemini_fake.py` | The same experiment on Gemini |
| `runs/<run>/calls.jsonl` | One line per API call (readable by `cost-profiler`) |
| `runs/<run>/tasks.jsonl` | One graded line per task |
