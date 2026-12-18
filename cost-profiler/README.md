# cost-profiler

Turns LLM usage exports into a cost report: where the money goes (by model, route, customer
and day), cache hit rate, cost per completed task, and savings opportunities ranked by
estimated dollars. A second command compares a baseline period with the period after a change
and says whether it saved money, with a 95% interval. It reads files only: no network calls,
no API keys.

## Install and run

```bash
pip install -e ".[dev]"
cost-profiler report usage.json requests.jsonl -o report.md
cost-profiler report usage.json --json            # machine-readable
cost-profiler report requests.jsonl --html -o report.html   # one self-contained page with charts
cost-profiler report requests.jsonl --reprice claude-opus-5-5=claude-sonnet-5-5   # what-if
cost-profiler compare --before baseline.jsonl --after fixed.jsonl   # savings statement
python -m pytest                                  # tests
```

Try it on the sample data: `cost-profiler report examples/anthropic_usage.json`, or on
`examples/sample_requests.jsonl`, a synthetic 14-day log of an imaginary helpdesk product made by
`python examples/make_sample.py` (deterministic; every row is made up).

## Inputs

The format is detected per file; override with `--format`.

| Format | Where it comes from | Gives you |
|---|---|---|
| `anthropic-usage` | `GET /v1/organizations/analytics/usage` (beta `analytics-usage-cost-2026-08-24`). One page, or a JSON list of pages. | Spend by model, tier, speed, geo. Group by `workspace_id` or `api_key_id` to get routes. |
| `openai-usage` | `GET /v1/organization/usage/completions`. One page or a list of pages. | Tokens by model and project. Needs OpenAI prices via `--pricing`. |
| `requests` | The app's own per-request log: `.jsonl`, a JSON array, or `.csv`. | Everything above, plus routes, customers, **cost per completed task**, and exact long-context pricing. |
| `otel` | OpenTelemetry traces in OTLP JSON (one `{"resourceSpans": ...}` document, or the collector file exporter's JSON Lines), with the GenAI semantic conventions. | Inference spans only (`gen_ai.operation.name` chat, text_completion or generate_content); agent and tool spans are skipped so tokens are not counted twice. Trace id = task, `gen_ai.agent.name` or `service.name` = route, `enduser.id` or `user.id` = customer. |
| `litellm` | LiteLLM proxy spend logs (`GET /spend/logs`, or rows exported one per line). | Tokens from `metadata.usage_object`; LiteLLM's own `spend` is ignored and tokens are re-priced. Response-cache hits are skipped. `end_user` = customer; route and task from `spend_logs_metadata.route` / `.task_id`, else the key alias and `session_id`. |
| `langfuse` | Langfuse observations (`GET /api/public/v2/observations` with `fields=core,basic,model,usage,trace_context`, or the blob-storage export). | `GENERATION` observations; `usage_details` buckets are summed as Langfuse stores them (non-overlapping). Trace = task, trace name = route, `userId` = customer. |

A request-log record needs `model` plus either the provider's raw `usage` object
(Anthropic Messages, OpenAI Chat Completions or Responses, Gemini `usage_metadata` in
snake_case or camelCase) or flat columns
`uncached_input_tokens, cache_read_tokens, cache_write_short_tokens,
cache_write_long_tokens, output_tokens`. Optional fields: `ts`, `provider`, `route`, `task_id`,
`task_success`, `customer` (or `customer_id`, `user`, `user_id`, `end_user`, `tenant`,
`tenant_id`), `batch`, `speed`, `inference_geo`, `requests`.

OpenTelemetry token counts follow the conventions: `gen_ai.usage.input_tokens` includes cached
tokens, so cache reads and writes are subtracted from it. An instrumentation that reports input
excluding the cache (as Anthropic's raw `input_tokens` does) will show too little uncached input.

```json
{"ts": "2026-12-01T09:00:00Z", "model": "claude-opus-5-5", "route": "support-agent",
 "task_id": "t-001", "task_success": true, "usage": {"input_tokens": 1820, "cache_read_input_tokens": 16000, "output_tokens": 640}}
```

Do not mix an org-level export and request logs covering the same traffic: the totals
would double count it (the report warns when inputs are mixed).

## Prices

`src/cost_profiler/data/pricing.json` holds Claude API and Gemini Developer API (paid tier,
Standard) list prices with the date they were checked and the source. A model whose price has
an announced change carries `valid_until`; records dated after it are flagged in the report.
A model with a caching minimum (`min_cache_tokens`, set for Gemini) gets a caching estimate over
only the per-request records at or over it; when none are, the report says caching cannot apply. A model with no entry is reported as **not priced**: it is
never guessed. Add or correct prices with `--pricing my_prices.json`, which has the same
schema and is merged on top of the bundled table.

Modeled: cache writes (5m/1h), cache reads, batch discount, fast mode, US-only
inference multiplier, web search, the Claude Haiku 5.5 over-100K-token rate and the Gemini
3.1 Pro over-200K-token rate (per-request logs only), and Gemini thinking tokens as output.
Not modeled: negotiated discounts, credits, Priority Tier commitments, Bedrock and Vertex
pricing, the Gemini free tier, explicit-cache storage per hour, audio input, and grounding.

## How the estimates work

Opportunities are what-ifs and ceilings, not promises. Each row says its basis:

- **Cache hit rate:** savings if the hit rate reached `--target-cache-hit` (default 0.7).
- **Unread cache writes:** the write premium paid above the plain input price.
- **Batch:** 50% of a route's standard-tier spend, listed only per route, because only traffic nobody waits on qualifies.
- **Output-heavy:** value of 10% fewer output tokens.
- **Failed tasks:** spend on tasks that did not complete.
- **Repeat calls:** spend on calls that re-sent a prompt of exactly the same size, on the same
  model, in the same task, within 120 seconds: usually a retry after an unparseable reply or a
  client timeout. A ceiling, since some may be deliberate sampling.
- **Long loops:** per route with 10+ tasks, the tasks that made 3x the route's median calls
  (and at least 10); their spend above the median task. Needs an eval: a step cap can cut tasks
  that needed the steps.
- **Reprice (`--reprice FROM=TO`):** the same token counts priced on another model. A what-if
  only: another model tokenizes, reasons and answers differently.
- **Model mix:** flagged only; it needs an eval before any number means anything.

The report also lists **spend by customer** (top 10, and the share of the costliest 10% of
customers when there are 10 or more) and **unusual days**: with a week or more of dated records,
days over 3 robust deviations (MAD) above the median day and at least 1.5x it, with the route and
model that spent most that day.

Free wins are listed before tradeoffs. Confirm every change from usage data afterwards.

## Savings statement (`compare`)

`compare` profiles a baseline period and an after period with the same price table and reports
the change in **cost per completed task** (or cost per request when either period has no task
outcomes), with a 95% interval from the delta method on the ratio of spend to successes. The
two periods are treated as independent samples, which is right for two stretches of live
traffic and errs wide. The verdict is *saved* only when the whole interval is below zero, and
never when task success fell by more than the noise (a two-proportion interval on the success
rate); a smaller fall is reported as "lower, within noise". It also lists the
change per route present in both periods and the model mix. Aggregated exports give a point
estimate without an interval; the statement says so.

## HTML report

`--html` writes one page with inline CSS and SVG: no scripts, no requests to other hosts, every
name from the input escaped. Each chart (cost components, spend per day with unusual days
marked, spend by model, route and customer) has a table with the same numbers, and each bar shows
its exact value on hover. It prints to PDF cleanly.
