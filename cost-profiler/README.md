# cost-profiler

Turns LLM usage exports into a cost report: where the money goes, cache hit rate,
cost per completed task, and savings opportunities ranked by estimated dollars.
It reads files only: no network calls, no API keys.

## Install and run

```bash
pip install -e ".[dev]"
cost-profiler report usage.json requests.jsonl -o report.md
cost-profiler report usage.json --json            # machine-readable
python -m pytest                                  # tests
```

Try it on the sample data: `cost-profiler report examples/anthropic_usage.json`.

## Inputs

The format is detected per file; override with `--format`.

| Format | Where it comes from | Gives you |
|---|---|---|
| `anthropic-usage` | `GET /v1/organizations/analytics/usage` (beta `analytics-usage-cost-2026-08-24`). One page, or a JSON list of pages. | Spend by model, tier, speed, geo. Group by `workspace_id` or `api_key_id` to get routes. |
| `openai-usage` | `GET /v1/organization/usage/completions`. One page or a list of pages. | Tokens by model and project. Needs OpenAI prices via `--pricing`. |
| `requests` | The app's own per-request log: `.jsonl`, a JSON array, or `.csv`. | Everything above, plus routes, **cost per completed task**, and exact long-context pricing. |

A request-log record needs `model` plus either the provider's raw `usage` object
(Anthropic Messages, OpenAI Chat Completions or Responses, Gemini `usage_metadata` in
snake_case or camelCase) or flat columns
`uncached_input_tokens, cache_read_tokens, cache_write_short_tokens,
cache_write_long_tokens, output_tokens`. Optional fields: `ts`, `provider`, `route`, `task_id`,
`task_success`, `batch`, `speed`, `inference_geo`, `requests`.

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
- **Model mix:** flagged only; it needs an eval before any number means anything.

Free wins are listed before tradeoffs. Confirm every change from usage data afterwards.
