# cost-profiler

Turns LLM usage exports into a cost report: where the money goes (by model, route, customer,
label and day), cache hit rate, cost per completed task (overall and per route), request sizes, LLM cost against each
customer's revenue, and savings opportunities ranked by estimated dollars. `compare` says
whether a change saved money, with a 95% interval; `baseline` and `check` lock a reference
period and then watch later periods against budgets and that baseline, exiting non-zero for
cron or CI. It reads files and needs no API keys. Nothing leaves the machine, except the alerts
that `check --notify` posts to the address you give it.

To try it without installing anything, open
[the profiler page](https://khangnguyenthe18.github.io/lowburn/profile.html): it runs this same
package inside the browser tab, so the log is not uploaded.

## Install and run

```bash
pip install -e ".[dev]"
cost-profiler report usage.json requests.jsonl -o report.md
cost-profiler report logs/ --html -o report.html   # a folder of logs as one self-contained page
cost-profiler report usage.json --json            # machine-readable
cost-profiler report requests.jsonl --folded -o spend.folded   # for speedscope or flamegraph.pl
cost-profiler report requests.jsonl --reprice claude-opus-5-5=claude-sonnet-5-6   # what-if
cost-profiler compare --before baseline.jsonl --after fixed.jsonl   # savings statement
cost-profiler report requests.jsonl --revenue revenue.csv --csv-dir out/   # customer margin, CSV tables
cost-profiler baseline november.jsonl -o baseline.json   # lock a reference period
cost-profiler check december.jsonl --baseline baseline.json --config lowburn.toml   # exit 1 on alerts
python -m pytest                                  # tests
```

Try it on the sample data: `cost-profiler report examples/anthropic_usage.json`, or on
`examples/sample_requests.jsonl`, a synthetic 14-day log of an imaginary helpdesk product made by
`python examples/make_sample.py` (deterministic; every row is made up), with made-up plan
revenue in `examples/sample_revenue.csv`.

## Inputs

Give files, folders (searched for `.jsonl`, `.ndjson`, `.json`, `.csv`, `.tsv` and `.log`) or
patterns such as `logs/2026-12-*.jsonl.gz`. Files may be gzipped, and may be UTF-8 or the UTF-16
that Windows PowerShell writes. The format is detected per file; override with `--format`.

| Format | Where it comes from | Gives you |
|---|---|---|
| `anthropic-usage` | `GET /v1/organizations/analytics/usage` (beta `analytics-usage-cost-2026-08-24`). One page, or a JSON list of pages. | Spend by model, tier, speed, geo. Group by `workspace_id` or `api_key_id` to get routes. |
| `openai-usage` | `GET /v1/organization/usage/completions`. One page or a list of pages. | Tokens by model and project, including 30-minute and 12-hour cache writes. |
| `requests` | The app's own per-request log: JSON Lines, a JSON array or an object holding one, objects printed over several lines, or a table separated by commas, semicolons, tabs or bars. Also the results file of an OpenAI, Claude or Gemini batch. | Everything above, plus routes, customers, **cost per completed task**, and exact long-context pricing. |
| `otel` | OpenTelemetry traces in OTLP JSON (one `{"resourceSpans": ...}` document, or the collector file exporter's JSON Lines), with the GenAI semantic conventions. | Inference spans only (`gen_ai.operation.name` chat, text_completion or generate_content); agent and tool spans are skipped so tokens are not counted twice. Trace id = task, `gen_ai.agent.name` or `service.name` = route, `enduser.id` or `user.id` = customer. |
| `litellm` | LiteLLM proxy spend logs (`GET /spend/logs`, or rows exported one per line). | Tokens from `metadata.usage_object`, re-priced at list price; LiteLLM's own `spend` is kept as the reported cost. Response-cache hits are skipped. `end_user` = customer; route and task from `spend_logs_metadata.route` / `.task_id`, else the key alias and `session_id`. |
| `openrouter` | OpenRouter generation stats: the `data` object of `GET /api/v1/generation?id=...`, saved one per line, as a JSON array, or as whole responses. | The provider's own token counts (`native_tokens_*`); cache writes are not in the stats and are priced as input. `external_user` = customer, `session_id` = task, cancelled = failed; OpenRouter's charge (`total_cost`, plus `upstream_inference_cost` with your own key) is the reported cost. |
| `baseline` | A file written by `cost-profiler baseline`. | The locked period's token counts, re-priced with the current table. |
| `langfuse` | Langfuse observations (`GET /api/public/v2/observations` with `fields=core,basic,model,usage,trace_context`, or the blob-storage export). | `GENERATION` observations; `usage_details` buckets are summed as Langfuse stores them (non-overlapping). Trace = task, trace name = route, `userId` = customer. |

A request-log record needs `model` and its token counts, in either of these forms:

- **The usage object as it came back:** Anthropic Messages, OpenAI Chat Completions or Responses,
  Gemini `usage_metadata` (snake_case or camelCase), the Vercel AI SDK (`inputTokens`, ...) or
  LangChain (`usage_metadata` with `input_token_details`).
- **Columns:** `uncached_input_tokens`, `cache_read_tokens`, `cache_write_short_tokens`,
  `cache_write_long_tokens`, `output_tokens` and `reasoning_tokens` (the part of `output_tokens`
  spent thinking), or the providers' own names for them, such as `prompt_tokens` or
  `cached_tokens`. Flattened names such as `usage.prompt_tokens` and headings such as
  `Input Tokens` work too.

A plain `input_tokens` column is read the way the row's provider counts it: on Claude it leaves out
cached tokens, everywhere else it includes them.

The response may also be logged whole, in the row's `response` field with the request beside it in
`request`; the row's own fields win over what is inside. Lines of a batch results file are priced at
the batch rate.

Nothing is dropped silently. The report's notes, and stderr, say how many rows were left out because
they name no model and carry no tokens, how many calls counted as $0 because they carry no token
counts, how many lines were not JSON, and whether the file ends in the middle of a line. A file with no
model calls, or with no token counts at all, is an error that names the fields it found.

Optional fields: `ts`, `provider`, `route`, `task_id`,
`task_success`, `customer` (or `customer_id`, `user`, `user_id`, `end_user`, `tenant`,
`tenant_id`), a request id (`request_id`, `response_id`, `responseId`, `generation_id` or `id`:
the provider's `msg_`/`chatcmpl-`/`resp_` id or your own), `batch`, `speed`, `inference_geo`,
`requests`, the prompt (below), how the response ended, and labels. The importers read the id
too: OpenRouter's generation id, LiteLLM's `request_id`, Langfuse's observation id, and
OpenTelemetry's `gen_ai.response.id` (else the span id). Times are converted to UTC; a time with
no zone (`2026-12-01T09:00:00`) is read as UTC. Token counts are read by the usage object's own
field names when they show its format (`prompt_tokens`, Responses API details, Gemini's
`prompt_token_count`, Anthropic's cache fields), since a gateway can return one provider's model in
another's format; otherwise by `provider`, else by the model name (`claude-`, `gemini-`, `gpt-`, `o3`...).

How a response ended is read from `stop_reason` (Anthropic), `finish_reason` or
`choices[].finish_reason` (OpenAI Chat), `status` with `incomplete_details.reason` (OpenAI
Responses), `candidates[].finishReason` (Gemini), or `gen_ai.response.finish_reasons`
(OpenTelemetry), and sorted into complete, cut off at the output limit, out of context window,
refused or filtered, and failed or interrupted.

Labels are free-form dimensions for showback: a `labels`, `tags` or `metadata` object (string,
number and boolean values), or the top-level fields `feature`, `team`, `env`, `environment`,
`project`, `app`, `service`, `workflow`, `experiment`, `variant`, `version`, `prompt_version`,
`region`. OpenTelemetry resource attributes (`service.name`, `deployment.environment.name`, ...),
LiteLLM `spend_logs_metadata` and Langfuse observation `metadata` become labels too.
`report --group-by team` adds a spend breakdown by that label (repeatable); rows without it are
grouped as `(none)`.

A reported cost is the cost the input states for itself: `usage.cost` (OpenRouter usage
accounting, plus `cost_details.upstream_inference_cost` with your own key) or `cost_usd` in a
request log, LiteLLM's `spend`, OpenRouter's generation charge. It is never used for pricing.
When present, the summary sets it beside list price for the same rows, so discounts, gateway
fees or missing tokens show up as a gap.

With task ids on more than one route, the cost-per-task section adds a table per route (tasks,
successes, failures, cost per task and per completed task). A task that calls several routes
belongs to the one that carried most of its cost.

Reasoning tokens are read wherever the provider reports them: Anthropic
`output_tokens_details.thinking_tokens`, OpenAI `completion_tokens_details.reasoning_tokens`
(Chat) and `output_tokens_details.reasoning_tokens` (Responses), Gemini `thoughts_token_count`,
OpenTelemetry `gen_ai.usage.reasoning.output_tokens`, LiteLLM's usage object and Langfuse
`output_reasoning*` buckets. They are a breakdown of output, billed at the output rate, never
added on top. OpenAI cache writes come from `cache_write_tokens` (with the 30-minute / 12-hour
split when the response gives it; otherwise counted as 30-minute writes) and are subtracted from
input, which includes them.

OpenTelemetry token counts follow the conventions: `gen_ai.usage.input_tokens` includes cached
tokens, so cache reads and writes are subtracted from it. An instrumentation that reports input
excluding the cache (as Anthropic's raw `input_tokens` does) will show too little uncached input.

```json
{"ts": "2026-12-01T09:00:00Z", "model": "claude-opus-5-5", "route": "support-agent",
 "task_id": "t-001", "task_success": true, "usage": {"input_tokens": 1820, "cache_read_input_tokens": 16000, "output_tokens": 640}}
```

Do not mix an org-level export and request logs covering the same traffic: the totals
would double count it (the report warns when inputs are mixed).

### Prompts and fingerprints

When a log carries the prompt, cost-profiler fingerprints it while reading and keeps no text:
the prompt's UTF-8 bytes are cut into blocks (256 bytes, doubling to 4 KB, then 4 KB each) and
each block is hashed. Comparing fingerprints shows where two prompts stop matching, which is what
a provider's prefix cache sees, and whether they match again further on. Where the prompt is read:

- request logs: `system` (or `instructions`) followed by `messages`, `input`, `contents` or `prompt`
- LiteLLM: `proxy_server_request` (stored only with `store_prompts_in_spend_logs: true`), else `messages`
- Langfuse: the observation's `input`
- OpenTelemetry: `gen_ai.system_instructions` and `gen_ai.input.messages` (opt-in content attributes)

An app that should not log prompts can log the fingerprint instead, as `prompt_fp`:
`cost_profiler.prompts.fingerprint_field(prompt_text)` returns a short string of sizes and
hashes. Fingerprints are never written to a baseline file.

## Prices

`src/cost_profiler/data/pricing.json` holds Claude API, Gemini Developer API (paid tier,
Standard) and OpenAI API (Standard tier) list prices with the date they were checked and the
source. Reports warn when the table was checked more than 60 days ago. A model whose price has
an announced change carries `valid_until` and, when the new rates are published, `changes`: a list
of `{"from": "2027-01-01", "input": ..., "cache_write_short": ..., "cache_write_long": ...,
"cache_read": ..., "output": ...}`, oldest first. Each record is priced at the rates of its own
day (an aggregate row at its first day's, with a note when it spans a change), so a period across
a price change is priced as billed, and the savings estimates use those same rates. Records after
`valid_until` with no change starting after it are flagged in the report (an earlier change does
not count). The bundled table has Gemini 3.8 and 3.6 Flash doubling on 2027-01-01 and
Gemini 4 cache writes at 1.25x input from 2027-01-12.
A model with a caching minimum (`min_cache_tokens`, set for Gemini) gets a caching estimate over
only the per-request records at or over it; when none are, the report says caching cannot apply. A model's `smaller` names the next cheaper tier in the same line, used only for the
right-sizing what-if (Gemini 4 models have none yet). `newer` names a newer model in the same
line when that one is priced differently or the older one is to be replaced (set for Claude: Haiku 4.5
to Haiku 5.5, Opus 4.x and 5 to Opus 5.6, Sonnet 4.x and 5 to Sonnet 5.6, and so on), and
`newer_token_factor` how many times the tokens the same text counts as there: 1.3 from Claude
models before Opus 4.7, since Anthropic says the tokenizer of Claude 4.7 and later produces about
30% more tokens for the same text. Both must name priced models. Model names from clouds and routers are unwrapped before
lookup: Bedrock IDs, inference profiles and ARNs (`us.anthropic.claude-sonnet-4-5-20250929-v1:0`),
Vertex IDs and resource paths (`claude-opus-4-5@20251101`, `publishers/anthropic/models/...`),
OpenRouter and LiteLLM prefixes (`anthropic/claude-sonnet-4.5`, `openrouter/...`, `bedrock/...`,
`vertex_ai/...`) and OpenRouter variants (`:nitro`). They are priced at the model maker's list
price, and the report notes how many rows went through Bedrock, Vertex or OpenRouter, whose own
bill can differ. OpenRouter `:free` variants and fine-tuned models stay unpriced. A name matches an
entry exactly, or with only a version after it: a release date (`-20251001`, `-2024-08-06`), a
three-digit version (`-001`), `-latest`, a Vertex `@` tag, or Gemini's `-customtools` endpoint. Any other ending is another model
(`gpt-4.1-nano` is not `gpt-4.1`, nor `gpt-4o-realtime-preview` `gpt-4o`). A model with no
entry is reported as **not priced**: it is never guessed. Add or correct prices with `--pricing my_prices.json`, which has the same
schema and is merged on top of the bundled table; the merged table keeps the older of the two
`verified_on` dates, since the bundled prices it leaves in place are no newer.

Modeled: cache writes (Claude 5m/1h; OpenAI 30m/12h, billed from GPT-5.6 on and priced as
input before), cache reads, batch discount, fast mode, US-only inference multiplier, web search,
long-context rates (Claude Haiku 5.5 over 100K tokens, Gemini 3.1 Pro over 200K, OpenAI GPT-5.4
and later over 272K; per-request logs only), and thinking or reasoning tokens as output.
Not modeled: negotiated discounts, credits, Priority Tier commitments, Bedrock and Vertex
pricing, the Gemini free tier, explicit-cache storage per hour, audio input, grounding, and
OpenAI's Flex, Fast, Ultrafast, background-request and data-residency rates. Batch rows get the
50% batch discount for every provider; for OpenAI that matches the published gpt-5.4 batch rates.

## How the estimates work

Opportunities are what-ifs and ceilings, not promises. Each row says its basis:

- **Cache hit rate:** savings if the hit rate reached `--target-cache-hit` (default 0.7).
- **Unread cache writes:** the write premium paid above the plain input price.
- **Batch:** 50% of a route's standard-tier spend, listed only per route, because only traffic
  nobody waits on qualifies. Routes where most tasks chain several calls (agents) are skipped:
  each step would wait hours for the one before.
- **Output-heavy:** value of 10% fewer output tokens.
- **Failed tasks:** spend on tasks that did not complete.
- **Repeat calls:** spend on calls that re-sent the same prompt (same fingerprint, or exactly the
  same size when prompts are not logged), on the same model, in the same task, within 120 seconds:
  usually a retry after an unparseable reply or a client timeout. A ceiling, since some may be
  deliberate sampling.
- **Prompts that change near the start** (needs prompts or fingerprints): per model and route
  with 20+ requests, when most consecutive prompts differ before the caching minimum (1,024
  tokens unless the table says otherwise) and then match again for at least that much, something
  small near the top changes on every call. Savings if the repeated part were read from cache.
  A free win; it overlaps the cache-hit estimate.
- **Identical prompts** (needs prompts or fingerprints): spend on requests whose whole prompt and
  model matched an earlier request from another task within 24 hours, when that is 10+ requests
  and 1%+ of spend. Needs an eval: a response cache is right only where the answer depends on the
  prompt alone.
- **Long-context rate** (per-request logs): requests whose prompt went over the model's
  long-context threshold, which bills the whole request at the higher rate. The estimate is the
  premium on those within 25% of the threshold (a cut of at most a fifth of the prompt). Needs an
  eval: cut context can hold facts the model needed.
- **Reasoning-heavy routes:** per model and route with 10+ requests, when reasoning is over half
  of the output tokens and 1%+ of spend: the value of halving those tokens, with the setting to
  try (OpenAI `reasoning.effort`, Claude `output_config.effort`, Gemini `thinkingConfig`). Needs an eval.
- **Growing context:** per route with 5+ tasks of 3+ calls, the input each call carries above the
  task's first call (the history re-sent every turn), priced at what those tokens paid. Listed when
  that is 20%+ of the route's input spend and 1%+ of all spend; the estimate is half of it. Needs
  an eval; it overlaps the long-loop and cache-hit estimates.
- **Short calls on a large model:** per model and route with 20+ requests, when the median prompt
  is at most 8,000 tokens, the median answer at most 200 and reasoning under half of the output:
  the same token counts priced on the model's next cheaper tier (`smaller` in the price table, for
  example Opus to Sonnet, Sonnet to Haiku, gpt-6.2-sol to gpt-6.1-terra). Needs an eval.
- **Responses that ended early:** per route, responses cut off at the output limit, out of
  context window, refused or filtered, or failed, when that is 5+ responses and 1%+ of the route's
  requests: their spend, which is paid for nothing if the app retries or discards them. A cut-off
  that was mostly reasoning is called out: the limit ran out while the model was still thinking.
- **Cache duration** (Claude, per-request logs with task ids and times): per model and route
  with 20+ turns that follow an earlier turn of the same task, each turn re-priced under both of
  Anthropic's cache durations. A turn within the lifetime (5 minutes or 1 hour, restarted by every
  read) reads the prefix the previous turn cached and writes the rest; a later turn writes the
  whole prefix, at 1.25x input for 5 minutes or 2x for 1 hour. Listed when the other duration
  costs 2%+ less: usually the 5-minute cache expiring while a person reads and replies, or the
  1-hour cache bought for turns seconds apart. A free win: the duration changes no output.
- **Newer model in the same line:** per model with a `newer` entry and 1%+ of spend, its requests
  priced on the newer model with every token count times `newer_token_factor`, so long-context
  thresholds are crossed where they would be. Listed only when that still costs less, with the
  rise in total tokens at which it stops saving (more reasoning, longer answers, more turns).
  Opus 4.6 to Opus 5.6 is not listed: 20% cheaper per token, about 30% more tokens. Needs an eval.
- **Long loops:** per route with 10+ tasks, the tasks that made 3x the route's median calls
  (and at least 10); their spend above the median task. Needs an eval: a step cap can cut tasks
  that needed the steps.
- **Reprice (`--reprice FROM=TO`):** the same token counts priced on another model. A what-if
  only: another model tokenizes, reasons and answers differently.
- **Model mix:** flagged only; it needs an eval before any number means anything.

The report also lists **spend by customer** (top 10, and the share of the costliest 10% of
customers when there are 10 or more), **request sizes** per route (input and output tokens per
request at the median and 95th percentile, the largest output, and the median growth in prompt
tokens per call within a task: the evidence for a `max_tokens` cap and for history trimming),
**cost per request** per route with 100+ single-request rows (median, p90, p99, the largest, and the
share of spend in the costliest 1% and 10% of requests, which says whether a few requests drive the
bill), the **costliest requests** (the ten most expensive single requests with their time, request
id, route, customer, model and tokens, to look up in your own logs), and **unusual days**: with a week or more of dated records, days over 3 robust deviations (MAD) above
the median day and at least 1.5x it, with the route and model that spent most that day.
With 10+ whole days it also gives the **trend** in daily spend: a Theil-Sen line (the median of
all pairwise slopes, so one spike barely moves it) with Sen's 95% interval, called rising or
falling only when the interval excludes zero, and the next 30 days carried forward on it. The
first and last days are left out as usually partial, and when most of the days left have no
traffic (a sampled or partial log) no trend is given. The daily chart shows every calendar day,
empty ones as gaps.

Tables by model, route or label list the 50 costliest rows and add up the rest in one more; an id
inside a route's name can otherwise make a row per request. `--json` and `--csv-dir` keep every row.

Free wins are listed before tradeoffs. Confirm every change from usage data afterwards.

## Savings statement (`compare`)

`compare` profiles a baseline period and an after period with the same price table and reports
the change in **cost per completed task** (or cost per request when either period has no task
outcomes), with a 95% interval from the delta method on the ratio of spend to successes. The
two periods are treated as independent samples, which is right for two stretches of live
traffic. A task id found in both periods, as when an eval runs before and after a change, is
compared with itself: what makes a task dear in both runs says nothing about the change, so that
shared part is taken out and the interval gets narrower. In `--json`, `paired_tasks` counts them.

The verdict is *saved* only when the whole interval is below zero, and
never when task success fell by more than the noise (an interval on the difference of the success
rates, paired in the same way); a smaller fall is reported as "lower, within noise". In `--json` the verdict is one of
`saved`, `no measurable change`, `cost went up`, `not a saving` (cost fell but task success fell
beyond the noise) and `unknown`. It also lists the
change per route present in both periods and the model mix. Aggregated exports give a point
estimate without an interval; the statement says so.

**What changed spend** explains the bill, not the unit cost. Both periods are put on a 30-day
basis (compared as totals when both cover under a day, and left out when only one does, since a
few hours' total cannot be set against weeks of spend), and each route's change is split into
volume, `(requests after - requests before) x cost per request before`, and cost per request,
`requests after x change in cost per request`; the two add up to the route's change exactly. The
cost-per-request part is split by component (uncached input, cache writes, cache reads, output,
web search), and each route shows input tokens per request, cache hit rate and output tokens per
request before and after. Routes only in one period are marked new or gone. `check --baseline`
adds the same summary as an info alert, naming the largest driver.

## Monitoring (`baseline` and `check`)

`baseline FILES -o baseline.json` saves a period's token counts and labels (no prompts, no
prices) so it can be compared after the raw logs are gone. `check FILES` then raises alerts:

| Check | Level |
|---|---|
| 30-day projection of total, route or customer spend against its budget | info at 50%, warning at 80%, critical at 100% (configurable) |
| Unit cost against the baseline (`--baseline`), with the `compare` interval | critical when the rise is beyond the noise; warning above `max_regression` (default 10%) |
| Task success against the baseline | critical when it fell beyond the noise; warning when lower within it |
| Route unit cost above `max_regression`; models new since the baseline | warning; info |
| Spend rising and its trend passing the total budget's top alert level while the flat projection has not (needs 12+ calendar days) | warning |
| Unusual days, naming the customers and routes far above their own usual day on it | warning |
| A customer's or route's costliest day far above its own usual day while the daily total looks normal (a week of active days; the jump must be at least a quarter of a typical day's total), with how much came from more requests and how much from costlier ones | warning |
| Spend against the baseline split into volume and cost per request, with the largest driver | info |
| Unpriced models, stale or superseded prices | warning |

The output is Markdown (or `--json`); the exit status is 1 when an alert at `--fail-on` level
(default `critical`) is present, 2 on bad input, 3 when the check ran but a notification could not
be delivered (alerts at `--fail-on` still give 1). Budgets and thresholds live in a TOML file (an unknown key is an error, so a typo cannot turn a
budget off unnoticed):

```toml
[budget]
monthly_usd = 5000
alert_at = [0.5, 0.8, 1.0]
[budget.routes]
support-agent = 3000
[budget.customers]
acct-01 = 200
[checks]
max_regression = 0.10
stale_price_days = 60
```

In GitHub Actions, `check --github` prints each alert as an annotation (critical as an error,
warning as a warning, info as a notice) and appends the Markdown report to the job summary
(`$GITHUB_STEP_SUMMARY`); the exit status still follows `--fail-on`. A scheduled run:

```yaml
name: LLM cost check
on:
  schedule:
    - cron: "0 6 * * *"
  workflow_dispatch:
jobs:
  cost:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      # Fetch the last period's usage logs into usage/ here (from your log store or a provider export).
      - run: |
          python3 -m venv .venv
          .venv/bin/pip install ./cost-profiler
          .venv/bin/cost-profiler check usage/*.jsonl --baseline baseline.json --config lowburn.toml --github
```

### Part of a log: `--since`, `--until`, `--last`

`report`, `baseline` and `check` can read only part of a log, so a scheduled job can point at
a file that keeps growing. `--since 2026-12-01 --until 2026-12-07` keeps those whole UTC days,
both included; `--last 7` keeps the seven days ending on the newest record's day, so an export
that arrives a day late still gives seven full days. Rows with no time cannot be placed in a
window: they are left out, with a count on stderr. An empty window is an error (exit 2).

### Notifications: `--notify slack` and `--notify webhook`

`check --notify slack` posts the result to a Slack channel through an
[incoming webhook](https://docs.slack.dev/messaging/sending-messages-using-incoming-webhooks/);
`--notify webhook` posts the `--json` result, with `title` and `period` added, to any https
endpoint (a chat bridge, an on-call tool, your own service). Both can be given. The URLs are
secrets, so they are read only from the environment and never printed:

| Channel | Environment variable |
|---|---|
| `slack` | `COST_PROFILER_SLACK_WEBHOOK` |
| `webhook` | `COST_PROFILER_WEBHOOK_URL` |

- A run posts only when an alert is at `--notify-on` level or above (default `warning`); with
  `--notify-on always` every run posts, a quiet one as "No alerts.", which shows the job ran.
- The Slack message has the counts, period and spend, then one line per alert at or above that
  level, most severe first; `&`, `<` and `>` are escaped as Slack requires, and a long list is
  cut at 3,000 characters with a count of the alerts left out.
- A missing or non-https URL is an error before the check runs. Redirects are refused, so the
  alerts go only to the configured host.
- Each attempt times out after 10 seconds. Network errors, HTTP 429 and 5xx are retried 3 times
  in all, waiting 1 s then 2 s, or as long as a 429's or 503's `Retry-After` asks, in seconds or
  as a date (at most 30 s); other HTTP
  errors (such as Slack's `no_service` for a removed webhook) are final. A failed delivery
  prints the reason on stderr and exits 3, after the check output.

In the GitHub Actions job above, store the webhook as a repository secret and pass it in:

```yaml
      - run: .venv/bin/cost-profiler check usage/*.jsonl --last 7 --config lowburn.toml --github --notify slack
        env:
          COST_PROFILER_SLACK_WEBHOOK: ${{ secrets.COST_PROFILER_SLACK_WEBHOOK }}
```

## Customer margin and CSV export

`--revenue revenue.csv` takes one row per customer with monthly revenue (columns `customer` or
`customer_id`/`user_id`/`tenant`/`account`..., and `monthly_revenue_usd` or `mrr`/`revenue`;
`$` and thousands separators are accepted). The report then shows each customer's LLM cost per
30 days as a share of what they pay, flags those above `--max-cost-share` (default 0.3) and those
who cost more than they pay, and totals the spend on customers who pay nothing (no revenue on
file, or $0: free plans, trials, internal use). It is inference cost only, so the margin it implies is an upper bound.

`--csv-dir DIR` also writes `breakdown.csv` (spend and tokens by model, route and customer),
`daily.csv` (with the fitted trend per day when there is one), `opportunities.csv` and, with revenue, `customers.csv`, in UTF-8 with a byte-order
mark so spreadsheets read accented names correctly. Text cells that start with `=`, `+`, `-`, `@`,
a tab or a return get a leading `'`, so a route or customer name from a log cannot run as a
spreadsheet formula.

## HTML report

`--html` writes one page with inline CSS and SVG: no scripts, no requests to other hosts, every
name from the input escaped. It opens with the spend as a flame graph: all spend at the base, on it
the routes, on each route its models, and at the tips what the tokens were. A frame is as wide as
its cost and shows its exact cost and share on hover; the same numbers are in a table further down.
Each savings opportunity comes with a small copy of the graph, in which the spend it is about is lit.
Below are spend per day, with unusual days marked and any rising or falling trend drawn, and the
tables. It prints to PDF cleanly.

`compare --html` writes the savings statement as the same kind of page, to hand to a client: what
one completed task pays for now against what it cost before, with the saving hatched, the
verdict with its 95% interval drawn on an axis through zero, the change in spend split per route
into volume and cost per request (a bar each, left of zero for a fall), and the route and model
tables.

`report --folded` writes the same spend as folded stacks, one `route;model;token type` per line
with its cost in millionths of a dollar, for flame graph tools such as
[speedscope](https://www.speedscope.app) and
[flamegraph.pl](https://github.com/brendangregg/FlameGraph).
