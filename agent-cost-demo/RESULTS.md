# Results: Gemini 4 Hydrogen, 2026-12-16

The support agent from the README, run on the Gemini Developer API (`gemini-4-hydrogen`)
with `--provider gemini --repeats 2`: 20 cases × 3 configurations × 2 repeats = 120 tasks,
316 API calls, 18 minutes on one worker, no rate-limit errors. Dollar figures are Gemini
paid-tier list prices checked on 2026-12-16; what Google actually bills depends on the
key's tier. Run directory: `runs/20261216T151419Z`.

| Arm | Pass rate | Cost per completed task | vs baseline | Cost per task | Calls/task | Input tokens/task | Cache hit | Output tokens/task | Reply words |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 40/40 (100%) | $0.0218 | - | $0.0218 | 2.6 | 9,314 | 0% | 1,043 | 225 |
| free-wins | 40/40 (100%) | $0.0145 | -33% | $0.0145 | 2.6 | 5,557 | 0% | 823 | 63 |
| thinking-medium | 40/40 (100%) | $0.0147 | -33% | $0.0147 | 2.6 | 5,437 | 0% | 866 | 62 |

Total: $2.04 at list prices. Output tokens include thinking tokens, which Gemini bills as output.

## What the numbers say

**The free wins cut cost per completed task by a third, with no quality loss.**
`free-wins` costs 33% less than `baseline` (95% interval −38% to −27%, bootstrap over the
20 cases), passes the same 40/40, and is cheaper on 19 of the 20 cases (the exception,
`05-restocking-fee`, is +4%). Where the savings came from:

| Per task | baseline | free-wins | Change |
|---|---:|---:|---:|
| Input tokens (lean tool results) | 9,314 | 5,557 | −40% |
| Visible reply tokens (80-word cap) | 428 | 200 | −53% |
| Thinking tokens | 615 | 623 | ±0 |

**Caching did nothing on this workload, for two different reasons.** Gemini caches
implicitly, and only prompts of 4,096 tokens or more, matching from the first token.
- `free-wins`: the longest prompt was 3,019 tokens, so no request could be cached at all.
  The stable prefix is correct but has nothing to earn here.
- `baseline`: 28 requests passed 4,096 tokens (up to 8,556), but each began with the
  current time to the second, so no two shared a prefix.

So the timestamp fix saved nothing on Gemini for this agent. It would start to matter as
soon as the prompt grows past the minimum (a longer handbook, retrieved documents, more
tools).

**Lowering the thinking level bought nothing.** `thinking-medium` costs the same as
`free-wins` (95% interval −7% to +9%). Per case it ranged from 37% cheaper to 51% more
expensive, and it used slightly more thinking tokens on average (669 vs 623 per task). The
pass rate held, but a setting that does not lower cost is not worth its quality risk: keep
`free-wins` at the default `high`.

**The numbers are stable.** Cost per task differed by under 2% between the two repeats in
every arm, and every arm made the same number of calls per task (2.6).

## What this means for an audit

- On a short-prompt agent on Gemini, the levers are input hygiene (what tools return) and
  output length, not caching.
- Thinking is now a third of `free-wins` spend (32%), and the thinking level did not move
  it. The next lever to test is a smaller model (`--arms free-wins,flash`), with the eval.
- A lower reasoning setting is not automatically cheaper. Measure cost per completed task
  before shipping it.

## Caveats

- One synthetic store, 20 cases, one model. The grader checks the order, action and refund
  amount, not the tone of the reply.
- `cost-profiler report` first listed a $0.81 caching opportunity on this run, counting
  every request. It now counts only requests at or over the model's caching minimum: the
  estimate is $0.17, all from the 28 long `baseline` requests the timestamp kept from being
  cached, and on the `free-wins` traffic alone it reports that caching cannot apply.
- Prices change soon: `gemini-3.8-flash` doubles on 2027-01-01 and Gemini 4 cache writes
  cost 1.25x input from 2027-01-12. Re-check the price table before re-running.

## Per case (mean of 2 repeats)

| Case | baseline | free-wins | vs baseline | thinking-medium | vs free-wins |
|---|---:|---:|---:|---:|---:|
| 01-boots-refund | $0.0164 | $0.0101 | −38% | $0.0113 | +12% |
| 02-final-sale | $0.0142 | $0.0117 | −18% | $0.0107 | −8% |
| 03-gold-window | $0.0350 | $0.0214 | −39% | $0.0193 | −10% |
| 04-standard-window | $0.0362 | $0.0204 | −44% | $0.0184 | −10% |
| 05-restocking-fee | $0.0236 | $0.0245 | +4% | $0.0154 | −37% |
| 06-cancel | $0.0268 | $0.0168 | −37% | $0.0169 | +1% |
| 07-address-ok | $0.0121 | $0.0092 | −24% | $0.0101 | +10% |
| 08-address-shipped | $0.0148 | $0.0102 | −31% | $0.0106 | +4% |
| 09-damaged-arrival | $0.0164 | $0.0125 | −24% | $0.0140 | +12% |
| 10-defect-replace | $0.0153 | $0.0098 | −36% | $0.0122 | +25% |
| 11-lost-package | $0.0170 | $0.0110 | −36% | $0.0115 | +5% |
| 12-in-transit | $0.0366 | $0.0215 | −41% | $0.0201 | −6% |
| 13-large-refund | $0.0375 | $0.0219 | −42% | $0.0204 | −7% |
| 14-price-adjust | $0.0204 | $0.0166 | −19% | $0.0165 | −1% |
| 15-price-adjust-late | $0.0212 | $0.0151 | −29% | $0.0161 | +7% |
| 16-partial-return | $0.0169 | $0.0108 | −36% | $0.0134 | +24% |
| 17-warranty | $0.0221 | $0.0102 | −54% | $0.0109 | +7% |
| 18-warranty-expired | $0.0168 | $0.0126 | −25% | $0.0146 | +16% |
| 19-final-sale-damaged | $0.0205 | $0.0142 | −31% | $0.0156 | +10% |
| 20-socks-return | $0.0159 | $0.0099 | −38% | $0.0149 | +51% |

## Reproduce

```bash
python -m support_demo.run --provider gemini --repeats 2
python -m support_demo.compare runs/<run>
cost-profiler report runs/<run>/calls.jsonl
```
