# Lowburn

Cut your AI burn, not your quality. Tools and a measured example for lowering what a
product spends on LLM APIs, with every change checked against an eval.

| Folder | What it is |
|---|---|
| [`agent-cost-demo`](agent-cost-demo) | A customer-support agent measured before and after common cost fixes, on a fixed 20-ticket eval. Runs on Claude or Gemini. |
| [`cost-profiler`](cost-profiler) | Turns usage exports and request logs into a cost report: where the money goes, as a flame graph, cost per completed task, and savings ranked by dollars. Also compares two periods and watches budgets. |
| [`site-src`](site-src) | The source of the [Lowburn website](https://khangnguyenthe18.github.io/lowburn/): the offer, the case study, four guides, and cost-profiler running [in the browser](https://khangnguyenthe18.github.io/lowburn/profile.html). |
| [`site`](site) | The built website, served by GitHub Pages as it is. Written by `site-src/build.py`; do not edit it by hand. |

## The measured result

On Gemini 4 Hydrogen, three fixes that do not touch the model (a stable prompt, trimmed tool
results, a reply length limit) cut cost per completed task by 33%, with 120 of 120 tasks still
resolved correctly. Lowering the reasoning level saved nothing. Details, method and limits:
[`agent-cost-demo/RESULTS.md`](agent-cost-demo/RESULTS.md).

## Run it

Python 3.11 or later.

```bash
cd cost-profiler && pip install -e ".[dev]" && python -m pytest
cd ../agent-cost-demo && pip install -e ".[dev]" && python -m pytest
python -m support_demo.run --provider gemini --dry-run   # the whole pipeline, no API calls
cd .. && python site-src/build.py && python -m pytest site-src   # the website
```

Real runs read credentials from the environment only (`GEMINI_API_KEY`, or a Claude API
sign-in) and stop at a spend cap; see [`agent-cost-demo/README.md`](agent-cost-demo/README.md).

## License

MIT. See [LICENSE](LICENSE).
