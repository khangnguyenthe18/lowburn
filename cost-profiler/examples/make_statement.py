"""Write the site's sample savings statement from the case study's run of agent-cost-demo.

The run's calls.jsonl holds every arm; task ids start with the arm (baseline/01-boots-refund/r1),
so the before and after periods are the rows of two arms. The run logs the arm as the route; both
arms are the same feature of the same agent, so the statement puts them under one route name. Raw runs stay local (agent-cost-demo
keeps runs/ out of git); the page carries only aggregates.

    PYTHONPATH=src python examples/make_statement.py ../agent-cost-demo/runs/20261216T151419Z/calls.jsonl \
        --site ../site/sample-statement.html
"""

from __future__ import annotations

import argparse
from pathlib import Path

from cost_profiler.adapters import load_file
from cost_profiler.analyze import build_profile
from cost_profiler.compare import compare
from cost_profiler.compare_html import render_compare_html
from cost_profiler.models import InputError, UsageRecord
from cost_profiler.pricing import load_price_table

NOTICE = ("From the case study's run: the same 20 support tickets, twice each, before and after the free "
          "fixes, on Gemini 4 Hydrogen. The case study pairs each ticket across the two arms, which gives "
          "a narrower interval (27% to 38% saved); this statement treats the arms as two independent "
          "stretches of traffic, as it would for live traffic, so its interval is wider.")


def arm(records: list[UsageRecord], name: str, route: str) -> list[UsageRecord]:
    rows = [r.model_copy(update={"route": route}) for r in records if (r.task_id or "").startswith(f"{name}/")]
    if not rows:
        raise InputError(f"no rows for arm {name!r}: task ids must start with '{name}/'")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("calls", type=Path, help="calls.jsonl of an agent-cost-demo run")
    parser.add_argument("--before", default="baseline", help="arm for the before period (default: baseline)")
    parser.add_argument("--after", default="free-wins", help="arm for the after period (default: free-wins)")
    parser.add_argument("--route", default="support-agent", help="route name for both arms")
    parser.add_argument("--site", type=Path, required=True, help="where to write the page")
    args = parser.parse_args()

    records = load_file(args.calls)
    table = load_price_table(None)
    result = compare(build_profile(arm(records, args.before, args.route), table),
                     build_profile(arm(records, args.after, args.route), table))
    page = render_compare_html(
        result, title="Sample savings statement: the case study's free fixes",
        notice=NOTICE, home=("./", "Lowburn"), web_fonts=True,
        description=("A sample savings statement: cost per completed task before and after the free fixes in "
                     "the case study, with its 95% interval and what changed spend."),
        canonical="https://khangnguyenthe18.github.io/lowburn/sample-statement.html")
    icon = '<link rel="icon" href="favicon.svg" type="image/svg+xml">'   # the site's icon, on the site's copy only
    args.site.write_text(page.replace("<title>", icon + "<title>", 1), encoding="utf-8")
    print(f"wrote {args.site}")


if __name__ == "__main__":
    main()
