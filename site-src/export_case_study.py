"""Copy the case study's three request logs out of a run of agent-cost-demo, for the site.

    python site-src/export_case_study.py agent-cost-demo/runs/20261216T151419Z/calls.jsonl

Runs stay out of the repository. This keeps what the measurement needs from one (time, model, ticket,
outcome and token counts) and leaves out the provider's response ids. build.py computes the case study's
graphs and the sample statement from these files, and visitors can put them through the profiler.
The demo logs the configuration as the route; it is one feature of one agent, so here it is one route.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
ARMS = {"baseline": "case-study-before", "free-wins": "case-study-after", "thinking-medium": "case-study-lower-reasoning"}
COUNTS = ("prompt_token_count", "candidates_token_count", "thoughts_token_count", "cached_content_token_count",
          "total_token_count")


def trimmed(row: dict) -> dict:
    return {"ts": row["ts"], "model": row["model"], "provider": row["provider"], "route": "support-agent",
            "task_id": row["task_id"].split("/", 1)[1], "task_success": row["task_success"],
            "usage": {key: row["usage"][key] for key in COUNTS if row["usage"].get(key) is not None},
            "stop_reason": row["stop_reason"]}


def main(source: Path) -> None:
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    DATA.mkdir(exist_ok=True)
    for arm, name in ARMS.items():
        kept = [json.dumps(trimmed(row)) for row in rows if row["task_id"].startswith(f"{arm}/")]
        (DATA / f"{name}.jsonl").write_text("\n".join(kept) + "\n", encoding="utf-8", newline="\n")
        print(f"{name}: {len(kept)} requests")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
