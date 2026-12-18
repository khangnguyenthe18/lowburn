"""Summarize one or more run directories into a per-arm comparison table.

    python -m support_demo.compare runs/<run> [runs/<run> ...] [-o RESULTS.md]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from cost_profiler.adapters.request_log import parse_row

from .arms import ARMS
from .gemini_arms import GEMINI_ARMS


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def _tokens(call: dict[str, Any]) -> tuple[int, int, int]:
    """(all input, cache reads, output) for one logged call, for any provider's usage shape."""
    record = parse_row({"model": call["model"], "provider": call.get("provider"), "usage": call["usage"]})
    return record.total_input_tokens, record.cache_read_tokens, record.output_tokens


def _arm_order(names: set[str]) -> list[str]:
    known = [name for name in dict.fromkeys([*ARMS, *GEMINI_ARMS]) if name in names]
    return known + sorted(names - set(known))


def summarize(run_dirs: list[Path]) -> str:
    tasks = [t for d in run_dirs for t in _read_jsonl(d / "tasks.jsonl")]
    calls = [c for d in run_dirs for c in _read_jsonl(d / "calls.jsonl")]
    if not tasks:
        return "No tasks recorded.\n"
    providers = sorted({str(c.get("provider")) for c in calls})
    if len(providers) > 1:
        # Arm names repeat across providers; one table would merge them.
        return f"These runs mix providers ({', '.join(providers)}): summarize each provider's runs separately.\n"

    by_arm: dict[str, list[dict]] = defaultdict(list)
    for task in tasks:
        by_arm[task["arm"]].append(task)
    calls_by_arm: dict[str, list[dict]] = defaultdict(list)
    for call in calls:
        calls_by_arm[call["route"]].append(call)

    rows, completed_cost = [], {}
    for arm in _arm_order(set(by_arm)):
        arm_tasks, arm_calls = by_arm[arm], calls_by_arm[arm]
        passed = sum(t["passed"] for t in arm_tasks)
        spend = sum(t["cost_usd"] for t in arm_tasks)
        counted = [_tokens(c) for c in arm_calls]
        all_input = sum(t[0] for t in counted)
        reads = sum(t[1] for t in counted)
        per_completed = spend / passed if passed else None
        completed_cost[arm] = per_completed
        rows.append({
            "arm": arm, "tasks": len(arm_tasks), "passed": passed,
            "pass_rate": passed / len(arm_tasks), "spend": spend,
            "per_task": spend / len(arm_tasks), "per_completed": per_completed,
            "calls_per_task": len(arm_calls) / len(arm_tasks),
            "input_per_task": all_input / len(arm_tasks),
            "cache_hit": reads / all_input if all_input else 0.0,
            "output_per_task": sum(t[2] for t in counted) / len(arm_tasks),
            "reply_words": mean(t["reply_words"] for t in arm_tasks),
        })

    base = completed_cost.get("baseline")
    lines = [
        "| Arm | Pass rate | Cost per completed task | vs baseline | Cost per task | Calls/task "
        "| Input tokens/task | Cache hit | Output tokens/task | Reply words |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        delta = "-"
        if base and r["per_completed"] is not None and r["arm"] != "baseline":
            delta = f"{(r['per_completed'] / base - 1):+.0%}"
        per_completed = f"${r['per_completed']:.4f}" if r["per_completed"] is not None else "n/a"
        lines.append(
            f"| {r['arm']} | {r['passed']}/{r['tasks']} ({r['pass_rate']:.0%}) | {per_completed} | {delta} "
            f"| ${r['per_task']:.4f} | {r['calls_per_task']:.1f} | {r['input_per_task']:,.0f} "
            f"| {r['cache_hit']:.0%} | {r['output_per_task']:,.0f} | {r['reply_words']:.0f} |")

    total = sum(r["spend"] for r in rows)
    lines += ["", f"Total spend across these runs: ${total:.2f} (list prices).", ""]

    failures = [t for t in tasks if not t["passed"]]
    if failures:
        lines += ["Failed tasks:", ""]
        for t in sorted(failures, key=lambda t: (t["arm"], t["case_id"], t["repeat"])):
            why = t["error"] or "; ".join(t["reasons"])
            lines.append(f"- {t['arm']} / {t['case_id']} / repeat {t['repeat']}: {why}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="support_demo.compare")
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args(argv)
    text = summarize(args.run_dirs)
    if args.output:
        args.output.write_text(text, "utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
