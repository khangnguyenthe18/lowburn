"""Run the eval for one or more arms and record every call.

    python -m support_demo.run --dry-run                      # no API calls, no spend
    python -m support_demo.run --cases 01-boots-refund,05-restocking-fee   # smoke test
    python -m support_demo.run --repeats 2                    # full experiment
    python -m support_demo.run --provider gemini --cases 01-boots-refund   # on Gemini

Each run writes runs/<timestamp>/calls.jsonl (one line per API call, readable by
cost-profiler) and tasks.jsonl (one graded line per task). runs/ledger.json holds the
spend across all runs and enforces --budget.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, TextIO

from cost_profiler.pricing import load_price_table

from .agent import TaskResult, run_task
from .arms import ARMS, DEFAULT_ARMS
from .budget import Ledger
from .cases import CASES, Case
from .compare import summarize
from .fake import FakeClient
from .gemini_arms import DEFAULT_GEMINI_ARMS, GEMINI_ARMS
from .grade import grade, word_count

REQUEST_TIMEOUT_S = 120.0
MAX_RETRIES = 3


@dataclass(frozen=True)
class Provider:
    log_name: str  # the provider field in calls.jsonl
    arms: dict[str, Any]
    default_arms: tuple[str, ...]
    default_workers: int
    run_task: Callable[..., TaskResult]


def _provider(name: str) -> Provider:
    if name == "gemini":
        from .gemini_agent import PROVIDER, run_gemini_task
        # One worker: free-tier per-minute limits are low.
        return Provider(PROVIDER, GEMINI_ARMS, DEFAULT_GEMINI_ARMS, 1, run_gemini_task)
    return Provider("anthropic", ARMS, DEFAULT_ARMS, 4, run_task)


def _select_cases(spec: str, limit: int | None) -> list[Case]:
    if spec == "all":
        chosen = list(CASES)
    else:
        wanted = [s.strip() for s in spec.split(",") if s.strip()]
        by_id = {c.id: c for c in CASES}
        unknown = [w for w in wanted if w not in by_id]
        if unknown:
            raise SystemExit(f"unknown case ids: {', '.join(unknown)}")
        chosen = [by_id[w] for w in wanted]
    return chosen[:limit] if limit else chosen


def _select_arms(spec: str, arms: dict[str, Any] = ARMS) -> list[Any]:
    names = [s.strip() for s in spec.split(",") if s.strip()]
    unknown = [n for n in names if n not in arms]
    if unknown:
        raise SystemExit(f"unknown arms: {', '.join(unknown)}; choose from {', '.join(arms)}")
    return [arms[n] for n in names]


def _make_client(dry_run: bool, provider: str = "anthropic") -> Any:
    if provider == "gemini":
        if dry_run:
            from .gemini_fake import FakeGeminiClient
            return FakeGeminiClient(CASES)
        from .gemini_agent import make_gemini_client
        return make_gemini_client()
    if dry_run:
        return FakeClient(CASES)
    import anthropic
    # Credentials come from the environment or an `ant auth login` profile, never from code.
    return anthropic.Anthropic(timeout=REQUEST_TIMEOUT_S, max_retries=MAX_RETRIES)


def _write(result: TaskResult, case: Case, calls_out: TextIO, tasks_out: TextIO,
           provider: str = "anthropic") -> bool:
    graded = grade(result.submission, case.expected)
    passed = graded.passed and result.error is None
    task_id = f"{result.arm}/{result.case_id}/r{result.repeat}"
    for index, call in enumerate(result.calls):
        last = index == len(result.calls) - 1
        calls_out.write(json.dumps({
            "ts": call.ts, "model": call.model, "provider": provider, "route": result.arm,
            "task_id": task_id, "task_success": passed if last else None, "usage": call.usage,
            "stop_reason": call.stop_reason, "request_id": call.request_id,
            "fallback_ran": call.fallback_ran}) + "\n")
    tasks_out.write(json.dumps({
        "arm": result.arm, "case_id": result.case_id, "repeat": result.repeat, "passed": passed,
        "reasons": graded.reasons, "error": result.error, "calls": len(result.calls),
        "cost_usd": result.cost_usd, "reply_words": word_count(result.submission),
        "submission": result.submission}) + "\n")
    calls_out.flush()
    tasks_out.flush()
    return passed


class RunStopped(RuntimeError):
    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


def _report(result: TaskResult, case: Case, calls_out: TextIO, tasks_out: TextIO,
            provider: str = "anthropic") -> None:
    passed = _write(result, case, calls_out, tasks_out, provider)
    print(f"  {result.arm} r{result.repeat} {case.id}: {'pass' if passed else 'FAIL'}"
          + (f" ({result.error})" if result.error else ""), flush=True)


def _run_arm(client: Any, arm: Any, cases: list[Case], repeat: int, ledger: Ledger,
             workers: int, calls_out: TextIO, tasks_out: TextIO,
             provider: Provider | None = None) -> None:
    """First case alone so later ones find a warm cache, then the rest in parallel.

    Every finished task is written, including one cut short by the budget, so no paid
    call goes unlogged. Raises RunStopped after writing when a task asked to stop."""
    provider = provider or _provider("anthropic")
    first, rest = cases[0], cases[1:]
    result = provider.run_task(client, arm, first, repeat, ledger)
    _report(result, first, calls_out, tasks_out, provider.log_name)
    if result.stop:
        raise RunStopped(result.stop, result.error or result.stop)

    stop: TaskResult | None = None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures: dict[Future, Case] = {
            pool.submit(provider.run_task, client, arm, case, repeat, ledger): case for case in rest}
        for future in as_completed(futures):   # in finishing order, so a stop cancels at once
            if future.cancelled():
                continue
            result = future.result()
            _report(result, futures[future], calls_out, tasks_out, provider.log_name)
            if result.stop and stop is None:
                stop = result
                for pending in futures:
                    pending.cancel()  # tasks not yet started never start
    if stop is not None:
        raise RunStopped(stop.stop, stop.error or stop.stop)


def _new_run_dir(runs_dir: Path, name: str) -> Path:
    """A new folder for this run; a second run in the same second gets -2, -3 ..."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 100):
        run_dir = runs_dir / (name if attempt == 1 else f"{name}-{attempt}")
        try:
            run_dir.mkdir()
            return run_dir
        except FileExistsError:
            continue
    raise SystemExit(f"too many runs named {name} in {runs_dir}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="support_demo.run", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--provider", choices=("anthropic", "gemini"), default="anthropic")
    parser.add_argument("--arms", help="comma-separated; default depends on --provider")
    parser.add_argument("--cases", default="all", help="'all' or comma-separated case ids")
    parser.add_argument("--limit", type=int, help="only the first N selected cases")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--workers", type=int, help="default 4 (anthropic), 1 (gemini)")
    parser.add_argument("--budget", type=float, default=20.0, help="USD cap across all runs")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--dry-run", action="store_true", help="fake client: no API calls")
    args = parser.parse_args(argv)

    provider = _provider(args.provider)
    workers = args.workers if args.workers is not None else provider.default_workers
    arms = _select_arms(args.arms or ",".join(provider.default_arms), provider.arms)
    cases = _select_cases(args.cases, args.limit)
    if not cases or args.repeats < 1 or workers < 1:
        raise SystemExit("need at least one case, one repeat and one worker")
    ledger_name = "ledger.dry-run.json" if args.dry_run else "ledger.json"
    if args.dry_run:   # simulated spend starts at zero each dry run, so dry runs never use up the cap
        (args.runs_dir / ledger_name).unlink(missing_ok=True)
    ledger = Ledger(args.runs_dir / ledger_name, args.budget, load_price_table())
    run_dir = _new_run_dir(args.runs_dir, datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + ("-dry" if args.dry_run else ""))
    unit = "simulated $" if args.dry_run else "$"
    print(f"run {run_dir} | {args.provider} | spent so far {unit}{ledger.spent:.2f} of {unit}{ledger.cap:.2f}",
          flush=True)
    if args.provider == "gemini" and not args.dry_run:
        print("note: dollar figures are paid-tier list prices; a free-tier key is billed nothing", flush=True)

    client = _make_client(args.dry_run, args.provider)
    code = 0
    with open(run_dir / "calls.jsonl", "w", encoding="utf-8") as calls_out, \
            open(run_dir / "tasks.jsonl", "w", encoding="utf-8") as tasks_out:
        try:
            for repeat in range(1, args.repeats + 1):
                for arm in arms:
                    _run_arm(client, arm, cases, repeat, ledger, workers, calls_out, tasks_out, provider)
        except RunStopped as exc:
            print(f"stopped: {exc}", file=sys.stderr)
            code = 3 if exc.kind == "budget" else 2

    summary = summarize([run_dir])
    (run_dir / "summary.md").write_text(summary, "utf-8")
    print("\n" + summary)
    print(f"spent {unit}{ledger.spent:.2f} of {unit}{ledger.cap:.2f} in {ledger.calls} calls so far")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
