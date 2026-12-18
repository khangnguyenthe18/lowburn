"""Command line: cost-profiler report FILE [FILE ...]"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .adapters import FORMATS, load_file
from .analyze import build_profile
from .findings import Assumptions, find_opportunities
from .models import InputError
from .pricing import load_price_table
from .report import render_json, render_markdown


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cost-profiler", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    report = sub.add_parser("report", help="build a cost report from usage exports")
    report.add_argument("files", nargs="+", type=Path, help="usage exports or request logs")
    report.add_argument("--format", choices=FORMATS, default="auto",
                        help="input format for every file (default: detect per file)")
    report.add_argument("--pricing", type=Path, help="JSON price table merged over the bundled one")
    report.add_argument("--target-cache-hit", type=float, default=0.7,
                        help="cache hit rate assumed reachable when estimating caching savings")
    report.add_argument("--title", default="LLM cost profile")
    report.add_argument("--json", action="store_true", help="emit JSON instead of Markdown")
    report.add_argument("-o", "--output", type=Path, help="write to this file instead of stdout")
    return parser


def run_report(args: argparse.Namespace) -> str:
    if not 0 < args.target_cache_hit < 1:
        raise InputError("--target-cache-hit must be between 0 and 1")
    table = load_price_table(args.pricing)
    records = []
    for path in args.files:
        records.extend(load_file(path, args.format))
    if not records:
        raise InputError("no usage rows found in the input files")
    profile = build_profile(records, table)
    findings = find_opportunities(profile, Assumptions(target_cache_hit=args.target_cache_hit))
    if args.json:
        return render_json(profile, findings)
    return render_markdown(profile, findings, title=args.title)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        output = run_report(args)
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.output:
        args.output.write_text(output, encoding="utf-8")
        print(f"wrote {args.output}", file=sys.stderr)
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stdout.write(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
