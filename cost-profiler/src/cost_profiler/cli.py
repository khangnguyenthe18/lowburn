"""Command line.

  cost-profiler report FILE [FILE ...] [--html]            where the money goes, what to fix
  cost-profiler compare --before FILE ... --after FILE ...  savings statement for a change
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .adapters import FORMATS, load_file
from .analyze import Profile, build_profile
from .compare import compare
from .compare_report import render_compare_json, render_compare_markdown
from .findings import Assumptions, find_opportunities
from .html_report import render_html
from .models import InputError, UsageRecord
from .pricing import PriceTable, load_price_table
from .report import render_json, render_markdown


def _common(parser: argparse.ArgumentParser, title: str, html: bool = False) -> None:
    parser.add_argument("--format", choices=FORMATS, default="auto",
                        help="input format for every file (default: detect per file)")
    parser.add_argument("--pricing", type=Path, help="JSON price table merged over the bundled one")
    parser.add_argument("--title", default=title)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="emit JSON instead of Markdown")
    if html:
        output.add_argument("--html", action="store_true",
                            help="emit one self-contained HTML page with charts instead of Markdown")
    parser.add_argument("-o", "--output", type=Path, help="write to this file instead of stdout")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cost-profiler", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    report = sub.add_parser("report", help="build a cost report from usage exports")
    report.add_argument("files", nargs="+", type=Path, help="usage exports or request logs")
    report.add_argument("--target-cache-hit", type=float, default=0.7,
                        help="cache hit rate assumed reachable when estimating caching savings")
    report.add_argument("--reprice", action="append", default=[], metavar="FROM=TO",
                        help="what-if: price FROM's tokens on model TO (repeatable)")
    _common(report, "LLM cost profile", html=True)

    comp = sub.add_parser("compare", help="compare a baseline period with a period after changes")
    comp.add_argument("--before", nargs="+", type=Path, required=True, help="baseline period files")
    comp.add_argument("--after", nargs="+", type=Path, required=True, help="files after the change")
    _common(comp, "Savings statement")
    return parser


def _load(paths: list[Path], fmt: str) -> list[UsageRecord]:
    records: list[UsageRecord] = []
    for path in paths:
        records.extend(load_file(path, fmt))
    if not records:
        raise InputError("no usage rows found in the input files")
    return records


def _profile(paths: list[Path], fmt: str, table: PriceTable) -> Profile:
    return build_profile(_load(paths, fmt), table)


def _reprice_pairs(values: list[str]) -> dict[str, str]:
    pairs = {}
    for value in values:
        source, sep, target = value.partition("=")
        if not sep or not source.strip() or not target.strip():
            raise InputError(f"--reprice expects FROM=TO, got {value!r}")
        pairs[source.strip()] = target.strip()
    return pairs


def run_report(args: argparse.Namespace) -> str:
    if not 0 < args.target_cache_hit < 1:
        raise InputError("--target-cache-hit must be between 0 and 1")
    assumptions = Assumptions(target_cache_hit=args.target_cache_hit,
                              reprice=_reprice_pairs(args.reprice))
    profile = _profile(args.files, args.format, load_price_table(args.pricing))
    findings = find_opportunities(profile, assumptions)
    if args.json:
        return render_json(profile, findings)
    if args.html:
        return render_html(profile, findings, title=args.title)
    return render_markdown(profile, findings, title=args.title)


def run_compare(args: argparse.Namespace) -> str:
    table = load_price_table(args.pricing)
    result = compare(_profile(args.before, args.format, table),
                     _profile(args.after, args.format, table))
    if args.json:
        return render_compare_json(result)
    return render_compare_markdown(result, title=args.title)


COMMANDS = {"report": run_report, "compare": run_compare}


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        output = COMMANDS[args.command](args)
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
