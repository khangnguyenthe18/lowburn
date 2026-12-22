"""Command line.

  cost-profiler report FILE [FILE ...] [--html | --folded]   where the money goes, what to fix
  cost-profiler compare --before FILE ... --after FILE ...  savings statement for a change
  cost-profiler baseline FILE [FILE ...] -o baseline.json    lock a reference period
  cost-profiler check FILE ... [--baseline B] [--config C]   budgets, regressions, spikes (exit 1 on alert)

FILE is a log or export, a folder of them, or a pattern like "logs/*.jsonl"; .gz files are read as
they are. report, baseline and check take --since/--until DATE or --last DAYS to read part of a log.
check --notify slack|webhook posts the result; the URLs come from COST_PROFILER_SLACK_WEBHOOK
and COST_PROFILER_WEBHOOK_URL. Exit status: 0 ok, 1 alerts at --fail-on, 2 bad input,
3 the check ran but a notification could not be delivered.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import date
from pathlib import Path
from typing import NamedTuple

from .adapters import FORMATS, load_file
from .adapters.reading import expand_paths
from .analyze import Profile, Stats, build_profile, by_label
from .baseline import render_baseline
from .compare import Comparison, compare
from .compare_html import render_compare_html
from .compare_report import render_compare_json, render_compare_markdown
from .findings import Assumptions, Finding, find_opportunities
from .csv_export import write_csvs
from .flame import folded, spend_by_part
from .html_report import render_html
from .margins import DEFAULT_MAX_COST_SHARE, MarginSummary, customer_margins, load_revenue
from .models import InputError, UsageRecord
from .monitor import (
    CRITICAL,
    INFO,
    WARNING,
    Settings,
    exit_code,
    load_settings,
    render_check_github,
    render_check_json,
    render_check_markdown,
    run_checks,
)
from .notify import ALWAYS, CHANNELS, DeliveryError, notify, webhook_url
from .pricing import PriceTable, load_price_table
from .report import render_json, render_markdown
from .window import Window, apply_window, make_window

NOTIFY_FAILED = 3


def _common(parser: argparse.ArgumentParser, title: str, html: bool = False) -> argparse._MutuallyExclusiveGroup:
    """The options every report takes. Returns the group of output formats, for a command that has more."""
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
    return output


def _window_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--since", metavar="DATE", help="only records on or after this UTC day (YYYY-MM-DD)")
    parser.add_argument("--until", metavar="DATE", help="only records on or before this UTC day (YYYY-MM-DD)")
    parser.add_argument("--last", type=int, metavar="DAYS",
                        help="only the last DAYS days, ending on the newest record's day")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cost-profiler", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    report = sub.add_parser("report", help="build a cost report from usage exports")
    report.add_argument("files", nargs="+", type=Path, help="usage exports or request logs")
    report.add_argument("--target-cache-hit", type=float, default=0.7,
                        help="cache hit rate assumed reachable when estimating caching savings")
    report.add_argument("--reprice", action="append", default=[], metavar="FROM=TO",
                        help="what-if: price FROM's tokens on model TO (repeatable)")
    report.add_argument("--revenue", type=Path,
                        help="CSV of monthly revenue per customer (columns customer, monthly_revenue_usd)")
    report.add_argument("--max-cost-share", type=float, default=DEFAULT_MAX_COST_SHARE,
                        help="flag customers whose LLM cost exceeds this share of their revenue (default 0.3)")
    report.add_argument("--csv-dir", type=Path, help="also write the tables as CSV files into this folder")
    report.add_argument("--group-by", action="append", default=[], metavar="LABEL",
                        help="add a spend breakdown by this label (feature, team, env ...); repeatable")
    _window_options(report)
    _common(report, "LLM cost profile", html=True).add_argument(
        "--folded", action="store_true",
        help="emit the spend as folded stacks (route;model;token type, in millionths of a dollar) for flame graph tools")

    comp = sub.add_parser("compare", help="compare a baseline period with a period after changes")
    comp.add_argument("--before", nargs="+", type=Path, required=True, help="baseline period files")
    comp.add_argument("--after", nargs="+", type=Path, required=True, help="files after the change")
    _common(comp, "Savings statement", html=True)

    base = sub.add_parser("baseline", help="save a period's token counts as a locked baseline (no prompts, no prices)")
    base.add_argument("files", nargs="+", type=Path, help="usage exports or request logs for the reference period")
    base.add_argument("--format", choices=FORMATS, default="auto",
                      help="input format for every file (default: detect per file)")
    base.add_argument("--label", help="a name for the baseline, kept in the file")
    base.add_argument("-o", "--output", type=Path, help="write to this file instead of stdout")
    _window_options(base)

    check = sub.add_parser("check", help="check a period against budgets and a baseline; exit 1 on alerts")
    check.add_argument("files", nargs="+", type=Path, help="usage exports or request logs to check")
    check.add_argument("--baseline", nargs="+", type=Path, help="baseline file(s) to compare with")
    check.add_argument("--config", type=Path, help="TOML file with budgets and thresholds")
    check.add_argument("--budget", type=float, help="monthly budget in USD for total spend (overrides the config)")
    check.add_argument("--max-regression", type=float,
                       help="allowed rise in unit cost against the baseline, as a fraction (default 0.10)")
    check.add_argument("--fail-on", choices=("critical", "warning", "never"), default="critical",
                       help="which alerts make the command exit with status 1 (default: critical)")
    check.add_argument("--github", action="store_true",
                       help="for GitHub Actions: print alerts as annotations and append the Markdown "
                            "report to the job summary ($GITHUB_STEP_SUMMARY)")
    check.add_argument("--notify", action="append", default=[], choices=tuple(CHANNELS),
                       help="post the result to Slack (URL in $COST_PROFILER_SLACK_WEBHOOK) or as JSON to a "
                            "webhook ($COST_PROFILER_WEBHOOK_URL); repeatable")
    check.add_argument("--notify-on", choices=(CRITICAL, WARNING, INFO, ALWAYS), default=WARNING,
                       help="lowest alert level that triggers a notification; 'always' posts every run "
                            "(default: warning)")
    _window_options(check)
    _common(check, "Cost check")
    return parser


def _window(args: argparse.Namespace) -> Window:
    return make_window(getattr(args, "since", None), getattr(args, "until", None), getattr(args, "last", None))


def _load(paths: list[Path], fmt: str, window: Window | None = None) -> tuple[list[UsageRecord], list[str]]:
    """The usage rows of every file, and what was left out while reading them (also printed)."""
    records: list[UsageRecord] = []
    notes: list[str] = []
    for path in expand_paths(paths):
        records.extend(load_file(path, fmt, notes))
    if not records:
        raise InputError("no usage rows found in the input files")
    if window is not None and window.active:
        records, undated = apply_window(records, window)
        if undated:
            notes.append(f"left out {undated:,} rows with no time: they cannot be placed in the window.")
    for note in notes:
        print(f"note: {note}", file=sys.stderr)
    return records, notes


def _profile(paths: list[Path], fmt: str, table: PriceTable, window: Window | None = None) -> Profile:
    records, notes = _load(paths, fmt, window)
    profile = build_profile(records, table)
    profile.notes = notes + profile.notes
    return profile


def _reprice_pairs(values: list[str]) -> dict[str, str]:
    pairs = {}
    for value in values:
        source, sep, target = value.partition("=")
        if not sep or not source.strip() or not target.strip():
            raise InputError(f"--reprice expects FROM=TO, got {value!r}")
        pairs[source.strip()] = target.strip()
    return pairs


class ReportParts(NamedTuple):
    """What a report is made of, in any format."""

    profile: Profile
    findings: list[Finding]
    margins: MarginSummary | None
    groups: dict[str, dict[str, Stats]]


def read_report(args: argparse.Namespace) -> ReportParts:
    if not 0 < args.target_cache_hit < 1:
        raise InputError("--target-cache-hit must be between 0 and 1")
    assumptions = Assumptions(target_cache_hit=args.target_cache_hit,
                              reprice=_reprice_pairs(args.reprice))
    if not 0 < args.max_cost_share:
        raise InputError("--max-cost-share must be a positive fraction, like 0.3")
    revenue = load_revenue(args.revenue) if args.revenue else None
    profile = _profile(args.files, args.format, load_price_table(args.pricing), _window(args))
    findings = find_opportunities(profile, assumptions)
    margins = customer_margins(profile, revenue, args.max_cost_share) if revenue is not None else None
    if revenue is not None and margins is None:
        raise InputError("--revenue needs customer ids in the usage data (customer, user_id, end_user, ...)")
    return ReportParts(profile, findings, margins, {key: by_label(profile, key) for key in dict.fromkeys(args.group_by)})


def run_report(args: argparse.Namespace) -> str:
    profile, findings, margins, groups = read_report(args)
    if args.csv_dir:
        for path in write_csvs(args.csv_dir, profile, findings, margins, groups):
            print(f"wrote {path}", file=sys.stderr)
    if args.json:
        return render_json(profile, findings, margins, groups)
    if args.html:
        return render_html(profile, findings, title=args.title, margins=margins, groups=groups)
    if args.folded:
        return folded(spend_by_part(profile.priced))
    return render_markdown(profile, findings, title=args.title, margins=margins, groups=groups)


def _period_notes(before: Profile, after: Profile) -> list[str]:
    """What each period's report would note about its data, said once when it holds for both."""
    shared = [note for note in before.notes if note in after.notes]
    return [*shared, *(f"Before: {note}" for note in before.notes if note not in shared),
            *(f"After: {note}" for note in after.notes if note not in shared)]


def read_comparison(args: argparse.Namespace) -> Comparison:
    table = load_price_table(args.pricing)
    before, after = (_profile(paths, args.format, table) for paths in (args.before, args.after))
    result = compare(before, after)
    result.notes += _period_notes(before, after)
    return result


def run_compare(args: argparse.Namespace) -> str:
    result = read_comparison(args)
    if args.json:
        return render_compare_json(result)
    if args.html:
        return render_compare_html(result, title=args.title)
    return render_compare_markdown(result, title=args.title)


def run_baseline(args: argparse.Namespace) -> str:
    files = expand_paths(args.files)
    records, _ = _load(files, args.format, _window(args))
    return render_baseline(records, [path.name for path in files], label=args.label)


def _settings(args: argparse.Namespace) -> Settings:
    settings = load_settings(args.config) if args.config else Settings()
    if args.budget is not None:
        if args.budget <= 0:
            raise InputError("--budget must be a positive number of USD")
        settings.monthly_budget = args.budget
    if args.max_regression is not None:
        if args.max_regression <= 0:
            raise InputError("--max-regression must be a positive fraction, like 0.1")
        settings.max_regression = args.max_regression
    return settings


def run_check(args: argparse.Namespace) -> tuple[str, int]:
    if args.github and (args.json or args.output):
        raise InputError("--github prints annotations to stdout; leave out --json and -o")
    settings = _settings(args)
    channels = list(dict.fromkeys(args.notify))
    for channel in channels:
        webhook_url(CHANNELS[channel])   # a missing or non-https URL fails before the check, every run
    table = load_price_table(args.pricing)
    current = _profile(args.files, args.format, table, _window(args))
    baseline = _profile(args.baseline, args.format, table) if args.baseline else None
    alerts, _ = run_checks(current, settings, baseline, today=date.today())
    code = exit_code(alerts, args.fail_on)
    for channel in channels:
        try:
            if notify(channel, current, alerts, args.title, args.notify_on):
                print(f"sent the result to {channel}", file=sys.stderr)
        except DeliveryError as exc:
            print(f"error: could not send the result to {channel}: {exc}", file=sys.stderr)
            code = code or NOTIFY_FAILED
    if args.github:
        _append_job_summary(render_check_markdown(current, alerts, title=args.title))
        return render_check_github(alerts, title=args.title), code
    output = (render_check_json(current, alerts) if args.json
              else render_check_markdown(current, alerts, title=args.title))
    return output, code


def _append_job_summary(markdown: str) -> None:
    """Append to the file GitHub Actions names in GITHUB_STEP_SUMMARY; nothing outside Actions."""
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not path:
        return
    try:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(markdown + "\n")
    except OSError as exc:
        raise InputError(f"cannot write the job summary to {path}: {exc}") from exc


COMMANDS = {"report": run_report, "compare": run_compare, "baseline": run_baseline, "check": run_check}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = COMMANDS[args.command](args)
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    output, code = result if isinstance(result, tuple) else (result, 0)
    if args.output:
        try:
            args.output.write_text(output, encoding="utf-8")
        except OSError as exc:
            print(f"error: {args.output}: cannot write file: {exc}", file=sys.stderr)
            return 2
        print(f"wrote {args.output}", file=sys.stderr)
    else:
        if hasattr(sys.stdout, "reconfigure"):   # a replaced stdout (a test, an embedding app) may lack it
            sys.stdout.reconfigure(encoding="utf-8")
        sys.stdout.write(output)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
