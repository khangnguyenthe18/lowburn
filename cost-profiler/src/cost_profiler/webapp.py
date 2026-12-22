"""The report and the savings statement as the site's in-browser profiler asks for them.

The page runs this package in the visitor's own tab through Pyodide (site-src/assets/profile-worker.js).
It passes the command line's arguments, so both read, price and word everything the same way, but it reads
the files once and gets every format it offers, where the command line writes one.
"""

from __future__ import annotations

from .analyze import Profile, by_label
from .cli import build_parser, read_comparison, read_report
from .compare_html import render_compare_html
from .compare_report import render_compare_markdown
from .html_report import render_html
from .models import InputError
from .report import render_markdown

MAX_GROUPS = 3             # labels to break the spend down by without being asked
MAX_LABEL_VALUES = 12      # more values than this is an id, not a dimension


def telling_labels(profile: Profile) -> list[str]:
    """The labels worth a breakdown: a few values each, on at least half of the spend. A visitor who has
    just dropped a file has not said which labels it carries, as --group-by would."""
    values: dict[str, set[str]] = {}
    spend: dict[str, float] = {}
    for item in profile.priced:
        for key, value in item.record.labels.items():
            values.setdefault(key, set()).add(value)
            spend[key] = spend.get(key, 0.0) + item.cost.total
    half = profile.total.cost.total / 2
    found = [key for key in values if 2 <= len(values[key]) <= MAX_LABEL_VALUES and spend[key] >= half > 0]
    return sorted(found, key=lambda key: (-spend[key], key))[:MAX_GROUPS]


def run(argv: list[str]) -> dict[str, str]:
    """`argv` as for the command line, starting with report or compare. Returns {"html", "markdown"}, or
    {"error"} with what is wrong with the input."""
    args = build_parser().parse_args(argv)
    try:
        if args.command == "compare":
            result = read_comparison(args)
            return {"html": render_compare_html(result, title=args.title),
                    "markdown": render_compare_markdown(result, title=args.title)}
        profile, findings, margins, groups = read_report(args)
        groups = groups or {key: by_label(profile, key) for key in telling_labels(profile)}
        return {"html": render_html(profile, findings, title=args.title, margins=margins, groups=groups),
                "markdown": render_markdown(profile, findings, title=args.title, margins=margins, groups=groups)}
    except InputError as exc:
        return {"error": str(exc)}
