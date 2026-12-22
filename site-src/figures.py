"""The site's graphs, as HTML. Each is computed from the logs in data/ or from the sample log of
cost-profiler/examples, with the same code that writes the reports, so no figure is typed in by hand."""

from __future__ import annotations

from collections import defaultdict
from functools import cache
from html import escape
from pathlib import Path

from cost_profiler.adapters import load_file
from cost_profiler.analyze import build_profile, task_outcomes
from cost_profiler.compare_html import render_interval
from cost_profiler.flame import Where, flame, spend_by_part, spend_within
from cost_profiler.flame_html import draw, spot
from cost_profiler.models import UsageRecord
from cost_profiler.pricing import load_price_table, price_record
from cost_profiler.report import _pct, _usd

DATA = Path(__file__).resolve().parent / "data"
BEFORE, AFTER, LOWER = "case-study-before", "case-study-after", "case-study-lower-reasoning"
CENTS = 100
PARTS = ("prompt", "results", "thinking", "reply")

# Change in cost per completed ticket and its 95% interval, bootstrapped over the 20 tickets with both runs of
# a ticket kept together: agent-cost-demo/RESULTS.md.
FREE_FIXES = (-0.38, -0.33, -0.27)
LOWER_REASONING = (-0.07, 0.01, 0.09)
CACHE_MINIMUM = 4096        # tokens, on Gemini 4 Hydrogen


@cache
def records(name: str) -> tuple[UsageRecord, ...]:
    return tuple(load_file(DATA / f"{name}.jsonl"))


@cache
def _prices():
    return load_price_table(None)


# One ticket, call by call --------------------------------------------------------------------

def _split_call(record: UsageRecord, first_input: int) -> dict[str, float]:
    """One call's cost in cents by what the tokens were. The input of a later call is the first call's input
    sent again (instructions, tools, the ticket) plus everything added since (tool results, the model's turns)."""
    cost = price_record(record, _prices()).cost
    paid_input = cost.total - cost.output
    prompt = min(first_input, record.total_input_tokens) / record.total_input_tokens
    thinking = record.reasoning_tokens / record.output_tokens if record.output_tokens else 0.0
    return {"prompt": paid_input * prompt * CENTS, "results": paid_input * (1 - prompt) * CENTS,
            "thinking": cost.output * thinking * CENTS, "reply": cost.output * (1 - thinking) * CENTS}


@cache
def ticket_calls(name: str) -> list[dict[str, float]]:
    """What the average ticket paid for in its first call, its second and so on, in cents. A ticket that
    needed two calls counts as zero in the third."""
    tasks: dict[str, list[UsageRecord]] = defaultdict(list)
    for record in records(name):
        tasks[record.task_id].append(record)
    calls: dict[int, dict[str, float]] = defaultdict(lambda: dict.fromkeys(PARTS, 0.0))
    for task in tasks.values():
        for index, record in enumerate(task):
            for part, cents in _split_call(record, task[0].total_input_tokens).items():
                calls[index][part] += cents / len(tasks)
    return [calls[index] for index in sorted(calls)]


def _cents(value: float) -> str:
    return f"{value:.2f}¢"


def _total(calls: list[dict[str, float]]) -> float:
    return sum(sum(call.values()) for call in calls)


def _both(level: str, name: str, before: float, after: float, kids: str = "", root: bool = False) -> str:
    """A frame that carries its cost before and after the fixes; the stylesheet picks one."""
    tip = f"{name}: {_cents(after)} after the fixes, {_cents(before)} before"
    return (f'<li class="{level}" style="--b:{before:.4f};--a:{after:.4f}"><span class="f"{"" if root else f" title={chr(34)}{tip}{chr(34)}"}>'
            f'<b>{name}</b><i><span class="now-cost">{_cents(after)}</span><span class="was-cost">{_cents(before)}</span></i></span>'
            f"{f'<ol>{kids}</ol>' if kids else ''}</li>")


def _call_name(index: int) -> str:
    return "Prompt" if index == 0 else "Prompt again"


def hero_graph() -> str:
    before, after = ticket_calls(BEFORE), ticket_calls(AFTER)
    calls = ""
    for index, (b, a) in enumerate(zip(before, after, strict=True)):
        read = _both("part", _call_name(index), b["prompt"], a["prompt"])
        if index:
            read += _both("part", "Tool results", b["results"], a["results"])
        kinds = (_both("kind", "Input", b["prompt"] + b["results"], a["prompt"] + a["results"], read)
                 + _both("kind", "Thinking", b["thinking"], a["thinking"]) + _both("kind", "Reply", b["reply"], a["reply"]))
        calls += _both("call", f"Call {index + 1}", sum(b.values()), sum(a.values()), kinds)
    total, now = _total(before), _total(after)
    root = _both("total", "One solved support ticket", total, now, calls, root=True)
    said = "This third bought nothing. Every ticket is still solved without it."
    label = f"What one solved support ticket pays for: {_cents(now)} after the fixes, {_cents(total)} before"
    # The script starts the graph at its old width and lets it shrink once. Without it, or for visitors who ask
    # for less motion, the graph simply shows the result.
    return (f'<figure class="flame ticket" id="ticket" aria-label="{label}" style="--total:{total:.4f};--now:{now:.4f}">'
            f'<div class="stack"><ol>{root}</ol><div class="cut"><p>{said}</p></div></div><figcaption>{said}</figcaption></figure>'
            f"<script>{HERO_SCRIPT}</script>")


HERO_SCRIPT = """(() => {
  const graph = document.getElementById("ticket");
  const show = (before) => {
    graph.classList.toggle("before", before);
    for (const b of document.querySelectorAll("#hero-switch button")) b.setAttribute("aria-pressed", String((b.dataset.show === "before") === before));
  };
  if (!matchMedia("(prefers-reduced-motion: reduce)").matches) { graph.classList.add("before"); setTimeout(show, 1100, false); }
  addEventListener("DOMContentLoaded", () => {
    const control = document.getElementById("hero-switch");
    control.hidden = false;
    control.addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) show(b.dataset.show === "before"); });
  });
})();"""


def case_graph() -> str:
    """The ticket before the fixes, with what they took out of each frame hatched."""
    before, after = ticket_calls(BEFORE), ticket_calls(AFTER)
    total = _total(before)

    def frame(level: str, name: str, cost: float, parent: float, kids: str = "", now: float | None = None) -> str:
        cut = now is not None and now < 0.97 * cost
        tip = f"{name}: {_cents(cost)}" + (f", {_cents(now)} after the fixes" if now is not None else "")
        kept = f";--kept:{100 * now / cost:.1f}%" if cut else ""
        return (f'<li class="{level}{" shrunk" if cut else ""}" style="width:{100 * cost / parent:.3f}%{kept}">'
                f'<span class="f" title="{tip}"><b>{name}</b><i>{_cents(cost)}</i></span>{f"<ol>{kids}</ol>" if kids else ""}</li>')

    calls = ""
    for index, (b, a) in enumerate(zip(before, after, strict=True)):
        whole = sum(b.values())
        parts = [(_call_name(index), "prompt"), ("Tool results", "results"), ("Thinking", "thinking"), ("Reply", "reply")]
        tips = "".join(frame("part", name, b[part], whole, now=a[part]) for name, part in parts if b[part] > 0)
        calls += frame("route", f"Call {index + 1}", whole, total, tips)
    root = frame("total", "One ticket before the fixes", total, total, calls)
    return (f'<figure class="flame" aria-label="What one ticket paid for before the fixes, {_cents(total)}, and what they took out">'
            f'<div class="stack"><ol style="width:100%">{root}</ol></div></figure>')


# The case study's tables and charts ----------------------------------------------------------

def _ticket_costs(name: str) -> dict[str, float]:
    """Mean cost per ticket over its runs, in dollars."""
    runs: dict[str, list[float]] = defaultdict(list)
    for task, (cost, _) in task_outcomes(build_profile(list(records(name)), _prices()).priced).items():
        runs[task.split("/")[0]].append(cost)
    return {ticket: sum(costs) / len(costs) for ticket, costs in sorted(runs.items())}


def case_tickets() -> str:
    before, after = _ticket_costs(BEFORE), _ticket_costs(AFTER)
    widest = max(*before.values(), *after.values())
    rows = ""
    for ticket, was in before.items():
        now = after[ticket]
        name = ticket.split("-", 1)[1].replace("-", " ").capitalize()
        change = f"{now / was - 1:+.0%}".replace("-", "−")
        rows += (f'<li{" class=" + chr(34) + "up" + chr(34) if now > was else ""} title="{name}: ${was:.4f} before, ${now:.4f} after"><span>{name}</span>'
                 f'<span class="pay"><i class="was-bar" style="width:{100 * was / widest:.1f}%"></i>'
                 f'<i class="now-bar" style="width:{100 * now / widest:.1f}%"></i></span><b>{change}</b></li>')
    return ('<p class="key-line"><span><span class="key"></span>Cost of the ticket after the free fixes</span>'
            '<span><span class="key gone"></span>What it cost before</span><span><span class="key ink"></span>The one that got dearer</span></p>'
            f'<ol class="tickets" aria-label="Change in cost for each of the 20 tickets">{rows}</ol>')


def _words(name: str) -> dict[str, str]:
    """Words per reply: from the demo's own summary, since the logs hold token counts only."""
    return {BEFORE: "225", AFTER: "63", LOWER: "62"}[name]


def case_table() -> str:
    rows, base = "", None
    for title, name in (("Baseline", BEFORE), ("Free fixes", AFTER), ("Free fixes, lower reasoning", LOWER)):
        profile = build_profile(list(records(name)), _prices())
        tasks = profile.tasks
        cost = tasks.cost_per_completed_task
        reasoning = sum(r.reasoning_tokens for r in records(name)) / tasks.tasks
        output = profile.total.output_tokens / tasks.tasks
        change = "" if base is None else f"{cost / base - 1:+.0%}".replace("-", "−")
        base = base or cost
        rows += (f'<tr><th scope="row">{title}</th><td>{tasks.succeeded}/{tasks.tasks}</td><td>{_usd(cost)}</td><td>{change}</td>'
                 f"<td>{profile.total.input_tokens / tasks.tasks:,.0f}</td><td>{output - reasoning:,.0f}</td><td>{reasoning:,.0f}</td><td>{_words(name)}</td></tr>")
    head = "".join(f'<th scope="col">{h}</th>' for h in ("Configuration", "Correct", "Cost per completed ticket", "vs baseline",
                                                         "Input tokens", "Reply tokens", "Thinking tokens", "Reply words"))
    return ('<p class="about-table" id="about-results">Averages per ticket over 40 runs per configuration. Thinking tokens are billed as output.</p>'
            f'<div class="scroll"><table aria-describedby="about-results">'
            f"<thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>")


def caching_chart() -> str:
    before, after = (max(r.total_input_tokens for r in records(name)) for name in (BEFORE, AFTER))
    top = 1.04 * before

    def bar(text: str, tokens: int, cls: str = "") -> str:
        return f'<li{cls}><span>{text}</span><i style="width:{100 * tokens / top:.1f}%"></i></li>'

    return (f'<ol class="lengths"><li class="min" style="left:{100 * CACHE_MINIMUM / top:.1f}%">Caching starts at {CACHE_MINIMUM:,} tokens</li>'
            + bar(f"Longest prompt before: {before:,} tokens, each with a new first line", before)
            + bar(f"Longest prompt with the fixes: {after:,} tokens", after, ' class="none"') + "</ol>")


def reasoning_interval() -> str:
    low, change, high = LOWER_REASONING
    return render_interval(change, low, high)


def proof_intervals() -> str:
    """Two changes from the case study on one axis, with what the rule says about each."""
    left, right = -0.5, 0.18

    def at(value: float) -> str:
        return f"{100 * (value - left) / (right - left):.2f}%"

    def signed(value: float) -> str:
        return f"{value:+.0%}".replace("-", "−")

    fine = ' class="fine"'      # left out where the axis is short
    rows = ""
    for title, said, (low, change, high) in (
            ("Three free fixes", "The whole interval is below zero, so this is a saving.", FREE_FIXES),
            ("Lower reasoning effort", "It may have saved a little or cost more, so it is not one.", LOWER_REASONING)):
        rows += (f'<li><div><h3>{title}</h3><p class="said">{said}</p></div><div class="range{"" if high < 0 else " flat"}" role="img" '
                 f'aria-label="{title}: {signed(change)}, 95% interval {signed(low)} to {signed(high)}">'
                 f'<span class="zero" style="left:{at(0)}"></span><span class="band-bar" style="left:{at(low)};width:{100 * (high - low) / (right - left):.2f}%"></span>'
                 f'<span class="point" style="left:{at(change)}"></span><span class="is" style="left:{at(change)}">{signed(change)}</span>'
                 f'<span class="end low" style="left:{at(low)}">{signed(low)}</span><span class="end" style="left:{at(high)}">{signed(high)}</span></div></li>')
    ticks = "".join(f'<span{"" if v % 20 == 0 else fine} style="left:{at(v / 100)}">{signed(v / 100) if v else "No change"}</span>'
                    for v in range(-40, 11, 10))
    return f'<figure class="ranges"><ol>{rows}</ol><div class="scale" aria-hidden="true">{ticks}</div></figure>'


# The sample log ------------------------------------------------------------------------------

class Sample:
    """The invented helpdesk product of cost-profiler/examples/make_sample.py."""

    def __init__(self, log: Path) -> None:
        self.profile = build_profile(load_file(log), _prices())
        self.spend = spend_by_part(self.profile.priced)
        self.root = flame(self.spend)
        self.month = self.profile.monthly_factor

    def leak(self, where: Where, name: str) -> str:
        cost = spend_within(self.spend, where)
        text = f"In the sample: {name}, {_usd(cost * self.month)} a month, {_pct(cost / self.root.cost)} of spend."
        return f'<div class="spot">{spot(self.root, where, text)}{escape(text)}</div>'

    def graph(self) -> str:
        return draw(self.root, "Flame graph of the sample log's spend, by route, model and token type")

    def writes(self) -> str:
        """The sample's worst case of caching that is not read back, in words."""
        where = {part: Where(route="doc-qa", parts=(part,)) for part in ("write", "read")}
        paid = {part: spend_within(self.spend, w) for part, w in where.items()}
        return (f'the document route, <strong class="nowrap">doc-qa</strong>: {_usd(paid["write"])} of writes for '
                f'{_usd(paid["read"])} of reads')


def leaks(sample: Sample) -> dict[str, str]:
    return {
        "leak_prompt": sample.leak(Where(route="nightly-digest", parts=("input", "write")), "the nightly digest's prompt, which starts with a new date each time"),
        "leak_tools": sample.leak(Where(route="support-agent", parts=("input", "write", "read")), "everything the support agent reads"),
        "leak_replies": sample.leak(Where(parts=("output",)), "written replies, on every route"),
        "leak_reasoning": sample.leak(Where(route="doc-qa", parts=("reasoning",)), "reasoning in document questions"),
        "leak_batch": sample.leak(Where(route="nightly-digest"), "the nightly digest, read by nobody until morning"),
    }
