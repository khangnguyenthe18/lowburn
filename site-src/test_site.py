"""Checks on the built website. From the repo's root: python -m pytest -q site-src"""

from __future__ import annotations

import gzip
import io
import json
import re
import shutil
import subprocess
import sys
import zipfile
from html.parser import HTMLParser
from urllib.parse import unquote, urlparse

import build
import figures
import pytest

BASE = urlparse(build.SITE_URL).path
VOID_OF_ID = {"sample-compare"}      # read by profile.js, not an element
ASSET = ("href", "src", "data-worker", "data-archive")


class Links(HTMLParser):
    """Everything on a page that points somewhere, and everything that can be pointed at."""

    def __init__(self, html: str) -> None:
        super().__init__()
        self.links: list[str] = []
        self.ids: list[str] = []
        self.tags: list[str] = []
        self.handlers: list[str] = []
        self.feed(html)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append(tag)
        for name, value in attrs:
            if name in ASSET and value:
                self.links.append(value)
            elif name == "id" and value:
                self.ids.append(value)
            elif name.startswith("on"):
                self.handlers.append(name)


@pytest.fixture(scope="module")
def built() -> dict[str, bytes]:
    return build.outputs()


@pytest.fixture(scope="module")
def pages(built: dict[str, bytes]) -> dict[str, str]:
    return {name: content.decode() for name, content in built.items() if name.endswith(".html")}


def contents(name: str, data: bytes) -> object:
    """What a file holds. Compressed files and line ends can differ between systems with the same contents."""
    if name.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            return {info.filename: archive.read(info) for info in archive.infolist()}
    return gzip.decompress(data) if name.endswith(".gz") else data.replace(b"\r\n", b"\n")


def test_site_folder_matches_its_source(built):
    files = {path.relative_to(build.SITE).as_posix(): path for path in build.SITE.rglob("*") if path.is_file()}
    assert set(files) == {*built, "og.png"}, "run python site-src/build.py, and delete what is no longer part of the site"
    stale = [name for name, data in built.items() if contents(name, files[name].read_bytes()) != contents(name, data)]
    assert not stale, "run python site-src/build.py"


def test_every_link_leads_somewhere(built, pages):
    parsed = {name: Links(html) for name, html in pages.items()}
    broken = []
    for name, page in parsed.items():
        for link in page.links:
            url = urlparse(link)
            if url.scheme in ("http", "https", "mailto") and not link.startswith(build.SITE_URL):
                continue
            if url.scheme or url.path.startswith("/"):
                if not url.path.startswith(BASE):
                    broken.append(f"{name}: {link}")
                    continue
                path = url.path.removeprefix(BASE)
            else:
                path = "/".join([*name.split("/")[:-1], url.path])
            parts: list[str] = []
            for part in path.split("/"):
                if part == "..":
                    parts.pop()
                elif part not in ("", "."):
                    parts.append(part)
            target = "/".join(parts) if url.path else name
            if target not in {*built, "og.png"}:
                target = f"{target}/index.html".lstrip("/")
            known = target in {*built, "og.png"}
            anchor = unquote(url.fragment)
            if not known or (anchor and anchor not in VOID_OF_ID and anchor not in parsed[target].ids):
                broken.append(f"{name}: {link}")
    assert not broken


def test_pages_are_described_and_well_formed(pages):
    titles = [re.search(r"<title>(.*?)</title>", html)[1] for html in pages.values()]
    assert len(set(titles)) == len(titles)
    for name, html in pages.items():
        page = Links(html)
        assert page.tags.count("h1") == 1 and page.tags.count("main") == 1, name
        assert len(set(page.ids)) == len(page.ids), f"{name}: an id is used twice"
        assert not page.handlers, f"{name}: scripts belong in script elements"
        assert "{{" not in html, name
        description = re.search(r'<meta name="description" content="(.*?)">', html)[1]
        assert 40 <= len(description) <= 220, (name, len(description))
        assert ('rel="canonical"' in html) == (name != "404.html"), name
        for block in re.findall(r'<script type="application/ld\+json">(.*?)</script>', html):
            assert json.loads(block)["@context"] == "https://schema.org"


def test_sitemap_lists_every_page_but_the_one_for_unknown_addresses(built, pages):
    listed = set(re.findall(r"<loc>(.*?)</loc>", built["sitemap.xml"].decode()))
    canonical = {re.search(r'rel="canonical" href="(.*?)"', html)[1] for name, html in pages.items() if name != "404.html"}
    assert listed == canonical


def test_offer_is_stated_in_full(pages):
    home = pages["index.html"]
    for fact in ("From $1,500", "From $3,000", "From $750", "Within three business days",
                 "If the audit finds less than three times its fee in yearly savings, the fee is refunded."):
        assert fact in home


def test_case_study_numbers_match_the_published_results(pages):
    results = (build.ROOT / "agent-cost-demo/RESULTS.md").read_text("utf-8")
    arms = {row[1]: row for row in re.finditer(r"^\| (baseline|free-wins|thinking-medium) \| (\S+) .*?\| (\$\S+) \| (\S+) \| .*?\| (\S+) \|$", results, re.M)}
    rows = re.findall(r'<tr><th scope="row">(.*?)</th>(.*?)</tr>', pages["case-study.html"])
    assert len(arms) == len(rows) == 3
    for (_, cells), arm in zip(rows, arms.values(), strict=True):
        values = re.findall(r"<td>(.*?)</td>", cells)
        assert values[0] == arm[2] and values[1] == arm[3] and values[-1] == arm[5]
        assert values[4 - 1] in arm[0] and values[2].replace("−", "-") in (arm[4], "")     # input tokens, change
    percent = "{:+.0%}".format
    for low, _, high in (figures.FREE_FIXES, figures.LOWER_REASONING):
        assert f"{percent(low)} to {percent(high)}".replace("-", "−") in results


def test_ticket_graph_adds_up_to_the_measured_cost():
    for name, cost in ((figures.BEFORE, "0.0218"), (figures.AFTER, "0.0145")):
        assert f"{figures._total(figures.ticket_calls(name)) / figures.CENTS:.4f}" == cost


def test_exported_logs_say_nothing_but_the_measurement():
    for name in (figures.BEFORE, figures.AFTER, figures.LOWER):
        for line in (figures.DATA / f"{name}.jsonl").read_text("utf-8").splitlines():
            assert set(json.loads(line)) == {"ts", "model", "provider", "route", "task_id", "task_success", "usage", "stop_reason"}


# The in-browser profiler ---------------------------------------------------------------------

def test_profiler_page_may_contact_only_what_it_names(pages):
    policy = dict(part.split(" ", 1) for part in re.search(r'Content-Security-Policy" content="(.*?)"', pages["profile.html"])[1].split("; "))
    assert policy["default-src"] == "'none'" and policy["form-action"] == "'none'"
    assert policy["connect-src"] == f"'self' {build.RUNTIME}"
    allowed = {word for value in policy.values() for word in value.split() if word.startswith("http")}
    assert allowed == {build.RUNTIME, "https://fonts.googleapis.com", "https://fonts.gstatic.com"}
    assert not re.search(r"\*|'unsafe-eval'", " ".join(policy.values())) and "'unsafe-inline'" not in policy["script-src"]


def test_profiler_script_finds_its_elements(built, pages):
    script = built["profile.js"].decode()
    wanted = set(re.findall(r'\$\("([\w-]+)"\)', script))
    assert wanted and wanted <= set(Links(pages["profile.html"]).ids)
    samples = {f"samples/{name}" for name in re.findall(r'"([\w-]+\.(?:jsonl|csv)(?:\.gz)?)"', script)}
    assert len(samples) == 4 and samples <= set(built)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js to read JavaScript")
@pytest.mark.parametrize("name", ["profile.js", "profile-worker.js"])
def test_scripts_parse(name):
    subprocess.run(["node", "--check", str(build.SRC / "assets" / name)], check=True, timeout=30)


@pytest.mark.parametrize("arguments,heading", [
    (["report", "helpdesk.jsonl.gz", "--revenue", "helpdesk-revenue.csv", "--title=Mine"], "Mine"),
    (["compare", "--before", "case-study-before.jsonl", "--after", "case-study-after.jsonl", "--title=Fixes"], "Fixes"),
])
def test_packed_profiler_runs_on_the_samples(built, tmp_path, arguments, heading):
    """The archive alone, as the browser gets it: nothing is missing from it and nothing else is imported."""
    with zipfile.ZipFile(io.BytesIO(built["cost_profiler.zip"])) as archive:
        archive.extractall(tmp_path / "app")
    for name, data in built.items():
        if name.startswith("samples/"):
            (tmp_path / name.split("/")[1]).write_bytes(data)
    program = ("import json, sys; sys.path.insert(0, sys.argv[1]); from cost_profiler import webapp; "
               "assert webapp.__file__.startswith(sys.argv[1]); sys.stdout.reconfigure(encoding='utf-8'); "
               "print(json.dumps(webapp.run(json.loads(sys.argv[2]))))")
    done = subprocess.run([sys.executable, "-I", "-c", program, str(tmp_path / "app"), json.dumps(arguments)],
                          cwd=tmp_path, capture_output=True, encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr
    result = json.loads(done.stdout)
    assert set(result) == {"html", "markdown"} and f"<h1>{heading}</h1>" in result["html"]


def test_build_does_not_depend_on_the_day(built, monkeypatch):
    """Otherwise this file would start to fail one day with nothing changed."""
    from datetime import date

    import cost_profiler.pricing as pricing

    class Later(date):
        @classmethod
        def today(cls) -> date:
            return date(2031, 1, 1)

    monkeypatch.setattr(pricing, "date", Later)
    assert pricing.stale_price_note(pricing.load_price_table(None)), "this check no longer moves the clock"
    assert build.outputs() == built


def test_unknown_slot_stops_the_build():
    with pytest.raises(SystemExit, match="page.html: nothing to put in {{typo}}"):
        build.fill("<p>{{known}} {{typo}}</p>", {"known": "x"}, "page.html")
