"""Build the website: pages, graphs, samples and the in-browser profiler, from site-src/ into site/.

    python site-src/build.py

Uses the standard library and this repo's own cost-profiler, which draws the graphs and is packed for the
browser. site/ is committed and served as it is, so run this after changing anything here or in
cost-profiler/src; test_site.py fails when the two no longer match. og.png is the one file made by hand
(see og.html).

A page in pages/ is a block of "name: value" lines, a line of three dashes, and the HTML of its <main>.
{{name}} takes a value from the page's own lines or from slots() below; an unknown name stops the build.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import io
import json
import re
import sys
import zipfile
from dataclasses import dataclass
from html import escape
from pathlib import Path
from urllib.parse import urlparse

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
SITE = ROOT / "site"
PROFILER = ROOT / "cost-profiler"
sys.path[:0] = [str(PROFILER / "src"), str(PROFILER / "examples"), str(SRC)]

import figures  # noqa: E402
import make_sample  # noqa: E402
from cost_profiler.analyze import build_profile  # noqa: E402
from cost_profiler.compare import compare  # noqa: E402
from cost_profiler.compare_html import render_compare_html  # noqa: E402
from cost_profiler.html_page import FLAME_CSS, INTERVAL_CSS, MARK  # noqa: E402
from cost_profiler.pricing import load_price_table  # noqa: E402

SITE_URL = "https://khangnguyenthe18.github.io/lowburn/"
RUNTIME = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/"     # Pyodide: Python for browsers
RUNTIME_SIZE = "8 MB"           # its download with pydantic, as measured in Chrome (see README.md)
ICON = '<link rel="icon" href="favicon.svg" type="image/svg+xml">'
ORGANIZATION = {"@type": "Organization", "name": "Lowburn", "url": SITE_URL}
PLACES = {"profile.html": "profile", "case-study.html": "case-study", "guides/": "guides"}    # in the header

# A link to a section of the page you are on does not leave it, so the phone's menu would stay open over it.
MENU_SCRIPT = ('document.getElementById("menu").addEventListener("click", (e) => '
               '{ if (e.target.closest("a")) e.currentTarget.hidePopover?.(); });')
STATEMENT_NOTICE = ("From the case study's run: the same 20 support tickets, twice each, before and after the free "
                    "fixes, on Gemini 4 Hydrogen, in an invented store. The interval here counts each of the 40 runs as a "
                    "task. The case study's, 27% to 38% saved, resamples the 20 tickets.")


@dataclass(frozen=True)
class Page:
    path: str                   # where it is served, from the site's root
    meta: dict[str, str]
    body: str

    @property
    def listed(self) -> bool:
        return self.meta.get("unlisted") != "yes"

    @property
    def url(self) -> str:
        return SITE_URL + re.sub(r"(^|/)index\.html$", r"\1", self.path)

    @property
    def root(self) -> str:
        """The way back to the site's root. The page for unknown addresses is served at any depth, so its
        links start from the domain."""
        return "../" * self.path.count("/") if self.listed else urlparse(SITE_URL).path


def read_page(path: Path) -> Page:
    head, _, body = path.read_text("utf-8").partition("\n---\n")
    meta = dict(line.split(": ", 1) for line in head.splitlines())
    return Page(path.relative_to(SRC / "pages").as_posix(), meta, body.strip("\n"))


def fill(template: str, values: dict[str, str], where: str) -> str:
    def value(match: re.Match[str]) -> str:
        if match[1] not in values:
            raise SystemExit(f"{where}: nothing to put in {match[0]}")
        return values[match[1]]
    return re.sub(r"\{\{([\w-]+)\}\}", value, template)


def text(value: str) -> str:
    """Page text for an element or a double-quoted attribute."""
    return escape(value, quote=False).replace('"', "&quot;")


# Files the pages load ------------------------------------------------------------------------

def package_files() -> dict[str, bytes]:
    """cost-profiler's source by its path in the archive, with the same line ends on every system."""
    source = PROFILER / "src"
    return {path.relative_to(source).as_posix(): path.read_text("utf-8").encode()
            for path in sorted((source / "cost_profiler").rglob("*")) if path.suffix in (".py", ".json")}


def package_zip(contents: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in contents.items():
            info = zipfile.ZipInfo(name)      # dated 1980, so the archive depends on its contents only
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, data, compresslevel=9)
    return buffer.getvalue()


def stylesheet() -> str:
    css = (SRC / "assets/styles.css").read_text("utf-8")
    marker = "/* {{graph rules}} */"
    assert css.count(marker) == 1, "styles.css: no place for the graph rules"
    return css.replace(marker, f"/* From cost-profiler's html_page.py */{FLAME_CSS}{INTERVAL_CSS}")


def versioned(name: str, contents: bytes) -> str:
    """The file's address with its version in it, so nobody runs a new page on an old, cached file."""
    return f"{name}?v={hashlib.sha256(contents).hexdigest()[:10]}"


# Pages ---------------------------------------------------------------------------------------

def structured_data(page: Page) -> str:
    kind = page.meta.get("schema")
    if kind is None:
        return ""
    data = {"@context": "https://schema.org", "@type": kind, "url": page.url}
    image = SITE_URL + "og.png"
    if kind == "ProfessionalService":
        data |= {"name": "Lowburn", "image": image, "description": page.meta["description"]}
    elif kind == "Article":
        data |= {"headline": page.meta["headline"], "image": image, "inLanguage": "en", "author": ORGANIZATION, "publisher": ORGANIZATION}
    else:
        data |= {"name": page.meta["headline"], "description": page.meta["description"], "inLanguage": "en", "publisher": ORGANIZATION}
    if kind == "WebApplication":
        data |= {"applicationCategory": "DeveloperApplication", "operatingSystem": "Any",
                 "browserRequirements": "Requires JavaScript and WebAssembly", "isAccessibleForFree": True}
    return f'\n  <script type="application/ld+json">{json.dumps(data)}</script>'


def security_policy(html: str) -> str:
    """For the page that visitors give their logs to: which addresses the browser may contact from it."""
    inline = re.findall(r"<script>(.*?)</script>", html, re.S)
    hashes = " ".join(f"'sha256-{base64.b64encode(hashlib.sha256(code.encode()).digest()).decode()}'" for code in inline)
    policy = {
        "default-src": "'none'",
        "script-src": f"'self' {hashes} 'wasm-unsafe-eval' blob: {RUNTIME}",
        "worker-src": "blob:",
        "connect-src": f"'self' {RUNTIME}",
        "style-src": "'self' 'unsafe-inline' https://fonts.googleapis.com",
        "font-src": "https://fonts.gstatic.com",
        "img-src": "'self'",
        "frame-src": "blob:",
        "base-uri": "'none'",
        "form-action": "'none'",
    }
    content = "; ".join(f"{name} {value}" for name, value in policy.items())
    return f'\n  <meta http-equiv="Content-Security-Policy" content="{content}">'


def render(page: Page, layout: str, slots: dict[str, str], assets: dict[str, str]) -> str:
    meta = page.meta
    values = {**slots, "root": page.root, "contact_link": meta.get("contact_link", ""),
              **{name: text(meta[name]) for name in ("contact_title", "contact_text") if name in meta}}
    if "contact_title" in meta:
        values["contact"] = fill((SRC / "contact.html").read_text("utf-8"), values, "contact.html")
    body = fill(page.body, values, page.path)
    head = structured_data(page)
    head += f'\n  <link rel="canonical" href="{page.url}">' if page.listed else '\n  <meta name="robots" content="noindex">'
    if meta.get("script") == "profile":
        head += (f'\n  <script src="{assets["profile.js"]}" data-worker="{assets["profile-worker.js"]}" '
                 f'data-archive="{assets["cost_profiler.zip"]}" data-runtime="{RUNTIME}" defer></script>')
    here = next((name for start, name in PLACES.items() if page.path.startswith(start)), None)
    current = ' aria-current="page"' if page.path in PLACES or page.path == "guides/index.html" else ' aria-current="true"'
    values |= {name: text(meta[name]) for name in ("title", "description", "og_title", "og_description", "type")}
    values |= {f"here_{name}": current if name == here else "" for name in PLACES.values()}
    values |= {"url": page.url, "site": SITE_URL, "mark": MARK, "head": head, "body": body, "csp": "", "menu_script": MENU_SCRIPT,
               "stylesheet": assets["styles.css"]}
    html = fill(layout, values, "layout.html")
    if meta.get("script") == "profile":
        html = html.replace('<meta charset="utf-8">', '<meta charset="utf-8">' + security_policy(html), 1)
    return html


def statement() -> str:
    """The case study's free fixes as the savings statement a client gets."""
    table = load_price_table(None)
    before, after = (build_profile(list(figures.records(name)), table) for name in (figures.BEFORE, figures.AFTER))
    html = render_compare_html(
        compare(before, after), title="Sample savings statement: the case study's free fixes", notice=STATEMENT_NOTICE,
        home=("./", "Lowburn"), web_fonts=True,
        description=("A sample savings statement: cost per completed task before and after the free fixes in "
                     "the case study, with its 95% interval and what changed spend."),
        canonical=SITE_URL + "sample-statement.html")
    return html.replace("<title>", ICON + "<title>", 1)


def sitemap(paths: list[str]) -> str:
    entries = "".join(f"  <url><loc>{url}</loc></url>\n" for url in paths)
    return ('<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
            f"{entries}</urlset>\n")


def outputs() -> dict[str, bytes]:
    """Every file of the site by its path, except og.png."""
    sample_log = PROFILER / "examples/sample_requests.jsonl"
    sample = figures.Sample(sample_log)
    slots = {
        "hero_graph": figures.hero_graph(), "proof_intervals": figures.proof_intervals(), **figures.leaks(sample),
        "case_graph": figures.case_graph(), "case_tickets": figures.case_tickets(), "case_table": figures.case_table(),
        "caching_chart": figures.caching_chart(), "reasoning_interval": figures.reasoning_interval(),
        "guide_graph": sample.graph(), "guide_writes": sample.writes(), "runtime_size": RUNTIME_SIZE,
    }
    package = package_files()
    texts = {"styles.css": stylesheet(), **{name: (SRC / "assets" / name).read_text("utf-8") for name in ("profile.js", "profile-worker.js")}}
    assets = {name: versioned(name, content.encode()) for name, content in texts.items()}
    assets["cost_profiler.zip"] = versioned("cost_profiler.zip", b"".join(name.encode() + data for name, data in package.items()))

    pages = [read_page(path) for path in sorted((SRC / "pages").rglob("*.html"))]
    layout = (SRC / "layout.html").read_text("utf-8")
    texts |= {page.path: render(page, layout, slots, assets) for page in pages}
    texts |= {"sample-report.html": make_sample.site_page(sample_log), "sample-statement.html": statement(),
              "favicon.svg": (SRC / "assets/favicon.svg").read_text("utf-8"),
              "robots.txt": f"User-agent: *\nAllow: /\n\nSitemap: {SITE_URL}sitemap.xml\n",
              "samples/helpdesk-revenue.csv": sample_log.with_name("sample_revenue.csv").read_text("utf-8")}
    texts |= {f"samples/{name}.jsonl": (figures.DATA / f"{name}.jsonl").read_text("utf-8") for name in (figures.BEFORE, figures.AFTER)}
    samples = [SITE_URL + name for name in ("sample-report.html", "sample-statement.html")]
    texts["sitemap.xml"] = sitemap(sorted([page.url for page in pages if page.listed] + samples))
    return {**{name: content.encode() for name, content in texts.items()},
            "cost_profiler.zip": package_zip(package),
            "samples/helpdesk.jsonl.gz": gzip.compress(sample_log.read_text("utf-8").encode(), mtime=0)}


def main() -> None:
    built = outputs()
    for name, content in built.items():
        path = SITE / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    kept = {*built, "og.png"}
    extra = sorted(p.relative_to(SITE).as_posix() for p in SITE.rglob("*") if p.is_file() and p.relative_to(SITE).as_posix() not in kept)
    print(f"wrote {len(built)} files to {SITE}")
    if extra:
        print("not part of the site any more:", ", ".join(extra))


if __name__ == "__main__":
    main()
