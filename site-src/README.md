# The website's source

`build.py` writes the site into [`../site`](../site). That folder is committed, and GitHub Pages serves
it as it is.

```bash
pip install -e "cost-profiler[dev]"     # once, from the repo's root; Python 3.11 or later
python site-src/build.py                # about two seconds
python -m pytest -q site-src            # checks the result
python -m http.server 8765 -d site      # http://localhost:8765
```

Build after any change here or in `cost-profiler/src`: cost-profiler draws the graphs, the sample report and
the sample statement, and the profiler page carries a packed copy of it. The Tests workflow fails when
`site/` is not what its source builds. A push to `main` that changes `site/` publishes it.

| Path | What it is |
|---|---|
| `pages/` | One file per page: `name: value` lines, a line of three dashes, and the HTML of the page's main part. `{{name}}` takes a value from those lines or from `slots` in `build.py`; an unknown name stops the build. |
| `layout.html`, `contact.html` | The header, footer and closing section that pages share. |
| `figures.py` | The graphs and tables whose numbers are computed from the logs. |
| `assets/` | The stylesheet, with the design rules at its top, the icon, and the profiler page's scripts. |
| `data/` | The case study's request logs. |
| `og.html` | The picture that links to the site show. |
| `test_site.py` | The checks: links and anchors, the case study's numbers against [`RESULTS.md`](../agent-cost-demo/RESULTS.md), what the profiler page may contact, and the packed profiler on the samples. |

## The case study's data

`data/` holds the 316 requests of one measured run of [`agent-cost-demo`](../agent-cost-demo), made on
2026-12-16: 20 support tickets, twice each, before the fixes, after them, and with less reasoning. Each line has the
time, the model, the ticket, its outcome and the token counts. The store is invented, and there are no
prompts, replies or response ids in the files. The run itself stays out of the repository;
`export_case_study.py` copies these fields out of it.

## The profiler page

`profile.html` runs cost-profiler in the visitor's browser with [Pyodide](https://pyodide.org), Python
compiled to WebAssembly. The log is read in the tab and is not sent anywhere. `build.py` writes a content
security policy into the page that lets it contact this site, jsDelivr (for Pyodide and pydantic) and Google
Fonts, and nothing else.

`RUNTIME` in `build.py` names the Pyodide version, and `RUNTIME_SIZE` is the download the page announces
for a first visit. On 2026-12-22 the profiler transferred 8.3 MB with an empty cache, added up from Chrome's
network log: 8.1 MB from jsDelivr, the rest its own archive and the font. Measure it again after changing
`RUNTIME`. After the download, a log takes about a second per megabyte.

## The link picture

`site/og.png` is the one file `build.py` does not write, since drawing it takes a browser. The widths in
`og.html` are the case study's. After changing it, run this from the repo's root, with the path to your Chrome:

```bash
chrome --headless --hide-scrollbars --user-data-dir="$(mktemp -d)" --window-size=1200,630 \
  --screenshot="$PWD/site/og.png" "$PWD/site-src/og.html"
```
