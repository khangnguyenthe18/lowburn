// Runs cost-profiler in the tab, through Pyodide. profile.js starts this from a blob: address, which makes the
// browser hold it to the page's own list of allowed addresses.
let python, profiler;

async function load({ runtime, archive }) {
  const { loadPyodide } = await import(`${runtime}pyodide.mjs`);
  python = await loadPyodide({ indexURL: runtime });
  await python.loadPackage("pydantic", { messageCallback: () => {} });
  const response = await fetch(archive, { signal: AbortSignal.timeout(60_000) });
  if (!response.ok) throw new Error(`${archive}: HTTP ${response.status}`);
  python.unpackArchive(await response.arrayBuffer(), "zip", { extractDir: "/lib/profiler" });
  python.runPython('import os, sys\nsys.path.insert(0, "/lib/profiler")\nos.makedirs("/log")\nos.chdir("/log")');
  profiler = python.pyimport("cost_profiler.webapp");
  return { ready: true };
}

/** files: [{ path, bytes }], paths as in argv, which is the command line's. Returns { html, markdown } or { error }. */
function profile({ argv, files }) {
  for (const { path, bytes } of files) {
    const full = `/log/${path}`;
    python.FS.mkdirTree(full.slice(0, full.lastIndexOf("/")));
    python.FS.writeFile(full, new Uint8Array(bytes));
  }
  try {
    const result = profiler.run(python.toPy(argv));
    try { return result.toJs({ dict_converter: Object.fromEntries }); } finally { result.destroy(); }
  } finally {
    for (const { path } of files) python.FS.unlink(`/log/${path}`);
  }
}

onmessage = async ({ data }) => {
  try {
    postMessage(data.load ? await load(data.load) : profile(data.profile));
  } catch (error) {
    const lines = String(error.message ?? error).trim().split("\n");
    const outOfMemory = /MemoryError|out of memory|allocation failed/i.test(String(error));
    postMessage({ failed: data.load ? "load" : outOfMemory ? "memory" : "crashed", detail: lines[lines.length - 1] });
  }
};
