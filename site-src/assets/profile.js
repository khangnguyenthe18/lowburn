// The profiler page. cost-profiler itself runs in profile-worker.js; this takes the visitor's files, says what is
// happening, and shows the finished report. Nothing here sends anything: the only requests are for the site's own files.
"use strict";

(() => {
  const { worker: WORKER, archive: ARCHIVE, runtime: RUNTIME } = document.currentScript.dataset;
  const MEGABYTE = 1_000_000;
  const TAKES_A_WHILE = 5 * MEGABYTE;
  const TIMEOUT = 60_000;             // ms, for this site's own small files

  const MODES = {
    report: {
      title: "LLM cost profile",
      options: "Add a title or your revenue first",
      sampleName: "Try it on a sample log",
      sampleNote: " of a helpdesk product, invented for this.",
      sample: { title: "Sample: a helpdesk product's LLM spend", log: ["helpdesk.jsonl.gz"], revenue: ["helpdesk-revenue.csv"] },
    },
    compare: {
      title: "Savings statement",
      options: "Add a title first",
      sampleName: "Try it on the case study's logs",
      sampleNote: ", the same tickets before and after its fixes.",
      sample: { title: "Sample: the case study's free fixes", before: ["case-study-before.jsonl"], after: ["case-study-after.jsonl"] },
    },
  };
  const BY_COMMAND_LINE = '<a href="#cli-title">run the same profiler from the command line</a>';
  const FAILURES = {
    input: { title: "This log could not be profiled", help: 'Each row needs a model and token counts. <a href="#reads-title">See what the profiler reads</a>.' },
    file: { title: "That file could not be opened", help: "If it is a folder, open it and choose the files inside." },
    load: {
      title: "The profiler could not be loaded",
      text: "Your browser could not get it from this site or from cdn.jsdelivr.net. You may be offline, or a company network or a content blocker may be in the way.",
      help: `Try again, or ${BY_COMMAND_LINE}.`,
    },
    memory: { title: "This log is too big for a browser tab", text: "The tab ran out of memory.", help: `Split the log, or ${BY_COMMAND_LINE}, which can use all of your computer's memory.` },
    crashed: {
      title: "The profiler stopped on this log",
      help: 'That is a fault in the profiler, not in your log. Please <a href="https://github.com/khangnguyenthe18/lowburn/issues">report it</a> with the message above, and without the log.',
    },
  };

  const $ = (id) => document.getElementById(id);
  const slots = [...document.querySelectorAll(".slot")];
  const inUse = () => slots.filter((slot) => !slot.hidden);
  const mode = () => $("form").elements.mode.value;

  class Failure extends Error {
    constructor(kind, detail = "") { super(detail); this.kind = kind; }
  }

  // The worker -------------------------------------------------------------------------------

  let engine = null;

  /** Starts the worker and loads the profiler into it. It then stays for the next log. */
  function startEngine() {
    let worker = null, waiting = null, stopped = null;
    const ask = (message, transfer = []) => new Promise((resolve, reject) => {
      waiting = { resolve, reject };
      worker.postMessage(message, transfer);
    });
    const load = async () => {
      const response = await fetch(WORKER, { signal: AbortSignal.timeout(TIMEOUT) });
      if (!response.ok) throw new Failure("load", `${WORKER}: HTTP ${response.status}`);
      const code = new Blob([await response.text()], { type: "text/javascript" });
      if (stopped) throw stopped;
      worker = new Worker(URL.createObjectURL(code), { type: "module" });
      worker.onmessage = ({ data }) => (data.failed ? waiting.reject(new Failure(data.failed, data.detail)) : waiting.resolve(data));
      worker.onerror = (event) => waiting.reject(new Failure("crashed", event.message));
      await ask({ load: { runtime: RUNTIME, archive: new URL(ARCHIVE, location.href).href } });
    };
    const self = {
      loaded: false,
      stop(reason) {
        stopped = reason;
        worker?.terminate();
        waiting?.reject(reason);
        if (engine === self) engine = null;
      },
      run: (message, transfer) => self.ready.then(() => ask(message, transfer)),
    };
    self.ready = load().then(() => { self.loaded = true; }, (error) => {
      if (engine === self) engine = null;          // so the next try starts from the beginning
      worker?.terminate();
      throw error instanceof Failure ? error : new Failure("load", String(error));
    });
    return self;
  }

  // What the page shows ----------------------------------------------------------------------

  let clock = 0;

  function show(state) {
    $("slots").hidden = state === "working";
    $("slots").classList.toggle("failing", state === "failed");
    $("status").hidden = state !== "working";
    $("failed").hidden = state !== "failed";
    $("under").inert = state === "working";
    for (const input of $("form").elements.mode) input.disabled = state === "working";
    clearInterval(clock);
    if (state !== "working") return;
    const begun = performance.now();
    $("status-time").textContent = "";
    clock = setInterval(() => { $("status-time").textContent = `${Math.round((performance.now() - begun) / 1000)} s`; }, 1000);
  }

  const say = (message) => { $("status-text").textContent = message; };

  function fail({ kind = "crashed", message }) {
    if (kind === "cancelled") return show("idle");
    const { title, text, help } = FAILURES[kind];
    if (text && message) console.warn(message);
    $("failed-title").textContent = title;
    $("failed-text").textContent = text ?? message;
    $("failed-help").innerHTML = help;             // one of the texts above, never a message
    show("failed");
  }

  const size = (files) => files.reduce((sum, file) => sum + file.size, 0);
  const megabytes = (bytes) => (bytes < MEGABYTE / 10 ? `${Math.max(1, Math.round(bytes / 1000))} KB` : `${(bytes / MEGABYTE).toFixed(bytes < 10 * MEGABYTE ? 1 : 0)} MB`);
  const named = (files) => (files.length === 1 ? files[0].name : `${files.length} files`);

  function setSlot(slot, files) {
    slot.files = files;
    const [name, note] = [slot.querySelector("b"), slot.querySelector("small")];
    slot.words ??= [name.textContent, note.textContent];
    slot.classList.toggle("filled", files !== null);
    name.textContent = files ? named(files) : slot.words[0];
    note.textContent = files ? `${slot.words[0].startsWith("Drop") ? "" : `${slot.words[0]}, `}${megabytes(size(files))}` : slot.words[1];
  }

  function setMode() {
    const { title, options, sampleName, sampleNote } = MODES[mode()];
    for (const slot of slots) {
      slot.hidden = (slot.dataset.slot === "log") !== (mode() === "report");
      if (slot.hidden) setSlot(slot, null);
    }
    $("title").placeholder = title;
    $("options-title").textContent = options;
    $("sample").textContent = sampleName;
    $("sample-note").textContent = sampleNote;
    $("revenue-field").hidden = mode() !== "report";
    show("idle");
  }

  // One run ----------------------------------------------------------------------------------

  /** The command line for these files: { log | before and after: [File], revenue: [File], title }. */
  function commandLine(chosen) {
    const files = new Map();
    const place = (folder) => (file) => {
      let path = `${folder}${file.name}`;
      for (let n = 2; files.has(path); n++) path = `${folder}${n}/${file.name}`;    // same name, other folder
      files.set(path, file);
      return path.startsWith("-") ? `./${path}` : path;                             // a name, not an option
    };
    const argv = chosen.log ? ["report", ...chosen.log.map(place(""))]
      : ["compare", "--before", ...chosen.before.map(place("before/")), "--after", ...chosen.after.map(place("after/"))];
    if (chosen.revenue?.length) argv.push("--revenue", ...chosen.revenue.map(place("revenue/")));
    return { argv: [...argv, `--title=${chosen.title}`], files };
  }

  async function read(file) {
    try {
      return await file.arrayBuffer();
    } catch (error) {
      throw error instanceof RangeError ? new Failure("memory") : new Failure("file", `${file.name}: ${error.message}`);
    }
  }

  async function profile(chosen) {
    const logs = chosen.log ?? [...chosen.before, ...chosen.after];
    show("working");
    try {
      engine ??= startEngine();
      const current = engine;
      if (!current.loaded) say("Loading the profiler. Your browser keeps it for next time.");
      const { argv, files } = commandLine(chosen);
      const contents = [];
      for (const [path, file] of files) contents.push({ path, bytes: await read(file) });
      await current.ready;
      say(`Reading ${named(logs)}${size(logs) > TAKES_A_WHILE ? ` (${megabytes(size(logs))}), at about a second per megabyte.` : ""}`);
      const result = await current.run({ profile: { argv, files: contents } }, contents.map(({ bytes }) => bytes));
      if (result.error) throw new Failure("input", result.error);
      show("idle");
      openReport({ ...result, title: chosen.title, name: chosen.log ? named(logs) : `${named(chosen.before)} and ${named(chosen.after)}` }, true);
    } catch (error) {
      fail(error);
    }
  }

  function choose(slot, files) {
    if (!files.length || !$("status").hidden) return;
    setSlot(slot, [...files]);
    if (!inUse().every((each) => each.files)) return;
    profile({
      ...Object.fromEntries(inUse().map((each) => [each.dataset.slot, each.files])),
      revenue: mode() === "report" ? [...$("revenue").files] : [],
      title: $("title").value.trim() || MODES[mode()].title,
    });
  }

  async function profileSample() {
    const { title, ...parts } = MODES[mode()].sample;
    const chosen = { title };
    show("working");
    say("Getting the sample");
    try {
      for (const [part, names] of Object.entries(parts)) {
        chosen[part] = await Promise.all(names.map(async (name) => {
          const response = await fetch(`samples/${name}`, { signal: AbortSignal.timeout(TIMEOUT) });
          if (!response.ok) throw new Failure("load", `${name}: HTTP ${response.status}`);
          return new File([await response.blob()], name);
        }));
      }
    } catch (error) {
      return fail(error instanceof Failure ? error : new Failure("load", String(error)));
    }
    return profile(chosen);
  }

  // The finished report ----------------------------------------------------------------------

  let report = null;          // kept while the visitor goes back and forward
  let addresses = [];

  const address = (contents, type) => {
    addresses.push(URL.createObjectURL(new Blob([contents], { type })));
    return addresses.at(-1);
  };

  function openReport(next, isNew) {
    report = next;
    const file = next.title.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, "-").replace(/^-|-$/g, "") || "report";
    const save = (link, contents, type, extension) => {
      link.href = address(contents, type);
      link.download = `${file}.${extension}`;
    };
    save($("save-html"), next.html, "text/html", "html");
    save($("save-markdown"), next.markdown, "text/markdown", "md");
    // On this page the report is set in the site's typeface. The saved copy asks no one for a font.
    const fonts = document.querySelector('link[rel="stylesheet"][href^="https://fonts."]').outerHTML;
    const frame = document.createElement("iframe");      // a new one each time, so it leaves no history of its own
    frame.title = next.title;
    frame.setAttribute("sandbox", "");
    frame.src = address(next.html.replace("<title>", `${fonts}<title>`), "text/html");
    $("viewer").append(frame);
    $("viewer-name").textContent = next.name;
    $("viewer").hidden = false;
    document.body.classList.add("has-report");
    if (isNew) history.pushState({ report: true }, "");  // so the Back button returns to the form
    $("viewer-name").focus();
  }

  function closeReport() {
    if ($("viewer").hidden) return;
    addresses.splice(0).forEach((each) => URL.revokeObjectURL(each));
    $("viewer").querySelector("iframe").remove();
    $("viewer").hidden = true;
    document.body.classList.remove("has-report");
    for (const slot of slots) setSlot(slot, null);
  }

  // Events -----------------------------------------------------------------------------------

  for (const slot of slots) {
    const input = slot.querySelector("input");
    input.addEventListener("change", () => { const files = [...input.files]; input.value = ""; choose(slot, files); });
    slot.addEventListener("dragover", () => slot.classList.add("over"));
    slot.addEventListener("dragleave", () => slot.classList.remove("over"));
    slot.addEventListener("drop", (event) => { slot.classList.remove("over"); choose(slot, event.dataTransfer.files); });
  }
  // A file dropped beside the target would otherwise replace the page. With one target there is no doubt what it is for.
  addEventListener("dragover", (event) => event.preventDefault());
  addEventListener("drop", (event) => {
    event.preventDefault();
    if (mode() === "report" && !event.target.closest?.(".slot, #revenue")) choose(slots[0], event.dataTransfer.files);
  });

  $("form").addEventListener("change", (event) => { if (event.target.name === "mode") setMode(); });
  $("form").addEventListener("submit", (event) => event.preventDefault());
  $("sample").addEventListener("click", profileSample);
  $("cancel").addEventListener("click", () => { engine?.stop(new Failure("cancelled")); show("idle"); for (const slot of slots) setSlot(slot, null); });
  $("again").addEventListener("click", () => { closeReport(); report = null; history.replaceState(null, ""); });
  addEventListener("popstate", () => { if (history.state?.report && report) openReport(report, false); else closeReport(); });

  $("preload").addEventListener("click", async () => {
    $("preload").disabled = true;
    $("preload-note").textContent = "Loading.";
    try {
      engine ??= startEngine();
      await engine.ready;
      $("preload-note").textContent = "Loaded. You can disconnect now.";
    } catch {
      $("preload").disabled = false;
      $("preload-note").textContent = "It could not be loaded. Try again.";
    }
  });

  setMode();
  if (location.hash === "#sample-compare") {
    history.replaceState(null, "", location.pathname);
    $("form").elements.mode.value = "compare";
    setMode();
    profileSample();
  }
})();
