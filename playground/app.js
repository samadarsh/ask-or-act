// The playground page: controls, the terminal pane and the report frame.
// Python runs in worker.js; this file only sends it settings and shows the results.
"use strict";

const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.7/full/";
const $ = (id) => document.getElementById(id);

let worker = null;
let nextId = 1;
const pending = new Map();
let busy = false;
let queued = null; // the latest request that arrived while busy (older ones are dropped)
let lastReport = null;
let lastCsv = null;
let mode = "demo";

function setStatus(text, error = false) {
  const s = $("status");
  s.textContent = text;
  s.classList.toggle("error", error);
}

function call(type, args) {
  const id = nextId++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    worker.postMessage({ id, type, args });
  });
}

async function startWorker() {
  // From a blob: URL so the worker inherits this page's Content-Security-Policy.
  const [code, entrySource, wheel] = await Promise.all([
    fetch("worker.js").then((r) => r.text()),
    fetch("entry.py").then((r) => r.text()),
    fetch("wheel.json").then((r) => r.json()),
  ]);
  wheel.url = new URL(wheel.url, location.href).href;
  worker = new Worker(URL.createObjectURL(new Blob([code], { type: "text/javascript" })));
  worker.onmessage = (event) => {
    const msg = event.data;
    if (msg.type === "progress") return setStatus(msg.text);
    const p = pending.get(msg.id);
    pending.delete(msg.id);
    if (msg.ok) p.resolve(msg.result);
    else p.reject(new Error(msg.error));
  };
  worker.onerror = (event) => setStatus("The Python worker failed: " + event.message, true);
  const info = await call("init", { pyodideUrl: PYODIDE, wheel, entrySource });
  $("versions").textContent = `ask-or-act ${info.version}, Pyodide 314.0.7.`;
}

function render(result) {
  const out = $("out");
  out.replaceChildren();
  for (const step of result.steps) {
    const cmd = document.createElement("span");
    cmd.className = "cmd";
    cmd.textContent = step.cmd + "\n";
    out.append(cmd, document.createTextNode(step.output + "\n"));
  }
  out.scrollTop = 0;
  out.dataset.renders = String(Number(out.dataset.renders || 0) + 1); // for the browser check
  lastReport = result.report || null;
  lastCsv = result.csv || null;
  $("frame").srcdoc = lastReport || "<p style='font:14px system-ui;padding:16px'>No report: see the terminal.</p>";
  $("dl-report").disabled = !lastReport;
  $("dl-csv").disabled = !lastCsv;
}

function settings() {
  return {
    seed: Math.max(0, Math.min(999999, parseInt($("seed").value, 10) || 0)),
    overconfidence: parseFloat($("k").value),
    alpha: Math.round(parseFloat($("alpha").value) * 100) / 100,
  };
}

async function run(request) {
  if (busy) {
    queued = request;
    return;
  }
  busy = true;
  $("out").classList.add("busy");
  const t0 = performance.now();
  try {
    setStatus("Running…");
    const result = await call(request.type, request.args);
    render(result);
    const seconds = ((performance.now() - t0) / 1000).toFixed(1);
    setStatus(`Done in ${seconds} s, in your browser.`);
  } catch (err) {
    setStatus(err.message, true);
  } finally {
    busy = false;
    $("out").classList.remove("busy");
    if (queued) {
      const next = queued;
      queued = null;
      run(next);
    }
  }
}

function runDemo() {
  mode = "demo";
  $("back").hidden = true;
  run({ type: "demo", args: settings() });
}

let timer = null;
function soon(fn) {
  clearTimeout(timer);
  timer = setTimeout(fn, 250);
}

function download(name, text, type) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function wire() {
  $("k").addEventListener("input", () => {
    $("k-out").textContent = $("k").value;
    soon(runDemo);
  });
  $("alpha").addEventListener("input", () => {
    $("alpha-out").textContent = parseFloat($("alpha").value).toFixed(2);
    soon(mode === "demo" ? runDemo : rerunFile);
  });
  $("seed").addEventListener("change", runDemo);
  $("file").addEventListener("change", rerunFile);
  $("back").addEventListener("click", () => {
    $("file").value = "";
    runDemo();
  });
  $("dl-report").addEventListener("click", () => download("report.html", lastReport, "text/html"));
  $("dl-csv").addEventListener("click", () => download("support-tickets.csv", lastCsv, "text/csv"));
}

async function rerunFile() {
  const file = $("file").files[0];
  if (!file) return runDemo();
  if (file.size > 50 * 1024 * 1024) return setStatus("That file is over 50 MB; try a sample.", true);
  mode = "file";
  $("back").hidden = false;
  const data = await file.arrayBuffer();
  run({ type: "file", args: { name: file.name, data, alpha: settings().alpha } });
}

(async () => {
  wire();
  try {
    await startWorker();
  } catch (err) {
    setStatus("Could not start Python in this browser: " + err.message, true);
    return;
  }
  for (const id of ["k", "alpha", "seed", "file"]) $(id).disabled = false;
  runDemo();
})();
