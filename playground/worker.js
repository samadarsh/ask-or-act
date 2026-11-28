// The playground's Python side: Pyodide (CPython compiled to WebAssembly) in a Web
// Worker, so the page stays responsive while the bootstrap runs.
//
// app.js starts this file from a blob: URL, so it inherits the page's
// Content-Security-Policy: it can load code only from the pinned Pyodide on jsDelivr
// and fetch only that and the pinned ask-or-act wheel. Your files never leave the tab.

let py = null;
let entry = null;

async function sha256(buffer) {
  const digest = await crypto.subtle.digest("SHA-256", buffer);
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

async function init({ pyodideUrl, wheel, entrySource }) {
  importScripts(pyodideUrl + "pyodide.js");
  progress("Starting Python (Pyodide)…");
  py = await loadPyodide({ indexURL: pyodideUrl });
  progress("Loading numpy…");
  const failed = [];
  await py.loadPackage(["numpy", "micropip"], { errorCallback: (m) => failed.push(m) });
  if (failed.length) throw new Error("loading numpy failed: " + failed.join("; "));

  progress(`Downloading ask-or-act ${wheel.version}…`);
  const response = await fetch(wheel.url, { cache: "no-store" });
  if (!response.ok) throw new Error(`wheel download failed: HTTP ${response.status}`);
  const bytes = await response.arrayBuffer();
  const got = await sha256(bytes);
  if (got !== wheel.sha256) {
    throw new Error(`the wheel's sha256 is ${got}, expected ${wheel.sha256}; not installing it`);
  }
  const path = "/tmp/" + wheel.url.split("/").pop();
  py.FS.writeFile(path, new Uint8Array(bytes));
  const micropip = py.pyimport("micropip");
  await micropip.install("emfs:" + path, { deps: false }); // numpy is Pyodide's own

  py.FS.mkdirTree("/home/pyodide/playground");
  py.FS.writeFile("/home/pyodide/playground/playground_entry.py", entrySource);
  py.runPython("import sys; sys.path.insert(0, '/home/pyodide/playground')");
  entry = py.pyimport("playground_entry");
  py.FS.mkdirTree("/work");
  return { version: entry.version() };
}

function toJs(result) {
  const out = result.toJs({ dict_converter: Object.fromEntries });
  result.destroy();
  return out;
}

const handlers = {
  init,
  demo: ({ seed, overconfidence, alpha }) => toJs(entry.run_demo("/work", seed, overconfidence, alpha)),
  file: ({ name, data, alpha }) => toJs(entry.run_file("/work", name, new Uint8Array(data), alpha)),
};

function progress(text) {
  self.postMessage({ type: "progress", text });
}

self.onmessage = async (event) => {
  const { id, type, args } = event.data;
  try {
    const result = await handlers[type](args);
    self.postMessage({ id, ok: true, result });
  } catch (err) {
    self.postMessage({ id, ok: false, error: String(err && err.message ? err.message : err) });
  }
};
