// The in-browser backend for index.html: models run in a worker, from files on this computer.
"use strict";

// memory64 lets models over 4 GB load; WebGPU makes them fast. Both are needed for the GPU build.
function memory64() {
  try {
    // (module (memory i64 1))
    return WebAssembly.validate(new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 5, 3, 1, 4, 1]));
  } catch { return false; }
}

async function gpuAdapter() {
  try { return !!(navigator.gpu && (await navigator.gpu.requestAdapter())); } catch { return false; }
}

window.omniWasmBackend = async function (ui) {
  if (!self.crossOriginIsolated) {
    ui.setStatus("This page needs cross-origin isolation for threads; reload once to enable it.", true);
  }
  let builds = { cpu: "omni-web" };
  try { builds = await (await fetch("builds.json")).json(); } catch {}
  // The WebGPU build also needs JSPI (WebAssembly.promising) to wait on the GPU.
  const useGpu = builds.gpu && memory64() && typeof WebAssembly.promising === "function" && (await gpuAdapter());
  const build = useGpu ? builds.gpu : builds.cpu;
  const cancel = self.crossOriginIsolated ? new SharedArrayBuffer(4) : null;
  const flag = cancel ? new Int32Array(cancel) : null;
  const worker = new Worker("worker.js");
  let pending = null;
  const listeners = new Set();
  worker.onmessage = (e) => {
    const { event, data } = e.data;
    if (window.omniTrace && event !== "log") console.warn(`omni: page ${Date.now() % 1000000} got ${event}`);
    if (event === "log") { if (data.level <= 1) console.warn("omni: " + data.text); return; }
    if (event === "token" || event === "progress") { for (const l of listeners) l(event, data); return; }
    if (pending) {
      const p = pending; pending = null;
      if (event === "error") p.reject(new Error(data.message)); else p.resolve(data);
    }
  };
  const ask = (message, transfer) => new Promise((resolve, reject) => {
    pending = { resolve, reject };
    worker.postMessage({ ...message, trace: !!window.omniTrace }, transfer || []);
  });
  ui.setStatus("starting the " + (useGpu ? "WebGPU" : "CPU") + " build…");
  await ask({ type: "init", build, cancel });
  ui.setStatus("Open a model file to begin (" + (useGpu ? "WebGPU" : "CPU") + ").");

  const backend = {
    kind: useGpu ? "webgpu" : "cpu",
    async load(files) {
      return ask({ type: "load", files: Array.from(files), options: window.omniLoadOptions || {} });
    },
    async run(body, onEvent, signal) {
      if (flag) Atomics.store(flag, 0, 0);
      const onAbort = () => { if (flag) Atomics.store(flag, 0, 1); };
      signal?.addEventListener("abort", onAbort);
      listeners.add(onEvent);
      try {
        return await ask({ type: "run", request: body });
      } finally {
        listeners.delete(onEvent);
        signal?.removeEventListener("abort", onAbort);
      }
    },
  };

  document.getElementById("pick").onclick = () => document.getElementById("pick-input").click();
  document.getElementById("pick-input").onchange = async (e) => {
    const files = Array.from(e.target.files);
    e.target.value = "";
    if (!files.length) return;
    ui.setStatus("loading " + files.map((f) => f.name).join(", ") + "…");
    try {
      ui.showModel(await backend.load(files));
      ui.setStatus("");
    } catch (err) {
      ui.setStatus(err.message, true);
    }
  };
  return backend;
};
