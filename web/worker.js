// Runs the omni WebAssembly build off the page's main thread.
// Messages in:  {type: "init", build, cancel}  {type: "load", files, options}  {type: "run", request}
// Messages out: {event: "ready"|"loaded"|"result"|"error"|"token"|"progress"|"log", data}
"use strict";

let api = null;

async function init(build, cancel) {
  self.omniCancel = cancel ? new Int32Array(cancel) : null;
  const { default: createModule } = await import(`./${build}.js`);
  const mod = await createModule({
    print: (t) => postMessage({ event: "log", data: { level: 2, text: t } }),
    printErr: (t) => postMessage({ event: "log", data: { level: 1, text: t } }),
  });
  const call = (name, ...args) => {
    const ptr = mod.ccall(name, "number", args.map(() => "string"), args);
    const text = mod.UTF8ToString(ptr);
    mod.ccall("omni_web_free", null, ["number"], [ptr]);
    return JSON.parse(text);
  };
  mod.ccall("omni_web_init", null, ["number"], [1]);
  api = { mod, call, mounted: false };
}

// The picked files are mounted read-only: they are read in place, not copied up front.
function mount(files) {
  const FS = api.mod.FS;
  if (api.mounted) FS.unmount("/models");
  try { FS.mkdir("/models"); } catch {}
  FS.mount(api.mod.WORKERFS || FS.filesystems.WORKERFS, { files }, "/models");
  api.mounted = true;
}

// Timings and thread-pool state go to the page console when the page asks for them.
function trace(text) {
  if (!self.omniTrace) return;
  const pt = api?.mod?.PThread;
  const pool = pt ? ` [threads idle ${pt.unusedWorkers?.length}, busy ${pt.runningWorkers?.length}]` : "";
  postMessage({ event: "log", data: { level: 0, text: `worker ${Date.now() % 1000000} ${text}${pool}` } });
}

self.onmessage = async (e) => {
  const m = e.data;
  if (m.trace !== undefined) self.omniTrace = m.trace;
  trace("got " + m.type);
  try {
    if (m.type === "init") {
      await init(m.build, m.cancel);
      postMessage({ event: "ready", data: {} });
    } else if (m.type === "load") {
      mount(m.files);
      // The model is the first file that is not a projector, which is found next to it.
      const main = m.files.find((f) => !/mmproj/i.test(f.name)) || m.files[0];
      const r = api.call("omni_web_load", "/models/" + main.name, JSON.stringify(m.options || {}));
      if (r.error) throw new Error(r.error);
      r.path = main.name;
      trace("loaded");
      postMessage({ event: "loaded", data: r });
    } else if (m.type === "run") {
      trace("run starts");
      const r = api.call("omni_web_run", JSON.stringify(m.request));
      trace("run ends");
      if (r.error) throw new Error(r.error);
      postMessage({ event: "result", data: r });
    }
  } catch (err) {
    postMessage({ event: "error", data: { message: String(err.message || err) } });
  }
};
