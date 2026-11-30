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
  // The WebGPU build suspends while the GPU works (JSPI), so its calls return promises.
  const suspends = /gpu/.test(build);
  const call = async (name, ...args) => {
    const ptr = await mod.ccall(name, "number", args.map(() => "string"), args, suspends ? { async: true } : undefined);
    // In the 64-bit build pointers arrive as BigInt.
    const text = mod.UTF8ToString(Number(ptr));
    mod.ccall("omni_web_free", null, ["number"], [ptr]);
    return JSON.parse(text);
  };
  mod.ccall("omni_web_init", null, ["number"], [1]);
  api = { mod, call, mounted: false };
  cacheReads(mod.WORKERFS || mod.FS.filesystems.WORKERFS);
}

// WORKERFS asks the browser for every read separately, and model loaders make hundreds of
// thousands of small reads. That is slow, and enough of them crashed Chromium's IO thread.
// Reading in 8 MB chunks and serving small reads from the last chunk fixes both.
function cacheReads(fs) {
  const reader = new FileReaderSync();
  const CHUNK = 8 << 20;
  fs.stream_ops.read = function (stream, buffer, offset, length, position) {
    const file = stream.node.contents;
    const pos = Number(position), want = Number(length), into = Number(offset);
    if (pos >= file.size) return 0;
    let done = 0;
    while (done < want && pos + done < file.size) {
      const at = pos + done;
      const start = Math.floor(at / CHUNK) * CHUNK;
      let cache = stream.node.omniChunk;
      if (!cache || cache.start !== start) {
        const bytes = new Uint8Array(reader.readAsArrayBuffer(file.slice(start, Math.min(start + CHUNK, file.size))));
        cache = stream.node.omniChunk = { start, bytes };
      }
      const from = at - start;
      const n = Math.min(want - done, cache.bytes.length - from);
      buffer.set(cache.bytes.subarray(from, from + n), into + done);
      done += n;
    }
    return done;
  };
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
      const r = await api.call("omni_web_load", "/models/" + main.name, JSON.stringify(m.options || {}));
      if (r.error) throw new Error(r.error);
      r.path = main.name;
      trace("loaded");
      postMessage({ event: "loaded", data: r });
    } else if (m.type === "run") {
      trace("run starts");
      const r = await api.call("omni_web_run", JSON.stringify(m.request));
      trace("run ends");
      if (r.error) throw new Error(r.error);
      postMessage({ event: "result", data: r });
    }
  } catch (err) {
    postMessage({ event: "error", data: { message: String(err.message || err) } });
  }
};
