"""Python bindings for omni.cpp: run GGUF and ONNX models (and MLX folders on Apple silicon).

    import omni_cpp as omni
    with omni.Model("Qwen3-0.6B-Q4_K_M.gguf") as m:
        print(m.chat([{"role": "user", "content": "Hello"}]))
        for piece in m.chat([{"role": "user", "content": "Count to five"}], stream=True):
            print(piece, end="", flush=True)

The library is found through OMNI_LIB (a path to libomni), next to this package, or in the usual
system and Homebrew places. Build it with `cmake -B build -DOMNI_SHARED=ON && cmake --build build`.
"""
import ctypes
import ctypes.util
import json
import os
import queue
import sys
import threading
from pathlib import Path

__all__ = ["Model", "Output", "Result", "OmniError", "inspect", "version", "library_path"]

# ------------------------------------------------------------------------------ C declarations

OK, ERR_ARGUMENT, ERR_IO, ERR_FORMAT, ERR_UNSUPPORTED, ERR_LOAD, ERR_RUN, ERR_CANCELLED = range(8)
TEXT, JSON, FILE, IMAGE, AUDIO, VIDEO, TENSOR = range(1, 8)
EVENT_TOKEN, EVENT_PROGRESS, EVENT_AUDIO = 1, 2, 3
STATUS = {ERR_ARGUMENT: "argument", ERR_IO: "io", ERR_FORMAT: "format", ERR_UNSUPPORTED: "unsupported",
          ERR_LOAD: "load", ERR_RUN: "run", ERR_CANCELLED: "cancelled"}
DTYPES = {1: "float32", 2: "uint8", 3: "int8", 4: "uint16", 5: "int16", 6: "int32", 7: "int64", 9: "bool",
          10: "float16", 11: "float64", 12: "uint32", 13: "uint64"}


class _Value(ctypes.Structure):
    _fields_ = [("kind", ctypes.c_int), ("name", ctypes.c_char_p), ("data", ctypes.c_void_p),
                ("size", ctypes.c_size_t), ("width", ctypes.c_int), ("height", ctypes.c_int),
                ("channels", ctypes.c_int), ("frames", ctypes.c_int), ("sample_rate", ctypes.c_int),
                ("fps", ctypes.c_float), ("dtype", ctypes.c_int), ("ndim", ctypes.c_int),
                ("shape", ctypes.POINTER(ctypes.c_int64))]


class _Event(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("value", _Value), ("done", ctypes.c_int64), ("total", ctypes.c_int64),
                ("stage", ctypes.c_char_p)]


_EventFn = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(_Event), ctypes.c_void_p)


class _Request(ctypes.Structure):
    _fields_ = [("task", ctypes.c_char_p), ("inputs", ctypes.POINTER(_Value)), ("n_inputs", ctypes.c_size_t),
                ("options_json", ctypes.c_char_p), ("on_event", _EventFn), ("user", ctypes.c_void_p)]


def _candidates():
    if os.environ.get("OMNI_LIB"):
        yield os.environ["OMNI_LIB"]
    name = {"darwin": "libomni.dylib", "win32": "omni.dll"}.get(sys.platform, "libomni.so")
    here = Path(__file__).resolve().parent
    yield str(here / name)
    yield str(here.parents[2] / "build" / name)  # a source checkout: bindings/python/omni_cpp
    for prefix in ("/opt/homebrew", "/usr/local", "/usr"):
        yield f"{prefix}/lib/{name}"
    found = ctypes.util.find_library("omni")
    if found:
        yield found


def _load():
    errors = []
    for path in _candidates():
        if path and (os.path.exists(path) or "/" not in path):
            try:
                return ctypes.CDLL(path), path
            except OSError as e:
                errors.append(f"{path}: {e}")
    raise OSError("libomni was not found. Build it with -DOMNI_SHARED=ON or set OMNI_LIB. " + "; ".join(errors))


_lib, library_path = _load()
_lib.omni_inspect.restype = ctypes.c_void_p
_lib.omni_inspect.argtypes = [ctypes.c_char_p]
_lib.omni_string_free.argtypes = [ctypes.c_void_p]
_lib.omni_model_load.restype = ctypes.c_int
_lib.omni_model_load.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
_lib.omni_model_info.restype = ctypes.c_char_p
_lib.omni_model_info.argtypes = [ctypes.c_void_p]
_lib.omni_run.restype = ctypes.c_int
_lib.omni_run.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Request), ctypes.POINTER(ctypes.c_void_p)]
_lib.omni_cancel.argtypes = [ctypes.c_void_p]
_lib.omni_model_free.argtypes = [ctypes.c_void_p]
_lib.omni_result_count.restype = ctypes.c_size_t
_lib.omni_result_count.argtypes = [ctypes.c_void_p]
_lib.omni_result_get.restype = ctypes.POINTER(_Value)
_lib.omni_result_get.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_lib.omni_result_json.restype = ctypes.c_char_p
_lib.omni_result_json.argtypes = [ctypes.c_void_p]
_lib.omni_result_free.argtypes = [ctypes.c_void_p]
_lib.omni_last_error.restype = ctypes.c_char_p
_lib.omni_version.restype = ctypes.c_char_p


class OmniError(RuntimeError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = STATUS.get(status, str(status))


def _check(status):
    if status != OK:
        raise OmniError(status, (_lib.omni_last_error() or b"").decode("utf-8", "replace"))


def version():
    """The library version, for example "0.2.0"."""
    return _lib.omni_version().decode()


def inspect(path):
    """What omni makes of a file or folder, without loading it."""
    p = _lib.omni_inspect(os.fsencode(str(path)))
    try:
        return json.loads(ctypes.cast(p, ctypes.c_char_p).value)
    finally:
        _lib.omni_string_free(p)


# ------------------------------------------------------------------------------ values

class Output:
    """One output of a run. data is a copy of the bytes; the other fields depend on kind."""

    KINDS = {TEXT: "text", JSON: "json", FILE: "file", IMAGE: "image", AUDIO: "audio", VIDEO: "video", TENSOR: "tensor"}

    def __init__(self, v):
        self.kind = self.KINDS.get(v.kind, str(v.kind))
        self.name = v.name.decode() if v.name else ""
        self.data = ctypes.string_at(v.data, v.size) if v.size else b""
        self.width, self.height, self.channels, self.frames = v.width, v.height, v.channels, v.frames
        self.sample_rate, self.fps = v.sample_rate, v.fps
        self.dtype = DTYPES.get(v.dtype, "string" if v.dtype == 8 else None)
        self.shape = tuple(v.shape[i] for i in range(v.ndim)) if v.ndim and v.shape else ()

    @property
    def text(self):
        return self.data.decode("utf-8", "replace")

    def json(self):
        return json.loads(self.data)

    def array(self):
        """Tensors, images, audio and video as a numpy array (numpy must be installed)."""
        import numpy as np
        if self.kind == "tensor":
            if self.dtype == "string":
                return np.array(self.data.split(b"\0")[:-1], dtype=object).reshape(self.shape)
            return np.frombuffer(self.data, dtype=self.dtype).reshape(self.shape)
        if self.kind == "image":
            return np.frombuffer(self.data, np.uint8).reshape(self.height, self.width, 3)
        if self.kind == "video":
            return np.frombuffer(self.data, np.uint8).reshape(self.frames, self.height, self.width, 3)
        if self.kind == "audio":
            return np.frombuffer(self.data, np.float32).reshape(-1, max(self.channels, 1))
        raise TypeError(f"a {self.kind} output has no array form")

    def __repr__(self):
        return f"<omni.Output {self.kind} {self.name!r} {len(self.data)} bytes>"


class Result:
    def __init__(self, outputs, meta):
        self.outputs, self.meta = outputs, meta

    @property
    def text(self):
        """The first text output, or ""."""
        return next((o.text for o in self.outputs if o.kind == "text"), "")

    def __repr__(self):
        return f"<omni.Result {len(self.outputs)} outputs {self.meta.get('task', '')}>"


def _value(x, keep):
    """Python input -> omni_value. keep holds the buffers until the run is over."""
    v = _Value()
    if isinstance(x, tuple) and len(x) == 2 and isinstance(x[0], str):  # (name, value)
        v = _value(x[1], keep)
        name = x[0].encode()
        keep.append(name)
        v.name = name
        return v
    if isinstance(x, str):
        data, v.kind = x.encode(), TEXT
    elif isinstance(x, (dict, list)):
        data, v.kind = json.dumps(x).encode(), JSON
    elif isinstance(x, os.PathLike):
        data, v.kind = Path(x).read_bytes(), FILE
    elif isinstance(x, (bytes, bytearray, memoryview)):
        data, v.kind = bytes(x), FILE
    elif hasattr(x, "__array_interface__"):
        import numpy as np
        a = np.ascontiguousarray(x)
        codes = {v: k for k, v in DTYPES.items()}
        if a.dtype.name not in codes:
            raise TypeError(f"tensors of {a.dtype} are not supported")
        data, v.kind, v.dtype = a.tobytes(), TENSOR, codes[a.dtype.name]
        shape = (ctypes.c_int64 * a.ndim)(*a.shape)
        keep.append(shape)
        v.ndim, v.shape = a.ndim, shape
    else:
        raise TypeError(f"cannot pass {type(x).__name__} to omni")
    buf = ctypes.create_string_buffer(data, len(data))
    keep.append(buf)
    v.data, v.size = ctypes.cast(buf, ctypes.c_void_p), len(data)
    return v


# ------------------------------------------------------------------------------ model

class Model:
    """A loaded model. Options are the same as the CLI's --key value options, for example
    Model(path, ctx=8192, backend="llama", gpu_layers=0)."""

    def __init__(self, path, **options):
        self._h = ctypes.c_void_p()
        _check(_lib.omni_model_load(os.fsencode(str(path)), json.dumps(options).encode(), ctypes.byref(self._h)))
        self.info = json.loads(_lib.omni_model_info(self._h))

    def close(self):
        if self._h:
            _lib.omni_model_free(self._h)
            self._h = ctypes.c_void_p()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def cancel(self):
        """Stops a run in progress (safe from another thread)."""
        if self._h:
            _lib.omni_cancel(self._h)

    def run(self, task=None, inputs=(), on_token=None, on_progress=None, on_audio=None, **options):
        """Runs one task. inputs: str (text), dict/list (JSON), bytes or Path (a media file),
        numpy arrays (tensors), or (name, value) pairs. Callbacks may return True to cancel."""
        if not self._h:
            raise OmniError(ERR_ARGUMENT, "the model is closed")
        keep = []
        values = [_value(x, keep) for x in (inputs if isinstance(inputs, (list, tuple)) else [inputs])]
        arr = (_Value * max(len(values), 1))(*values)
        failure = []

        def on_event(ev, _user):
            e = ev.contents
            try:
                stop = None
                if e.type == EVENT_TOKEN and on_token:
                    stop = on_token(ctypes.string_at(e.value.data, e.value.size).decode("utf-8", "replace"))
                elif e.type == EVENT_PROGRESS and on_progress:
                    stop = on_progress(e.done, e.total, (e.stage or b"").decode())
                elif e.type == EVENT_AUDIO and on_audio:
                    stop = on_audio(Output(e.value))
                return 1 if stop else 0
            except BaseException as exc:  # an exception in a callback cancels the run and is raised after
                failure.append(exc)
                return 1

        cb = _EventFn(on_event)
        req = _Request(task.encode() if task else None, arr, len(values), json.dumps(options).encode(), cb, None)
        res = ctypes.c_void_p()
        status = _lib.omni_run(self._h, ctypes.byref(req), ctypes.byref(res))
        if failure:
            if res:
                _lib.omni_result_free(res)
            raise failure[0]
        _check(status)
        try:
            outs = [Output(_lib.omni_result_get(res, i).contents) for i in range(_lib.omni_result_count(res))]
            meta = json.loads(_lib.omni_result_json(res) or b"{}")
        finally:
            _lib.omni_result_free(res)
        return Result(outs, meta)

    # Shortcuts ------------------------------------------------------------------------------

    def chat(self, messages, stream=False, images=(), **options):
        """messages: [{"role": "user", "content": "..."}]. With stream=True, yields text pieces."""
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        inputs = [list(messages)] + [Path(i) if isinstance(i, str) else i for i in images]
        if not stream:
            return self.run("chat", inputs, **options).text
        return self._stream("chat", inputs, options)

    def complete(self, prompt, stream=False, **options):
        if not stream:
            return self.run("complete", [prompt], **options).text
        return self._stream("complete", [prompt], options)

    def transcribe(self, audio, **options):
        """audio: a path or the bytes of a WAV, MP3 or FLAC file."""
        return self.run("transcribe", [Path(audio) if isinstance(audio, str) else audio], **options).text

    def speak(self, text, **options):
        """Returns an Output of kind "audio" (float PCM); .array() gives numpy samples."""
        res = self.run("speak", [text], **options)
        return next(o for o in res.outputs if o.kind == "audio")

    def embed(self, texts):
        single = isinstance(texts, str)
        res = self.run("embed", [texts] if single else list(texts))
        out = res.outputs[0]
        import struct
        n = len(out.data) // 4
        flat = struct.unpack(f"<{n}f", out.data)
        dim = out.shape[-1] if out.shape else n
        rows = [list(flat[i:i + dim]) for i in range(0, n, dim)]
        return rows[0] if single else rows

    def _stream(self, task, inputs, options):
        q = queue.Queue()
        stop = threading.Event()
        done = object()

        def work():
            try:
                self.run(task, inputs, on_token=lambda t: (q.put(t), stop.is_set())[1], **options)
            except BaseException as e:
                q.put(e)
            q.put(done)

        t = threading.Thread(target=work, daemon=True)
        t.start()
        try:
            while True:
                item = q.get()
                if item is done:
                    break
                if isinstance(item, BaseException):
                    if isinstance(item, OmniError) and item.status == "cancelled" and stop.is_set():
                        break
                    raise item
                yield item
        finally:
            stop.set()
            t.join()
