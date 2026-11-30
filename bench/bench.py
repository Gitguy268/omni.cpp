"""Speed benchmark: omni against other local runners, on the same weights and settings.

usage: python bench/bench.py chat|stt|onnx [--models DIR] [--runners a,b] [--only name] [--out bench/results]

Each runner is started as a server (the way the harnesses use them), warmed up, and then timed
from the client side with the same prompts, so every number includes the same HTTP overhead.
Every timed prompt starts with a different run number, so no runner can reuse a cached prefix,
except in the multi-turn workload, which is there to measure exactly that.

Needs: requests-free (stdlib only) plus, per runner, its own install. See bench/README.md.
"""
import argparse
import json
import os
import random
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENV = os.environ.get("OMNI_BENCH_VENV", os.path.expanduser("~/.cache/omni-bench/venv"))
BIN = os.environ.get("OMNI_BENCH_BIN", os.path.expanduser("~/.cache/omni-bench/bin"))
OMNI = os.environ.get("OMNI_BIN", os.path.join(ROOT, "build", "omni"))
RUNS = int(os.environ.get("OMNI_BENCH_RUNS", "3"))
GEN = int(os.environ.get("OMNI_BENCH_TOKENS", "128"))

# The same weights in each format. Bit widths match as closely as the formats allow
# (Q4_K_M is about 4.8 bits per weight, MLX 4-bit with group 64 about 4.5).
CHAT_MODELS = {
    "qwen3-0.6b-q4": ("gguf/Qwen3-0.6B-Q4_K_M.gguf", "mlx/Qwen3-0.6B-4bit"),
    "qwen3-0.6b-q8": ("gguf/Qwen3-0.6B-Q8_0.gguf", "mlx/Qwen3-0.6B-8bit"),
    "llama3.2-1b-q4": ("gguf/Llama-3.2-1B-Instruct-Q4_K_M.gguf", "mlx/Llama-3.2-1B-Instruct-4bit"),
    "llama3.2-1b-q8": ("gguf/Llama-3.2-1B-Instruct-Q8_0.gguf", "mlx/Llama-3.2-1B-Instruct-8bit"),
    "llama3.2-3b-q4": ("gguf/Llama-3.2-3B-Instruct-Q4_K_M.gguf", "mlx/Llama-3.2-3B-Instruct-4bit"),
}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http(url, body=None, timeout=600):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def wait_http(url, proc, timeout=300):
    t = time.time()
    while time.time() - t < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode}")
        try:
            urllib.request.urlopen(url, timeout=2).read()
            return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError(f"no answer from {url}")


def tree_rss(pid):
    try:
        import psutil
    except ImportError:
        return 0
    try:
        p = psutil.Process(pid)
        return sum(c.memory_info().rss for c in [p] + p.children(recursive=True))
    except Exception:
        return 0


def load_text(n_words, seed):
    """Deterministic plain English filler of about n_words words."""
    rnd = random.Random(seed)
    nouns = "river city garden engine teacher letter window market winter forest station village " \
            "doctor bridge island library harbor kitchen mountain orchard painter lantern".split()
    verbs = "carried noticed painted opened followed repaired visited counted described remembered " \
            "built watched answered crossed measured".split()
    adjs = "quiet early narrow bright heavy distant careful small ancient patient warm silver".split()
    words = []
    while len(words) < n_words:
        s = f"The {rnd.choice(adjs)} {rnd.choice(nouns)} {rnd.choice(verbs)} the {rnd.choice(adjs)} " \
            f"{rnd.choice(nouns)} near the {rnd.choice(nouns)}."
        words += s.split()
    return " ".join(words)


# ----------------------------------------------------------------------------- runners

class Server:
    name = "?"
    fmt = "gguf"  # which column of CHAT_MODELS it reads

    def __init__(self, model_path, models_dir):
        self.model, self.models_dir = model_path, models_dir
        self.port = free_port()
        self.proc = None
        self.base = f"http://127.0.0.1:{self.port}"

    def argv(self):
        raise NotImplementedError

    def health(self):
        return self.base + "/v1/models"

    def env(self):
        return dict(os.environ)

    def start(self):
        self.log = open(os.path.join(args.out, f"{self.name}.log"), "ab")
        self.proc = subprocess.Popen(self.argv(), stdout=self.log, stderr=subprocess.STDOUT, env=self.env(),
                                     start_new_session=True)
        wait_http(self.health(), self.proc)
        self.after_start()

    def after_start(self):
        pass

    def stop(self):
        if self.proc and self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(20)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
        time.sleep(1)

    def request(self, messages, max_tokens):
        return self.base + "/v1/chat/completions", {
            "model": "bench", "messages": messages, "max_tokens": max_tokens, "temperature": 0,
            "stream": True, "seed": 1}

    def pid(self):
        return self.proc.pid if self.proc else 0


class Omni(Server):
    name = "omni"

    def argv(self):
        return [OMNI, "serve", "--port", str(self.port), "--models", os.path.dirname(self.model)]

    def health(self):
        return self.base + "/v1/health"

    options = {"ctx": 8192}

    def after_start(self):
        http(self.base + "/v1/load", {"path": os.path.basename(self.model), "options": self.options})


class OmniLlama(Omni):
    """omni forced onto its llama.cpp backend (the default picks MLX for Llama and Qwen on Apple silicon)."""
    name = "omni-llama.cpp"
    options = {"ctx": 8192, "backend": "llama"}


class OmniMlx(Omni):
    """omni reading the same MLX folder mlx-lm reads."""
    name = "omni-mlx-folder"
    fmt = "mlx"


class LlamaServer(Server):
    name = "llama-server"

    def argv(self):
        return [shutil.which("llama-server") or "llama-server", "-m", self.model, "--port", str(self.port),
                "-ngl", "99", "-c", "8192", "--jinja", "-np", "1"]


class LlamaCppPython(Server):
    name = "llama-cpp-python"

    def argv(self):
        return [os.path.join(VENV, "bin", "python"), "-m", "llama_cpp.server", "--model", self.model,
                "--port", str(self.port), "--n_gpu_layers", "-1", "--n_ctx", "8192", "--flash_attn", "true"]


class Shimmy(Server):
    name = "shimmy"

    def argv(self):
        return [os.path.join(BIN, "shimmy"), "serve", "--model-path", self.model,
                "--bind", f"127.0.0.1:{self.port}", "--ctx", "8192"]

    def after_start(self):
        ids = [m["id"] for m in http(self.base + "/v1/models").get("data", [])]
        self.model_id = ids[0] if ids else "bench"

    def request(self, messages, max_tokens):
        url, body = super().request(messages, max_tokens)
        body["model"] = self.model_id
        return url, body


class MlxLm(Server):
    name = "mlx-lm"
    fmt = "mlx"

    def argv(self):
        return [os.path.join(VENV, "bin", "mlx_lm.server"), "--model", self.model, "--port", str(self.port)]

    def request(self, messages, max_tokens):
        url, body = super().request(messages, max_tokens)
        body["model"] = self.model
        return url, body


class Ollama(Server):
    """Uses the already running Ollama service; the GGUF is imported once as omni-bench-<name>."""
    name = "ollama"

    def __init__(self, model_path, models_dir):
        super().__init__(model_path, models_dir)
        self.base = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
        self.tag = "omni-bench-" + os.path.splitext(os.path.basename(model_path))[0].lower()

    def start(self):
        have = [m["name"] for m in http(self.base + "/api/tags").get("models", [])]
        if not any(h.startswith(self.tag) for h in have):
            mf = os.path.join(args.out, "Modelfile")
            with open(mf, "w") as f:
                f.write(f"FROM {self.model}\n")
            subprocess.run(["ollama", "create", self.tag, "-f", mf], check=True, stdout=subprocess.DEVNULL)
        # Loading happens on the first request; an empty prompt loads the model and returns.
        http(self.base + "/api/generate", {"model": self.tag, "prompt": "", "keep_alive": "10m",
                                           "options": {"num_ctx": 8192}})

    def stop(self):
        try:
            http(self.base + "/api/generate", {"model": self.tag, "keep_alive": 0})
        except Exception:
            pass
        time.sleep(1)

    def pid(self):
        out = subprocess.run(["pgrep", "-f", "ollama runner"], capture_output=True, text=True).stdout.split() or \
            subprocess.run(["pgrep", "-f", "ollama serve"], capture_output=True, text=True).stdout.split()
        return int(out[0]) if out else 0

    def request(self, messages, max_tokens):
        # Native API: the OpenAI one cannot raise Ollama's default context, which would cut the long prompt.
        return self.base + "/api/chat", {
            "model": self.tag, "messages": messages, "stream": True,
            "options": {"num_ctx": 8192, "num_predict": max_tokens, "temperature": 0, "seed": 1}}


RUNNERS = {r.name: r for r in [Omni, OmniLlama, OmniMlx, LlamaServer, Ollama, LlamaCppPython, Shimmy, MlxLm]}


def stream(url, body):
    """Returns (ttft_s, decode_s, pieces, text). A piece is one streamed chunk with text."""
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = last = None
    pieces, text = 0, []
    with urllib.request.urlopen(req, timeout=int(os.environ.get("OMNI_BENCH_TIMEOUT", "300"))) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line:
                continue
            if line.startswith("data:"):
                line = line[5:].strip()
                if line == "[DONE]":
                    break
            try:
                j = json.loads(line)
            except ValueError:
                continue
            if "error" in j:
                raise RuntimeError(str(j["error"]))
            piece = ""
            if "choices" in j and j["choices"]:
                d = j["choices"][0].get("delta") or {}
                piece = (d.get("content") or "") + (d.get("reasoning_content") or d.get("reasoning") or "")
            elif "message" in j:
                m = j["message"]
                piece = (m.get("content") or "") + (m.get("thinking") or "")
            if piece:
                now = time.perf_counter()
                if first is None:
                    first = now
                last = now
                pieces += 1
                text.append(piece)
    if first is None:
        raise RuntimeError("no tokens came back")
    return first - t0, last - first, pieces, "".join(text)


def chat_bench(runner_cls, key, path, results):
    srv = runner_cls(path, os.path.dirname(path))
    row = {"workload": "chat", "model": key, "runner": srv.name}
    try:
        srv.start()  # cold start: fills the disk and shader caches, not timed
        srv.stop()
        t = time.perf_counter()
        srv.start()
        row["load_s"] = round(time.perf_counter() - t, 2)
        url, body = srv.request([{"role": "user", "content": "Say hello."}], 8)
        stream(url, body)  # warm-up
        peak = 0
        for words, label in [(380, "p512"), (3000, "p4k")]:
            ttfts, tps = [], []
            for i in range(RUNS):
                prompt = f"Run {random.randrange(1 << 30)}. " + load_text(words, seed=7) + \
                    "\n\nWrite a long story about the places above, at least 600 words."
                url, body = srv.request([{"role": "user", "content": prompt}], GEN)
                ttft, dec, n, _ = stream(url, body)
                peak = max(peak, tree_rss(srv.pid()))
                ttfts.append(ttft * 1000)
                if n > 1 and dec > 0:
                    tps.append((n - 1) / dec)
            row[f"{label}_ttft_ms"] = round(statistics.median(ttfts), 1)
            row[f"{label}_decode_tps"] = round(statistics.median(tps), 1) if tps else None
        # Multi-turn: the history grows; a runner that keeps its cache only reads the new turn.
        msgs = [{"role": "system", "content": load_text(600, seed=11)}]
        t = time.perf_counter()
        for q in ["Name one river.", "Name one city.", "Name one tree.", "Name one bird."]:
            msgs.append({"role": "user", "content": q})
            url, body = srv.request(msgs, 32)
            _, _, _, answer = stream(url, body)
            msgs.append({"role": "assistant", "content": answer})
        row["multiturn_s"] = round(time.perf_counter() - t, 2)
        row["peak_rss_mb"] = round(peak / 2**20) if peak else None
    except Exception as e:  # keep going; the report shows the failure
        row["error"] = str(e)[:300]
    finally:
        srv.stop()
    print(json.dumps(row), flush=True)
    results.append(row)


def run_chat():
    results = []
    names = args.runners.split(",") if args.runners else list(RUNNERS)
    for key, (gguf, mlx) in CHAT_MODELS.items():
        if args.only and args.only not in key:
            continue
        for name in names:
            cls = RUNNERS[name]
            path = os.path.join(args.models, mlx if cls.fmt == "mlx" else gguf)
            if not os.path.exists(path):
                print(f"skip {name} {key}: {path} missing", file=sys.stderr)
                continue
            chat_bench(cls, key, path, results)
    return results


# ----------------------------------------------------------------------------- speech to text

def wav_seconds(path):
    import wave
    with wave.open(path) as w:
        return w.getnframes() / w.getframerate()


def run_stt():
    audio = os.path.join(args.out, "speech-60s.wav")
    if not os.path.exists(audio):
        text = load_text(160, seed=3)
        aiff = audio + ".aiff"
        subprocess.run(["say", "-o", aiff, text], check=True)
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", aiff, audio], check=True)
        os.remove(aiff)
    dur = wav_seconds(audio)
    results = []
    models = {
        "whisper-base.en": ("whisper/ggml-base.en.bin", "ct2/whisper-base.en", "mlx/whisper-base.en"),
        "whisper-large-v3-turbo": ("whisper/ggml-large-v3-turbo-q8_0.bin", "ct2/whisper-large-v3-turbo",
                                   "mlx/whisper-large-v3-turbo"),
    }
    py = os.path.join(VENV, "bin", "python")
    helper = os.path.join(ROOT, "bench", "stt_py.py")
    for key, (ggml, ct2, mlx) in models.items():
        if args.only and args.only not in key:
            continue
        jobs = {
            "omni": [sys.executable, helper, "omni", OMNI, os.path.join(args.models, ggml), audio],
            "whisper.cpp": [sys.executable, helper, "whisper-cli", shutil.which("whisper-cli") or "whisper-cli",
                            os.path.join(args.models, ggml), audio],
            "faster-whisper": [py, helper, "faster-whisper", "", os.path.join(args.models, ct2), audio],
            "mlx-whisper": [py, helper, "mlx-whisper", "", os.path.join(args.models, mlx), audio],
        }
        for name, argv in jobs.items():
            if args.runners and name not in args.runners.split(","):
                continue
            row = {"workload": "stt", "model": key, "runner": name, "audio_s": round(dur, 1)}
            try:
                out = subprocess.run(argv + [str(RUNS)], capture_output=True, text=True, timeout=3600)
                j = json.loads(out.stdout.strip().splitlines()[-1])
                row.update(j)
                row["rtf"] = round(j["median_s"] / dur, 4)
            except Exception as e:
                row["error"] = str(e)[:300]
            print(json.dumps(row), flush=True)
            results.append(row)
    return results


# ----------------------------------------------------------------------------- report

def report(results, name):
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, f"{name}.json"), "w") as f:
        json.dump({"machine": machine(), "results": results}, f, indent=1)


def machine():
    def sh(*a):
        try:
            return subprocess.run(a, capture_output=True, text=True).stdout.strip()
        except Exception:
            return ""
    return {"cpu": sh("sysctl", "-n", "machdep.cpu.brand_string"), "mem_gb": round(int(sh("sysctl", "-n", "hw.memsize") or 0) / 2**30),
            "os": sh("sw_vers", "-productVersion"), "load": os.getloadavg(), "time": time.strftime("%Y-%m-%d %H:%M"),
            "omni": sh(OMNI, "--version"), "llama-server": sh("llama-server", "--version").splitlines()[:1]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("workload", choices=["chat", "stt"])
    ap.add_argument("--models", default=os.path.join(ROOT, "..", "omni-models", "bench"))
    ap.add_argument("--runners", default="")
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default=os.path.join(ROOT, "bench", "results"))
    args = ap.parse_args()
    args.models = os.path.abspath(args.models)
    os.makedirs(args.out, exist_ok=True)
    res = run_chat() if args.workload == "chat" else run_stt()
    report(res, args.workload + (("-" + args.only) if args.only else "") + (("-" + args.runners.replace(",", "+")) if args.runners else ""))
