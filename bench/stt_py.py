"""One speech-to-text runner for bench.py: loads the model once, transcribes N times, prints JSON.

usage: python bench/stt_py.py omni|whisper-cli|faster-whisper|mlx-whisper <binary> <model> <audio> <runs>
All runners decode greedily (beam 1, temperature 0) in English, with timestamp tokens (without them
Whisper drops words at window ends).
"""
import json
import os
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
import uuid


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def post_file(url, path, fields):
    boundary = uuid.uuid4().hex
    body = b""
    for k, v in fields.items():
        body += f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
    with open(path, "rb") as f:
        body += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n"
                 "Content-Type: audio/wav\r\n\r\n").encode() + f.read() + b"\r\n"
    body += f"--{boundary}--\r\n".encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read())


def wait(url, proc):
    for _ in range(1200):
        if proc.poll() is not None:
            raise RuntimeError("server exited")
        try:
            urllib.request.urlopen(url, timeout=2).read()
            return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError("server did not start")


def server_runs(argv, health, post, runs, after=None):
    proc = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        wait(health, proc)
        if after:
            after()
        post()  # warm-up
        times, text = [], ""
        for _ in range(runs):
            t = time.perf_counter()
            text = post()
            times.append(time.perf_counter() - t)
        return times, text
    finally:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait()


def main():
    mode, binary, model, audio, runs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    if mode == "omni":
        def load():
            req = urllib.request.Request(base + "/v1/load", data=json.dumps({"path": os.path.basename(model)}).encode(),
                                         headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req).read()
        times, text = server_runs([binary, "serve", "--port", str(port), "--models", os.path.dirname(model)],
                                  base + "/v1/health",
                                  lambda: post_file(base + "/v1/audio/transcriptions", audio, {"language": "en"})["text"],
                                  runs, load)
    elif mode == "whisper-cli":
        times, text = server_runs([binary.replace("whisper-cli", "whisper-server"), "-m", model, "--port", str(port),
                                   "-l", "en", "-bs", "1", "-bo", "1", "-nf", "-fa"],
                                  base + "/",
                                  lambda: post_file(base + "/inference", audio,
                                                    {"response_format": "json", "temperature": "0"})["text"], runs)
    elif mode == "faster-whisper":
        from faster_whisper import WhisperModel
        import wave
        import numpy as np
        m = WhisperModel(model, device="cpu", compute_type="int8")
        with wave.open(audio) as w:
            pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768

        def once():
            segs, _ = m.transcribe(pcm, language="en", beam_size=1, temperature=0.0, vad_filter=False)
            return "".join(s.text for s in segs)
        once()
        times, text = [], ""
        for _ in range(runs):
            t = time.perf_counter()
            text = once()
            times.append(time.perf_counter() - t)
    elif mode == "mlx-whisper":
        import mlx_whisper

        def once():
            return mlx_whisper.transcribe(audio, path_or_hf_repo=model, language="en", temperature=0.0,
                                          condition_on_previous_text=True, fp16=True)["text"]
        once()
        times, text = [], ""
        for _ in range(runs):
            t = time.perf_counter()
            text = once()
            times.append(time.perf_counter() - t)
    else:
        raise SystemExit("unknown mode " + mode)
    print(json.dumps({"median_s": round(statistics.median(times), 3), "runs": [round(t, 3) for t in times],
                      "words": len(text.split()), "text_start": text.strip()[:80]}))


if __name__ == "__main__":
    main()
