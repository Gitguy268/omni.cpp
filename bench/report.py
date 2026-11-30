"""Turns bench JSON files into bench/RESULTS.md.

usage: python bench/report.py bench/results/<run>/chat.json [stt.json ...] > bench/RESULTS.md

For every workload and model it marks the best runner of each column, and says whether omni is
within 3% of it (the bar this project sets itself). Lower is better for times, higher for speeds.
"""
import json
import sys
from collections import defaultdict

COLUMNS = {
    "chat": [("load_s", "load s", -1), ("p512_ttft_ms", "first token, 512-token prompt (ms)", -1),
             ("p512_decode_tps", "tokens/s after a 512 prompt", 1), ("p4k_ttft_ms", "first token, 4k prompt (ms)", -1),
             ("p4k_decode_tps", "tokens/s after a 4k prompt", 1), ("multiturn_s", "4-turn chat (s)", -1),
             ("peak_rss_mb", "peak RSS (MB)", -1)],
    "stt": [("median_s", "seconds", -1), ("rtf", "real-time factor", -1)],
    "onnx": [("ms", "ms per run", -1)],
}
BAR = 0.03
# The bar applies to speed. Memory is shown but not gated: macOS RSS leaves out GPU buffers.
# Which weight format each runner reads; omni is held to the best runner of the same format.
FORMAT = {"mlx-lm": "mlx", "omni-mlx-folder": "mlx", "mlx-whisper": "gguf", "faster-whisper": "gguf"}
# (Whisper runners all read the same OpenAI weights, converted per runner, so they compete in one group.)
GATED = {"ms", "load_s", "p512_ttft_ms", "p512_decode_tps", "p4k_ttft_ms", "p4k_decode_tps", "multiturn_s", "median_s", "rtf"}


def fmt(v):
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:,.1f}" if abs(v) >= 10 else f"{v:.3g}"
    return str(v)


def main():
    rows, machine = [], {}
    for path in sys.argv[1:]:
        if path.endswith(".txt"):  # onnx-runner -t and tests/ort_time.py output
            for line in open(path):
                parts = line.split()
                if len(parts) >= 4 and parts[0] == "TIME":
                    runner, model = ("onnxruntime", parts[2]) if parts[1] == "ort" else ("omni", parts[1])
                    rows.append({"workload": "onnx", "model": model, "runner": runner, "ms": float(parts[-2])})
            continue
        with open(path) as f:
            d = json.load(f)
        machine = d.get("machine", machine)
        rows += d["results"]
    out = ["# Speed results", "",
           f"Machine: {machine.get('cpu', '?')}, {machine.get('mem_gb', '?')} GB, macOS {machine.get('os', '?')}, "
           f"measured {machine.get('time', '?')}. Medians of 5 warm runs (chat), 3 (speech), 50 (ONNX). **Bold** is the best in the column; "
           f"omni meets the bar when it is within {int(BAR * 100)}% of the best.", ""]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["workload"], r["model"])].append(r)
    misses = []
    for (work, model), rs in groups.items():
        cols = [c for c in COLUMNS[work] if any(r.get(c[0]) is not None for r in rs)]
        out.append(f"## {work}: {model}")
        out.append("")
        out.append("| runner | " + " | ".join(c[1] for c in cols) + " | note |")
        out.append("|---|" + "---|" * len(cols) + "---|")
        best = {}
        for key, _, sign in cols:
            vals = [r[key] for r in rs if r.get(key) is not None]
            if vals:
                best[key] = max(vals) if sign > 0 else min(vals)
        for r in rs:
            cells = []
            for key, label, sign in cols:
                v = r.get(key)
                s = fmt(v)
                if v is not None and v == best.get(key):
                    s = f"**{s}**"
                cells.append(s)
            out.append(f"| {r['runner']} | " + " | ".join(cells) + f" | {r.get('error', '')} |")
        # The bar: each omni row against the other runners that read the same weight format.
        for mine, fmt_name in [("omni", "gguf"), ("omni-mlx-folder", "mlx")]:
            me = next((r for r in rs if r["runner"] == mine), None)
            rivals = [r for r in rs if FORMAT.get(r["runner"], "gguf") == fmt_name and not r["runner"].startswith("omni")]
            if not me or not rivals:
                continue
            for key, label, sign in cols:
                v = me.get(key)
                vals = [r[key] for r in rivals if r.get(key) is not None]
                if v is None or not vals or key not in GATED:
                    continue
                b = max(vals) if sign > 0 else min(vals)
                worse = (b - v) / b if sign > 0 else ((v - b) / b if b else 0)
                if worse > BAR:
                    who = next(r["runner"] for r in rivals if r.get(key) == b)
                    tag = f"{mine} ({fmt_name})" if work == "chat" else mine
                    misses.append(f"{work} {model}, {tag}: {label} {fmt(v)} vs {who} {fmt(b)} "
                                  f"({worse * 100:.0f}% behind)")
        out.append("")
    out.append("## Where omni is not yet within the bar")
    out.append("")
    out += [f"- {m}" for m in misses] or ["- Nowhere: on the same weights, omni is the fastest, or within 3% of it, in every speed column."]
    print("\n".join(out))


if __name__ == "__main__":
    main()
