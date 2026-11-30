# Speed benchmark

`bench/` compares omni with other local runners on the same weights, prompts and settings. The
latest numbers are in [RESULTS.md](RESULTS.md).

## What is measured

- **chat.** Each runner is started as a server, warmed up, then timed from the client:
  - time to the first token and tokens per second after a 512-token and a 4k-token prompt;
  - a four-turn conversation, where runners that keep their cache only read the new turn;
  - load time from a warm disk;
  - peak memory.

  Every timed prompt starts with a different run number, so no runner can reuse a cached
  prefix, except in the conversation.
- **stt.** Speech to text on the same 60-second English recording. Every runner uses greedy
  decoding and English, with the model loaded once.

Runners:

| runner | install |
|---|---|
| omni | `cmake --build build` |
| llama.cpp (`llama-server`), whisper.cpp | `brew install llama.cpp whisper-cpp` |
| Ollama | `brew install ollama` (uses the running service) |
| llama-cpp-python, mlx-lm, mlx-whisper, faster-whisper | Python packages, see below |
| shimmy | release binary in `~/.cache/omni-bench/bin` |

## Running it

```sh
sh bench/models.sh                      # about 9 GB into ../omni-models/bench
uv venv ~/.cache/omni-bench/venv --python 3.12
VIRTUAL_ENV=~/.cache/omni-bench/venv uv pip install mlx mlx-lm mlx-whisper faster-whisper psutil \
  uvicorn fastapi sse-starlette starlette-context pydantic-settings
VIRTUAL_ENV=~/.cache/omni-bench/venv uv pip install llama-cpp-python \
  --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/metal --only-binary llama-cpp-python
~/.cache/omni-bench/venv/bin/python bench/bench.py chat --out bench/results/run
~/.cache/omni-bench/venv/bin/python bench/bench.py stt --out bench/results/run
python3 bench/report.py bench/results/run/*.json > bench/RESULTS.md
```

`--only <model>` and `--runners a,b` narrow a run. Close other GPU work first, because the
numbers move with the machine's load. The report records the load average.

The same weights come in different formats per runner: GGUF for the llama.cpp family, MLX folders
for mlx-lm and CTranslate2 folders for faster-whisper. Bit widths match as closely as the formats
allow. Q4_K_M is about 4.8 bits per weight; MLX 4-bit with groups of 64 is about 4.5.
