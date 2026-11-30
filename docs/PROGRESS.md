# Progress

Plan: ~/.claude/plans/create-a-new-cpp-unified-pearl-of-8e576a43-2cbe-4633-9b7c-ac9ee1f053d5.md
User choices: MIT engines; own ONNX engine + ONNX Runtime fallback; test every task with small
models; public GitHub repo Gitguy268/omni.cpp, but ASK again before the first push.

## Done
- [x] 1. Spike (2026-11-29): llama.cpp + mtmd + stable-diffusion.cpp (SD_USE_UPSTREAM_GGML) +
      whisper.cpp link into one binary on llama.cpp's ggml. No strong duplicate symbols.
      Native: Metal + CPU. Wasm: wasm64 + threads + WebGPU links and starts under Node 26.
      GGML_MAX_NAME=160 must be global. GGML_OPENMP=OFF for wasm.
- Installed: brew emscripten 7.0.1, onnxruntime 1.32.0.

- [x] 2. Core C API (include/omni.h), content sniffing (own GGUF header reader: ggml's rejects 5D
      tensors), CLI. 2026-11-29.
- [x] 3. Generative, all verified on real models (models in /Volumes/sandisk/pro/omni-models,
      fetch with tests/models.sh): chat + code (Qwen3.5-0.8B), vision (SmolVLM2, Qwen3.5 + mmproj;
      Qwen3.5 misreads text, same as stock llama-mtmd-cli), OCR (LightOnOCR exact), ASR (Qwen3-ASR
      exact, whisper tiny.en drops first word), TTS Kokoro + tiny-voca (ASR round trip exact),
      embeddings (embeddinggemma), duplex speech-to-speech Hibiki offline (text exact; llama.cpp only
      has this over a websocket), music YuE2 10 s (real audio). Speed: 60.9 vs stock 61.7 tok/s.
- [x] 4. Image SD-Turbo OK. Video Wan2.1: ggml Metal graph optimizer turns the DiT into NaN (white
      frames) - diffusion runs set GGML_METAL_GRAPH_OPTIMIZE_DISABLE around generation. 1-frame
      check OK after fix; full 17-frame rerun result: see below.
- [x] 5. ONNX engine (src/graph): own protobuf reader, executor, 178 ops incl. ai.onnx.ml, If/Loop,
      sequences, LSTM/GRU, quantized, MatMulNBits. Conformance: onnx wheel data 138/140 (2 are the
      training-only Gradient op), own op tests vs onnxruntime 174/174 (tests/onnx_ops.py), models
      12/12 (tests/make_models.py: MobileNet, MiniLM fp32+int8, YOLOS, 7 sklearn, CartPole).
      int8 MiniLM: ORT's optimized kernels differ by 0.26 from its own unoptimized run; omni matches
      the unoptimized one, so references use ORT_DISABLE_ALL. ORT hand-over via dlopen tested (Det).
      Tasks verified: classify (Labrador 96%), detect, embed, tabular (iris), policy (CartPole 500/500).
      The ONNX node tests could not be generated: the wheel ships none and generating them meant
      running downloaded source; the permission check blocked that.

- [x] 6. `omni serve` (tools/cli/server.cpp, cpp-httplib): /v1/models, /v1/load, /v1/run (SSE),
      OpenAI-style chat (stream, images), embeddings, audio/speech, audio/transcriptions,
      images/generations. Host + Origin checks, models only from --models, 127.0.0.1 unless
      --allow-remote. Web page web/index.html (compiled in). Tested with curl and Playwright
      1.65.1 Chromium (scratchpad/pw): chat, image, phone width, no errors.
      Video (Wan2.1 17 frames 416x240, 20 steps): runs, a moving meadow, no dog, oversaturated;
      VAE decode 545 s. Marked experimental.

- [x] 7. Browser build (scripts/build-web.sh -> web/dist): CPU wasm32 + WebGPU wasm64/JSPI,
      worker.js runs the module, files mounted with WORKERFS behind an 8 MB read cache (without
      it Kokoro crashed Chromium's IO thread), sw.js adds COOP/COEP on static hosts. Verified in
      Playwright: Chromium CPU + WebGPU, Firefox CPU, WebKit WebGPU (chat, vision, ASR, TTS,
      MobileNet, MiniLM, Whisper). Image generation in the browser does NOT work: WebGPU build
      crashes (sd.cpp uses WebGPU from worker threads), CPU build "cannot read model family".
- [x] 8. Speed: omni 99.7 vs llama.cpp 101.5 tok/s (decode + sampling). ONNX vs ORT: YOLOS 59/40
      ms, MobileNet 5.5/2.7, MiniLM 2.9/1.0, int8 6.6/0.7. Mutation test: 3,600 files, ASan, clean.
      omni convert tested (SmolLM2-135M). README, LICENSE, NOTICE, CONTRIBUTING, CODE_OF_CONDUCT,
      SECURITY, .github (CI Linux+macOS, Pages, templates, dependabot). CI never ran (not pushed).

## Next
9. Ask the user, then create Gitguy268/omni.cpp, push, enable Pages, check CI.

## Still open
- Browser image/video generation (see 7).
- ONNX speed (fast paths exist for softmax, transpose, trailing reductions, Pow, int8 matmul).
- Not run: Linux/Windows, CUDA/Vulkan, models over 4B, executing corrupted graphs.   8. Benchmarks, docs, repo files   9. Ask, then publish

## Test setup
Python for tests lives in the session scratchpad: `uv venv --python 3.12 venv` then
`uv pip install onnx onnxruntime scikit-learn skl2onnx numpy` (venvs need symlinks, exFAT has none).
    python tests/onnx_ops.py OUT && build/onnx-runner OUT
    python tests/make_models.py /Volumes/sandisk/pro/omni-models OUT2 && build/onnx-runner OUT2

## Build
    sh scripts/deps.sh
    cmake -S . -B build -G Ninja && cmake --build build
    emcmake cmake -S . -B build-wasm64 -G Ninja -DGGML_WEBGPU=ON && cmake --build build-wasm64
