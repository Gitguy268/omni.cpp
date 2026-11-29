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

## Not checked yet
No model has been run. Not tried: diffusion quality/speed on upstream ggml, wasm32 build,
any real browser, WebGPU at run time.

## Next
2. Core (include/omni.h), format sniffing, `omni info`, CLI skeleton (replaces tools/spike.cpp)
3. Generative tasks   4. Image/video   5. ONNX engine   6. Server + web UI
7. Browser build   8. Benchmarks, docs, repo files   9. Ask, then publish

Test models go in /Volumes/sandisk/pro/omni-models (~18 GB, none downloaded yet).

## Build
    sh scripts/deps.sh
    cmake -S . -B build -G Ninja && cmake --build build
    emcmake cmake -S . -B build-wasm64 -G Ninja -DGGML_WEBGPU=ON && cmake --build build-wasm64
