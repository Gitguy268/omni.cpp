# Progress

Where omni.cpp stands, what was decided and why, and what is still open.

## Done

1. One binary, one ggml. llama.cpp (with libmtmd), stable-diffusion.cpp (`SD_USE_UPSTREAM_GGML`) and
   whisper.cpp are built against llama.cpp's ggml, natively and with Emscripten, with no duplicate
   strong symbols. `GGML_MAX_NAME=160` must be global: stable-diffusion.cpp needs it and it changes
   the layout of `ggml_tensor`.
2. Core. The C API in `include/omni.h`; format detection by content, with its own GGUF header reader
   because ggml's rejects tensors with more than four dimensions (Wan video models); the CLI.
3. Generative tasks. Chat, code, vision, OCR, transcription, embeddings, text to speech, music and
   duplex speech to speech. llama.cpp offers Moshi-family models (Hibiki) only over a websocket;
   omni runs them on a recorded file.
4. Images and video. ggml's Metal graph optimizer turns Wan's diffusion output into NaN, so diffusion
   runs switch it off (`GGML_METAL_GRAPH_OPTIMIZE_DISABLE`) for their own contexts.
5. ONNX engine. Protobuf reader, executor with subgraphs and sequences, 178 operators including
   `ai.onnx.ml`, quantized and recurrent ones, and tasks for classification, detection, text,
   tabular data, policies and raw tensors. Models with missing operators can be handed to an
   installed ONNX Runtime.
6. Server. `omni serve` with its own API, OpenAI-style endpoints and a web page.
7. Browser. CPU (wasm32) and WebGPU (wasm64 + JSPI) builds. Picked files are read through an 8 MB
   chunk cache: WORKERFS made one browser read per `fread`, which was slow and, with Kokoro's many
   small reads, crashed Chromium's IO thread.
8. Tests and docs. See the README's Tested section.
9. MLX backend (2026-11-30). Llama, Qwen2 and Qwen3 chat models run on Apple's MLX on Apple
   silicon: from GGUF files (Q4_0, Q4_1, Q8_0 and Q4_K repacked; Q5 and Q6_K quantized again on the
   CPU) and from MLX or Hugging Face folders (a vocabulary-only GGUF is written to the user's cache so
   llama.cpp keeps tokenizing). The decode loop builds step n+1 before waiting for step n and queues it
   only afterwards, so MLX updates the KV cache in place. Grammars and repeat penalties move a model
   to llama.cpp; so do non-finite numbers from 16-bit activations.
10. Speed benchmark (bench/), RESULTS.md, and the ONNX work it led to: int8 matmuls with ARM
   dot-product instructions, weights converted once per model, a thread pool on performance cores
   that spins before sleeping, no zero-fill for outputs a kernel overwrites, float fast paths for
   binary operators, vForce softmax, parallel transpose, a fitted erf.
11. Python (bindings/python, ctypes) and Rust (bindings/rust: omni-sys, omni) bindings over a shared
   libomni (-DOMNI_SHARED=ON) that exports only the C API.
12. Neural Engine (2026-12-25), load option `ane`: Whisper's encoder through whisper.cpp's Core ML
   support, ONNX through ONNX Runtime's Core ML provider, and an engine for Core ML files
   (`src/graph/coreml_engine.mm`).

## Decisions

- ONNX on the Neural Engine uses the provider's older `NeuralNetwork` format. `MLProgram` keeps 32-bit
  numbers, which the Neural Engine cannot run: it took as long as Core ML on the CPU alone. Converting
  YOLOS-tiny to 16 bits first was fast (15 ms) but gave wrong output.
- whisper.cpp loads a Core ML encoder whenever it finds one next to the model. Without `ane` omni gives
  it the model as a stream, so it has no path to look next to.
- The generative path builds on llama.cpp, stable-diffusion.cpp and whisper.cpp instead of new
  kernels; the static path is omni's own engine, with ONNX Runtime only as an optional hand-over.
- ONNX Runtime is never built or bundled: its GitHub repository was removed in November 2026 and only
  its packages are still published.
- ONNX test references come from unoptimized onnxruntime runs. Its fused int8 kernels round
  differently from the operator definitions (MiniLM int8 moves by 0.26 between onnxruntime's own
  optimized and plain runs); omni follows the definitions.
- The onnx wheel does not ship its node tests. `tests/onnx_node_tests.py` writes them from the test
  definitions in onnx's source release (1,261 pass, none fail, 623 unsupported); `tests/onnx_ops.py`
  adds one-operator models compared with onnxruntime. The node tests found four real bugs (Flatten
  with a negative axis, Resize align_corners when downscaling, SpaceToDepth CRD, signed BitShift).

## Open

- Image and video generation in the browser: the WebGPU build fails because stable-diffusion.cpp uses
  the GPU from worker threads, and the CPU build cannot read the model ("cannot read model family").
- ONNX speed: MiniLM 1.6x, MiniLM int8 2.7x and MobileNetV2 1.8x onnxruntime's time (YOLOS-tiny is
  now faster). Next steps: fusing attention, layer norm and conv+activation blocks.
- MLX: GGUF conversion costs up to 0.4 s of load time; Llama Q4_K_M generation is a few percent
  below llama.cpp's own kernels on the same file. Gemma and Phi are not on MLX yet.
- Not run yet: Windows, CUDA, Vulkan and ROCm, models over 4B parameters, executing corrupted graphs,
  and diffusion `.safetensors`, `.ckpt` and diffusers folders (only GGUF diffusion models were run).

## Running the tests

The ONNX tests need Python with `onnx onnxruntime numpy`, plus `scikit-learn skl2onnx tokenizers` for
the model and tokenizer checks. The model tests need the downloads from `tests/models.sh`.

```sh
python tests/onnx_ops.py /tmp/ops && ./build/onnx-runner /tmp/ops
python tests/formats.py ./build/omni /tmp/formats
python tests/make_models.py ../omni-models /tmp/cases && ./build/onnx-runner /tmp/cases
python tests/tokenizer_check.py ./build/tokenize ../omni-models/onnx/minilm
cmake -S . -B build-asan -DOMNI_ASAN=ON && cmake --build build-asan --target mutate-parsers
./build-asan/mutate-parsers 400 <model files>
```
