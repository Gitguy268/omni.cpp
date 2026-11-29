# Contributing

Thanks for helping. Issues and pull requests are welcome.

## Setup

You need CMake 3.20+, Ninja and a C++17 compiler. On macOS the Xcode Command Line Tools are enough.

```sh
git clone https://github.com/Gitguy268/omni.cpp.git
cd omni.cpp
sh scripts/deps.sh                    # llama.cpp, stable-diffusion.cpp, whisper.cpp at pinned commits
cmake -S . -B build -G Ninja
cmake --build build
./build/omni doctor
```

The browser build needs Emscripten: `sh scripts/build-web.sh`.

## Tests

The ONNX tests compare omni with onnxruntime. They need Python with
`onnx onnxruntime scikit-learn skl2onnx numpy`:

```sh
python tests/onnx_ops.py /tmp/omni-ops && ./build/onnx-runner /tmp/omni-ops
sh tests/models.sh                    # about 18 GB of test models, next to the repo
python tests/make_models.py ../omni-models /tmp/omni-models-cases && ./build/onnx-runner /tmp/omni-models-cases
```

## Rules of thumb

- New ONNX operators go in `src/graph/ops_*.cpp`, with a case in `tests/onnx_ops.py` that runs
  against onnxruntime.
- The engines are used through their public headers only. If an engine needs a change, send it
  upstream rather than patching it here.
- `include/omni.h` is a C API: no C++ types, and existing functions keep their meaning.
- Model files are untrusted input. Parsers must bounds-check every length.

## Pull requests

Keep them focused, and say what you changed and how you tested it.
