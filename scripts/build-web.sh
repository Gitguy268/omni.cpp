#!/bin/sh
# Builds the browser version into web/dist: a CPU build (wasm32, all browsers) and, unless
# NO_GPU=1, a WebGPU build (wasm64 + JSPI, Chromium-based browsers).
set -eu
cd "$(dirname "$0")/.."
find . -name '._*' -type f -delete 2>/dev/null || true
emcmake cmake -S . -B build-web -G Ninja -DOMNI_WASM64=OFF -DOMNI_TESTS=OFF
cmake --build build-web --target omni-web
mkdir -p web/dist
cp web/index.html web/app.js web/worker.js web/sw.js web/dist/
cp build-web/omni-web.js build-web/omni-web.wasm web/dist/
builds='{"cpu": "omni-web"}'
if [ "${NO_GPU:-0}" != 1 ]; then
    emcmake cmake -S . -B build-web-gpu -G Ninja -DOMNI_WASM64=ON -DGGML_WEBGPU=ON -DOMNI_TESTS=OFF
    cmake --build build-web-gpu --target omni-web
    cp build-web-gpu/omni-web-gpu.js build-web-gpu/omni-web-gpu.wasm web/dist/
    builds='{"cpu": "omni-web", "gpu": "omni-web-gpu"}'
fi
echo "$builds" > web/dist/builds.json
ls -l web/dist
