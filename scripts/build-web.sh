#!/bin/sh
# Builds the browser version into web/dist: a CPU build (wasm32, all browsers) and, unless
# NO_GPU=1, a WebGPU build (wasm64 + JSPI, Chromium-based browsers).
set -eu
cd "$(dirname "$0")/.."
find . -name '._*' -type f -delete 2>/dev/null || true
emcmake cmake -S . -B build-web -G Ninja -DOMNI_WASM64=OFF -DOMNI_TESTS=OFF
cmake --build build-web --target omni-web
mkdir -p web/dist
cp web/index.html web/app.js web/worker.js web/sw.js web/llms.txt web/sitemap.xml web/dist/
cp build-web/omni-web.js build-web/omni-web.wasm web/dist/
builds='{"cpu": "omni-web"}'
if [ "${NO_GPU:-0}" != 1 ]; then
    emcmake cmake -S . -B build-web-gpu -G Ninja -DOMNI_WASM64=ON -DGGML_WEBGPU=ON -DOMNI_TESTS=OFF
    cmake --build build-web-gpu --target omni-web
    cp build-web-gpu/omni-web-gpu.js build-web-gpu/omni-web-gpu.wasm web/dist/
    builds='{"cpu": "omni-web", "gpu": "omni-web-gpu"}'
fi
echo "$builds" > web/dist/builds.json
# The page is a binary distribution of the engines and libraries, so their licences go with it.
mkdir -p web/dist/licenses
cp LICENSE web/dist/licenses/omni.txt
cp NOTICE web/dist/licenses/NOTICE.txt
T=third_party
cp $T/llama.cpp/LICENSE web/dist/licenses/llama.cpp-ggml.txt
cp $T/stable-diffusion.cpp/LICENSE web/dist/licenses/stable-diffusion.cpp.txt
cp $T/whisper.cpp/LICENSE web/dist/licenses/whisper.cpp.txt
cp $T/llama.cpp/licenses/LICENSE-jsonhpp web/dist/licenses/nlohmann-json.txt
cp $T/llama.cpp/vendor/cpp-httplib/LICENSE web/dist/licenses/cpp-httplib.txt
cp $T/llama.cpp/vendor/hash/xxhash/LICENSE web/dist/licenses/xxhash.txt
cp $T/llama.cpp/vendor/hash/rotate-bits/LICENSE.md web/dist/licenses/rotate-bits.txt
cp $T/stable-diffusion.cpp/thirdparty/oniguruma/COPYING web/dist/licenses/oniguruma.txt
cp $T/stable-diffusion.cpp/thirdparty/utf8proc/LICENSE.md web/dist/licenses/utf8proc.txt
cp $T/stable-diffusion.cpp/thirdparty/LICENSE.darts_clone.txt web/dist/licenses/darts-clone.txt
# stb and miniaudio carry their licences at the end of their headers.
awk '/This software is available under 2 licenses/{p=1} p' $T/llama.cpp/vendor/stb/stb_image.h > web/dist/licenses/stb.txt
awk '/This software is available as a choice/{p=1} p' $T/llama.cpp/vendor/miniaudio/miniaudio.h > web/dist/licenses/miniaudio.txt
find web/dist -name '._*' -type f -delete 2>/dev/null || true
ls -l web/dist
