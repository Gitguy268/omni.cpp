#!/bin/sh
# Downloads the models used for end-to-end tests (about 18 GB). Resumable.
# Usage: sh tests/models.sh [destination] [group...]   groups: image small speech music video
# Each model keeps its own licence; see the model page before using one beyond testing.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
dest=${1:-"$root/../omni-models"}
[ $# -gt 0 ] && shift
groups=${*:-image small speech music video}

fetch() { # folder url
    out="$dest/$1/$(basename "$2")"
    [ -f "$out" ] && return 0
    mkdir -p "$dest/$1"
    echo "get $2"
    curl -fL --http1.1 --retry 10 --retry-delay 5 --retry-all-errors -C - -sS -o "$out.part" "$2"
    mv "$out.part" "$out"
}

get() { # folder repo path
    fetch "$1" "https://huggingface.co/$2/resolve/main/$3"
}

for g in $groups; do
    case $g in
    image)
        get sd-turbo Green-Sky/SD-Turbo-GGUF sd_turbo-f16-q8_0.gguf ;;
    small)
        get chat ggml-org/Qwen3.5-0.8B-GGUF Qwen3.5-0.8B-Q8_0.gguf
        get chat ggml-org/Qwen3.5-0.8B-GGUF mmproj-Qwen3.5-0.8B-Q8_0.gguf
        get vision ggml-org/SmolVLM2-256M-Video-Instruct-GGUF SmolVLM2-256M-Video-Instruct-Q8_0.gguf
        get vision ggml-org/SmolVLM2-256M-Video-Instruct-GGUF mmproj-SmolVLM2-256M-Video-Instruct-Q8_0.gguf
        get embed ggml-org/embeddinggemma-300M-GGUF embeddinggemma-300M-Q8_0.gguf
        get whisper ggerganov/whisper.cpp ggml-tiny.en.bin
        get onnx/mobilenet onnxmodelzoo/mobilenetv2-12 mobilenetv2-12.onnx
        get onnx/minilm Xenova/all-MiniLM-L6-v2 onnx/model.onnx
        get onnx/minilm Xenova/all-MiniLM-L6-v2 vocab.txt
        get onnx/minilm-int8 Xenova/all-MiniLM-L6-v2 onnx/model_quantized.onnx
        get onnx/minilm-int8 Xenova/all-MiniLM-L6-v2 vocab.txt
        get onnx/yolos Xenova/yolos-tiny onnx/model.onnx
        get onnx/yolos Xenova/yolos-tiny config.json
        fetch coreml https://ml-assets.apple.com/coreml/models/Image/ImageClassification/MobileNetV2/MobileNetV2.mlmodel
        fetch samples https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg ;;
    speech)
        get asr ggml-org/Qwen3-ASR-0.6B-GGUF Qwen3-ASR-0.6B-Q8_0.gguf
        get asr ggml-org/Qwen3-ASR-0.6B-GGUF mmproj-Qwen3-ASR-0.6B-Q8_0.gguf
        get kokoro ggml-org/Kokoro-82M-GGUF Kokoro-82M-F32.gguf
        get kokoro ggml-org/Kokoro-82M-GGUF mmproj-Kokoro-82M-F16.gguf
        get tiny-voca ggml-org/tiny-voca-GGUF tiny-voca-F32.gguf
        get tiny-voca ggml-org/tiny-voca-GGUF mmproj-tiny-voca-F32.gguf
        get ocr ggml-org/LightOnOCR-2-1B-GGUF LightOnOCR-2-1B-Q8_0.gguf
        get ocr ggml-org/LightOnOCR-2-1B-GGUF mmproj-LightOnOCR-2-1B-Q8_0.gguf
        get hibiki ggml-org/hibiki-1b-GGUF hibiki-1b-Q8_0.gguf
        get hibiki ggml-org/hibiki-1b-GGUF mmproj-hibiki-1b-BF16.gguf ;;
    music)
        get yue2 ggml-org/YuE2-3B-GGUF YuE2-3B-Q8_0.gguf
        get yue2 ggml-org/YuE2-3B-GGUF mmproj-YuE2-3B-BF16.gguf ;;
    video)
        get wan samuelchristlie/Wan2.1-T2V-1.3B-GGUF Wan2.1-T2V-1.3B-Q4_0.gguf
        get wan city96/umt5-xxl-encoder-gguf umt5-xxl-encoder-Q3_K_S.gguf
        get wan Comfy-Org/Wan_2.1_ComfyUI_repackaged split_files/vae/wan_2.1_vae.safetensors ;;
    *) echo "unknown group: $g" >&2; exit 2 ;;
    esac
done
echo "models ready in $dest"
