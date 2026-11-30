#!/bin/sh
# Downloads the models used by the speed benchmark (about 9 GB). Resumable.
# Usage: sh bench/models.sh [destination]   (default ../omni-models/bench)
# The same weights are fetched in each runner's format: GGUF for llama.cpp-based runners,
# MLX folders for mlx-lm, CTranslate2 folders for faster-whisper. Each keeps its own licence.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
dest=${1:-"$root/../omni-models/bench"}

get() { # folder repo path
    out="$dest/$1/$(basename "$3")"
    [ -f "$out" ] && return 0
    mkdir -p "$dest/$1"
    echo "get $2 $3"
    curl -fL --http1.1 --retry 10 --retry-delay 5 --retry-all-errors -C - -sS -o "$out.part" "https://huggingface.co/$2/resolve/main/$3"
    mv "$out.part" "$out"
}
snap() { # folder repo: whole small repo (MLX / CTranslate2 folders)
    [ -f "$dest/$1/.done" ] && return 0
    echo "snap $2"
    hf download "$2" --local-dir "$dest/$1" >/dev/null
    touch "$dest/$1/.done"
}

# chat: GGUF
get gguf unsloth/Qwen3-0.6B-GGUF Qwen3-0.6B-Q4_K_M.gguf
get gguf Qwen/Qwen3-0.6B-GGUF Qwen3-0.6B-Q8_0.gguf
get gguf bartowski/Llama-3.2-1B-Instruct-GGUF Llama-3.2-1B-Instruct-Q4_K_M.gguf
get gguf bartowski/Llama-3.2-1B-Instruct-GGUF Llama-3.2-1B-Instruct-Q4_0.gguf
get gguf bartowski/Llama-3.2-1B-Instruct-GGUF Llama-3.2-1B-Instruct-Q8_0.gguf
get gguf bartowski/Llama-3.2-3B-Instruct-GGUF Llama-3.2-3B-Instruct-Q4_K_M.gguf
# chat: MLX
snap mlx/Qwen3-0.6B-4bit mlx-community/Qwen3-0.6B-4bit
snap mlx/Qwen3-0.6B-8bit mlx-community/Qwen3-0.6B-8bit
snap mlx/Llama-3.2-1B-Instruct-4bit mlx-community/Llama-3.2-1B-Instruct-4bit
snap mlx/Llama-3.2-1B-Instruct-8bit mlx-community/Llama-3.2-1B-Instruct-8bit
snap mlx/Llama-3.2-3B-Instruct-4bit mlx-community/Llama-3.2-3B-Instruct-4bit
# speech to text
get whisper ggerganov/whisper.cpp ggml-base.en.bin
get whisper ggerganov/whisper.cpp ggml-large-v3-turbo-q8_0.bin
snap ct2/whisper-base.en Systran/faster-whisper-base.en
snap ct2/whisper-large-v3-turbo deepdml/faster-whisper-large-v3-turbo-ct2
snap mlx/whisper-base.en mlx-community/whisper-base.en-mlx
snap mlx/whisper-large-v3-turbo mlx-community/whisper-large-v3-turbo
# ONNX
get onnx/resnet50 onnxmodelzoo/resnet50-v1-12 resnet50-v1-12.onnx
echo "bench models in $dest"
