#!/bin/sh
# Fetches the three engines at pinned commits into third_party/. Re-run after changing a pin.
set -eu
cd "$(dirname "$0")/.."
LLAMA=918fe468dbaae80bcdaf975c1b368023f2578ead   # ggml-org/llama.cpp, MIT (also provides ggml)
SD=3d0df004429e5fe2f3bd0005873721ece7c0a3ea      # leejet/stable-diffusion.cpp, MIT
WHISPER=79b11911d9d38c4be2fc7dc8b4efeff3324c090f # ggml-org/whisper.cpp, MIT

fetch() { # dir repo sha
    dir=third_party/$1
    [ "$(cat "$dir/.pin" 2>/dev/null || true)" = "$3" ] && return 0
    rm -rf "$dir" "$dir.tmp"
    mkdir -p "$dir.tmp"
    curl -fsSL "https://codeload.github.com/$2/tar.gz/$3" | tar -xzf - -C "$dir.tmp" --strip-components 1
    echo "$3" > "$dir.tmp/.pin"
    mv "$dir.tmp" "$dir"
    echo "fetched $1 @ $3"
}
mkdir -p third_party
fetch llama.cpp ggml-org/llama.cpp "$LLAMA"
fetch stable-diffusion.cpp leejet/stable-diffusion.cpp "$SD"
fetch whisper.cpp ggml-org/whisper.cpp "$WHISPER"
# exFAT/macOS leaves AppleDouble files that CMake globs would compile.
find . -name '._*' -type f -delete
