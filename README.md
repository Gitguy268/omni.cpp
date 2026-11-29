<div align="center">

# omni.cpp

One local runner for generative models (GGUF) and static graphs (ONNX): chat, code, vision, OCR,
speech, music, images, video, embeddings, tabular data and RL policies, from the command line, a
local server or a browser tab.

[Install](#install) · [Use](#use) · [What runs](#what-runs) · [Formats](#formats) · [Server](#server) · [Browser](#browser) · [Tested](#tested) · [Limits](#limits)

[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![CI](https://github.com/Gitguy268/omni.cpp/actions/workflows/ci.yml/badge.svg)](https://github.com/Gitguy268/omni.cpp/actions/workflows/ci.yml)
[![Pages](https://github.com/Gitguy268/omni.cpp/actions/workflows/pages.yml/badge.svg)](https://gitguy268.github.io/omni.cpp/)
![C++17](https://img.shields.io/badge/C%2B%2B-17-informational)

<img src="docs/images/web.png" alt="The omni web page with a chat answer and a generated image" width="900">

</div>

omni is one program with two paths. The generative path runs GGUF files through
[llama.cpp](https://github.com/ggml-org/llama.cpp), [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)
and [whisper.cpp](https://github.com/ggml-org/whisper.cpp), linked into one binary on one shared
ggml. The static path is omni's own ONNX engine: a protobuf reader, an executor and about 200
operators, including the classic machine-learning ones that scikit-learn exports use. When a model
needs an operator omni does not have yet, omni hands it to ONNX Runtime if that is installed.

omni looks at what a file contains, not at its extension, and tells you plainly when a format
cannot run and why.

## Install

From source, on macOS or Linux, with CMake 3.20+, Ninja and a C++17 compiler:

```sh
git clone https://github.com/Gitguy268/omni.cpp.git
cd omni.cpp
sh scripts/deps.sh                 # llama.cpp, stable-diffusion.cpp and whisper.cpp at pinned commits
cmake -S . -B build -G Ninja
cmake --build build
./build/omni doctor
```

On a Mac, Metal is used automatically. `brew install onnxruntime` is optional: it lets omni run ONNX
models that use operators it lacks.

## Use

```sh
omni info model.gguf                       # what a file is and whether omni can run it
omni chat qwen3.5-0.8b.gguf                # interactive chat; code works the same way
omni see qwen3.5-0.8b.gguf photo.jpg "What is in this picture?"
omni ocr lightonocr-2-1b.gguf invoice.png
omni transcribe qwen3-asr-0.6b.gguf meeting.wav
omni speak kokoro-82m.gguf "Hello there." -o hello.wav
omni talk hibiki-1b.gguf french.wav -o english.wav          # speech-to-speech translation
omni talk --asr asr.gguf --llm chat.gguf --tts tts.gguf question.wav -o answer.wav
omni music yue2-3b.gguf "acoustic folk, warm guitar" --duration 30 -o song.wav
omni image sd_turbo.gguf "a lighthouse at sunset, watercolor" -o lighthouse.png
omni video wan2.1-1.3b.gguf "a dog in a meadow" --t5xxl umt5.gguf --vae wan_vae.safetensors -o clip.avi
omni embed embeddinggemma.gguf "first text" "second text"
omni classify mobilenetv2.onnx photo.jpg --labels labels.json
omni detect yolos-tiny.onnx street.jpg -o boxes.png
omni tabular iris_forest.onnx flowers.csv
omni policy cartpole.onnx --env cartpole
omni tensor anything.onnx '{"input": [[1, 2, 3]]}'
omni serve --models ~/models               # local API and web page on http://127.0.0.1:8080
```

A model's projector (`mmproj`), labels, vocabulary and preprocessing files are picked up from the
same folder. Run `omni --help` for every option.

## What runs

| Task | Command | Engine | Checked with |
|---|---|---|---|
| Chat and code | `chat`, `complete` | llama.cpp | Qwen3.5 0.8B |
| Vision | `see` | llama.cpp (libmtmd) | SmolVLM2 256M, Qwen3.5 0.8B |
| OCR | `ocr` | llama.cpp (libmtmd) | LightOnOCR 2 1B |
| Transcription | `transcribe` | llama.cpp or whisper.cpp | Qwen3-ASR 0.6B, Whisper tiny.en |
| Text to speech | `speak` | llama.cpp (libmtmd) | Kokoro 82M, tiny-voca |
| Speech to speech | `talk` | llama.cpp (libmtmd) | Hibiki 1B (French to English), or an ASR, chat and TTS chain |
| Music | `music` | llama.cpp (libmtmd) | YuE2 3B |
| Embeddings | `embed` | llama.cpp or omni graph | EmbeddingGemma 300M, all-MiniLM-L6-v2 |
| Images | `image` | stable-diffusion.cpp | SD-Turbo |
| Video | `video` | stable-diffusion.cpp | Wan2.1 1.3B (experimental, see limits) |
| Image classification | `classify` | omni graph | MobileNetV2 |
| Object detection | `detect` | omni graph | YOLOS-tiny |
| Text classification | `classify` | omni graph | BERT-style exports with `vocab.txt` |
| Tabular data | `tabular` | omni graph | scikit-learn forests, boosting, linear models, SVMs |
| RL policies | `policy` | omni graph | a CartPole policy (balances 500 of 500 steps) |
| Any ONNX graph | `tensor` | omni graph | 174 single-operator tests |

## Formats

`omni info` identifies these by their contents.

| Format | What omni does |
|---|---|
| `.gguf` | Runs: language, vision, audio, speech and music models through llama.cpp; image and video models through stable-diffusion.cpp |
| `.onnx` | Runs on omni's own engine, or ONNX Runtime when an operator is missing and it is installed |
| Whisper ggml `.bin` | Runs through whisper.cpp |
| Diffusion `.safetensors`, `.ckpt`, diffusers folders | Runs through stable-diffusion.cpp. `.ckpt` tensors are read without executing the pickle |
| Hugging Face folders (`config.json` + safetensors) | `omni convert <folder> -o model.gguf`, through llama.cpp's converter |
| Old llama ggml `.bin` | Says to convert with llama.cpp's `convert_llama_ggml_to_gguf.py` |
| `.tflite`, `.pte`, `.mnn`, ncnn | Identified, not run: each needs its own importer |
| `.pt`, `.pth`, `.pkl`, `.joblib` | Refused: weights without a graph, and pickle can run code |
| TensorFlow `.pb` and SavedModel, Keras `.h5` and `.keras` | Refused: these need TensorFlow or Python |
| CoreML, TensorRT `.engine`, Hailo `.hef`, RKNN | Refused: tied to one vendor's hardware or OS |

## Server

`omni serve --models <folder>` serves a web page and an HTTP API on 127.0.0.1:8080, with one model
in memory at a time.

| Endpoint | Purpose |
|---|---|
| `GET /v1/models` | Runnable models in the folder, and the loaded one |
| `POST /v1/load`, `/v1/unload` | Switch models |
| `POST /v1/run` | Any task: `{"task", "inputs", "options", "stream"}`; streams tokens and progress as server-sent events |
| `POST /v1/chat/completions` | OpenAI-style chat, streaming and images |
| `POST /v1/embeddings` | OpenAI-style embeddings |
| `POST /v1/audio/transcriptions`, `/v1/audio/speech` | OpenAI-style speech in and out |
| `POST /v1/images/generations` | OpenAI-style images |

It refuses requests whose Host is not localhost and requests from other websites, and it loads
models only from the given folder. `--allow-remote` is needed to listen on another address.

## Browser

The same core compiles to WebAssembly. [The browser version](https://gitguy268.github.io/omni.cpp/)
runs models from files you pick on your computer: nothing is uploaded. `sh scripts/build-web.sh`
builds it into `web/dist`.

TBD

## Tested

TBD

## Limits

TBD

<details>
<summary>How omni is put together</summary>

- `include/omni.h`: the C API. Values are typed (text, image, audio, video, tensor, JSON), runs
  stream tokens and progress through one callback, and any run can be cancelled.
- `src/core`: format detection, media decoding and encoding, logging.
- `src/gen`: the llama.cpp, stable-diffusion.cpp and whisper.cpp engines, and the offline duplex loop for Moshi-family models.
- `src/graph`: the ONNX engine: protobuf reader, executor, operators, tasks, ONNX Runtime hand-over.
- `tools/cli`: the `omni` command and `omni serve`. `tools/web` and `web/`: the browser version.
- `tests`: ONNX tests against onnxruntime, model downloads, test model generation.

All three engines are built against llama.cpp's ggml. stable-diffusion.cpp needs
`GGML_MAX_NAME=160`, which changes the layout of `ggml_tensor`, so it is set for every target.

</details>

## License

MIT, see [LICENSE](LICENSE). The engines and libraries omni builds on keep their own licences,
listed in [NOTICE](NOTICE). Models are not included and each has its own licence.
