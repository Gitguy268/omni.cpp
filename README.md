<div align="center">

# omni.cpp

One local runner for generative models (GGUF) and static graphs (ONNX): chat, code, vision, OCR,
speech, music, images, video, embeddings, tabular data and RL policies, from the command line, a
local server or a browser tab.

[Install](#install) · [Use](#use) · [What runs](#what-runs) · [Speed](#speed) · [Formats](#formats) · [Server](#server) · [Python and Rust](#python-and-rust) · [Browser](#browser) · [Tested](#tested) · [Limits](#limits)

[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![CI](https://github.com/Gitguy268/omni.cpp/actions/workflows/ci.yml/badge.svg)](https://github.com/Gitguy268/omni.cpp/actions/workflows/ci.yml)
[![Pages](https://github.com/Gitguy268/omni.cpp/actions/workflows/pages.yml/badge.svg)](https://gitguy268.github.io/omni.cpp/)
![C++17](https://img.shields.io/badge/C%2B%2B-17-informational)

<img src="docs/images/web.png" alt="The omni web page: Qwen3.5 0.8B describes a photo of a black labrador in one sentence" width="900">

</div>

omni is one program with two paths. The generative path runs GGUF files through
[llama.cpp](https://github.com/ggml-org/llama.cpp), [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)
and [whisper.cpp](https://github.com/ggml-org/whisper.cpp), linked into one binary on one shared
ggml. The static path is omni's own ONNX engine: a protobuf reader, an executor and about 180
operators, including the classic machine-learning ones that scikit-learn exports use. When a model
needs an operator omni does not have yet, omni hands it to ONNX Runtime if that is installed.

On Apple silicon, Llama and Qwen chat models run on Apple's [MLX](https://github.com/ml-explore/mlx)
instead, from the same GGUF file or from an MLX folder, because it reads long prompts faster.
llama.cpp still handles their vocabulary, chat template and grammars.

omni looks at what a file contains, not at its extension, and tells you plainly when a format
cannot run and why.

## Install

With Homebrew, on macOS or Linux:

```sh
brew trust gitguy268/tap
brew install gitguy268/tap/omni
```

Builds for macOS (arm64, with MLX) and Linux (x86_64 and arm64) are also in the [latest release](https://github.com/Gitguy268/omni.cpp/releases/tag/latest).
From source, with CMake 3.20+, Ninja and a C++17 compiler:

```sh
git clone https://github.com/Gitguy268/omni.cpp.git
cd omni.cpp
sh scripts/deps.sh                 # llama.cpp, stable-diffusion.cpp and whisper.cpp at pinned commits
cmake -S . -B build -G Ninja
cmake --build build
./build/omni doctor
```

On a Mac, Metal is used automatically. Install MLX before building (`brew install mlx`) to get the
MLX backend; without it omni uses llama.cpp for everything. `brew install onnxruntime` is
optional: it lets omni run ONNX models that use operators it lacks.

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
omni classify hsemotion_b2_7.onnx face.png --crop 1 --labels emotions.txt    # expression of an aligned face
omni detect yolos-tiny.onnx street.jpg -o boxes.png
omni tabular iris_forest.onnx flowers.csv
omni policy cartpole.onnx --env cartpole
omni tensor anything.onnx '{"input": [[1, 2, 3]]}'
omni serve --models ~/models               # local API and web page on http://127.0.0.1:8080
```

A model's projector (`mmproj`), labels, vocabulary and preprocessing files are picked up from the
same folder. `classify` looks at the middle 87.5% of an image, the ImageNet convention; `--crop 1` uses all of it,
which models for cropped faces need. Run `omni --help` for every option.

## What runs

| Task | Command | Engine | Checked with |
|---|---|---|---|
| Chat and code | `chat`, `complete` | MLX (Llama, Qwen on Apple silicon) or llama.cpp | Qwen3.5 0.8B, Qwen3 0.6B, Llama 3.2 1B and 3B |
| Vision | `see` | llama.cpp (libmtmd) | SmolVLM2 256M, Qwen3.5 0.8B |
| OCR | `ocr` | llama.cpp (libmtmd) | LightOnOCR 2 1B |
| Transcription | `transcribe` | llama.cpp or whisper.cpp | Qwen3-ASR 0.6B, Whisper tiny.en |
| Text to speech | `speak` | llama.cpp (libmtmd) | Kokoro 82M, tiny-voca |
| Speech to speech | `talk` | llama.cpp (libmtmd) | Hibiki 1B (French to English), or an ASR, chat and TTS chain |
| Music | `music` | llama.cpp (libmtmd) | YuE2 3B |
| Embeddings | `embed` | llama.cpp or omni graph | EmbeddingGemma 300M, all-MiniLM-L6-v2 |
| Images | `image` | stable-diffusion.cpp | SD-Turbo |
| Video | `video` | stable-diffusion.cpp | Wan2.1 1.3B (experimental, see limits) |
| Image classification | `classify` | omni graph | MobileNetV2, [HSEmotion](https://huggingface.co/Lucasgitguy-co/hsemotion-onnx) `b0_8` and `b2_7` (facial expression) |
| Object detection | `detect` | omni graph | YOLOS-tiny |
| Text classification | `classify` | omni graph | DistilBERT SST-2 (int8) |
| Tabular data | `tabular` | omni graph | scikit-learn forests, boosting, linear models, SVMs |
| RL policies | `policy` | omni graph | a CartPole policy (balances 500 of 500 steps) |
| Any ONNX graph | `tensor` | omni graph | 174 single-operator tests |

## Speed

Measured on an Apple M4 against llama-server, Ollama, llama-cpp-python, shimmy, mlx-lm, whisper.cpp,
mlx-whisper, faster-whisper and onnxruntime, each on its own format of the same weights. The full
tables, and every place where omni is still behind, are in [bench/RESULTS.md](bench/RESULTS.md).

| | omni |
|---|---|
| Llama and Qwen chat, GGUF | first token after a 4,000-token prompt 14 to 38% sooner than llama-server, Ollama and llama-cpp-python; fastest multi-turn chat; generation level, up to 9% behind on some Llama files |
| Llama and Qwen chat, MLX folders | faster than mlx-lm in every column but one (3% behind there) |
| Whisper | fastest on large-v3-turbo; within 3% of mlx-whisper on base.en |
| ONNX | faster than onnxruntime on YOLOS-tiny and linear models; 1.6 to 2.7 times its time on MiniLM and MobileNet |

`bench/` holds the scripts, so the numbers can be checked on another machine.

### Neural Engine

On an Apple silicon Mac, `--ane` (or `"ane": true` in the options) moves work to the Neural Engine. It is
off by default, because it does not make every model faster. Measured on an M4, on 25 December 2026:

| Model | Without | With `--ane` |
|---|---|---|
| Whisper large-v3-turbo Q5_0, 94 seconds of speech | 10.3 s | 4.6 s |
| Whisper base.en, the same speech | 1.5 s | 1.5 s |
| MobileNetV2, ONNX | 4.5 ms | 0.6 ms |
| MiniLM, ONNX, 128 tokens | 4.8 ms | 21 ms |
| YOLOS-tiny, ONNX | 48 ms | 135 ms |

- Whisper: the encoder runs on the Neural Engine and the rest on the GPU. The word error rate on that
  speech was the same. It needs a second file next to the model, and omni prints the download link when it
  is missing. The first run after a download takes longer (20 seconds for large-v3-turbo), because macOS
  prepares the file.
- ONNX: goes through an installed ONNX Runtime and its Core ML provider. Convolutional models such as
  image classifiers gain, transformers lose. Results differ slightly (up to 0.4% on MobileNetV2), because
  the Neural Engine calculates in 16 bits.
- Core ML files (`.mlpackage`, `.mlmodel`, `.mlmodelc`) run without the option too, and then macOS picks the
  hardware. With `--ane` they stay off the GPU, and `omni info <model> --load --ane` shows how many
  operations go to the Neural Engine.
- Chat models do not use it.

## Formats

`omni info` identifies these by their contents. `tests/formats.py` checks every row with a real or
crafted sample (TensorFlow, Core ML and TFLite are crafted headers, not real exports).

| Format | What omni does |
|---|---|
| `.gguf` | Runs: language, vision, audio, speech and music models through llama.cpp; image and video models through stable-diffusion.cpp |
| `.onnx` | Runs on omni's own engine, or ONNX Runtime when an operator is missing and it is installed |
| Whisper ggml `.bin` | Runs through whisper.cpp |
| Core ML `.mlpackage`, `.mlmodel`, `.mlmodelc` | Runs on macOS through Apple's framework: image classifiers and raw tensors. Refused elsewhere |
| Diffusion `.safetensors`, `.ckpt`, diffusers folders | Handed to stable-diffusion.cpp, which reads `.ckpt` tensors without executing the pickle. Only GGUF diffusion models were run so far |
| Hugging Face folders (`config.json` + safetensors) | `omni convert <folder> -o model.gguf`, through llama.cpp's converter |
| Old llama ggml `.bin` | Says to convert with llama.cpp's `convert_llama_ggml_to_gguf.py` |
| `.tflite`, `.pte`, `.mnn`, ncnn | Identified, not run: each needs its own importer |
| `.pt`, `.pth`, `.pkl`, `.joblib` | Refused: weights without a graph, and pickle can run code |
| TensorFlow `.pb` and SavedModel, Keras `.h5` and `.keras` | Refused: these need TensorFlow or Python |
| TensorRT `.engine`, Hailo `.hef`, RKNN | Refused: tied to one vendor's hardware or OS |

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

## Python and Rust

omni's C API (`include/omni.h`) is also a shared library: build it with `-DOMNI_SHARED=ON`, or
take `lib/libomni` from a release. Two bindings use it.

```python
import omni_cpp as omni                     # pip install ./bindings/python

with omni.Model("Qwen3-0.6B-Q4_K_M.gguf") as m:
    for piece in m.chat("Name three rivers.", stream=True):
        print(piece, end="", flush=True)
```

```rust
// omni = { git = "https://github.com/Gitguy268/omni.cpp" }
let model = omni::Model::load("Qwen3-0.6B-Q4_K_M.gguf", &omni::json!({}))?;
let reply = model.chat(&[omni::Message::user("Name three rivers.")], &omni::json!({}), |_piece| true)?;
```

Both take the same options as the command line (see [docs/OPTIONS.md](docs/OPTIONS.md)), stream
tokens through a callback, and can cancel a run from another thread. Their READMEs are in
[bindings/python](bindings/python/README.md) and [bindings/rust/omni](bindings/rust/omni/README.md).

## Browser

The same core compiles to WebAssembly. [The browser version](https://gitguy268.github.io/omni.cpp/)
(also on [Vercel](https://omni-cpp.vercel.app)) runs models from files you pick on your computer:
nothing is uploaded. `sh scripts/build-web.sh`
builds it into `web/dist`.

There are two builds. The page picks the WebGPU one when the browser has WebGPU and 64-bit
WebAssembly memory, and the CPU one otherwise. Threads need cross-origin isolation: `omni serve`
sends the headers, and on GitHub Pages a small service worker adds them after one reload.

| Browser | Build | Checked |
|---|---|---|
| Chromium | WebGPU | chat 28 tokens/s, a picture question in 1.9 s |
| Chromium | CPU | chat 19 tokens/s, picture question 15.8 s, speech to text, text to speech, MobileNet, MiniLM, Whisper |
| Firefox | CPU | chat 16.5 tokens/s, speech to text, MobileNet |
| WebKit | WebGPU | chat 28.5 tokens/s, speech to text in 1.5 s, MobileNet |

Image and video generation do not work in the browser yet (see [Limits](#limits)).

## Tested

Everything below ran on a MacBook Air M4 with 16 GB, on 29 and 30 November 2026.

| What | How | Result |
|---|---|---|
| Chat speed against stock llama.cpp | Qwen3.5 0.8B Q8_0, 128 tokens, same file | omni 99.7 tokens/s, llama.cpp 101.5 (decode plus sampling) |
| ONNX operators | 175 one-operator models run by onnxruntime and by omni | 175 of 175 match |
| The onnx project's own node tests (onnx 1.23.2) | 1,884 cases from its test definitions, `tests/onnx_node_tests.py` | 1,261 pass, none fail; 623 need what omni lacks: 425 a missing operator, 164 float8, int4 or float4 types, the rest sequence inputs or training modes |
| ONNX conformance data in the onnx package | `simple`, `pytorch-operator`, `pytorch-converted` | 138 of 140; the 2 others use the training-only `Gradient` |
| Real ONNX models against onnxruntime | MobileNetV2, MiniLM fp32 and int8, YOLOS-tiny, 7 scikit-learn models, a CartPole policy | 12 of 12 match |
| HSEmotion against onnxruntime | 34 aligned faces from public-domain NASA photos, both models, 29 December 2026 | same expression on all 34; scores within 0.001 for faces already at the model's input size |
| Core ML files | Apple's MobileNetV2 `.mlmodel` and FastViT-T8 `.mlpackage` on a photo, 25 December 2026 | right class; all operations planned on the Neural Engine |
| Corrupted model files | 3,600 mutations of ONNX, GGUF, safetensors and Whisper files, AddressSanitizer | all rejected or parsed, no memory errors |
| Every task on the command line | the models in [What runs](#what-runs) | right answers: OCR and speech recognition word for word, TTS read back exactly by ASR, Hibiki translates French speech |
| Server | curl and Playwright against every endpoint | works; wrong Host, other origins, paths outside the folder refused |
| Multi-turn chat | `omni chat` with piped input | the second turn sees the first |
| Speech to speech chain | `talk --asr --llm --tts`, "What is the capital of Italy?" | spoken answer "The capital of Italy is Rome." |
| Tokenizer | omni's WordPiece against Hugging Face `tokenizers`, 10 lines with accents, CJK, Korean, Greek, emoji | 10 of 10 identical for MiniLM and DistilBERT |
| Format detection | `tests/formats.py`, one sample per format | 34 of 34 |
| Linux | Ubuntu 24.04 with GCC 13, in Docker | builds; ONNX operator, conformance and format tests pass |
| Browser | Playwright with Chromium, Firefox and WebKit | see the table above |

ONNX speed, one inference after a warm-up, both engines on 8 CPU threads:

| Model | omni | onnxruntime |
|---|---|---|
| YOLOS-tiny, 384 x 512 | 60 ms | 42 ms |
| MobileNetV2 | 5.5 ms | 2.7 ms |
| all-MiniLM-L6-v2 | 2.8 ms | 1.2 ms |
| all-MiniLM-L6-v2 int8 | 6.5 ms | 0.7 ms |
| scikit-learn models, CartPole | 0.01 to 0.1 ms | 0.01 to 0.1 ms |

<details>
<summary>Not tested</summary>

| What | Why |
|---|---|
| Linux and Windows | only CI builds Linux; nothing ran on Windows |
| CUDA, Vulkan, ROCm | no such GPU here; the engines support them, omni does not select backends itself |
| Large models (over 4B parameters) | 16 GB of memory; everything tested is 3B or smaller |
| Running corrupted ONNX graphs | the mutation test covers reading them, not executing them |
| Diffusion `.safetensors`, `.ckpt`, diffusers folders | detection only; no such model was generated with |
| MiniMax Music 3, LFM3-Omni, Qwen3-TTS voice cloning | not downloaded |
| Streaming-only transcription models (Voxtral realtime) | not supported yet |

</details>

## Limits

- Not every model format can run. omni says why for each one (see [Formats](#formats)), and some never will without the frameworks they were made for.
- The ONNX engine is 1.5 to 3 times slower than onnxruntime on vision and language models, and 9 times on int8 transformers. When speed matters, `--use-ort` hands the model to an installed onnxruntime.
- ONNX operators omni lacks include the training ones and some `com.microsoft` fusions such as `Attention`. `omni info <model> --load` lists what a model needs.
- Video is experimental. Wan2.1 1.3B at 416 x 240 made a moving meadow but not the dog in the prompt, oversaturated, and its VAE decode took 9 minutes. ggml's Metal graph optimizer turns Wan's output into NaN, so omni switches it off for diffusion.
- Image and video generation do not work in the browser yet: the WebGPU build crashes because stable-diffusion.cpp uses the GPU from worker threads, and the CPU build cannot read the model.
- The browser's CPU build is limited to 4 GB of memory, which leaves about 2 to 3 GB for a model.
- No training, including reinforcement learning: `policy` runs a trained policy.
- Speed for GGUF models is llama.cpp's; omni adds about 2% overhead.

<details>
<summary>How omni is put together</summary>

- `include/omni.h`: the C API. Values are typed (text, image, audio, video, tensor, JSON), runs
  stream tokens and progress through one callback, and any run can be cancelled.
- `src/core`: format detection, media decoding and encoding, logging.
- `src/gen`: the llama.cpp, stable-diffusion.cpp and whisper.cpp engines, and the offline duplex loop for Moshi-family models.
- `src/graph`: the ONNX engine (protobuf reader, executor, operators, tasks, ONNX Runtime hand-over) and the Core ML one.
- `tools/cli`: the `omni` command and `omni serve`. `tools/web` and `web/`: the browser version.
- `tests`: ONNX tests against onnxruntime, model downloads, test model generation.

All three engines are built against llama.cpp's ggml. stable-diffusion.cpp needs
`GGML_MAX_NAME=160`, which changes the layout of `ggml_tensor`, so it is set for every target.

</details>

## Contributing

Issues and pull requests are welcome; [CONTRIBUTING.md](CONTRIBUTING.md) explains the setup and the
tests. Please report security problems privately, see [SECURITY.md](SECURITY.md).

## License

MIT, see [LICENSE](LICENSE). The engines and libraries omni builds on keep their own licences,
listed in [NOTICE](NOTICE). Models are not included and each has its own licence.
