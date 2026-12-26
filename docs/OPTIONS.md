# Options

On the command line every option is `--key value`. Through the C API, the Python and Rust
bindings and `omni serve`, the same keys go in a JSON object. Load options apply when a model is
opened; run options apply to one request.

## Load options

| option | default | for | what it does |
|---|---|---|---|
| `backend` | `auto` | GGUF chat | `auto` runs Llama and Qwen models on MLX when the build has it (Apple silicon) and everything else on llama.cpp. `mlx` and `llama` force one. |
| `ctx` | model's, at most 8192 | GGUF | Context length in tokens. |
| `gpu_layers` | `-1` (all) | GGUF | Layers on the GPU; `0` keeps everything on the CPU. |
| `threads` | llama.cpp's default; Whisper: all cores, at most 8 | GGUF, Whisper | CPU threads. |
| `mmproj` | found next to the model | GGUF | The projector for images and audio; `none` turns it off. |
| `chat_template` | the model's | GGUF | A Jinja chat template to use instead. |
| `mlx_dtype` | `f16` | MLX | Activations in `f16`, `bf16` or `f32`. omni falls back to llama.cpp by itself if 16-bit numbers overflow. |
| `vae`, `t5xxl`, `clip_l`, `clip_g` | none | diffusion | Separate VAE and text-encoder files. |
| `use_ort` | `false` | ONNX | Run the model on an installed ONNX Runtime. |
| `no_ort` | `false` | ONNX | Never hand the model to ONNX Runtime, even when an operator is missing. |
| `ane` | `false` | Whisper, ONNX, Core ML | Use the Neural Engine of an Apple silicon Mac, see [the README](../README.md#neural-engine). Ignored, with a message, on other machines. |
| `labels` | none | ONNX | A text file with one class name per line. |

## Run options

### Text

| option | default | what it does |
|---|---|---|
| `max_tokens` | 1024 | Most tokens to generate. |
| `temperature` | 0.7 (0 for OCR and transcription) | 0 picks the likeliest token every time. |
| `top_k`, `top_p`, `min_p` | 40, 0.95, 0.05 | Sampling limits, applied in llama.cpp's order. |
| `seed` | random | Fixed seed for repeatable sampling. |
| `repeat_penalty` | 1.0 | Penalises repeated tokens. On MLX this moves the model to llama.cpp. |
| `stop` | none | List of strings that end the reply. |
| `system` | none | System message for `chat`. |
| `think` | `false` | Lets reasoning models think before they answer. |
| `json_schema`, `grammar` | none | Constrains the output. On MLX this moves the model to llama.cpp. |
| `ignore_eos` | `false` | Keeps generating past the end token (for benchmarks). |

### Speech

| option | default | what it does |
|---|---|---|
| `language` | `auto` (`en` for English-only models) | Language of the recording or of the speech to make. |
| `translate` | `false` | Whisper: translate into English. |
| `timestamps` | `true` | Whisper: decode segment times. `false` is up to twice as fast but Whisper then often drops words at the end of a 30-second window. |
| `voice`, `speaker_text` | model's | Text to speech: a built-in voice, or the words of a reference recording. |
| `speed` | 1.0 | Text to speech: speaking rate. |
| `steps` | model's | Text to speech: flow-matching steps. |
| `tags`, `duration`, `max_frames` | none | Music: style tags, length in seconds, frame limit. |
| `tail` | 5 | Duplex speech: seconds the model may keep talking after the input ends. |

### Images and video

| option | default | what it does |
|---|---|---|
| `width`, `height` | 512 × 512 (480 × 272 video) | Output size. |
| `steps`, `cfg`, `seed` | model's | Diffusion steps, guidance scale and seed. |
| `negative` | none | Negative prompt. |
| `sampler`, `scheduler`, `flow_shift` | model's | stable-diffusion.cpp's sampler settings. |
| `strength` | 0.75 | Image to image: how far to move from the input. |
| `frames`, `fps` | 17, 16 | Video length and rate. |
| `vae_tiling` | on for video | Decodes in tiles to save memory. |

### ONNX

| option | default | what it does |
|---|---|---|
| `top` | 5 | Classification: how many classes to return. |
| `iou`, `threshold` | 0.45, model's | Detection: overlap limit and score threshold. |
| `size`, `crop`, `mean`, `std`, `raw_pixels` | from the model | Image preprocessing. |
| `raw` | `false` | Return the raw output tensors instead of labelled results. |
| `episodes`, `env` | 5, none | `policy`: run a Gymnasium environment for this many episodes. |

## Server options

`omni serve` takes `--host` (127.0.0.1), `--port` (8080), `--model` or `--models DIR`, and
`--allow-remote`. `--allow-remote` turns off both the Host and the Origin checks, so use it only
on a trusted network.
