# Speed results

How omni compares with other local runners on one Apple M4 (16 GB), each runner on its own native
format of the same weights. How the numbers were made is in [README.md](README.md); the raw JSON is
in `results/`.

## Summary

| | omni against the others |
|---|---|
| Chat, MLX folders | against mlx-lm on the same files: faster in every column but one (Llama 1B 4-bit after a 4k prompt, 3% behind); up to 11% more tokens per second, the first token after a 4k prompt up to 41% sooner, conversations up to twice as fast, and load in under half the time |
| Chat, GGUF files (omni's default: MLX for Llama and Qwen) | against llama-server, Ollama and llama-cpp-python: the first token after a 4k prompt 14 to 38% sooner, and the fastest four-turn conversation on every model. Generation speed is level, except the rows listed below |
| Speech to text | the fastest on Whisper large-v3-turbo; within 3% of mlx-whisper on base.en; whisper.cpp and faster-whisper are slower |
| ONNX | faster than onnxruntime on YOLOS-tiny and on the linear, ridge, SVR and policy models; slower on the rest, listed below |

## Where omni is still behind, and why

- **Loading a GGUF file for MLX** takes 0.03 to 0.4 s longer than llama.cpp, because the weights are
  repacked into MLX's layout (llama.cpp maps the file and reads it lazily). MLX folders load as fast
  as llama.cpp.
- **Generation speed on some Llama GGUF files** is 5 to 9% below llama-server or Ollama with the MLX
  backend. MLX stores a Q4_K block with 16-bit scales per 32 weights and requantizes Q6_K parts to
  6-bit, so it reads a few percent more bytes per token than llama.cpp's own kernels.
  `--backend llama` gives llama.cpp's speed for generation-heavy use; MLX keeps its large lead on
  reading prompts.
- **ONNX transformers and convolutions**: MiniLM is 1.6x, MiniLM int8 2.7x (it was 9x) and
  MobileNetV2 1.8x onnxruntime's time. onnxruntime fuses attention, layer norm and convolution
  blocks into single kernels; omni runs the graph operator by operator. Tree ensembles (gradient
  boosting, random forest) are 2 to 8x slower in absolute times of a few microseconds.

Machine: Apple M4, 16 GB, macOS 27.2.1, 2026-11-30. Medians of 5 warm runs (chat), 3 (speech) and 50 (ONNX). **Bold** is the best in each column. The bar this project sets itself: omni within 3% of the fastest runner that reads the same format.

## chat: qwen3-0.6b-q4

| runner | load s | first token, 512-token prompt (ms) | tokens/s after a 512 prompt | first token, 4k prompt (ms) | tokens/s after a 4k prompt | 4-turn chat (s) | peak RSS (MB) | note |
|---|---|---|---|---|---|---|---|---|
| omni | 0.55 | **173.4** | 162.3 | **1,615.7** | 103.8 | **0.66** | 557 |  |
| omni-llama.cpp | **0.48** | 188.5 | 158.1 | 1,978.5 | 90.6 | 0.76 | 1435 |  |
| omni-mlx-folder | 0.52 | 176.3 | **187.9** | 1,621.2 | **112.9** | 0.67 | **540** |  |
| llama-server | 0.52 | 209.6 | 145.5 | 2,127.1 | 96.4 | 1.3 | 3298 |  |
| ollama | 0.55 | 209.0 | 158.5 | 2,083.2 | 100.7 | 1.35 | 3246 |  |
| llama-cpp-python | 0.53 | 274.4 | 135.5 | 3,901.4 | 89.5 | 1.81 | 3827 |  |
| mlx-lm | 1.35 | 191.8 | 175.2 | 2,746.8 | 104.4 | 1.46 | 782 |  |

## chat: qwen3-0.6b-q8

| runner | load s | first token, 512-token prompt (ms) | tokens/s after a 512 prompt | first token, 4k prompt (ms) | tokens/s after a 4k prompt | 4-turn chat (s) | peak RSS (MB) | note |
|---|---|---|---|---|---|---|---|---|
| omni | 0.5 | **179.2** | 114.1 | **1,658.9** | 81.7 | **0.7** | **803** |  |
| omni-llama.cpp | **0.48** | 220.6 | 110.7 | 2,385.9 | 75.8 | 0.77 | 1666 |  |
| omni-mlx-folder | 0.53 | 203.6 | 116.7 | 2,073.8 | **83.3** | 0.71 | 824 |  |
| llama-server | 0.51 | 236.0 | 108.9 | 2,666.3 | 82.0 | 1.68 | 3528 |  |
| ollama | 0.55 | 214.1 | **120.3** | 2,775.2 | 82.9 | 1.82 | 3556 |  |
| llama-cpp-python | 0.54 | 334.9 | 97.8 | 3,640.3 | 78.7 | 1.98 | 4039 |  |
| mlx-lm | 1.35 | 240.5 | 111.6 | 2,477.4 | 83.2 | 1.67 | 1066 |  |

## chat: llama3.2-1b-q4

| runner | load s | first token, 512-token prompt (ms) | tokens/s after a 512 prompt | first token, 4k prompt (ms) | tokens/s after a 4k prompt | 4-turn chat (s) | peak RSS (MB) | note |
|---|---|---|---|---|---|---|---|---|
| omni | 0.68 | 410.1 | 95.7 | **3,168.9** | 86.1 | **0.76** | 985 |  |
| omni-llama.cpp | **0.47** | **336.9** | 94.5 | 4,118.8 | 87.3 | 0.97 | 1201 |  |
| omni-mlx-folder | 0.57 | 482.7 | **119.3** | 3,902.4 | 99.3 | 0.84 | **931** |  |
| llama-server | 0.52 | 449.5 | 93.7 | 4,387.2 | 93.2 | 0.96 | 1745 |  |
| ollama | 0.55 | 391.6 | 97.8 | 4,467.9 | 90.0 | 1.11 | 1777 |  |
| llama-cpp-python | 0.54 | 751.1 | 87.9 | 6,231.6 | 82.8 | 1.57 | 3236 |  |
| mlx-lm | 1.34 | 490.7 | 117.3 | 4,070.3 | **102.1** | 0.95 | 1198 |  |

## chat: llama3.2-1b-q8

| runner | load s | first token, 512-token prompt (ms) | tokens/s after a 512 prompt | first token, 4k prompt (ms) | tokens/s after a 4k prompt | 4-turn chat (s) | peak RSS (MB) | note |
|---|---|---|---|---|---|---|---|---|
| omni | 0.61 | **369.1** | 62.3 | 3,532.8 | 60.4 | 0.88 | 1506 |  |
| omni-llama.cpp | **0.48** | 432.1 | 67.3 | 3,844.7 | 60.6 | 0.87 | 1690 |  |
| omni-mlx-folder | 0.54 | 407.2 | 68.5 | **3,333.2** | 64.8 | **0.82** | **1471** |  |
| llama-server | 0.53 | 403.9 | 68.6 | 4,119.3 | **65.4** | 0.94 | 2234 |  |
| ollama | 0.55 | 410.9 | **68.7** | 4,528.2 | 65.2 | 1.27 | 2268 |  |
| llama-cpp-python | 0.54 | 772.5 | 65.1 | 6,092.2 | 61.7 | 1.64 | 3726 |  |
| mlx-lm | 1.35 | 481.4 | 67.2 | 4,027.3 | 63.2 | 1.04 | 1692 |  |

## chat: llama3.2-3b-q4

| runner | load s | first token, 512-token prompt (ms) | tokens/s after a 512 prompt | first token, 4k prompt (ms) | tokens/s after a 4k prompt | 4-turn chat (s) | peak RSS (MB) | note |
|---|---|---|---|---|---|---|---|---|
| omni | 0.93 | **1,203.2** | 42.6 | **9,007.1** | 36.4 | 4.86 | 2240 |  |
| omni-llama.cpp | 0.55 | 1,609.8 | 41.7 | 11,710.3 | 35.8 | 5.11 | 3004 |  |
| omni-mlx-folder | 0.6 | 1,552.6 | **48.6** | 10,203.0 | **41.6** | **3.61** | **1994** |  |
| llama-server | **0.52** | 1,598.6 | 41.6 | 12,884.7 | 32.9 | 5.17 | 4884 |  |
| ollama | 0.56 | 1,828.5 | 35.9 | 13,781.8 | 31.0 | 5.16 | 4920 |  |
| llama-cpp-python | 0.8 | 1,877.3 | 41.0 | 14,253.7 | 32.7 | 5.78 | 5036 |  |
| mlx-lm | 1.35 | 1,724.6 | 43.9 | 11,083.9 | 39.5 | 3.88 | 2245 |  |

## stt: whisper-base.en

| runner | seconds | real-time factor | note |
|---|---|---|---|
| omni | 0.711 | 0.0144 |  |
| whisper.cpp | 0.766 | 0.0155 |  |
| faster-whisper | 1.56 | 0.0316 |  |
| mlx-whisper | **0.693** | **0.014** |  |

## stt: whisper-large-v3-turbo

| runner | seconds | real-time factor | note |
|---|---|---|---|
| omni | **2.91** | **0.0588** |  |
| whisper.cpp | 3.13 | 0.0634 |  |
| faster-whisper | 14.3 | 0.29 |  |
| mlx-whisper | 2.98 | 0.0602 |  |

## onnx: cartpole

| runner | ms per run | note |
|---|---|---|
| omni | **0.002** |  |
| onnxruntime | 0.004 |  |

## onnx: diabetes_boosting

| runner | ms per run | note |
|---|---|---|
| omni | 0.049 |  |
| onnxruntime | **0.006** |  |

## onnx: diabetes_ridge

| runner | ms per run | note |
|---|---|---|
| omni | **0.001** |  |
| onnxruntime | 0.004 |  |

## onnx: diabetes_svr

| runner | ms per run | note |
|---|---|---|
| omni | **0.046** |  |
| onnxruntime | 0.101 |  |

## onnx: iris_boosting_binary

| runner | ms per run | note |
|---|---|---|
| omni | 0.008 |  |
| onnxruntime | **0.005** |  |

## onnx: iris_forest

| runner | ms per run | note |
|---|---|---|
| omni | 0.033 |  |
| onnxruntime | **0.006** |  |

## onnx: iris_logistic

| runner | ms per run | note |
|---|---|---|
| omni | **0.003** |  |
| onnxruntime | 0.011 |  |

## onnx: iris_svc

| runner | ms per run | note |
|---|---|---|
| omni | 0.015 |  |
| onnxruntime | **0.01** |  |

## onnx: minilm

| runner | ms per run | note |
|---|---|---|
| omni | 1.65 |  |
| onnxruntime | **1.05** |  |

## onnx: minilm_int8

| runner | ms per run | note |
|---|---|---|
| omni | 1.82 |  |
| onnxruntime | **0.67** |  |

## onnx: mobilenet

| runner | ms per run | note |
|---|---|---|
| omni | 5.04 |  |
| onnxruntime | **2.75** |  |

## onnx: yolos

| runner | ms per run | note |
|---|---|---|
| omni | **36.0** |  |
| onnxruntime | 41.7 |  |

## Where omni is not yet within the bar

- chat qwen3-0.6b-q4, omni (gguf): load s 0.55 vs llama-server 0.52 (6% behind)
- chat qwen3-0.6b-q8, omni (gguf): tokens/s after a 512 prompt 114.1 vs ollama 120.3 (5% behind)
- chat llama3.2-1b-q4, omni (gguf): load s 0.68 vs llama-server 0.52 (31% behind)
- chat llama3.2-1b-q4, omni (gguf): first token, 512-token prompt (ms) 410.1 vs ollama 391.6 (5% behind)
- chat llama3.2-1b-q4, omni (gguf): tokens/s after a 4k prompt 86.1 vs llama-server 93.2 (8% behind)
- chat llama3.2-1b-q8, omni (gguf): load s 0.61 vs llama-server 0.53 (15% behind)
- chat llama3.2-1b-q8, omni (gguf): tokens/s after a 512 prompt 62.3 vs ollama 68.7 (9% behind)
- chat llama3.2-1b-q8, omni (gguf): tokens/s after a 4k prompt 60.4 vs llama-server 65.4 (8% behind)
- chat llama3.2-3b-q4, omni (gguf): load s 0.93 vs llama-server 0.52 (79% behind)
- onnx diabetes_boosting, omni: ms per run 0.049 vs onnxruntime 0.006 (717% behind)
- onnx iris_boosting_binary, omni: ms per run 0.008 vs onnxruntime 0.005 (60% behind)
- onnx iris_forest, omni: ms per run 0.033 vs onnxruntime 0.006 (450% behind)
- onnx iris_svc, omni: ms per run 0.015 vs onnxruntime 0.01 (50% behind)
- onnx minilm, omni: ms per run 1.65 vs onnxruntime 1.05 (56% behind)
- onnx minilm_int8, omni: ms per run 1.82 vs onnxruntime 0.67 (171% behind)
- onnx mobilenet, omni: ms per run 5.04 vs onnxruntime 2.75 (83% behind)
