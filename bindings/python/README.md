# omni.cpp for Python

`omni_cpp` runs the same models as the `omni` command: GGUF chat, vision, speech and image models,
ONNX models, and MLX folders on Apple silicon. It wraps omni's C API (`include/omni.h`) with
`ctypes`, so it needs no compiler, only the shared library.

## Install

Build the library, then install the package from the checkout:

```sh
cmake -B build -DOMNI_SHARED=ON && cmake --build build --target omni_shared
pip install ./bindings/python
```

The package looks for `libomni` in `OMNI_LIB`, next to the package, in the checkout's `build/`
folder, and in `/opt/homebrew/lib`, `/usr/local/lib` and `/usr/lib`.

## Use

```python
import omni_cpp as omni

with omni.Model("Qwen3-0.6B-Q4_K_M.gguf") as m:
    print(m.chat("Name three rivers."))
    for piece in m.chat([{"role": "user", "content": "Count to five."}], stream=True):
        print(piece, end="", flush=True)

with omni.Model("ggml-base.en.bin") as w:
    print(w.transcribe("speech.wav"))

with omni.Model("mobilenetv2-12.onnx") as c:
    print(c.run("classify", [omni.Path("cat.png")]).outputs[0].json())
```

`Model(path, **options)` takes the CLI's options (`ctx=8192`, `backend="llama"`, `gpu_layers=0`).
`run(task, inputs, on_token=..., **options)` is the general call. Its inputs can be:

- a `str` for text;
- a `dict` or `list` for JSON;
- `bytes` or a `Path` for a media file;
- a numpy array for a tensor;
- a `(name, value)` pair.

Every output has `.text`, `.json()` and `.array()`.
