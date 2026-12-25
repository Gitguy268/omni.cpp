"""Makes one small sample per model format and checks what `omni info` says about it.
Samples are real files where a library makes them cheaply (pickle, NumPy, zip) and crafted
headers otherwise. usage: python tests/formats.py <omni binary> <scratch folder>
needs: numpy, onnx
"""

import io
import json
import os
import pickle
import struct
import subprocess
import sys
import zipfile

import numpy as np
import onnx
from onnx import TensorProto, helper

omni, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)


def path(name):
    return os.path.join(out, name)


def write(name, data):
    with open(path(name), "wb") as f:
        f.write(data)
    return path(name)


def safetensors(name, tensor_names):
    header = {n: {"dtype": "F32", "shape": [1], "data_offsets": [4 * i, 4 * i + 4]} for i, n in enumerate(tensor_names)}
    raw = json.dumps(header).encode()
    return write(name, struct.pack("<Q", len(raw)) + raw + b"\0" * (4 * len(tensor_names)))


def zipped(name, files, stored=True):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED) as z:
        for n, data in files.items():
            z.writestr(n, data)
    return write(name, buf.getvalue())


def gguf(name, arch, tensors, kind=None):
    def s(text):
        b = text.encode()
        return struct.pack("<Q", len(b)) + b
    kv = [("general.architecture", arch)] + ([("general.type", kind)] if kind else [])
    body = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for k, v in kv:
        body += s(k) + struct.pack("<I", 8) + s(v)
    for t in tensors:
        body += s(t) + struct.pack("<I", 1) + struct.pack("<Q", 1) + struct.pack("<IQ", 0, 0)
    return write(name, body + b"\0" * 64)


onnx_graph = helper.make_graph([helper.make_node("Relu", ["x"], ["y"])], "g",
                               [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
                               [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])])
onnx.save(helper.make_model(onnx_graph), path("relu.onnx"))

np.save(path("array.npy"), np.zeros(3))
np.savez(path("arrays.npz"), a=np.zeros(3))
os.makedirs(path("hf"), exist_ok=True)
os.makedirs(path("saved_model"), exist_ok=True)
os.makedirs(path("model.mlpackage/Data"), exist_ok=True)
os.makedirs(path("model.mlmodelc"), exist_ok=True)
os.makedirs(path("diffusers"), exist_ok=True)
for p_, data in [("hf/config.json", b"{}"), ("saved_model/saved_model.pb", b"\x08\x01"),
                 ("model.mlpackage/Manifest.json", b"{}"), ("model.mlmodelc/coremldata.bin", b"\0"),
                 ("diffusers/model_index.json", b"{}")]:
    write(p_, data)
safetensors("hf/model.safetensors", ["model.layers.0.self_attn.q_proj.weight"])

node = b"\x0a\x03abc"  # NodeDef with a name
cases = [
    # file, expected format, expected runnable
    ("relu.onnx", "onnx", True),
    (gguf("chat.gguf", "llama", ["token_embd.weight", "blk.0.attn_q.weight"]), "gguf", True),
    (gguf("mmproj.gguf", "clip", ["v.patch_embd.weight"], "mmproj"), "gguf", False),
    (gguf("lora.gguf", "llama", ["blk.0.attn_q.weight.lora_a"], "adapter"), "gguf", False),
    (gguf("video.gguf", "wan", ["blocks.0.self_attn.q.weight", "patch_embedding.weight"]), "gguf", True),
    (write("whisper.bin", struct.pack("<III", 0x67676D6C, 51864, 1500) + b"\0" * 64), "whisper ggml", True),
    (write("old-llama.bin", struct.pack("<III", 0x67676A74, 3, 32000) + b"\0" * 64), "ggml (legacy)", False),
    (safetensors("unet.safetensors", ["model.diffusion_model.input_blocks.0.0.weight"]), "safetensors", True),
    (safetensors("llm.safetensors", ["model.layers.0.mlp.up_proj.weight"]), "safetensors", False),
    (safetensors("lora.safetensors", ["lora_unet_down.lora_down.weight"]), "safetensors", False),
    (zipped("sd.ckpt", {"archive/data.pkl": b"\x80\x02}q\x00X\x16\x00\x00\x00model.diffusion_model.q\x01.", "archive/version": b"3"}),
     "torch checkpoint", True),
    (zipped("weights.pt", {"archive/data.pkl": pickle.dumps({"w": 1}), "archive/version": b"3"}), "pytorch", False),
    (zipped("script.pt", {"archive/code/__torch__/m.py": b"", "archive/constants.pkl": b"", "archive/data.pkl": b""}),
     "torchscript", False),
    (zipped("model.keras", {"config.json": b"{}", "model.weights.h5": b"", "metadata.json": b"{}"}), "keras", False),
    ("arrays.npz", "npz", False),
    (zipped("other.zip", {"readme.txt": b"hi"}, stored=False), "zip", False),
    ("array.npy", "npy", False),
    (write("model.pkl", pickle.dumps({"weights": [1, 2, 3]}, protocol=4)), "pickle", False),
    (write("model.h5", b"\x89HDF\r\n\x1a\n" + b"\0" * 64), "hdf5", False),
    (write("model.tflite", b"\x1c\0\0\0TFL3" + b"\0" * 64), "tflite", False),
    (write("model.pte", b"\0\0\0\0ET12" + b"\0" * 64), "executorch", False),
    (write("model.litertlm", b"LITERTLM" + b"\0" * 64), "litert-lm", False),
    (write("model.engine", b"ftrt" + b"\0" * 64), "tensorrt", False),
    (write("model.rknn", b"RKNN" + b"\0" * 64), "rknn", False),
    (write("model.param", b"7767517\n2 2\n"), "ncnn", False),
    (write("graph.pb", b"\x0a" + bytes([len(node)]) + node), "tensorflow", False),
    (write("model.mlmodel", b"\x08\x04\x12\x00"), "coreml", sys.platform == "darwin"),
    (write("model.hef", os.urandom(64)), "hef", False),
    (write("model.mnn", os.urandom(64)), "mnn", False),
    (write("model.pdmodel", os.urandom(64)), "paddle", False),
    ("hf", "hugging face folder", False),
    ("saved_model", "tensorflow", False),
    ("model.mlpackage", "coreml", sys.platform == "darwin"),
    ("model.mlmodelc", "coreml", sys.platform == "darwin"),
    ("diffusers", "diffusers folder", True),
]

bad = 0
for name, fmt, runnable in cases:
    p_ = name if os.path.isabs(name) else path(name)
    got = json.loads(subprocess.run([omni, "info", p_], capture_output=True, text=True).stdout)
    ok = got.get("format") == fmt and got.get("runnable") == runnable
    bad += not ok
    reason = got.get("reason", got.get("engine", ""))
    print(f"{'ok  ' if ok else 'FAIL'} {os.path.basename(p_):22} {got.get('format')!s:20} runnable={got.get('runnable')!s:5} {reason[:70]}")
print(f"{len(cases) - bad} of {len(cases)} formats identified as expected")
sys.exit(1 if bad else 0)
