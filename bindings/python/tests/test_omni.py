"""Needs libomni (OMNI_LIB or the checkout's build/) and the test models: OMNI_MODELS points at
../omni-models (sh tests/models.sh small, sh bench/models.sh)."""
import json
import os
import sys
import threading
from pathlib import Path

import pytest

import omni_cpp as omni

MODELS = Path(os.environ.get("OMNI_MODELS", Path(__file__).resolve().parents[3].parent / "omni-models"))


def need(rel):
    p = MODELS / rel
    if not p.exists():
        pytest.skip(f"{p} is missing")
    return p


def test_version_and_inspect():
    assert omni.version()
    info = omni.inspect(need("whisper/ggml-tiny.en.bin"))
    assert info["engine"] == "whisper"


def test_chat_greedy_and_stream():
    with omni.Model(need("bench/gguf/Qwen3-0.6B-Q4_K_M.gguf")) as m:
        a = m.chat("What is 2 + 3? Answer with the number only.", temperature=0, max_tokens=8)
        assert "5" in a
        pieces = list(m.chat("Say hello.", stream=True, temperature=0, max_tokens=8))
        assert pieces and "".join(pieces).strip()


def test_stream_cancel_by_stopping_early():
    with omni.Model(need("bench/gguf/Qwen3-0.6B-Q4_K_M.gguf")) as m:
        got = []
        for piece in m.chat("Write a long story.", stream=True, max_tokens=500):
            got.append(piece)
            if len(got) == 3:
                break
        assert len(got) == 3
        assert m.chat("Say yes.", temperature=0, max_tokens=4)  # still usable


def test_cancel_from_another_thread():
    with omni.Model(need("bench/gguf/Qwen3-0.6B-Q4_K_M.gguf")) as m:
        threading.Timer(0.3, m.cancel).start()
        with pytest.raises(omni.OmniError) as e:
            m.run("complete", ["Once upon a time"], max_tokens=4000, ignore_eos=True)
        assert e.value.status == "cancelled"


def test_transcribe():
    with omni.Model(need("whisper/ggml-tiny.en.bin")) as w:
        text = w.transcribe(str(need("samples/speech.wav")))
        assert len(text.split()) > 3


def test_classify_tensor_output():
    np = pytest.importorskip("numpy")
    with omni.Model(need("onnx/mobilenet/mobilenetv2-12.onnx")) as c:
        x = np.zeros((1, 3, 224, 224), np.float32)
        res = c.run("tensor", [("input", x)])
        out = res.outputs[0].array()
        assert out.shape == (1, 1000)


def test_neural_engine_gives_the_same_class():
    # Also passes without one: then the option is ignored.
    np = pytest.importorskip("numpy")
    path = need("onnx/mobilenet/mobilenetv2-12.onnx")
    x = np.random.default_rng(0).standard_normal((1, 3, 224, 224)).astype(np.float32)
    best = []
    for ane in (False, True):
        with omni.Model(path, ane=ane) as c:
            best.append(int(c.run("tensor", [("input", x)]).outputs[0].array().argmax()))
    assert best[0] == best[1]


@pytest.mark.skipif(sys.platform != "darwin", reason="Core ML is part of macOS")
def test_coreml_classify():
    with omni.Model(need("coreml/MobileNetV2.mlmodel")) as c:
        assert c.info["tasks"] == ["classify", "tensor"]
        res = c.run("classify", [need("samples/dog.jpg")])
        assert "Samoyed" in res.outputs[0].json()["top"][0]["label"]


def test_errors_are_raised():
    with pytest.raises(omni.OmniError) as e:
        omni.Model("/nonexistent/model.gguf")
    assert e.value.status == "io"


def test_model_used_from_other_threads():
    # MLX streams are per thread; omni pins each MLX model to one worker so any thread can use it.
    with omni.Model(need("bench/gguf/Qwen3-0.6B-Q4_K_M.gguf")) as m:
        out = []
        for _ in range(2):
            t = threading.Thread(target=lambda: out.append(m.chat("Say yes.", temperature=0, max_tokens=4)))
            t.start()
            t.join()
        assert len(out) == 2 and all(out)
