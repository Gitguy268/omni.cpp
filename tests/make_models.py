"""Makes the tabular and reinforcement-learning test models, and reference outputs from
onnxruntime for every test model, in the layout tests/onnx_runner reads.

usage: python tests/make_models.py <omni-models folder> <cases folder>
needs: onnx, onnxruntime, numpy, scikit-learn, skl2onnx
"""

import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper, TensorProto

models_dir, cases_dir = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(1)


def save_case(name, model_path, feeds):
    # References come from unoptimized runs: onnxruntime's fused int8 kernels round differently from
    # the operator definitions (MiniLM int8 moves by 0.26 between its own optimized and plain runs).
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
    names = [o.name for o in sess.get_outputs()]
    results = sess.run(names, feeds)
    d = os.path.join(cases_dir, name)
    os.makedirs(os.path.join(d, "test_data_set_0"), exist_ok=True)
    link = os.path.join(d, "model.onnx")
    if not os.path.exists(link):
        os.symlink(os.path.abspath(model_path), link)
    inputs = [i.name for i in onnx.load(model_path, load_external_data=False).graph.input]
    for i, n in enumerate(n for n in inputs if n in feeds):
        onnx.save_tensor(numpy_helper.from_array(feeds[n]), os.path.join(d, "test_data_set_0", f"input_{i}.pb"))
    for i, y in enumerate(results):
        if isinstance(y, np.ndarray):
            onnx.save_tensor(numpy_helper.from_array(y), os.path.join(d, "test_data_set_0", f"output_{i}.pb"))
    print("case", name)


# ---- downloaded models, compared on realistic inputs -----------------------------
onnx_dir = os.path.join(models_dir, "onnx")
save_case("mobilenet", os.path.join(onnx_dir, "mobilenet", "mobilenetv2-12.onnx"),
          {"input": rng.normal(0, 1, (1, 3, 224, 224)).astype(np.float32)})
ids = np.array([[101, 1037, 3899, 25587, 1037, 3608, 1999, 1996, 2380, 1012, 102]], np.int64)
text = {"input_ids": ids, "attention_mask": np.ones_like(ids), "token_type_ids": np.zeros_like(ids)}
save_case("minilm", os.path.join(onnx_dir, "minilm", "model.onnx"), text)
save_case("minilm_int8", os.path.join(onnx_dir, "minilm-int8", "model_quantized.onnx"), text)
save_case("yolos", os.path.join(onnx_dir, "yolos", "model.onnx"),
          {"pixel_values": rng.normal(0, 1, (1, 3, 384, 512)).astype(np.float32)})

# ---- tabular models from scikit-learn -------------------------------------------------
from sklearn.datasets import load_diabetes, load_iris
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from skl2onnx import to_onnx

iris = load_iris()
Xi, yi = iris.data.astype(np.float32), np.array(iris.target_names)[iris.target]
diab = load_diabetes()
Xd, yd = diab.data.astype(np.float32), diab.target
tab = os.path.join(onnx_dir, "tabular")
os.makedirs(tab, exist_ok=True)

estimators = {
    "iris_forest": RandomForestClassifier(n_estimators=20, max_depth=5, random_state=0).fit(Xi, yi),
    "iris_logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(Xi, yi),
    "iris_svc": SVC(probability=True, random_state=0).fit(Xi, yi),
    "iris_boosting_binary": GradientBoostingClassifier(n_estimators=20, random_state=0).fit(Xi, (yi == "setosa")),
    "diabetes_boosting": GradientBoostingRegressor(n_estimators=40, random_state=0).fit(Xd, yd),
    "diabetes_ridge": make_pipeline(StandardScaler(), Ridge()).fit(Xd, yd),
    "diabetes_svr": SVR().fit(Xd, yd),
}
for name, est in estimators.items():
    X = Xi if name.startswith("iris") else Xd
    options = {"zipmap": False} if hasattr(est, "predict_proba") else None
    onx = to_onnx(est, X[:1], options={id(est): options} if options else None, target_opset={"": 17, "ai.onnx.ml": 3})
    path = os.path.join(tab, name + ".onnx")
    onnx.save(onx, path)
    save_case(name, path, {onx.graph.input[0].name: X[:25]})
# The default export with ZipMap, for the command line test.
onx = to_onnx(estimators["iris_forest"], Xi[:1], target_opset={"": 17, "ai.onnx.ml": 3})
onnx.save(onx, os.path.join(tab, "iris_forest_zipmap.onnx"))
with open(os.path.join(tab, "iris.csv"), "w") as f:
    f.write(",".join(n.replace(" (cm)", "").replace(" ", "_") for n in iris.feature_names) + "\n")
    for i in (0, 60, 120):
        f.write(",".join(f"{v:.1f}" for v in iris.data[i]) + "\n")

# ---- CartPole policy, trained here with the cross-entropy method --------------------------


def cartpole_step(s, action):
    g, mc, mp, length, force, tau = 9.8, 1.0, 0.1, 0.5, 10.0, 0.02
    x, xd, th, thd = s
    f = force if action == 1 else -force
    ct, st = np.cos(th), np.sin(th)
    temp = (f + mp * length * thd * thd * st) / (mc + mp)
    tha = (g * st - ct * temp) / (length * (4.0 / 3.0 - mp * ct * ct / (mc + mp)))
    xa = temp - mp * length * tha * ct / (mc + mp)
    s = np.array([x + tau * xd, xd + tau * xa, th + tau * thd, thd + tau * tha])
    done = abs(s[0]) > 2.4 or abs(s[2]) > 12 * 2 * np.pi / 360
    return s, done


def episode(w, seed, steps=500):
    r = np.random.default_rng(seed)
    s = r.uniform(-0.05, 0.05, 4)
    for t in range(steps):
        h = np.maximum(0, s @ w[0] + w[1])
        a = int(np.argmax(h @ w[2] + w[3]))
        s, done = cartpole_step(s, a)
        if done:
            return t + 1
    return steps


H = 8
sizes = [(4, H), (H,), (H, 2), (2,)]
n = sum(int(np.prod(s)) for s in sizes)


def unpack(v):
    out, i = [], 0
    for s in sizes:
        k = int(np.prod(s))
        out.append(v[i:i + k].reshape(s))
        i += k
    return out


mean, std = np.zeros(n), np.ones(n)
best = None
for it in range(40):
    pop = rng.normal(mean, std, (40, n))
    scores = np.array([np.mean([episode(unpack(p), seed) for seed in range(3)]) for p in pop])
    elite = pop[np.argsort(scores)[-8:]]
    mean, std = elite.mean(0), elite.std(0) + 0.02
    best = unpack(mean)
    if np.mean([episode(best, 100 + s) for s in range(5)]) >= 500:
        break
print("cartpole policy average", np.mean([episode(best, 1000 + s) for s in range(10)]), "steps of 500")
W1, b1, W2, b2 = [numpy_helper.from_array(x.astype(np.float32), n) for x, n in zip(best, ["W1", "b1", "W2", "b2"])]
nodes = [helper.make_node("MatMul", ["obs", "W1"], ["h0"]), helper.make_node("Add", ["h0", "b1"], ["h1"]),
         helper.make_node("Relu", ["h1"], ["h"]), helper.make_node("MatMul", ["h", "W2"], ["q0"]),
         helper.make_node("Add", ["q0", "b2"], ["q"])]
graph = helper.make_graph(nodes, "cartpole", [helper.make_tensor_value_info("obs", TensorProto.FLOAT, ["batch", 4])],
                          [helper.make_tensor_value_info("q", TensorProto.FLOAT, ["batch", 2])], [W1, b1, W2, b2])
policy = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], producer_name="omni tests")
policy.ir_version = 9
os.makedirs(os.path.join(onnx_dir, "cartpole"), exist_ok=True)
path = os.path.join(onnx_dir, "cartpole", "cartpole-policy.onnx")
onnx.save(policy, path)
save_case("cartpole", path, {"obs": rng.uniform(-0.1, 0.1, (5, 4)).astype(np.float32)})
