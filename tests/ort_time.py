"""Times onnxruntime on test folders made by tests/make_models.py, for comparison with
`onnx-runner -t N`. usage: python tests/ort_time.py N <folder>...
"""
import glob
import os
import sys
import time

import onnx
import onnxruntime as ort
from onnx import numpy_helper

n = int(sys.argv[1])
for root in sys.argv[2:]:
    for case in sorted(glob.glob(os.path.join(root, "*", "model.onnx"))):
        d = os.path.dirname(case)
        model = onnx.load(case, load_external_data=False)
        names = [i.name for i in model.graph.input if i.name not in {t.name for t in model.graph.initializer}]
        feeds = {}
        for i, name in enumerate(names):
            p = os.path.join(d, "test_data_set_0", f"input_{i}.pb")
            if os.path.exists(p):
                feeds[name] = numpy_helper.to_array(onnx.load_tensor(p))
        for label, level in [("ort", ort.GraphOptimizationLevel.ORT_ENABLE_ALL), ("ort-unoptimized", ort.GraphOptimizationLevel.ORT_DISABLE_ALL)]:
            o = ort.SessionOptions()
            o.graph_optimization_level = level
            if os.environ.get("OMNI_THREADS"):
                o.intra_op_num_threads = int(os.environ["OMNI_THREADS"])
            s = ort.InferenceSession(case, o, providers=["CPUExecutionProvider"])
            s.run(None, feeds)
            t = time.perf_counter()
            for _ in range(n):
                s.run(None, feeds)
            print(f"TIME {label} {os.path.basename(d)} {(time.perf_counter() - t) * 1000 / n:.3f} ms")
