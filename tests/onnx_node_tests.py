"""Writes the onnx project's own node tests (one model per operator case, with expected outputs)
in the layout tests/onnx_runner reads.

The onnx wheel ships the test definitions' package but not their files, so first copy
onnx/backend/test/case/node/ from the onnx source release of the installed version into the
installed onnx package, then run:  python tests/onnx_node_tests.py <output folder>
"""
import os, sys
from onnx import TensorProto, numpy_helper
import onnx.backend.test.case.node as node_test
out = sys.argv[1]
cases = node_test.collect_testcases(None)
n = 0
for case in cases:
    d = os.path.join(out, case.name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "model.onnx"), "wb") as f:
        f.write(case.model.SerializeToString())
    for i, (inputs, outputs) in enumerate(case.data_sets):
        ds = os.path.join(d, f"test_data_set_{i}")
        os.makedirs(ds, exist_ok=True)
        try:
            for j, x in enumerate(inputs):
                with open(os.path.join(ds, f"input_{j}.pb"), "wb") as f:
                    t = x if isinstance(x, TensorProto) else numpy_helper.from_array(x, case.model.graph.input[j].name)
                    f.write(t.SerializeToString())
            for j, y in enumerate(outputs):
                with open(os.path.join(ds, f"output_{j}.pb"), "wb") as f:
                    t = y if isinstance(y, TensorProto) else numpy_helper.from_array(y, case.model.graph.output[j].name)
                    f.write(t.SerializeToString())
        except Exception:
            pass  # sequences, maps and optionals are not tensors; the runner skips those cases
    n += 1
print("wrote", n, "node cases")
