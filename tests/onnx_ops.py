"""Builds one-operator ONNX models, runs them with onnxruntime and stores the results in the
standard test layout (model.onnx + test_data_set_0/{input,output}_N.pb) for tests/onnx_runner.

usage: python tests/onnx_ops.py <output-folder>
needs: onnx, onnxruntime, numpy
"""

import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

rng = np.random.default_rng(0)


def f32(*shape, low=-2.0, high=2.0):
    return rng.uniform(low, high, shape).astype(np.float32)


def i64(*values):
    return np.array(values, dtype=np.int64)


cases = []


def case(name, op, inputs, outputs=1, opset=18, domain="", **attrs):
    cases.append((name, op, inputs, outputs, opset, domain, attrs))


# elementwise
for op in ["Abs", "Neg", "Exp", "Sqrt", "Floor", "Ceil", "Round", "Sin", "Cos", "Tanh", "Sigmoid", "Relu",
           "Erf", "Softplus", "Softsign", "Sign", "Reciprocal", "Atan", "HardSwish", "Mish"]:
    x = f32(3, 4, 5)
    if op in ("Sqrt", "Reciprocal"):
        x = np.abs(x) + 0.1
    case(op.lower(), op, [x])
case("log", "Log", [f32(3, 4, low=0.1, high=3)])
case("elu", "Elu", [f32(4, 5)], alpha=0.7)
case("selu", "Selu", [f32(4, 5)])
case("leaky_relu", "LeakyRelu", [f32(4, 5)], alpha=0.2)
case("hard_sigmoid", "HardSigmoid", [f32(4, 5)], alpha=0.3, beta=0.4)
case("gelu", "Gelu", [f32(4, 5)], opset=20)
case("gelu_tanh", "Gelu", [f32(4, 5)], opset=20, approximate="tanh")
case("clip", "Clip", [f32(3, 4), np.array(-0.5, np.float32), np.array(0.7, np.float32)])
case("clip_min_only", "Clip", [f32(3, 4), np.array(-0.5, np.float32)])
case("abs_int", "Abs", [rng.integers(-50, 50, (6,)).astype(np.int32)])
for op in ["Add", "Sub", "Mul", "Div", "Pow", "Max", "Min"]:
    a = f32(2, 3, 4)
    b = f32(3, 1) if op != "Pow" else f32(3, 1, low=0.5, high=2)
    if op == "Pow":
        a = np.abs(a) + 0.1
    case(op.lower() + "_broadcast", op, [a, b])
case("add_int64", "Add", [rng.integers(-9, 9, (4, 3)), rng.integers(-9, 9, (3,))])
case("div_int", "Div", [rng.integers(-20, 20, (8,)).astype(np.int32), rng.integers(1, 5, (8,)).astype(np.int32)])
case("mod_int", "Mod", [rng.integers(-20, 20, (8,)), rng.integers(1, 5, (8,))])
case("mod_fmod", "Mod", [f32(8), f32(8, low=0.5, high=2)], fmod=1)
case("sum3", "Sum", [f32(3, 4), f32(4), f32(3, 1)])
case("mean3", "Mean", [f32(3, 4), f32(4), f32(3, 1)])
case("prelu", "PRelu", [f32(2, 3, 4, 4), f32(3, 1, 1)])
case("where", "Where", [rng.random((3, 4)) > 0.5, f32(3, 4), f32(4)])
for op in ["Equal", "Greater", "Less", "GreaterOrEqual", "LessOrEqual"]:
    case(op.lower(), op, [rng.integers(0, 3, (3, 4)).astype(np.float32), rng.integers(0, 3, (4,)).astype(np.float32)])
case("and", "And", [rng.random((3, 4)) > 0.5, rng.random((4,)) > 0.5])
case("not", "Not", [rng.random((3, 4)) > 0.5])
case("cast_f2i", "Cast", [f32(10) * 10], to=onnx.TensorProto.INT32)
case("cast_f2h", "Cast", [f32(10)], to=onnx.TensorProto.FLOAT16)
case("cast_i2f", "Cast", [rng.integers(-100, 100, (5,))], to=onnx.TensorProto.FLOAT)
case("isnan", "IsNaN", [np.array([1, np.nan, 2, np.inf], np.float32)])

# reductions and friends
for op in ["ReduceSum", "ReduceMean", "ReduceMax", "ReduceMin", "ReduceProd", "ReduceL1", "ReduceL2",
           "ReduceLogSumExp", "ReduceSumSquare"]:
    case(op.lower(), op, [f32(3, 4, 5), i64(1)], keepdims=1)
    case(op.lower() + "_all", op, [f32(3, 4, 5)], keepdims=0)
case("reduce_sum_axes_neg", "ReduceSum", [f32(3, 4, 5), i64(-1, 0)], keepdims=0)
case("reduce_mean_opset13", "ReduceMean", [f32(3, 4, 5)], opset=13, axes=[2])
case("argmax", "ArgMax", [f32(3, 4, 5)], axis=1)
case("argmin_last", "ArgMin", [rng.integers(0, 3, (4, 6)).astype(np.float32)], axis=1, keepdims=0, select_last_index=1)
case("cumsum", "CumSum", [f32(3, 4), i64(1)])
case("cumsum_rev_excl", "CumSum", [f32(3, 4), i64(0)], exclusive=1, reverse=1)
case("softmax", "Softmax", [f32(2, 3, 5)], axis=1)
case("softmax_old", "Softmax", [f32(2, 3, 5)], opset=11, axis=1)
case("log_softmax", "LogSoftmax", [f32(2, 7)])
case("hardmax", "Hardmax", [f32(2, 7)])
case("topk", "TopK", [f32(3, 10), i64(4)], outputs=2, axis=1)
case("topk_smallest", "TopK", [f32(3, 10), i64(3)], outputs=2, axis=0, largest=0)

# linear algebra
case("matmul_2d", "MatMul", [f32(5, 7), f32(7, 3)])
case("matmul_batch", "MatMul", [f32(2, 3, 5, 7), f32(7, 4)])
case("matmul_vec", "MatMul", [f32(7), f32(2, 7, 4)])
case("matmul_large", "MatMul", [f32(64, 300), f32(300, 129)])
case("matmul_int", "MatMul", [rng.integers(-5, 5, (3, 4)).astype(np.int32), rng.integers(-5, 5, (4, 2)).astype(np.int32)])
case("gemm", "Gemm", [f32(4, 6), f32(5, 6), f32(5)], transB=1, alpha=0.5, beta=2.0)
case("gemm_ta", "Gemm", [f32(6, 4), f32(6, 5), f32(4, 1)], transA=1)
case("einsum_matmul", "Einsum", [f32(3, 4), f32(4, 5)], equation="ij,jk->ik")
case("einsum_batch", "Einsum", [f32(2, 3, 4), f32(2, 4, 5)], equation="bij,bjk->bik")
case("einsum_trace", "Einsum", [f32(4, 4)], equation="ii->")
case("einsum_ellipsis", "Einsum", [f32(2, 3, 4), f32(4, 2)], equation="...j,jk->...k")

# shapes
case("reshape", "Reshape", [f32(2, 3, 4), i64(4, -1)])
case("reshape_zero", "Reshape", [f32(2, 3, 4), i64(0, 12)])
case("flatten", "Flatten", [f32(2, 3, 4, 5)], axis=2)
case("squeeze", "Squeeze", [f32(1, 3, 1, 4), i64(0, 2)])
case("unsqueeze", "Unsqueeze", [f32(3, 4), i64(0, 3)])
case("expand", "Expand", [f32(3, 1), i64(2, 3, 4)])
case("concat", "Concat", [f32(2, 3), f32(2, 5), f32(2, 1)], axis=1)
case("split", "Split", [f32(6, 4), i64(2, 4)], outputs=2, axis=0)
case("split_even", "Split", [f32(7, 4)], outputs=3, axis=0, num_outputs=3)
case("slice", "Slice", [f32(5, 6, 7), i64(1, 0), i64(4, -1), i64(0, 2), i64(1, 2)])
case("slice_neg_step", "Slice", [f32(10), i64(-1), i64(-100), i64(0), i64(-2)])
case("transpose", "Transpose", [f32(2, 3, 4, 5)], perm=[0, 2, 3, 1])
case("gather", "Gather", [f32(5, 4), i64(0, 3, -1)], axis=0)
case("gather_axis1", "Gather", [f32(3, 5, 4), np.array([[0, 1], [4, 2]], np.int64)], axis=1)
case("gather_elements", "GatherElements", [f32(3, 4), rng.integers(0, 3, (2, 4))], axis=0)
case("gather_nd", "GatherND", [f32(3, 4, 5), np.array([[0, 1], [2, 3]], np.int64)])
case("scatter_elements", "ScatterElements", [f32(3, 4), np.array([[1, 0, 2, 0]], np.int64), f32(1, 4)], axis=0)
case("scatter_nd_add", "ScatterND", [f32(4, 3), np.array([[1], [1], [3]], np.int64), f32(3, 3)], reduction="add")
case("tile", "Tile", [f32(2, 3), i64(2, 2)])
case("pad_constant", "Pad", [f32(2, 3), i64(1, 0, 0, 2), np.array(1.5, np.float32)])
case("pad_reflect", "Pad", [f32(2, 5), i64(0, 2, 0, 1)], mode="reflect")
case("pad_edge", "Pad", [f32(1, 2, 3, 3), i64(0, 0, 1, 1, 0, 0, 2, 1)], mode="edge")
case("range", "Range", [np.array(1.0, np.float32), np.array(5.5, np.float32), np.array(0.75, np.float32)])
case("constant_of_shape", "ConstantOfShape", [i64(2, 3)], value=numpy_helper.from_array(np.array([7], np.int32)))
case("shape", "Shape", [f32(2, 3, 4)], opset=15, start=1)
case("size", "Size", [f32(2, 3, 4)])
case("nonzero", "NonZero", [rng.integers(0, 2, (3, 4)).astype(np.float32)])
case("one_hot", "OneHot", [i64(0, 2, -1), np.array(4, np.int64), np.array([0, 5], np.float32)], axis=-1)
case("trilu_lower", "Trilu", [f32(4, 5), np.array(1, np.int64)], upper=0)
case("depth_to_space", "DepthToSpace", [f32(1, 8, 2, 3)], blocksize=2, mode="CRD")
case("space_to_depth", "SpaceToDepth", [f32(1, 2, 4, 6)], blocksize=2)
case("eye_like", "EyeLike", [f32(3, 4)], k=1)
case("compress", "Compress", [f32(3, 4), np.array([True, False, True])], axis=0)
case("unique", "Unique", [np.array([2, 1, 1, 3, 4, 3], np.float32)], outputs=4, sorted=1)

# neural network
case("conv", "Conv", [f32(1, 3, 9, 9), f32(4, 3, 3, 3), f32(4)], pads=[1, 1, 1, 1])
case("conv_stride_dil", "Conv", [f32(2, 4, 11, 10), f32(6, 4, 3, 3)], strides=[2, 2], dilations=[2, 1])
case("conv_group", "Conv", [f32(1, 4, 8, 8), f32(8, 2, 3, 3)], group=2, auto_pad="SAME_UPPER")
case("conv_depthwise", "Conv", [f32(1, 6, 7, 7), f32(6, 1, 3, 3), f32(6)], group=6, pads=[1, 1, 1, 1], strides=[2, 2])
case("conv_pointwise", "Conv", [f32(1, 16, 5, 5), f32(8, 16, 1, 1)])
case("conv_1d", "Conv", [f32(2, 3, 20), f32(5, 3, 4)], pads=[2, 1])
case("conv_3d", "Conv", [f32(1, 2, 5, 6, 7), f32(3, 2, 2, 3, 3)])
case("conv_transpose", "ConvTranspose", [f32(1, 3, 5, 5), f32(3, 2, 3, 3), f32(2)], strides=[2, 2], pads=[1, 1, 1, 1], output_padding=[1, 1])
case("conv_transpose_group", "ConvTranspose", [f32(1, 4, 4, 4), f32(4, 3, 2, 2)], group=2, strides=[2, 2])
case("maxpool", "MaxPool", [f32(1, 3, 9, 9)], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1])
case("maxpool_ceil", "MaxPool", [f32(1, 2, 8, 8)], kernel_shape=[3, 3], strides=[2, 2], ceil_mode=1)
case("maxpool_indices", "MaxPool", [f32(1, 2, 6, 6)], outputs=2, kernel_shape=[2, 2], strides=[2, 2])
case("avgpool", "AveragePool", [f32(1, 3, 9, 9)], kernel_shape=[3, 3], pads=[1, 1, 1, 1])
case("avgpool_include_pad", "AveragePool", [f32(1, 3, 9, 9)], kernel_shape=[3, 3], pads=[1, 1, 1, 1], count_include_pad=1)
case("global_avgpool", "GlobalAveragePool", [f32(2, 3, 5, 6)])
case("global_maxpool", "GlobalMaxPool", [f32(2, 3, 5, 6)])
case("batchnorm", "BatchNormalization", [f32(2, 3, 4, 5), f32(3), f32(3), f32(3), f32(3, low=0.5, high=2)])
case("instancenorm", "InstanceNormalization", [f32(2, 3, 4, 5), f32(3), f32(3)])
case("layernorm", "LayerNormalization", [f32(2, 3, 8), f32(8), f32(8)], opset=17)
case("layernorm_axis", "LayerNormalization", [f32(2, 3, 4, 5), f32(4, 5), f32(4, 5)], outputs=3, axis=2, opset=17)
case("groupnorm", "GroupNormalization", [f32(2, 6, 4, 4), f32(6), f32(6)], opset=21, num_groups=3)
case("lrn", "LRN", [f32(2, 5, 3, 3)], size=3)
case("lp_normalization", "LpNormalization", [f32(3, 4)], axis=1, p=2)
case("dropout", "Dropout", [f32(3, 4)])
case("resize_nearest", "Resize", [f32(1, 2, 3, 4), np.array([], np.float32), np.array([1, 1, 2, 1.5], np.float32)])
case("resize_linear", "Resize", [f32(1, 2, 4, 4), np.array([], np.float32), np.array([1, 1, 1.5, 2.5], np.float32)], mode="linear")
case("resize_linear_align", "Resize", [f32(1, 1, 4, 4), None, None, i64(1, 1, 7, 9)],
     mode="linear", coordinate_transformation_mode="align_corners")
case("resize_cubic_down", "Resize", [f32(1, 1, 8, 8), np.array([], np.float32), np.array([1, 1, 0.5, 0.75], np.float32)], mode="cubic")
case("resize_asym_floor", "Resize", [f32(1, 1, 3, 3), np.array([], np.float32), np.array([1, 1, 2, 2], np.float32)],
     coordinate_transformation_mode="asymmetric", nearest_mode="floor")
case("nms", "NonMaxSuppression", [rng.uniform(0, 10, (1, 12, 4)).astype(np.float32), f32(1, 2, 12, low=0, high=1),
                                   np.array([3], np.int64), np.array([0.3], np.float32), np.array([0.2], np.float32)])

# quantized
x8 = rng.integers(0, 255, (4, 6)).astype(np.uint8)
w8 = rng.integers(-60, 60, (6, 5)).astype(np.int8)
case("quantize", "QuantizeLinear", [f32(3, 4) * 50, np.array(0.5, np.float32), np.array(128, np.uint8)])
case("quantize_axis", "QuantizeLinear", [f32(2, 3, 4) * 20, np.array([0.5, 0.25, 1], np.float32), np.array([0, 10, 20], np.int8)], axis=1)
case("dequantize", "DequantizeLinear", [x8, np.array(0.1, np.float32), np.array(100, np.uint8)])
case("dynamic_quantize", "DynamicQuantizeLinear", [f32(3, 4)], outputs=3)
case("matmul_integer", "MatMulInteger", [x8, w8, np.array(128, np.uint8), np.array(3, np.int8)])
# 96 rows take the exact float path of omni's MatMulInteger
case("matmul_integer_large", "MatMulInteger", [rng.integers(0, 255, (96, 128)).astype(np.uint8),
                                               rng.integers(-60, 60, (128, 40)).astype(np.int8), np.array(120, np.uint8)])
case("qlinear_matmul", "QLinearMatMul", [x8, np.array(0.05, np.float32), np.array(120, np.uint8), w8, np.array(0.02, np.float32),
                                         np.array(0, np.int8), np.array(0.3, np.float32), np.array(128, np.uint8)])
case("conv_integer", "ConvInteger", [rng.integers(0, 255, (1, 2, 5, 5)).astype(np.uint8),
                                     rng.integers(0, 255, (3, 2, 3, 3)).astype(np.uint8), np.array(100, np.uint8)])

# recurrent
H = 5
case("lstm", "LSTM", [f32(4, 2, 3), f32(1, 4 * H, 3), f32(1, 4 * H, H), f32(1, 8 * H)], outputs=3, hidden_size=H)
case("lstm_bidir", "LSTM", [f32(4, 2, 3), f32(2, 4 * H, 3), f32(2, 4 * H, H)], outputs=3, hidden_size=H, direction="bidirectional")
case("gru", "GRU", [f32(4, 2, 3), f32(1, 3 * H, 3), f32(1, 3 * H, H), f32(1, 6 * H)], outputs=2, hidden_size=H)
case("gru_lbr", "GRU", [f32(4, 2, 3), f32(1, 3 * H, 3), f32(1, 3 * H, H), f32(1, 6 * H)], outputs=2, hidden_size=H, linear_before_reset=1)
case("rnn", "RNN", [f32(4, 2, 3), f32(1, H, 3), f32(1, H, H)], outputs=2, hidden_size=H)

# contrib
K, N, BLOCK = 64, 6, 32
packed = rng.integers(0, 255, (N, K // BLOCK, BLOCK // 2)).astype(np.uint8)
case("matmul_nbits", "MatMulNBits", [f32(3, K), packed, f32(N * (K // BLOCK), low=0.01, high=0.1)],
     domain="com.microsoft", K=K, N=N, bits=4, block_size=BLOCK)


def write(folder, name, op, inputs, n_out, opset, domain, attrs):
    names = []
    graph_inputs = []
    data = []
    for i, x in enumerate(inputs):
        if x is None:
            names.append("")
            continue
        n = f"in{i}"
        names.append(n)
        graph_inputs.append(helper.make_tensor_value_info(n, helper.np_dtype_to_tensor_dtype(x.dtype), x.shape))
        data.append(x)
    outs = [f"out{i}" for i in range(n_out)]
    node = helper.make_node(op, names, outs, domain=domain, **attrs)
    graph = helper.make_graph([node], name, graph_inputs, [helper.ValueInfoProto(name=o) for o in outs])
    opsets = [helper.make_opsetid("", opset)]
    if domain:
        opsets.append(helper.make_opsetid(domain, 1))
    model = helper.make_model(graph, opset_imports=opsets)
    model.ir_version = 9
    try:
        sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
        results = sess.run(None, {gi.name: x for gi, x in zip(graph_inputs, data)})
    except Exception as e:  # onnxruntime itself refused the model: not a useful case
        print(f"skip {name}: {str(e).splitlines()[0][:120]}")
        return False
    d = os.path.join(folder, name)
    os.makedirs(os.path.join(d, "test_data_set_0"), exist_ok=True)
    onnx.save(model, os.path.join(d, "model.onnx"))
    for i, x in enumerate(data):
        onnx.save_tensor(numpy_helper.from_array(x), os.path.join(d, "test_data_set_0", f"input_{i}.pb"))
    for i, y in enumerate(results):
        onnx.save_tensor(numpy_helper.from_array(np.asarray(y)), os.path.join(d, "test_data_set_0", f"output_{i}.pb"))
    return True


def main():
    folder = sys.argv[1]
    made = sum(write(folder, *c) for c in cases)
    print(f"wrote {made} of {len(cases)} cases to {folder}")


if __name__ == "__main__":
    main()
