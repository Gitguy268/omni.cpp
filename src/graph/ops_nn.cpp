// Neural network operators.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "exec.h"
#include "parallel.h"

namespace omni {
namespace graph {

namespace {

// Kernels below compute in float; other float types are converted around them.
Tensor as_float(const Tensor & t) {
    return cast(t, FLOAT);
}
Tensor back_to(Tensor y, int dtype) {
    return cast(y, dtype);
}

// ---- sliding windows ----------------------------------------------------------

struct Window {
    std::vector<int64_t> in, out, kernel, stride, dilation, pad_begin, pad_end;

    int64_t in_positions() const { return product(in, 0, in.size()); }
    int64_t out_positions() const { return product(out, 0, out.size()); }
    int64_t kernel_size() const { return product(kernel, 0, kernel.size()); }

    // For every output position and kernel element, the input position or -1.
    std::vector<int64_t> offsets() const {
        const size_t S = in.size();
        const int64_t n = out_positions(), k = kernel_size();
        std::vector<int64_t> table(size_t(n * k), -1);
        const auto in_strides = strides_of(in);
        parallel_for(n, 256, [&](int64_t begin, int64_t end) {
            std::vector<int64_t> o(S, 0), ki(S, 0);
            for (int64_t p = begin; p < end; p++) {
                int64_t rest = p;
                for (int d = int(S) - 1; d >= 0; d--) {
                    o[d] = rest % out[d];
                    rest /= out[d];
                }
                std::fill(ki.begin(), ki.end(), 0);
                for (int64_t e = 0; e < k; e++) {
                    int64_t at_input = 0;
                    bool inside = true;
                    for (size_t d = 0; d < S; d++) {
                        const int64_t x = o[d] * stride[d] - pad_begin[d] + ki[d] * dilation[d];
                        if (x < 0 || x >= in[d]) {
                            inside = false;
                            break;
                        }
                        at_input += x * in_strides[d];
                    }
                    table[size_t(p * k + e)] = inside ? at_input : -1;
                    for (int d = int(S) - 1; d >= 0; d--) {
                        if (++ki[d] < kernel[d]) break;
                        ki[d] = 0;
                    }
                }
            }
        });
        return table;
    }
};

Window make_window(Ctx & c, const std::vector<int64_t> & spatial, std::vector<int64_t> kernel, bool ceil_mode) {
    const size_t S = spatial.size();
    Window w;
    w.in = spatial;
    w.kernel = std::move(kernel);
    w.stride = c.attr_ints("strides", std::vector<int64_t>(S, 1));
    w.dilation = c.attr_ints("dilations", std::vector<int64_t>(S, 1));
    std::vector<int64_t> pads = c.attr_ints("pads", std::vector<int64_t>(2 * S, 0));
    const std::string auto_pad = c.attr_s("auto_pad", "NOTSET");
    if (w.kernel.size() != S || w.stride.size() != S || w.dilation.size() != S || pads.size() != 2 * S) {
        fail(OMNI_ERR_RUN, c.node.op + ": window attributes do not match the input rank");
    }
    for (size_t d = 0; d < S; d++) {
        if (w.kernel[d] < 1 || w.stride[d] < 1 || w.dilation[d] < 1 || w.kernel[d] > 4096 || w.dilation[d] > 4096) {
            fail(OMNI_ERR_RUN, c.node.op + ": invalid window");
        }
        const int64_t reach = w.dilation[d] * (w.kernel[d] - 1) + 1;
        int64_t pb = pads[d], pe = pads[d + S], out;
        if (auto_pad == "SAME_UPPER" || auto_pad == "SAME_LOWER") {
            out = (w.in[d] + w.stride[d] - 1) / w.stride[d];
            const int64_t total = std::max<int64_t>(0, (out - 1) * w.stride[d] + reach - w.in[d]);
            pb = auto_pad == "SAME_UPPER" ? total / 2 : (total + 1) / 2;
            pe = total - pb;
        } else {
            if (auto_pad == "VALID") pb = pe = 0;
            if (pb < 0 || pe < 0) fail(OMNI_ERR_RUN, c.node.op + ": negative padding");
            const int64_t span = w.in[d] + pb + pe - reach;
            if (span < 0) fail(OMNI_ERR_RUN, c.node.op + ": the window is larger than the input");
            out = (ceil_mode ? (span + w.stride[d] - 1) : span) / w.stride[d] + 1;
            // In ceil mode the last window must still start inside the input or its left padding.
            if (ceil_mode && (out - 1) * w.stride[d] >= w.in[d] + pb) out--;
        }
        w.pad_begin.push_back(pb);
        w.pad_end.push_back(pe);
        w.out.push_back(out);
    }
    return w;
}

// ---- convolution ------------------------------------------------------------

// y[N, M, out] = conv(x[N, C, in], w[M, C/group, k]) without bias.
Tensor conv_float(const Tensor & x, const Tensor & w, const Window & win, int64_t group) {
    const int64_t N = x.shape[0], C = x.shape[1], M = w.shape[0], Cg = w.shape[1];
    const int64_t Mg = M / group, K = win.kernel_size(), P = win.out_positions(), I = win.in_positions();
    std::vector<int64_t> shape = {N, M};
    shape.insert(shape.end(), win.out.begin(), win.out.end());
    Tensor y = Tensor::make(FLOAT, shape);
    if (y.size() == 0) return y;

    bool pointwise = K == 1 && P == I;
    for (size_t d = 0; d < win.in.size(); d++) pointwise = pointwise && win.stride[d] == 1 && win.pad_begin[d] == 0;

    const float * px = x.ptr<float>();
    const float * pw = w.ptr<float>();
    float * py = y.ptr<float>();
    (void) C;

    if (pointwise) {
        for (int64_t n = 0; n < N; n++) {
            for (int64_t g = 0; g < group; g++) {
                gemm_f32(false, false, Mg, P, Cg, 1.0f, pw + g * Mg * Cg, Cg, px + (n * C + g * Cg) * I, I, 0.0f,
                         py + (n * M + g * Mg) * P, P);
            }
        }
        return y;
    }

    const std::vector<int64_t> off = win.offsets();
    if (Cg == 1) { // depthwise: a matrix multiply per channel would be too small to pay off
        parallel_for(N * M, 1, [&](int64_t begin, int64_t end) {
            for (int64_t j = begin; j < end; j++) {
                const int64_t n = j / M, m = j % M, g = m / Mg;
                const float * in = px + (n * C + g) * I;
                const float * weight = pw + m * K;
                float * out = py + (n * M + m) * P;
                for (int64_t p = 0; p < P; p++) {
                    const int64_t * o = &off[size_t(p * K)];
                    float sum = 0;
                    for (int64_t k = 0; k < K; k++) {
                        if (o[k] >= 0) sum += weight[k] * in[o[k]];
                    }
                    out[p] = sum;
                }
            }
        });
        return y;
    }

    // im2col in blocks of output positions, then one matrix multiply per block.
    const int64_t rows = Cg * K;
    const int64_t block = std::max<int64_t>(1, std::min<int64_t>(P, (int64_t(1) << 20) / std::max<int64_t>(1, rows)));
    std::vector<float> cols(size_t(rows * block));
    for (int64_t n = 0; n < N; n++) {
        for (int64_t g = 0; g < group; g++) {
            for (int64_t p0 = 0; p0 < P; p0 += block) {
                const int64_t np = std::min(block, P - p0);
                parallel_for(rows, 8, [&](int64_t begin, int64_t end) {
                    for (int64_t r = begin; r < end; r++) {
                        const int64_t ci = r / K, k = r % K;
                        const float * in = px + (n * C + g * Cg + ci) * I;
                        float * out = cols.data() + r * block;
                        for (int64_t p = 0; p < np; p++) {
                            const int64_t o = off[size_t((p0 + p) * K + k)];
                            out[p] = o >= 0 ? in[o] : 0.0f;
                        }
                    }
                });
                gemm_f32(false, false, Mg, np, rows, 1.0f, pw + g * Mg * rows, rows, cols.data(), block, 0.0f,
                         py + (n * M + g * Mg) * P + p0, P);
            }
        }
    }
    return y;
}

void check_conv(const Tensor & x, const Tensor & w, int64_t group, const char * op) {
    if (x.rank() < 3 || w.rank() != x.rank() || group < 1 || w.shape[0] % group || x.shape[1] != w.shape[1] * group) {
        fail(OMNI_ERR_RUN, std::string(op) + ": input, weights and group do not match");
    }
}

void add_channel_bias(Tensor & y, const Tensor & bias) {
    const int64_t N = y.shape[0], M = y.shape[1], P = product(y.shape, 2, y.rank());
    if (bias.size() != M) fail(OMNI_ERR_RUN, "bias does not match the output channels");
    const std::vector<float> b = to_vector<float>(bias);
    float * p = y.ptr<float>();
    for (int64_t n = 0; n < N; n++) {
        for (int64_t m = 0; m < M; m++) {
            float * row = p + (n * M + m) * P;
            for (int64_t i = 0; i < P; i++) row[i] += b[size_t(m)];
        }
    }
}

void op_conv(Ctx & c) {
    const Tensor x = as_float(c.input(0)), w = as_float(c.input(1));
    const int64_t group = c.attr_i("group", 1);
    check_conv(x, w, group, "Conv");
    const std::vector<int64_t> spatial(x.shape.begin() + 2, x.shape.end());
    const std::vector<int64_t> kernel(w.shape.begin() + 2, w.shape.end());
    Tensor y = conv_float(x, w, make_window(c, spatial, kernel, false), group);
    if (c.has(2)) add_channel_bias(y, c.input(2));
    c.output(0, back_to(std::move(y), c.input(0).dtype));
}

void op_conv_transpose(Ctx & c) {
    const Tensor x = as_float(c.input(0)), w = as_float(c.input(1));
    const int64_t group = c.attr_i("group", 1);
    if (x.rank() < 3 || w.rank() != x.rank() || group < 1 || x.shape[1] != w.shape[0] || w.shape[0] % group) {
        fail(OMNI_ERR_RUN, "ConvTranspose: input, weights and group do not match");
    }
    const size_t S = x.rank() - 2;
    const std::vector<int64_t> in(x.shape.begin() + 2, x.shape.end());
    const std::vector<int64_t> kernel(w.shape.begin() + 2, w.shape.end());
    const auto stride = c.attr_ints("strides", std::vector<int64_t>(S, 1));
    const auto dilation = c.attr_ints("dilations", std::vector<int64_t>(S, 1));
    const auto out_pad = c.attr_ints("output_padding", std::vector<int64_t>(S, 0));
    auto pads = c.attr_ints("pads", std::vector<int64_t>(2 * S, 0));
    const auto out_shape = c.attr_ints("output_shape");
    const std::string auto_pad = c.attr_s("auto_pad", "NOTSET");
    if (stride.size() != S || dilation.size() != S || out_pad.size() != S || pads.size() != 2 * S) {
        fail(OMNI_ERR_RUN, "ConvTranspose: attributes do not match the input rank");
    }
    std::vector<int64_t> out(S), pad_begin(S);
    for (size_t d = 0; d < S; d++) {
        const int64_t full = stride[d] * (in[d] - 1) + out_pad[d] + dilation[d] * (kernel[d] - 1) + 1;
        if (!out_shape.empty() || auto_pad == "SAME_UPPER" || auto_pad == "SAME_LOWER") {
            out[d] = !out_shape.empty() ? out_shape.at(d) : in[d] * stride[d];
            const int64_t total = full - out[d];
            pad_begin[d] = auto_pad == "SAME_LOWER" ? total - total / 2 : total / 2;
        } else {
            pad_begin[d] = auto_pad == "VALID" ? 0 : pads[d];
            out[d] = full - pad_begin[d] - (auto_pad == "VALID" ? 0 : pads[d + S]);
        }
        if (out[d] < 0) fail(OMNI_ERR_RUN, "ConvTranspose: negative output size");
    }
    const int64_t N = x.shape[0], C = x.shape[1], Cg = C / group, Mg = w.shape[1], M = Mg * group;
    const int64_t K = product(kernel, 0, S), I = product(in, 0, S), P = product(out, 0, S);
    std::vector<int64_t> shape = {N, M};
    shape.insert(shape.end(), out.begin(), out.end());
    Tensor y = Tensor::make(FLOAT, shape);

    // Where each (input position, kernel element) lands in the output, or -1 if it is cropped.
    std::vector<int64_t> target(size_t(I * K), -1);
    const auto out_strides = strides_of(out);
    for (int64_t i = 0; i < I; i++) {
        for (int64_t k = 0; k < K; k++) {
            int64_t ri = i, rk = k, at_out = 0;
            bool inside = true;
            for (int d = int(S) - 1; d >= 0; d--) {
                const int64_t pos = (ri % in[d]) * stride[d] + (rk % kernel[d]) * dilation[d] - pad_begin[d];
                ri /= in[d];
                rk /= kernel[d];
                if (pos < 0 || pos >= out[d]) inside = false;
                else at_out += pos * out_strides[d];
            }
            if (inside) target[size_t(i * K + k)] = at_out;
        }
    }
    std::vector<float> tmp(size_t(Mg * K * I));
    for (int64_t n = 0; n < N; n++) {
        for (int64_t g = 0; g < group; g++) {
            gemm_f32(true, false, Mg * K, I, Cg, 1.0f, w.ptr<float>() + g * Cg * Mg * K, Mg * K,
                     x.ptr<float>() + (n * C + g * Cg) * I, I, 0.0f, tmp.data(), I);
            parallel_for(Mg, 1, [&](int64_t begin, int64_t end) {
                for (int64_t m = begin; m < end; m++) {
                    float * dst = y.ptr<float>() + (n * M + g * Mg + m) * P;
                    for (int64_t k = 0; k < K; k++) {
                        const float * src = tmp.data() + (m * K + k) * I;
                        for (int64_t i = 0; i < I; i++) {
                            const int64_t to = target[size_t(i * K + k)];
                            if (to >= 0) dst[to] += src[i];
                        }
                    }
                }
            });
        }
    }
    if (c.has(2)) add_channel_bias(y, c.input(2));
    c.output(0, back_to(std::move(y), c.input(0).dtype));
}

// ---- pooling --------------------------------------------------------------------

void op_pool(Ctx & c, bool is_max) {
    const Tensor x = as_float(c.input(0));
    if (x.rank() < 3) fail(OMNI_ERR_RUN, c.node.op + ": needs batch, channel and spatial dimensions");
    const std::vector<int64_t> spatial(x.shape.begin() + 2, x.shape.end());
    const Window w = make_window(c, spatial, c.attr_ints("kernel_shape"), c.attr_i("ceil_mode", 0) != 0);
    const int64_t N = x.shape[0], C = x.shape[1], I = w.in_positions(), P = w.out_positions(), K = w.kernel_size();
    const bool include_pad = c.attr_i("count_include_pad", 0) != 0;
    std::vector<int64_t> shape = {N, C};
    shape.insert(shape.end(), w.out.begin(), w.out.end());
    Tensor y = Tensor::make(FLOAT, shape);
    Tensor indices = Tensor::make(INT64, shape);
    const std::vector<int64_t> off = w.offsets();

    // How many kernel elements of each window lie inside the input plus its padding.
    std::vector<float> padded(size_t(P), 0.0f);
    if (!is_max && include_pad) {
        const size_t S = spatial.size();
        for (int64_t p = 0; p < P; p++) {
            int64_t rest = p, count = 1;
            for (int d = int(S) - 1; d >= 0; d--) {
                const int64_t o = rest % w.out[d];
                rest /= w.out[d];
                int64_t n = 0;
                for (int64_t k = 0; k < w.kernel[d]; k++) {
                    const int64_t at_pos = o * w.stride[d] - w.pad_begin[d] + k * w.dilation[d];
                    if (at_pos >= -w.pad_begin[d] && at_pos < w.in[d] + w.pad_end[d]) n++;
                }
                count *= n;
            }
            padded[size_t(p)] = float(count);
        }
    }
    // MaxPool indices count positions with the last spatial dimension fastest unless storage_order says otherwise.
    const bool column_major = c.attr_i("storage_order", 0) != 0;
    parallel_for(N * C, 1, [&](int64_t begin, int64_t end) {
        for (int64_t j = begin; j < end; j++) {
            const float * in = x.ptr<float>() + j * I;
            float * out = y.ptr<float>() + j * P;
            for (int64_t p = 0; p < P; p++) {
                const int64_t * o = &off[size_t(p * K)];
                float acc = is_max ? -INFINITY : 0.0f;
                int64_t count = 0, best = 0;
                for (int64_t k = 0; k < K; k++) {
                    if (o[k] < 0) continue;
                    count++;
                    if (is_max) {
                        if (in[o[k]] > acc || count == 1) {
                            acc = in[o[k]];
                            best = o[k];
                        }
                    } else {
                        acc += in[o[k]];
                    }
                }
                if (is_max) {
                    out[p] = acc;
                    int64_t index = best;
                    if (column_major) {
                        int64_t rest = best, converted = 0, scale = 1;
                        std::vector<int64_t> digits(spatial.size());
                        for (int d = int(spatial.size()) - 1; d >= 0; d--) {
                            digits[d] = rest % spatial[d];
                            rest /= spatial[d];
                        }
                        for (size_t d = 0; d < spatial.size(); d++) {
                            converted += digits[d] * scale;
                            scale *= spatial[d];
                        }
                        index = converted;
                    }
                    indices.ptr<int64_t>()[j * P + p] = j * I + index;
                } else {
                    const float divisor = include_pad ? padded[size_t(p)] : float(count);
                    out[p] = divisor > 0 ? acc / divisor : 0.0f;
                }
            }
        }
    });
    c.output(0, back_to(std::move(y), c.input(0).dtype));
    if (c.out.size() > 1) c.output(1, std::move(indices));
}

void op_global_pool(Ctx & c, int kind) { // 0 average, 1 max, 2 Lp
    const Tensor x = as_float(c.input(0));
    if (x.rank() < 2) fail(OMNI_ERR_RUN, c.node.op + ": needs batch and channel dimensions");
    const int64_t N = x.shape[0], C = x.shape[1], P = product(x.shape, 2, x.rank());
    std::vector<int64_t> shape = x.shape;
    for (size_t d = 2; d < shape.size(); d++) shape[d] = 1;
    Tensor y = Tensor::make(FLOAT, shape);
    const double p_norm = c.attr_i("p", 2);
    for (int64_t j = 0; j < N * C; j++) {
        const float * in = x.ptr<float>() + j * P;
        double acc = kind == 1 ? -HUGE_VAL : 0;
        for (int64_t i = 0; i < P; i++) {
            if (kind == 1) acc = std::max(acc, double(in[i]));
            else if (kind == 2) acc += std::pow(std::fabs(double(in[i])), p_norm);
            else acc += in[i];
        }
        if (kind == 0) acc /= double(P);
        if (kind == 2) acc = std::pow(acc, 1.0 / p_norm);
        y.ptr<float>()[j] = float(acc);
    }
    c.output(0, back_to(std::move(y), c.input(0).dtype));
}

// ---- normalization -----------------------------------------------------------

void op_batch_norm(Ctx & c) {
    if (c.attr_i("training_mode", 0) != 0) fail(OMNI_ERR_UNSUPPORTED, "BatchNormalization in training mode");
    const Tensor x = as_float(c.input(0));
    const auto scale = to_vector<float>(c.input(1)), bias = to_vector<float>(c.input(2));
    const auto mean = to_vector<float>(c.input(3)), var = to_vector<float>(c.input(4));
    const float eps = c.attr_f("epsilon", 1e-5f);
    const int64_t N = x.rank() ? x.shape[0] : 1, C = x.rank() > 1 ? x.shape[1] : 1;
    const int64_t P = x.size() / std::max<int64_t>(1, N * C);
    if (int64_t(scale.size()) != C || int64_t(bias.size()) != C || int64_t(mean.size()) != C || int64_t(var.size()) != C) {
        fail(OMNI_ERR_RUN, "BatchNormalization: statistics do not match the channels");
    }
    Tensor y = Tensor::make(FLOAT, x.shape);
    parallel_for(N * C, 4, [&](int64_t begin, int64_t end) {
        for (int64_t j = begin; j < end; j++) {
            const size_t ch = size_t(j % C);
            const float s = scale[ch] / std::sqrt(var[ch] + eps), m = mean[ch], b = bias[ch];
            const float * in = x.ptr<float>() + j * P;
            float * out = y.ptr<float>() + j * P;
            for (int64_t i = 0; i < P; i++) out[i] = (in[i] - m) * s + b;
        }
    });
    c.output(0, back_to(std::move(y), c.input(0).dtype));
}

// Normalizes `count` consecutive values to zero mean and unit variance.
void mean_var(const float * x, int64_t count, double & mean, double & var) {
    double sum = 0;
    for (int64_t i = 0; i < count; i++) sum += x[i];
    mean = sum / double(count);
    double sq = 0;
    for (int64_t i = 0; i < count; i++) sq += (x[i] - mean) * (x[i] - mean);
    var = sq / double(count);
}

void op_instance_norm(Ctx & c) {
    const Tensor x = as_float(c.input(0));
    if (x.rank() < 3) fail(OMNI_ERR_RUN, "InstanceNormalization: needs spatial dimensions");
    const auto scale = to_vector<float>(c.input(1)), bias = to_vector<float>(c.input(2));
    const float eps = c.attr_f("epsilon", 1e-5f);
    const int64_t N = x.shape[0], C = x.shape[1], P = product(x.shape, 2, x.rank());
    if (int64_t(scale.size()) != C || int64_t(bias.size()) != C) fail(OMNI_ERR_RUN, "InstanceNormalization: bad scale");
    Tensor y = Tensor::make(FLOAT, x.shape);
    for (int64_t j = 0; j < N * C; j++) {
        const float * in = x.ptr<float>() + j * P;
        double mean, var;
        mean_var(in, P, mean, var);
        const double s = 1.0 / std::sqrt(var + eps);
        for (int64_t i = 0; i < P; i++) y.ptr<float>()[j * P + i] = float((in[i] - mean) * s * scale[size_t(j % C)] + bias[size_t(j % C)]);
    }
    c.output(0, back_to(std::move(y), c.input(0).dtype));
}

void op_layer_norm(Ctx & c) {
    const Tensor x = as_float(c.input(0));
    const int64_t axis = norm_axis(c.attr_i("axis", -1), x.rank(), "LayerNormalization");
    const float eps = c.attr_f("epsilon", 1e-5f);
    const int64_t outer = product(x.shape, 0, size_t(axis)), inner = product(x.shape, size_t(axis), x.rank());
    const std::vector<int64_t> norm_shape(x.shape.begin() + axis, x.shape.end());
    auto expand = [&](const Tensor & t) {
        const std::vector<float> v = to_vector<float>(t);
        const auto s = broadcast_strides(t.shape, norm_shape);
        std::vector<float> out(static_cast<size_t>(inner));
        for (int64_t i = 0; i < inner; i++) {
            int64_t rest = i, from = 0;
            for (int d = int(norm_shape.size()) - 1; d >= 0; d--) {
                from += (rest % norm_shape[d]) * s[d];
                rest /= norm_shape[d];
            }
            out[size_t(i)] = v[size_t(from)];
        }
        return out;
    };
    const std::vector<float> scale = expand(c.input(1));
    const std::vector<float> bias = c.has(2) ? expand(c.input(2)) : std::vector<float>(static_cast<size_t>(inner), 0.0f);
    Tensor y = Tensor::make(FLOAT, x.shape);
    std::vector<int64_t> stat_shape = x.shape;
    for (size_t d = size_t(axis); d < x.rank(); d++) stat_shape[d] = 1;
    Tensor means = Tensor::make(FLOAT, stat_shape), inv = Tensor::make(FLOAT, stat_shape);
    parallel_for(outer, std::max<int64_t>(1, 4096 / std::max<int64_t>(1, inner)), [&](int64_t begin, int64_t end) {
        for (int64_t o = begin; o < end; o++) {
            const float * in = x.ptr<float>() + o * inner;
            float * out = y.ptr<float>() + o * inner;
            double mean, var;
            mean_var(in, inner, mean, var);
            const double s = 1.0 / std::sqrt(var + eps);
            means.ptr<float>()[o] = float(mean);
            inv.ptr<float>()[o] = float(s);
            for (int64_t i = 0; i < inner; i++) out[i] = float((in[i] - mean) * s) * scale[size_t(i)] + bias[size_t(i)];
        }
    });
    c.output(0, back_to(std::move(y), c.input(0).dtype));
    if (c.out.size() > 1) c.output(1, std::move(means));
    if (c.out.size() > 2) c.output(2, std::move(inv));
}

void op_group_norm(Ctx & c) {
    const Tensor x = as_float(c.input(0));
    const int64_t groups = c.attr_i("num_groups", 1);
    if (x.rank() < 3 || groups < 1 || x.shape[1] % groups) fail(OMNI_ERR_RUN, "GroupNormalization: bad groups");
    const auto scale = to_vector<float>(c.input(1)), bias = to_vector<float>(c.input(2));
    const float eps = c.attr_f("epsilon", 1e-5f);
    const int64_t N = x.shape[0], C = x.shape[1], P = product(x.shape, 2, x.rank()), per = C / groups;
    const bool per_channel = int64_t(scale.size()) == C;
    if (!per_channel && int64_t(scale.size()) != groups) fail(OMNI_ERR_RUN, "GroupNormalization: bad scale");
    Tensor y = Tensor::make(FLOAT, x.shape);
    parallel_for(N * groups, 1, [&](int64_t begin, int64_t end) {
        for (int64_t j = begin; j < end; j++) {
            const float * in = x.ptr<float>() + j * per * P;
            double mean, var;
            mean_var(in, per * P, mean, var);
            const double s = 1.0 / std::sqrt(var + eps);
            for (int64_t ch = 0; ch < per; ch++) {
                const size_t k = size_t(per_channel ? (j % groups) * per + ch : j % groups);
                for (int64_t i = 0; i < P; i++) {
                    y.ptr<float>()[(j * per + ch) * P + i] = float((in[ch * P + i] - mean) * s) * scale[k] + bias[k];
                }
            }
        }
    });
    c.output(0, back_to(std::move(y), c.input(0).dtype));
}

void op_lrn(Ctx & c) {
    const Tensor x = as_float(c.input(0));
    const int64_t size = c.attr_i("size", 1);
    if (x.rank() < 2 || size < 1) fail(OMNI_ERR_RUN, "LRN: bad input");
    const float alpha = c.attr_f("alpha", 1e-4f), beta = c.attr_f("beta", 0.75f), bias = c.attr_f("bias", 1.0f);
    const int64_t N = x.shape[0], C = x.shape[1], P = product(x.shape, 2, x.rank());
    Tensor y = Tensor::make(FLOAT, x.shape);
    const int64_t before = (size - 1) / 2, after = size / 2;
    for (int64_t n = 0; n < N; n++) {
        for (int64_t ch = 0; ch < C; ch++) {
            for (int64_t i = 0; i < P; i++) {
                double sum = 0;
                for (int64_t k = std::max<int64_t>(0, ch - before); k <= std::min(C - 1, ch + after); k++) {
                    const float v = x.ptr<float>()[(n * C + k) * P + i];
                    sum += double(v) * v;
                }
                const int64_t at_pos = (n * C + ch) * P + i;
                y.ptr<float>()[at_pos] = float(x.ptr<float>()[at_pos] / std::pow(bias + alpha / double(size) * sum, double(beta)));
            }
        }
    }
    c.output(0, back_to(std::move(y), c.input(0).dtype));
}

void op_lp_normalization(Ctx & c) {
    const Tensor x = as_float(c.input(0));
    const int64_t axis = norm_axis(c.attr_i("axis", -1), x.rank(), "LpNormalization");
    const int64_t p = c.attr_i("p", 2);
    const int64_t outer = product(x.shape, 0, size_t(axis)), len = x.shape[axis], inner = product(x.shape, size_t(axis) + 1, x.rank());
    Tensor y = Tensor::make(FLOAT, x.shape);
    for (int64_t o = 0; o < outer; o++) {
        for (int64_t i = 0; i < inner; i++) {
            double norm = 0;
            for (int64_t k = 0; k < len; k++) {
                const double v = x.ptr<float>()[(o * len + k) * inner + i];
                norm += p == 1 ? std::fabs(v) : v * v;
            }
            if (p == 2) norm = std::sqrt(norm);
            for (int64_t k = 0; k < len; k++) {
                const int64_t at_pos = (o * len + k) * inner + i;
                y.ptr<float>()[at_pos] = norm == 0 ? 0.0f : float(x.ptr<float>()[at_pos] / norm);
            }
        }
    }
    c.output(0, back_to(std::move(y), c.input(0).dtype));
}

void op_dropout(Ctx & c) {
    bool training = false;
    if (c.has(2)) training = at<uint8_t>(c.input(2), 0) != 0;
    const float ratio = c.has(1) ? at<float>(c.input(1), 0) : c.attr_f("ratio", 0.5f);
    if (training && ratio != 0) fail(OMNI_ERR_UNSUPPORTED, "Dropout in training mode");
    c.output(0, c.input(0));
    if (c.out.size() > 1) {
        Tensor mask = Tensor::make(BOOL, c.input(0).shape);
        std::fill(mask.raw(), mask.raw() + mask.size(), uint8_t(1));
        c.output(1, std::move(mask));
    }
}

// ---- resize -----------------------------------------------------------------------

struct Taps {
    std::vector<int64_t> index; // n_out * width
    std::vector<float>   weight;
    int                  width = 1;
};

Taps resize_taps(Ctx & c, int64_t in, int64_t out, double scale) {
    const std::string mode = c.attr_s("mode", "nearest");
    const std::string coords = c.attr_s("coordinate_transformation_mode", "half_pixel");
    const std::string nearest = c.attr_s("nearest_mode", "round_prefer_floor");
    const double a = c.attr_f("cubic_coeff_a", -0.75f);
    const bool exclude = c.attr_i("exclude_outside", 0) != 0;
    if (coords == "tf_crop_and_resize") fail(OMNI_ERR_UNSUPPORTED, "Resize: tf_crop_and_resize");
    Taps t;
    t.width = mode == "nearest" ? 1 : mode == "linear" ? 2 : 4;
    for (int64_t o = 0; o < out; o++) {
        double x;
        if (coords == "align_corners") {
            // ONNX uses the unrounded resized length, in * scale, not the integer output size.
            const double resized = double(in) * scale;
            x = resized <= 1 ? 0 : double(o) * double(in - 1) / (resized - 1);
        } else if (coords == "asymmetric") {
            x = o / scale;
        } else if (coords == "tf_half_pixel_for_nn") {
            x = (o + 0.5) / scale;
        } else if (coords == "pytorch_half_pixel") {
            x = out > 1 ? (o + 0.5) / scale - 0.5 : -0.5;
        } else if (coords == "half_pixel_symmetric") {
            const double whole = scale * in;
            const double adjust = double(out) / whole;
            const double offset = in / 2.0 * (1 - adjust);
            x = offset + (o + 0.5) / scale - 0.5;
        } else {
            x = (o + 0.5) / scale - 0.5;
        }
        if (mode == "nearest") {
            double r;
            if (nearest == "round_prefer_ceil") r = std::floor(x + 0.5);
            else if (nearest == "floor") r = std::floor(x);
            else if (nearest == "ceil") r = std::ceil(x);
            else r = std::ceil(x - 0.5);
            t.index.push_back(std::max<int64_t>(0, std::min<int64_t>(in - 1, int64_t(r))));
            t.weight.push_back(1.0f);
            continue;
        }
        const int64_t base = int64_t(std::floor(x));
        const double f = x - base;
        double w[4];
        int64_t i0 = base;
        if (mode == "linear") {
            w[0] = 1 - f;
            w[1] = f;
        } else {
            auto keys = [a](double d) {
                d = std::fabs(d);
                if (d <= 1) return ((a + 2) * d - (a + 3)) * d * d + 1;
                if (d < 2) return ((a * d - 5 * a) * d + 8 * a) * d - 4 * a;
                return 0.0;
            };
            i0 = base - 1;
            for (int k = 0; k < 4; k++) w[k] = keys(x - (i0 + k));
        }
        double sum = 0;
        for (int k = 0; k < t.width; k++) {
            if (exclude && (i0 + k < 0 || i0 + k >= in)) w[k] = 0;
            sum += w[k];
        }
        for (int k = 0; k < t.width; k++) {
            t.index.push_back(std::max<int64_t>(0, std::min<int64_t>(in - 1, i0 + k)));
            t.weight.push_back(float(exclude && sum != 0 ? w[k] / sum : w[k]));
        }
    }
    return t;
}

void op_resize(Ctx & c) {
    const Tensor & input = c.input(0);
    const size_t rank = input.rank();
    std::vector<float> scales;
    std::vector<int64_t> sizes;
    if (c.node.op == "Upsample") {
        if (c.has(1)) scales = to_vector<float>(c.input(1));
        else scales = c.attr_floats("scales");
    } else if (c.opset >= 11) {
        if (c.has(2) && c.input(2).size() > 0) scales = to_vector<float>(c.input(2));
        if (c.has(3)) sizes = to_vector<int64_t>(c.input(3));
    } else {
        scales = to_vector<float>(c.input(1));
    }
    std::vector<int64_t> axes = c.attr_ints("axes");
    if (axes.empty()) for (size_t d = 0; d < rank; d++) axes.push_back(int64_t(d));
    for (int64_t & ax : axes) ax = norm_axis(ax, rank, "Resize");

    std::vector<int64_t> out = input.shape;
    std::vector<double> scale(rank, 1.0);
    if (!sizes.empty()) {
        if (sizes.size() != axes.size()) fail(OMNI_ERR_RUN, "Resize: sizes do not match the axes");
        const std::string policy = c.attr_s("keep_aspect_ratio_policy", "stretch");
        if (policy == "stretch") {
            for (size_t i = 0; i < axes.size(); i++) {
                out[axes[i]] = sizes[i];
                scale[axes[i]] = double(sizes[i]) / double(input.shape[axes[i]]);
            }
        } else {
            double common = policy == "not_larger" ? HUGE_VAL : -HUGE_VAL;
            for (size_t i = 0; i < axes.size(); i++) {
                const double s = double(sizes[i]) / double(input.shape[axes[i]]);
                common = policy == "not_larger" ? std::min(common, s) : std::max(common, s);
            }
            for (size_t i = 0; i < axes.size(); i++) {
                out[axes[i]] = int64_t(std::floor(input.shape[axes[i]] * common + 0.5));
                scale[axes[i]] = common;
            }
        }
    } else {
        if (scales.size() != axes.size()) fail(OMNI_ERR_RUN, "Resize: scales do not match the axes");
        for (size_t i = 0; i < axes.size(); i++) {
            scale[axes[i]] = scales[i];
            out[axes[i]] = int64_t(std::floor(double(input.shape[axes[i]]) * double(scales[i])));
        }
    }
    if (c.attr_i("antialias", 0) != 0) {
        for (size_t d = 0; d < rank; d++) {
            if (scale[d] < 1) fail(OMNI_ERR_UNSUPPORTED, "Resize: antialiased downscaling");
        }
    }
    element_count(out);

    // Linear and cubic interpolation are separable, so the axes are resized one at a time.
    Tensor current = as_float(input);
    for (size_t d = 0; d < rank; d++) {
        if (out[d] == current.shape[d] && scale[d] == 1.0) continue;
        const int64_t in = current.shape[d];
        if (in <= 0) fail(OMNI_ERR_RUN, "Resize: empty input");
        const Taps t = resize_taps(c, in, out[d], scale[d]);
        std::vector<int64_t> shape = current.shape;
        shape[d] = out[d];
        Tensor next = Tensor::make(FLOAT, shape);
        const int64_t outer = product(shape, 0, d), inner = product(shape, d + 1, rank);
        parallel_for(outer * out[d], 16, [&](int64_t begin, int64_t end) {
            for (int64_t j = begin; j < end; j++) {
                const int64_t o = j / out[d], p = j % out[d];
                float * dst = next.ptr<float>() + j * inner;
                std::fill(dst, dst + inner, 0.0f);
                for (int k = 0; k < t.width; k++) {
                    const float w = t.weight[size_t(p * t.width + k)];
                    const float * src = current.ptr<float>() + (o * in + t.index[size_t(p * t.width + k)]) * inner;
                    if (t.width == 1) std::copy(src, src + inner, dst);
                    else for (int64_t i = 0; i < inner; i++) dst[i] += w * src[i];
                }
            }
        });
        current = std::move(next);
    }
    // Integer images are rounded, not truncated.
    if (input.dtype == UINT8 || input.dtype == INT8) {
        for (int64_t i = 0; i < current.size(); i++) current.ptr<float>()[i] = std::nearbyint(current.ptr<float>()[i]);
    }
    c.output(0, back_to(std::move(current), input.dtype));
}

// ---- detection --------------------------------------------------------------------

void op_nms(Ctx & c) {
    const Tensor & boxes = c.input(0);
    const Tensor & scores = c.input(1);
    if (boxes.rank() != 3 || scores.rank() != 3 || boxes.shape[2] != 4 || boxes.shape[1] != scores.shape[2] ||
        boxes.shape[0] != scores.shape[0]) {
        fail(OMNI_ERR_RUN, "NonMaxSuppression: boxes and scores do not match");
    }
    const int64_t limit = c.has(2) ? at<int64_t>(c.input(2), 0) : 0;
    const float iou_limit = c.has(3) ? at<float>(c.input(3), 0) : 0.0f;
    const bool has_score_limit = c.has(4);
    const float score_limit = has_score_limit ? at<float>(c.input(4), 0) : 0.0f;
    const bool center = c.attr_i("center_point_box", 0) != 0;
    const auto b = to_vector<float>(boxes), s = to_vector<float>(scores);
    const int64_t B = scores.shape[0], C = scores.shape[1], N = scores.shape[2];
    auto corners = [&](int64_t i, float * out) {
        const float * p = &b[size_t(i * 4)];
        if (center) {
            out[0] = p[0] - p[2] / 2; out[1] = p[1] - p[3] / 2; out[2] = p[0] + p[2] / 2; out[3] = p[1] + p[3] / 2;
        } else {
            out[0] = std::min(p[1], p[3]); out[1] = std::min(p[0], p[2]); out[2] = std::max(p[1], p[3]); out[3] = std::max(p[0], p[2]);
        }
    };
    std::vector<int64_t> picked;
    for (int64_t batch = 0; batch < B && limit > 0; batch++) {
        for (int64_t cls = 0; cls < C; cls++) {
            const float * sc = &s[size_t((batch * C + cls) * N)];
            std::vector<int64_t> order;
            for (int64_t i = 0; i < N; i++) {
                if (!has_score_limit || sc[i] > score_limit) order.push_back(i);
            }
            std::stable_sort(order.begin(), order.end(), [&](int64_t x, int64_t y) { return sc[x] > sc[y]; });
            std::vector<int64_t> kept;
            for (int64_t i : order) {
                if (int64_t(kept.size()) >= limit) break;
                float u[4];
                corners(batch * N + i, u);
                bool suppressed = false;
                for (int64_t k : kept) {
                    float v[4];
                    corners(batch * N + k, v);
                    const float w = std::max(0.0f, std::min(u[2], v[2]) - std::max(u[0], v[0]));
                    const float h = std::max(0.0f, std::min(u[3], v[3]) - std::max(u[1], v[1]));
                    const float inter = w * h;
                    const float uni = (u[2] - u[0]) * (u[3] - u[1]) + (v[2] - v[0]) * (v[3] - v[1]) - inter;
                    if (uni > 0 && inter / uni > iou_limit) {
                        suppressed = true;
                        break;
                    }
                }
                if (!suppressed) {
                    kept.push_back(i);
                    picked.insert(picked.end(), {batch, cls, i});
                }
            }
        }
    }
    c.output(0, from_vector<int64_t>(picked, {int64_t(picked.size() / 3), 3}));
}

// ---- quantization ---------------------------------------------------------------

// Spreads a scalar or per-axis parameter over every element of x.
struct PerAxis {
    std::vector<double> value;
    int64_t inner = 1, len = 1;
    PerAxis(const Tensor * t, const Tensor & x, int64_t axis, double def) {
        if (t) value = to_vector<double>(*t);
        else value = {def};
        if (value.size() > 1) {
            if (x.rank() == 0) fail(OMNI_ERR_RUN, "per-axis quantization of a scalar");
            const int64_t a = norm_axis(axis, x.rank(), "Quantize");
            len = x.shape[a];
            inner = product(x.shape, size_t(a) + 1, x.rank());
            if (int64_t(value.size()) != len) fail(OMNI_ERR_UNSUPPORTED, "blocked quantization is not supported");
        }
    }
    double at_element(int64_t i) const { return value.size() == 1 ? value[0] : value[size_t((i / inner) % len)]; }
};

void op_quantize(Ctx & c) {
    if (c.attr_i("block_size", 0) != 0) fail(OMNI_ERR_UNSUPPORTED, "blocked quantization is not supported");
    const Tensor & x = c.input(0);
    int dtype = int(c.attr_i("output_dtype", 0));
    if (c.has(2)) dtype = c.input(2).dtype;
    if (dtype == 0) dtype = UINT8;
    const PerAxis scale(&c.input(1), x, c.attr_i("axis", 1), 1);
    const PerAxis zero(c.has(2) ? &c.input(2) : nullptr, x, c.attr_i("axis", 1), 0);
    const auto v = to_vector<double>(x);
    std::vector<double> q(v.size());
    for (size_t i = 0; i < v.size(); i++) {
        q[i] = std::nearbyint(double(float(v[i]) / float(scale.at_element(int64_t(i))))) + zero.at_element(int64_t(i));
    }
    c.output(0, from_vector<double>(q, x.shape, dtype));
}

void op_dequantize(Ctx & c) {
    if (c.attr_i("block_size", 0) != 0) fail(OMNI_ERR_UNSUPPORTED, "blocked quantization is not supported");
    const Tensor & x = c.input(0);
    const PerAxis scale(&c.input(1), x, c.attr_i("axis", 1), 1);
    const PerAxis zero(c.has(2) ? &c.input(2) : nullptr, x, c.attr_i("axis", 1), 0);
    const auto v = to_vector<double>(x);
    Tensor y = Tensor::make(FLOAT, x.shape);
    for (size_t i = 0; i < v.size(); i++) {
        y.ptr<float>()[i] = float((v[i] - zero.at_element(int64_t(i))) * scale.at_element(int64_t(i)));
    }
    int out = int(c.attr_i("output_dtype", 0));
    if (!out) out = c.input(1).dtype == FLOAT16 ? FLOAT16 : FLOAT;
    c.output(0, cast(y, out));
}

void op_dynamic_quantize(Ctx & c) {
    const Tensor x  = as_float(c.input(0));
    const float * px = x.ptr<float>();
    const int64_t n  = x.size();
    float lo = 0, hi = 0;
    for (int64_t i = 0; i < n; i++) {
        lo = std::min(lo, px[i]);
        hi = std::max(hi, px[i]);
    }
    const float scale = hi > lo ? (hi - lo) / 255.0f : 1.0f;
    const float zp = std::max(0.0f, std::min(255.0f, std::nearbyint(-lo / scale)));
    Tensor y = Tensor::make_uninit(UINT8, x.shape);
    uint8_t * py = y.ptr<uint8_t>();
    // Division, as the operator defines it: a multiply by 1/scale can round some values the other way.
    parallel_for(n, 1 << 16, [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; i++) {
            const float q = std::nearbyint(px[i] / scale) + zp;
            py[i] = uint8_t(std::max(0.0f, std::min(255.0f, q)));
        }
    });
    c.output(0, std::move(y));
    c.output(1, from_vector<float>({scale}, {}));
    c.output(2, from_vector<uint8_t>({uint8_t(zp)}, {}));
}

// Integer matrix multiply with numpy batch broadcasting; zero points are scalar for A and
// scalar or per column for B.
// B (a 2-D weight) minus its zero point, as floats, and its largest magnitude.
struct IntWeights {
    std::vector<float> f;
    int32_t            max = 0;
};

std::shared_ptr<IntWeights> int_weights(const Tensor & b, const Tensor * zb) {
    const int64_t k = b.shape[0], n = b.shape[1];
    std::vector<int32_t> zero(size_t(n), 0);
    if (zb) {
        const auto z = to_vector<int32_t>(*zb);
        for (int64_t i = 0; i < n; i++) zero[size_t(i)] = z.size() == 1 ? z[0] : z.at(size_t(i));
    }
    auto       w  = std::make_shared<IntWeights>();
    const auto vb = to_vector<int32_t>(b);
    w->f.resize(size_t(k * n));
    for (int64_t i = 0; i < k * n; i++) {
        const int32_t v = vb[size_t(i)] - zero[size_t(i % n)];
        w->f[size_t(i)] = float(v);
        w->max          = std::max(w->max, std::abs(v));
    }
    return w;
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
#define OMNI_SDOT 1
#endif

// B as int8 columns for the dot-product kernel: bt[j * kp + p] = b[p, j] - zb[j], k padded to 16,
// with each column's sum for the zero-point corrections. ok is false when a value does not fit int8.
struct Int8Columns {
    std::vector<int8_t>  bt;
    std::vector<int32_t> colsum;
    int64_t              kp = 0;
    bool                 ok = true;
};

std::shared_ptr<Int8Columns> int8_columns(const Tensor & b, const Tensor * zb) {
    const int64_t k = b.shape[0], n = b.shape[1];
    auto          w = std::make_shared<Int8Columns>();
    w->kp           = (k + 15) / 16 * 16;
    w->bt.assign(size_t(n * w->kp), 0);
    w->colsum.assign(size_t(n), 0);
    std::vector<int32_t> zero(size_t(n), 0);
    if (zb) {
        const auto z = to_vector<int32_t>(*zb);
        for (int64_t i = 0; i < n; i++) zero[size_t(i)] = z.size() == 1 ? z[0] : z.at(size_t(i));
    }
    const auto vb = to_vector<int32_t>(b);
    for (int64_t p = 0; p < k; p++) {
        for (int64_t j = 0; j < n; j++) {
            const int32_t v = vb[size_t(p * n + j)] - zero[size_t(j)];
            if (v < -128 || v > 127) w->ok = false;
            w->bt[size_t(j * w->kp + p)] = int8_t(v);
            w->colsum[size_t(j)] += v;
        }
    }
    return w;
}

#ifdef OMNI_SDOT
// y[i, j] = sum_p (a[i, p] - za) * bt[j, p], with a held as int8 a' = a - shift (shift 128 for
// uint8 inputs), corrected by (shift - za) * colsum[j]. Four rows by four columns per step.
void sdot_matmul(const int8_t * a, int64_t rows, int64_t kp, const Int8Columns & w, int64_t n, int32_t corr,
                 int32_t * y) {
    parallel_for((n + 3) / 4, 16, [&](int64_t b0, int64_t b1) {
        for (int64_t jb = b0; jb < b1; jb++) {
            const int64_t j0 = jb * 4, nj = std::min<int64_t>(4, n - j0);
            const int8_t * bc[4];
            for (int c = 0; c < 4; c++) bc[c] = w.bt.data() + (j0 + std::min<int64_t>(c, nj - 1)) * kp;
            for (int64_t i0 = 0; i0 < rows; i0 += 4) {
                const int64_t ni = std::min<int64_t>(4, rows - i0);
                const int8_t * ar[4];
                for (int r = 0; r < 4; r++) ar[r] = a + (i0 + std::min<int64_t>(r, ni - 1)) * kp;
                int32x4_t acc[4][4];
                for (int r = 0; r < 4; r++)
                    for (int c = 0; c < 4; c++) acc[r][c] = vdupq_n_s32(0);
                for (int64_t p = 0; p < kp; p += 16) {
                    int8x16_t bv[4], av[4];
                    for (int c = 0; c < 4; c++) bv[c] = vld1q_s8(bc[c] + p);
                    for (int r = 0; r < 4; r++) av[r] = vld1q_s8(ar[r] + p);
                    for (int r = 0; r < 4; r++)
                        for (int c = 0; c < 4; c++) acc[r][c] = vdotq_s32(acc[r][c], av[r], bv[c]);
                }
                for (int r = 0; r < ni; r++) {
                    for (int c = 0; c < nj; c++) {
                        y[(i0 + r) * n + j0 + c] = vaddvq_s32(acc[r][c]) + corr * w.colsum[size_t(j0 + c)];
                    }
                }
            }
        }
    });
}
#endif

Tensor matmul_integer(const Tensor & a, const Tensor & b, const Tensor * za, const Tensor * zb, const Ctx * c = nullptr,
                      size_t b_input = 1) {
    if (a.rank() < 2 || b.rank() < 2) fail(OMNI_ERR_UNSUPPORTED, "MatMulInteger: vectors are not supported");
    const int64_t m = a.shape[a.rank() - 2], k = a.shape.back(), k2 = b.shape[b.rank() - 2], n = b.shape.back();
    if (k != k2) fail(OMNI_ERR_RUN, "MatMulInteger: inner dimensions differ");
#ifdef OMNI_SDOT
    if (b.rank() == 2 && (!zb || zb->size() == 1 || zb->size() == n) && (a.dtype == UINT8 || a.dtype == INT8)) {
        // 8-bit weights stay 8-bit: the kernel reads a quarter of the bytes a float path would.
        std::shared_ptr<Int8Columns> w;
        if (c) {
            w = std::static_pointer_cast<Int8Columns>(constant_cache(*c, b_input, "matmul-integer-sdot", [&] {
                return std::static_pointer_cast<void>(int8_columns(b, zb));
            }));
        }
        if (!w) w = int8_columns(b, zb);
        if (w->ok) {
            const int32_t zero_a = za ? at<int32_t>(*za, 0) : 0;
            const int32_t shift  = a.dtype == UINT8 ? 128 : 0;
            const int64_t rows   = a.size() / k;
            std::vector<int8_t> ap(size_t(rows * w->kp), 0);
            if (a.dtype == UINT8) {
                const uint8_t * pa = a.ptr<uint8_t>();
                for (int64_t r = 0; r < rows; r++)
                    for (int64_t p = 0; p < k; p++) ap[size_t(r * w->kp + p)] = int8_t(int32_t(pa[r * k + p]) - 128);
            } else {
                const int8_t * pa = a.ptr<int8_t>();
                for (int64_t r = 0; r < rows; r++) std::memcpy(&ap[size_t(r * w->kp)], pa + r * k, size_t(k));
            }
            std::vector<int64_t> shape(a.shape.begin(), a.shape.end() - 1);
            shape.push_back(n);
            Tensor y = Tensor::make_uninit(INT32, shape);
            sdot_matmul(ap.data(), rows, w->kp, *w, n, shift - zero_a, y.ptr<int32_t>());
            return y;
        }
    }
#endif
    if (b.rank() == 2 && (!zb || zb->size() == 1 || zb->size() == n)) {
        // Weights: converted once and kept. The product runs as float matrix multiplies over slices
        // of k short enough that every partial sum is an exact float integer, so the int32 result
        // is the same as the integer loop's, at the speed of the float multiply (AMX on Apple).
        std::shared_ptr<IntWeights> w;
        if (c) {
            w = std::static_pointer_cast<IntWeights>(constant_cache(*c, b_input, "matmul-integer-b", [&] {
                return std::static_pointer_cast<void>(int_weights(b, zb));
            }));
        }
        if (!w) w = int_weights(b, zb);
        const int32_t zero_a = za ? at<int32_t>(*za, 0) : 0;
        const auto    va     = to_vector<int32_t>(a);
        const int64_t rows   = int64_t(va.size()) / k;
        std::vector<float> fa(va.size());
        int32_t max_a = 0;
        for (size_t i = 0; i < va.size(); i++) {
            const int32_t v = va[i] - zero_a;
            fa[i]           = float(v);
            max_a           = std::max(max_a, std::abs(v));
        }
        const int64_t bound = std::max<int64_t>(1, int64_t(max_a) * w->max);
        const int64_t slice = std::min<int64_t>(k, std::max<int64_t>(1, ((int64_t(1) << 24) - 1) / bound));
        std::vector<int64_t> shape(a.shape.begin(), a.shape.end() - 1);
        shape.push_back(n);
        Tensor y = Tensor::make(INT32, shape);
        int32_t * out = y.ptr<int32_t>();
        std::vector<float> part(size_t(rows * n));
        for (int64_t k0 = 0; k0 < k; k0 += slice) {
            const int64_t kc = std::min(slice, k - k0);
            gemm_f32(false, false, rows, n, kc, 1.0f, fa.data() + k0, k, w->f.data() + k0 * n, n, 0.0f, part.data(), n);
            for (int64_t j = 0; j < rows * n; j++) out[j] += int32_t(std::lrint(part[size_t(j)]));
        }
        return y;
    }
    const std::vector<int64_t> ba(a.shape.begin(), a.shape.end() - 2), bb(b.shape.begin(), b.shape.end() - 2);
    const auto batch = broadcast_shape(ba, bb, "MatMulInteger");
    std::vector<int64_t> shape = batch;
    shape.push_back(m);
    shape.push_back(n);
    Tensor y = Tensor::make(INT32, shape);
    const int32_t zero_a = za ? at<int32_t>(*za, 0) : 0;
    std::vector<int32_t> zero_b(size_t(n), 0);
    if (zb) {
        const auto z = to_vector<int32_t>(*zb);
        for (int64_t i = 0; i < n; i++) zero_b[size_t(i)] = z.size() == 1 ? z[0] : z.at(size_t(i));
    }
    const auto va = to_vector<int16_t>(a), vb = to_vector<int16_t>(b);
    const auto sa = broadcast_strides(ba, batch), sb = broadcast_strides(bb, batch);
    const int64_t batches = element_count(batch);

    // Every product and partial sum fits in float32's 24-bit mantissa when
    // k * max|a - za| * max|b - zb| < 2^24; then the fast float multiply is exact. Converting B
    // costs k * n, so this only pays off with enough rows.
    int32_t max_a = 0, max_b = 0;
    const bool enough_rows = m >= 64;
    if (enough_rows) {
        for (int16_t v : va) max_a = std::max(max_a, std::abs(int32_t(v) - zero_a));
        for (size_t i = 0; i < vb.size(); i++) max_b = std::max(max_b, std::abs(int32_t(vb[i]) - zero_b[i % size_t(n)]));
    }
    if (enough_rows && double(k) * max_a * max_b < double(1 << 24)) {
        std::vector<float> fa(va.size()), fb(vb.size());
        for (size_t i = 0; i < va.size(); i++) fa[i] = float(va[i] - zero_a);
        for (size_t i = 0; i < vb.size(); i++) fb[i] = float(vb[i] - zero_b[i % size_t(n)]);
        std::vector<float> fy(size_t(m * n));
        for (int64_t i = 0; i < batches; i++) {
            int64_t rest = i, ia = 0, ib = 0;
            for (int d = int(batch.size()) - 1; d >= 0; d--) {
                ia += (rest % batch[d]) * sa[d];
                ib += (rest % batch[d]) * sb[d];
                rest /= batch[d];
            }
            gemm_f32(false, false, m, n, k, 1.0f, fa.data() + ia * m * k, k, fb.data() + ib * k * n, n, 0.0f, fy.data(), n);
            int32_t * out = y.ptr<int32_t>() + i * m * n;
            for (int64_t j = 0; j < m * n; j++) out[j] = int32_t(std::lrint(fy[size_t(j)]));
        }
        return y;
    }
    for (int64_t i = 0; i < batches; i++) {
        int64_t rest = i, ia = 0, ib = 0;
        for (int d = int(batch.size()) - 1; d >= 0; d--) {
            ia += (rest % batch[d]) * sa[d];
            ib += (rest % batch[d]) * sb[d];
            rest /= batch[d];
        }
        // B with its zero point removed, once per batch.
        std::vector<int16_t> centred(size_t(k * n));
        for (int64_t p = 0; p < k; p++) {
            for (int64_t col = 0; col < n; col++) centred[size_t(p * n + col)] = int16_t(vb[size_t(ib * k * n + p * n + col)] - zero_b[size_t(col)]);
        }
        const int16_t * pa = va.data() + ia * m * k;
        int32_t * out = y.ptr<int32_t>() + i * m * n;
        parallel_for(m, 4, [&](int64_t begin, int64_t end) {
            for (int64_t r = begin; r < end; r++) {
                int32_t * row = out + r * n;
                for (int64_t p = 0; p < k; p++) {
                    const int32_t u = pa[r * k + p] - zero_a;
                    if (u == 0) continue;
                    const int16_t * br = &centred[size_t(p * n)];
                    for (int64_t col = 0; col < n; col++) row[col] += u * br[col];
                }
            }
        });
    }
    return y;
}

Tensor requantize(const Tensor & acc, double scale, int64_t channel_axis, const std::vector<double> & per_channel,
                  double zero, int dtype) {
    Tensor y = Tensor::make(FLOAT, acc.shape);
    const int64_t inner = channel_axis >= 0 ? product(acc.shape, size_t(channel_axis) + 1, acc.rank()) : 1;
    const int64_t len = channel_axis >= 0 ? acc.shape[channel_axis] : 1;
    std::vector<double> q(size_t(acc.size()));
    for (int64_t i = 0; i < acc.size(); i++) {
        double s = scale;
        if (!per_channel.empty()) s *= per_channel.size() == 1 ? per_channel[0] : per_channel.at(size_t((i / inner) % len));
        q[size_t(i)] = std::nearbyint(acc.ptr<int32_t>()[i] * s) + zero;
    }
    return from_vector<double>(q, acc.shape, dtype);
}

void op_matmul_integer(Ctx & c) {
    c.output(0, matmul_integer(c.input(0), c.input(1), c.has(2) ? &c.input(2) : nullptr, c.has(3) ? &c.input(3) : nullptr,
                               &c, 1));
}

void op_qlinear_matmul(Ctx & c) {
    // a, a_scale, a_zero, b, b_scale, b_zero, y_scale, y_zero
    const Tensor acc = matmul_integer(c.input(0), c.input(3), &c.input(2), &c.input(5), &c, 3);
    const double s = double(at<float>(c.input(1), 0)) / at<float>(c.input(6), 0);
    const auto b_scale = to_vector<double>(c.input(4));
    c.output(0, requantize(acc, s, int64_t(acc.rank()) - 1, b_scale, at<double>(c.input(7), 0), c.input(7).dtype));
}

Tensor conv_integer(Ctx & c, const Tensor & x, const Tensor & w, const Tensor * zx, const Tensor * zw) {
    const int64_t group = c.attr_i("group", 1);
    check_conv(x, w, group, "ConvInteger");
    const std::vector<int64_t> spatial(x.shape.begin() + 2, x.shape.end());
    const std::vector<int64_t> kernel(w.shape.begin() + 2, w.shape.end());
    const Window win = make_window(c, spatial, kernel, false);
    const int64_t N = x.shape[0], C = x.shape[1], M = w.shape[0], Cg = w.shape[1], Mg = M / group;
    const int64_t K = win.kernel_size(), P = win.out_positions(), I = win.in_positions();
    std::vector<int64_t> shape = {N, M};
    shape.insert(shape.end(), win.out.begin(), win.out.end());
    Tensor y = Tensor::make(INT32, shape);
    const auto vx = to_vector<int32_t>(x), vw = to_vector<int32_t>(w);
    const int32_t zero_x = zx ? at<int32_t>(*zx, 0) : 0;
    std::vector<int32_t> zero_w = zw ? to_vector<int32_t>(*zw) : std::vector<int32_t>{0};
    const auto off = win.offsets();
    parallel_for(N * M, 1, [&](int64_t begin, int64_t end) {
        for (int64_t j = begin; j < end; j++) {
            const int64_t n = j / M, m = j % M, g = m / Mg;
            const int32_t zm = zero_w.size() == 1 ? zero_w[0] : zero_w.at(size_t(m));
            for (int64_t p = 0; p < P; p++) {
                int32_t sum = 0;
                for (int64_t ci = 0; ci < Cg; ci++) {
                    const int32_t * in = &vx[size_t((n * C + g * Cg + ci) * I)];
                    const int32_t * weight = &vw[size_t((m * Cg + ci) * K)];
                    for (int64_t k = 0; k < K; k++) {
                        const int64_t o = off[size_t(p * K + k)];
                        if (o >= 0) sum += (in[o] - zero_x) * (weight[k] - zm);
                    }
                }
                y.ptr<int32_t>()[j * P + p] = sum;
            }
        }
    });
    return y;
}

void op_conv_integer(Ctx & c) {
    c.output(0, conv_integer(c, c.input(0), c.input(1), c.has(2) ? &c.input(2) : nullptr, c.has(3) ? &c.input(3) : nullptr));
}

void op_qlinear_conv(Ctx & c) {
    // x, x_scale, x_zero, w, w_scale, w_zero, y_scale, y_zero, B
    Tensor acc = conv_integer(c, c.input(0), c.input(3), &c.input(2), &c.input(5));
    if (c.has(8)) {
        const auto bias = to_vector<int32_t>(c.input(8));
        const int64_t M = acc.shape[1], P = product(acc.shape, 2, acc.rank());
        for (int64_t i = 0; i < acc.size(); i++) acc.ptr<int32_t>()[i] += bias.at(size_t((i / P) % M));
    }
    const double s = double(at<float>(c.input(1), 0)) / at<float>(c.input(6), 0);
    c.output(0, requantize(acc, s, 1, to_vector<double>(c.input(4)), at<double>(c.input(7), 0), c.input(7).dtype));
}

// com.microsoft MatMulNBits: A times a block-quantized weight [N columns, K rows].
void op_matmul_nbits(Ctx & c) {
    const Tensor a = as_float(c.input(0));
    const int64_t K = c.attr_i("K", 0), N = c.attr_i("N", 0), bits = c.attr_i("bits", 4), block = c.attr_i("block_size", 32);
    if (K <= 0 || N <= 0 || (bits != 2 && bits != 4 && bits != 8) || block < 16 || a.rank() < 1 || a.shape.back() != K) {
        fail(OMNI_ERR_RUN, "MatMulNBits: inconsistent attributes");
    }
    const int64_t blocks = (K + block - 1) / block, blob = (block * bits + 7) / 8;
    const Tensor & packed = c.input(1);
    const auto scales = to_vector<float>(c.input(2));
    if (packed.dtype != UINT8 || packed.size() != N * blocks * blob || int64_t(scales.size()) != N * blocks) {
        fail(OMNI_ERR_RUN, "MatMulNBits: weight or scales have the wrong size");
    }
    std::vector<float> zero(size_t(N * blocks), float(1 << (bits - 1)));
    if (c.has(3)) {
        const Tensor & z = c.input(3);
        if (z.dtype == UINT8 && bits == 4) {
            const int64_t per_row = (blocks + 1) / 2;
            if (z.size() != N * per_row) fail(OMNI_ERR_RUN, "MatMulNBits: bad zero points");
            for (int64_t n = 0; n < N; n++) {
                for (int64_t i = 0; i < blocks; i++) {
                    zero[size_t(n * blocks + i)] = float((z.ptr<uint8_t>()[n * per_row + i / 2] >> (4 * (i % 2))) & 15);
                }
            }
        } else {
            zero = to_vector<float>(z);
            if (int64_t(zero.size()) != N * blocks) fail(OMNI_ERR_RUN, "MatMulNBits: bad zero points");
        }
    }
    std::vector<float> w(size_t(N * K)); // [N, K]
    const int per_byte = int(8 / bits), mask = (1 << bits) - 1;
    parallel_for(N, 8, [&](int64_t begin, int64_t end) {
        for (int64_t n = begin; n < end; n++) {
            for (int64_t k = 0; k < K; k++) {
                const int64_t i = k / block, j = k % block;
                const uint8_t byte = packed.ptr<uint8_t>()[(n * blocks + i) * blob + j / per_byte];
                const int q = (byte >> (bits * (j % per_byte))) & mask;
                w[size_t(n * K + k)] = (float(q) - zero[size_t(n * blocks + i)]) * scales[size_t(n * blocks + i)];
            }
        }
    });
    const int64_t rows = a.size() / K;
    std::vector<int64_t> shape = a.shape;
    shape.back() = N;
    Tensor y = Tensor::make(FLOAT, shape);
    gemm_f32(false, true, rows, N, K, 1.0f, a.ptr<float>(), K, w.data(), K, 0.0f, y.ptr<float>(), N);
    if (c.has(4)) {
        const auto bias = to_vector<float>(c.input(4));
        if (int64_t(bias.size()) != N) fail(OMNI_ERR_RUN, "MatMulNBits: bad bias");
        for (int64_t i = 0; i < y.size(); i++) y.ptr<float>()[i] += bias[size_t(i % N)];
    }
    c.output(0, back_to(std::move(y), c.input(0).dtype));
}

// ---- recurrent layers -----------------------------------------------------------

float activate(const std::string & name, float v, float alpha, float beta) {
    const std::string n = name;
    if (n == "Sigmoid" || n == "sigmoid") return 1.0f / (1.0f + std::exp(-v));
    if (n == "Tanh" || n == "tanh") return std::tanh(v);
    if (n == "Relu" || n == "relu") return std::max(v, 0.0f);
    if (n == "HardSigmoid") return std::max(0.0f, std::min(1.0f, alpha * v + beta));
    if (n == "LeakyRelu") return v >= 0 ? v : alpha * v;
    if (n == "Softsign") return v / (1 + std::fabs(v));
    if (n == "Softplus") return std::log1p(std::exp(v));
    fail(OMNI_ERR_UNSUPPORTED, "recurrent activation " + name);
}

// kind 0 RNN, 1 GRU, 2 LSTM
void op_recurrent(Ctx & c, int kind) {
    const Tensor x = as_float(c.input(0)), w = as_float(c.input(1)), r = as_float(c.input(2));
    const int64_t gates = kind == 2 ? 4 : kind == 1 ? 3 : 1;
    const bool layout = c.attr_i("layout", 0) != 0;
    if (x.rank() != 3 || w.rank() != 3 || r.rank() != 3) fail(OMNI_ERR_RUN, c.node.op + ": inputs must be 3D");
    const int64_t T = layout ? x.shape[1] : x.shape[0], B = layout ? x.shape[0] : x.shape[1], I = x.shape[2];
    const int64_t dirs = w.shape[0], H = r.shape[2];
    const std::string direction = c.attr_s("direction", "forward");
    if (dirs != (direction == "bidirectional" ? 2 : 1) || w.shape[1] != gates * H || w.shape[2] != I ||
        r.shape[0] != dirs || r.shape[1] != gates * H) {
        fail(OMNI_ERR_RUN, c.node.op + ": weights do not match the input");
    }
    if (c.has(4) && kind >= 0) {
        for (int64_t v : to_vector<int64_t>(c.input(4))) {
            if (v != T) fail(OMNI_ERR_UNSUPPORTED, c.node.op + ": sequences shorter than the batch");
        }
    }
    std::vector<float> bias(size_t(dirs * 2 * gates * H), 0.0f);
    if (c.has(3)) {
        bias = to_vector<float>(c.input(3));
        if (int64_t(bias.size()) != dirs * 2 * gates * H) fail(OMNI_ERR_RUN, c.node.op + ": bad bias");
    }
    auto state = [&](size_t input) {
        std::vector<float> s(size_t(dirs * B * H), 0.0f);
        if (c.has(input)) {
            const auto v = to_vector<float>(c.input(input));
            if (int64_t(v.size()) != dirs * B * H) fail(OMNI_ERR_RUN, c.node.op + ": bad initial state");
            for (int64_t d = 0; d < dirs; d++) {
                for (int64_t b = 0; b < B; b++) {
                    const int64_t from = layout ? (b * dirs + d) * H : (d * B + b) * H;
                    std::copy(v.begin() + from, v.begin() + from + H, s.begin() + (d * B + b) * H);
                }
            }
        }
        return s;
    };
    std::vector<float> h = state(5);
    std::vector<float> cell = kind == 2 ? state(6) : std::vector<float>();
    std::vector<float> peep(size_t(dirs * 3 * H), 0.0f);
    if (kind == 2 && c.has(7)) {
        peep = to_vector<float>(c.input(7));
        if (int64_t(peep.size()) != dirs * 3 * H) fail(OMNI_ERR_RUN, "LSTM: bad peepholes");
    }

    std::vector<std::string> act;
    if (const Attr * a = c.attr("activations")) act = a->strings;
    const std::vector<std::string> defaults = kind == 2 ? std::vector<std::string>{"Sigmoid", "Tanh", "Tanh"}
                                              : kind == 1 ? std::vector<std::string>{"Sigmoid", "Tanh"}
                                                          : std::vector<std::string>{"Tanh"};
    if (act.empty()) {
        for (int64_t d = 0; d < dirs; d++) act.insert(act.end(), defaults.begin(), defaults.end());
    }
    if (act.size() != size_t(dirs) * defaults.size()) fail(OMNI_ERR_RUN, c.node.op + ": wrong number of activations");
    const auto alphas = c.attr_floats("activation_alpha"), betas = c.attr_floats("activation_beta");
    const float clip = c.attr_f("clip", 0.0f);
    const bool input_forget = c.attr_i("input_forget", 0) != 0;
    const bool linear_before_reset = c.attr_i("linear_before_reset", 0) != 0;

    std::vector<int64_t> y_shape = layout ? std::vector<int64_t>{B, T, dirs, H} : std::vector<int64_t>{T, dirs, B, H};
    Tensor y = Tensor::make(FLOAT, y_shape);
    std::vector<float> pre(size_t(gates * H)), out(static_cast<size_t>(H)), reset_h(static_cast<size_t>(H));

    for (int64_t d = 0; d < dirs; d++) {
        const bool reverse = direction == "reverse" || d == 1;
        const float * W = w.ptr<float>() + d * gates * H * I;
        const float * R = r.ptr<float>() + d * gates * H * H;
        const float * Bw = bias.data() + d * 2 * gates * H;
        const float * Br = Bw + gates * H;
        const size_t a0 = size_t(d) * defaults.size();
        auto f = [&](size_t which, float v) {
            if (clip > 0) v = std::max(-clip, std::min(clip, v));
            const size_t k = a0 + which;
            return activate(act[k], v, k < alphas.size() ? alphas[k] : 0.2f, k < betas.size() ? betas[k] : 0.5f);
        };
        for (int64_t b = 0; b < B; b++) {
            float * hs = h.data() + (d * B + b) * H;
            float * cs = kind == 2 ? cell.data() + (d * B + b) * H : nullptr;
            for (int64_t step = 0; step < T; step++) {
                const int64_t t = reverse ? T - 1 - step : step;
                const float * xt = x.ptr<float>() + (layout ? (b * T + t) * I : (t * B + b) * I);
                for (int64_t g = 0; g < gates; g++) {
                    for (int64_t j = 0; j < H; j++) {
                        const int64_t row = g * H + j;
                        float v = Bw[row];
                        const float * wr = W + row * I;
                        for (int64_t i = 0; i < I; i++) v += wr[i] * xt[i];
                        // The GRU candidate state multiplies a reset copy of h, so it is added later.
                        if (!(kind == 1 && g == 2)) {
                            const float * rr = R + row * H;
                            for (int64_t i = 0; i < H; i++) v += rr[i] * hs[i];
                            v += Br[row];
                        }
                        pre[size_t(row)] = v;
                    }
                }
                if (kind == 0) {
                    for (int64_t j = 0; j < H; j++) out[size_t(j)] = f(0, pre[size_t(j)]);
                } else if (kind == 1) { // gates: z, r, h
                    for (int64_t j = 0; j < H; j++) reset_h[size_t(j)] = f(0, pre[size_t(H + j)]);
                    for (int64_t j = 0; j < H; j++) {
                        const float * rr = R + (2 * H + j) * H;
                        float v = pre[size_t(2 * H + j)];
                        if (linear_before_reset) {
                            float lin = Br[2 * H + j];
                            for (int64_t i = 0; i < H; i++) lin += rr[i] * hs[i];
                            v += reset_h[size_t(j)] * lin;
                        } else {
                            for (int64_t i = 0; i < H; i++) v += rr[i] * reset_h[size_t(i)] * hs[i];
                            v += Br[2 * H + j];
                        }
                        const float z = f(0, pre[size_t(j)]);
                        out[size_t(j)] = (1 - z) * f(1, v) + z * hs[j];
                    }
                } else { // LSTM gates: i, o, f, c
                    const float * P = peep.data() + d * 3 * H;
                    for (int64_t j = 0; j < H; j++) {
                        const float it = f(0, pre[size_t(j)] + P[j] * cs[j]);
                        const float ft = input_forget ? 1 - it : f(0, pre[size_t(2 * H + j)] + P[2 * H + j] * cs[j]);
                        const float ct = ft * cs[j] + it * f(1, pre[size_t(3 * H + j)]);
                        const float ot = f(0, pre[size_t(H + j)] + P[H + j] * ct);
                        out[size_t(j)] = ot * f(2, ct);
                        cs[j] = ct;
                    }
                }
                std::copy(out.begin(), out.end(), hs);
                float * yt = y.ptr<float>() + (layout ? ((b * T + t) * dirs + d) * H : ((t * dirs + d) * B + b) * H);
                std::copy(out.begin(), out.end(), yt);
            }
        }
    }
    auto final_state = [&](const std::vector<float> & s) {
        std::vector<int64_t> shape = layout ? std::vector<int64_t>{B, dirs, H} : std::vector<int64_t>{dirs, B, H};
        Tensor t = Tensor::make(FLOAT, shape);
        for (int64_t d = 0; d < dirs; d++) {
            for (int64_t b = 0; b < B; b++) {
                const int64_t to = layout ? (b * dirs + d) * H : (d * B + b) * H;
                std::copy(s.begin() + (d * B + b) * H, s.begin() + (d * B + b + 1) * H, t.ptr<float>() + to);
            }
        }
        return t;
    };
    const int dtype = c.input(0).dtype;
    c.output(0, back_to(std::move(y), dtype));
    if (c.out.size() > 1) c.output(1, back_to(final_state(h), dtype));
    if (kind == 2 && c.out.size() > 2) c.output(2, back_to(final_state(cell), dtype));
}

} // namespace

void register_nn_ops(Registry & r) {
    r[":Conv"] = op_conv;
    r[":ConvTranspose"] = op_conv_transpose;
    r[":MaxPool"] = [](Ctx & c) { op_pool(c, true); };
    r[":AveragePool"] = [](Ctx & c) { op_pool(c, false); };
    r[":GlobalAveragePool"] = [](Ctx & c) { op_global_pool(c, 0); };
    r[":GlobalMaxPool"] = [](Ctx & c) { op_global_pool(c, 1); };
    r[":GlobalLpPool"] = [](Ctx & c) { op_global_pool(c, 2); };
    r[":BatchNormalization"] = op_batch_norm;
    r[":InstanceNormalization"] = op_instance_norm;
    r[":LayerNormalization"] = op_layer_norm;
    r[":GroupNormalization"] = op_group_norm;
    r[":LRN"] = op_lrn;
    r[":LpNormalization"] = op_lp_normalization;
    r[":Dropout"] = op_dropout;
    r[":Resize"] = op_resize;
    r[":Upsample"] = op_resize;
    r[":NonMaxSuppression"] = op_nms;
    r[":QuantizeLinear"] = op_quantize;
    r[":DequantizeLinear"] = op_dequantize;
    r[":DynamicQuantizeLinear"] = op_dynamic_quantize;
    r[":MatMulInteger"] = op_matmul_integer;
    r[":QLinearMatMul"] = op_qlinear_matmul;
    r[":ConvInteger"] = op_conv_integer;
    r[":QLinearConv"] = op_qlinear_conv;
    r["ms:MatMulNBits"] = op_matmul_nbits;
    r[":RNN"] = [](Ctx & c) { op_recurrent(c, 0); };
    r[":GRU"] = [](Ctx & c) { op_recurrent(c, 1); };
    r[":LSTM"] = [](Ctx & c) { op_recurrent(c, 2); };
}

} // namespace graph
} // namespace omni
