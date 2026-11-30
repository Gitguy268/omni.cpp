// Elementwise math, comparisons, reductions, softmax and linear algebra.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

#include "exec.h"
#include "parallel.h"
#if defined(__APPLE__)
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#endif

namespace omni {
namespace graph {

namespace {

constexpr int64_t grain = 1 << 16; // elements per thread chunk for cheap operators

// ---- elementwise unary -----------------------------------------------------

// erf for float with only multiplies, adds and one divide, so the loop vectorizes:
// x * P(x^2) / Q(x^2), fitted for omni on [0, 4] (within 5e-7 of erf in float).
inline float fast_erf(float x) {
    x              = std::min(4.0f, std::max(-4.0f, x));
    const float x2 = x * x;
    float       p  = 1.91881071032185e-08f;
    p              = p * x2 + -1.988984877243638e-06f;
    p              = p * x2 + 0.0001556044298922643f;
    p              = p * x2 + 0.004299337510019541f;
    p              = p * x2 + 0.05245732516050339f;
    p              = p * x2 + 0.2141181379556656f;
    p              = p * x2 + 1.1283786296844482f;
    float q        = 0.0010992558673024178f;
    q              = q * x2 + 0.015565520152449608f;
    q              = q * x2 + 0.1208718866109848f;
    q              = q * x2 + 0.5230849981307983f;
    q              = q * x2 + 1.0f;
    return x * p / q;
}

template <typename F>
void unary_float(Ctx & c, F f) {
    const Tensor & x = c.input(0);
    Tensor y = Tensor::make_uninit(x.dtype, x.shape);
    const int64_t n = x.size();
    with_type(x.dtype, [&](auto tag) {
        using T = decltype(tag);
        const T * in = x.ptr<T>();
        T * out = y.ptr<T>();
        parallel_for(n, grain, [&](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; i++) {
                const auto v = static_cast<compute_t<T>>(in[i]);
                if constexpr (std::is_same<compute_t<T>, double>::value) {
                    out[i] = convert<T>(f(v));
                } else {
                    out[i] = convert<T>(f(static_cast<float>(v)));
                }
            }
        });
    });
    c.output(0, std::move(y));
}

#define UNARY(NAME, EXPR) \
    r[":" NAME] = [](Ctx & c) { unary_float(c, [](auto x) { using T = decltype(x); return static_cast<T>(EXPR); }); }

// Abs, Neg and Sign also apply to integers, where going through float would lose bits.
template <typename F>
void unary_any(Ctx & c, F f) {
    const Tensor & x = c.input(0);
    Tensor y = Tensor::make_uninit(x.dtype, x.shape);
    with_type(x.dtype, [&](auto tag) {
        using T = decltype(tag);
        using C = compute_t<T>;
        const T * in = x.ptr<T>();
        T * out = y.ptr<T>();
        parallel_for(x.size(), grain, [&](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; i++) out[i] = convert<T>(f(static_cast<C>(in[i])));
        });
    });
    c.output(0, std::move(y));
}

void predicate(Ctx & c, bool (*f)(double)) {
    const Tensor & x = c.input(0);
    Tensor y = Tensor::make(BOOL, x.shape);
    with_type(x.dtype, [&](auto tag) {
        using T = decltype(tag);
        const T * in = x.ptr<T>();
        uint8_t * out = y.ptr<uint8_t>();
        for (int64_t i = 0; i < x.size(); i++) out[i] = f(double(static_cast<compute_t<T>>(in[i]))) ? 1 : 0;
    });
    c.output(0, std::move(y));
}

// ---- broadcasting binary -----------------------------------------------------

// Walks the broadcast output and calls f(out_index, a_index, b_index).
template <typename F>
void broadcast2(const std::vector<int64_t> & a, const std::vector<int64_t> & b, const std::vector<int64_t> & out, F f) {
    const int64_t n = element_count(out);
    if (n == 0) return;
    const auto sa = broadcast_strides(a, out);
    const auto sb = broadcast_strides(b, out);
    const int rank = int(out.size());
    const int64_t inner = rank ? out[rank - 1] : 1;
    const int64_t ia = rank ? sa[rank - 1] : 0, ib = rank ? sb[rank - 1] : 0;
    const int64_t outer = n / inner;
    parallel_for(outer, std::max<int64_t>(1, grain / inner), [&](int64_t begin, int64_t end) {
        std::vector<int64_t> index(size_t(std::max(rank - 1, 0)), 0);
        int64_t rest = begin, ao = 0, bo = 0;
        for (int d = rank - 2; d >= 0; d--) {
            index[d] = rest % out[d];
            rest /= out[d];
            ao += index[d] * sa[d];
            bo += index[d] * sb[d];
        }
        for (int64_t row = begin; row < end; row++) {
            const int64_t base = row * inner;
            for (int64_t i = 0; i < inner; i++) f(base + i, ao + i * ia, bo + i * ib);
            for (int d = rank - 2; d >= 0; d--) {
                index[d]++;
                ao += sa[d];
                bo += sb[d];
                if (index[d] < out[d]) break;
                ao -= sa[d] * out[d];
                bo -= sb[d] * out[d];
                index[d] = 0;
            }
        }
    });
}

Tensor same_type(const Tensor & b, int dtype, const char * op) {
    if (b.dtype != dtype) {
        fail(OMNI_ERR_FORMAT, std::string(op) + ": inputs have different types");
    }
    return b;
}

template <typename F>
Tensor arithmetic(const Tensor & a, const Tensor & b, const char * op, F f) {
    same_type(b, a.dtype, op);
    Tensor y = Tensor::make_uninit(a.dtype, broadcast_shape(a.shape, b.shape, op));
    if (a.dtype == FLOAT && y.size() > 0) {
        // Float fast paths: equal shapes, a scalar on either side, or b a vector along the last
        // axes of a (biases, scales). Plain loops the compiler vectorizes.
        const float * pa  = a.ptr<float>();
        const float * pb  = b.ptr<float>();
        float *       out = y.ptr<float>();
        const int64_t n   = y.size();
        auto          run = [&](auto body) {
            parallel_for(n, grain, [&](int64_t lo, int64_t hi) {
                for (int64_t i = lo; i < hi; i++) body(i);
            });
        };
        auto suffix = [](const Tensor & big, const Tensor & small) {
            if (small.rank() > big.rank()) return false;
            size_t lead = 0;
            while (lead < small.rank() && small.shape[lead] == 1) lead++;
            for (size_t d = lead; d < small.rank(); d++) {
                if (small.shape[d] != big.shape[big.rank() - small.rank() + d]) return false;
            }
            return true;
        };
        if (a.shape == b.shape) {
            run([&](int64_t i) { out[i] = float(f(pa[i], pb[i])); });
            return y;
        }
        if (b.size() == 1 && a.size() == n) {
            const float v = pb[0];
            run([&](int64_t i) { out[i] = float(f(pa[i], v)); });
            return y;
        }
        if (a.size() == 1 && b.size() == n) {
            const float v = pa[0];
            run([&](int64_t i) { out[i] = float(f(v, pb[i])); });
            return y;
        }
        if (a.size() == n && b.size() > 0 && suffix(a, b)) {
            const int64_t m = b.size();
            parallel_for(n / m, std::max<int64_t>(1, grain / m), [&](int64_t lo, int64_t hi) {
                for (int64_t r = lo; r < hi; r++) {
                    for (int64_t j = 0; j < m; j++) out[r * m + j] = float(f(pa[r * m + j], pb[j]));
                }
            });
            return y;
        }
    }
    with_type(a.dtype, [&](auto tag) {
        using T = decltype(tag);
        using C = compute_t<T>;
        const T * pa = a.ptr<T>();
        const T * pb = b.ptr<T>();
        T * out = y.ptr<T>();
        broadcast2(a.shape, b.shape, y.shape, [&](int64_t i, int64_t x, int64_t z) {
            out[i] = convert<T>(f(static_cast<C>(pa[x]), static_cast<C>(pb[z])));
        });
    });
    return y;
}

template <typename F>
void binary_op(Ctx & c, F f) {
    c.output(0, arithmetic(c.input(0), c.input(1), c.node.op.c_str(), f));
}

// Sum, Mean, Max and Min take any number of inputs.
template <typename F>
void variadic(Ctx & c, F f) {
    Tensor acc = c.input(0);
    for (size_t i = 1; i < c.in.size(); i++) acc = arithmetic(acc, c.input(i), c.node.op.c_str(), f);
    c.output(0, std::move(acc));
}

template <typename F>
void compare(Ctx & c, F f) {
    const Tensor & a = c.input(0);
    const Tensor & b = c.input(1);
    same_type(b, a.dtype, c.node.op.c_str());
    Tensor y = Tensor::make(BOOL, broadcast_shape(a.shape, b.shape, c.node.op.c_str()));
    uint8_t * out = y.ptr<uint8_t>();
    if (a.dtype == STRING) {
        if (c.node.op != "Equal") fail(OMNI_ERR_UNSUPPORTED, c.node.op + " does not take strings");
        broadcast2(a.shape, b.shape, y.shape, [&](int64_t i, int64_t x, int64_t z) {
            out[i] = (*a.strs)[size_t(x)] == (*b.strs)[size_t(z)] ? 1 : 0;
        });
    } else {
        with_type(a.dtype, [&](auto tag) {
            using T = decltype(tag);
            using C = compute_t<T>;
            const T * pa = a.ptr<T>();
            const T * pb = b.ptr<T>();
            broadcast2(a.shape, b.shape, y.shape, [&](int64_t i, int64_t x, int64_t z) {
                out[i] = f(static_cast<C>(pa[x]), static_cast<C>(pb[z])) ? 1 : 0;
            });
        });
    }
    c.output(0, std::move(y));
}

template <typename F>
void bitwise(Ctx & c, F f) {
    const Tensor & a = c.input(0);
    const Tensor & b = c.input(1);
    same_type(b, a.dtype, c.node.op.c_str());
    Tensor y = Tensor::make(a.dtype, broadcast_shape(a.shape, b.shape, c.node.op.c_str()));
    with_type(a.dtype, [&](auto tag) {
        using T = decltype(tag);
        if constexpr (std::is_integral<T>::value) {
            const T * pa = a.ptr<T>();
            const T * pb = b.ptr<T>();
            T * out = y.ptr<T>();
            broadcast2(a.shape, b.shape, y.shape, [&](int64_t i, int64_t x, int64_t z) {
                out[i] = static_cast<T>(f(pa[x], pb[z]));
            });
        } else {
            fail(OMNI_ERR_UNSUPPORTED, c.node.op + " takes integers");
        }
    });
    c.output(0, std::move(y));
}

void op_pow(Ctx & c) {
    // The exponent may have another type than the base.
    const Tensor & a = c.input(0);
    const Tensor & b = c.input(1);
    Tensor y = Tensor::make(a.dtype, broadcast_shape(a.shape, b.shape, "Pow"));
    const std::vector<double> e = to_vector<double>(b);
    if (a.dtype == FLOAT && e.size() == 1 && (e[0] == 2.0 || e[0] == 0.5) && y.shape == a.shape) {
        const float * in = a.ptr<float>();
        float * out = y.ptr<float>();
        const bool square = e[0] == 2.0;
        parallel_for(a.size(), grain, [&](int64_t b0, int64_t e0) {
            for (int64_t i = b0; i < e0; i++) out[i] = square ? in[i] * in[i] : std::sqrt(in[i]);
        });
        c.output(0, std::move(y));
        return;
    }
    with_type(a.dtype, [&](auto tag) {
        using T = decltype(tag);
        using C = compute_t<T>;
        const T * pa = a.ptr<T>();
        T * out = y.ptr<T>();
        broadcast2(a.shape, b.shape, y.shape, [&](int64_t i, int64_t x, int64_t z) {
            if constexpr (std::is_same<C, float>::value) {
                out[i] = convert<T>(std::pow(static_cast<C>(pa[x]), static_cast<float>(e[size_t(z)])));
            } else {
                out[i] = convert<T>(std::pow(double(static_cast<C>(pa[x])), e[size_t(z)]));
            }
        });
    });
    c.output(0, std::move(y));
}

void op_prelu(Ctx & c) {
    const Tensor & x = c.input(0);
    Tensor slope = c.input(1);
    if (slope.rank() == 1 && x.rank() >= 2 && slope.shape[0] == x.shape[1] && slope.shape[0] != x.shape.back()) {
        std::vector<int64_t> s(x.rank() - 1, 1);
        s[0] = slope.shape[0];
        slope = slope.reshaped(s);
    }
    c.output(0, arithmetic(x, slope, "PRelu", [](auto v, auto s) { return v < 0 ? decltype(v)(v * s) : v; }));
    if (c.out.size() && c.out[0].shape != x.shape) fail(OMNI_ERR_RUN, "PRelu: slope does not broadcast to the input");
}

void op_clip(Ctx & c) {
    const Tensor & x = c.input(0);
    double lo = -std::numeric_limits<double>::infinity(), hi = -lo;
    if (const Attr * a = c.attr("min")) lo = a->f;
    if (const Attr * a = c.attr("max")) hi = a->f;
    if (c.has(1)) lo = at<double>(c.input(1), 0);
    if (c.has(2)) hi = at<double>(c.input(2), 0);
    Tensor y = Tensor::make_uninit(x.dtype, x.shape);
    with_type(x.dtype, [&](auto tag) {
        using T = decltype(tag);
        using C = compute_t<T>;
        const T * in = x.ptr<T>();
        T * out = y.ptr<T>();
        const C clo = c.has(1) || c.attr("min") ? static_cast<C>(convert<T>(lo)) : std::numeric_limits<C>::lowest();
        const C chi = c.has(2) || c.attr("max") ? static_cast<C>(convert<T>(hi)) : std::numeric_limits<C>::max();
        const bool has_lo = c.has(1) || c.attr("min"), has_hi = c.has(2) || c.attr("max");
        parallel_for(x.size(), grain, [&](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; i++) {
                C v = static_cast<C>(in[i]);
                if (has_lo && v < clo) v = clo;
                if (has_hi && v > chi) v = chi;
                out[i] = convert<T>(v);
            }
        });
    });
    c.output(0, std::move(y));
}

void op_where(Ctx & c) {
    const Tensor & cond = c.input(0);
    const Tensor & a = c.input(1);
    const Tensor & b = c.input(2);
    same_type(b, a.dtype, "Where");
    const auto ab = broadcast_shape(a.shape, b.shape, "Where");
    const auto out_shape = broadcast_shape(cond.shape, ab, "Where");
    Tensor y = Tensor::make(a.dtype, out_shape);
    const auto sc = broadcast_strides(cond.shape, out_shape);
    const auto sa = broadcast_strides(a.shape, out_shape);
    const auto sb = broadcast_strides(b.shape, out_shape);
    const int64_t n = y.size();
    const uint8_t * pc = cond.ptr<uint8_t>();
    std::vector<int64_t> index(out_shape.size(), 0);
    int64_t oc = 0, oa = 0, ob = 0;
    for (int64_t i = 0; i < n; i++) {
        if (pc[oc]) copy_elements(y, i, a, oa, 1);
        else copy_elements(y, i, b, ob, 1);
        for (int d = int(out_shape.size()) - 1; d >= 0; d--) {
            index[d]++;
            oc += sc[d];
            oa += sa[d];
            ob += sb[d];
            if (index[d] < out_shape[d]) break;
            oc -= sc[d] * out_shape[d];
            oa -= sa[d] * out_shape[d];
            ob -= sb[d] * out_shape[d];
            index[d] = 0;
        }
    }
    c.output(0, std::move(y));
}

// ---- reductions -----------------------------------------------------------

enum class Reduce { sum, mean, max, min, prod, l1, l2, logsum, logsumexp, sumsquare };

std::vector<int64_t> reduce_axes(Ctx & c) {
    if (c.has(1)) return to_vector<int64_t>(c.input(1));
    return c.attr_ints("axes");
}

void op_reduce(Ctx & c, Reduce kind) {
    const Tensor & x = c.input(0);
    std::vector<int64_t> axes = reduce_axes(c);
    const bool keep = c.attr_i("keepdims", 1) != 0;
    const size_t rank = x.rank();
    std::vector<bool> reduced(rank, false);
    if (axes.empty()) {
        if (c.attr_i("noop_with_empty_axes", 0)) {
            c.output(0, x);
            return;
        }
        reduced.assign(rank, true);
    } else {
        for (int64_t a : axes) reduced[norm_axis(a, rank, c.node.op.c_str())] = true;
    }
    std::vector<int64_t> kept_shape, out_shape;
    for (size_t i = 0; i < rank; i++) {
        kept_shape.push_back(reduced[i] ? 1 : x.shape[i]);
        if (!reduced[i]) out_shape.push_back(x.shape[i]);
        else if (keep) out_shape.push_back(1);
    }
    Tensor y = Tensor::make(x.dtype, out_shape);
    const int64_t n_out = element_count(kept_shape);
    // Fast path: float sum or mean over the last axes, as in layer normalization.
    size_t first_reduced = rank;
    while (first_reduced > 0 && reduced[first_reduced - 1]) first_reduced--;
    bool suffix = first_reduced < rank;
    for (size_t i = 0; i < first_reduced; i++) suffix = suffix && !reduced[i];
    if (suffix && x.dtype == FLOAT && (kind == Reduce::sum || kind == Reduce::mean) && x.size() > 0) {
        const int64_t row = product(x.shape, first_reduced, rank);
        const float * in = x.ptr<float>();
        float * out = y.ptr<float>();
        parallel_for(n_out, std::max<int64_t>(1, (1 << 14) / std::max<int64_t>(1, row)), [&](int64_t b, int64_t e) {
            for (int64_t r = b; r < e; r++) {
                double sum = 0;
                for (int64_t k = 0; k < row; k++) sum += in[r * row + k];
                out[r] = float(kind == Reduce::mean ? sum / double(row) : sum);
            }
        });
        c.output(0, std::move(y));
        return;
    }
    const auto out_strides = broadcast_strides(kept_shape, x.shape);
    const int64_t n = x.size();
    int64_t count = 1;
    for (size_t i = 0; i < rank; i++) {
        if (reduced[i]) count *= x.shape[i];
    }

    with_type(x.dtype, [&](auto tag) {
        using T = decltype(tag);
        using C = compute_t<T>;
        // Integer sums and products stay exact in 64 bits.
        using Acc = std::conditional_t<std::is_integral<C>::value, int64_t, double>;
        std::vector<Acc> acc(size_t(n_out), Acc(0));
        if (kind == Reduce::prod) std::fill(acc.begin(), acc.end(), Acc(1));
        if (kind == Reduce::max) {
            std::fill(acc.begin(), acc.end(), std::numeric_limits<C>::has_infinity
                                                  ? Acc(-std::numeric_limits<C>::infinity())
                                                  : Acc(std::numeric_limits<C>::lowest()));
        }
        if (kind == Reduce::min) {
            std::fill(acc.begin(), acc.end(), std::numeric_limits<C>::has_infinity
                                                  ? Acc(std::numeric_limits<C>::infinity())
                                                  : Acc(std::numeric_limits<C>::max()));
        }
        if (kind == Reduce::logsumexp) std::fill(acc.begin(), acc.end(), Acc(-HUGE_VAL));

        const T * in = x.ptr<T>();
        std::vector<int64_t> index(rank, 0);
        int64_t o = 0;
        for (int64_t i = 0; i < n; i++) {
            const Acc v = Acc(static_cast<C>(in[i]));
            Acc & a = acc[size_t(o)];
            switch (kind) {
                case Reduce::sum:
                case Reduce::mean:
                case Reduce::logsum: a += v; break;
                case Reduce::max: if (v > a || v != v) a = v; break;
                case Reduce::min: if (v < a || v != v) a = v; break;
                case Reduce::prod: a *= v; break;
                case Reduce::l1: a += v < 0 ? -v : v; break;
                case Reduce::l2:
                case Reduce::sumsquare: a += v * v; break;
                case Reduce::logsumexp: {
                    const double p = double(a), q = double(v);
                    const double hi = std::max(p, q), lo = std::min(p, q);
                    a = Acc(std::isinf(hi) ? hi : hi + std::log1p(std::exp(lo - hi)));
                    break;
                }
            }
            for (int d = int(rank) - 1; d >= 0; d--) {
                index[d]++;
                o += out_strides[d];
                if (index[d] < x.shape[d]) break;
                o -= out_strides[d] * x.shape[d];
                index[d] = 0;
            }
        }
        T * out = y.ptr<T>();
        for (int64_t i = 0; i < n_out; i++) {
            Acc a = acc[size_t(i)];
            if (kind == Reduce::mean && count > 0) {
                if constexpr (std::is_integral<Acc>::value) a = a / Acc(count);
                else a = a / Acc(count);
            }
            if (count == 0 && kind == Reduce::mean) {
                out[i] = convert<T>(std::numeric_limits<double>::quiet_NaN());
            } else if (kind == Reduce::l2) {
                out[i] = convert<T>(std::sqrt(double(a)));
            } else if (kind == Reduce::logsum) {
                out[i] = convert<T>(std::log(double(a)));
            } else {
                out[i] = convert<T>(a);
            }
        }
    });
    c.output(0, std::move(y));
}

// The tensor seen as [outer, axis length, inner].
struct AxisSplit {
    int64_t outer, len, inner;
    AxisSplit(const std::vector<int64_t> & shape, int64_t axis)
        : outer(product(shape, 0, size_t(axis))), len(shape.empty() ? 1 : shape[size_t(axis)]),
          inner(product(shape, size_t(axis) + 1, shape.size())) {}
};

void op_argmax(Ctx & c, bool want_max) {
    const Tensor & x = c.input(0);
    if (x.rank() == 0) fail(OMNI_ERR_RUN, "ArgMax needs at least one dimension");
    const int64_t axis = norm_axis(c.attr_i("axis", 0), x.rank(), c.node.op.c_str());
    const bool keep = c.attr_i("keepdims", 1) != 0;
    const bool last = c.attr_i("select_last_index", 0) != 0;
    const AxisSplit s(x.shape, axis);
    if (s.len == 0) fail(OMNI_ERR_RUN, "ArgMax over an empty axis");
    std::vector<int64_t> shape = x.shape;
    if (keep) shape[axis] = 1;
    else shape.erase(shape.begin() + axis);
    Tensor y = Tensor::make(INT64, shape);
    int64_t * out = y.ptr<int64_t>();
    with_type(x.dtype, [&](auto tag) {
        using T = decltype(tag);
        using C = compute_t<T>;
        const T * in = x.ptr<T>();
        for (int64_t o = 0; o < s.outer; o++) {
            for (int64_t i = 0; i < s.inner; i++) {
                const int64_t base = o * s.len * s.inner + i;
                int64_t best = 0;
                C value = static_cast<C>(in[base]);
                for (int64_t k = 1; k < s.len; k++) {
                    const C v = static_cast<C>(in[base + k * s.inner]);
                    const bool better = want_max ? (v > value || (last && v == value)) : (v < value || (last && v == value));
                    if (better) {
                        value = v;
                        best = k;
                    }
                }
                out[o * s.inner + i] = best;
            }
        }
    });
    c.output(0, std::move(y));
}

void op_cumsum(Ctx & c) {
    const Tensor & x = c.input(0);
    const int64_t axis = norm_axis(at<int64_t>(c.input(1), 0), x.rank(), "CumSum");
    const bool exclusive = c.attr_i("exclusive", 0) != 0, reverse = c.attr_i("reverse", 0) != 0;
    const AxisSplit s(x.shape, axis);
    Tensor y = Tensor::make(x.dtype, x.shape);
    with_type(x.dtype, [&](auto tag) {
        using T = decltype(tag);
        using C = compute_t<T>;
        using Acc = std::conditional_t<std::is_integral<C>::value, int64_t, double>;
        const T * in = x.ptr<T>();
        T * out = y.ptr<T>();
        for (int64_t o = 0; o < s.outer; o++) {
            for (int64_t i = 0; i < s.inner; i++) {
                const int64_t base = o * s.len * s.inner + i;
                Acc sum = 0;
                for (int64_t k = 0; k < s.len; k++) {
                    const int64_t at_k = base + (reverse ? s.len - 1 - k : k) * s.inner;
                    const Acc v = Acc(static_cast<C>(in[at_k]));
                    if (exclusive) {
                        out[at_k] = convert<T>(sum);
                        sum += v;
                    } else {
                        sum += v;
                        out[at_k] = convert<T>(sum);
                    }
                }
            }
        }
    });
    c.output(0, std::move(y));
}

// ---- softmax family ---------------------------------------------------------

enum class Soft { softmax, log_softmax, hardmax };

void op_softmax(Ctx & c, Soft kind) {
    const Tensor & x = c.input(0);
    if (x.rank() == 0) {
        fail(OMNI_ERR_RUN, "Softmax needs at least one dimension");
    }
    int64_t outer, len, inner, axis;
    if (c.opset >= 13) {
        axis = norm_axis(c.attr_i("axis", -1), x.rank(), c.node.op.c_str());
        const AxisSplit s(x.shape, axis);
        outer = s.outer;
        len = s.len;
        inner = s.inner;
    } else {
        // Before opset 13 everything after the axis is one vector.
        axis = norm_axis(c.attr_i("axis", 1), x.rank(), c.node.op.c_str());
        outer = product(x.shape, 0, size_t(axis));
        len = product(x.shape, size_t(axis), x.rank());
        inner = 1;
    }
    Tensor y = Tensor::make_uninit(x.dtype, x.shape);
    if (len == 0) {
        c.output(0, std::move(y));
        return;
    }
    // Fast path: float rows along the last axis (attention scores).
    if (x.dtype == FLOAT && inner == 1 && kind != Soft::hardmax) {
        const float * in = x.ptr<float>();
        float * out = y.ptr<float>();
        parallel_for(outer, std::max<int64_t>(1, grain / len), [&](int64_t b, int64_t e) {
            for (int64_t r = b; r < e; r++) {
                const float * row = in + r * len;
                float * dst = out + r * len;
                float hi = -INFINITY;
                for (int64_t k = 0; k < len; k++) hi = std::max(hi, row[k]);
                if (std::isinf(hi) && hi < 0) hi = 0;
                double sum = 0;
#if defined(__APPLE__)
                // vForce/vDSP: the row's exponentials in vector registers.
                const float neg = -hi;
                const int   cnt = int(len);
                vDSP_vsadd(row, 1, &neg, dst, 1, vDSP_Length(len));
                vvexpf(dst, dst, &cnt);
                float fsum = 0;
                vDSP_sve(dst, 1, &fsum, vDSP_Length(len));
                sum = fsum;
#else
                for (int64_t k = 0; k < len; k++) {
                    dst[k] = std::exp(row[k] - hi);
                    sum += dst[k];
                }
#endif
                if (kind == Soft::softmax) {
                    const float inv = float(1.0 / sum);
                    for (int64_t k = 0; k < len; k++) dst[k] *= inv;
                } else {
                    const float log_sum = float(std::log(sum));
                    for (int64_t k = 0; k < len; k++) dst[k] = row[k] - hi - log_sum;
                }
            }
        });
        c.output(0, std::move(y));
        return;
    }
    with_type(x.dtype, [&](auto tag) {
        using T = decltype(tag);
        const T * in = x.ptr<T>();
        T * out = y.ptr<T>();
        parallel_for(outer * inner, std::max<int64_t>(1, grain / len), [&](int64_t b, int64_t e) {
            std::vector<double> v(static_cast<size_t>(len), 0.0);
            for (int64_t j = b; j < e; j++) {
                const int64_t base = (j / inner) * len * inner + j % inner;
                double hi = -HUGE_VAL;
                int64_t best = 0;
                for (int64_t k = 0; k < len; k++) {
                    v[k] = double(static_cast<compute_t<T>>(in[base + k * inner]));
                    if (v[k] > hi) {
                        hi = v[k];
                        best = k;
                    }
                }
                if (kind == Soft::hardmax) {
                    for (int64_t k = 0; k < len; k++) out[base + k * inner] = convert<T>(k == best ? 1.0 : 0.0);
                    continue;
                }
                if (std::isinf(hi) && hi < 0) hi = 0;
                double sum = 0;
                for (int64_t k = 0; k < len; k++) sum += std::exp(v[k] - hi);
                const double logsum = std::log(sum);
                for (int64_t k = 0; k < len; k++) {
                    const double l = v[k] - hi - logsum;
                    out[base + k * inner] = convert<T>(kind == Soft::softmax ? std::exp(l) : l);
                }
            }
        });
    });
    c.output(0, std::move(y));
}

// ---- matrix multiply ----------------------------------------------------------

// Multiplies [batch.., m, k] by [batch.., k, n] with numpy broadcasting.
Tensor matmul(const Tensor & a_in, const Tensor & b_in, bool trans_a, bool trans_b) {
    if (a_in.dtype != b_in.dtype) fail(OMNI_ERR_FORMAT, "MatMul: inputs have different types");
    if (a_in.rank() == 0 || b_in.rank() == 0) fail(OMNI_ERR_RUN, "MatMul: scalar input");
    std::vector<int64_t> a = a_in.shape, b = b_in.shape;
    const bool vec_a = a.size() == 1, vec_b = b.size() == 1;
    if (vec_a) a.insert(a.begin(), 1);
    if (vec_b) b.push_back(1);
    if (trans_a) std::swap(a[a.size() - 1], a[a.size() - 2]);
    if (trans_b) std::swap(b[b.size() - 1], b[b.size() - 2]);
    const int64_t m = a[a.size() - 2], k = a[a.size() - 1], k2 = b[b.size() - 2], n = b[b.size() - 1];
    if (k != k2) fail(OMNI_ERR_RUN, "MatMul: inner dimensions differ (" + std::to_string(k) + " and " + std::to_string(k2) + ")");
    const std::vector<int64_t> batch_a(a.begin(), a.end() - 2), batch_b(b.begin(), b.end() - 2);
    const auto batch = broadcast_shape(batch_a, batch_b, "MatMul");
    std::vector<int64_t> shape = batch;
    if (!vec_a) shape.push_back(m);
    if (!vec_b) shape.push_back(n);
    Tensor y = Tensor::make_uninit(a_in.dtype, shape);
    const int64_t batches = element_count(batch);
    const auto sa = broadcast_strides(batch_a, batch);
    const auto sb = broadcast_strides(batch_b, batch);

    auto offsets = [&](int64_t i, int64_t & ia, int64_t & ib) {
        ia = ib = 0;
        for (int d = int(batch.size()) - 1; d >= 0; d--) {
            const int64_t x = i % batch[d];
            i /= batch[d];
            ia += x * sa[d];
            ib += x * sb[d];
        }
    };
    const int64_t lda = trans_a ? m : k, ldb = trans_b ? k : n;

    if (a_in.dtype == FLOAT || a_in.dtype == FLOAT16 || a_in.dtype == BFLOAT16) {
        const Tensor fa = cast(a_in, FLOAT), fb = cast(b_in, FLOAT);
        Tensor fy = a_in.dtype == FLOAT ? y : Tensor::make(FLOAT, shape);
        if (m * n * k <= (int64_t(1) << 14)) {
            // Tiny products (attention heads of short inputs): a BLAS call costs more than the
            // arithmetic, so plain loops, the batch spread over threads.
            parallel_for(batches, std::max<int64_t>(1, (int64_t(1) << 16) / std::max<int64_t>(1, m * n * k)),
                         [&](int64_t lo, int64_t hi) {
                for (int64_t i = lo; i < hi; i++) {
                    int64_t ia, ib;
                    offsets(i, ia, ib);
                    const float * pa = fa.ptr<float>() + ia * m * k;
                    const float * pb = fb.ptr<float>() + ib * k * n;
                    float *       out = fy.ptr<float>() + i * m * n;
                    for (int64_t r = 0; r < m; r++) {
                        float * row = out + r * n;
                        for (int64_t col = 0; col < n; col++) row[col] = 0;
                        for (int64_t p = 0; p < k; p++) {
                            const float u = pa[trans_a ? p * m + r : r * k + p];
                            if (!trans_b) {
                                const float * br = pb + p * n;
                                for (int64_t col = 0; col < n; col++) row[col] += u * br[col];
                            } else {
                                for (int64_t col = 0; col < n; col++) row[col] += u * pb[col * k + p];
                            }
                        }
                    }
                }
            });
            return a_in.dtype == FLOAT ? fy : cast(fy, a_in.dtype);
        }
        for (int64_t i = 0; i < batches; i++) {
            int64_t ia, ib;
            offsets(i, ia, ib);
            gemm_f32(trans_a, trans_b, m, n, k, 1.0f, fa.ptr<float>() + ia * m * k, lda, fb.ptr<float>() + ib * k * n,
                     ldb, 0.0f, fy.ptr<float>() + i * m * n, n);
        }
        return a_in.dtype == FLOAT ? fy : cast(fy, a_in.dtype);
    }
    with_type(a_in.dtype, [&](auto tag) {
        using T = decltype(tag);
        using C = compute_t<T>;
        using Acc = std::conditional_t<std::is_integral<C>::value, int64_t, double>;
        for (int64_t i = 0; i < batches; i++) {
            int64_t ia, ib;
            offsets(i, ia, ib);
            const T * pa = a_in.ptr<T>() + ia * m * k;
            const T * pb = b_in.ptr<T>() + ib * k * n;
            T * out = y.ptr<T>() + i * m * n;
            parallel_for(m, 8, [&](int64_t first, int64_t last) {
                for (int64_t r = first; r < last; r++) {
                    for (int64_t col = 0; col < n; col++) {
                        Acc sum = 0;
                        for (int64_t p = 0; p < k; p++) {
                            const C u = static_cast<C>(pa[trans_a ? p * m + r : r * k + p]);
                            const C v = static_cast<C>(pb[trans_b ? col * k + p : p * n + col]);
                            sum += Acc(u) * Acc(v);
                        }
                        out[r * n + col] = convert<T>(sum);
                    }
                }
            });
        }
    });
    return y;
}

void op_gemm(Ctx & c) {
    const Tensor & a = c.input(0);
    const Tensor & b = c.input(1);
    if (a.rank() != 2 || b.rank() != 2) fail(OMNI_ERR_RUN, "Gemm needs two matrices");
    const float alpha = c.attr_f("alpha", 1.0f), beta = c.attr_f("beta", 1.0f);
    Tensor y = matmul(a, b, c.attr_i("transA", 0) != 0, c.attr_i("transB", 0) != 0);
    const Tensor * bias = c.has(2) ? &c.input(2) : nullptr;
    std::vector<int64_t> strides;
    if (bias) {
        if (bias->dtype != y.dtype) fail(OMNI_ERR_FORMAT, "Gemm: C has another type");
        strides = broadcast_strides(bias->shape, y.shape);
    }
    Tensor out = Tensor::make(y.dtype, y.shape);
    const int64_t rows = y.shape[0], cols = y.shape[1];
    with_type(y.dtype, [&](auto tag) {
        using T = decltype(tag);
        using C = compute_t<T>;
        const T * p = y.ptr<T>();
        T * q = out.ptr<T>();
        const T * pc = bias ? bias->ptr<T>() : nullptr;
        for (int64_t i = 0; i < rows; i++) {
            for (int64_t j = 0; j < cols; j++) {
                double v = double(alpha) * double(static_cast<C>(p[i * cols + j]));
                if (bias) v += double(beta) * double(static_cast<C>(pc[i * strides[0] + j * strides[1]]));
                q[i * cols + j] = convert<T>(v);
            }
        }
    });
    c.output(0, std::move(out));
}

void op_einsum(Ctx & c) {
    std::string eq = c.attr_s("equation", "");
    eq.erase(std::remove(eq.begin(), eq.end(), ' '), eq.end());
    const size_t arrow = eq.find("->");
    const std::string lhs = eq.substr(0, arrow);
    std::vector<std::string> terms;
    size_t start = 0;
    for (;;) {
        const size_t comma = lhs.find(',', start);
        terms.push_back(lhs.substr(start, comma - start));
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    if (terms.size() != c.in.size()) fail(OMNI_ERR_RUN, "Einsum: wrong number of inputs");

    // Ellipsis dimensions get their own letters (digits, which equations cannot use).
    size_t ellipsis_rank = 0;
    for (size_t t = 0; t < terms.size(); t++) {
        const size_t at_dots = terms[t].find("...");
        if (at_dots != std::string::npos) {
            const size_t named = terms[t].size() - 3;
            if (c.input(t).rank() < named) fail(OMNI_ERR_RUN, "Einsum: input rank is too small");
            ellipsis_rank = std::max(ellipsis_rank, c.input(t).rank() - named);
        }
    }
    const std::string dots_all = std::string("0123456789").substr(0, std::min<size_t>(ellipsis_rank, 10));
    auto expand_dots = [&](std::string term, size_t rank) {
        const size_t at_dots = term.find("...");
        if (at_dots == std::string::npos) return term;
        const size_t used = rank - (term.size() - 3);
        return term.substr(0, at_dots) + dots_all.substr(dots_all.size() - used) + term.substr(at_dots + 3);
    };
    for (size_t t = 0; t < terms.size(); t++) {
        terms[t] = expand_dots(terms[t], c.input(t).rank());
        if (terms[t].size() != c.input(t).rank()) fail(OMNI_ERR_RUN, "Einsum: equation does not match input rank");
    }
    std::string out_term;
    if (arrow != std::string::npos) {
        out_term = eq.substr(arrow + 2);
        const size_t at_dots = out_term.find("...");
        if (at_dots != std::string::npos) out_term = out_term.substr(0, at_dots) + dots_all + out_term.substr(at_dots + 3);
    } else {
        std::map<char, int> count;
        for (const auto & t : terms) for (char ch : t) if (!isdigit(ch)) count[ch]++;
        out_term = dots_all;
        for (const auto & kv : count) if (kv.second == 1) out_term += kv.first;
    }

    std::map<char, int64_t> dim;
    for (size_t t = 0; t < terms.size(); t++) {
        for (size_t d = 0; d < terms[t].size(); d++) {
            const int64_t size = c.input(t).shape[d];
            auto it = dim.find(terms[t][d]);
            if (it == dim.end() || it->second == 1) dim[terms[t][d]] = size;
            else if (size != 1 && size != it->second) fail(OMNI_ERR_RUN, "Einsum: dimensions differ");
        }
    }
    std::string letters = out_term;
    for (const auto & kv : dim) if (letters.find(kv.first) == std::string::npos) letters += kv.first;

    std::vector<int64_t> sizes, out_shape;
    for (char ch : letters) {
        if (!dim.count(ch)) fail(OMNI_ERR_RUN, "Einsum: unknown output letter");
        sizes.push_back(dim[ch]);
    }
    for (char ch : out_term) out_shape.push_back(dim[ch]);

    // Stride of each loop letter in each operand (0 when absent or broadcast).
    const size_t n_ops = terms.size();
    std::vector<std::vector<int64_t>> stride(n_ops + 1, std::vector<int64_t>(letters.size(), 0));
    for (size_t t = 0; t < n_ops; t++) {
        const auto s = strides_of(c.input(t).shape);
        for (size_t d = 0; d < terms[t].size(); d++) {
            const size_t l = letters.find(terms[t][d]);
            if (c.input(t).shape[d] != 1) stride[t][l] += s[d]; // repeated letters walk the diagonal
        }
    }
    {
        const auto s = strides_of(out_shape);
        for (size_t d = 0; d < out_term.size(); d++) stride[n_ops][letters.find(out_term[d])] = s[d];
    }
    const int64_t total = element_count(sizes);
    const int64_t out_n = element_count(out_shape);
    const int dtype = c.input(0).dtype;
    std::vector<std::vector<double>> data;
    for (size_t t = 0; t < n_ops; t++) data.push_back(to_vector<double>(c.input(t)));
    std::vector<double> acc(size_t(out_n), 0.0);
    std::vector<int64_t> index(letters.size(), 0), offset(n_ops + 1, 0);
    for (int64_t i = 0; i < total; i++) {
        double v = 1;
        for (size_t t = 0; t < n_ops; t++) v *= data[t][size_t(offset[t])];
        acc[size_t(offset[n_ops])] += v;
        for (int d = int(letters.size()) - 1; d >= 0; d--) {
            index[d]++;
            for (size_t t = 0; t <= n_ops; t++) offset[t] += stride[t][d];
            if (index[d] < sizes[d]) break;
            for (size_t t = 0; t <= n_ops; t++) offset[t] -= stride[t][d] * sizes[d];
            index[d] = 0;
        }
    }
    c.output(0, from_vector<double>(acc, out_shape, dtype));
}

void op_topk(Ctx & c) {
    const Tensor & x = c.input(0);
    if (x.rank() == 0) fail(OMNI_ERR_RUN, "TopK needs at least one dimension");
    const int64_t k = c.has(1) ? at<int64_t>(c.input(1), 0) : c.attr_i("k", 1);
    const int64_t axis = norm_axis(c.attr_i("axis", -1), x.rank(), "TopK");
    const bool largest = c.attr_i("largest", 1) != 0;
    const AxisSplit s(x.shape, axis);
    if (k < 0 || k > s.len) fail(OMNI_ERR_RUN, "TopK: k is out of range");
    std::vector<int64_t> shape = x.shape;
    shape[axis] = k;
    Tensor values = Tensor::make(x.dtype, shape);
    Tensor indices = Tensor::make(INT64, shape);
    with_type(x.dtype, [&](auto tag) {
        using T = decltype(tag);
        using C = compute_t<T>;
        const T * in = x.ptr<T>();
        std::vector<int64_t> order(static_cast<size_t>(s.len));
        for (int64_t o = 0; o < s.outer; o++) {
            for (int64_t i = 0; i < s.inner; i++) {
                const int64_t base = o * s.len * s.inner + i;
                std::iota(order.begin(), order.end(), 0);
                std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int64_t a, int64_t b) {
                    const C va = static_cast<C>(in[base + a * s.inner]), vb = static_cast<C>(in[base + b * s.inner]);
                    if (va != vb) return largest ? va > vb : va < vb;
                    return a < b;
                });
                for (int64_t r = 0; r < k; r++) {
                    const int64_t to = o * k * s.inner + r * s.inner + i;
                    values.ptr<T>()[to] = in[base + order[r] * s.inner];
                    indices.ptr<int64_t>()[to] = order[r];
                }
            }
        }
    });
    c.output(0, std::move(values));
    c.output(1, std::move(indices));
}

void op_cast(Ctx & c) {
    const int to = int(c.attr_i("to", FLOAT));
    c.output(0, cast(c.input(0), to));
}

} // namespace

// Used by other operator files.
Tensor matmul_tensors(const Tensor & a, const Tensor & b, bool trans_a, bool trans_b) {
    return matmul(a, b, trans_a, trans_b);
}

void register_math_ops(Registry & r) {
    UNARY("Exp", std::exp(x));
    UNARY("Log", std::log(x));
    UNARY("Sqrt", std::sqrt(x));
    UNARY("Reciprocal", T(1) / x);
    UNARY("Floor", std::floor(x));
    UNARY("Ceil", std::ceil(x));
    UNARY("Round", std::nearbyint(x));
    UNARY("Sin", std::sin(x));
    UNARY("Cos", std::cos(x));
    UNARY("Tan", std::tan(x));
    UNARY("Asin", std::asin(x));
    UNARY("Acos", std::acos(x));
    UNARY("Atan", std::atan(x));
    UNARY("Sinh", std::sinh(x));
    UNARY("Cosh", std::cosh(x));
    UNARY("Tanh", std::tanh(x));
    UNARY("Asinh", std::asinh(x));
    UNARY("Acosh", std::acosh(x));
    UNARY("Atanh", std::atanh(x));
    r[":Erf"] = [](Ctx & c) {
        unary_float(c, [](auto x) {
            using T = decltype(x);
            if constexpr (std::is_same<T, float>::value) {
                return fast_erf(x);
            } else {
                return static_cast<T>(std::erf(x));
            }
        });
    };
    UNARY("Relu", x > 0 ? x : (x != x ? x : T(0)));
    UNARY("Sigmoid", T(1) / (T(1) + std::exp(-x)));
    UNARY("Softplus", std::log1p(std::exp(-std::fabs(x))) + std::max(x, T(0)));
    UNARY("Softsign", x / (T(1) + std::fabs(x)));
    UNARY("Mish", x * std::tanh(std::log1p(std::exp(-std::fabs(x))) + std::max(x, T(0))));

    r[":Elu"] = [](Ctx & c) {
        const float a = c.attr_f("alpha", 1.0f);
        unary_float(c, [a](auto x) { return x > 0 ? x : decltype(x)(a) * (std::exp(x) - 1); });
    };
    r[":Celu"] = [](Ctx & c) {
        const float a = c.attr_f("alpha", 1.0f);
        unary_float(c, [a](auto x) { using T = decltype(x); return std::max(T(0), x) + std::min(T(0), T(a) * (std::exp(x / T(a)) - 1)); });
    };
    r[":Selu"] = [](Ctx & c) {
        const float a = c.attr_f("alpha", 1.67326f), g = c.attr_f("gamma", 1.0507f);
        unary_float(c, [a, g](auto x) { using T = decltype(x); return x > 0 ? T(g) * x : T(g) * (T(a) * std::exp(x) - T(a)); });
    };
    r[":LeakyRelu"] = [](Ctx & c) {
        const float a = c.attr_f("alpha", 0.01f);
        unary_float(c, [a](auto x) { return x >= 0 ? x : decltype(x)(a) * x; });
    };
    r[":ThresholdedRelu"] = [](Ctx & c) {
        const float a = c.attr_f("alpha", 1.0f);
        unary_float(c, [a](auto x) { return x > decltype(x)(a) ? x : decltype(x)(0); });
    };
    r[":HardSigmoid"] = [](Ctx & c) {
        const float a = c.attr_f("alpha", 0.2f), b = c.attr_f("beta", 0.5f);
        unary_float(c, [a, b](auto x) { using T = decltype(x); return std::max(T(0), std::min(T(1), T(a) * x + T(b))); });
    };
    r[":HardSwish"] = [](Ctx & c) {
        unary_float(c, [](auto x) { using T = decltype(x); return x * std::max(T(0), std::min(T(1), x / T(6) + T(0.5))); });
    };
    r[":Shrink"] = [](Ctx & c) {
        const float bias = c.attr_f("bias", 0.0f), lambda = c.attr_f("lambd", 0.5f);
        unary_any(c, [bias, lambda](auto x) {
            using T = decltype(x);
            const double v = double(x);
            return T(v < -lambda ? v + bias : v > lambda ? v - bias : 0.0);
        });
    };
    auto gelu = [](Ctx & c) {
        const bool tanh_form = c.attr_s("approximate", "none") == "tanh";
        unary_float(c, [tanh_form](auto x) {
            using T = decltype(x);
            if (tanh_form) return T(0.5) * x * (T(1) + std::tanh(T(0.7978845608028654) * (x + T(0.044715) * x * x * x)));
            return T(0.5) * x * (T(1) + std::erf(x * T(0.7071067811865476)));
        });
    };
    r[":Gelu"] = gelu;
    r["ms:Gelu"] = gelu;
    r["ms:QuickGelu"] = [](Ctx & c) {
        const float a = c.attr_f("alpha", 1.702f);
        unary_float(c, [a](auto x) { using T = decltype(x); return x / (T(1) + std::exp(-T(a) * x)); });
    };

    r[":Abs"] = [](Ctx & c) {
        unary_any(c, [](auto x) {
            using T = decltype(x);
            if constexpr (std::is_unsigned<T>::value) return x;
            else if constexpr (std::is_integral<T>::value) return x < 0 ? T(0 - uint64_t(x)) : x;
            else return std::fabs(x);
        });
    };
    r[":Neg"] = [](Ctx & c) {
        unary_any(c, [](auto x) {
            using T = decltype(x);
            if constexpr (std::is_integral<T>::value) return T(0 - uint64_t(x));
            else return -x;
        });
    };
    r[":Sign"] = [](Ctx & c) {
        unary_any(c, [](auto x) {
            using T = decltype(x);
            if constexpr (std::is_unsigned<T>::value) return T(x > 0 ? 1 : 0);
            else return T(x > 0 ? 1 : x < 0 ? -1 : 0);
        });
    };
    r[":IsNaN"] = [](Ctx & c) { predicate(c, [](double v) { return std::isnan(v); }); };
    r[":IsInf"] = [](Ctx & c) {
        const bool pos = c.attr_i("detect_positive", 1) != 0, neg = c.attr_i("detect_negative", 1) != 0;
        const Tensor & x = c.input(0);
        Tensor y = Tensor::make(BOOL, x.shape);
        const auto v = to_vector<double>(x);
        for (size_t i = 0; i < v.size(); i++) {
            y.ptr<uint8_t>()[i] = std::isinf(v[i]) && ((v[i] > 0 && pos) || (v[i] < 0 && neg));
        }
        c.output(0, std::move(y));
    };
    r[":Not"] = [](Ctx & c) {
        const Tensor & x = c.input(0);
        Tensor y = Tensor::make(BOOL, x.shape);
        for (int64_t i = 0; i < x.size(); i++) y.ptr<uint8_t>()[i] = x.ptr<uint8_t>()[i] ? 0 : 1;
        c.output(0, std::move(y));
    };
    r[":BitwiseNot"] = [](Ctx & c) {
        unary_any(c, [](auto x) {
            using T = decltype(x);
            if constexpr (std::is_integral<T>::value) return T(~x);
            else return x;
        });
    };

    r[":Add"] = [](Ctx & c) {
        binary_op(c, [](auto a, auto b) {
            using T = decltype(a);
            if constexpr (std::is_integral<T>::value) return T(uint64_t(a) + uint64_t(b));
            else return a + b;
        });
    };
    r[":Sub"] = [](Ctx & c) {
        binary_op(c, [](auto a, auto b) {
            using T = decltype(a);
            if constexpr (std::is_integral<T>::value) return T(uint64_t(a) - uint64_t(b));
            else return a - b;
        });
    };
    r[":Mul"] = [](Ctx & c) {
        binary_op(c, [](auto a, auto b) {
            using T = decltype(a);
            if constexpr (std::is_integral<T>::value) return T(uint64_t(a) * uint64_t(b));
            else return a * b;
        });
    };
    r[":Div"] = [](Ctx & c) {
        binary_op(c, [](auto a, auto b) {
            using T = decltype(a);
            if constexpr (std::is_integral<T>::value) {
                if (b == 0) fail(OMNI_ERR_RUN, "Div: integer division by zero");
                if constexpr (std::is_signed<T>::value) {
                    if (b == T(-1)) return T(0 - uint64_t(a));
                }
                return T(a / b);
            } else {
                return a / b;
            }
        });
    };
    r[":Mod"] = [](Ctx & c) {
        const bool fmod_mode = c.attr_i("fmod", 0) != 0;
        binary_op(c, [fmod_mode](auto a, auto b) {
            using T = decltype(a);
            if constexpr (std::is_integral<T>::value) {
                if (b == 0) fail(OMNI_ERR_RUN, "Mod: integer division by zero");
                if constexpr (std::is_signed<T>::value) {
                    if (b == T(-1)) return T(0);
                    T m = T(a % b);
                    // Python-style: the result takes the sign of the divisor.
                    if (!fmod_mode && m != 0 && ((m < 0) != (b < 0))) m = T(m + b);
                    return m;
                } else {
                    return T(a % b);
                }
            } else {
                T m = std::fmod(a, b);
                if (!fmod_mode && m != 0 && ((m < 0) != (b < 0))) m += b;
                return m;
            }
        });
    };
    r[":Pow"] = op_pow;
    r[":PRelu"] = op_prelu;
    r[":Max"] = [](Ctx & c) { variadic(c, [](auto a, auto b) { return a > b || a != a ? a : b; }); };
    r[":Min"] = [](Ctx & c) { variadic(c, [](auto a, auto b) { return a < b || a != a ? a : b; }); };
    r[":Sum"] = [](Ctx & c) { variadic(c, [](auto a, auto b) { return decltype(a)(a + b); }); };
    r[":Mean"] = [](Ctx & c) {
        variadic(c, [](auto a, auto b) { return decltype(a)(a + b); });
        const Tensor sum = c.out[0];
        const Tensor count = cast(from_vector<int64_t>({int64_t(c.in.size())}, {}), sum.dtype);
        c.out[0] = arithmetic(sum, count, "Mean", [](auto a, auto b) { return decltype(a)(a / b); });
    };

    r[":Equal"] = [](Ctx & c) { compare(c, [](auto a, auto b) { return a == b; }); };
    r[":Greater"] = [](Ctx & c) { compare(c, [](auto a, auto b) { return a > b; }); };
    r[":Less"] = [](Ctx & c) { compare(c, [](auto a, auto b) { return a < b; }); };
    r[":GreaterOrEqual"] = [](Ctx & c) { compare(c, [](auto a, auto b) { return a >= b; }); };
    r[":LessOrEqual"] = [](Ctx & c) { compare(c, [](auto a, auto b) { return a <= b; }); };
    r[":And"] = [](Ctx & c) { compare(c, [](auto a, auto b) { return a != 0 && b != 0; }); };
    r[":Or"] = [](Ctx & c) { compare(c, [](auto a, auto b) { return a != 0 || b != 0; }); };
    r[":Xor"] = [](Ctx & c) { compare(c, [](auto a, auto b) { return (a != 0) != (b != 0); }); };
    r[":BitwiseAnd"] = [](Ctx & c) { bitwise(c, [](auto a, auto b) { return a & b; }); };
    r[":BitwiseOr"] = [](Ctx & c) { bitwise(c, [](auto a, auto b) { return a | b; }); };
    r[":BitwiseXor"] = [](Ctx & c) { bitwise(c, [](auto a, auto b) { return a ^ b; }); };
    r[":BitShift"] = [](Ctx & c) {
        const bool left = c.attr_s("direction", "LEFT") == "LEFT";
        bitwise(c, [left](auto a, auto b) {
            using T = decltype(a);
            const bool out_of_range = (std::is_signed<T>::value && b < 0) || uint64_t(b) >= sizeof(T) * 8;
            if constexpr (std::is_signed<T>::value) {
                if (!left) return out_of_range ? T(a < 0 ? -1 : 0) : T(a >> b); // arithmetic: the sign fills
            }
            if (out_of_range) return T(0);
            return left ? T(uint64_t(a) << uint64_t(b)) : T(uint64_t(a) >> uint64_t(b));
        });
    };

    r[":Clip"] = op_clip;
    r[":Where"] = op_where;
    r[":Cast"] = op_cast;
    r[":CastLike"] = [](Ctx & c) { c.output(0, cast(c.input(0), c.input(1).dtype)); };

    r[":ReduceSum"] = [](Ctx & c) { op_reduce(c, Reduce::sum); };
    r[":ReduceMean"] = [](Ctx & c) { op_reduce(c, Reduce::mean); };
    r[":ReduceMax"] = [](Ctx & c) { op_reduce(c, Reduce::max); };
    r[":ReduceMin"] = [](Ctx & c) { op_reduce(c, Reduce::min); };
    r[":ReduceProd"] = [](Ctx & c) { op_reduce(c, Reduce::prod); };
    r[":ReduceL1"] = [](Ctx & c) { op_reduce(c, Reduce::l1); };
    r[":ReduceL2"] = [](Ctx & c) { op_reduce(c, Reduce::l2); };
    r[":ReduceLogSum"] = [](Ctx & c) { op_reduce(c, Reduce::logsum); };
    r[":ReduceLogSumExp"] = [](Ctx & c) { op_reduce(c, Reduce::logsumexp); };
    r[":ReduceSumSquare"] = [](Ctx & c) { op_reduce(c, Reduce::sumsquare); };

    r[":ArgMax"] = [](Ctx & c) { op_argmax(c, true); };
    r[":ArgMin"] = [](Ctx & c) { op_argmax(c, false); };
    r[":CumSum"] = op_cumsum;
    r[":Softmax"] = [](Ctx & c) { op_softmax(c, Soft::softmax); };
    r[":LogSoftmax"] = [](Ctx & c) { op_softmax(c, Soft::log_softmax); };
    r[":Hardmax"] = [](Ctx & c) { op_softmax(c, Soft::hardmax); };
    r[":TopK"] = op_topk;

    r[":MatMul"] = [](Ctx & c) { c.output(0, matmul(c.input(0), c.input(1), false, false)); };
    r["ms:FusedMatMul"] = [](Ctx & c) {
        Tensor y = matmul(c.input(0), c.input(1), c.attr_i("transA", 0) != 0, c.attr_i("transB", 0) != 0);
        const float alpha = c.attr_f("alpha", 1.0f);
        if (alpha != 1.0f) {
            for (int64_t i = 0; i < y.size(); i++) {
                if (y.dtype == FLOAT) y.ptr<float>()[i] *= alpha;
            }
        }
        c.output(0, std::move(y));
    };
    r[":Gemm"] = op_gemm;
    r[":Einsum"] = op_einsum;
}

} // namespace graph
} // namespace omni
