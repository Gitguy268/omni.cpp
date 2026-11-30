// Shape, indexing and generator operators. All of these work on any element type.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>

#include "exec.h"
#include "parallel.h"

namespace omni {
namespace graph {

namespace {

// Gathers elements: out[i] = data[source(i)] for every output index, with any element type.
template <typename F>
Tensor gather_by(const Tensor & data, std::vector<int64_t> shape, F source) {
    Tensor y = Tensor::make(data.dtype, std::move(shape));
    const int64_t n = y.size();
    for (int64_t i = 0; i < n; i++) copy_elements(y, i, data, source(i), 1);
    return y;
}

// Calls f(index) for every index of a shape, in row-major order.
template <typename F>
void for_each_index(const std::vector<int64_t> & shape, F f) {
    const int64_t n = element_count(shape);
    std::vector<int64_t> index(shape.size(), 0);
    for (int64_t i = 0; i < n; i++) {
        f(i, index);
        for (int d = int(shape.size()) - 1; d >= 0; d--) {
            if (++index[d] < shape[d]) break;
            index[d] = 0;
        }
    }
}

int64_t wrap_index(int64_t v, int64_t size, const char * op) {
    if (v < -size || v >= size) {
        fail(OMNI_ERR_RUN, std::string(op) + ": index " + std::to_string(v) + " is out of range");
    }
    return v < 0 ? v + size : v;
}

void op_shape(Ctx & c) {
    const Tensor & x = c.input(0);
    const int64_t rank = int64_t(x.rank());
    int64_t start = c.attr_i("start", 0), end = c.attr_i("end", rank);
    if (start < 0) start += rank;
    if (end < 0) end += rank;
    start = std::max<int64_t>(0, std::min(start, rank));
    end = std::max<int64_t>(0, std::min(end, rank));
    std::vector<int64_t> v;
    for (int64_t i = start; i < end; i++) v.push_back(x.shape[i]);
    c.output(0, from_vector<int64_t>(v, {int64_t(v.size())}));
}

void op_reshape(Ctx & c) {
    const Tensor & x = c.input(0);
    std::vector<int64_t> shape = c.has(1) ? to_vector<int64_t>(c.input(1)) : c.attr_ints("shape");
    const bool allow_zero = c.attr_i("allowzero", 0) != 0;
    int64_t known = 1, infer = -1;
    for (size_t i = 0; i < shape.size(); i++) {
        if (shape[i] == 0 && !allow_zero) {
            if (i >= x.rank()) fail(OMNI_ERR_RUN, "Reshape: cannot copy a dimension that is not there");
            shape[i] = x.shape[i];
        }
        if (shape[i] == -1) {
            if (infer >= 0) fail(OMNI_ERR_RUN, "Reshape: two dimensions to infer");
            infer = int64_t(i);
        } else if (shape[i] < 0) {
            fail(OMNI_ERR_RUN, "Reshape: negative dimension");
        } else {
            known *= shape[i];
        }
    }
    if (infer >= 0) {
        if (known == 0 || x.size() % known != 0) fail(OMNI_ERR_RUN, "Reshape: cannot infer a dimension");
        shape[size_t(infer)] = x.size() / known;
    }
    c.output(0, x.reshaped(shape));
}

void op_flatten(Ctx & c) {
    const Tensor & x = c.input(0);
    int64_t axis = c.attr_i("axis", 1);
    if (axis < 0) axis += int64_t(x.rank());
    if (axis < 0 || axis > int64_t(x.rank())) fail(OMNI_ERR_RUN, "Flatten: axis out of range");
    c.output(0, x.reshaped({product(x.shape, 0, size_t(axis)), product(x.shape, size_t(axis), x.rank())}));
}

void op_squeeze(Ctx & c) {
    const Tensor & x = c.input(0);
    const std::vector<int64_t> axes = c.ints_input_or_attr(1, "axes");
    std::vector<bool> drop(x.rank(), false);
    if (axes.empty()) {
        for (size_t i = 0; i < x.rank(); i++) drop[i] = x.shape[i] == 1;
    } else {
        for (int64_t a : axes) {
            const int64_t i = norm_axis(a, x.rank(), "Squeeze");
            if (x.shape[i] != 1) fail(OMNI_ERR_RUN, "Squeeze: dimension is not 1");
            drop[i] = true;
        }
    }
    std::vector<int64_t> shape;
    for (size_t i = 0; i < x.rank(); i++) {
        if (!drop[i]) shape.push_back(x.shape[i]);
    }
    c.output(0, x.reshaped(shape));
}

void op_unsqueeze(Ctx & c) {
    const Tensor & x = c.input(0);
    const std::vector<int64_t> axes = c.ints_input_or_attr(1, "axes");
    const size_t rank = x.rank() + axes.size();
    std::vector<bool> added(rank, false);
    for (int64_t a : axes) added[norm_axis(a, rank, "Unsqueeze")] = true;
    std::vector<int64_t> shape;
    size_t from = 0;
    for (size_t i = 0; i < rank; i++) {
        if (added[i]) {
            shape.push_back(1);
        } else {
            if (from >= x.rank()) fail(OMNI_ERR_RUN, "Unsqueeze: repeated axis");
            shape.push_back(x.shape[from++]);
        }
    }
    c.output(0, x.reshaped(shape));
}

Tensor expand_to(const Tensor & x, const std::vector<int64_t> & shape) {
    if (x.shape == shape) return x;
    const auto s = broadcast_strides(x.shape, shape);
    Tensor y = Tensor::make(x.dtype, shape);
    if (y.size() == 0) return y;
    const size_t rank = shape.size();
    std::vector<int64_t> index(rank, 0);
    int64_t from = 0;
    for (int64_t i = 0; i < y.size(); i++) {
        copy_elements(y, i, x, from, 1);
        for (int d = int(rank) - 1; d >= 0; d--) {
            index[d]++;
            from += s[d];
            if (index[d] < shape[d]) break;
            from -= s[d] * shape[d];
            index[d] = 0;
        }
    }
    return y;
}

void op_expand(Ctx & c) {
    const Tensor & x = c.input(0);
    const auto want = to_vector<int64_t>(c.input(1));
    c.output(0, expand_to(x, broadcast_shape(x.shape, want, "Expand")));
}

Tensor concat(const std::vector<const Tensor *> & parts, int64_t axis_in) {
    const Tensor & first = *parts[0];
    const int64_t axis = norm_axis(axis_in, first.rank(), "Concat");
    std::vector<int64_t> shape = first.shape;
    shape[axis] = 0;
    for (const Tensor * p : parts) {
        if (p->rank() != first.rank() || p->dtype != first.dtype) fail(OMNI_ERR_RUN, "Concat: inputs differ in rank or type");
        for (size_t d = 0; d < first.rank(); d++) {
            if (int64_t(d) != axis && p->shape[d] != first.shape[d]) fail(OMNI_ERR_RUN, "Concat: shapes do not match");
        }
        shape[axis] += p->shape[axis];
    }
    Tensor y = Tensor::make(first.dtype, shape);
    const int64_t outer = product(shape, 0, size_t(axis));
    int64_t to = 0;
    for (int64_t o = 0; o < outer; o++) {
        for (const Tensor * p : parts) {
            const int64_t block = product(p->shape, size_t(axis), p->rank());
            copy_elements(y, to, *p, o * block, block);
            to += block;
        }
    }
    return y;
}

void op_concat(Ctx & c) {
    std::vector<const Tensor *> parts;
    for (size_t i = 0; i < c.in.size(); i++) parts.push_back(&c.input(i));
    c.output(0, concat(parts, c.attr_i("axis", 0)));
}

void op_split(Ctx & c) {
    const Tensor & x = c.input(0);
    const int64_t axis = norm_axis(c.attr_i("axis", 0), x.rank(), "Split");
    const int64_t total = x.shape[axis];
    const int64_t n_out = int64_t(c.out.size());
    std::vector<int64_t> sizes = c.ints_input_or_attr(1, "split");
    if (sizes.empty()) {
        const int64_t parts = c.attr_i("num_outputs", n_out);
        if (parts <= 0) fail(OMNI_ERR_RUN, "Split: no outputs");
        // From opset 18 the last part takes what is left over.
        const int64_t each = (total + parts - 1) / parts;
        for (int64_t i = 0; i < parts; i++) sizes.push_back(std::max<int64_t>(0, std::min(each, total - i * each)));
    }
    if (int64_t(sizes.size()) != n_out || std::accumulate(sizes.begin(), sizes.end(), int64_t(0)) != total) {
        fail(OMNI_ERR_RUN, "Split: sizes do not add up to the dimension");
    }
    const int64_t outer = product(x.shape, 0, size_t(axis));
    const int64_t inner = product(x.shape, size_t(axis) + 1, x.rank());
    int64_t start = 0;
    for (int64_t p = 0; p < n_out; p++) {
        if (sizes[p] < 0) fail(OMNI_ERR_RUN, "Split: negative size");
        std::vector<int64_t> shape = x.shape;
        shape[axis] = sizes[p];
        Tensor y = Tensor::make(x.dtype, shape);
        for (int64_t o = 0; o < outer; o++) {
            copy_elements(y, o * sizes[p] * inner, x, o * total * inner + start * inner, sizes[p] * inner);
        }
        start += sizes[p];
        c.output(size_t(p), std::move(y));
    }
}

void op_slice(Ctx & c) {
    const Tensor & x = c.input(0);
    std::vector<int64_t> starts, ends, axes, steps;
    if (c.has(1)) {
        starts = to_vector<int64_t>(c.input(1));
        ends = to_vector<int64_t>(c.input(2));
        if (c.has(3)) axes = to_vector<int64_t>(c.input(3));
        if (c.has(4)) steps = to_vector<int64_t>(c.input(4));
    } else {
        starts = c.attr_ints("starts");
        ends = c.attr_ints("ends");
        axes = c.attr_ints("axes");
    }
    if (starts.size() != ends.size()) fail(OMNI_ERR_RUN, "Slice: starts and ends differ in length");
    const size_t rank = x.rank();
    std::vector<int64_t> begin(rank, 0), step(rank, 1), shape = x.shape;
    for (size_t i = 0; i < starts.size(); i++) {
        const int64_t a = norm_axis(axes.empty() ? int64_t(i) : axes.at(i), rank, "Slice");
        const int64_t st = steps.empty() ? 1 : steps.at(i);
        const int64_t dim = x.shape[a];
        if (st == 0) fail(OMNI_ERR_RUN, "Slice: step cannot be zero");
        int64_t s = starts[i], e = ends[i];
        if (s < 0) s = s < -dim * 2 ? -dim : s + dim;
        if (e < 0) e = e < -dim * 2 ? -dim - 1 : e + dim;
        if (st > 0) {
            s = std::max<int64_t>(0, std::min(s, dim));
            e = std::max<int64_t>(0, std::min(e, dim));
            shape[a] = e > s ? (e - s + st - 1) / st : 0;
        } else {
            s = std::max<int64_t>(0, std::min(s, dim - 1));
            e = std::max<int64_t>(-1, std::min(e, dim - 1));
            const int64_t back = st < -dim - 1 ? dim + 1 : -st;
            shape[a] = s > e ? (s - e + back - 1) / back : 0;
        }
        begin[a] = s;
        step[a] = std::max<int64_t>(-dim - 1, std::min<int64_t>(st, dim + 1));
    }
    const auto in_strides = strides_of(x.shape);
    Tensor y = Tensor::make(x.dtype, shape);
    // Copy whole rows when the last dimension is taken with step 1.
    const int64_t row = rank && step[rank - 1] == 1 ? shape[rank - 1] : 1;
    std::vector<int64_t> outer = shape;
    if (row > 1) outer[rank - 1] = 1;
    int64_t to = 0;
    if (y.size() > 0) {
        for_each_index(outer, [&](int64_t, const std::vector<int64_t> & idx) {
            int64_t from = 0;
            for (size_t d = 0; d < rank; d++) from += (begin[d] + idx[d] * step[d]) * in_strides[d];
            copy_elements(y, to, x, from, row);
            to += row;
        });
    }
    c.output(0, std::move(y));
}

void op_transpose(Ctx & c) {
    const Tensor & x = c.input(0);
    std::vector<int64_t> perm = c.attr_ints("perm");
    const size_t rank = x.rank();
    if (perm.empty()) {
        for (size_t i = 0; i < rank; i++) perm.push_back(int64_t(rank - 1 - i));
    }
    if (perm.size() != rank) fail(OMNI_ERR_RUN, "Transpose: perm does not match the rank");
    std::vector<bool> seen(rank, false);
    std::vector<int64_t> shape;
    for (int64_t p : perm) {
        if (p < 0 || p >= int64_t(rank) || seen[p]) fail(OMNI_ERR_RUN, "Transpose: perm is not a permutation");
        seen[p] = true;
        shape.push_back(x.shape[p]);
    }
    const auto in_strides = strides_of(x.shape);
    std::vector<int64_t> stride;
    for (int64_t p : perm) stride.push_back(in_strides[p]);
    Tensor y = Tensor::make_uninit(x.dtype, shape);
    if (y.size() == 0 || rank == 0) {
        copy_elements(y, 0, x, 0, y.size());
        c.output(0, std::move(y));
        return;
    }
    const size_t e = x.dtype == STRING ? 0 : dtype_size(x.dtype);
    const int64_t n = y.size();
    // Fast path: the last axis stays last, so whole rows move with memcpy (attention heads).
    if (e && rank >= 2 && perm[rank - 1] == int64_t(rank - 1) && shape[rank - 1] > 1) {
        const int64_t run = shape[rank - 1], rows = n / run;
        const uint8_t * src = x.raw();
        uint8_t * dst = y.raw();
        std::vector<int64_t> outer(shape.begin(), shape.end() - 1);
        std::vector<int64_t> step(stride.begin(), stride.end() - 1);
        parallel_for(rows, 64, [&](int64_t b, int64_t end) {
            std::vector<int64_t> idx(outer.size(), 0);
            int64_t rest = b, from = 0;
            for (int d = int(outer.size()) - 1; d >= 0; d--) {
                idx[d] = rest % outer[d];
                rest /= outer[d];
                from += idx[d] * step[d];
            }
            for (int64_t r = b; r < end; r++) {
                memcpy(dst + size_t(r * run) * e, src + size_t(from) * e, size_t(run) * e);
                for (int d = int(outer.size()) - 1; d >= 0; d--) {
                    idx[d]++;
                    from += step[d];
                    if (idx[d] < outer[d]) break;
                    from -= step[d] * outer[d];
                    idx[d] = 0;
                }
            }
        });
        c.output(0, std::move(y));
        return;
    }
    if (e == 4 || e == 2 || e == 8 || e == 1) {
        // Output rows in parallel, each a strided gather from the input (keys in attention).
        const int64_t run = shape[rank - 1], rows = n / run, s_last = stride[rank - 1];
        std::vector<int64_t> outer(shape.begin(), shape.end() - 1), step(stride.begin(), stride.end() - 1);
        parallel_for(rows, std::max<int64_t>(1, 4096 / std::max<int64_t>(1, run)), [&](int64_t b, int64_t end) {
            std::vector<int64_t> idx(outer.size(), 0);
            int64_t rest = b, from = 0;
            for (int d = int(outer.size()) - 1; d >= 0; d--) {
                idx[d] = rest % outer[d];
                rest /= outer[d];
                from += idx[d] * step[d];
            }
            auto gather = [&](auto * dst, const auto * src) {
                for (int64_t r = b; r < end; r++) {
                    auto * o = dst + r * run;
                    const auto * i0 = src + from;
                    for (int64_t j = 0; j < run; j++) o[j] = i0[j * s_last];
                    for (int d = int(outer.size()) - 1; d >= 0; d--) {
                        idx[d]++;
                        from += step[d];
                        if (idx[d] < outer[d]) break;
                        from -= step[d] * outer[d];
                        idx[d] = 0;
                    }
                    i0 = src + from;
                }
            };
            if (e == 4) gather(y.ptr<uint32_t>(), x.ptr<uint32_t>());
            else if (e == 2) gather(y.ptr<uint16_t>(), x.ptr<uint16_t>());
            else if (e == 8) gather(y.ptr<uint64_t>(), x.ptr<uint64_t>());
            else gather(y.ptr<uint8_t>(), x.ptr<uint8_t>());
        });
        c.output(0, std::move(y));
        return;
    }
    std::vector<int64_t> index(rank, 0);
    int64_t from = 0;
    for (int64_t i = 0; i < n; i++) {
        if (e == 4) y.ptr<uint32_t>()[i] = x.ptr<uint32_t>()[from];
        else copy_elements(y, i, x, from, 1);
        for (int d = int(rank) - 1; d >= 0; d--) {
            index[d]++;
            from += stride[d];
            if (index[d] < shape[d]) break;
            from -= stride[d] * shape[d];
            index[d] = 0;
        }
    }
    c.output(0, std::move(y));
}

void op_gather(Ctx & c) {
    const Tensor & data = c.input(0);
    const Tensor & idx = c.input(1);
    const int64_t axis = norm_axis(c.attr_i("axis", 0), data.rank(), "Gather");
    const int64_t dim = data.shape[axis];
    std::vector<int64_t> indices = to_vector<int64_t>(idx);
    for (int64_t & v : indices) v = wrap_index(v, dim, "Gather");
    std::vector<int64_t> shape(data.shape.begin(), data.shape.begin() + axis);
    shape.insert(shape.end(), idx.shape.begin(), idx.shape.end());
    shape.insert(shape.end(), data.shape.begin() + axis + 1, data.shape.end());
    const int64_t outer = product(data.shape, 0, size_t(axis));
    const int64_t inner = product(data.shape, size_t(axis) + 1, data.rank());
    Tensor y = Tensor::make(data.dtype, shape);
    int64_t to = 0;
    for (int64_t o = 0; o < outer; o++) {
        for (int64_t v : indices) {
            copy_elements(y, to, data, (o * dim + v) * inner, inner);
            to += inner;
        }
    }
    c.output(0, std::move(y));
}

void op_gather_elements(Ctx & c) {
    const Tensor & data = c.input(0);
    const Tensor & idx = c.input(1);
    if (idx.rank() != data.rank()) fail(OMNI_ERR_RUN, "GatherElements: ranks differ");
    const int64_t axis = norm_axis(c.attr_i("axis", 0), data.rank(), "GatherElements");
    for (size_t d = 0; d < data.rank(); d++) {
        if (int64_t(d) != axis && idx.shape[d] > data.shape[d]) fail(OMNI_ERR_RUN, "GatherElements: indices are too large");
    }
    const auto s = strides_of(data.shape);
    const std::vector<int64_t> indices = to_vector<int64_t>(idx);
    Tensor y = Tensor::make(data.dtype, idx.shape);
    for_each_index(idx.shape, [&](int64_t i, const std::vector<int64_t> & at_index) {
        int64_t from = 0;
        for (size_t d = 0; d < data.rank(); d++) {
            from += (int64_t(d) == axis ? wrap_index(indices[size_t(i)], data.shape[d], "GatherElements") : at_index[d]) * s[d];
        }
        copy_elements(y, i, data, from, 1);
    });
    c.output(0, std::move(y));
}

void op_gather_nd(Ctx & c) {
    const Tensor & data = c.input(0);
    const Tensor & idx = c.input(1);
    const int64_t batch = c.attr_i("batch_dims", 0);
    if (idx.rank() == 0 || batch < 0 || batch >= int64_t(data.rank()) || batch >= int64_t(idx.rank())) {
        fail(OMNI_ERR_RUN, "GatherND: bad ranks");
    }
    const int64_t k = idx.shape.back();
    if (k < 1 || batch + k > int64_t(data.rank())) fail(OMNI_ERR_RUN, "GatherND: index tuples are too long");
    std::vector<int64_t> shape(idx.shape.begin(), idx.shape.end() - 1);
    shape.insert(shape.end(), data.shape.begin() + batch + k, data.shape.end());
    const auto s = strides_of(data.shape);
    const std::vector<int64_t> indices = to_vector<int64_t>(idx);
    const int64_t tuples = element_count(std::vector<int64_t>(idx.shape.begin(), idx.shape.end() - 1));
    const int64_t batches = product(data.shape, 0, size_t(batch));
    const int64_t per_batch = batches ? tuples / batches : 0;
    const int64_t block = product(data.shape, size_t(batch + k), data.rank());
    const int64_t batch_stride = product(data.shape, size_t(batch), data.rank());
    Tensor y = Tensor::make(data.dtype, shape);
    for (int64_t t = 0; t < tuples; t++) {
        int64_t from = per_batch ? (t / per_batch) * batch_stride : 0;
        for (int64_t j = 0; j < k; j++) {
            from += wrap_index(indices[size_t(t * k + j)], data.shape[batch + j], "GatherND") * s[batch + j];
        }
        copy_elements(y, t * block, data, from, block);
    }
    c.output(0, std::move(y));
}

// Combines an update into a numeric element.
void reduce_into(Tensor & y, int64_t to, const Tensor & u, int64_t from, const std::string & how) {
    if (how == "none" || y.dtype == STRING) {
        copy_elements(y, to, u, from, 1);
        return;
    }
    with_type(y.dtype, [&](auto tag) {
        using T = decltype(tag);
        using C = compute_t<T>;
        const C a = static_cast<C>(y.ptr<T>()[to]);
        const C b = static_cast<C>(u.ptr<T>()[from]);
        C v = b;
        if (how == "add") v = C(a + b);
        else if (how == "mul") v = C(a * b);
        else if (how == "max") v = std::max(a, b);
        else if (how == "min") v = std::min(a, b);
        y.ptr<T>()[to] = convert<T>(v);
    });
}

Tensor clone(const Tensor & x) {
    Tensor y = Tensor::make(x.dtype, x.shape);
    copy_elements(y, 0, x, 0, x.size());
    return y;
}

void op_scatter_elements(Ctx & c) {
    const Tensor & data = c.input(0);
    const Tensor & idx = c.input(1);
    const Tensor & upd = c.input(2);
    if (idx.rank() != data.rank() || upd.shape != idx.shape || upd.dtype != data.dtype) {
        fail(OMNI_ERR_RUN, "ScatterElements: inputs do not match");
    }
    const int64_t axis = norm_axis(c.attr_i("axis", 0), data.rank(), "ScatterElements");
    const std::string how = c.attr_s("reduction", "none");
    for (size_t d = 0; d < data.rank(); d++) {
        if (int64_t(d) != axis && idx.shape[d] > data.shape[d]) fail(OMNI_ERR_RUN, "ScatterElements: indices are too large");
    }
    const auto s = strides_of(data.shape);
    const std::vector<int64_t> indices = to_vector<int64_t>(idx);
    Tensor y = clone(data);
    for_each_index(idx.shape, [&](int64_t i, const std::vector<int64_t> & at_index) {
        int64_t to = 0;
        for (size_t d = 0; d < data.rank(); d++) {
            to += (int64_t(d) == axis ? wrap_index(indices[size_t(i)], data.shape[d], "ScatterElements") : at_index[d]) * s[d];
        }
        reduce_into(y, to, upd, i, how);
    });
    c.output(0, std::move(y));
}

void op_scatter_nd(Ctx & c) {
    const Tensor & data = c.input(0);
    const Tensor & idx = c.input(1);
    const Tensor & upd = c.input(2);
    if (idx.rank() == 0) fail(OMNI_ERR_RUN, "ScatterND: bad indices");
    const int64_t k = idx.shape.back();
    if (k < 1 || k > int64_t(data.rank()) || upd.dtype != data.dtype) fail(OMNI_ERR_RUN, "ScatterND: inputs do not match");
    const std::string how = c.attr_s("reduction", "none");
    const auto s = strides_of(data.shape);
    const std::vector<int64_t> indices = to_vector<int64_t>(idx);
    const int64_t tuples = int64_t(indices.size()) / k;
    const int64_t block = product(data.shape, size_t(k), data.rank());
    if (upd.size() != tuples * block) fail(OMNI_ERR_RUN, "ScatterND: updates have the wrong size");
    Tensor y = clone(data);
    for (int64_t t = 0; t < tuples; t++) {
        int64_t to = 0;
        for (int64_t j = 0; j < k; j++) to += wrap_index(indices[size_t(t * k + j)], data.shape[j], "ScatterND") * s[j];
        for (int64_t b = 0; b < block; b++) reduce_into(y, to + b, upd, t * block + b, how);
    }
    c.output(0, std::move(y));
}

void op_tile(Ctx & c) {
    const Tensor & x = c.input(0);
    const auto reps = to_vector<int64_t>(c.input(1));
    if (reps.size() != x.rank()) fail(OMNI_ERR_RUN, "Tile: repeats do not match the rank");
    std::vector<int64_t> shape;
    for (size_t d = 0; d < x.rank(); d++) {
        if (reps[d] < 0) fail(OMNI_ERR_RUN, "Tile: negative repeat");
        shape.push_back(x.shape[d] * reps[d]);
    }
    const auto s = strides_of(x.shape);
    Tensor y = Tensor::make(x.dtype, shape);
    for_each_index(shape, [&](int64_t i, const std::vector<int64_t> & idx) {
        int64_t from = 0;
        for (size_t d = 0; d < idx.size(); d++) from += (idx[d] % x.shape[d]) * s[d];
        copy_elements(y, i, x, from, 1);
    });
    c.output(0, std::move(y));
}

void op_pad(Ctx & c) {
    const Tensor & x = c.input(0);
    const size_t rank = x.rank();
    std::vector<int64_t> pads = c.ints_input_or_attr(1, "pads");
    const std::string mode = c.attr_s("mode", "constant");
    std::vector<int64_t> axes;
    if (c.has(3)) axes = to_vector<int64_t>(c.input(3));
    else for (size_t i = 0; i < rank; i++) axes.push_back(int64_t(i));
    if (pads.size() != axes.size() * 2) fail(OMNI_ERR_RUN, "Pad: pads do not match the axes");
    std::vector<int64_t> before(rank, 0), after(rank, 0), shape = x.shape;
    for (size_t i = 0; i < axes.size(); i++) {
        const int64_t a = norm_axis(axes[i], rank, "Pad");
        before[a] = pads[i];
        after[a] = pads[i + axes.size()];
        shape[a] += before[a] + after[a];
        if (shape[a] < 0) shape[a] = 0;
    }
    Tensor fill = Tensor::make(x.dtype, {});
    if (x.dtype != STRING) {
        if (c.has(2)) fill = cast(c.input(2), x.dtype);
        else if (const Attr * a = c.attr("value")) fill = from_vector<float>({a->f}, {}, x.dtype);
    }
    const auto s = strides_of(x.shape);
    Tensor y = Tensor::make(x.dtype, shape);
    for_each_index(shape, [&](int64_t i, const std::vector<int64_t> & idx) {
        int64_t from = 0;
        bool outside = false;
        for (size_t d = 0; d < rank; d++) {
            int64_t p = idx[d] - before[d];
            const int64_t n = x.shape[d];
            if (p < 0 || p >= n) {
                if (mode == "constant" || n == 0) {
                    outside = true;
                    break;
                }
                if (mode == "edge") {
                    p = p < 0 ? 0 : n - 1;
                } else if (mode == "wrap") {
                    p = ((p % n) + n) % n;
                } else { // reflect
                    if (n == 1) {
                        p = 0;
                    } else {
                        const int64_t period = 2 * (n - 1);
                        p = ((p % period) + period) % period;
                        if (p >= n) p = period - p;
                    }
                }
            }
            from += p * s[d];
        }
        if (outside) copy_elements(y, i, fill, 0, 1);
        else copy_elements(y, i, x, from, 1);
    });
    c.output(0, std::move(y));
}

void op_range(Ctx & c) {
    const Tensor & start = c.input(0);
    const double s = at<double>(start, 0), limit = at<double>(c.input(1), 0), delta = at<double>(c.input(2), 0);
    if (delta == 0) fail(OMNI_ERR_RUN, "Range: delta is zero");
    const int64_t n = std::max<int64_t>(0, int64_t(std::ceil((limit - s) / delta)));
    Tensor y = Tensor::make(start.dtype, {n});
    with_type(start.dtype, [&](auto tag) {
        using T = decltype(tag);
        using C = compute_t<T>;
        const C a = static_cast<C>(start.ptr<T>()[0]);
        const C d = static_cast<C>(c.input(2).ptr<T>()[0]);
        for (int64_t i = 0; i < n; i++) y.ptr<T>()[i] = convert<T>(C(a + C(i) * d));
    });
    c.output(0, std::move(y));
}

void op_constant(Ctx & c) {
    if (const Attr * a = c.attr("value")) {
        c.output(0, a->t);
    } else if (const Attr * a = c.attr("value_float")) {
        c.output(0, from_vector<float>({a->f}, {}));
    } else if (const Attr * a = c.attr("value_int")) {
        c.output(0, from_vector<int64_t>({a->i}, {}));
    } else if (const Attr * a = c.attr("value_floats")) {
        c.output(0, from_vector<float>(a->floats, {int64_t(a->floats.size())}));
    } else if (const Attr * a = c.attr("value_ints")) {
        c.output(0, from_vector<int64_t>(a->ints, {int64_t(a->ints.size())}));
    } else if (const Attr * a = c.attr("value_string")) {
        Tensor t = Tensor::make(STRING, {});
        (*t.strs)[0] = a->s;
        c.output(0, std::move(t));
    } else if (const Attr * a = c.attr("value_strings")) {
        Tensor t = Tensor::make(STRING, {int64_t(a->strings.size())});
        *t.strs = a->strings;
        c.output(0, std::move(t));
    } else {
        fail(OMNI_ERR_UNSUPPORTED, "Constant: sparse values are not supported");
    }
}

void op_constant_of_shape(Ctx & c) {
    const auto shape = to_vector<int64_t>(c.input(0));
    const Attr * a = c.attr("value");
    const Tensor value = a ? a->t : from_vector<float>({0.0f}, {1});
    if (value.size() != 1) fail(OMNI_ERR_FORMAT, "ConstantOfShape: value must hold one element");
    Tensor y = Tensor::make(value.dtype, shape);
    for (int64_t i = 0; i < y.size(); i++) copy_elements(y, i, value, 0, 1);
    c.output(0, std::move(y));
}

void op_eye_like(Ctx & c) {
    const Tensor & x = c.input(0);
    if (x.rank() != 2) fail(OMNI_ERR_RUN, "EyeLike needs a matrix");
    const int dtype = int(c.attr_i("dtype", x.dtype));
    const int64_t k = c.attr_i("k", 0);
    std::vector<int64_t> v(size_t(x.size()), 0);
    for (int64_t r = 0; r < x.shape[0]; r++) {
        if (r + k >= 0 && r + k < x.shape[1]) v[size_t(r * x.shape[1] + r + k)] = 1;
    }
    c.output(0, from_vector<int64_t>(v, x.shape, dtype));
}

void op_trilu(Ctx & c) {
    const Tensor & x = c.input(0);
    if (x.rank() < 2) fail(OMNI_ERR_RUN, "Trilu needs at least two dimensions");
    const int64_t k = c.has(1) ? at<int64_t>(c.input(1), 0) : 0;
    const bool upper = c.attr_i("upper", 1) != 0;
    const int64_t rows = x.shape[x.rank() - 2], cols = x.shape.back();
    Tensor zero = Tensor::make(x.dtype, {});
    Tensor y = Tensor::make(x.dtype, x.shape);
    for (int64_t i = 0; i < y.size(); i++) {
        const int64_t col = i % cols, row = (i / cols) % rows;
        const bool keep = upper ? col - row >= k : col - row <= k;
        if (keep) copy_elements(y, i, x, i, 1);
        else copy_elements(y, i, zero, 0, 1);
    }
    c.output(0, std::move(y));
}

void op_nonzero(Ctx & c) {
    const Tensor & x = c.input(0);
    std::vector<std::vector<int64_t>> found(x.rank());
    std::vector<double> v;
    if (x.dtype != STRING) v = to_vector<double>(x);
    int64_t count = 0;
    for_each_index(x.shape, [&](int64_t i, const std::vector<int64_t> & idx) {
        const bool set = x.dtype == STRING ? !(*x.strs)[size_t(i)].empty() : v[size_t(i)] != 0;
        if (set) {
            for (size_t d = 0; d < idx.size(); d++) found[d].push_back(idx[d]);
            count++;
        }
    });
    std::vector<int64_t> out;
    for (const auto & f : found) out.insert(out.end(), f.begin(), f.end());
    c.output(0, from_vector<int64_t>(out, {int64_t(x.rank()), count}));
}

void op_one_hot(Ctx & c) {
    const Tensor & idx = c.input(0);
    const int64_t depth = int64_t(at<double>(c.input(1), 0));
    const Tensor & values = c.input(2);
    if (depth < 0 || values.size() != 2) fail(OMNI_ERR_RUN, "OneHot: bad depth or values");
    const int64_t axis = norm_axis(c.attr_i("axis", -1), idx.rank(), "OneHot", 1);
    std::vector<int64_t> shape = idx.shape;
    shape.insert(shape.begin() + axis, depth);
    const auto indices = to_vector<double>(idx);
    const int64_t outer = product(idx.shape, 0, size_t(axis));
    const int64_t inner = product(idx.shape, size_t(axis), idx.rank());
    Tensor y = Tensor::make(values.dtype, shape);
    for (int64_t o = 0; o < outer; o++) {
        for (int64_t d = 0; d < depth; d++) {
            for (int64_t i = 0; i < inner; i++) {
                int64_t v = int64_t(indices[size_t(o * inner + i)]);
                if (v < 0) v += depth;
                copy_elements(y, (o * depth + d) * inner + i, values, v == d ? 1 : 0, 1);
            }
        }
    }
    c.output(0, std::move(y));
}

void op_depth_space(Ctx & c, bool to_space) {
    const Tensor & x = c.input(0);
    const int64_t b = c.attr_i("blocksize", 1);
    if (x.rank() != 4 || b < 1) fail(OMNI_ERR_RUN, c.node.op + ": needs a 4D input and a block size");
    const int64_t N = x.shape[0], C = x.shape[1], H = x.shape[2], W = x.shape[3];
    const bool crd = c.attr_s("mode", "DCR") == "CRD";
    std::vector<int64_t> shape;
    if (to_space) {
        if (C % (b * b)) fail(OMNI_ERR_RUN, "DepthToSpace: channels are not divisible");
        shape = {N, C / (b * b), H * b, W * b};
    } else {
        if (H % b || W % b) fail(OMNI_ERR_RUN, "SpaceToDepth: size is not divisible");
        shape = {N, C * b * b, H / b, W / b};
    }
    Tensor y = Tensor::make(x.dtype, shape);
    // Walk the larger-spatial layout and map each element to the deeper one.
    const Tensor & big = to_space ? y : x;
    const int64_t bc = big.shape[1], bh = big.shape[2], bw = big.shape[3];
    const int64_t dc = bc * b * b, dh = bh / b, dw = bw / b;
    for (int64_t n = 0; n < N; n++) {
        for (int64_t ch = 0; ch < bc; ch++) {
            for (int64_t h = 0; h < bh; h++) {
                for (int64_t w = 0; w < bw; w++) {
                    const int64_t oh = h % b, ow = w % b;
                    const int64_t deep_c = crd ? ch * b * b + oh * b + ow : (oh * b + ow) * bc + ch;
                    const int64_t deep = ((n * dc + deep_c) * dh + h / b) * dw + w / b;
                    const int64_t wide = ((n * bc + ch) * bh + h) * bw + w;
                    if (to_space) copy_elements(y, wide, x, deep, 1);
                    else copy_elements(y, deep, x, wide, 1);
                }
            }
        }
    }
    c.output(0, std::move(y));
}

void op_reverse_sequence(Ctx & c) {
    const Tensor & x = c.input(0);
    const auto lens = to_vector<int64_t>(c.input(1));
    const int64_t batch = c.attr_i("batch_axis", 1), time = c.attr_i("time_axis", 0);
    if (x.rank() < 2 || batch == time || batch < 0 || time < 0 || batch > 1 || time > 1) {
        fail(OMNI_ERR_RUN, "ReverseSequence: bad axes");
    }
    if (int64_t(lens.size()) != x.shape[batch]) fail(OMNI_ERR_RUN, "ReverseSequence: wrong number of lengths");
    const auto s = strides_of(x.shape);
    Tensor y = Tensor::make(x.dtype, x.shape);
    for_each_index(x.shape, [&](int64_t i, const std::vector<int64_t> & idx) {
        const int64_t len = lens[size_t(idx[batch])];
        int64_t from = i;
        if (len < 0 || len > x.shape[time]) fail(OMNI_ERR_RUN, "ReverseSequence: length is out of range");
        if (idx[time] < len) from += (len - 1 - 2 * idx[time]) * s[time];
        copy_elements(y, i, x, from, 1);
    });
    c.output(0, std::move(y));
}

void op_compress(Ctx & c) {
    const Tensor & x = c.input(0);
    const auto cond = to_vector<double>(c.input(1));
    const Attr * a = c.attr("axis");
    const Tensor data = a ? x : x.reshaped({x.size()});
    const int64_t axis = a ? norm_axis(a->i, x.rank(), "Compress") : 0;
    std::vector<int64_t> picked;
    for (size_t i = 0; i < cond.size(); i++) {
        if (cond[i] != 0) {
            if (int64_t(i) >= data.shape[axis]) fail(OMNI_ERR_RUN, "Compress: condition is too long");
            picked.push_back(int64_t(i));
        }
    }
    std::vector<int64_t> shape = data.shape;
    shape[axis] = int64_t(picked.size());
    const int64_t outer = product(data.shape, 0, size_t(axis));
    const int64_t inner = product(data.shape, size_t(axis) + 1, data.rank());
    Tensor y = Tensor::make(data.dtype, shape);
    int64_t to = 0;
    for (int64_t o = 0; o < outer; o++) {
        for (int64_t p : picked) {
            copy_elements(y, to, data, (o * data.shape[axis] + p) * inner, inner);
            to += inner;
        }
    }
    c.output(0, std::move(y));
}

void op_unique(Ctx & c) {
    const Tensor & x = c.input(0);
    const Attr * axis_attr = c.attr("axis");
    const bool sorted = c.attr_i("sorted", 1) != 0;
    int64_t count, inner;
    std::vector<int64_t> shape;
    Tensor data = x;
    int64_t axis = 0;
    if (axis_attr) {
        axis = norm_axis(axis_attr->i, x.rank(), "Unique");
        if (axis != 0) fail(OMNI_ERR_UNSUPPORTED, "Unique: only axis 0 is supported");
        count = x.shape[0];
        inner = product(x.shape, 1, x.rank());
        shape = x.shape;
    } else {
        count = x.size();
        inner = 1;
        shape = {0};
    }
    std::vector<double> numbers;
    if (x.dtype != STRING) numbers = to_vector<double>(x);
    auto less = [&](int64_t a, int64_t b) {
        for (int64_t k = 0; k < inner; k++) {
            if (x.dtype == STRING) {
                const std::string & u = (*x.strs)[size_t(a * inner + k)];
                const std::string & v = (*x.strs)[size_t(b * inner + k)];
                if (u != v) return u < v;
            } else {
                const double u = numbers[size_t(a * inner + k)], v = numbers[size_t(b * inner + k)];
                if (u != v) return u < v;
            }
        }
        return false;
    };
    std::vector<int64_t> order(static_cast<size_t>(count));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), less);
    std::vector<int64_t> first, counts, group_of(static_cast<size_t>(count), 0);
    for (size_t i = 0; i < order.size(); i++) {
        if (i == 0 || less(order[i - 1], order[i])) {
            first.push_back(order[i]);
            counts.push_back(0);
        }
        counts.back()++;
        group_of[size_t(order[i])] = int64_t(first.size()) - 1;
    }
    std::vector<int64_t> groups(first.size());
    std::iota(groups.begin(), groups.end(), 0);
    if (!sorted) std::sort(groups.begin(), groups.end(), [&](int64_t a, int64_t b) { return first[a] < first[b]; });
    std::vector<int64_t> position(first.size());
    for (size_t i = 0; i < groups.size(); i++) position[size_t(groups[i])] = int64_t(i);
    shape[0] = int64_t(groups.size());
    Tensor y = Tensor::make(x.dtype, shape);
    std::vector<int64_t> out_first, out_counts, inverse;
    for (size_t i = 0; i < groups.size(); i++) {
        const int64_t g = groups[i];
        copy_elements(y, int64_t(i) * inner, x, first[size_t(g)] * inner, inner);
        out_first.push_back(first[size_t(g)]);
        out_counts.push_back(counts[size_t(g)]);
    }
    for (int64_t i = 0; i < count; i++) inverse.push_back(position[size_t(group_of[size_t(i)])]);
    const int64_t n = int64_t(groups.size());
    c.output(0, std::move(y));
    c.output(1, from_vector<int64_t>(out_first, {n}));
    c.output(2, from_vector<int64_t>(inverse, {count}));
    c.output(3, from_vector<int64_t>(out_counts, {n}));
}

} // namespace

// Used by other operator files.
Tensor concat_tensors(const std::vector<const Tensor *> & parts, int64_t axis) {
    return concat(parts, axis);
}

void register_shape_ops(Registry & r) {
    r[":Shape"] = op_shape;
    r[":Size"] = [](Ctx & c) { c.output(0, from_vector<int64_t>({c.input(0).size()}, {})); };
    r[":Identity"] = [](Ctx & c) { c.output(0, c.input(0)); };
    r[":Reshape"] = op_reshape;
    r[":Flatten"] = op_flatten;
    r[":Squeeze"] = op_squeeze;
    r[":Unsqueeze"] = op_unsqueeze;
    r[":Expand"] = op_expand;
    r[":Concat"] = op_concat;
    r[":Split"] = op_split;
    r[":Slice"] = op_slice;
    r[":Transpose"] = op_transpose;
    r[":Gather"] = op_gather;
    r[":GatherElements"] = op_gather_elements;
    r[":GatherND"] = op_gather_nd;
    r[":ScatterElements"] = op_scatter_elements;
    r[":Scatter"] = op_scatter_elements;
    r[":ScatterND"] = op_scatter_nd;
    r[":Tile"] = op_tile;
    r[":Pad"] = op_pad;
    r[":Range"] = op_range;
    r[":Constant"] = op_constant;
    r[":ConstantOfShape"] = op_constant_of_shape;
    r[":EyeLike"] = op_eye_like;
    r[":Trilu"] = op_trilu;
    r[":NonZero"] = op_nonzero;
    r[":OneHot"] = op_one_hot;
    r[":DepthToSpace"] = [](Ctx & c) { op_depth_space(c, true); };
    r[":SpaceToDepth"] = [](Ctx & c) { op_depth_space(c, false); };
    r[":ReverseSequence"] = op_reverse_sequence;
    r[":Compress"] = op_compress;
    r[":Unique"] = op_unique;
}

} // namespace graph
} // namespace omni
