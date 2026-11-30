// Runs an ONNX graph node by node.
// SPDX-License-Identifier: MIT
#pragma once

#include <functional>
#include <memory>
#include <set>
#include <unordered_map>

#include "onnx.h"

namespace omni {
namespace graph {

class Executor;
struct Scope;

// Everything a kernel sees about one node.
struct Ctx {
    const Node &                node;
    Executor &                  ex;
    Scope &                     scope;
    int                         opset; // of the node's domain
    int                         depth;
    std::vector<const Tensor *> in;    // nullptr for an omitted optional input
    std::vector<Tensor>         out;   // sized to node.out

    bool has(size_t i) const { return i < in.size() && in[i]; }
    const Tensor & input(size_t i) const {
        if (!has(i)) {
            fail(OMNI_ERR_FORMAT, node.op + ": input " + std::to_string(i) + " is missing");
        }
        return *in[i];
    }
    void output(size_t i, Tensor t) {
        if (i < out.size()) {
            out[i] = std::move(t);
        }
    }
    const Attr * attr(const char * name) const {
        auto it = node.attrs.find(name);
        return it == node.attrs.end() ? nullptr : &it->second;
    }
    int64_t attr_i(const char * name, int64_t def) const {
        const Attr * a = attr(name);
        return a ? a->i : def;
    }
    float attr_f(const char * name, float def) const {
        const Attr * a = attr(name);
        return a ? a->f : def;
    }
    std::string attr_s(const char * name, const char * def) const {
        const Attr * a = attr(name);
        return a ? a->s : def;
    }
    std::vector<int64_t> attr_ints(const char * name, std::vector<int64_t> def = {}) const {
        const Attr * a = attr(name);
        return a ? a->ints : def;
    }
    std::vector<float> attr_floats(const char * name) const {
        const Attr * a = attr(name);
        return a ? a->floats : std::vector<float>();
    }
    // Integers given either as an input (newer opsets) or as an attribute (older ones).
    std::vector<int64_t> ints_input_or_attr(size_t input_index, const char * name, std::vector<int64_t> def = {}) const {
        if (has(input_index)) {
            return to_vector<int64_t>(*in[input_index]);
        }
        return attr_ints(name, def);
    }
};

// Data a kernel derives from a constant input (an initializer), such as converted or packed
// weights, kept for as long as that tensor lives instead of being rebuilt on every run.
// Returns null when input i is not an initializer of the model.
std::shared_ptr<void> constant_cache(const Ctx & c, size_t i, const char * tag,
                                     const std::function<std::shared_ptr<void>()> & make);

using Kernel = std::function<void(Ctx &)>;
using Registry = std::unordered_map<std::string, Kernel>; // "domain:op"

const Registry & kernels();
void register_math_ops(Registry & r);
void register_shape_ops(Registry & r);
void register_nn_ops(Registry & r);
void register_ml_ops(Registry & r);
void register_seq_ops(Registry & r);

std::string kernel_key(const std::string & domain, const std::string & op);

struct Scope {
    const Scope *                           parent = nullptr;
    const Graph *                           graph  = nullptr;
    std::unordered_map<std::string, Tensor> values;

    const Tensor * find(const std::string & name) const;
};

class Executor {
public:
    explicit Executor(const Model & model);

    // Operators the graph uses that omni has no kernel for, as "domain:op".
    std::vector<std::string> missing() const;

    // feeds maps graph input names to tensors. Returns the graph outputs in order.
    std::vector<Tensor> run(const std::map<std::string, Tensor> & feeds);

    // Runs a subgraph; inputs are bound to the graph's inputs in order.
    std::vector<Tensor> run_graph(const Graph & graph, const Scope * parent, std::vector<Tensor> inputs, int depth);

    void set_cancel_check(std::function<void()> check) { check_ = std::move(check); }
    const Model & model() const { return model_; }

private:
    // For each node, the names that are not needed after it.
    const std::vector<std::vector<std::string>> & releases(const Graph & graph);

    const Model &                                                          model_;
    std::unordered_map<const Graph *, std::vector<std::vector<std::string>>> releases_;
    std::function<void()>                                                  check_;
    std::map<std::string, double>                                          profile_; // ms per operator type
};

// Normalizes a possibly negative axis.
inline int64_t norm_axis(int64_t axis, size_t rank, const char * op, int64_t extra = 0) {
    const int64_t r = int64_t(rank) + extra;
    if (axis < -r || axis >= r) {
        fail(OMNI_ERR_RUN, std::string(op) + ": axis " + std::to_string(axis) + " is out of range for rank " +
                               std::to_string(rank));
    }
    return axis < 0 ? axis + r : axis;
}

// Row-major strides.
inline std::vector<int64_t> strides_of(const std::vector<int64_t> & shape) {
    std::vector<int64_t> s(shape.size(), 1);
    for (int i = int(shape.size()) - 2; i >= 0; i--) {
        s[i] = s[i + 1] * shape[i + 1];
    }
    return s;
}

inline int64_t product(const std::vector<int64_t> & v, size_t begin, size_t end) {
    int64_t n = 1;
    for (size_t i = begin; i < end && i < v.size(); i++) {
        n *= v[i];
    }
    return n;
}

// Copies count elements of any type, including strings.
inline void copy_elements(Tensor & dst, int64_t dst_at, const Tensor & src, int64_t src_at, int64_t count) {
    if (count <= 0) {
        return;
    }
    if (src.dtype == STRING) {
        for (int64_t i = 0; i < count; i++) {
            (*dst.strs)[size_t(dst_at + i)] = (*src.strs)[size_t(src_at + i)];
        }
    } else {
        const size_t e = dtype_size(src.dtype);
        memcpy(dst.raw() + size_t(dst_at) * e, src.raw() + size_t(src_at) * e, size_t(count) * e);
    }
}

// Shared helpers from the operator files.
Tensor matmul_tensors(const Tensor & a, const Tensor & b, bool trans_a, bool trans_b);
Tensor concat_tensors(const std::vector<const Tensor *> & parts, int64_t axis);

std::vector<int64_t> broadcast_shape(const std::vector<int64_t> & a, const std::vector<int64_t> & b, const char * op);

// Strides for reading a tensor of shape `in` as if it had shape `out` (0 where it is broadcast).
std::vector<int64_t> broadcast_strides(const std::vector<int64_t> & in, const std::vector<int64_t> & out);

} // namespace graph
} // namespace omni
