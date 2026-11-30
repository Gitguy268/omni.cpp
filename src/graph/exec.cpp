// SPDX-License-Identifier: MIT
#include <mutex>
#include <map>
#include "exec.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace omni {
namespace graph {

std::string kernel_key(const std::string & domain, const std::string & op) {
    if (domain.empty()) return ":" + op;
    if (domain == "ai.onnx.ml") return "ml:" + op;
    if (domain == "com.microsoft") return "ms:" + op;
    return domain + ":" + op;
}

std::vector<int64_t> broadcast_shape(const std::vector<int64_t> & a, const std::vector<int64_t> & b, const char * op) {
    const size_t rank = std::max(a.size(), b.size());
    std::vector<int64_t> out(rank);
    for (size_t i = 0; i < rank; i++) {
        const int64_t x = i + a.size() >= rank ? a[i + a.size() - rank] : 1;
        const int64_t y = i + b.size() >= rank ? b[i + b.size() - rank] : 1;
        if (x != y && x != 1 && y != 1) {
            fail(OMNI_ERR_RUN, std::string(op) + ": shapes do not broadcast (" + std::to_string(x) + " and " +
                                   std::to_string(y) + ")");
        }
        out[i] = x == 1 ? y : x;
    }
    return out;
}

std::vector<int64_t> broadcast_strides(const std::vector<int64_t> & in, const std::vector<int64_t> & out) {
    if (in.size() > out.size()) {
        fail(OMNI_ERR_RUN, "cannot broadcast to a lower rank");
    }
    const auto s = strides_of(in);
    std::vector<int64_t> r(out.size(), 0);
    const size_t off = out.size() - in.size();
    for (size_t i = 0; i < in.size(); i++) {
        if (in[i] != 1) {
            if (in[i] != out[i + off]) {
                fail(OMNI_ERR_RUN, "shapes do not broadcast");
            }
            r[i + off] = s[i];
        }
    }
    return r;
}

const Tensor * Scope::find(const std::string & name) const {
    for (const Scope * s = this; s; s = s->parent) {
        auto it = s->values.find(name);
        if (it != s->values.end()) {
            return &it->second;
        }
        if (s->graph) {
            auto init = s->graph->init.find(name);
            if (init != s->graph->init.end()) {
                return &init->second;
            }
        }
    }
    return nullptr;
}

static void run_if(Ctx & c) {
    const Attr * then_g = c.attr("then_branch");
    const Attr * else_g = c.attr("else_branch");
    if (!then_g || !else_g || !then_g->g || !else_g->g || c.input(0).size() != 1) {
        fail(OMNI_ERR_FORMAT, "If: needs a scalar condition and two branches");
    }
    const bool cond = at<uint8_t>(c.input(0), 0) != 0;
    auto out = c.ex.run_graph(cond ? *then_g->g : *else_g->g, &c.scope, {}, c.depth + 1);
    for (size_t i = 0; i < out.size(); i++) c.output(i, std::move(out[i]));
}

static Tensor stack(const std::vector<Tensor> & parts, int dtype_if_empty) {
    if (parts.empty()) {
        return Tensor::make(dtype_if_empty, {0});
    }
    std::vector<int64_t> shape = parts[0].shape;
    shape.insert(shape.begin(), int64_t(parts.size()));
    Tensor out = Tensor::make(parts[0].dtype, shape);
    const int64_t n = parts[0].size();
    for (size_t i = 0; i < parts.size(); i++) {
        if (parts[i].shape != parts[0].shape || parts[i].dtype != parts[0].dtype) {
            fail(OMNI_ERR_RUN, "scan outputs change shape between iterations");
        }
        copy_elements(out, int64_t(i) * n, parts[i], 0, n);
    }
    return out;
}

static void run_loop(Ctx & c) {
    const Attr * body = c.attr("body");
    if (!body || !body->g) {
        fail(OMNI_ERR_FORMAT, "Loop: no body");
    }
    const Graph & g = *body->g;
    const int64_t trips = c.has(0) ? at<int64_t>(c.input(0), 0) : INT64_MAX;
    bool keep = c.has(1) ? at<uint8_t>(c.input(1), 0) != 0 : true;
    std::vector<Tensor> carried;
    for (size_t i = 2; i < c.in.size(); i++) carried.push_back(c.input(i));
    if (g.inputs.size() != carried.size() + 2 || g.outputs.size() < carried.size() + 1) {
        fail(OMNI_ERR_FORMAT, "Loop: the body does not match the loop variables");
    }
    const size_t n_scan = g.outputs.size() - 1 - carried.size();
    std::vector<std::vector<Tensor>> scans(n_scan);
    for (int64_t i = 0; i < trips && keep; i++) {
        if (i > 1000000) fail(OMNI_ERR_RUN, "Loop: more than a million iterations");
        std::vector<Tensor> in;
        in.push_back(from_vector<int64_t>({i}, {}));
        in.push_back(from_vector<uint8_t>({uint8_t(1)}, {}, BOOL));
        in.insert(in.end(), carried.begin(), carried.end());
        auto out = c.ex.run_graph(g, &c.scope, std::move(in), c.depth + 1);
        keep = at<uint8_t>(out[0], 0) != 0;
        for (size_t k = 0; k < carried.size(); k++) carried[k] = out[1 + k];
        for (size_t k = 0; k < n_scan; k++) scans[k].push_back(out[1 + carried.size() + k]);
    }
    for (size_t k = 0; k < carried.size(); k++) c.output(k, carried[k]);
    for (size_t k = 0; k < n_scan; k++) {
        const int dtype = g.outputs[1 + carried.size() + k].dtype;
        c.output(carried.size() + k, stack(scans[k], dtype ? dtype : FLOAT));
    }
}

const Registry & kernels() {
    static const Registry registry = [] {
        Registry r;
        register_math_ops(r);
        register_shape_ops(r);
        register_nn_ops(r);
        register_ml_ops(r);
        register_seq_ops(r);
        r[":If"]   = run_if;
        r[":Loop"] = run_loop;
        return r;
    }();
    return registry;
}

Executor::Executor(const Model & model) : model_(model) {}

static void find_missing(const Graph & g, std::set<std::string> & out, int depth) {
    if (depth > 32) return;
    for (const Node & n : g.nodes) {
        const std::string key = kernel_key(n.domain, n.op);
        if (!kernels().count(key)) {
            out.insert(n.domain.empty() ? n.op : n.domain + ":" + n.op);
        }
        for (const auto & a : n.attrs) {
            if (a.second.g) find_missing(*a.second.g, out, depth + 1);
        }
    }
}

std::vector<std::string> Executor::missing() const {
    std::set<std::string> out;
    find_missing(model_.graph, out, 0);
    return std::vector<std::string>(out.begin(), out.end());
}

static void used_names(const Node & n, std::set<std::string> & out, int depth) {
    for (const auto & name : n.in) {
        if (!name.empty()) out.insert(name);
    }
    if (depth > 32) return;
    for (const auto & a : n.attrs) {
        if (a.second.g) {
            for (const Node & inner : a.second.g->nodes) used_names(inner, out, depth + 1);
            for (const auto & o : a.second.g->outputs) out.insert(o.name);
        }
    }
}

const std::vector<std::vector<std::string>> & Executor::releases(const Graph & graph) {
    auto it = releases_.find(&graph);
    if (it != releases_.end()) {
        return it->second;
    }
    std::set<std::string> keep;
    for (const auto & o : graph.outputs) keep.insert(o.name);
    std::vector<std::vector<std::string>> r(graph.nodes.size());
    std::set<std::string> seen;
    for (size_t i = graph.nodes.size(); i-- > 0;) {
        std::set<std::string> used;
        used_names(graph.nodes[i], used, 0);
        for (const auto & name : used) {
            if (seen.insert(name).second && !keep.count(name)) {
                r[i].push_back(name);
            }
        }
    }
    return releases_.emplace(&graph, std::move(r)).first->second;
}

std::vector<Tensor> Executor::run_graph(const Graph & graph, const Scope * parent, std::vector<Tensor> inputs, int depth) {
    if (depth > 32) {
        fail(OMNI_ERR_RUN, "subgraphs are nested too deeply");
    }
    Scope scope;
    scope.parent = parent;
    scope.graph  = &graph;
    for (size_t i = 0; i < inputs.size() && i < graph.inputs.size(); i++) {
        scope.values[graph.inputs[i].name] = std::move(inputs[i]);
    }
    const auto & release = releases(graph);

    for (size_t ni = 0; ni < graph.nodes.size(); ni++) {
        const Node & node = graph.nodes[ni];
        if (check_) check_();
        auto kernel = kernels().find(kernel_key(node.domain, node.op));
        if (kernel == kernels().end()) {
            fail(OMNI_ERR_UNSUPPORTED, "operator " + (node.domain.empty() ? "" : node.domain + ":") + node.op +
                                           " is not supported");
        }
        Ctx c{node, *this, scope, model_.opset(node.domain), depth, {}, {}};
        for (const auto & name : node.in) {
            const Tensor * t = nullptr;
            if (!name.empty()) {
                t = scope.find(name);
                if (!t) {
                    fail(OMNI_ERR_FORMAT, node.op + ": no value named \"" + name + "\" (graph out of order?)");
                }
            }
            c.in.push_back(t);
        }
        c.out.resize(node.out.size());
        static const bool profile = getenv("OMNI_PROFILE") != nullptr;
        const auto t0 = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
        try {
            kernel->second(c);
        } catch (const Error & e) {
            if (depth > 0 || node.name.empty()) throw;
            throw Error(e.status, std::string(e.what()) + " (node \"" + node.name + "\")");
        }
        if (profile) {
            profile_[node.op] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        for (size_t i = 0; i < node.out.size(); i++) {
            if (node.out[i].empty()) continue;
            if (!c.out[i].valid()) {
                fail(OMNI_ERR_UNSUPPORTED, node.op + ": output " + std::to_string(i) + " is not produced");
            }
            scope.values[node.out[i]] = std::move(c.out[i]);
        }
        for (const auto & name : release[ni]) {
            scope.values.erase(name);
        }
    }

    std::vector<Tensor> out;
    for (const auto & o : graph.outputs) {
        const Tensor * t = scope.find(o.name);
        if (!t) {
            fail(OMNI_ERR_FORMAT, "graph output \"" + o.name + "\" was never computed");
        }
        out.push_back(*t);
    }
    return out;
}

std::shared_ptr<void> constant_cache(const Ctx & c, size_t i, const char * tag,
                                     const std::function<std::shared_ptr<void>()> & make) {
    if (!c.has(i) || i >= c.node.in.size() || !c.in[i]->buf) return nullptr;
    const auto & init = c.ex.model().graph.init;
    auto         it   = init.find(c.node.in[i]);
    if (it == init.end() || it->second.buf.get() != c.in[i]->buf.get()) return nullptr;
    struct Entry {
        std::weak_ptr<uint64_t> owner;
        std::shared_ptr<void>   value;
    };
    static std::mutex                                                   mu;
    static std::map<std::pair<const void *, std::string>, Entry>        cache;
    const auto                                                          key = std::make_pair(static_cast<const void *>(c.in[i]->buf.get()), std::string(tag));
    {
        std::lock_guard<std::mutex> lock(mu);
        auto                        e = cache.find(key);
        if (e != cache.end() && !e->second.owner.expired()) return e->second.value;
    }
    std::shared_ptr<void> value = make();
    std::lock_guard<std::mutex> lock(mu);
    for (auto e = cache.begin(); e != cache.end();) {
        e = e->second.owner.expired() ? cache.erase(e) : std::next(e);
    }
    cache[key] = Entry{c.in[i]->buf, value};
    return value;
}

std::vector<Tensor> Executor::run(const std::map<std::string, Tensor> & feeds) {
    // Feeds go into an outer scope so that they override initializers of the same name.
    Scope outer;
    for (const auto & in : model_.graph.inputs) {
        if (!feeds.count(in.name) && !model_.graph.init.count(in.name)) {
            fail(OMNI_ERR_ARGUMENT, "missing model input \"" + in.name + "\"");
        }
    }
    std::vector<Tensor> bound;
    for (const auto & in : model_.graph.inputs) {
        auto it = feeds.find(in.name);
        bound.push_back(it != feeds.end() ? it->second : model_.graph.init.at(in.name));
    }
    auto out = run_graph(model_.graph, nullptr, std::move(bound), 0);
    if (!profile_.empty()) {
        // OMNI_PROFILE=1: time per operator type, slowest first.
        std::vector<std::pair<double, std::string>> rows;
        double total = 0;
        for (const auto & p : profile_) {
            rows.push_back({p.second, p.first});
            total += p.second;
        }
        std::sort(rows.rbegin(), rows.rend());
        fprintf(stderr, "omni profile: %.2f ms\n", total);
        for (size_t i = 0; i < rows.size() && i < 12; i++) {
            fprintf(stderr, "  %-24s %8.2f ms  %4.1f%%\n", rows[i].second.c_str(), rows[i].first, 100 * rows[i].first / total);
        }
        profile_.clear();
    }
    return out;
}

} // namespace graph
} // namespace omni
