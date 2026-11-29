// ai.onnx.ml: the operators scikit-learn, XGBoost and LightGBM exports use for tabular data.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cmath>
#include <map>

#include "exec.h"
#include "parallel.h"

namespace omni {
namespace graph {

namespace {

// Rows and features of a [N, F] or [F] input.
void rows_features(const Tensor & x, int64_t & n, int64_t & f) {
    if (x.rank() == 0) fail(OMNI_ERR_RUN, "expected a vector or a matrix");
    n = x.rank() == 1 ? 1 : x.shape[0];
    f = x.rank() == 1 ? x.shape[0] : product(x.shape, 1, x.rank());
}

double inverse_normal_cdf(double p) { // Acklam's approximation
    static const double a[] = {-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.3577518672690,
                               -30.66479806614716, 2.506628277459239};
    static const double b[] = {-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972,
                               -13.28068155288572};
    static const double c[] = {-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734,
                               4.374664141464968, 2.938163982698783};
    static const double d[] = {0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416};
    if (p <= 0) return -INFINITY;
    if (p >= 1) return INFINITY;
    if (p < 0.02425 || p > 0.97575) {
        const double q = std::sqrt(-2 * std::log(p < 0.5 ? p : 1 - p));
        const double v = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
                         ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
        return p < 0.5 ? v : -v;
    }
    const double q = p - 0.5, r = q * q;
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
}

// Applies a post-transform to one row of scores.
void post_transform(const std::string & how, double * s, int64_t n) {
    if (how.empty() || how == "NONE") return;
    if (how == "LOGISTIC") {
        for (int64_t i = 0; i < n; i++) s[i] = 1.0 / (1.0 + std::exp(-s[i]));
    } else if (how == "SOFTMAX" || how == "SOFTMAX_ZERO") {
        const bool zero = how == "SOFTMAX_ZERO";
        double hi = -INFINITY;
        for (int64_t i = 0; i < n; i++) hi = std::max(hi, s[i]);
        double sum = 0;
        for (int64_t i = 0; i < n; i++) {
            s[i] = zero && std::fabs(s[i]) <= 1e-7 ? s[i] * std::exp(-hi) : std::exp(s[i] - hi);
            sum += zero && std::fabs(s[i]) <= 1e-7 ? 0 : s[i];
        }
        for (int64_t i = 0; i < n; i++) s[i] = sum != 0 ? s[i] / sum : 0;
    } else if (how == "PROBIT") {
        for (int64_t i = 0; i < n; i++) s[i] = inverse_normal_cdf(s[i]);
    } else {
        fail(OMNI_ERR_UNSUPPORTED, "post_transform " + how);
    }
}

std::vector<double> attr_values(Ctx & c, const char * name, const char * tensor_name) {
    if (const Attr * a = c.attr(tensor_name)) return to_vector<double>(a->t);
    const auto f = c.attr_floats(name);
    return std::vector<double>(f.begin(), f.end());
}

// Class labels as a tensor: int64 or string, whichever the model gives.
struct Labels {
    std::vector<int64_t> ints;
    std::vector<std::string> strings;
    Labels(Ctx & c, const char * int_name, const char * string_name) {
        ints = c.attr_ints(int_name);
        if (const Attr * a = c.attr(string_name)) strings = a->strings;
    }
    int64_t count() const { return int64_t(strings.empty() ? ints.size() : strings.size()); }
    Tensor pick(const std::vector<int64_t> & which) const {
        if (!strings.empty()) {
            Tensor t = Tensor::make(STRING, {int64_t(which.size())});
            for (size_t i = 0; i < which.size(); i++) (*t.strs)[i] = strings.at(size_t(which[i]));
            return t;
        }
        std::vector<int64_t> v;
        for (int64_t w : which) v.push_back(ints.empty() ? w : ints.at(size_t(w)));
        return from_vector<int64_t>(v, {int64_t(v.size())});
    }
};

// ---- trees ------------------------------------------------------------------------

enum class Mode { leq, lt, gte, gt, eq, neq, member, leaf };

struct TreeNode {
    Mode    mode = Mode::leaf;
    int64_t feature = 0;
    double  value = 0;
    int64_t yes = -1, no = -1;
    bool    missing_yes = false;
    std::vector<std::pair<int64_t, double>> weights; // (target, weight) at leaves
};

Mode parse_mode(const std::string & s) {
    if (s == "BRANCH_LEQ") return Mode::leq;
    if (s == "BRANCH_LT") return Mode::lt;
    if (s == "BRANCH_GTE") return Mode::gte;
    if (s == "BRANCH_GT") return Mode::gt;
    if (s == "BRANCH_EQ") return Mode::eq;
    if (s == "BRANCH_NEQ") return Mode::neq;
    if (s == "LEAF") return Mode::leaf;
    fail(OMNI_ERR_UNSUPPORTED, "tree node mode " + s);
}

// Follows one tree for one row; returns the leaf.
const TreeNode & walk(const std::vector<TreeNode> & nodes, int64_t root, const double * row, int64_t features) {
    int64_t i = root;
    for (size_t steps = 0; steps <= nodes.size(); steps++) {
        const TreeNode & n = nodes.at(size_t(i));
        if (n.mode == Mode::leaf) return n;
        if (n.feature < 0 || n.feature >= features) fail(OMNI_ERR_RUN, "tree uses a feature the input does not have");
        const double v = row[n.feature];
        bool yes = false;
        switch (n.mode) {
            case Mode::leq: yes = v <= n.value; break;
            case Mode::lt: yes = v < n.value; break;
            case Mode::gte: yes = v >= n.value; break;
            case Mode::gt: yes = v > n.value; break;
            case Mode::eq: yes = v == n.value; break;
            case Mode::neq: yes = v != n.value; break;
            default: break;
        }
        if (std::isnan(v)) yes = n.missing_yes;
        i = yes ? n.yes : n.no;
        if (i < 0 || i >= int64_t(nodes.size())) fail(OMNI_ERR_FORMAT, "tree node points outside the tree");
    }
    fail(OMNI_ERR_FORMAT, "tree contains a cycle");
}

struct Ensemble {
    std::vector<TreeNode> nodes;
    std::vector<int64_t>  roots;
};

// TreeEnsembleClassifier and TreeEnsembleRegressor store parallel arrays keyed by (tree, node).
Ensemble parse_ensemble(Ctx & c, const char * prefix) {
    const auto tree = c.attr_ints("nodes_treeids"), node = c.attr_ints("nodes_nodeids");
    const auto feature = c.attr_ints("nodes_featureids");
    const auto yes = c.attr_ints("nodes_truenodeids"), no = c.attr_ints("nodes_falsenodeids");
    const auto missing = c.attr_ints("nodes_missing_value_tracks_true");
    const auto value = attr_values(c, "nodes_values", "nodes_values_as_tensor");
    const Attr * modes = c.attr("nodes_modes");
    const size_t n = tree.size();
    if (!modes || node.size() != n || feature.size() != n || yes.size() != n || no.size() != n || value.size() != n ||
        modes->strings.size() != n) {
        fail(OMNI_ERR_FORMAT, c.node.op + ": node arrays differ in length");
    }
    Ensemble e;
    e.nodes.resize(n);
    std::map<std::pair<int64_t, int64_t>, int64_t> index;
    for (size_t i = 0; i < n; i++) {
        index[{tree[i], node[i]}] = int64_t(i);
        if (i == 0 || tree[i] != tree[i - 1]) e.roots.push_back(int64_t(i));
    }
    auto find = [&](int64_t t, int64_t id) {
        auto it = index.find({t, id});
        if (it == index.end()) fail(OMNI_ERR_FORMAT, c.node.op + ": missing tree node");
        return it->second;
    };
    for (size_t i = 0; i < n; i++) {
        TreeNode & t = e.nodes[i];
        t.mode = parse_mode(modes->strings[i]);
        t.feature = feature[i];
        t.value = value[i];
        t.missing_yes = i < missing.size() && missing[i] != 0;
        if (t.mode != Mode::leaf) {
            t.yes = find(tree[i], yes[i]);
            t.no = find(tree[i], no[i]);
        }
    }
    const std::string p = prefix;
    const auto w_tree = c.attr_ints((p + "_treeids").c_str()), w_node = c.attr_ints((p + "_nodeids").c_str());
    const auto w_ids = c.attr_ints((p + "_ids").c_str());
    const auto w = attr_values(c, (p + "_weights").c_str(), (p + "_weights_as_tensor").c_str());
    if (w_tree.size() != w.size() || w_node.size() != w.size() || w_ids.size() != w.size()) {
        fail(OMNI_ERR_FORMAT, c.node.op + ": weight arrays differ in length");
    }
    for (size_t i = 0; i < w.size(); i++) e.nodes[size_t(find(w_tree[i], w_node[i]))].weights.push_back({w_ids[i], w[i]});
    return e;
}

void op_tree_regressor(Ctx & c) {
    const Tensor & x = c.input(0);
    int64_t N, F;
    rows_features(x, N, F);
    const Ensemble e = parse_ensemble(c, "target");
    const int64_t targets = c.attr_i("n_targets", 1);
    if (targets < 1 || targets > 1 << 16) fail(OMNI_ERR_FORMAT, "bad n_targets");
    const std::string agg = c.attr_s("aggregate_function", "SUM"), post = c.attr_s("post_transform", "NONE");
    const auto base = attr_values(c, "base_values", "base_values_as_tensor");
    const auto data = to_vector<double>(x);
    Tensor y = Tensor::make(FLOAT, {N, targets});
    parallel_for(N, 64, [&](int64_t begin, int64_t end) {
        std::vector<double> score(static_cast<size_t>(targets)), seen(static_cast<size_t>(targets));
        for (int64_t r = begin; r < end; r++) {
            std::fill(score.begin(), score.end(), 0.0);
            std::fill(seen.begin(), seen.end(), 0.0);
            for (int64_t root : e.roots) {
                for (const auto & w : walk(e.nodes, root, &data[size_t(r * F)], F).weights) {
                    if (w.first < 0 || w.first >= targets) fail(OMNI_ERR_FORMAT, "bad target id");
                    double & s = score[size_t(w.first)];
                    if (agg == "MIN") s = seen[size_t(w.first)] ? std::min(s, w.second) : w.second;
                    else if (agg == "MAX") s = seen[size_t(w.first)] ? std::max(s, w.second) : w.second;
                    else s += w.second;
                    seen[size_t(w.first)] = 1;
                }
            }
            for (int64_t t = 0; t < targets; t++) {
                if (agg == "AVERAGE" && !e.roots.empty()) score[size_t(t)] /= double(e.roots.size());
                if (base.size() == size_t(targets)) score[size_t(t)] += base[size_t(t)];
            }
            post_transform(post, score.data(), targets);
            for (int64_t t = 0; t < targets; t++) y.ptr<float>()[r * targets + t] = float(score[size_t(t)]);
        }
    });
    c.output(0, std::move(y));
}

// Turns raw per-class scores into labels and the scores output, including the binary case where
// models store a single score.
void classify(Ctx & c, const Labels & labels, std::vector<std::vector<double>> & scores, bool single_score,
              bool all_positive, const std::string & post) {
    const int64_t N = int64_t(scores.size());
    const int64_t classes = std::max<int64_t>(labels.count(), single_score ? 2 : 1);
    std::vector<int64_t> picked(static_cast<size_t>(N), 0);
    Tensor z = Tensor::make(FLOAT, {N, classes});
    for (int64_t r = 0; r < N; r++) {
        std::vector<double> & s = scores[size_t(r)];
        if (single_score && classes == 2) {
            const double v = s.empty() ? 0 : s[0];
            if (all_positive) {
                s = {1 - v, v};
                picked[size_t(r)] = v > 0.5 ? 1 : 0;
            } else {
                s = {-v, v};
                picked[size_t(r)] = v > 0 ? 1 : 0;
            }
        } else {
            s.resize(size_t(classes), 0.0);
            picked[size_t(r)] = std::max_element(s.begin(), s.end()) - s.begin();
        }
        post_transform(post, s.data(), classes);
        for (int64_t k = 0; k < classes; k++) z.ptr<float>()[r * classes + k] = float(s[size_t(k)]);
    }
    c.output(0, labels.pick(picked));
    c.output(1, std::move(z));
}

void op_tree_classifier(Ctx & c) {
    const Tensor & x = c.input(0);
    int64_t N, F;
    rows_features(x, N, F);
    const Ensemble e = parse_ensemble(c, "class");
    const Labels labels(c, "classlabels_int64s", "classlabels_strings");
    const auto base = attr_values(c, "base_values", "base_values_as_tensor");
    const auto ids = c.attr_ints("class_ids");
    const auto weights = attr_values(c, "class_weights", "class_weights_as_tensor");
    const bool single = labels.count() == 2 && std::all_of(ids.begin(), ids.end(), [&](int64_t i) { return i == ids[0]; });
    const bool positive = std::all_of(weights.begin(), weights.end(), [](double w) { return w >= 0; });
    const int64_t classes = labels.count();
    const auto data = to_vector<double>(x);
    std::vector<std::vector<double>> scores(static_cast<size_t>(N));
    parallel_for(N, 64, [&](int64_t begin, int64_t end) {
        for (int64_t r = begin; r < end; r++) {
            std::vector<double> & s = scores[size_t(r)];
            s.assign(size_t(single ? 1 : classes), 0.0);
            for (int64_t root : e.roots) {
                for (const auto & w : walk(e.nodes, root, &data[size_t(r * F)], F).weights) {
                    const int64_t k = single ? 0 : w.first;
                    if (k < 0 || k >= int64_t(s.size())) fail(OMNI_ERR_FORMAT, "bad class id");
                    s[size_t(k)] += w.second;
                }
            }
            if (base.size() == s.size()) {
                for (size_t k = 0; k < s.size(); k++) s[k] += base[k];
            } else if (single && base.size() == 2) {
                s[0] += base[1];
            }
        }
    });
    classify(c, labels, scores, single, positive && base.empty(), c.attr_s("post_transform", "NONE"));
}

// ai.onnx.ml 5: one TreeEnsemble operator with nodes and leaves in separate arrays.
void op_tree_ensemble(Ctx & c) {
    const Tensor & x = c.input(0);
    int64_t N, F;
    rows_features(x, N, F);
    const auto roots = c.attr_ints("tree_roots");
    const auto feature = c.attr_ints("nodes_featureids");
    const auto yes = c.attr_ints("nodes_truenodeids"), no = c.attr_ints("nodes_falsenodeids");
    const auto yes_leaf = c.attr_ints("nodes_trueleafs"), no_leaf = c.attr_ints("nodes_falseleafs");
    const auto missing = c.attr_ints("nodes_missing_value_tracks_true");
    const auto leaf_target = c.attr_ints("leaf_targetids");
    const Attr * modes = c.attr("nodes_modes");
    const Attr * splits = c.attr("nodes_splits");
    const Attr * weights = c.attr("leaf_weights");
    const Attr * members = c.attr("membership_values");
    const size_t n = feature.size();
    if (!modes || !splits || !weights || yes.size() != n || no.size() != n || yes_leaf.size() != n ||
        no_leaf.size() != n || size_t(modes->t.size()) != n || size_t(splits->t.size()) != n ||
        size_t(weights->t.size()) != leaf_target.size()) {
        fail(OMNI_ERR_FORMAT, "TreeEnsemble: node arrays differ in length");
    }
    const auto mode = to_vector<int64_t>(modes->t);
    const auto split = to_vector<double>(splits->t);
    const auto weight = to_vector<double>(weights->t);
    // Membership sets are separated by NaN, one set per BRANCH_MEMBER node in order.
    std::vector<std::vector<double>> sets(n);
    if (members) {
        const auto v = to_vector<double>(members->t);
        size_t at_value = 0;
        for (size_t i = 0; i < n; i++) {
            if (mode[i] != 6) continue;
            while (at_value < v.size() && !std::isnan(v[at_value])) sets[i].push_back(v[at_value++]);
            at_value++;
        }
    }
    const int64_t targets = c.attr_i("n_targets", 1);
    const int64_t agg = c.attr_i("aggregate_function", 1), post = c.attr_i("post_transform", 0);
    static const char * posts[] = {"NONE", "SOFTMAX", "LOGISTIC", "SOFTMAX_ZERO", "PROBIT"};
    if (targets < 1 || targets > 1 << 16 || post < 0 || post > 4) fail(OMNI_ERR_FORMAT, "TreeEnsemble: bad attributes");
    const auto data = to_vector<double>(x);
    Tensor y = Tensor::make(x.dtype, {N, targets});
    std::vector<double> out(size_t(N * targets), 0.0);
    for (int64_t r = 0; r < N; r++) {
        const double * row = &data[size_t(r * F)];
        std::vector<double> score(static_cast<size_t>(targets), 0.0), seen(static_cast<size_t>(targets), 0.0);
        for (int64_t root : roots) {
            int64_t i = root;
            bool leaf = false;
            for (size_t steps = 0; !leaf; steps++) {
                if (steps > n || i < 0 || i >= int64_t(n)) fail(OMNI_ERR_FORMAT, "TreeEnsemble: bad tree");
                if (feature[i] < 0 || feature[i] >= F) fail(OMNI_ERR_RUN, "TreeEnsemble: missing feature");
                const double v = row[feature[i]];
                bool t = false;
                switch (mode[i]) {
                    case 0: t = v <= split[i]; break;
                    case 1: t = v < split[i]; break;
                    case 2: t = v >= split[i]; break;
                    case 3: t = v > split[i]; break;
                    case 4: t = v == split[i]; break;
                    case 5: t = v != split[i]; break;
                    case 6: t = std::find(sets[i].begin(), sets[i].end(), v) != sets[i].end(); break;
                    default: fail(OMNI_ERR_UNSUPPORTED, "TreeEnsemble: unknown mode");
                }
                if (std::isnan(v)) t = size_t(i) < missing.size() && missing[i] != 0;
                leaf = (t ? yes_leaf[i] : no_leaf[i]) != 0;
                i = t ? yes[i] : no[i];
            }
            if (i < 0 || i >= int64_t(leaf_target.size())) fail(OMNI_ERR_FORMAT, "TreeEnsemble: bad leaf");
            const int64_t k = leaf_target[i];
            if (k < 0 || k >= targets) fail(OMNI_ERR_FORMAT, "TreeEnsemble: bad target");
            if (agg == 2) score[k] = seen[k] ? std::min(score[k], weight[i]) : weight[i];
            else if (agg == 3) score[k] = seen[k] ? std::max(score[k], weight[i]) : weight[i];
            else score[k] += weight[i];
            seen[k] = 1;
        }
        if (agg == 0 && !roots.empty()) {
            for (double & s : score) s /= double(roots.size());
        }
        post_transform(posts[post], score.data(), targets);
        for (int64_t k = 0; k < targets; k++) out[size_t(r * targets + k)] = score[size_t(k)];
    }
    c.output(0, from_vector<double>(out, {N, targets}, x.dtype));
}

// ---- linear and support vector models --------------------------------------------

void op_linear_regressor(Ctx & c) {
    int64_t N, F;
    rows_features(c.input(0), N, F);
    const auto coef = c.attr_floats("coefficients"), intercept = c.attr_floats("intercepts");
    const int64_t targets = c.attr_i("targets", 1);
    if (targets < 1 || int64_t(coef.size()) != targets * F) fail(OMNI_ERR_RUN, "LinearRegressor: coefficients do not match");
    const auto data = to_vector<double>(c.input(0));
    const std::string post = c.attr_s("post_transform", "NONE");
    Tensor y = Tensor::make(FLOAT, {N, targets});
    std::vector<double> s(static_cast<size_t>(targets));
    for (int64_t r = 0; r < N; r++) {
        for (int64_t t = 0; t < targets; t++) {
            double v = size_t(t) < intercept.size() ? intercept[size_t(t)] : 0.0;
            for (int64_t f = 0; f < F; f++) v += coef[size_t(t * F + f)] * data[size_t(r * F + f)];
            s[size_t(t)] = v;
        }
        post_transform(post, s.data(), targets);
        for (int64_t t = 0; t < targets; t++) y.ptr<float>()[r * targets + t] = float(s[size_t(t)]);
    }
    c.output(0, std::move(y));
}

void op_linear_classifier(Ctx & c) {
    int64_t N, F;
    rows_features(c.input(0), N, F);
    const auto coef = c.attr_floats("coefficients"), intercept = c.attr_floats("intercepts");
    const Labels labels(c, "classlabels_ints", "classlabels_strings");
    if (F == 0 || coef.size() % size_t(F) != 0) fail(OMNI_ERR_RUN, "LinearClassifier: coefficients do not match");
    const int64_t rows = int64_t(coef.size()) / F;
    const auto data = to_vector<double>(c.input(0));
    std::vector<std::vector<double>> scores(static_cast<size_t>(N));
    for (int64_t r = 0; r < N; r++) {
        for (int64_t k = 0; k < rows; k++) {
            double v = size_t(k) < intercept.size() ? intercept[size_t(k)] : 0.0;
            for (int64_t f = 0; f < F; f++) v += coef[size_t(k * F + f)] * data[size_t(r * F + f)];
            scores[size_t(r)].push_back(v);
        }
    }
    classify(c, labels, scores, rows == 1 && labels.count() == 2, false, c.attr_s("post_transform", "NONE"));
}

struct Svm {
    std::string type;
    float gamma = 0, coef0 = 0, degree = 3;
    Svm(Ctx & c) {
        type = c.attr_s("kernel_type", "LINEAR");
        const auto p = c.attr_floats("kernel_params");
        if (p.size() >= 3) {
            gamma = p[0];
            coef0 = p[1];
            degree = p[2];
        }
    }
    double operator()(const double * a, const float * b, int64_t n) const {
        double dot = 0;
        if (type == "RBF") {
            for (int64_t i = 0; i < n; i++) dot += (a[i] - b[i]) * (a[i] - b[i]);
            return std::exp(-gamma * dot);
        }
        for (int64_t i = 0; i < n; i++) dot += a[i] * b[i];
        if (type == "POLY") return std::pow(gamma * dot + coef0, double(degree));
        if (type == "SIGMOID") return std::tanh(gamma * dot + coef0);
        return dot;
    }
};

void op_svm_regressor(Ctx & c) {
    int64_t N, F;
    rows_features(c.input(0), N, F);
    const Svm kernel(c);
    const auto coef = c.attr_floats("coefficients"), sv = c.attr_floats("support_vectors"), rho = c.attr_floats("rho");
    const int64_t n_sv = c.attr_i("n_supports", 0);
    if (rho.empty()) fail(OMNI_ERR_FORMAT, "SVMRegressor: no rho");
    const auto data = to_vector<double>(c.input(0));
    Tensor y = Tensor::make(FLOAT, {N, 1});
    for (int64_t r = 0; r < N; r++) {
        const double * row = &data[size_t(r * F)];
        double v = rho[0];
        if (n_sv > 0) {
            if (int64_t(sv.size()) != n_sv * F || int64_t(coef.size()) < n_sv) fail(OMNI_ERR_RUN, "SVMRegressor: bad support vectors");
            for (int64_t i = 0; i < n_sv; i++) v += coef[size_t(i)] * kernel(row, &sv[size_t(i * F)], F);
        } else { // linear form
            if (int64_t(coef.size()) != F) fail(OMNI_ERR_RUN, "SVMRegressor: coefficients do not match");
            v += kernel(row, coef.data(), F);
        }
        if (c.attr_i("one_class", 0) != 0) v = v > 0 ? 1 : -1;
        y.ptr<float>()[r] = float(v);
    }
    c.output(0, std::move(y));
}

// libsvm's method for turning pairwise probabilities into class probabilities.
void couple(int k, const std::vector<std::vector<double>> & r, std::vector<double> & p) {
    std::vector<std::vector<double>> Q(size_t(k), std::vector<double>(size_t(k), 0.0));
    std::vector<double> Qp(size_t(k), 0.0);
    for (int t = 0; t < k; t++) {
        p[t] = 1.0 / k;
        for (int j = 0; j < k; j++) {
            if (j == t) continue;
            Q[t][t] += r[j][t] * r[j][t];
            Q[t][j] = -r[j][t] * r[t][j];
        }
    }
    const double eps = 0.005 / k;
    for (int iter = 0; iter < std::max(100, k); iter++) {
        double pQp = 0;
        for (int t = 0; t < k; t++) {
            Qp[t] = 0;
            for (int j = 0; j < k; j++) Qp[t] += Q[t][j] * p[j];
            pQp += p[t] * Qp[t];
        }
        double worst = 0;
        for (int t = 0; t < k; t++) worst = std::max(worst, std::fabs(Qp[t] - pQp));
        if (worst < eps) break;
        for (int t = 0; t < k; t++) {
            const double diff = (-Qp[t] + pQp) / Q[t][t];
            p[t] += diff;
            pQp = (pQp + diff * (diff * Q[t][t] + 2 * Qp[t])) / (1 + diff) / (1 + diff);
            for (int j = 0; j < k; j++) {
                Qp[j] = (Qp[j] + diff * Q[t][j]) / (1 + diff);
                p[j] /= 1 + diff;
            }
        }
    }
}

void op_svm_classifier(Ctx & c) {
    int64_t N, F;
    rows_features(c.input(0), N, F);
    const Svm kernel(c);
    const auto coef = c.attr_floats("coefficients"), sv = c.attr_floats("support_vectors"), rho = c.attr_floats("rho");
    const auto prob_a = c.attr_floats("prob_a"), prob_b = c.attr_floats("prob_b");
    const auto per_class = c.attr_ints("vectors_per_class");
    const Labels labels(c, "classlabels_ints", "classlabels_strings");
    const std::string post = c.attr_s("post_transform", "NONE");
    const auto data = to_vector<double>(c.input(0));
    if (per_class.empty()) { // linear one-vs-rest form
        if (F == 0 || coef.size() % size_t(F)) fail(OMNI_ERR_RUN, "SVMClassifier: coefficients do not match");
        const int64_t rows = int64_t(coef.size()) / F;
        std::vector<std::vector<double>> scores(static_cast<size_t>(N));
        for (int64_t r = 0; r < N; r++) {
            for (int64_t k = 0; k < rows; k++) {
                scores[size_t(r)].push_back((size_t(k) < rho.size() ? rho[size_t(k)] : 0.0) +
                                            kernel(&data[size_t(r * F)], &coef[size_t(k * F)], F));
            }
        }
        classify(c, labels, scores, rows == 1, false, post);
        return;
    }
    const int k = int(per_class.size());
    int64_t n_sv = 0;
    std::vector<int64_t> start;
    for (int64_t v : per_class) {
        if (v < 0) fail(OMNI_ERR_FORMAT, "SVMClassifier: bad vector counts");
        start.push_back(n_sv);
        n_sv += v;
    }
    const int pairs = k * (k - 1) / 2;
    if (k < 2 || int64_t(sv.size()) != n_sv * F || int64_t(coef.size()) != n_sv * (k - 1) || int(rho.size()) < pairs ||
        labels.count() != k) {
        fail(OMNI_ERR_RUN, "SVMClassifier: model arrays do not match");
    }
    const bool probabilities = int(prob_a.size()) == pairs && int(prob_b.size()) == pairs;
    const int64_t columns = probabilities ? k : (k == 2 ? 2 : k);
    std::vector<int64_t> picked(static_cast<size_t>(N));
    Tensor z = Tensor::make(FLOAT, {N, columns});
    std::vector<double> kv(static_cast<size_t>(n_sv));
    for (int64_t r = 0; r < N; r++) {
        for (int64_t i = 0; i < n_sv; i++) kv[size_t(i)] = kernel(&data[size_t(r * F)], &sv[size_t(i * F)], F);
        std::vector<double> decision, votes(static_cast<size_t>(k), 0.0);
        std::vector<std::vector<double>> pairwise(size_t(k), std::vector<double>(size_t(k), 0.0));
        int p = 0;
        for (int i = 0; i < k; i++) {
            for (int j = i + 1; j < k; j++, p++) {
                double sum = rho[size_t(p)];
                for (int64_t s = 0; s < per_class[size_t(i)]; s++) {
                    sum += coef[size_t(n_sv * (j - 1) + start[size_t(i)] + s)] * kv[size_t(start[size_t(i)] + s)];
                }
                for (int64_t s = 0; s < per_class[size_t(j)]; s++) {
                    sum += coef[size_t(n_sv * i + start[size_t(j)] + s)] * kv[size_t(start[size_t(j)] + s)];
                }
                decision.push_back(sum);
                votes[sum > 0 ? size_t(i) : size_t(j)] += 1;
                if (probabilities) {
                    const double f = sum * prob_a[size_t(p)] + prob_b[size_t(p)];
                    double v = f >= 0 ? std::exp(-f) / (1 + std::exp(-f)) : 1.0 / (1 + std::exp(f));
                    v = std::min(std::max(v, 1e-7), 1 - 1e-7);
                    pairwise[size_t(i)][size_t(j)] = v;
                    pairwise[size_t(j)][size_t(i)] = 1 - v;
                }
            }
        }
        std::vector<double> s;
        if (probabilities) {
            s.resize(size_t(k));
            if (k == 2) s = {pairwise[0][1], pairwise[1][0]};
            else couple(k, pairwise, s);
            picked[size_t(r)] = std::max_element(s.begin(), s.end()) - s.begin();
        } else {
            picked[size_t(r)] = std::max_element(votes.begin(), votes.end()) - votes.begin();
            if (k == 2) {
                s = {-decision[0], decision[0]};
                picked[size_t(r)] = decision[0] > 0 ? 0 : 1;
                s = {decision[0], -decision[0]};
            } else {
                s = votes;
            }
        }
        post_transform(post, s.data(), int64_t(s.size()));
        for (int64_t i = 0; i < columns; i++) z.ptr<float>()[r * columns + i] = float(s.at(size_t(i)));
    }
    c.output(0, labels.pick(picked));
    c.output(1, std::move(z));
}

// ---- preprocessing ------------------------------------------------------------------

void op_scaler(Ctx & c) {
    int64_t N, F;
    rows_features(c.input(0), N, F);
    const auto offset = c.attr_floats("offset"), scale = c.attr_floats("scale");
    if ((offset.size() != 1 && int64_t(offset.size()) != F) || (scale.size() != 1 && int64_t(scale.size()) != F)) {
        fail(OMNI_ERR_RUN, "Scaler: offset and scale do not match the features");
    }
    const auto data = to_vector<double>(c.input(0));
    Tensor y = Tensor::make(FLOAT, c.input(0).shape);
    for (size_t i = 0; i < data.size(); i++) {
        const size_t f = i % size_t(F);
        y.ptr<float>()[i] = float((data[i] - offset[offset.size() == 1 ? 0 : f]) * scale[scale.size() == 1 ? 0 : f]);
    }
    c.output(0, std::move(y));
}

void op_normalizer(Ctx & c) {
    int64_t N, F;
    rows_features(c.input(0), N, F);
    const std::string norm = c.attr_s("norm", "MAX");
    const auto data = to_vector<double>(c.input(0));
    Tensor y = Tensor::make(FLOAT, c.input(0).shape);
    for (int64_t r = 0; r < N; r++) {
        double d = 0;
        for (int64_t f = 0; f < F; f++) {
            const double v = data[size_t(r * F + f)];
            if (norm == "L1") d += std::fabs(v);
            else if (norm == "L2") d += v * v;
            else d = f == 0 ? v : std::max(d, v);
        }
        if (norm == "L2") d = std::sqrt(d);
        for (int64_t f = 0; f < F; f++) {
            const double v = data[size_t(r * F + f)];
            y.ptr<float>()[r * F + f] = float(d == 0 ? v : v / d);
        }
    }
    c.output(0, std::move(y));
}

void op_imputer(Ctx & c) {
    int64_t N, F;
    rows_features(c.input(0), N, F);
    const Tensor & x = c.input(0);
    const bool integers = x.dtype == INT64 || x.dtype == INT32;
    std::vector<double> imputed;
    double replaced;
    if (integers) {
        for (int64_t v : c.attr_ints("imputed_value_int64s")) imputed.push_back(double(v));
        replaced = double(c.attr_i("replaced_value_int64", 0));
    } else {
        for (float v : c.attr_floats("imputed_value_floats")) imputed.push_back(v);
        replaced = c.attr_f("replaced_value_float", 0.0f);
    }
    if (imputed.size() != 1 && int64_t(imputed.size()) != F) fail(OMNI_ERR_RUN, "Imputer: values do not match the features");
    std::vector<double> data = to_vector<double>(x);
    for (size_t i = 0; i < data.size(); i++) {
        if (data[i] == replaced || (std::isnan(replaced) && std::isnan(data[i]))) {
            data[i] = imputed[imputed.size() == 1 ? 0 : i % size_t(F)];
        }
    }
    c.output(0, from_vector<double>(data, x.shape, x.dtype));
}

void op_binarizer(Ctx & c) {
    const float threshold = c.attr_f("threshold", 0.0f);
    auto data = to_vector<double>(c.input(0));
    for (double & v : data) v = v > threshold ? 1 : 0;
    c.output(0, from_vector<double>(data, c.input(0).shape, c.input(0).dtype));
}

void op_one_hot_encoder(Ctx & c) {
    const Tensor & x = c.input(0);
    const auto ints = c.attr_ints("cats_int64s");
    const Attr * strings = c.attr("cats_strings");
    const bool strict = c.attr_i("zeros", 1) == 0;
    const size_t cats = x.dtype == STRING ? (strings ? strings->strings.size() : 0) : ints.size();
    std::vector<int64_t> shape = x.shape;
    shape.push_back(int64_t(cats));
    Tensor y = Tensor::make(FLOAT, shape);
    std::vector<double> numbers;
    if (x.dtype != STRING) numbers = to_vector<double>(x);
    for (int64_t i = 0; i < x.size(); i++) {
        bool found = false;
        for (size_t k = 0; k < cats; k++) {
            const bool hit = x.dtype == STRING ? (*x.strs)[size_t(i)] == strings->strings[k]
                                               : int64_t(numbers[size_t(i)]) == ints[k];
            y.ptr<float>()[i * int64_t(cats) + int64_t(k)] = hit ? 1.0f : 0.0f;
            found |= hit;
        }
        if (!found && strict) fail(OMNI_ERR_RUN, "OneHotEncoder: unknown category");
    }
    c.output(0, std::move(y));
}

// One side of a key or value list, from whichever attribute is present.
struct Column {
    std::vector<std::string> strings;
    std::vector<double>      numbers;
    int                      dtype = 0;
    Column(Ctx & c, const std::string & prefix) {
        if (const Attr * a = c.attr((prefix + "_strings").c_str())) {
            strings = a->strings;
            dtype = STRING;
        } else if (const Attr * a = c.attr((prefix + "_int64s").c_str())) {
            for (int64_t v : a->ints) numbers.push_back(double(v));
            dtype = INT64;
        } else if (const Attr * a = c.attr((prefix + "_floats").c_str())) {
            for (float v : a->floats) numbers.push_back(v);
            dtype = FLOAT;
        } else if (const Attr * a = c.attr((prefix + "_tensor").c_str())) {
            dtype = a->t.dtype;
            if (dtype == STRING) strings = *a->t.strs;
            else numbers = to_vector<double>(a->t);
        }
    }
    size_t size() const { return dtype == STRING ? strings.size() : numbers.size(); }
};

void op_label_encoder(Ctx & c) {
    const Tensor & x = c.input(0);
    const Column keys(c, "keys"), values(c, "values");
    if (!keys.dtype || !values.dtype || keys.size() != values.size()) {
        fail(OMNI_ERR_FORMAT, "LabelEncoder: keys and values do not match");
    }
    Tensor y = Tensor::make(values.dtype, x.shape);
    std::string default_string = c.attr_s("default_string", "_Unused");
    double default_number = values.dtype == FLOAT ? c.attr_f("default_float", -0.0f) : double(c.attr_i("default_int64", -1));
    if (const Attr * a = c.attr("default_tensor")) {
        if (a->t.dtype == STRING) default_string = (*a->t.strs)[0];
        else default_number = at<double>(a->t, 0);
    }
    std::map<std::string, size_t> by_string;
    std::map<double, size_t> by_number;
    for (size_t i = 0; i < keys.size(); i++) {
        if (keys.dtype == STRING) by_string.emplace(keys.strings[i], i);
        else if (!std::isnan(keys.numbers[i])) by_number.emplace(keys.numbers[i], i);
    }
    std::vector<double> numbers, out_numbers(size_t(x.size()), default_number);
    if (x.dtype != STRING) numbers = to_vector<double>(x);
    for (int64_t i = 0; i < x.size(); i++) {
        size_t hit = SIZE_MAX;
        if (x.dtype == STRING) {
            auto it = by_string.find((*x.strs)[size_t(i)]);
            if (it != by_string.end()) hit = it->second;
        } else if (std::isnan(numbers[size_t(i)])) {
            for (size_t k = 0; k < keys.numbers.size(); k++) {
                if (std::isnan(keys.numbers[k])) hit = k;
            }
        } else {
            auto it = by_number.find(numbers[size_t(i)]);
            if (it != by_number.end()) hit = it->second;
        }
        if (values.dtype == STRING) (*y.strs)[size_t(i)] = hit == SIZE_MAX ? default_string : values.strings[hit];
        else if (hit != SIZE_MAX) out_numbers[size_t(i)] = values.numbers[hit];
    }
    if (values.dtype != STRING) y = from_vector<double>(out_numbers, x.shape, values.dtype);
    c.output(0, std::move(y));
}

void op_array_feature_extractor(Ctx & c) {
    const Tensor & x = c.input(0);
    const auto idx = to_vector<int64_t>(c.input(1));
    if (x.rank() == 0) fail(OMNI_ERR_RUN, "ArrayFeatureExtractor: scalar input");
    const int64_t last = x.shape.back(), rows = last ? x.size() / last : 0;
    std::vector<int64_t> shape = x.shape;
    shape.back() = int64_t(idx.size());
    if (x.rank() == 1) shape = {1, int64_t(idx.size())};
    Tensor y = Tensor::make(x.dtype, shape);
    for (int64_t r = 0; r < rows; r++) {
        for (size_t i = 0; i < idx.size(); i++) {
            if (idx[i] < 0 || idx[i] >= last) fail(OMNI_ERR_RUN, "ArrayFeatureExtractor: index out of range");
            copy_elements(y, r * int64_t(idx.size()) + int64_t(i), x, r * last + idx[i], 1);
        }
    }
    c.output(0, std::move(y));
}

void op_feature_vectorizer(Ctx & c) {
    const auto dims = c.attr_ints("inputdimensions");
    if (dims.size() != c.in.size()) fail(OMNI_ERR_RUN, "FeatureVectorizer: wrong number of inputs");
    const Tensor & first = c.input(0);
    const int64_t N = first.rank() > 1 ? first.shape[0] : 1;
    int64_t total = 0;
    for (int64_t d : dims) total += d;
    std::vector<int64_t> out_shape = {N, total};
    Tensor y = Tensor::make(FLOAT, out_shape);
    int64_t at_column = 0;
    for (size_t i = 0; i < dims.size(); i++) {
        const auto v = to_vector<float>(c.input(i));
        const int64_t width = N ? int64_t(v.size()) / N : 0;
        for (int64_t r = 0; r < N; r++) {
            for (int64_t k = 0; k < std::min(width, dims[i]); k++) {
                y.ptr<float>()[r * total + at_column + k] = v[size_t(r * width + k)];
            }
        }
        at_column += dims[i];
    }
    c.output(0, std::move(y));
}

} // namespace

void register_ml_ops(Registry & r) {
    r["ml:TreeEnsembleClassifier"] = op_tree_classifier;
    r["ml:TreeEnsembleRegressor"] = op_tree_regressor;
    r["ml:TreeEnsemble"] = op_tree_ensemble;
    r["ml:LinearClassifier"] = op_linear_classifier;
    r["ml:LinearRegressor"] = op_linear_regressor;
    r["ml:SVMClassifier"] = op_svm_classifier;
    r["ml:SVMRegressor"] = op_svm_regressor;
    r["ml:Scaler"] = op_scaler;
    r["ml:Normalizer"] = op_normalizer;
    r["ml:Imputer"] = op_imputer;
    r["ml:Binarizer"] = op_binarizer;
    r["ml:OneHotEncoder"] = op_one_hot_encoder;
    r["ml:LabelEncoder"] = op_label_encoder;
    r["ml:ArrayFeatureExtractor"] = op_array_feature_extractor;
    r["ml:FeatureVectorizer"] = op_feature_vectorizer;
    // ZipMap only pairs probabilities with class names for Python. omni keeps the tensor.
    r["ml:ZipMap"] = [](Ctx & c) { c.output(0, c.input(0)); };
}

} // namespace graph
} // namespace omni
