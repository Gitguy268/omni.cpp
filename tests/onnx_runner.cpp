// Runs ONNX test folders (model.onnx + test_data_set_*/input_*.pb, output_*.pb) through the
// omni graph engine and compares the outputs.
// usage: onnx-runner [-v] [-t N] <folder-or-parent>...   (-t: time N runs after a warm-up run)
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <map>

#include <dirent.h>
#include <sys/stat.h>

#include "../src/core/media.h"
#include "../src/graph/exec.h"

using namespace omni;
using namespace omni::graph;

static bool exists(const std::string & p) {
    struct stat st;
    return stat(p.c_str(), &st) == 0;
}

static std::vector<std::string> entries(const std::string & dir) {
    std::vector<std::string> out;
    if (DIR * d = opendir(dir.c_str())) {
        while (dirent * e = readdir(d)) {
            if (e->d_name[0] != '.') out.push_back(e->d_name);
        }
        closedir(d);
    }
    std::sort(out.begin(), out.end());
    return out;
}

static Tensor read_tensor(const std::string & path) {
    const auto bytes = media::read_file(path, size_t(1) << 30);
    return parse_tensor(proto::Reader(bytes.data(), bytes.size()), ".");
}

// Empty when equal within tolerance, else why not.
static std::string differs(const Tensor & got, const Tensor & want) {
    if (got.dtype != want.dtype) {
        return std::string("type ") + dtype_name(got.dtype) + " instead of " + dtype_name(want.dtype);
    }
    if (got.shape != want.shape) {
        std::string a, b;
        for (auto d : got.shape) a += std::to_string(d) + ",";
        for (auto d : want.shape) b += std::to_string(d) + ",";
        return "shape [" + a + "] instead of [" + b + "]";
    }
    if (want.dtype == STRING) {
        return *got.strs == *want.strs ? "" : "strings differ";
    }
    const auto a = to_vector<double>(got), b = to_vector<double>(want);
    double worst = 0;
    size_t bad = 0;
    for (size_t i = 0; i < a.size(); i++) {
        if (std::isnan(a[i]) && std::isnan(b[i])) continue;
        if (a[i] == b[i]) continue;
        const double diff = std::fabs(a[i] - b[i]);
        const bool half_precision = want.dtype == FLOAT16 || want.dtype == BFLOAT16;
        const double allowed = half_precision ? 1e-2 + 1e-2 * std::fabs(b[i]) : 1e-5 + 2e-3 * std::fabs(b[i]);
        if (!(diff <= allowed)) {
            bad++;
            worst = std::max(worst, diff);
        }
    }
    if (!bad) return "";
    return std::to_string(bad) + " of " + std::to_string(a.size()) + " values differ, worst " + std::to_string(worst);
}

int main(int argc, char ** argv) {
    bool verbose = false;
    int timing = 0;
    std::vector<std::string> cases;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "-v") {
            verbose = true;
        } else if (a == "-t" && i + 1 < argc) {
            timing = atoi(argv[++i]);
        } else if (exists(a + "/model.onnx")) {
            cases.push_back(a);
        } else {
            for (const auto & e : entries(a)) {
                if (exists(a + "/" + e + "/model.onnx")) cases.push_back(a + "/" + e);
            }
        }
    }
    int passed = 0, failed = 0, unsupported = 0;
    std::map<std::string, int> missing_ops;
    for (const auto & dir : cases) {
        std::string problem;
        bool skip = false;
        try {
            const Model model = load_model(dir + "/model.onnx");
            Executor ex(model);
            const auto missing = ex.missing();
            if (!missing.empty()) {
                for (const auto & m : missing) missing_ops[m]++;
                skip = true;
                problem = "missing operator " + missing[0];
            } else {
                // Inputs and outputs are numbered in graph order, skipping initializers.
                std::vector<std::string> names;
                for (const auto & in : model.graph.inputs) {
                    if (model.graph.init.count(in.name)) continue;
                    if (!in.is_tensor) fail(OMNI_ERR_UNSUPPORTED, "the runner feeds tensors only, not sequences, maps or optionals");
                    names.push_back(in.name);
                }
                for (const auto & o : model.graph.outputs) {
                    if (!o.is_tensor) fail(OMNI_ERR_UNSUPPORTED, "the runner compares tensors only, not sequences, maps or optionals");
                }
                for (const auto & set : entries(dir)) {
                    if (set.compare(0, 14, "test_data_set_") != 0) continue;
                    std::map<std::string, Tensor> feeds;
                    for (size_t i = 0; i < names.size(); i++) {
                        const std::string p = dir + "/" + set + "/input_" + std::to_string(i) + ".pb";
                        if (exists(p)) feeds[names[i]] = read_tensor(p);
                    }
                    const auto out = ex.run(feeds);
                    if (timing > 0) {
                        const auto t0 = std::chrono::steady_clock::now();
                        for (int k = 0; k < timing; k++) ex.run(feeds);
                        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / timing;
                        const size_t slash = dir.find_last_of('/');
                        printf("TIME %s %.3f ms\n", dir.substr(slash + 1).c_str(), ms);
                    }
                    for (size_t i = 0; i < out.size() && problem.empty(); i++) {
                        const std::string p = dir + "/" + set + "/output_" + std::to_string(i) + ".pb";
                        if (exists(p)) problem = differs(out[i], read_tensor(p));
                        if (!problem.empty()) problem = "output " + model.graph.outputs[i].name + ": " + problem;
                    }
                }
            }
        } catch (const Error & e) {
            problem = e.what();
            skip = e.status == OMNI_ERR_UNSUPPORTED;
        } catch (const std::exception & e) {
            problem = e.what();
        }
        if (problem.empty()) {
            passed++;
        } else {
            (skip ? unsupported : failed)++;
            if (verbose || !skip) {
                const size_t slash = dir.find_last_of('/');
                printf("%s %s: %s\n", skip ? "SKIP" : "FAIL", dir.substr(slash + 1).c_str(), problem.c_str());
            }
        }
    }
    printf("%zu tests: %d passed, %d failed, %d unsupported\n", cases.size(), passed, failed, unsupported);
    for (const auto & m : missing_ops) printf("  missing %s (%d)\n", m.first.c_str(), m.second);
    return failed ? 1 : 0;
}
