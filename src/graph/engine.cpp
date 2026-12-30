// The static-graph path: ONNX models for vision, text, tabular data, reinforcement learning
// policies and raw tensors. Runs on omni's own executor, or on ONNX Runtime when it is installed
// and the model needs an operator omni lacks.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <numeric>
#include <sstream>

#include "../core/media.h"
#include "../core/sniff.h"
#include "exec.h"
#include "ort.h"
#include "parallel.h"
#include "tokenizer.h"
#include "values.h"

#define STB_IMAGE_RESIZE_STATIC
#define STB_IMAGE_RESIZE_IMPLEMENTATION
#include "stb_image_resize.h"

namespace omni {
namespace graph {
namespace {

json read_json_file(const std::string & path) {
    std::ifstream in(path);
    if (!in) return json();
    std::stringstream ss;
    ss << in.rdbuf();
    const json j = json::parse(ss.str(), nullptr, false);
    return j.is_discarded() ? json() : j;
}

std::vector<std::string> read_lines(const std::string & path) {
    std::vector<std::string> out;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        out.push_back(line);
    }
    return out;
}

json shape_json(const ValueInfo & v) {
    json s = json::array();
    for (size_t i = 0; i < v.shape.size(); i++) {
        if (v.shape[i] >= 0) s.push_back(v.shape[i]);
        else s.push_back(v.dim_names[i].empty() ? json("?") : json(v.dim_names[i]));
    }
    return s;
}

} // namespace

Value to_value(const Tensor & t, const std::string & name) {
    Value v;
    v.kind  = OMNI_TENSOR;
    v.name  = name;
    v.dtype = t.dtype;
    v.shape = t.shape;
    if (t.dtype == STRING) {
        for (const auto & s : *t.strs) {
            v.data.insert(v.data.end(), s.begin(), s.end());
            v.data.push_back(0);
        }
    } else if (t.dtype == SEQUENCE) {
        fail(OMNI_ERR_UNSUPPORTED, "output \"" + name + "\" is a sequence; use a model that returns tensors");
    } else {
        v.data.assign(t.raw(), t.raw() + t.bytes());
    }
    return v;
}

Tensor from_value(const Value & v) {
    if (v.dtype == STRING) {
        Tensor t = Tensor::make(STRING, v.shape);
        size_t at_byte = 0;
        for (auto & s : *t.strs) {
            const auto end = std::find(v.data.begin() + long(at_byte), v.data.end(), uint8_t(0));
            s.assign(v.data.begin() + long(at_byte), end);
            at_byte = size_t(end - v.data.begin()) + 1;
            if (at_byte > v.data.size() + 1) fail(OMNI_ERR_ARGUMENT, "string tensor has too few strings");
        }
        return t;
    }
    Tensor t = Tensor::make(v.dtype ? v.dtype : FLOAT, v.shape);
    if (t.bytes() != v.data.size()) fail(OMNI_ERR_ARGUMENT, "tensor \"" + v.name + "\" data does not match its shape");
    if (!v.data.empty()) memcpy(t.raw(), v.data.data(), v.data.size());
    return t;
}

static int dtype_from_name(const std::string & n) {
    static const std::map<std::string, int> names = {
        {"float", FLOAT}, {"float32", FLOAT}, {"double", DOUBLE}, {"float64", DOUBLE}, {"float16", FLOAT16},
        {"int64", INT64}, {"int32", INT32}, {"int16", INT16}, {"int8", INT8}, {"uint8", UINT8}, {"bool", BOOL},
        {"string", STRING}, {"uint16", UINT16}, {"uint32", UINT32}, {"uint64", UINT64}};
    auto it = names.find(n);
    if (it == names.end()) fail(OMNI_ERR_ARGUMENT, "unknown dtype " + n);
    return it->second;
}

Tensor tensor_from_json(const json & j, int dtype_hint) {
    json data = j;
    std::vector<int64_t> shape;
    int dtype = dtype_hint ? dtype_hint : FLOAT;
    if (j.is_object()) {
        if (!j.contains("data")) fail(OMNI_ERR_ARGUMENT, "tensor objects need \"data\"");
        data = j["data"];
        if (j.contains("dtype")) dtype = dtype_from_name(j["dtype"]);
        if (j.contains("shape")) shape = j["shape"].get<std::vector<int64_t>>();
    }
    std::vector<json> flat;
    std::vector<int64_t> nested_shape;
    std::function<void(const json &, size_t)> walk = [&](const json & x, size_t depth) {
        if (x.is_array()) {
            if (depth >= nested_shape.size()) nested_shape.push_back(int64_t(x.size()));
            else if (nested_shape[depth] != int64_t(x.size())) fail(OMNI_ERR_ARGUMENT, "ragged nested list");
            for (const auto & e : x) walk(e, depth + 1);
        } else {
            flat.push_back(x);
        }
    };
    walk(data, 0);
    if (shape.empty() && data.is_array()) shape = nested_shape;
    if (!data.is_array()) shape = {};
    if (element_count(shape) != int64_t(flat.size())) fail(OMNI_ERR_ARGUMENT, "tensor data does not match its shape");
    Tensor t = Tensor::make(dtype, shape);
    for (size_t i = 0; i < flat.size(); i++) {
        if (dtype == STRING) {
            (*t.strs)[i] = flat[i].is_string() ? flat[i].get<std::string>() : flat[i].dump();
        } else if (!flat[i].is_number() && !flat[i].is_boolean()) {
            fail(OMNI_ERR_ARGUMENT, "tensor values must be numbers");
        } else {
            const double v = flat[i].is_boolean() ? (flat[i].get<bool>() ? 1 : 0) : flat[i].get<double>();
            with_type(dtype, [&](auto tag) { t.ptr<decltype(tag)>()[i] = convert<decltype(tag)>(v); });
        }
    }
    return t;
}

namespace {

// Numbers separated by spaces, commas or semicolons; one row per line.
std::vector<std::vector<std::string>> parse_csv(const std::string & text, char sep) {
    std::vector<std::vector<std::string>> rows;
    std::vector<std::string> row;
    std::string cell;
    bool quoted = false;
    for (size_t i = 0; i <= text.size(); i++) {
        const char ch = i < text.size() ? text[i] : '\n';
        if (quoted) {
            if (ch == '"' && i + 1 < text.size() && text[i + 1] == '"') {
                cell += '"';
                i++;
            } else if (ch == '"') {
                quoted = false;
            } else {
                cell += ch;
            }
        } else if (ch == '"') {
            quoted = true;
        } else if (ch == sep || ch == '\n') {
            while (!cell.empty() && (cell.back() == '\r' || cell.back() == ' ')) cell.pop_back();
            while (!cell.empty() && cell.front() == ' ') cell.erase(0, 1);
            row.push_back(cell);
            cell.clear();
            if (ch == '\n') {
                if (!(row.size() == 1 && row[0].empty())) rows.push_back(row);
                row.clear();
            }
        } else {
            cell += ch;
        }
    }
    return rows;
}

bool is_number(const std::string & s) {
    if (s.empty()) return false;
    char * end = nullptr;
    strtod(s.c_str(), &end);
    return end && *end == 0;
}

std::vector<double> parse_numbers(const std::string & text) {
    std::vector<double> out;
    std::string cell;
    for (size_t i = 0; i <= text.size(); i++) {
        const char ch = i < text.size() ? text[i] : ' ';
        if (ch == ' ' || ch == ',' || ch == ';' || ch == '\n' || ch == '\t' || ch == '[' || ch == ']') {
            if (!cell.empty()) {
                if (!is_number(cell)) fail(OMNI_ERR_ARGUMENT, "\"" + cell + "\" is not a number");
                out.push_back(strtod(cell.c_str(), nullptr));
            }
            cell.clear();
        } else {
            cell += ch;
        }
    }
    return out;
}

std::vector<double> softmax(const std::vector<double> & v) {
    std::vector<double> out(v.size());
    const double hi = v.empty() ? 0 : *std::max_element(v.begin(), v.end());
    double sum = 0;
    for (size_t i = 0; i < v.size(); i++) sum += out[i] = std::exp(v[i] - hi);
    for (double & x : out) x /= sum;
    return out;
}

bool looks_like_probabilities(const std::vector<double> & v) {
    double sum = 0;
    for (double x : v) {
        if (x < 0 || x > 1) return false;
        sum += x;
    }
    return std::fabs(sum - 1) < 1e-3;
}

class OnnxEngine : public Engine {
public:
    OnnxEngine(const std::string & path, const json & options) : path_(path), dir_(dir_name(path)) {
        const int threads = options.value("threads", 0);
        if (threads > 0) set_num_threads(threads);
        model_ = std::make_unique<Model>(load_model(path));
        if (!model_->functions.empty()) {
            missing_.push_back("local functions (" + model_->functions[0] + ")");
        }
        exec_ = std::make_unique<Executor>(*model_);
        for (const auto & m : exec_->missing()) missing_.push_back(m);

        const bool allow_ort = !options.value("no_ort", false);
        // Only ONNX Runtime can reach the Neural Engine.
        ane_ = allow_ort && use_neural_engine(options);
        const bool want_ort = options.value("use_ort", false) || ane_;
        if ((want_ort || !missing_.empty()) && allow_ort) {
            std::string why;
            ort_.reset(ort_open(path, threads, ane_ ? model_.get() : nullptr, why));
            if (!ort_ && want_ort) fail(OMNI_ERR_LOAD, "ONNX Runtime: " + why);
            ort_note_ = why;
        }
        if (!missing_.empty() && !ort_) {
            std::string list;
            for (const auto & m : missing_) list += (list.empty() ? "" : ", ") + m;
            fail(OMNI_ERR_UNSUPPORTED, "this model needs operators omni does not have yet: " + list +
                                           (allow_ort ? ". Installing ONNX Runtime (brew install onnxruntime) lets omni hand it over" +
                                                            (ort_note_.empty() ? std::string() : " (" + ort_note_ + ")")
                                                      : ""));
        }

        // Labels and preprocessing come from files next to the model, like Hugging Face exports.
        config_ = read_json_file(dir_ + "/config.json");
        preprocess_ = read_json_file(dir_ + "/preprocessor_config.json");
        const std::string labels_path = options.value("labels", std::string());
        if (!labels_path.empty()) {
            if (labels_path.size() > 5 && labels_path.compare(labels_path.size() - 5, 5, ".json") == 0) {
                const json j = read_json_file(labels_path);
                if (j.is_array()) for (const auto & l : j) labels_.push_back(l.is_string() ? l.get<std::string>() : l.dump());
                else if (j.is_object()) load_id2label(j.contains("id2label") ? j["id2label"] : j);
            } else {
                labels_ = read_lines(labels_path);
            }
            if (labels_.empty()) fail(OMNI_ERR_IO, "no labels in " + labels_path);
        } else if (config_.is_object() && config_.contains("id2label")) {
            load_id2label(config_["id2label"]);
        } else if (file_exists(dir_ + "/labels.txt")) {
            labels_ = read_lines(dir_ + "/labels.txt");
        }
        std::string vocab = options.value("vocab", std::string());
        if (vocab.empty() && file_exists(dir_ + "/vocab.txt")) vocab = dir_ + "/vocab.txt";
        if (!vocab.empty()) {
            const json tc = read_json_file(dir_ + "/tokenizer_config.json");
            const bool lower = tc.is_object() ? tc.value("do_lower_case", true) : true;
            if (!tokenizer_.load(vocab, lower)) fail(OMNI_ERR_IO, "cannot read the vocabulary " + vocab);
        }
        for (const auto & in : model_->graph.inputs) {
            if (!model_->graph.init.count(in.name)) inputs_.push_back(in);
        }
    }

    json info() const override {
        json in = json::array(), out = json::array();
        for (const auto & v : inputs_) in.push_back({{"name", v.name}, {"dtype", dtype_name(v.dtype)}, {"shape", shape_json(v)}});
        for (const auto & v : model_->graph.outputs) {
            out.push_back({{"name", v.name}, {"dtype", v.is_tensor ? dtype_name(v.dtype) : "non-tensor"}, {"shape", shape_json(v)}});
        }
        json opsets = json::object();
        for (const auto & o : model_->opsets) opsets[o.first.empty() ? "ai.onnx" : o.first] = o.second;
        json j = {{"engine", "onnx"}, {"backend", backend()}, {"tasks", tasks()}, {"inputs", in},
                  {"outputs", out}, {"opsets", opsets}, {"nodes", model_->graph.nodes.size()},
                  {"producer", model_->producer}};
        if (!missing_.empty()) j["missing_operators"] = missing_;
        if (!labels_.empty()) j["labels"] = labels_.size();
        if (tokenizer_.loaded()) j["tokenizer"] = "wordpiece";
        return j;
    }

    void run(const Request & req, Response & res, Sink & sink) override {
        const auto start = std::chrono::steady_clock::now();
        exec_->set_cancel_check([&] { sink.check(); });
        const std::string task = req.task.empty() ? guess_task(req) : req.task;
        const auto offered = tasks();
        if (std::find(offered.begin(), offered.end(), task) == offered.end()) {
            std::string list;
            for (const auto & t : offered) list += (list.empty() ? "" : ", ") + t;
            fail(OMNI_ERR_UNSUPPORTED, "this ONNX model cannot do \"" + task + "\" (it offers: " + list + ")");
        }
        if (task == "tensor") run_tensor(req, res);
        else if (task == "classify") run_classify(req, res);
        else if (task == "detect") run_detect(req, res);
        else if (task == "embed") run_embed(req, res);
        else if (task == "tabular") run_tabular(req, res);
        else if (task == "policy") run_policy(req, res);
        res.meta["task"]     = task;
        res.meta["backend"]  = backend();
        res.meta["total_ms"] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    }

private:
    const char * backend() const { return ane_ ? "onnxruntime with coreml" : ort_ ? "onnxruntime" : "omni"; }

    void load_id2label(const json & j) {
        if (!j.is_object()) return;
        size_t n = 0;
        for (auto it = j.begin(); it != j.end(); ++it) n = std::max<size_t>(n, size_t(atoll(it.key().c_str())) + 1);
        if (n > 1000000) return;
        labels_.assign(n, "");
        for (auto it = j.begin(); it != j.end(); ++it) {
            labels_[size_t(atoll(it.key().c_str()))] = it.value().is_string() ? it.value().get<std::string>() : it.value().dump();
        }
    }

    bool has_input(const char * name) const {
        return std::any_of(inputs_.begin(), inputs_.end(), [&](const ValueInfo & v) { return v.name == name; });
    }
    bool has_output(const char * name) const {
        const auto & o = model_->graph.outputs;
        return std::any_of(o.begin(), o.end(), [&](const ValueInfo & v) { return v.name == name; });
    }
    bool uses_ml() const { return model_->opsets.count("ai.onnx.ml") > 0; }

    // A single image input, [N, 3, H, W] or [N, H, W, 3].
    const ValueInfo * image_input() const {
        if (has_input("pixel_values")) {
            for (const auto & v : inputs_) if (v.name == "pixel_values") return &v;
        }
        if (inputs_.size() != 1) return nullptr;
        const ValueInfo & v = inputs_[0];
        if (v.shape.size() != 4 || (v.dtype != FLOAT && v.dtype != UINT8 && v.dtype != FLOAT16)) return nullptr;
        return v.shape[1] == 3 || v.shape[3] == 3 || v.shape[1] == 1 ? &v : nullptr;
    }

    std::vector<std::string> tasks() const {
        std::vector<std::string> t;
        if (has_input("input_ids")) {
            if (tokenizer_.loaded()) {
                if (has_output("logits") && !labels_.empty()) t.push_back("classify");
                else t.push_back("embed");
            }
        } else if (image_input()) {
            if (has_output("pred_boxes") || (model_->graph.outputs.size() == 1 && detector_shape())) t.push_back("detect");
            else t.push_back("classify");
        } else if (uses_ml() || (inputs_.size() > 1 && std::all_of(inputs_.begin(), inputs_.end(), [](const ValueInfo & v) {
                                     return v.shape.size() == 2 && (v.shape[1] == 1 || v.shape[1] < 0);
                                 }))) {
            t.push_back("tabular");
        } else if (inputs_.size() == 1 && inputs_[0].shape.size() <= 2 && !inputs_[0].shape.empty() &&
                   inputs_[0].shape.back() > 0 && inputs_[0].shape.back() <= 512) {
            t.push_back("policy");
            t.push_back("tabular");
        }
        t.push_back("tensor");
        return t;
    }

    // YOLO-style single output: [1, 4 + classes, boxes] or [1, boxes, 5 + classes].
    bool detector_shape() const {
        const auto & s = model_->graph.outputs[0].shape;
        return s.size() == 3 && ((s[1] > 4 && s[1] < 512 && (s[2] < 0 || s[2] > s[1])) || (s[2] > 5 && s[2] < 512 && s[1] > s[2]));
    }

    std::string guess_task(const Request & req) const {
        const auto t = tasks();
        bool has_json = false;
        for (const auto & v : req.inputs) has_json |= v.kind == OMNI_JSON || v.kind == OMNI_TENSOR;
        if (has_json) return "tensor";
        return t.front();
    }

    std::vector<Tensor> execute(const std::map<std::string, Tensor> & feeds) {
        if (ort_) return ort_run(*ort_, feeds, *model_);
        return exec_->run(feeds);
    }

    Tensor fit_dtype(Tensor t, const ValueInfo & v) const {
        return v.dtype && v.dtype != t.dtype && t.dtype != STRING ? cast(t, v.dtype) : t;
    }

    void run_tensor(const Request & req, Response & res) {
        std::map<std::string, Tensor> feeds;
        size_t next = 0;
        auto add = [&](std::string name, Tensor t) {
            if (name.empty()) {
                if (next >= inputs_.size()) fail(OMNI_ERR_ARGUMENT, "more tensors than the model has inputs");
                name = inputs_[next++].name;
            }
            const auto it = std::find_if(inputs_.begin(), inputs_.end(), [&](const ValueInfo & v) { return v.name == name; });
            if (it == inputs_.end()) fail(OMNI_ERR_ARGUMENT, "the model has no input named \"" + name + "\"");
            feeds[name] = fit_dtype(std::move(t), *it);
        };
        for (const auto & v : req.inputs) {
            if (v.kind == OMNI_TENSOR) {
                add(v.name, from_value(v));
            } else if (v.kind == OMNI_JSON || v.kind == OMNI_TEXT) {
                const json j = json::parse(v.str(), nullptr, false);
                if (j.is_discarded()) fail(OMNI_ERR_ARGUMENT, "tensor input must be JSON");
                if (j.is_object() && !j.contains("data")) {
                    for (auto it = j.begin(); it != j.end(); ++it) {
                        const auto in = std::find_if(inputs_.begin(), inputs_.end(), [&](const ValueInfo & x) { return x.name == it.key(); });
                        add(it.key(), tensor_from_json(it.value(), in == inputs_.end() ? 0 : in->dtype));
                    }
                } else {
                    add("", tensor_from_json(j, next < inputs_.size() ? inputs_[next].dtype : 0));
                }
            }
        }
        const auto out = execute(feeds);
        for (size_t i = 0; i < out.size(); i++) {
            if (out[i].is_sequence()) {
                res.meta["skipped_outputs"].push_back(model_->graph.outputs[i].name); // maps and sequences
                continue;
            }
            res.outputs.push_back(to_value(out[i], model_->graph.outputs[i].name));
        }
    }

    // Resizes and normalizes an image into the model's input layout.
    struct Prepared {
        Tensor tensor;
        int    width = 0, height = 0;   // original
        float  scale_x = 1, scale_y = 1; // model pixels per original pixel
    };

    Prepared prepare_image(const Value & input, const ValueInfo & spec, bool crop, const Request & req) const {
        const Value rgb = media::to_rgb(input);
        const bool nhwc = spec.shape[3] == 3 && spec.shape[1] != 3;
        const int channels = nhwc ? 3 : int(spec.shape[1] == 1 ? 1 : 3);
        int64_t H = nhwc ? spec.shape[1] : spec.shape[2], W = nhwc ? spec.shape[2] : spec.shape[3];
        int target = 224;
        if (preprocess_.is_object() && preprocess_.contains("size")) {
            const json & s = preprocess_["size"];
            if (s.is_number()) target = s.get<int>();
            else if (s.is_object() && s.contains("shortest_edge")) target = s["shortest_edge"].get<int>();
            else if (s.is_object() && s.contains("height")) target = s["height"].get<int>();
        }
        target = req.opt("size", target);
        if (target < 8 || target > 4096) fail(OMNI_ERR_ARGUMENT, "size must be between 8 and 4096");
        int out_w, out_h;
        if (H > 0 && W > 0) {
            out_w = int(W);
            out_h = int(H);
        } else {
            // Dynamic size: keep the aspect ratio with the short side at the target.
            const double s = double(target) / std::min(rgb.width, rgb.height);
            out_w = std::max(1, int(std::lround(rgb.width * s)));
            out_h = std::max(1, int(std::lround(rgb.height * s)));
            const int longest = preprocess_.is_object() && preprocess_.contains("size") && preprocess_["size"].is_object()
                                    ? preprocess_["size"].value("longest_edge", 1333) : 1333;
            if (std::max(out_w, out_h) > longest) {
                const double k = double(longest) / std::max(out_w, out_h);
                out_w = std::max(1, int(out_w * k));
                out_h = std::max(1, int(out_h * k));
            }
        }
        // Classifiers see a center crop of an image resized a little larger (ImageNet convention).
        int src_x = 0, src_y = 0, src_w = rgb.width, src_h = rgb.height;
        if (crop && H > 0 && W > 0) {
            const double s = std::max(double(out_w) / rgb.width, double(out_h) / rgb.height) / req.opt("crop", 0.875);
            src_w = std::min(rgb.width, int(std::lround(out_w / s)));
            src_h = std::min(rgb.height, int(std::lround(out_h / s)));
            src_x = (rgb.width - src_w) / 2;
            src_y = (rgb.height - src_h) / 2;
        }
        std::vector<uint8_t> resized(size_t(out_w) * out_h * 3);
        const uint8_t * src = rgb.data.data() + (size_t(src_y) * rgb.width + src_x) * 3;
        if (src_w == out_w && src_h == out_h) {
            // stbir's default filter softens an image even at 1:1.
            for (int y = 0; y < out_h; y++) std::copy_n(src + size_t(y) * rgb.width * 3, size_t(out_w) * 3, resized.data() + size_t(y) * out_w * 3);
        } else {
            stbir_resize_uint8(src, src_w, src_h, rgb.width * 3, resized.data(), out_w, out_h, out_w * 3, 3);
        }

        std::vector<float> mean = {0.485f, 0.456f, 0.406f}, std_dev = {0.229f, 0.224f, 0.225f};
        float rescale = 1.0f / 255.0f;
        if (preprocess_.is_object()) {
            if (preprocess_.contains("image_mean")) mean = preprocess_["image_mean"].get<std::vector<float>>();
            if (preprocess_.contains("image_std")) std_dev = preprocess_["image_std"].get<std::vector<float>>();
            if (preprocess_.contains("rescale_factor")) rescale = preprocess_["rescale_factor"].get<float>();
        }
        if (req.options.contains("mean")) mean = req.options["mean"].get<std::vector<float>>();
        if (req.options.contains("std")) std_dev = req.options["std"].get<std::vector<float>>();
        if (req.opt("raw_pixels", false) || spec.dtype == UINT8) {
            mean = {0, 0, 0};
            std_dev = {1, 1, 1};
            rescale = spec.dtype == UINT8 ? 1.0f : 1.0f / 255.0f;
        }
        if (mean.size() < 3 || std_dev.size() < 3) fail(OMNI_ERR_ARGUMENT, "mean and std need three values");

        std::vector<float> px(size_t(out_w) * out_h * channels);
        for (int y = 0; y < out_h; y++) {
            for (int x = 0; x < out_w; x++) {
                for (int ch = 0; ch < channels; ch++) {
                    const size_t from = (size_t(y) * out_w + x) * 3;
                    const float v = channels == 1 ? (resized[from] * 0.299f + resized[from + 1] * 0.587f + resized[from + 2] * 0.114f)
                                                  : resized[from + ch];
                    const float n = (v * rescale - mean[size_t(ch)]) / std_dev[size_t(ch)];
                    const size_t to = nhwc ? (size_t(y) * out_w + x) * channels + ch : (size_t(ch) * out_h + y) * out_w + x;
                    px[to] = spec.dtype == UINT8 ? v : n;
                }
            }
        }
        Prepared p;
        const std::vector<int64_t> shape = nhwc ? std::vector<int64_t>{1, out_h, out_w, channels}
                                                : std::vector<int64_t>{1, channels, out_h, out_w};
        p.tensor  = from_vector<float>(px, shape, spec.dtype ? spec.dtype : FLOAT);
        p.width   = rgb.width;
        p.height  = rgb.height;
        p.scale_x = float(out_w) / rgb.width;
        p.scale_y = float(out_h) / rgb.height;
        return p;
    }

    const Value & first_image(const Request & req) const {
        for (const auto & v : req.inputs) {
            if (media::type_of(v) == media::Type::image) return v;
        }
        fail(OMNI_ERR_ARGUMENT, "give an image (PNG, JPEG, BMP or GIF)");
    }

    std::string label(size_t i) const {
        return i < labels_.size() && !labels_[i].empty() ? labels_[i] : std::to_string(i);
    }

    json ranked(std::vector<double> scores, int top) const {
        if (!looks_like_probabilities(scores)) scores = softmax(scores);
        std::vector<size_t> order(scores.size());
        std::iota(order.begin(), order.end(), 0);
        const size_t k = std::min(order.size(), size_t(std::max(1, top)));
        std::partial_sort(order.begin(), order.begin() + long(k), order.end(), [&](size_t a, size_t b) { return scores[a] > scores[b]; });
        json out = json::array();
        for (size_t i = 0; i < k; i++) out.push_back({{"label", label(order[i])}, {"index", order[i]}, {"score", scores[order[i]]}});
        return out;
    }

    void run_classify(const Request & req, Response & res) {
        const int top = req.opt("top", 5);
        json results = json::array();
        if (has_input("input_ids")) {
            for (const auto & v : req.inputs) {
                if (v.kind != OMNI_TEXT) continue;
                const auto out = execute(text_feeds(v.str()));
                results.push_back({{"text", v.str()}, {"top", ranked(to_vector<double>(out[0]), top)}});
            }
            if (results.empty()) fail(OMNI_ERR_ARGUMENT, "give a text to classify");
        } else {
            const ValueInfo & spec = *image_input();
            Prepared p = prepare_image(first_image(req), spec, true, req);
            const auto out = execute({{spec.name, p.tensor}});
            const Tensor & logits = out[0];
            const int64_t n = logits.size();
            if (n == 0) fail(OMNI_ERR_RUN, "the model returned no scores");
            results.push_back({{"top", ranked(to_vector<double>(logits), top)}});
            if (labels_.empty()) res.meta["note"] = "no labels found: pass --labels labels.txt (one per line)";
        }
        res.outputs.push_back(Value::json_value(results.size() == 1 ? results[0] : results, "classes"));
    }

    void run_detect(const Request & req, Response & res) {
        const ValueInfo & spec = *image_input();
        const Prepared p = prepare_image(first_image(req), spec, false, req);
        const double threshold = req.opt("threshold", 0.5);
        std::map<std::string, Tensor> feeds = {{spec.name, p.tensor}};
        if (has_input("pixel_mask")) {
            Tensor mask = Tensor::make(INT64, {1, p.tensor.shape[2], p.tensor.shape[3]});
            std::fill(mask.ptr<int64_t>(), mask.ptr<int64_t>() + mask.size(), int64_t(1));
            feeds["pixel_mask"] = mask;
        }
        const auto out = execute(feeds);
        struct Box { float x1, y1, x2, y2, score; size_t cls; };
        std::vector<Box> boxes;
        const float in_w = float(p.width) * p.scale_x, in_h = float(p.height) * p.scale_y;
        if (has_output("pred_boxes")) {
            // DETR family: class logits (last class is "no object") and normalized center boxes.
            size_t li = 0, bi = 1;
            for (size_t i = 0; i < model_->graph.outputs.size(); i++) {
                if (model_->graph.outputs[i].name == "logits") li = i;
                if (model_->graph.outputs[i].name == "pred_boxes") bi = i;
            }
            const auto logits = to_vector<double>(out[li]);
            const auto pb = to_vector<double>(out[bi]);
            if (out[li].rank() != 3 || out[bi].rank() != 3) fail(OMNI_ERR_RUN, "unexpected detector outputs");
            const int64_t Q = out[li].shape[1], C = out[li].shape[2];
            for (int64_t q = 0; q < Q; q++) {
                const std::vector<double> prob = softmax(std::vector<double>(logits.begin() + q * C, logits.begin() + (q + 1) * C));
                const size_t best = size_t(std::max_element(prob.begin(), prob.end() - 1) - prob.begin());
                if (prob[best] < threshold) continue;
                const double cx = pb[size_t(q * 4)], cy = pb[size_t(q * 4 + 1)], w = pb[size_t(q * 4 + 2)], h = pb[size_t(q * 4 + 3)];
                boxes.push_back({float((cx - w / 2) * p.width), float((cy - h / 2) * p.height), float((cx + w / 2) * p.width),
                                 float((cy + h / 2) * p.height), float(prob[best]), best});
            }
        } else {
            // YOLO family: boxes in input pixels, then non-maximum suppression.
            const Tensor & t = out[0];
            const auto v = to_vector<float>(t);
            const bool channels_first = t.shape[1] < t.shape[2];
            const int64_t n = channels_first ? t.shape[2] : t.shape[1], f = channels_first ? t.shape[1] : t.shape[2];
            const bool objectness = !channels_first; // YOLOv5 rows: x, y, w, h, objectness, classes
            const int64_t first_class = objectness ? 5 : 4;
            auto get = [&](int64_t box, int64_t field) { return channels_first ? v[size_t(field * n + box)] : v[size_t(box * f + field)]; };
            std::vector<Box> all;
            for (int64_t b = 0; b < n; b++) {
                size_t best = 0;
                float score = -1;
                for (int64_t k = first_class; k < f; k++) {
                    if (get(b, k) > score) {
                        score = get(b, k);
                        best = size_t(k - first_class);
                    }
                }
                if (objectness) score *= get(b, 4);
                if (score < threshold) continue;
                const float cx = get(b, 0), cy = get(b, 1), w = get(b, 2), h = get(b, 3);
                all.push_back({(cx - w / 2) / p.scale_x, (cy - h / 2) / p.scale_y, (cx + w / 2) / p.scale_x, (cy + h / 2) / p.scale_y, score, best});
            }
            std::sort(all.begin(), all.end(), [](const Box & a, const Box & b) { return a.score > b.score; });
            const float iou_limit = req.opt("iou", 0.45f);
            for (const Box & a : all) {
                bool keep = true;
                for (const Box & b : boxes) {
                    if (a.cls != b.cls) continue;
                    const float iw = std::max(0.0f, std::min(a.x2, b.x2) - std::max(a.x1, b.x1));
                    const float ih = std::max(0.0f, std::min(a.y2, b.y2) - std::max(a.y1, b.y1));
                    const float inter = iw * ih, uni = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
                    if (uni > 0 && inter / uni > iou_limit) keep = false;
                }
                if (keep) boxes.push_back(a);
            }
        }
        (void) in_w;
        (void) in_h;
        std::sort(boxes.begin(), boxes.end(), [](const Box & a, const Box & b) { return a.score > b.score; });
        json list = json::array();
        for (const Box & b : boxes) {
            auto clampf = [](float v, float hi) { return std::max(0.0f, std::min(v, hi)); };
            list.push_back({{"label", label(b.cls)}, {"score", b.score},
                            {"box", {clampf(b.x1, float(p.width)), clampf(b.y1, float(p.height)),
                                     clampf(b.x2, float(p.width)), clampf(b.y2, float(p.height))}}});
        }
        res.outputs.push_back(Value::json_value({{"width", p.width}, {"height", p.height}, {"objects", list}}, "objects"));
    }

    std::map<std::string, Tensor> text_feeds(const std::string & text) const {
        const auto ids = tokenizer_.encode(text, size_t(std::max<int64_t>(8, max_tokens())));
        const int64_t n = int64_t(ids.size());
        std::map<std::string, Tensor> feeds;
        for (const auto & in : inputs_) {
            std::vector<int64_t> v;
            if (in.name == "input_ids") v = ids;
            else if (in.name == "attention_mask") v.assign(size_t(n), 1);
            else if (in.name == "token_type_ids") v.assign(size_t(n), 0);
            else fail(OMNI_ERR_UNSUPPORTED, "unknown text model input \"" + in.name + "\"");
            feeds[in.name] = fit_dtype(from_vector<int64_t>(v, {1, n}), in);
        }
        return feeds;
    }

    int64_t max_tokens() const {
        if (config_.is_object() && config_.contains("max_position_embeddings")) return config_["max_position_embeddings"].get<int64_t>();
        return 512;
    }

    void run_embed(const Request & req, Response & res) {
        std::vector<float> all;
        int64_t dim = 0, count = 0;
        for (const auto & v : req.inputs) {
            if (v.kind != OMNI_TEXT) continue;
            const auto feeds = text_feeds(v.str());
            const auto out = execute(feeds);
            const Tensor & h = out[0];
            std::vector<double> e;
            if (h.rank() == 3) { // token states: mean over the tokens
                const int64_t T = h.shape[1], D = h.shape[2];
                const auto x = to_vector<double>(h);
                e.assign(size_t(D), 0.0);
                for (int64_t t = 0; t < T; t++)
                    for (int64_t d = 0; d < D; d++) e[size_t(d)] += x[size_t(t * D + d)] / double(T);
            } else {
                e = to_vector<double>(h);
            }
            if (!req.opt("raw", false)) {
                double norm = 0;
                for (double x : e) norm += x * x;
                norm = std::sqrt(norm);
                for (double & x : e) x = norm > 0 ? x / norm : 0;
            }
            if (dim && int64_t(e.size()) != dim) fail(OMNI_ERR_RUN, "embedding size changed between texts");
            dim = int64_t(e.size());
            all.insert(all.end(), e.begin(), e.end());
            count++;
        }
        if (!count) fail(OMNI_ERR_ARGUMENT, "\"embed\" needs at least one text");
        res.outputs.push_back(to_value(from_vector<float>(all, {count, dim}), "embeddings"));
    }

    // Rows of numbers or a CSV file, matched to the model's inputs.
    void run_tabular(const Request & req, Response & res) {
        std::string text;
        for (const auto & v : req.inputs) {
            if (v.kind == OMNI_TEXT || v.kind == OMNI_FILE) text += v.str() + "\n";
        }
        if (text.find_first_not_of(" \n\r\t") == std::string::npos) fail(OMNI_ERR_ARGUMENT, "give rows of values or a CSV file");
        const char sep = text.find(',') != std::string::npos ? ',' : text.find(';') != std::string::npos ? ';' : ' ';
        auto rows = parse_csv(text, sep);
        std::vector<std::string> header;
        if (!rows.empty() && std::any_of(rows[0].begin(), rows[0].end(), [](const std::string & s) { return !is_number(s) && !s.empty(); })) {
            // A header row names the columns; the rest may still hold text categories.
            bool numeric_below = rows.size() > 1;
            if (numeric_below) {
                header = rows[0];
                rows.erase(rows.begin());
            }
        }
        if (rows.empty()) fail(OMNI_ERR_ARGUMENT, "no data rows");
        const int64_t N = int64_t(rows.size()), F = int64_t(rows[0].size());
        for (const auto & r : rows) {
            if (int64_t(r.size()) != F) fail(OMNI_ERR_ARGUMENT, "rows have different numbers of values");
        }
        auto column = [&](int64_t f, int dtype) {
            Tensor t = Tensor::make(dtype ? dtype : FLOAT, {N, 1});
            for (int64_t r = 0; r < N; r++) {
                const std::string & s = rows[size_t(r)][size_t(f)];
                if (t.dtype == STRING) {
                    (*t.strs)[size_t(r)] = s;
                } else {
                    const double v = s.empty() ? NAN : strtod(s.c_str(), nullptr);
                    if (!s.empty() && !is_number(s)) fail(OMNI_ERR_ARGUMENT, "\"" + s + "\" is not a number");
                    with_type(t.dtype, [&](auto tag) { t.ptr<decltype(tag)>()[r] = convert<decltype(tag)>(v); });
                }
            }
            return t;
        };
        std::map<std::string, Tensor> feeds;
        if (inputs_.size() == 1) {
            const ValueInfo & in = inputs_[0];
            Tensor all = Tensor::make(in.dtype ? in.dtype : FLOAT, {N, F});
            for (int64_t f = 0; f < F; f++) {
                const Tensor col = column(f, all.dtype);
                for (int64_t r = 0; r < N; r++) copy_elements(all, r * F + f, col, r, 1);
            }
            if (in.shape.size() == 2 && in.shape[1] > 0 && in.shape[1] != F) {
                fail(OMNI_ERR_ARGUMENT, "the model expects " + std::to_string(in.shape[1]) + " values per row, got " + std::to_string(F));
            }
            feeds[in.name] = all;
        } else {
            for (size_t k = 0; k < inputs_.size(); k++) {
                const ValueInfo & in = inputs_[k];
                int64_t f = int64_t(k);
                if (!header.empty()) {
                    const auto it = std::find(header.begin(), header.end(), in.name);
                    if (it == header.end()) fail(OMNI_ERR_ARGUMENT, "the CSV has no column \"" + in.name + "\"");
                    f = int64_t(it - header.begin());
                }
                if (f >= F) fail(OMNI_ERR_ARGUMENT, "not enough columns for the model's inputs");
                feeds[in.name] = column(f, in.dtype);
            }
        }
        const auto out = execute(feeds);
        // Classifiers return a label and probabilities; regressors return values.
        json result = json::array();
        const Tensor * labels = nullptr;
        const Tensor * scores = nullptr;
        for (const auto & t : out) {
            if (t.is_sequence()) continue; // ZipMap maps, when onnxruntime runs the model
            if (t.dtype == STRING || t.dtype == INT64) {
                if (!labels) labels = &t;
            } else if (!scores) {
                scores = &t;
            }
        }
        const json class_names = class_labels();
        for (int64_t r = 0; r < N; r++) {
            json row = json::object();
            if (labels) {
                row["label"] = labels->dtype == STRING ? json((*labels->strs)[size_t(r)]) : json(labels->ptr<int64_t>()[r]);
            }
            if (scores && scores->size() % std::max<int64_t>(1, N) == 0) {
                const int64_t k = scores->size() / N;
                const auto v = to_vector<double>(*scores);
                if (labels) {
                    json probs = json::object();
                    for (int64_t i = 0; i < k; i++) {
                        const std::string name = i < int64_t(class_names.size()) ? class_names[size_t(i)].get<std::string>() : std::to_string(i);
                        probs[name] = v[size_t(r * k + i)];
                    }
                    row["scores"] = probs;
                } else {
                    row["value"] = k == 1 ? json(v[size_t(r)]) : json(std::vector<double>(v.begin() + r * k, v.begin() + (r + 1) * k));
                }
            }
            result.push_back(row);
        }
        res.outputs.push_back(Value::json_value(result, "rows"));
    }

    // Class names stored in a classifier node, in score order.
    json class_labels() const {
        for (const Node & n : model_->graph.nodes) {
            if (n.domain != "ai.onnx.ml") continue;
            for (const char * k : {"classlabels_strings", "classlabels_int64s", "classlabels_ints"}) {
                auto it = n.attrs.find(k);
                if (it == n.attrs.end()) continue;
                json out = json::array();
                if (!it->second.strings.empty()) for (const auto & s : it->second.strings) out.push_back(s);
                else for (int64_t v : it->second.ints) out.push_back(std::to_string(v));
                return out;
            }
        }
        return json::array();
    }

    void run_policy(const Request & req, Response & res) {
        std::vector<double> obs;
        for (const auto & v : req.inputs) {
            if (v.kind == OMNI_TEXT || v.kind == OMNI_JSON) {
                const auto nums = parse_numbers(v.str());
                obs.insert(obs.end(), nums.begin(), nums.end());
            }
        }
        const ValueInfo & in = inputs_[0];
        const int64_t F = in.shape.back();
        if (obs.empty() || int64_t(obs.size()) % F != 0) {
            fail(OMNI_ERR_ARGUMENT, "the policy expects observations of " + std::to_string(F) + " numbers");
        }
        const int64_t N = int64_t(obs.size()) / F;
        std::vector<int64_t> shape = {N, F};
        if (in.shape.size() == 1) {
            if (N != 1) fail(OMNI_ERR_ARGUMENT, "this policy takes one observation at a time");
            shape = {F};
        }
        const auto out = execute({{in.name, fit_dtype(from_vector<double>(obs, shape), in)}});
        const auto v = to_vector<double>(out[0]);
        const int64_t A = N ? int64_t(v.size()) / N : 0;
        json rows = json::array();
        for (int64_t r = 0; r < N; r++) {
            const std::vector<double> q(v.begin() + r * A, v.begin() + (r + 1) * A);
            json row = {{"values", q}};
            if (A > 1) row["action"] = std::max_element(q.begin(), q.end()) - q.begin();
            rows.push_back(row);
        }
        res.outputs.push_back(Value::json_value(N == 1 ? rows[0] : rows, "policy"));
    }

    std::string                path_, dir_, ort_note_;
    std::unique_ptr<Model>     model_;
    std::unique_ptr<Executor>  exec_;
    std::unique_ptr<OrtModel, void (*)(OrtModel *)> ort_{nullptr, ort_close};
    std::vector<std::string>   missing_, labels_;
    bool                       ane_ = false;
    std::vector<ValueInfo>     inputs_;
    json                       config_, preprocess_;
    WordPiece                  tokenizer_;
};

} // namespace
} // namespace graph

std::unique_ptr<Engine> make_onnx_engine(const std::string & path, const json & options, const json &) {
    return std::unique_ptr<Engine>(new graph::OnnxEngine(path, options));
}

} // namespace omni
