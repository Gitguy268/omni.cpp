// Internal C++ types shared by the core and the engines.
// SPDX-License-Identifier: MIT
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "omni.h"

namespace omni {

using json = nlohmann::json;

struct Error : std::runtime_error {
    omni_status status;
    Error(omni_status s, const std::string & msg) : std::runtime_error(msg), status(s) {}
};

[[noreturn]] inline void fail(omni_status status, const std::string & msg) {
    throw Error(status, msg);
}

struct Value {
    int                  kind = OMNI_TEXT;
    std::string          name;
    std::vector<uint8_t> data;
    int                  width = 0, height = 0, channels = 0, frames = 0;
    int                  sample_rate = 0;
    float                fps = 0;
    int                  dtype = 0;
    std::vector<int64_t> shape;

    std::string str() const { return std::string(data.begin(), data.end()); }

    static Value text(const std::string & s, const std::string & name = "") {
        Value v;
        v.name = name;
        v.data.assign(s.begin(), s.end());
        return v;
    }
    static Value json_value(const json & j, const std::string & name = "") {
        Value v = text(j.dump(-1, ' ', false, json::error_handler_t::replace), name);
        v.kind = OMNI_JSON;
        return v;
    }
};

struct Request {
    std::string        task;
    std::vector<Value> inputs;
    json               options = json::object();

    // Option lookup that reports the key when the type is wrong.
    template <typename T>
    T opt(const char * key, T fallback) const {
        auto it = options.find(key);
        if (it == options.end() || it->is_null()) {
            return fallback;
        }
        try {
            return it->get<T>();
        } catch (const json::exception &) {
            fail(OMNI_ERR_ARGUMENT, std::string("option \"") + key + "\" has the wrong type");
        }
    }
    std::string opt_str(const char * key, const char * fallback = "") const {
        return opt<std::string>(key, fallback);
    }

    // All text inputs joined by newlines.
    std::string text() const {
        std::string out;
        for (const auto & v : inputs) {
            if (v.kind == OMNI_TEXT) {
                out += (out.empty() ? "" : "\n") + v.str();
            }
        }
        return out;
    }
};

struct Response {
    std::vector<Value> outputs;
    json               meta = json::object();
};

// Streaming output and cancellation for one run.
class Sink {
public:
    Sink(omni_event_fn fn, void * user, std::atomic<bool> * cancel) : fn_(fn), user_(user), cancel_(cancel) {}

    void token(const std::string & piece);
    void progress(int64_t done, int64_t total, const char * stage);
    void audio(const float * pcm, size_t n_samples, int channels, int sample_rate);

    bool cancelled() const { return cancel_->load(std::memory_order_relaxed); }
    void check() const {
        if (cancelled()) {
            fail(OMNI_ERR_CANCELLED, "cancelled");
        }
    }

private:
    void send(const omni_event & ev);
    omni_event_fn       fn_;
    void *              user_;
    std::atomic<bool> * cancel_;
};

class Engine {
public:
    virtual ~Engine() = default;
    // {"engine": "...", "tasks": [...], ...}
    virtual json info() const = 0;
    virtual void run(const Request & req, Response & res, Sink & sink) = 0;
};

// Engine factories. Each throws omni::Error.
std::unique_ptr<Engine> make_llama_engine(const std::string & path, const json & options, const json & probe);
std::unique_ptr<Engine> make_diffusion_engine(const std::string & path, const json & options, const json & probe);
std::unique_ptr<Engine> make_whisper_engine(const std::string & path, const json & options, const json & probe);
std::unique_ptr<Engine> make_onnx_engine(const std::string & path, const json & options, const json & probe);

std::unique_ptr<Engine> make_coreml_engine(const std::string & path, const json & options, const json & probe);

#ifdef OMNI_HAS_COREML
bool has_neural_engine();
#else
inline bool has_neural_engine() { return false; }
#endif
// The load option "ane". Without a Neural Engine it says so and the model runs as usual.
bool use_neural_engine(const json & options);

// Content-based format detection, see sniff.cpp.
json inspect(const std::string & path);

extern thread_local bool whisper_coreml_failed; // set while whisper.cpp loads
void log_message(int level, const std::string & text);
void install_engine_logging();

} // namespace omni
