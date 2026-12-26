// The C API: argument conversion, error capture and engine selection.
// SPDX-License-Identifier: MIT
#include <cstring>
#include <deque>
#include <mutex>

#include "internal.h"

namespace omni {

void Sink::send(const omni_event & ev) {
    if (fn_ && fn_(&ev, user_) != 0) {
        cancel_->store(true);
    }
}

void Sink::token(const std::string & piece) {
    omni_event ev{};
    ev.type       = OMNI_EVENT_TOKEN;
    ev.value.kind = OMNI_TEXT;
    ev.value.data = piece.data();
    ev.value.size = piece.size();
    send(ev);
}

void Sink::progress(int64_t done, int64_t total, const char * stage) {
    omni_event ev{};
    ev.type  = OMNI_EVENT_PROGRESS;
    ev.done  = done;
    ev.total = total;
    ev.stage = stage;
    send(ev);
}

void Sink::audio(const float * pcm, size_t n_samples, int channels, int sample_rate) {
    omni_event ev{};
    ev.type              = OMNI_EVENT_AUDIO;
    ev.value.kind        = OMNI_AUDIO;
    ev.value.data        = pcm;
    ev.value.size        = n_samples * channels * sizeof(float);
    ev.value.channels    = channels;
    ev.value.sample_rate = sample_rate;
    send(ev);
}

static thread_local std::string g_error;

static omni_status set_error(omni_status status, const std::string & msg) {
    g_error = msg;
    return status;
}

static json parse_options(const char * text) {
    if (!text || !*text) {
        return json::object();
    }
    json j = json::parse(text, nullptr, false);
    if (j.is_discarded() || !j.is_object()) {
        fail(OMNI_ERR_ARGUMENT, "options must be a JSON object");
    }
    return j;
}

static Value from_c(const omni_value & in) {
    Value v;
    v.kind        = in.kind;
    v.name        = in.name ? in.name : "";
    v.width       = in.width;
    v.height      = in.height;
    v.channels    = in.channels;
    v.frames      = in.frames;
    v.sample_rate = in.sample_rate;
    v.fps         = in.fps;
    v.dtype       = in.dtype;
    if (in.size > 0) {
        if (!in.data) {
            fail(OMNI_ERR_ARGUMENT, "input has a size but no data");
        }
        const uint8_t * p = static_cast<const uint8_t *>(in.data);
        v.data.assign(p, p + in.size);
    }
    if (in.ndim > 0) {
        if (!in.shape) {
            fail(OMNI_ERR_ARGUMENT, "tensor input has dimensions but no shape");
        }
        v.shape.assign(in.shape, in.shape + in.ndim);
    }
    return v;
}

} // namespace omni

using namespace omni;

struct omni_model {
    std::unique_ptr<Engine> engine;
    std::string             info;
    std::atomic<bool>       cancel{false};
    std::mutex              run_mutex; // one run at a time per model
};

struct omni_result {
    std::vector<Value>      values;
    std::vector<omni_value> views;
    std::string             meta;
};

extern "C" {

const char * omni_version(void) {
    return "0.1.1";
}

const char * omni_last_error(void) {
    return g_error.c_str();
}

char * omni_inspect(const char * path) {
    std::string out;
    try {
        out = inspect(path ? path : "").dump(2, ' ', false, json::error_handler_t::replace);
    } catch (const std::exception & e) {
        out = json{{"format", "unknown"}, {"runnable", false}, {"reason", e.what()}}.dump(
            2, ' ', false, json::error_handler_t::replace);
    }
    char * s = static_cast<char *>(malloc(out.size() + 1));
    if (s) {
        memcpy(s, out.c_str(), out.size() + 1);
    }
    return s;
}

void omni_string_free(char * s) {
    free(s);
}

omni_status omni_model_load(const char * path, const char * options_json, omni_model ** out) {
    if (!path || !out) {
        return set_error(OMNI_ERR_ARGUMENT, "path and out are required");
    }
    *out = nullptr;
    try {
        install_engine_logging();
        const json options = parse_options(options_json);
        const json probe   = inspect(path);
        const std::string engine = probe.value("engine", "");
        if (!probe.value("runnable", false) || engine.empty()) {
            std::string why = probe.value("reason", std::string("not a runnable model"));
            if (probe.contains("hint")) {
                why += " " + probe["hint"].get<std::string>();
            }
            return set_error(OMNI_ERR_FORMAT, why);
        }
        std::unique_ptr<omni_model> model(new omni_model());
        if (engine == "llama") {
            model->engine = make_llama_engine(path, options, probe);
#ifdef OMNI_HAS_DIFFUSION
        } else if (engine == "diffusion") {
            model->engine = make_diffusion_engine(path, options, probe);
#endif
#ifdef OMNI_HAS_WHISPER
        } else if (engine == "whisper") {
            model->engine = make_whisper_engine(path, options, probe);
#endif
        } else if (engine == "onnx") {
            model->engine = make_onnx_engine(path, options, probe);
#ifdef OMNI_HAS_COREML
        } else if (engine == "coreml") {
            model->engine = make_coreml_engine(path, options, probe);
#endif
        } else {
            return set_error(OMNI_ERR_UNSUPPORTED, "this build was made without the " + engine + " engine");
        }
        model->info = model->engine->info().dump(2, ' ', false, json::error_handler_t::replace);
        *out = model.release();
        return OMNI_OK;
    } catch (const Error & e) {
        return set_error(e.status, e.what());
    } catch (const std::bad_alloc &) {
        return set_error(OMNI_ERR_LOAD, "out of memory");
    } catch (const std::exception & e) {
        return set_error(OMNI_ERR_LOAD, e.what());
    }
}

const char * omni_model_info(const omni_model * model) {
    return model ? model->info.c_str() : "{}";
}

omni_status omni_run(omni_model * model, const omni_request * request, omni_result ** out) {
    if (!model || !request || !out) {
        return set_error(OMNI_ERR_ARGUMENT, "model, request and out are required");
    }
    *out = nullptr;
    std::lock_guard<std::mutex> lock(model->run_mutex);
    model->cancel.store(false);
    try {
        Request req;
        req.task    = request->task ? request->task : "";
        req.options = parse_options(request->options_json);
        if (request->n_inputs > 0 && !request->inputs) {
            return set_error(OMNI_ERR_ARGUMENT, "n_inputs is set but inputs is NULL");
        }
        for (size_t i = 0; i < request->n_inputs; i++) {
            req.inputs.push_back(from_c(request->inputs[i]));
        }

        Response res;
        Sink     sink(request->on_event, request->user, &model->cancel);
        model->engine->run(req, res, sink);

        std::unique_ptr<omni_result> result(new omni_result());
        result->values = std::move(res.outputs);
        result->meta   = res.meta.dump(-1, ' ', false, json::error_handler_t::replace);
        for (const Value & v : result->values) {
            omni_value view{};
            view.kind        = v.kind;
            view.name        = v.name.c_str();
            view.data        = v.data.data();
            view.size        = v.data.size();
            view.width       = v.width;
            view.height      = v.height;
            view.channels    = v.channels;
            view.frames      = v.frames;
            view.sample_rate = v.sample_rate;
            view.fps         = v.fps;
            view.dtype       = v.dtype;
            view.ndim        = static_cast<int>(v.shape.size());
            view.shape       = v.shape.data();
            result->views.push_back(view);
        }
        *out = result.release();
        return OMNI_OK;
    } catch (const Error & e) {
        return set_error(e.status, e.what());
    } catch (const std::bad_alloc &) {
        return set_error(OMNI_ERR_RUN, "out of memory");
    } catch (const std::exception & e) {
        return set_error(OMNI_ERR_RUN, e.what());
    }
}

void omni_cancel(omni_model * model) {
    if (model) {
        model->cancel.store(true);
    }
}

void omni_model_free(omni_model * model) {
    delete model;
}

size_t omni_result_count(const omni_result * result) {
    return result ? result->views.size() : 0;
}

const omni_value * omni_result_get(const omni_result * result, size_t index) {
    return result && index < result->views.size() ? &result->views[index] : nullptr;
}

const char * omni_result_json(const omni_result * result) {
    return result ? result->meta.c_str() : "{}";
}

void omni_result_free(omni_result * result) {
    delete result;
}

} // extern "C"
