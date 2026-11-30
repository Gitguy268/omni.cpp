// The browser build's entry points, called from web/worker.js. Requests and results use the same
// JSON as `omni serve` (tools/cli/protocol.h).
// SPDX-License-Identifier: MIT
#include <cstdlib>
#include <cstring>
#include <string>

#include <emscripten.h>

#include "../cli/protocol.h"
#include "omni.h"

using nlohmann::json;

// Streams events to the page; the page answers cancellation through a shared flag.
// Pointers are BigInt in the 64-bit build, hence Number().
EM_JS(void, web_event, (const char * type, const char * data), {
    postMessage({ event: UTF8ToString(Number(type)), data: JSON.parse(UTF8ToString(Number(data))) });
});
EM_JS(int, web_cancelled, (), {
    return self.omniCancel ? Atomics.load(self.omniCancel, 0) : 0;
});
EM_JS(void, web_log, (int level, const char * text), {
    postMessage({ event: "log", data: { level: level, text: UTF8ToString(Number(text)) } });
});

namespace {

omni_model * g_model = nullptr;

char * give(const json & j) {
    const std::string s = j.dump(-1, ' ', false, json::error_handler_t::replace);
    char * out = static_cast<char *>(malloc(s.size() + 1));
    memcpy(out, s.c_str(), s.size() + 1);
    return out;
}

int on_event(const omni_event * ev, void *) {
    if (ev->type == OMNI_EVENT_TOKEN) {
        web_event("token", json({{"text", std::string(static_cast<const char *>(ev->value.data), ev->value.size)}})
                               .dump(-1, ' ', false, json::error_handler_t::replace).c_str());
    } else if (ev->type == OMNI_EVENT_PROGRESS) {
        web_event("progress", json({{"done", ev->done}, {"total", ev->total}, {"stage", ev->stage ? ev->stage : ""}}).dump().c_str());
    }
    return web_cancelled();
}

void log_sink(int level, const char * text, void *) {
    web_log(level, text);
}

} // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE void omni_web_init(int verbosity) {
    omni_set_log(verbosity, log_sink, nullptr);
}

EMSCRIPTEN_KEEPALIVE char * omni_web_inspect(const char * path) {
    return omni_inspect(path);
}

EMSCRIPTEN_KEEPALIVE char * omni_web_load(const char * path, const char * options) {
    omni_model_free(g_model);
    g_model = nullptr;
    if (omni_model_load(path, options, &g_model) != OMNI_OK) {
        return give({{"error", omni_last_error()}});
    }
    return give({{"path", path}, {"info", json::parse(omni_model_info(g_model))}});
}

EMSCRIPTEN_KEEPALIVE char * omni_web_run(const char * request) {
    if (!g_model) return give({{"error", "no model loaded"}});
    try {
        const protocol::Call call = protocol::parse_call(json::parse(request));
        std::vector<omni_value> views;
        for (const auto & v : call.inputs) {
            omni_value o{};
            o.kind = v.kind;
            o.name = v.name.c_str();
            o.data = v.data.data();
            o.size = v.data.size();
            o.dtype = v.dtype;
            o.ndim = int(v.shape.size());
            o.shape = v.shape.data();
            views.push_back(o);
        }
        const std::string opts = call.options.dump();
        omni_request req{};
        req.task = call.task.empty() ? nullptr : call.task.c_str();
        req.inputs = views.data();
        req.n_inputs = views.size();
        req.options_json = opts.c_str();
        req.on_event = on_event;
        omni_result * result = nullptr;
        if (omni_run(g_model, &req, &result) != OMNI_OK) {
            return give({{"error", omni_last_error()}});
        }
        json outputs = json::array();
        for (size_t i = 0; i < omni_result_count(result); i++) {
            const omni_value * o = omni_result_get(result, i);
            omni::Value v;
            v.kind = o->kind;
            v.name = o->name ? o->name : "";
            v.data.assign(static_cast<const uint8_t *>(o->data), static_cast<const uint8_t *>(o->data) + o->size);
            v.width = o->width;
            v.height = o->height;
            v.channels = o->channels;
            v.frames = o->frames;
            v.sample_rate = o->sample_rate;
            v.fps = o->fps;
            v.dtype = o->dtype;
            v.shape.assign(o->shape, o->shape + o->ndim);
            outputs.push_back(protocol::output_json(v));
        }
        const json meta = json::parse(omni_result_json(result), nullptr, false);
        omni_result_free(result);
        return give({{"outputs", outputs}, {"meta", meta}});
    } catch (const std::exception & e) {
        return give({{"error", e.what()}});
    }
}

EMSCRIPTEN_KEEPALIVE void omni_web_free(char * p) {
    free(p);
}

} // extern "C"
