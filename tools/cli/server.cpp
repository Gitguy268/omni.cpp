// omni serve: a local HTTP API and web page, one model in memory at a time.
// Safety: binds to 127.0.0.1, checks Host (DNS rebinding) and Origin (other websites), and only
// loads models from the models folder.
// SPDX-License-Identifier: MIT
#include <atomic>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>

#include <dirent.h>
#include <sys/stat.h>

#include "httplib.h"

#include "../../src/core/media.h"
#include "commands.h"
#include "omni.h"
#include "protocol.h"
#include "web_index.h"

using json = nlohmann::json;
using omni::Value;

namespace cli {

namespace {

struct Loaded {
    omni_model * model = nullptr;
    std::string  path;
    json         info;
    std::mutex   run_mutex;
    ~Loaded() { omni_model_free(model); }
};

struct State {
    std::string             models_dir; // real path, ends with '/'
    std::mutex              mutex;      // guards `loaded`
    std::shared_ptr<Loaded> loaded;
    int                     port = 8080;
    bool                    allow_remote = false;
};

std::string real_path(const std::string & p) {
    char buf[PATH_MAX];
    return realpath(p.c_str(), buf) ? std::string(buf) : std::string();
}

void reply_json(httplib::Response & res, const json & j, int status = 200) {
    res.status = status;
    res.set_content(j.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
}

void reply_error(httplib::Response & res, const std::string & msg, int status = 400) {
    reply_json(res, {{"error", {{"message", msg}}}}, status);
}

int http_status(omni_status s) {
    switch (s) {
        case OMNI_ERR_ARGUMENT: return 400;
        case OMNI_ERR_IO: return 404;
        case OMNI_ERR_FORMAT:
        case OMNI_ERR_UNSUPPORTED: return 422;
        case OMNI_ERR_CANCELLED: return 499;
        default: return 500;
    }
}

void scan(const std::string & dir, const std::string & rel, int depth, json & out) {
    if (depth > 4 || out.size() > 2000) return;
    DIR * d = opendir(dir.c_str());
    if (!d) return;
    std::vector<std::string> names;
    while (dirent * e = readdir(d)) {
        if (e->d_name[0] != '.') names.push_back(e->d_name);
    }
    closedir(d);
    std::sort(names.begin(), names.end());
    for (const auto & n : names) {
        const std::string full = dir + "/" + n;
        struct stat st;
        if (stat(full.c_str(), &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) {
            scan(full, rel + n + "/", depth + 1, out);
            continue;
        }
        std::string lower = n;
        for (char & c : lower) c = char(tolower(static_cast<unsigned char>(c)));
        const bool candidate = lower.find(".gguf") != std::string::npos || lower.find(".onnx") != std::string::npos ||
                               lower.find(".bin") != std::string::npos || lower.find(".safetensors") != std::string::npos ||
                               lower.find(".ckpt") != std::string::npos;
        if (!candidate) continue;
        char * s = omni_inspect(full.c_str());
        const json j = json::parse(s ? s : "{}", nullptr, false);
        omni_string_free(s);
        if (!j.is_object() || !j.value("runnable", false)) continue;
        out.push_back({{"path", rel + n}, {"format", j.value("format", "")}, {"engine", j.value("engine", "")},
                       {"architecture", j.value("architecture", "")}, {"size_bytes", j.value("size_bytes", 0)}});
    }
}

// Runs a request on the loaded model; events go to the callback.
struct RunResult {
    omni_status status = OMNI_OK;
    std::string error;
    std::vector<Value> outputs;
    json meta;
};

using EventFn = std::function<bool(const omni_event &)>; // false cancels

int forward_event(const omni_event * ev, void * user) {
    return (*static_cast<EventFn *>(user))(*ev) ? 0 : 1;
}

RunResult run_on(const std::shared_ptr<Loaded> & m, const protocol::Call & call, EventFn on_event) {
    std::lock_guard<std::mutex> lock(m->run_mutex);
    std::vector<omni_value> views;
    for (const auto & v : call.inputs) views.push_back(view(v));
    const std::string opts = call.options.dump(-1, ' ', false, json::error_handler_t::replace);
    omni_request req{};
    req.task         = call.task.empty() ? nullptr : call.task.c_str();
    req.inputs       = views.data();
    req.n_inputs     = views.size();
    req.options_json = opts.c_str();
    req.on_event     = forward_event;
    req.user         = &on_event;
    omni_result * result = nullptr;
    RunResult r;
    r.status = omni_run(m->model, &req, &result);
    if (r.status != OMNI_OK) {
        r.error = omni_last_error();
        return r;
    }
    for (size_t i = 0; i < omni_result_count(result); i++) {
        const omni_value * o = omni_result_get(result, i);
        Value v;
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
        r.outputs.push_back(std::move(v));
    }
    r.meta = json::parse(omni_result_json(result), nullptr, false);
    omni_result_free(result);
    return r;
}

json result_body(const RunResult & r) {
    json outs = json::array();
    for (const auto & v : r.outputs) outs.push_back(protocol::output_json(v));
    return {{"outputs", outs}, {"meta", r.meta}};
}

std::string sse(const char * event, const json & data) {
    return std::string("event: ") + event + "\ndata: " + data.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
}

// OpenAI chat messages to omni's form: text with <__media__> markers plus media files in order.
protocol::Call chat_call(const json & body) {
    protocol::Call c;
    c.task = "chat";
    json messages = json::array();
    for (const auto & m : body.at("messages")) {
        std::string text;
        if (m["content"].is_string()) {
            text = m["content"];
        } else if (m["content"].is_array()) {
            for (const auto & part : m["content"]) {
                const std::string type = part.value("type", "");
                if (type == "text") {
                    text += part.value("text", "");
                } else if (type == "image_url") {
                    const json & u = part["image_url"];
                    const std::string url = u.is_string() ? u.get<std::string>() : u.value("url", "");
                    if (url.compare(0, 5, "data:") != 0) omni::fail(OMNI_ERR_ARGUMENT, "images must be data: URLs (omni does not fetch from the internet)");
                    Value v;
                    v.kind = OMNI_FILE;
                    v.data = protocol::base64_decode(url);
                    c.inputs.push_back(std::move(v));
                    text += "<__media__>";
                } else if (type == "input_audio") {
                    Value v;
                    v.kind = OMNI_FILE;
                    v.data = protocol::base64_decode(part["input_audio"].value("data", ""));
                    c.inputs.push_back(std::move(v));
                    text += "<__media__>";
                }
            }
        }
        messages.push_back({{"role", m.value("role", "user")}, {"content", text}});
    }
    c.inputs.insert(c.inputs.begin(), Value::json_value(messages));
    for (const char * k : {"max_tokens", "temperature", "top_p", "top_k", "seed", "stop"}) {
        if (body.contains(k) && !body[k].is_null()) c.options[k] = body[k];
    }
    if (body.contains("max_completion_tokens")) c.options["max_tokens"] = body["max_completion_tokens"];
    if (body.contains("response_format") && body["response_format"].value("type", "") == "json_schema") {
        c.options["json_schema"] = body["response_format"]["json_schema"].value("schema", json::object());
    }
    return c;
}

} // namespace

int cmd_serve(const json & options, const std::vector<std::string> & positional) {
    auto state = std::make_shared<State>();
    const std::string host = options.value("host", "127.0.0.1");
    state->port = options.value("port", 8080);
    state->allow_remote = options.value("allow_remote", false);
    if (host != "127.0.0.1" && host != "localhost" && host != "::1" && !state->allow_remote) {
        fprintf(stderr, "omni: serving on %s exposes your models to the network; add --allow-remote to do that\n", host.c_str());
        return 1;
    }
    std::string first = options.value("model", positional.empty() ? std::string() : positional[0]);
    std::string dir = options.value("models", std::string());
    if (dir.empty()) {
        dir = first.empty() ? "." : first.substr(0, first.find_last_of('/') == std::string::npos ? 0 : first.find_last_of('/'));
        if (dir.empty()) dir = ".";
    }
    state->models_dir = real_path(dir);
    if (state->models_dir.empty()) {
        fprintf(stderr, "omni: no such folder: %s\n", dir.c_str());
        return 1;
    }
    state->models_dir += "/";

    auto load = [state](const std::string & rel_or_abs, const json & opts, std::string & error) -> bool {
        const std::string candidate = rel_or_abs.size() && rel_or_abs[0] == '/' ? rel_or_abs : state->models_dir + rel_or_abs;
        const std::string path = real_path(candidate);
        if (path.empty() || path.compare(0, state->models_dir.size(), state->models_dir) != 0) {
            error = "models can only be loaded from " + state->models_dir;
            return false;
        }
        std::lock_guard<std::mutex> lock(state->mutex);
        // Free the old model first: two large models rarely fit in memory together.
        state->loaded.reset();
        auto m = std::make_shared<Loaded>();
        if (omni_model_load(path.c_str(), opts.dump().c_str(), &m->model) != OMNI_OK) {
            error = omni_last_error();
            return false;
        }
        m->path = path.substr(state->models_dir.size());
        m->info = json::parse(omni_model_info(m->model));
        state->loaded = m;
        return true;
    };
    auto current = [state]() {
        std::lock_guard<std::mutex> lock(state->mutex);
        return state->loaded;
    };

    json load_opts = json::object();
    for (const char * k : {"mmproj", "ctx", "gpu_layers", "threads", "vae", "t5xxl", "backend", "labels", "ane"}) {
        if (options.contains(k)) load_opts[k] = options[k];
    }
    if (!first.empty()) {
        std::string error;
        fprintf(stderr, "loading %s\n", first.c_str());
        if (!load(real_path(first), load_opts, error)) {
            fprintf(stderr, "omni: %s\n", error.c_str());
            return 1;
        }
    }

    httplib::Server server;
    server.set_payload_max_length(size_t(512) << 20);
    server.set_read_timeout(600, 0);
    server.set_write_timeout(600, 0);

    server.set_pre_routing_handler([state](const httplib::Request & req, httplib::Response & res) {
        res.set_header("X-Content-Type-Options", "nosniff");
        res.set_header("Cross-Origin-Opener-Policy", "same-origin");
        res.set_header("Cross-Origin-Embedder-Policy", "require-corp");
        res.set_header("Cross-Origin-Resource-Policy", "same-origin");
        if (state->allow_remote) return httplib::Server::HandlerResponse::Unhandled;
        // Host must name this machine, which stops DNS rebinding.
        const std::string host = req.get_header_value("Host");
        const std::string name = host.substr(0, host.rfind(':') == std::string::npos || host.back() == ']' ? host.size() : host.rfind(':'));
        if (name != "localhost" && name != "127.0.0.1" && name != "[::1]") {
            reply_error(res, "requests must use localhost", 403);
            return httplib::Server::HandlerResponse::Handled;
        }
        // Other websites may not use the API.
        const std::string origin = req.get_header_value("Origin");
        if (!origin.empty() && origin != "http://" + host) {
            reply_error(res, "cross-origin requests are not allowed", 403);
            return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });

    server.Get("/", [](const httplib::Request &, httplib::Response & res) {
        res.set_header("Content-Security-Policy",
                       "default-src 'self'; script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; "
                       "img-src 'self' data: blob:; media-src 'self' data: blob:; connect-src 'self'; worker-src 'self' blob:");
        res.set_content(omni_index_html, "text/html; charset=utf-8");
    });
    server.Get("/v1/health", [](const httplib::Request &, httplib::Response & res) { reply_json(res, {{"status", "ok"}}); });

    server.Get("/v1/models", [state, current](const httplib::Request &, httplib::Response & res) {
        json list = json::array();
        scan(state->models_dir.substr(0, state->models_dir.size() - 1), "", 0, list);
        json body = {{"models", list}, {"folder", state->models_dir}, {"object", "list"}, {"data", json::array()}};
        for (const auto & m : list) body["data"].push_back({{"id", m["path"]}, {"object", "model"}, {"owned_by", "local"}});
        if (auto m = current()) body["loaded"] = {{"path", m->path}, {"info", m->info}};
        reply_json(res, body);
    });

    server.Post("/v1/load", [load, current](const httplib::Request & req, httplib::Response & res) {
        const json body = json::parse(req.body, nullptr, false);
        if (!body.is_object() || !body.contains("path")) return reply_error(res, "give {\"path\": ...}");
        std::string error;
        if (!load(body["path"].get<std::string>(), body.value("options", json::object()), error)) return reply_error(res, error, 422);
        auto m = current();
        reply_json(res, {{"path", m->path}, {"info", m->info}});
    });
    server.Post("/v1/unload", [state](const httplib::Request &, httplib::Response & res) {
        std::lock_guard<std::mutex> lock(state->mutex);
        state->loaded.reset();
        reply_json(res, {{"status", "unloaded"}});
    });

    server.Post("/v1/run", [current](const httplib::Request & req, httplib::Response & res) {
        auto m = current();
        if (!m) return reply_error(res, "no model loaded: POST /v1/load first", 409);
        const json body = json::parse(req.body, nullptr, false);
        protocol::Call call;
        try {
            call = protocol::parse_call(body);
        } catch (const std::exception & e) {
            return reply_error(res, e.what());
        }
        if (!body.value("stream", false)) {
            const RunResult r = run_on(m, call, [](const omni_event &) { return true; });
            if (r.status != OMNI_OK) return reply_error(res, r.error, http_status(r.status));
            return reply_json(res, result_body(r));
        }
        res.set_header("Cache-Control", "no-cache");
        res.set_chunked_content_provider("text/event-stream", [m, call](size_t, httplib::DataSink & sink) {
            const RunResult r = run_on(m, call, [&](const omni_event & ev) {
                std::string chunk;
                if (ev.type == OMNI_EVENT_TOKEN) {
                    chunk = sse("token", {{"text", std::string(static_cast<const char *>(ev.value.data), ev.value.size)}});
                } else if (ev.type == OMNI_EVENT_PROGRESS) {
                    chunk = sse("progress", {{"done", ev.done}, {"total", ev.total}, {"stage", ev.stage ? ev.stage : ""}});
                } else {
                    return true;
                }
                return sink.write(chunk.data(), chunk.size()); // a closed connection cancels the run
            });
            const std::string last = r.status == OMNI_OK ? sse("result", result_body(r)) : sse("error", {{"message", r.error}});
            sink.write(last.data(), last.size());
            sink.done();
            return true;
        });
    });

    // OpenAI-style endpoints for existing clients.
    server.Post("/v1/chat/completions", [current](const httplib::Request & req, httplib::Response & res) {
        auto m = current();
        if (!m) return reply_error(res, "no model loaded", 409);
        protocol::Call call;
        try {
            call = chat_call(json::parse(req.body));
        } catch (const std::exception & e) {
            return reply_error(res, std::string("bad request: ") + e.what());
        }
        const json body = json::parse(req.body);
        const std::string id = "chatcmpl-omni";
        const std::string model_name = m->path;
        if (!body.value("stream", false)) {
            const RunResult r = run_on(m, call, [](const omni_event &) { return true; });
            if (r.status != OMNI_OK) return reply_error(res, r.error, http_status(r.status));
            const std::string text = r.outputs.empty() ? "" : r.outputs[0].str();
            return reply_json(res, {{"id", id}, {"object", "chat.completion"}, {"model", model_name},
                                    {"choices", {{{"index", 0}, {"message", {{"role", "assistant"}, {"content", text}}},
                                                  {"finish_reason", r.meta.value("finish", "stop") == "length" ? "length" : "stop"}}}},
                                    {"usage", {{"prompt_tokens", r.meta.value("prompt_tokens", 0)},
                                               {"completion_tokens", r.meta.value("completion_tokens", 0)}}}});
        }
        const bool want_usage = body.contains("stream_options") && body["stream_options"].is_object() &&
                                body["stream_options"].value("include_usage", false);
        res.set_chunked_content_provider("text/event-stream", [m, call, id, model_name, want_usage](size_t, httplib::DataSink & sink) {
            auto chunk = [&](const json & delta, const json & finish) {
                const json j = {{"id", id}, {"object", "chat.completion.chunk"}, {"model", model_name},
                                {"choices", {{{"index", 0}, {"delta", delta}, {"finish_reason", finish}}}}};
                const std::string s = "data: " + j.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                return sink.write(s.data(), s.size());
            };
            chunk({{"role", "assistant"}, {"content", ""}}, nullptr);
            const RunResult r = run_on(m, call, [&](const omni_event & ev) {
                if (ev.type != OMNI_EVENT_TOKEN) return true;
                return chunk({{"content", std::string(static_cast<const char *>(ev.value.data), ev.value.size)}}, nullptr);
            });
            if (r.status != OMNI_OK) {
                const std::string s = "data: " + json({{"error", {{"message", r.error}}}}).dump() + "\n\n";
                sink.write(s.data(), s.size());
            } else {
                chunk(json::object(), "stop");
                if (want_usage) {
                    const int pt = r.meta.value("prompt_tokens", 0), ct = r.meta.value("completion_tokens", 0);
                    const json u = {{"id", id}, {"object", "chat.completion.chunk"}, {"model", model_name}, {"choices", json::array()},
                                    {"usage", {{"prompt_tokens", pt}, {"completion_tokens", ct}, {"total_tokens", pt + ct}}}};
                    const std::string s = "data: " + u.dump() + "\n\n";
                    sink.write(s.data(), s.size());
                }
            }
            sink.write("data: [DONE]\n\n", 14);
            sink.done();
            return true;
        });
    });

    server.Post("/v1/embeddings", [current](const httplib::Request & req, httplib::Response & res) {
        auto m = current();
        if (!m) return reply_error(res, "no model loaded", 409);
        const json body = json::parse(req.body, nullptr, false);
        protocol::Call call;
        call.task = "embed";
        if (!body.is_object() || !body.contains("input")) return reply_error(res, "give {\"input\": ...}");
        if (body["input"].is_string()) call.inputs.push_back(Value::text(body["input"]));
        else for (const auto & s : body["input"]) call.inputs.push_back(Value::text(s.get<std::string>()));
        const RunResult r = run_on(m, call, [](const omni_event &) { return true; });
        if (r.status != OMNI_OK) return reply_error(res, r.error, http_status(r.status));
        const json t = protocol::tensor_json(r.outputs.at(0));
        const int64_t n = t["shape"][0], dim = t["shape"][1];
        json data = json::array();
        for (int64_t i = 0; i < n; i++) {
            data.push_back({{"object", "embedding"}, {"index", i},
                            {"embedding", std::vector<double>(t["data"].begin() + i * dim, t["data"].begin() + (i + 1) * dim)}});
        }
        reply_json(res, {{"object", "list"}, {"data", data}, {"model", m->path}});
    });

    server.Post("/v1/audio/transcriptions", [current](const httplib::Request & req, httplib::Response & res) {
        auto m = current();
        if (!m) return reply_error(res, "no model loaded", 409);
        if (!req.form.has_file("file")) return reply_error(res, "send the audio as multipart field \"file\"");
        protocol::Call call;
        call.task = "transcribe";
        Value v;
        v.kind = OMNI_FILE;
        const std::string content = req.form.get_file("file").content;
        v.data.assign(content.begin(), content.end());
        call.inputs.push_back(std::move(v));
        if (req.form.has_field("language")) call.options["language"] = req.form.get_field("language");
        const bool verbose = req.form.has_field("response_format") && req.form.get_field("response_format") == "verbose_json";
        const RunResult r = run_on(m, call, [](const omni_event &) { return true; });
        if (r.status != OMNI_OK) return reply_error(res, r.error, http_status(r.status));
        json body = {{"text", r.outputs.empty() ? "" : r.outputs[0].str()}};
        if (verbose) {
            body["task"]     = "transcribe";
            body["language"] = r.meta.value("language", "");
            body["segments"] = r.meta.value("segments", json::array());
        }
        reply_json(res, body);
    });

    server.Post("/v1/audio/speech", [current](const httplib::Request & req, httplib::Response & res) {
        auto m = current();
        if (!m) return reply_error(res, "no model loaded", 409);
        const json body = json::parse(req.body, nullptr, false);
        if (!body.is_object() || !body.contains("input")) return reply_error(res, "give {\"input\": ...}");
        protocol::Call call;
        call.task = "speak";
        call.inputs.push_back(Value::text(body["input"]));
        if (body.contains("voice") && body["voice"].is_string()) call.options["voice"] = body["voice"];
        if (body.contains("speed")) call.options["speed"] = body["speed"];
        const RunResult r = run_on(m, call, [](const omni_event &) { return true; });
        if (r.status != OMNI_OK) return reply_error(res, r.error, http_status(r.status));
        const auto wav = omni::media::encode_wav(r.outputs.at(0));
        res.set_content(std::string(wav.begin(), wav.end()), "audio/wav");
    });

    server.Post("/v1/images/generations", [current](const httplib::Request & req, httplib::Response & res) {
        auto m = current();
        if (!m) return reply_error(res, "no model loaded", 409);
        const json body = json::parse(req.body, nullptr, false);
        if (!body.is_object() || !body.contains("prompt")) return reply_error(res, "give {\"prompt\": ...}");
        protocol::Call call;
        call.task = "image";
        call.inputs.push_back(Value::text(body["prompt"]));
        const std::string size = body.value("size", "512x512");
        const size_t x = size.find('x');
        if (x != std::string::npos) {
            call.options["width"] = atoi(size.substr(0, x).c_str());
            call.options["height"] = atoi(size.substr(x + 1).c_str());
        }
        for (const char * k : {"steps", "seed", "cfg", "negative"}) {
            if (body.contains(k)) call.options[k] = body[k];
        }
        const RunResult r = run_on(m, call, [](const omni_event &) { return true; });
        if (r.status != OMNI_OK) return reply_error(res, r.error, http_status(r.status));
        json data = json::array();
        for (const auto & v : r.outputs) {
            const auto png = omni::media::encode_png(v);
            data.push_back({{"b64_json", protocol::base64_encode(png.data(), png.size())}});
        }
        reply_json(res, {{"created", 0}, {"data", data}});
    });

    fprintf(stderr, "omni is serving %s at http://%s:%d\n", state->models_dir.c_str(),
            host == "::1" ? "[::1]" : host == "0.0.0.0" ? "localhost" : host.c_str(), state->port);
    if (!server.listen(host, state->port)) {
        fprintf(stderr, "omni: cannot listen on %s:%d (port in use?)\n", host.c_str(), state->port);
        return 1;
    }
    return 0;
}

} // namespace cli
