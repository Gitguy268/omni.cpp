// The omni command line tool. Uses only the public C API.
// SPDX-License-Identifier: MIT
#include <csignal>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <nlohmann/json.hpp>

#include "../../src/core/media.h"
#include "omni.h"
#include "commands.h"

using json = nlohmann::json;
using omni::Value;

extern char ** environ;

namespace cli {

static omni_model * g_running = nullptr;

static void on_interrupt(int) {
    if (g_running) {
        omni_cancel(g_running);
        g_running = nullptr; // a second Ctrl-C kills the process
        signal(SIGINT, SIG_DFL);
    } else {
        _exit(130);
    }
}

static const char * USAGE = R"(omni: run generative (GGUF) and static (ONNX) models.

usage: omni <command> <model> [inputs...] [options]

  info <file>...          what a model file is and whether omni can run it (--load for more)
  run <model> [inputs]    pick the task from the model and the inputs

  chat <model> [prompt]   chat or code; without a prompt, an interactive session
  complete <model> <text> continue raw text
  see <model> <image> [question]
  ocr <model> <image>
  transcribe <model> <audio>
  speak <model> <text>    text to speech                       -o speech.wav
  talk <model> <audio>    speech to speech                     -o reply.wav
  talk --asr M --llm M --tts M <audio>     the same as a chain of three models
  music <model> <prompt>  --tags "..." --duration 30           -o music.wav
  image <model> <prompt>  --width --height --steps --seed      -o image.png
  video <model> <prompt>  --t5xxl F --vae F --frames 17        -o video.avi
  embed <model> <text>...

  classify <model> <image|text>    ONNX or Core ML
  detect <model.onnx> <image>      --threshold 0.5 -o boxes.png
  tabular <model.onnx> <data.csv>
  policy <model.onnx>              --env cartpole, or a state as numbers
  tensor <model.onnx> <in.json>    raw tensors in, raw tensors out

  convert <hf-folder> -o model.gguf [--outtype f16|q8_0] [--mmproj]
  serve [--model M] [--port 8080]  local HTTP API and web page
  doctor                           what this build can do

options: -o FILE  -n MAX_TOKENS  -f PROMPT_FILE  --json  -v
         --mmproj F  --ctx N  --gpu-layers N  --threads N
         any other --key value is passed to the model, see docs/OPTIONS.md
)";

struct Args {
    std::string                command;
    std::vector<std::string>   positional;
    json                       options = json::object();
    std::string                output, prompt_file;
    bool                       as_json = false;
    int                        verbosity = 1;
};

[[noreturn]] static void die(const std::string & msg) {
    fprintf(stderr, "omni: %s\n", msg.c_str());
    exit(1);
}

static bool is_string_option(const std::string & k) {
    for (const char * s : {"system", "negative", "voice", "tags", "language", "sampler", "scheduler", "speaker_text",
                           "mmproj", "vae", "t5xxl", "clip_l", "clip_g", "chat_template", "grammar", "prompt", "env",
                           "labels", "vocab", "asr", "llm", "tts", "model", "host", "outtype", "web", "backend"}) {
        if (k == s) return true;
    }
    return false;
}

static bool is_flag(const std::string & k) {
    for (const char * s : {"think", "translate", "load", "help", "vae_tiling", "allow_remote", "stream", "no_ort", "ignore_eos",
                           "use_ort", "bench", "ane"}) {
        if (k == s) return true;
    }
    return false;
}

static Args parse(int argc, char ** argv) {
    Args a;
    for (int i = 1; i < argc; i++) {
        std::string s = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) die(s + " needs a value");
            return argv[++i];
        };
        if (s == "-h" || s == "--help") {
            fputs(USAGE, stdout);
            exit(0);
        } else if (s == "--version") {
            printf("omni %s\n", omni_version());
            exit(0);
        } else if (s == "-o" || s == "--output") {
            a.output = next();
        } else if (s == "-f" || s == "--file") {
            a.prompt_file = next();
        } else if (s == "-n") {
            s = "--max-tokens";
            const std::string v = next();
            a.options["max_tokens"] = atoi(v.c_str());
        } else if (s == "-m") {
            a.options["model"] = next();
        } else if (s == "-ngl") {
            a.options["gpu_layers"] = atoi(next().c_str());
        } else if (s == "-v" || s == "--verbose") {
            a.verbosity = 2;
        } else if (s == "-vv") {
            a.verbosity = 3;
        } else if (s == "--json") {
            a.as_json = true;
        } else if (s.size() > 2 && s.compare(0, 2, "--") == 0) {
            if (s == "--") {
                while (i + 1 < argc) a.positional.push_back(argv[++i]);
                break;
            }
            std::string key = s.substr(2), value;
            bool has_value = false;
            const size_t eq = key.find('=');
            if (eq != std::string::npos) {
                value = key.substr(eq + 1);
                key.resize(eq);
                has_value = true;
            }
            for (char & c : key) {
                if (c == '-') c = '_';
            }
            if (is_flag(key) && !has_value) {
                a.options[key] = true;
                continue;
            }
            if (!has_value) value = next();
            if (key == "image" || key == "audio") {
                a.positional.push_back(value);
            } else if (key == "mmproj_file" || (key == "mmproj" && a.command == "convert")) {
                a.options["mmproj"] = value;
            } else if (key == "stop") {
                a.options["stop"].push_back(value);
            } else if (is_string_option(key)) {
                a.options[key] = value;
            } else {
                json v = json::parse(value, nullptr, false);
                a.options[key] = v.is_discarded() ? json(value) : v;
            }
        } else if (a.command.empty()) {
            a.command = s;
        } else {
            a.positional.push_back(s);
        }
    }
    return a;
}

static bool is_file(const std::string & p) {
    struct stat st;
    return stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

// A positional argument is a media file, a data file or plain text.
static Value input_from_arg(const std::string & arg) {
    const size_t dot = arg.find_last_of('.');
    std::string ext = dot == std::string::npos ? "" : arg.substr(dot + 1);
    for (char & c : ext) c = char(tolower(static_cast<unsigned char>(c)));
    const bool media_ext = ext == "png" || ext == "jpg" || ext == "jpeg" || ext == "bmp" || ext == "gif" ||
                           ext == "wav" || ext == "mp3" || ext == "flac" || ext == "webp";
    const bool data_ext = ext == "csv" || ext == "json" || ext == "txt" || ext == "npy";
    if ((media_ext || data_ext) && arg.find('\n') == std::string::npos) {
        if (!is_file(arg)) {
            if (media_ext) die("no such file: " + arg);
        } else {
            Value v;
            v.name = arg;
            v.data = omni::media::read_file(arg, size_t(512) << 20);
            v.kind = media_ext ? OMNI_FILE : ext == "json" ? OMNI_JSON : OMNI_TEXT;
            if (ext == "npy" || ext == "csv") v.kind = OMNI_FILE;
            return v;
        }
    }
    return Value::text(arg);
}

omni_value view(const Value & v) {
    omni_value o{};
    o.kind        = v.kind;
    o.name        = v.name.c_str();
    o.data        = v.data.data();
    o.size        = v.data.size();
    o.width       = v.width;
    o.height      = v.height;
    o.channels    = v.channels;
    o.frames      = v.frames;
    o.sample_rate = v.sample_rate;
    o.fps         = v.fps;
    o.dtype       = v.dtype;
    o.ndim        = int(v.shape.size());
    o.shape       = v.shape.data();
    return o;
}

static Value copy(const omni_value & o) {
    Value v;
    v.kind = o.kind;
    v.name = o.name ? o.name : "";
    const uint8_t * p = static_cast<const uint8_t *>(o.data);
    v.data.assign(p, p + o.size);
    v.width       = o.width;
    v.height      = o.height;
    v.channels    = o.channels;
    v.frames      = o.frames;
    v.sample_rate = o.sample_rate;
    v.fps         = o.fps;
    v.dtype       = o.dtype;
    v.shape.assign(o.shape, o.shape + o.ndim);
    return v;
}

Model::Model(const std::string & path, const json & options) {
    if (omni_model_load(path.c_str(), options.dump().c_str(), &m_) != OMNI_OK) {
        die(omni_last_error());
    }
}
Model::~Model() {
    omni_model_free(m_);
}
json Model::info() const {
    return json::parse(omni_model_info(m_));
}

struct Stream {
    bool print;
    bool wrote = false;
    bool progress_line = false;
};

static int on_event(const omni_event * ev, void * user) {
    Stream * s = static_cast<Stream *>(user);
    if (ev->type == OMNI_EVENT_TOKEN && s->print) {
        if (s->progress_line) {
            fputs("\r\033[K", stderr);
            s->progress_line = false;
        }
        fwrite(ev->value.data, 1, ev->value.size, stdout);
        fflush(stdout);
        s->wrote = true;
    } else if (ev->type == OMNI_EVENT_PROGRESS && isatty(2) && !s->wrote) {
        if (ev->total > 0) {
            fprintf(stderr, "\r\033[K%s %lld/%lld", ev->stage, (long long) ev->done, (long long) ev->total);
        } else {
            fprintf(stderr, "\r\033[K%s %lld", ev->stage, (long long) ev->done);
        }
        s->progress_line = true;
    }
    return 0;
}

static std::string numbered(const std::string & path, size_t index, size_t count) {
    if (count < 2) return path;
    const size_t dot = path.find_last_of('.');
    const std::string n = "-" + std::to_string(index + 1);
    return dot == std::string::npos ? path + n : path.substr(0, dot) + n + path.substr(dot);
}

static json tensor_json(const Value & v) {
    json shape = v.shape;
    json data = json::array();
    const size_t limit = 1 << 16;
    auto add = [&](auto type_tag) {
        using T = decltype(type_tag);
        const size_t n = v.data.size() / sizeof(T);
        for (size_t i = 0; i < n && i < limit; i++) {
            T x;
            memcpy(&x, v.data.data() + i * sizeof(T), sizeof(T));
            data.push_back(x);
        }
        return n;
    };
    size_t n = 0;
    switch (v.dtype) {
        case OMNI_F32: n = add(float()); break;
        case OMNI_F64: n = add(double()); break;
        case OMNI_I64: n = add(int64_t()); break;
        case OMNI_I32: n = add(int32_t()); break;
        case OMNI_I8:  n = add(int8_t()); break;
        case OMNI_U8:
        case OMNI_BOOL: n = add(uint8_t()); break;
        case OMNI_STRING: {
            std::string s;
            for (uint8_t c : v.data) {
                if (c == 0) {
                    data.push_back(s);
                    s.clear();
                } else {
                    s += char(c);
                }
            }
            n = data.size();
            break;
        }
        default: break;
    }
    json j = {{"name", v.name}, {"dtype", v.dtype}, {"shape", shape}, {"data", data}};
    if (n > limit) j["truncated"] = true;
    return j;
}

json run_model(Model & model, const std::string & task, const std::vector<Value> & inputs, const json & options,
               std::vector<Value> & outputs, bool print_tokens) {
    std::vector<omni_value> views;
    for (const auto & v : inputs) views.push_back(view(v));
    Stream stream{print_tokens};
    const std::string opts = options.dump(-1, ' ', false, json::error_handler_t::replace);
    omni_request req{};
    req.task         = task.empty() ? nullptr : task.c_str();
    req.inputs       = views.data();
    req.n_inputs     = views.size();
    req.options_json = opts.c_str();
    req.on_event     = on_event;
    req.user         = &stream;

    omni_result * result = nullptr;
    g_running = model.get();
    const omni_status status = omni_run(model.get(), &req, &result);
    g_running = nullptr;
    if (stream.progress_line) fputs("\r\033[K", stderr);
    if (status == OMNI_ERR_CANCELLED) {
        if (stream.wrote) fputc('\n', stdout);
        die("cancelled");
    }
    if (status != OMNI_OK) die(omni_last_error());

    for (size_t i = 0; i < omni_result_count(result); i++) {
        outputs.push_back(copy(*omni_result_get(result, i)));
    }
    json meta = json::parse(omni_result_json(result), nullptr, false);
    omni_result_free(result);
    meta["streamed"] = stream.wrote;
    return meta;
}

void write_outputs(const std::vector<Value> & outputs, const std::string & output, bool streamed, bool as_json,
                   const json & meta) {
    json report = {{"meta", meta}, {"outputs", json::array()}};
    size_t images = 0;
    for (const auto & v : outputs) images += v.kind == OMNI_IMAGE;
    size_t image_index = 0;
    for (const auto & v : outputs) {
        switch (v.kind) {
            case OMNI_TEXT:
                if (as_json) {
                    report["outputs"].push_back({{"name", v.name}, {"text", v.str()}});
                } else {
                    if (!streamed) fwrite(v.data.data(), 1, v.data.size(), stdout);
                    if (!v.data.empty() || streamed) fputc('\n', stdout);
                }
                break;
            case OMNI_JSON:
                if (as_json) {
                    report["outputs"].push_back({{"name", v.name}, {"json", json::parse(v.str(), nullptr, false)}});
                } else {
                    printf("%s\n", json::parse(v.str(), nullptr, false).dump(2).c_str());
                }
                break;
            case OMNI_TENSOR:
                if (as_json) {
                    report["outputs"].push_back(tensor_json(v));
                } else {
                    printf("%s\n", tensor_json(v).dump().c_str());
                }
                break;
            default: {
                std::string path;
                std::vector<uint8_t> bytes;
                if (v.kind == OMNI_IMAGE) {
                    path  = numbered(output.empty() ? "image.png" : output, image_index++, images);
                    bytes = omni::media::encode_png(v);
                } else if (v.kind == OMNI_AUDIO) {
                    path  = output.empty() ? "audio.wav" : output;
                    bytes = omni::media::encode_wav(v);
                } else if (v.kind == OMNI_VIDEO) {
                    path  = output.empty() ? "video.avi" : output;
                    bytes = omni::media::encode_avi(v);
                } else {
                    break;
                }
                omni::media::write_file(path, bytes);
                report["outputs"].push_back({{"name", v.name}, {"file", path}});
                if (!as_json) fprintf(stderr, "wrote %s\n", path.c_str());
            }
        }
    }
    if (as_json) {
        printf("%s\n", report.dump(2, ' ', false, json::error_handler_t::replace).c_str());
    }
}

static json load_options(const json & options) {
    json out = json::object();
    for (const char * k : {"mmproj", "ctx", "gpu_layers", "threads", "chat_template", "vae", "t5xxl", "clip_l",
                           "clip_g", "labels", "vocab", "no_ort", "use_ort", "backend", "ane"}) {
        if (options.contains(k)) out[k] = options[k];
    }
    return out;
}

static void print_stats(const json & meta, int verbosity) {
    if (verbosity < 2) return;
    fprintf(stderr, "%s\n", meta.dump(2).c_str());
}

static std::string take_model(Args & a) {
    if (a.options.contains("model")) {
        const std::string m = a.options["model"];
        a.options.erase("model");
        return m;
    }
    if (a.positional.empty()) die("give a model file (omni --help)");
    const std::string m = a.positional.front();
    a.positional.erase(a.positional.begin());
    return m;
}

static std::vector<Value> gather_inputs(const Args & a) {
    std::vector<Value> inputs;
    if (!a.prompt_file.empty()) {
        inputs.push_back(Value::text(std::string()));
        inputs.back().data = omni::media::read_file(a.prompt_file, size_t(16) << 20);
    }
    for (const auto & p : a.positional) inputs.push_back(input_from_arg(p));
    return inputs;
}

static int cmd_info(Args & a) {
    if (a.positional.empty()) die("give one or more files");
    json all = json::array();
    int rc = 0;
    for (const auto & p : a.positional) {
        char * s = omni_inspect(p.c_str());
        json j = json::parse(s, nullptr, false);
        omni_string_free(s);
        j["path"] = p;
        if (a.options.value("load", false) && j.value("runnable", false)) {
            omni_model * m = nullptr;
            if (omni_model_load(p.c_str(), load_options(a.options).dump().c_str(), &m) == OMNI_OK) {
                j["model"] = json::parse(omni_model_info(m));
                omni_model_free(m);
            } else {
                j["load_error"] = omni_last_error();
                rc = 1;
            }
        }
        all.push_back(j);
    }
    printf("%s\n", (all.size() == 1 ? all[0] : all).dump(2).c_str());
    return rc;
}

static int interactive_chat(Model & model, Args & a) {
    json messages = json::array();
    if (a.options.contains("system")) messages.push_back({{"role", "system"}, {"content", a.options["system"]}});
    fprintf(stderr, "Chat with %s. /reset clears, /exit or Ctrl-D quits.\n", model.info().value("description", "the model").c_str());
    std::string line;
    while (true) {
        fputs("> ", stderr);
        fflush(stderr);
        signal(SIGINT, SIG_DFL);
        if (!std::getline(std::cin, line)) break;
        if (line == "/exit" || line == "/quit") break;
        if (line == "/reset") {
            messages = json::array();
            if (a.options.contains("system")) messages.push_back({{"role", "system"}, {"content", a.options["system"]}});
            continue;
        }
        if (line.empty()) continue;
        signal(SIGINT, on_interrupt);
        messages.push_back({{"role", "user"}, {"content", line}});
        std::vector<Value> outputs;
        std::vector<Value> inputs = {Value::json_value(messages)};
        const json meta = run_model(model, "chat", inputs, a.options, outputs, true);
        fputc('\n', stdout);
        if (!outputs.empty()) messages.push_back({{"role", "assistant"}, {"content", outputs[0].str()}});
        print_stats(meta, a.verbosity);
    }
    return 0;
}

static int cmd_chain(Args & a) {
    const std::vector<Value> inputs = gather_inputs(a);
    for (const char * k : {"asr", "llm", "tts"}) {
        if (!a.options.contains(k)) die("a chain needs --asr, --llm and --tts");
    }
    auto step = [&](const char * key, const char * task, const std::vector<Value> & in, json options) {
        json load = load_options(a.options);
        load.erase("mmproj");
        Model model(a.options[key], load); // one model in memory at a time
        std::vector<Value> out;
        run_model(model, task, in, options, out, false);
        if (out.empty()) die(std::string(task) + " produced nothing");
        return out;
    };
    const auto heard = step("asr", "transcribe", inputs, json::object());
    fprintf(stderr, "heard: %s\n", heard[0].str().c_str());
    json chat = {{"system", a.options.value("system", "You are a voice assistant. Answer in one or two short sentences, without lists or markdown.")},
                 {"max_tokens", a.options.value("max_tokens", 160)}};
    const auto reply = step("llm", "chat", {Value::text(heard[0].str())}, chat);
    fprintf(stderr, "reply: %s\n", reply[0].str().c_str());
    json tts = json::object();
    if (a.options.contains("voice")) tts["voice"] = a.options["voice"];
    const auto spoken = step("tts", "speak", {Value::text(reply[0].str())}, tts);
    write_outputs(spoken, a.output.empty() ? "reply.wav" : a.output, false, a.as_json,
                  {{"heard", heard[0].str()}, {"reply", reply[0].str()}});
    return 0;
}

static int cmd_convert(Args & a) {
    if (a.positional.size() != 1) die("usage: omni convert <hf-folder> -o model.gguf");
    if (a.output.empty()) die("convert needs -o <file.gguf>");
    const char * env = getenv("OMNI_LLAMA_DIR");
    const std::string llama = env ? env : OMNI_LLAMA_SOURCE_DIR;
    const std::string script = llama + "/convert_hf_to_gguf.py";
    if (!is_file(script)) die("cannot find " + script + "; set OMNI_LLAMA_DIR to a llama.cpp checkout");
    std::vector<std::string> args = {"uv", "run", "--no-project", "--with-requirements",
                                     llama + "/requirements/requirements-convert_hf_to_gguf.txt",
                                     "--index-strategy", "unsafe-best-match", "python", script,
                                     a.positional[0], "--outfile", a.output};
    if (a.options.contains("outtype")) {
        args.push_back("--outtype");
        args.push_back(a.options["outtype"]);
    }
    if (a.options.contains("mmproj")) args.push_back("--mmproj");
    std::vector<char *> argv;
    for (auto & s : args) argv.push_back(&s[0]);
    argv.push_back(nullptr);
    pid_t pid;
    if (posix_spawnp(&pid, "uv", nullptr, nullptr, argv.data(), environ) != 0) {
        die("convert needs uv (https://docs.astral.sh/uv/) to run llama.cpp's Python converter");
    }
    int status = 0;
    waitpid(pid, &status, 0);
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}

static int cmd_task(Args & a) {
    const std::string command = a.command;
    if (command == "talk" && a.options.contains("asr")) return cmd_chain(a);
    const std::string model_path = take_model(a);
    std::vector<Value> inputs = gather_inputs(a);
    std::string task = command == "run" ? "" : command;

    Model model(model_path, load_options(a.options));
    if (command == "chat" && inputs.empty()) return interactive_chat(model, a);
    if (task == "policy" && a.options.contains("env")) return run_policy_env(model, a.options, a.as_json);

    std::vector<Value> outputs;
    signal(SIGINT, on_interrupt);
    json meta = run_model(model, task, inputs, a.options, outputs, !a.as_json);
    const bool streamed = meta.value("streamed", false);
    meta.erase("streamed");
    if (meta.value("task", "") == "detect" && !a.output.empty() && !inputs.empty()) {
        draw_boxes(inputs, outputs, a.output);
    }
    std::string output = a.output;
    if (output.empty()) {
        const std::string t = meta.value("task", "");
        output = t == "speak" ? "speech.wav" : t == "talk" ? "reply.wav" : t == "music" ? "music.wav" : "";
    }
    write_outputs(outputs, output, streamed, a.as_json, meta);
    print_stats(meta, a.verbosity);
    return 0;
}

} // namespace cli

int main(int argc, char ** argv) {
    using namespace cli;
    Args a = parse(argc, argv);
    if (a.command.empty() || a.command == "help") {
        fputs(USAGE, a.command.empty() ? stderr : stdout);
        return a.command.empty() ? 2 : 0;
    }
    omni_set_log(a.verbosity, nullptr, nullptr);
    try {
        if (a.command == "info") return cmd_info(a);
        if (a.command == "convert") return cmd_convert(a);
        if (a.command == "doctor") return cmd_doctor();
        if (a.command == "serve") return cmd_serve(a.options, a.positional);
        for (const char * c : {"run", "chat", "complete", "see", "ocr", "transcribe", "speak", "talk", "music",
                               "image", "video", "embed", "classify", "detect", "tabular", "policy", "tensor"}) {
            if (a.command == c) return cmd_task(a);
        }
        die("unknown command \"" + a.command + "\" (omni --help)");
    } catch (const std::exception & e) {
        die(e.what());
    }
}
