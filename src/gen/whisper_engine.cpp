// Transcription with Whisper models in the older ggml .bin format, through whisper.cpp.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <chrono>
#include <thread>

#include "whisper.h"

#include "../core/internal.h"
#include "../core/media.h"

namespace omni {
namespace {

struct Callbacks {
    Sink *        sink;
    std::string * text;
};

void on_segment(whisper_context *, whisper_state * state, int n_new, void * data) {
    Callbacks * c = static_cast<Callbacks *>(data);
    const int n = whisper_full_n_segments_from_state(state);
    for (int i = n - n_new; i < n; i++) {
        c->sink->token(whisper_full_get_segment_text_from_state(state, i));
    }
}

bool on_abort(void * data) {
    return static_cast<Callbacks *>(data)->sink->cancelled();
}

class WhisperEngine : public Engine {
public:
    WhisperEngine(const std::string & path, const json & options) {
        whisper_context_params p = whisper_context_default_params();
        p.use_gpu = options.value("gpu_layers", -1) != 0;
        ctx_      = whisper_init_from_file_with_params(path.c_str(), p);
        if (!ctx_) {
            fail(OMNI_ERR_LOAD, "whisper.cpp could not load " + path);
        }
        threads_ = options.value("threads", 0);
        if (threads_ <= 0) {
            threads_ = int(std::max(1u, std::min(8u, std::thread::hardware_concurrency())));
        }
    }
    ~WhisperEngine() override { whisper_free(ctx_); }

    json info() const override {
        return {{"engine", "whisper"}, {"architecture", "whisper"}, {"tasks", json::array({"transcribe"})},
                {"multilingual", whisper_is_multilingual(ctx_) != 0}};
    }

    void run(const Request & req, Response & res, Sink & sink) override {
        if (!req.task.empty() && req.task != "transcribe") {
            fail(OMNI_ERR_UNSUPPORTED, "a Whisper model can only transcribe");
        }
        std::vector<float> pcm;
        for (const auto & v : req.inputs) {
            if (media::type_of(v) == media::Type::audio) {
                const Value a = media::to_pcm(v, 1, WHISPER_SAMPLE_RATE);
                const float * f = reinterpret_cast<const float *>(a.data.data());
                pcm.insert(pcm.end(), f, f + a.data.size() / sizeof(float));
            }
        }
        if (pcm.empty()) {
            fail(OMNI_ERR_ARGUMENT, "\"transcribe\" needs an audio file");
        }
        const std::string language =
            req.opt_str("language", whisper_is_multilingual(ctx_) ? "auto" : "en");
        if (language != "auto" && whisper_lang_id(language.c_str()) < 0) {
            fail(OMNI_ERR_ARGUMENT, "unknown language: " + language);
        }

        std::string text;
        Callbacks callbacks{&sink, &text};
        whisper_full_params wp = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
        wp.n_threads                     = threads_;
        wp.language                      = language.c_str();
        wp.translate                     = req.opt("translate", false);
        // timestamps false skips the timestamp tokens: faster, but Whisper then tends to stop a
        // window early and drop words, so it stays on unless asked.
        wp.no_timestamps                 = !req.opt("timestamps", true);
        wp.print_progress                = false;
        wp.print_realtime                = false;
        wp.print_timestamps              = false;
        wp.print_special                 = false;
        wp.new_segment_callback          = on_segment;
        wp.new_segment_callback_user_data = &callbacks;
        wp.abort_callback                = on_abort;
        wp.abort_callback_user_data      = &callbacks;

        const auto start = std::chrono::steady_clock::now();
        const int rc = whisper_full(ctx_, wp, pcm.data(), int(pcm.size()));
        sink.check();
        if (rc != 0) {
            fail(OMNI_ERR_RUN, "transcription failed");
        }
        json segments = json::array();
        for (int i = 0; i < whisper_full_n_segments(ctx_); i++) {
            const std::string s = whisper_full_get_segment_text(ctx_, i);
            text += s;
            segments.push_back({{"start", whisper_full_get_segment_t0(ctx_, i) / 100.0},
                                {"end", whisper_full_get_segment_t1(ctx_, i) / 100.0},
                                {"text", s}});
        }
        if (!text.empty() && text[0] == ' ') {
            text.erase(0, 1);
        }
        res.outputs.push_back(Value::text(text, "text"));
        res.meta["task"]     = "transcribe";
        res.meta["segments"] = segments;
        res.meta["language"] = whisper_lang_str(whisper_full_lang_id(ctx_));
        res.meta["total_ms"] =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    }

private:
    whisper_context * ctx_ = nullptr;
    int               threads_ = 4;
};

} // namespace

std::unique_ptr<Engine> make_whisper_engine(const std::string & path, const json & options, const json &) {
    return std::unique_ptr<Engine>(new WhisperEngine(path, options));
}

} // namespace omni
