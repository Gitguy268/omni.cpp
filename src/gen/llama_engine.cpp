// Generative GGUF models through llama.cpp and libmtmd: chat, code, vision, OCR, transcription,
// embeddings, speech and music.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <optional>

#include "chat.h"
#include "common.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "sampling.h"

#include "../core/internal.h"
#include "../core/media.h"
#include "../core/sniff.h"
#include "llama_engine.h"
#include "mlx_lm.h"

namespace omni {
namespace {

using clock_type = std::chrono::steady_clock;

double ms_since(clock_type::time_point t) {
    return std::chrono::duration<double, std::milli>(clock_type::now() - t).count();
}

// Length of the longest prefix of s that does not end inside a UTF-8 sequence.
size_t utf8_complete(const std::string & s) {
    size_t i = s.size();
    for (int back = 0; back < 3 && i > 0; back++) {
        const unsigned char c = static_cast<unsigned char>(s[i - 1]);
        if (c < 0x80) {
            return s.size();
        }
        i--;
        if (c >= 0xc0) {
            const size_t need = c >= 0xf0 ? 4 : c >= 0xe0 ? 3 : 2;
            return s.size() - i >= need ? s.size() : i;
        }
    }
    return s.size();
}

struct BitmapDeleter {
    void operator()(mtmd_bitmap * b) const { mtmd_bitmap_free(b); }
};
using BitmapPtr = std::unique_ptr<mtmd_bitmap, BitmapDeleter>;

class LlamaEngine : public Engine {
public:
    LlamaEngine(const std::string & path, const json & options, const json & probe)
        : path_(path), options_(options), probe_(probe) {
        llama_backend_init();
        // Llama and Qwen chat models run on MLX when this build has it and the model fits its path;
        // llama.cpp still reads the vocabulary and the chat template. backend: auto | mlx | llama.
        const std::string backend = options.value("backend", std::string("auto"));
        if (probe.value("mlx_folder", false)) {
            // A folder of MLX or Hugging Face weights: MLX only, with a vocabulary file for llama.cpp.
            folder_ = true;
            if (backend == "llama") {
                fail(OMNI_ERR_UNSUPPORTED, "a weights folder runs on MLX only; for llama.cpp convert it first: omni convert");
            }
            std::string why;
            mlx_ = open_mlx_folder(path, options, options.value("ctx", 0), why);
            if (!mlx_) {
                fail(OMNI_ERR_UNSUPPORTED, "MLX cannot run this folder: " + why);
            }
            path_ = mlx_folder_vocab(path, why);
            if (path_.empty()) {
                fail(OMNI_ERR_FORMAT, why);
            }
            load(true);
            return;
        }
        std::string mm = options.value("mmproj", std::string());
        if (mm.empty()) mm = probe.value("mmproj", std::string());
        if ((backend == "auto" || backend == "mlx") && (mm.empty() || mm == "none") && !std::getenv("OMNI_NO_MLX")) {
            std::string why;
            try {
                mlx_ = open_mlx_lm(path, options, options.value("ctx", 0), why);
            } catch (const std::exception & e) {
                why = e.what();
                mlx_.reset();
            }
            if (!mlx_ && backend == "mlx") {
                fail(OMNI_ERR_UNSUPPORTED, "MLX cannot run this model: " + why);
            }
            if (!mlx_) {
                log_message(2, "omni: llama.cpp backend (" + why + ")");
            }
        } else if (backend != "auto" && backend != "llama" && backend != "mlx") {
            fail(OMNI_ERR_ARGUMENT, "backend must be auto, mlx or llama");
        }
        load(mlx_ != nullptr);
    }

    // With vocab_only, llama.cpp keeps only the vocabulary and chat template (MLX runs the model).
    void load(bool vocab_only) {
        const std::string & path    = path_;
        const json &        options = options_;
        const json &        probe   = probe_;
        const int gpu_layers = options.value("gpu_layers", -1);

        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers       = gpu_layers;
        mp.vocab_only         = vocab_only;
#ifdef __EMSCRIPTEN__
        mp.load_mode = LLAMA_LOAD_MODE_NONE; // files picked in the browser cannot be memory-mapped
#endif
        model_                = llama_model_load_from_file(path.c_str(), mp);
        if (!model_) {
            fail(OMNI_ERR_LOAD, "llama.cpp could not load " + path + " (run with -v for details)");
        }
        vocab_ = llama_model_get_vocab(model_);

        std::string mmproj = options.value("mmproj", std::string());
        if (mmproj.empty()) {
            mmproj = probe.value("mmproj", std::string());
        }
        if (mmproj == "none") {
            mmproj.clear();
        }
        mmproj_ = mmproj;

        char buf[256] = {0};
        llama_model_meta_val_str(model_, "general.architecture", buf, sizeof(buf));
        arch_ = buf;
        llama_model_desc(model_, buf, sizeof(buf));
        desc_ = buf;
        embedding_ = mmproj.empty() &&
                     llama_model_meta_val_str(model_, (arch_ + ".pooling_type").c_str(), buf, sizeof(buf)) >= 0;

        const int threads = options.value("threads", 0);
        if (!mmproj.empty()) {
            mtmd_context_params p = mtmd_context_params_default();
            p.use_gpu             = gpu_layers != 0;
            p.warmup              = false;
            if (threads > 0) {
                p.n_threads = threads;
            }
            mctx_ = mtmd_init_from_file(mmproj.c_str(), model_, p);
            if (!mctx_) {
                fail(OMNI_ERR_LOAD, "could not load the projector " + mmproj + " for this model");
            }
        }
        caps_ = mtmd_helper_get_capabilities(model_, mctx_);
        if (caps_.audio_gen) {
            gen_info_ = mtmd_gen_audio_get_info(mctx_);
        }

        if (vocab_only) {
            tmpls_ = common_chat_templates_init(model_, options.value("chat_template", std::string()));
            return;
        }
        llama_context_params cp = llama_context_default_params();
        const int train_ctx     = llama_model_n_ctx_train(model_);
        int n_ctx               = options.value("ctx", 0);
        const bool full_ctx     = caps_.audio_gen && (gen_info_.type == MTMD_GEN_AUDIO_TYPE_YUE2 ||
                                                  gen_info_.type == MTMD_GEN_AUDIO_TYPE_MINIMAX_MUSIC3);
        if (n_ctx <= 0) {
            n_ctx = full_ctx ? 0 : train_ctx > 0 ? std::min(train_ctx, 8192) : 4096;
            if (gen_info_.type == MTMD_GEN_AUDIO_TYPE_YUE2) {
                n_ctx = 24576;
            }
        }
        cp.n_ctx   = n_ctx;
        cp.n_batch = 2048;
        // Some vision models attend non-causally, so a whole image must fit in one micro-batch.
        cp.n_ubatch = caps_.vision ? 2048 : 512;
        if (embedding_) {
            cp.embeddings = true;
            cp.n_batch = cp.n_ubatch = cp.n_ctx;
        }
        if (caps_.audio_gen) {
            cp.embeddings = true; // the audio pipeline reads the hidden state
        }
        if (threads > 0) {
            cp.n_threads = cp.n_threads_batch = threads;
        }
        lctx_ = llama_init_from_model(model_, cp);
        if (!lctx_) {
            fail(OMNI_ERR_LOAD, "not enough memory for a context of " + std::to_string(n_ctx) + " tokens; try a smaller \"ctx\"");
        }
        tmpls_ = common_chat_templates_init(model_, options.value("chat_template", std::string()));
    }

    ~LlamaEngine() override {
        tmpls_.reset();
        if (mctx_) mtmd_free(mctx_);
        if (lctx_) llama_free(lctx_);
        if (model_) llama_model_free(model_);
    }

    json info() const override {
        json j = {{"engine", "llama"}, {"architecture", arch_}, {"description", desc_}, {"tasks", tasks()},
                  {"context", ctx_size()}, {"backend", mlx_ ? "mlx" : "llama.cpp"},
                  {"capabilities",
                   {{"chat", caps_.chat}, {"vision", caps_.vision}, {"audio_input", caps_.audio},
                    {"audio_output", caps_.audio_gen}, {"voice_cloning", caps_.audio_gen_spk_ref},
                    {"duplex", caps_.audio_duplex}, {"streaming_transcription", caps_.audio_stream}}}};
        if (!mmproj_.empty()) {
            j["mmproj"] = mmproj_;
        }
        if (mlx_) {
            j["mlx"] = mlx_->info();
        }
        if (caps_.audio_gen) {
            j["sample_rate"] = gen_info_.sample_rate;
            json voices = json::array();
            for (int32_t i = 0; const char * v = mtmd_gen_audio_voice_name(mctx_, i); i++) {
                voices.push_back(v);
            }
            if (!voices.empty()) {
                j["voices"] = voices;
            }
        }
        return j;
    }

    void run(const Request & req, Response & res, Sink & sink) override {
        std::string task = req.task;
        if (task.empty()) {
            task = default_task(req);
        }
        const auto offered = tasks();
        if (std::find(offered.begin(), offered.end(), task) == offered.end()) {
            std::string list;
            for (const auto & t : offered) {
                list += (list.empty() ? "" : ", ") + t;
            }
            fail(OMNI_ERR_UNSUPPORTED, "this model cannot do \"" + task + "\" (it offers: " +
                                           (list.empty() ? "nothing omni supports" : list) + ")" + missing_hint(task));
        }
        const auto start = clock_type::now();
        if (task == "embed") {
            embed(req, res, sink);
        } else if (task == "speak" || task == "music") {
            generate_audio(req, res, sink, task == "music");
        } else if (task == "talk") {
            run_duplex(model_, lctx_, mctx_, req, res, sink);
        } else {
            generate_text(task, req, res, sink);
        }
        res.meta["task"]     = task;
        res.meta["total_ms"] = ms_since(start);
    }

private:
    std::vector<std::string> tasks() const {
        if (embedding_) {
            return {"embed"};
        }
        if (caps_.audio_gen) {
            if (gen_info_.type == MTMD_GEN_AUDIO_TYPE_YUE2 || gen_info_.type == MTMD_GEN_AUDIO_TYPE_MINIMAX_MUSIC3) {
                return {"music"};
            }
            if (caps_.audio_duplex) {
                return {"talk"};
            }
        }
        std::vector<std::string> out;
        if (caps_.chat) {
            out.push_back("chat");
            out.push_back("complete");
            if (caps_.vision) {
                out.push_back("see");
                out.push_back("ocr");
            }
            if (caps_.audio) {
                out.push_back("transcribe");
            }
        } else if (!caps_.audio_gen && !caps_.audio_stream) {
            out.push_back("complete");
        }
        if (caps_.audio_gen) {
            out.push_back("speak");
        }
        return out;
    }

    std::string missing_hint(const std::string & task) const {
        if (mmproj_.empty() && (task == "see" || task == "ocr" || task == "transcribe" || task == "speak" ||
                                task == "music" || task == "talk")) {
            return ". This task needs the model's mmproj file: put it next to the model or pass --mmproj";
        }
        if (caps_.audio_stream && !caps_.chat && task == "transcribe") {
            return ". Streaming-only transcription models are not supported yet";
        }
        return "";
    }

    std::string default_task(const Request & req) const {
        bool image = false, audio = false;
        for (const auto & v : req.inputs) {
            image |= media::type_of(v) == media::Type::image;
            audio |= media::type_of(v) == media::Type::audio;
        }
        if (embedding_) return "embed";
        const auto t = tasks();
        auto has = [&](const char * n) { return std::find(t.begin(), t.end(), n) != t.end(); };
        if (has("music")) return "music";
        if (has("talk")) return "talk";
        if (has("speak") && !has("chat")) return "speak";
        if (audio && req.text().empty() && has("transcribe")) return "transcribe";
        if (image && has("see")) return "see";
        return has("chat") ? "chat" : "complete";
    }

    std::vector<BitmapPtr> load_media(const Request & req) const {
        std::vector<BitmapPtr> out;
        for (const auto & v : req.inputs) {
            if (v.kind == OMNI_TEXT || v.kind == OMNI_JSON) {
                continue;
            }
            if (!mctx_) {
                fail(OMNI_ERR_UNSUPPORTED, "this model takes text only; images and audio need an mmproj file");
            }
            const media::Type type = media::type_of(v);
            if (type == media::Type::image && !caps_.vision) {
                fail(OMNI_ERR_UNSUPPORTED, "this model cannot see images");
            }
            if (type == media::Type::audio && !caps_.audio) {
                fail(OMNI_ERR_UNSUPPORTED, "this model cannot hear audio");
            }
            mtmd_bitmap * bm = nullptr;
            if (v.kind == OMNI_IMAGE) {
                const Value rgb = media::to_rgb(v);
                bm = mtmd_bitmap_init(rgb.width, rgb.height, rgb.data.data());
            } else if (v.kind == OMNI_AUDIO) {
                const Value pcm = media::to_pcm(v, 1, mtmd_get_audio_sample_rate(mctx_));
                bm = mtmd_bitmap_init_from_audio(pcm.data.size() / sizeof(float),
                                                 reinterpret_cast<const float *>(pcm.data.data()));
            } else if (v.kind == OMNI_FILE && type != media::Type::unknown) {
                bm = mtmd_helper_bitmap_init_from_buf(mctx_, v.data.data(), v.data.size(), false,
                                                      mtmd_helper_init_opt_default()).bitmap;
            }
            if (!bm) {
                fail(OMNI_ERR_ARGUMENT, "cannot decode a media input (PNG, JPEG, BMP, GIF, WAV, MP3 and FLAC work)");
            }
            out.emplace_back(bm);
        }
        return out;
    }

    std::vector<common_chat_msg> build_messages(const std::string & task, const Request & req, size_t n_media) const {
        std::vector<common_chat_msg> messages;
        std::string markers;
        for (size_t i = 0; i < n_media; i++) {
            markers += mtmd_default_marker();
        }
        for (const auto & v : req.inputs) {
            if (v.kind != OMNI_JSON) {
                continue;
            }
            const json j = json::parse(v.str(), nullptr, false);
            const json & list = j.is_object() && j.contains("messages") ? j.at("messages") : j;
            if (!list.is_array()) {
                fail(OMNI_ERR_ARGUMENT, "JSON input must be a list of {\"role\", \"content\"} messages");
            }
            for (const auto & m : list) {
                if (!m.is_object() || !m.contains("role") || !m.contains("content") || !m["role"].is_string() ||
                    !m["content"].is_string()) {
                    fail(OMNI_ERR_ARGUMENT, "each message needs a string role and a string content");
                }
                common_chat_msg msg;
                msg.role    = m["role"];
                msg.content = m["content"];
                messages.push_back(std::move(msg));
            }
        }
        if (!messages.empty()) {
            return messages;
        }
        std::string text = req.text();
        if (task == "ocr" && text.empty() && lower(desc_ + arch_).find("ocr") == std::string::npos) {
            text = "Read all the text in this image. Reply with the text only.";
        }
        // Speech recognition models take the audio alone; general audio models need to be asked.
        if (task == "transcribe" && text.empty() && arch_.find("qwen3vl") == std::string::npos && !asr_model()) {
            text = "Transcribe the speech exactly. Reply with the transcript only.";
        }
        if (text.empty() && n_media == 0) {
            fail(OMNI_ERR_ARGUMENT, "nothing to do: give a prompt or a media file");
        }
        const std::string system = req.opt_str("system");
        if (!system.empty()) {
            common_chat_msg msg;
            msg.role    = "system";
            msg.content = system;
            messages.push_back(std::move(msg));
        }
        common_chat_msg msg;
        msg.role    = "user";
        msg.content = markers + text;
        messages.push_back(std::move(msg));
        return messages;
    }

    bool asr_model() const {
        if (!mctx_ || !caps_.audio) {
            return false;
        }
        const std::string all = lower(desc_ + " " + base_name(mmproj_));
        return all.find("asr") != std::string::npos || all.find("parakeet") != std::string::npos;
    }

    void decode_tokens(const llama_token * tokens, int n, Sink & sink) {
        const int n_batch = int(llama_n_batch(lctx_));
        common_batch batch(lctx_);
        for (int done = 0; done < n;) {
            const int take = std::min(n_batch, n - done);
            batch.clear();
            for (int i = 0; i < take; i++) {
                batch.add(tokens[done + i], n_past_ + i, 0, done + i == n - 1);
            }
            const int rc = llama_process(lctx_, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (rc != 0) {
                reset();
                fail(OMNI_ERR_RUN, rc == 1 ? "the conversation no longer fits the context" : "llama_decode failed");
            }
            done += take;
            n_past_ += take;
            if (sink.cancelled()) {
                reset();
                sink.check();
            }
        }
    }

    int ctx_size() const { return mlx_ ? mlx_->n_ctx() : int(llama_n_ctx(lctx_)); }

    // Moves a model from MLX to llama.cpp, for what only llama.cpp does (grammars, penalties).
    void leave_mlx() {
        if (folder_) {
            fail(OMNI_ERR_UNSUPPORTED, "grammars, JSON schemas and repeat penalties need llama.cpp, so a GGUF file; "
                                       "this weights folder runs on MLX only");
        }
        log_message(2, "omni: this request needs llama.cpp; reloading the model there");
        mlx_.reset();
        tmpls_.reset();
        llama_model_free(model_);
        model_ = nullptr;
        cached_.clear();
        n_past_ = 0;
        load(false);
    }

    void reset() {
        if (mlx_) {
            mlx_->truncate(0);
            cached_.clear();
            n_past_ = 0;
            return;
        }
        llama_memory_clear(llama_get_memory(lctx_), true);
        cached_.clear();
        n_past_ = 0;
    }

    void generate_text(const std::string & task, const Request & req, Response & res, Sink & sink) {
        const std::vector<BitmapPtr> media = load_media(req);
        if ((task == "see" || task == "ocr") && media.empty()) {
            fail(OMNI_ERR_ARGUMENT, "\"" + task + "\" needs an image");
        }
        if (task == "transcribe" && media.empty()) {
            fail(OMNI_ERR_ARGUMENT, "\"transcribe\" needs an audio file");
        }

        std::string prompt;
        std::vector<std::string> stops;
        const bool templated = task != "complete" && llama_model_chat_template(model_, nullptr) != nullptr;
        if (templated) {
            common_chat_templates_inputs in;
            in.messages              = build_messages(task, req, media.size());
            in.add_generation_prompt = true;
            in.use_jinja             = true;
            in.enable_thinking       = req.opt("think", false);
            in.json_schema           = req.options.contains("json_schema") ? req.options["json_schema"].dump() : "";
            const common_chat_params p = common_chat_templates_apply(tmpls_.get(), in);
            prompt = p.prompt.str();
            stops  = p.additional_stops;
            grammar_ = p.grammar;
        } else {
            grammar_.clear();
            prompt = req.text();
            for (size_t i = 0; i < media.size(); i++) {
                prompt = mtmd_default_marker() + prompt;
            }
            if (prompt.empty()) {
                fail(OMNI_ERR_ARGUMENT, "nothing to complete: give a prompt");
            }
        }
        if (req.options.contains("grammar")) {
            grammar_ = req.opt_str("grammar");
        }
        if (req.options.contains("stop")) {
            for (const auto & s : req.options["stop"]) {
                if (s.is_string()) {
                    stops.push_back(s.get<std::string>());
                }
            }
        }

        if (mlx_ && (!grammar_.empty() || req.options.contains("repeat_penalty") || !media.empty())) {
            leave_mlx();
        }
        MlxSampling ms;
        {
            const common_params_sampling d;
            const bool exact_task = task == "transcribe" || task == "ocr";
            ms.temp  = req.opt("temperature", exact_task ? 0.0f : 0.7f);
            ms.top_k = req.opt("top_k", d.top_k);
            ms.top_p = req.opt("top_p", d.top_p);
            ms.min_p = req.opt("min_p", d.min_p);
            ms.seed  = req.opt<uint32_t>("seed", d.seed);
        }

        log_message(3, "omni: prompt:\n" + prompt);
        const auto prompt_start = clock_type::now();
        const int n_ctx = ctx_size();
        int n_prompt = 0;
        if (!media.empty()) {
            reset();
            mtmd_input_text text = {prompt.data(), prompt.size(), true, true};
            std::vector<const mtmd_bitmap *> bitmaps;
            for (const auto & b : media) {
                bitmaps.push_back(b.get());
            }
            mtmd_input_chunks * chunks = mtmd_input_chunks_init();
            int rc = mtmd_tokenize(mctx_, chunks, &text, bitmaps.data(), bitmaps.size());
            if (rc != 0) {
                mtmd_input_chunks_free(chunks);
                fail(OMNI_ERR_ARGUMENT, "could not combine the prompt with the media (is the number of <__media__> markers right?)");
            }
            n_prompt = int(mtmd_helper_get_n_tokens(chunks));
            if (n_prompt >= n_ctx) {
                mtmd_input_chunks_free(chunks);
                fail(OMNI_ERR_ARGUMENT, "prompt has " + std::to_string(n_prompt) + " tokens but the context holds " +
                                            std::to_string(n_ctx) + "; raise \"ctx\"");
            }
            sink.progress(0, n_prompt, "reading");
            llama_pos new_past = 0;
            rc = mtmd_helper_eval_chunks(mctx_, lctx_, chunks, 0, 0, llama_n_batch(lctx_), true, &new_past);
            mtmd_input_chunks_free(chunks);
            if (rc != 0) {
                reset();
                fail(OMNI_ERR_RUN, "could not process the media input");
            }
            n_past_ = new_past;
        } else {
            const std::vector<llama_token> tokens = common_tokenize(vocab_, prompt, true, true);
            n_prompt = int(tokens.size());
            if (n_prompt == 0 || n_prompt >= n_ctx) {
                fail(OMNI_ERR_ARGUMENT, "prompt has " + std::to_string(n_prompt) + " tokens but the context holds " +
                                            std::to_string(n_ctx) + "; raise \"ctx\"");
            }
            // Reuse the part of the context that matches, so a conversation is not read again.
            size_t same = 0;
            while (same < cached_.size() && same + 1 < tokens.size() && cached_[same] == tokens[same]) {
                same++;
            }
            if (mlx_) {
                mlx_->truncate(int(same));
            } else if (same == 0 || !llama_memory_seq_rm(llama_get_memory(lctx_), 0, llama_pos(same), -1)) {
                reset();
                same = 0;
            }
            n_past_ = int(same);
            cached_ = tokens;
            sink.progress(0, n_prompt, "reading");
            bool fed = false;
            if (mlx_) {
                try {
                    mlx_->feed(tokens.data() + same, int(tokens.size() - same), ms, [&] { return sink.cancelled(); });
                    n_past_ = mlx_->pos();
                    fed     = true;
                } catch (const Error & e) {
                    reset();
                    if (std::string(e.what()) != kNonFinite) {
                        throw;
                    }
                    leave_mlx();
                    same    = 0;
                    cached_ = tokens;
                }
            }
            if (!fed) {
                decode_tokens(tokens.data() + same, int(tokens.size() - same), sink);
            }
        }
        const double prompt_ms = ms_since(prompt_start);

        const bool exact = task == "transcribe" || task == "ocr";
        common_params_sampling sp;
        sp.temp           = req.opt("temperature", exact ? 0.0f : 0.7f);
        sp.top_k          = req.opt("top_k", sp.top_k);
        sp.top_p          = req.opt("top_p", sp.top_p);
        sp.min_p          = req.opt("min_p", sp.min_p);
        sp.penalty_repeat = req.opt("repeat_penalty", sp.penalty_repeat);
        sp.seed           = req.opt<uint32_t>("seed", sp.seed);
        if (!grammar_.empty()) {
            sp.grammar = common_grammar(COMMON_GRAMMAR_TYPE_USER, grammar_);
        }
        std::unique_ptr<common_sampler, void (*)(common_sampler *)> smpl(mlx_ ? nullptr : common_sampler_init(model_, sp),
                                                                         common_sampler_free);
        if (!mlx_ && !smpl) {
            fail(OMNI_ERR_ARGUMENT, "invalid sampling settings or grammar");
        }

        const int max_tokens = req.opt("max_tokens", 1024);
        const bool ignore_eos = req.opt("ignore_eos", false); // for benchmarks
        const auto gen_start = clock_type::now();
        std::string out, pending;
        size_t emitted = 0;
        int n_gen = 0;
        const char * finish = "length";
        bool header_done = task != "transcribe" && !asr_model();
        std::optional<common_batch> one;
        if (!mlx_) {
            one.emplace(lctx_);
        }
        while (n_gen < max_tokens) {
            if (sink.cancelled()) {
                finish = "cancelled";
                break;
            }
            // On MLX the token is fed as soon as it is known (more), so the GPU never idles.
            const bool  more = n_gen + 1 < max_tokens && n_past_ + 1 < n_ctx;
            llama_token tok;
            if (mlx_) {
                tok = mlx_->next(more);
            } else {
                tok = common_sampler_sample(smpl.get(), lctx_, -1);
                common_sampler_accept(smpl.get(), tok, true);
            }
            if (llama_vocab_is_eog(vocab_, tok) && !ignore_eos) {
                finish = "stop";
                break;
            }
            n_gen++;
            pending += common_token_to_piece(vocab_, tok, false);
            const size_t ok = utf8_complete(pending);
            out += pending.substr(0, ok);
            pending.erase(0, ok);

            // Qwen3-ASR starts its answer with "language English<asr_text>".
            if (!header_done) {
                const size_t tag = out.find("<asr_text>");
                if (tag != std::string::npos) {
                    res.meta["language"] = out.compare(0, 9, "language ") == 0 ? out.substr(9, tag - 9) : "";
                    out.erase(0, tag + 10);
                    header_done = true;
                } else if (out.size() > 64 || (out.size() >= 9 && out.compare(0, 9, "language ") != 0)) {
                    header_done = true;
                }
            }

            // Hold back text that could turn out to be the start of a stop string.
            size_t stop_at = std::string::npos, hold = 0;
            for (const std::string & s : stops) {
                if (s.empty()) {
                    continue;
                }
                const size_t at = out.find(s, emitted);
                stop_at = std::min(stop_at, at);
                for (size_t k = std::min(s.size() - 1, out.size()); k > 0; k--) {
                    if (out.compare(out.size() - k, k, s, 0, k) == 0) {
                        hold = std::max(hold, k);
                        break;
                    }
                }
            }
            if (stop_at != std::string::npos) {
                out.erase(stop_at);
                finish = "stop";
                break;
            }
            if (header_done && out.size() - hold > emitted) {
                sink.token(out.substr(emitted, out.size() - hold - emitted));
                emitted = out.size() - hold;
            }

            if (n_past_ + 1 >= n_ctx) {
                finish = "context full";
                break;
            }
            if (mlx_) {
                if (more) {
                    n_past_++;
                    cached_.push_back(tok);
                }
                continue;
            }
            one->clear();
            one->add(tok, n_past_, 0, true);
            if (llama_process(lctx_, LLAMA_PROCESS_TYPE_DECODE, one->get()) != 0) {
                reset();
                fail(OMNI_ERR_RUN, "llama_decode failed while generating");
            }
            n_past_++;
            if (media.empty()) {
                cached_.push_back(tok);
            }
        }
        if (out.size() > emitted) {
            sink.token(out.substr(emitted));
        }
        if (!media.empty()) {
            cached_.clear();
        }
        if (std::string(finish) == "cancelled") {
            sink.check();
        }
        const double gen_ms = ms_since(gen_start);
        res.outputs.push_back(Value::text(out, "text"));
        res.meta["prompt_tokens"]     = n_prompt;
        res.meta["completion_tokens"] = n_gen;
        res.meta["prompt_ms"]         = prompt_ms;
        res.meta["generate_ms"]       = gen_ms;
        // Each generated token was sampled and then decoded once, so this is end-to-end speed.
        res.meta["tokens_per_second"] = n_gen > 0 && gen_ms > 0 ? n_gen * 1000.0 / gen_ms : 0.0;
        res.meta["finish"]            = finish;
    }

    void embed(const Request & req, Response & res, Sink & sink) {
        std::vector<std::string> texts;
        for (const auto & v : req.inputs) {
            if (v.kind == OMNI_TEXT) {
                texts.push_back(v.str());
            }
        }
        if (texts.empty()) {
            fail(OMNI_ERR_ARGUMENT, "\"embed\" needs at least one text");
        }
        const int n_embd = llama_model_n_embd_out(model_);
        std::vector<float> all;
        for (size_t i = 0; i < texts.size(); i++) {
            sink.check();
            const auto tokens = common_tokenize(vocab_, texts[i], true, true);
            if (tokens.empty() || tokens.size() > llama_n_ubatch(lctx_)) {
                fail(OMNI_ERR_ARGUMENT, "a text is empty or longer than the context");
            }
            llama_memory_t mem = llama_get_memory(lctx_);
            if (mem) {
                llama_memory_clear(mem, true);
            }
            common_batch batch(lctx_);
            for (size_t t = 0; t < tokens.size(); t++) {
                batch.add(tokens[t], llama_pos(t), 0, true);
            }
            if (llama_process(lctx_, LLAMA_PROCESS_TYPE_DECODE, batch.get()) < 0) {
                fail(OMNI_ERR_RUN, "llama_decode failed while embedding");
            }
            const float * e = llama_pooling_type(lctx_) == LLAMA_POOLING_TYPE_NONE
                                  ? llama_get_embeddings_ith(lctx_, -1)
                                  : llama_get_embeddings_seq(lctx_, 0);
            if (!e) {
                fail(OMNI_ERR_RUN, "the model returned no embedding");
            }
            double norm = 0;
            for (int d = 0; d < n_embd; d++) {
                norm += double(e[d]) * e[d];
            }
            norm = std::sqrt(norm);
            for (int d = 0; d < n_embd; d++) {
                all.push_back(norm > 0 ? float(e[d] / norm) : 0.0f);
            }
            sink.progress(int64_t(i + 1), int64_t(texts.size()), "embedding");
        }
        Value v;
        v.kind  = OMNI_TENSOR;
        v.name  = "embeddings";
        v.dtype = OMNI_F32;
        v.shape = {int64_t(texts.size()), n_embd};
        const uint8_t * p = reinterpret_cast<const uint8_t *>(all.data());
        v.data.assign(p, p + all.size() * sizeof(float));
        res.outputs.push_back(std::move(v));
        reset();
    }

    void generate_audio(const Request & req, Response & res, Sink & sink, bool music) {
        std::string text = req.text();
        std::string voice = req.opt_str("voice");
        const std::string language = req.opt_str("language");
        if (music) {
            const std::string tags = req.opt_str("tags");
            if (text.find("[Tags]") == std::string::npos && gen_info_.type == MTMD_GEN_AUDIO_TYPE_YUE2) {
                if (text.find('[') == std::string::npos && !text.empty() && tags.empty()) {
                    // A bare description is a style, not lyrics.
                    text = "[Tags]\n" + text + "\n[Lyrics]\n[Instrumental]";
                } else {
                    text = "[Tags]\n" + (tags.empty() ? std::string("pop") : tags) + "\n[Lyrics]\n" +
                           (text.empty() ? std::string("[Instrumental]") : text);
                }
            }
        }
        if (text.empty()) {
            fail(OMNI_ERR_ARGUMENT, music ? "describe the music or give lyrics" : "give the text to speak");
        }

        BitmapPtr speaker;
        std::string speaker_text = req.opt_str("speaker_text");
        for (const auto & v : req.inputs) {
            if (media::type_of(v) != media::Type::audio) {
                continue;
            }
            if (!caps_.audio_gen_spk_ref) {
                fail(OMNI_ERR_UNSUPPORTED, "this model cannot clone a voice from audio");
            }
            const Value pcm = media::to_pcm(v, 1, mtmd_get_audio_sample_rate(mctx_) > 0
                                                      ? mtmd_get_audio_sample_rate(mctx_)
                                                      : gen_info_.sample_rate);
            speaker.reset(mtmd_bitmap_init_from_audio(pcm.data.size() / sizeof(float),
                                                      reinterpret_cast<const float *>(pcm.data.data())));
        }

        // Models with built-in voices need one; the first is the default.
        if (gen_info_.n_voices > 0 && !speaker) {
            if (voice.empty()) {
                voice = mtmd_gen_audio_voice_name(mctx_, 0);
            }
            speaker.reset(mtmd_gen_audio_get_voice(mctx_, voice.c_str()));
            if (!speaker) {
                std::string names;
                for (int32_t i = 0; const char * n = mtmd_gen_audio_voice_name(mctx_, i); i++) {
                    names += std::string(i ? ", " : "") + n;
                }
                fail(OMNI_ERR_ARGUMENT, "unknown voice \"" + voice + "\"; this model has: " + names);
            }
        }

        std::string prompt = common_chat_get_tts_prompt(tmpls_.get(), text, language, voice, [&](const std::string & word) {
            char buf[512];
            return mtmd_gen_audio_g2p(mctx_, word.c_str(), buf, sizeof(buf)) > 0 ? std::string(buf) : std::string();
        });
        if (prompt.empty()) {
            prompt = text;
        }

        reset();
        std::unique_ptr<mtmd_helper_gen_audio, void (*)(mtmd_helper_gen_audio *)> gen(
            mtmd_helper_gen_audio_init(lctx_, mctx_), mtmd_helper_gen_audio_free);
        if (!gen) {
            fail(OMNI_ERR_LOAD, "the context is too small for this audio model; raise \"ctx\"");
        }

        mtmd_helper_gen_audio_inp inp = mtmd_helper_gen_audio_inp_default();
        inp.seq_id           = 0;
        inp.prompt           = prompt.c_str();
        inp.prompt_len       = prompt.size();
        inp.speaker_ref      = speaker.get();
        inp.speaker_ref_text = speaker_text.empty() ? nullptr : speaker_text.c_str();
        inp.lang             = language.c_str();
        inp.top_k            = req.opt("top_k", inp.top_k);
        inp.top_p            = req.opt("top_p", inp.top_p);
        inp.temp             = req.opt("temperature", -1.0f);
        inp.seed             = req.opt<uint32_t>("seed", inp.seed);
        inp.speed            = req.opt("speed", 1.0f);
        inp.flow_steps       = req.opt("steps", 0);
        inp.out_type         = MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM;
        const int rc = mtmd_helper_gen_audio_set_input(gen.get(), &inp);
        if (rc != 0) {
            fail(OMNI_ERR_ARGUMENT, rc == 2 ? "the model does not accept one of these audio settings"
                                            : "could not prepare the audio input");
        }
        for (;;) {
            sink.check();
            const int32_t left = mtmd_helper_gen_audio_step_prompt(gen.get(), llama_n_batch(lctx_));
            if (left < 0) {
                fail(OMNI_ERR_RUN, "could not read the prompt");
            }
            if (left == 0) {
                break;
            }
        }

        common_params_sampling sp;
        sp.temp = req.opt("temperature", sp.temp);
        sp.seed = req.opt<uint32_t>("seed", sp.seed);
        std::unique_ptr<common_sampler, void (*)(common_sampler *)> smpl(common_sampler_init(model_, sp), common_sampler_free);
        auto sample = [&]() {
            const llama_token t = common_sampler_sample(smpl.get(), lctx_, -1);
            common_sampler_accept(smpl.get(), t, true);
            return t;
        };

        int limit = req.opt("max_frames", 0);
        if (limit <= 0 && music && req.options.contains("duration") && gen_info_.type == MTMD_GEN_AUDIO_TYPE_YUE2) {
            limit = int(req.opt("duration", 30.0) * 25); // one code per 40 ms
        }
        if (limit <= 0) {
            limit = mtmd_helper_gen_audio_max_frames(gen.get());
        }
        if (limit <= 0) {
            limit = INT32_MAX;
        }

        llama_token token = sample();
        const float * hidden = llama_get_embeddings_ith(lctx_, -1);
        int frames = 0;
        bool stop = false;
        while (!stop && frames < limit) {
            sink.check();
            const float * next = nullptr;
            if (mtmd_helper_gen_audio_step_gen(gen.get(), token, hidden, &next, &stop) != 0) {
                fail(OMNI_ERR_RUN, "audio generation failed at frame " + std::to_string(frames));
            }
            if (!next) {
                break;
            }
            frames++;
            hidden = next;
            token  = sample();
            if (frames % 10 == 0) {
                sink.progress(frames, limit == INT32_MAX ? 0 : limit, "audio frames");
            }
        }

        sink.progress(frames, frames, "decoding audio");
        int32_t rate = 0;
        const char * data = nullptr;
        size_t len = 0;
        int64_t samples = 0;
        if (mtmd_helper_gen_audio_get_output(gen.get(), &rate, &data, &len, &samples) != 0 || len == 0) {
            fail(OMNI_ERR_RUN, "the model produced no audio");
        }
        const int channels = std::max(gen_info_.n_channels, 1);
        std::vector<float> pcm(len / sizeof(float));
        memcpy(pcm.data(), data, pcm.size() * sizeof(float));
        sink.audio(pcm.data(), pcm.size() / channels, channels, rate);
        res.outputs.push_back(media::make_audio(pcm.data(), pcm.size() / channels, channels, rate));
        res.meta["frames"]        = frames;
        res.meta["audio_seconds"] = rate > 0 ? double(pcm.size() / channels) / rate : 0.0;
        reset();
    }

    llama_model *             model_ = nullptr;
    llama_context *           lctx_  = nullptr;
    mtmd_context *            mctx_  = nullptr;
    const llama_vocab *       vocab_ = nullptr;
    common_chat_templates_ptr tmpls_;
    mtmd_helper_cap           caps_{};
    mtmd_gen_audio_info       gen_info_{};
    std::string               arch_, desc_, mmproj_, grammar_;
    bool                      embedding_ = false;
    std::vector<llama_token>  cached_; // tokens currently in the context, text-only runs
    llama_pos                 n_past_ = 0;
    std::unique_ptr<MlxLm>    mlx_;
    bool                      folder_ = false;
    std::string               path_;
    json                      options_, probe_;
};

} // namespace

std::unique_ptr<Engine> make_llama_engine(const std::string & path, const json & options, const json & probe) {
    return std::unique_ptr<Engine>(new LlamaEngine(path, options, probe));
}

} // namespace omni
