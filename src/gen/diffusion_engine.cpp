// Image and video generation through stable-diffusion.cpp.
// SPDX-License-Identifier: MIT
#include <chrono>
#include <cstdlib>
#include <cstring>

#include "stable-diffusion.h"

#include "../core/internal.h"
#include "../core/media.h"
#include "../core/sniff.h"

namespace omni {
namespace {

using OptPtr    = std::unique_ptr<sd_opt_t, void (*)(sd_opt_t *)>;
using TensorPtr = std::unique_ptr<sd_tensor_t, void (*)(sd_tensor_t *)>;
using ResultPtr = std::unique_ptr<sd_result_t, void (*)(sd_result_t *)>;

std::string sd_error() {
    const char * e = sd_get_last_error();
    return e && *e ? e : "unknown error (run with -v for details)";
}

void check(sd_status_t status, const char * what) {
    if (status != SD_STATUS_OK) {
        fail(status == SD_STATUS_CANCELLED ? OMNI_ERR_CANCELLED : OMNI_ERR_ARGUMENT,
             std::string(what) + ": " + sd_error());
    }
}

struct Progress {
    Sink *     sink;
    sd_ctx_t * ctx;
};

void on_progress(const sd_generation_progress_t * p, void * data) {
    Progress * self = static_cast<Progress *>(data);
    self->sink->progress(p->completed, p->total, p->stage ? p->stage : "generating");
    if (self->sink->cancelled()) {
        sd_cancel_generation(self->ctx, SD_CANCEL_ALL);
    }
}

class DiffusionEngine : public Engine {
public:
    DiffusionEngine(const std::string & path, const json & options, const json &) : path_(path) {
        OptPtr opt(sd_ctx_opt_create(), sd_opt_free);
        auto set_path = [&](const char * key, const char * option) {
            const std::string v = options.value(option, std::string());
            if (!v.empty()) {
                if (!file_exists(v)) {
                    fail(OMNI_ERR_IO, std::string("--") + option + ": no such file: " + v);
                }
                check(sd_opt_set_string(opt.get(), key, v.c_str()), key);
            }
        };
        // A model that comes with separate encoders is only the diffusion network.
        const bool split = options.contains("t5xxl") || options.contains("clip_l") || options.contains("clip_g");
        check(sd_opt_set_string(opt.get(), split ? "diffusion_model_path" : "model_path", path.c_str()), "model");
        set_path("vae_path", "vae");
        set_path("t5xxl_path", "t5xxl");
        set_path("clip_l_path", "clip_l");
        set_path("clip_g_path", "clip_g");
        const int threads = options.value("threads", 0);
        if (threads > 0) {
            check(sd_opt_set_int(opt.get(), "n_threads", threads), "threads");
        }
        // "backend" can place single parts, for example "vae=cpu" or "te=cpu".
        std::string backend = options.value("backend", std::string());
        if (backend.empty() && options.value("gpu_layers", -1) == 0) {
            backend = "cpu";
        }
        if (!backend.empty()) {
            check(sd_opt_set_string(opt.get(), "backend", backend.c_str()), "backend");
        }
#ifdef __EMSCRIPTEN__
        check(sd_opt_set_bool(opt.get(), "enable_mmap", false), "mmap"); // browser files cannot be mapped
#endif
        sd_ctx_t * ctx = nullptr;
        check(sd_ctx_create(opt.get(), &ctx), "loading the diffusion model");
        ctx_ = ctx;
        video_ = sd_ctx_supports_video_generation(ctx_);
        image_ = sd_ctx_supports_image_generation(ctx_);
        version_ = sd_get_model_version_name(ctx_);
        if (!video_ && !image_) {
            const std::string why = sd_error();
            sd_ctx_free(ctx_);
            ctx_ = nullptr;
            fail(OMNI_ERR_LOAD, "this file could not be loaded as an image or video model: " + why);
        }
    }

    ~DiffusionEngine() override {
        if (ctx_) {
            sd_ctx_free(ctx_);
        }
    }

    json info() const override {
        json tasks = json::array();
        if (image_) tasks.push_back("image");
        if (video_) tasks.push_back("video");
        return {{"engine", "diffusion"}, {"architecture", version_}, {"tasks", tasks}};
    }

    void run(const Request & req, Response & res, Sink & sink) override {
        std::string task = req.task.empty() ? (image_ ? "image" : "video") : req.task;
        if (!(task == "image" && image_) && !(task == "video" && video_)) {
            fail(OMNI_ERR_UNSUPPORTED, "this model (" + version_ + ") cannot do \"" + task + "\"");
        }
        const bool video = task == "video";
        const std::string prompt = req.text();
        if (prompt.empty()) {
            fail(OMNI_ERR_ARGUMENT, "describe what to generate");
        }
        OptPtr opt(video ? sd_vid_gen_opt_create() : sd_img_gen_opt_create(), sd_opt_free);
        sd_opt_t * o = opt.get();

        // Turbo models are distilled for very few steps without classifier-free guidance.
        const bool turbo = lower(base_name(path_)).find("turbo") != std::string::npos;
        const int width  = req.opt("width", video ? 480 : 512);
        const int height = req.opt("height", video ? 272 : 512);
        if (width < 16 || height < 16 || width > 4096 || height > 4096) {
            fail(OMNI_ERR_ARGUMENT, "width and height must be between 16 and 4096");
        }
        const int steps = req.opt("steps", turbo ? 4 : video ? 20 : 20);
        check(sd_opt_set_string(o, "prompt", prompt.c_str()), "prompt");
        check(sd_opt_set_int(o, "width", width), "width");
        check(sd_opt_set_int(o, "height", height), "height");
        check(sd_opt_set_int(o, "sample.steps", steps), "steps");
        check(sd_opt_set_int(o, "seed", req.opt<int64_t>("seed", -1)), "seed");
        if (req.options.contains("cfg") || turbo) {
            check(sd_opt_set_float(o, "sample.guidance.txt_cfg", req.opt("cfg", 1.0)), "cfg");
        }
        const std::string negative = req.opt_str("negative");
        if (!negative.empty()) {
            check(sd_opt_set_string(o, "negative_prompt", negative.c_str()), "negative");
        }
        const std::string sampler = req.opt_str("sampler");
        if (!sampler.empty()) {
            check(sd_opt_set_string(o, "sample.method", sampler.c_str()), "sampler");
        }
        const std::string scheduler = req.opt_str("scheduler");
        if (!scheduler.empty()) {
            check(sd_opt_set_string(o, "sample.scheduler", scheduler.c_str()), "scheduler");
        }
        if (req.options.contains("flow_shift")) {
            check(sd_opt_set_float(o, "sample.flow_shift", req.opt("flow_shift", 3.0)), "flow_shift");
        }
        if (req.opt("vae_tiling", video)) {
            check(sd_opt_set_bool(o, "vae_tiling.enabled", true), "vae_tiling");
        }
        if (video) {
            check(sd_opt_set_int(o, "video_frames", req.opt("frames", 17)), "frames");
            check(sd_opt_set_int(o, "fps", req.opt("fps", 16)), "fps");
        }

        for (const auto & v : req.inputs) {
            if (media::type_of(v) != media::Type::image) {
                continue;
            }
            const Value rgb = media::to_rgb(v);
            const int64_t shape[] = {3, rgb.width, rgb.height};
            TensorPtr t(sd_tensor_create(SD_TENSOR_U8, 3, shape, rgb.data.data(), rgb.data.size()), sd_tensor_free);
            if (!t) {
                fail(OMNI_ERR_RUN, "cannot prepare the input image: " + sd_error());
            }
            check(sd_opt_set_tensor(o, "init_image", t.get()), "init image");
            check(sd_opt_set_float(o, "strength", req.opt("strength", 0.75)), "strength");
            break;
        }

        // ggml's Metal graph optimizer reorders nodes in a way that turns Wan's output into NaN
        // (white frames). It is read when a backend context starts, so it is switched off around
        // diffusion runs only; chat models keep it.
        const bool had_env = getenv("GGML_METAL_GRAPH_OPTIMIZE_DISABLE") != nullptr;
        if (!had_env) {
            setenv("GGML_METAL_GRAPH_OPTIMIZE_DISABLE", "1", 0);
        }
        Progress progress{&sink, ctx_};
        sd_set_generation_progress_callback(ctx_, on_progress, &progress);
        sd_result_t * raw = nullptr;
        const auto start = std::chrono::steady_clock::now();
        const sd_status_t status = video ? sd_generate_video(ctx_, o, &raw) : sd_generate_image(ctx_, o, &raw);
        sd_set_generation_progress_callback(ctx_, nullptr, nullptr);
        if (!had_env) {
            unsetenv("GGML_METAL_GRAPH_OPTIMIZE_DISABLE");
        }
        ResultPtr result(raw, sd_result_free);
        sink.check();
        check(status, "generation failed");

        const size_t count = sd_result_get_image_count(result.get());
        if (count == 0) {
            fail(OMNI_ERR_RUN, "the model produced no image");
        }
        Value out;
        out.name     = video ? "video" : "image";
        out.kind     = video ? OMNI_VIDEO : OMNI_IMAGE;
        out.channels = 3;
        for (size_t i = 0; i < count; i++) {
            const sd_tensor_t * t = sd_result_get_image(result.get(), i);
            if (!t || sd_tensor_rank(t) < 3 || sd_tensor_dim(t, 0) != 3) {
                fail(OMNI_ERR_RUN, "unexpected image format from the diffusion engine");
            }
            out.width  = int(sd_tensor_dim(t, 1));
            out.height = int(sd_tensor_dim(t, 2));
            const uint8_t * p = static_cast<const uint8_t *>(sd_tensor_data(t));
            const size_t bytes = size_t(out.width) * out.height * 3;
            if (video) {
                out.data.insert(out.data.end(), p, p + bytes);
                out.frames++;
            } else {
                res.outputs.push_back(media::make_image(p, out.width, out.height));
            }
        }
        if (video) {
            out.fps = float(sd_result_get_fps(result.get()));
            res.outputs.push_back(std::move(out));
        }
        res.meta["task"]  = task;
        res.meta["steps"] = steps;
        res.meta["total_ms"] =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    }

private:
    sd_ctx_t *  ctx_ = nullptr;
    std::string path_, version_;
    bool        image_ = false, video_ = false;
};

} // namespace

std::unique_ptr<Engine> make_diffusion_engine(const std::string & path, const json & options, const json & probe) {
    return std::unique_ptr<Engine>(new DiffusionEngine(path, options, probe));
}

} // namespace omni
