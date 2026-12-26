// doctor, the CartPole environment for policies, and detection boxes on images.
// SPDX-License-Identifier: MIT
#include <cmath>
#include <cstdio>
#include <random>
#include <thread>

#include <sys/stat.h>
#include <unistd.h>

#include "commands.h"
#include "llama.h"

using json = nlohmann::json;
using omni::Value;

namespace cli {

static bool on_path(const char * name) {
    const char * path = getenv("PATH");
    if (!path) return false;
    const std::string p = path;
    size_t start = 0;
    for (;;) {
        const size_t end = p.find(':', start);
        const std::string dir = p.substr(start, end == std::string::npos ? std::string::npos : end - start);
        struct stat st;
        if (!dir.empty() && stat((dir + "/" + name).c_str(), &st) == 0 && (st.st_mode & S_IXUSR)) return true;
        if (end == std::string::npos) return false;
        start = end + 1;
    }
}

int cmd_doctor() {
    printf("omni %s\n\n", omni_version());
    printf("engines\n");
    printf("  llama.cpp             chat, code, vision, OCR, transcription, speech, music, embeddings\n");
    printf("  stable-diffusion.cpp  images and video\n");
    printf("  whisper.cpp           Whisper ggml .bin transcription\n");
    printf("  omni graph            ONNX: vision, text, tabular, policies, raw tensors\n");
#ifdef OMNI_HAS_COREML
    printf("  Core ML               .mlpackage, .mlmodel and .mlmodelc files\n");
#endif
    printf("\n");
    printf("hardware\n  %s\n  threads: %u\n", llama_print_system_info(), std::thread::hardware_concurrency());
    printf("  Neural Engine: %s\n\n", omni::has_neural_engine() ? "yes, used with --ane and by Core ML models" : "none that omni can use");
    printf("optional tools\n");
    const bool ort = access("/opt/homebrew/opt/onnxruntime/lib/libonnxruntime.dylib", R_OK) == 0 ||
                     access("/usr/local/lib/libonnxruntime.so", R_OK) == 0 || getenv("OMNI_ONNXRUNTIME");
    printf("  %-12s %s\n", "onnxruntime", ort ? "found: ONNX models with missing operators are handed over"
                                              : "not found: brew install onnxruntime, for ONNX models omni cannot run itself");
    printf("  %-12s %s\n", "ffmpeg", on_path("ffmpeg") ? "found: video input for vision models"
                                                       : "not found: needed only for video input to vision models");
    printf("  %-12s %s\n", "uv", on_path("uv") ? "found: omni convert works" : "not found: needed for omni convert");
    return 0;
}

// The classic cart-pole balancing task (Barto, Sutton and Anderson 1983), at most 500 steps.
struct CartPole {
    double x = 0, x_dot = 0, theta = 0, theta_dot = 0;
    explicit CartPole(std::mt19937 & rng) {
        std::uniform_real_distribution<double> u(-0.05, 0.05);
        x = u(rng);
        x_dot = u(rng);
        theta = u(rng);
        theta_dot = u(rng);
    }
    bool step(int action) {
        const double g = 9.8, cart = 1.0, pole = 0.1, half = 0.5, force = action == 1 ? 10.0 : -10.0, tau = 0.02;
        const double ct = std::cos(theta), st = std::sin(theta);
        const double temp = (force + pole * half * theta_dot * theta_dot * st) / (cart + pole);
        const double theta_acc = (g * st - ct * temp) / (half * (4.0 / 3.0 - pole * ct * ct / (cart + pole)));
        const double x_acc = temp - pole * half * theta_acc * ct / (cart + pole);
        x += tau * x_dot;
        x_dot += tau * x_acc;
        theta += tau * theta_dot;
        theta_dot += tau * theta_acc;
        return std::fabs(x) <= 2.4 && std::fabs(theta) <= 12 * 2 * M_PI / 360;
    }
};

int run_policy_env(Model & model, const json & options, bool as_json) {
    if (options.value("env", "") != "cartpole") {
        fprintf(stderr, "omni: the built-in environment is \"cartpole\"\n");
        return 1;
    }
    const int episodes = std::max(1, options.value("episodes", 5));
    std::mt19937 rng(options.value("seed", 0u));
    json steps_list = json::array();
    double total = 0;
    for (int e = 0; e < episodes; e++) {
        CartPole cp(rng);
        int steps = 0;
        while (steps < 500) {
            char obs[160];
            snprintf(obs, sizeof(obs), "%.9g %.9g %.9g %.9g", cp.x, cp.x_dot, cp.theta, cp.theta_dot);
            std::vector<Value> out;
            run_model(model, "policy", {Value::text(obs)}, json::object(), out, false);
            const json decision = json::parse(out.at(0).str());
            steps++;
            if (!cp.step(decision.value("action", 0))) break;
        }
        total += steps;
        steps_list.push_back(steps);
        if (!as_json) printf("episode %d: balanced for %d of 500 steps\n", e + 1, steps);
    }
    if (as_json) {
        printf("%s\n", json({{"env", "cartpole"}, {"steps", steps_list}, {"average", total / episodes}}).dump(2).c_str());
    } else {
        printf("average %.1f of 500\n", total / episodes);
    }
    return 0;
}

void draw_boxes(const std::vector<Value> & inputs, const std::vector<Value> & outputs, const std::string & path) {
    const Value * image = nullptr;
    for (const auto & v : inputs) {
        if (omni::media::type_of(v) == omni::media::Type::image) image = &v;
    }
    if (!image || outputs.empty()) return;
    Value rgb = omni::media::to_rgb(*image);
    const json found = json::parse(outputs[0].str(), nullptr, false);
    if (!found.is_object() || !found.contains("objects")) return;
    static const uint8_t colors[][3] = {{230, 25, 75}, {60, 180, 75}, {0, 130, 200}, {245, 130, 48}, {145, 30, 180}};
    int k = 0;
    for (const auto & o : found["objects"]) {
        const auto & b = o["box"];
        const uint8_t * c = colors[k++ % 5];
        const int x1 = int(b[0].get<double>()), y1 = int(b[1].get<double>());
        const int x2 = int(b[2].get<double>()), y2 = int(b[3].get<double>());
        auto put = [&](int x, int y) {
            if (x < 0 || y < 0 || x >= rgb.width || y >= rgb.height) return;
            uint8_t * p = rgb.data.data() + (size_t(y) * rgb.width + x) * 3;
            p[0] = c[0];
            p[1] = c[1];
            p[2] = c[2];
        };
        for (int t = 0; t < 3; t++) {
            for (int x = x1; x <= x2; x++) {
                put(x, y1 + t);
                put(x, y2 - t);
            }
            for (int y = y1; y <= y2; y++) {
                put(x1 + t, y);
                put(x2 - t, y);
            }
        }
    }
    omni::media::write_file(path, omni::media::encode_png(rgb));
    fprintf(stderr, "wrote %s\n", path.c_str());
}

} // namespace cli
