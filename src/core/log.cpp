// One log sink for omni and every engine.
// SPDX-License-Identifier: MIT
#include <cstdio>
#include <cstring>
#include <mutex>

#include "ggml.h"
#include "llama.h"
#include "log.h" // llama.cpp common logger
#include "mtmd-helper.h"
#ifdef OMNI_HAS_DIFFUSION
#include "stable-diffusion.h"
#endif
#ifdef OMNI_HAS_WHISPER
#include "whisper.h"
#endif

#include "internal.h"

namespace omni {

static int           g_level = 1;
static omni_log_fn   g_fn    = nullptr;
thread_local bool    whisper_coreml_failed = false;
static void *        g_user  = nullptr;

void log_message(int level, const std::string & text) {
    if (level > g_level || text.empty()) {
        return;
    }
    if (g_fn) {
        g_fn(level, text.c_str(), g_user);
        return;
    }
    fputs(text.c_str(), stderr);
    if (text.back() != '\n') {
        fputc('\n', stderr);
    }
}

bool use_neural_engine(const json & options) {
    if (!options.value("ane", false)) return false;
    if (has_neural_engine()) return true;
    log_message(1, "omni: \"ane\" is ignored: this machine has no Neural Engine that Core ML can use");
    return false;
}

static int from_ggml(ggml_log_level level) {
    static thread_local int last = 2;
    switch (level) {
        case GGML_LOG_LEVEL_ERROR: return last = 0;
        case GGML_LOG_LEVEL_WARN:  return last = 1;
        case GGML_LOG_LEVEL_INFO:  return last = 2;
        case GGML_LOG_LEVEL_DEBUG: return last = 3;
        case GGML_LOG_LEVEL_CONT:  return last;
        default:                   return 3;
    }
}

static void ggml_sink(ggml_log_level level, const char * text, void *) {
    // Engine warnings are mostly notes about the model; keep them out of normal output.
    int l = from_ggml(level);
    if (l == 1) {
        l = 2;
    }
    if (strstr(text, "failed to load Core ML model")) {
        // whisper.cpp always looks for one. Without the option "ane" there is none to find.
        whisper_coreml_failed = true;
        l = 2;
    }
    if (l <= g_level) {
        fputs(text, stderr);
    }
}

#ifdef OMNI_HAS_DIFFUSION
static void sd_sink(sd_log_level_t level, const char * text, void *) {
    const int l = level == SD_LOG_ERROR ? 0 : level == SD_LOG_WARN ? 2 : level == SD_LOG_INFO ? 2 : 3;
    log_message(l, text ? text : "");
}
// The default handler draws a progress bar on stdout; omni reports progress through events.
static void sd_quiet_progress(int, int, float, void *) {}
#endif

void install_engine_logging() {
    static std::once_flag once;
    std::call_once(once, [] {
        llama_log_set(ggml_sink, nullptr);
        ggml_log_set(ggml_sink, nullptr);
        mtmd_helper_log_set(ggml_sink, nullptr);
#ifdef OMNI_HAS_WHISPER
        whisper_log_set(ggml_sink, nullptr);
#endif
#ifdef OMNI_HAS_DIFFUSION
        sd_set_log_callback(sd_sink, nullptr);
        sd_set_progress_callback(sd_quiet_progress, nullptr);
#endif
    });
    // llama.cpp's common library has its own logger and threshold.
    common_log_set_verbosity_thold(g_level >= 3 ? 10 : g_level >= 2 ? 3 : 1);
}

} // namespace omni

extern "C" void omni_set_log(int max_level, omni_log_fn fn, void * user) {
    omni::g_level = max_level;
    omni::g_fn    = fn;
    omni::g_user  = user;
    omni::install_engine_logging();
}
