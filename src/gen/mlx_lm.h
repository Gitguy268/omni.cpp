// Text generation on Apple's MLX, for GGUF decoder models (Llama, Qwen2, Qwen3 and relatives).
// llama.cpp still reads the vocabulary and chat template; MLX runs the network and the sampler.
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include <nlohmann/json.hpp>

namespace omni {

struct MlxSampling {
    float    temp  = 0.7f; // 0 = greedy
    int      top_k = 40;   // 0 = off
    float    top_p = 0.95f;
    float    min_p = 0.05f;
    uint32_t seed  = 0xFFFFFFFF; // random
};

// Thrown by feed() when the network's numbers overflowed (16-bit activations); the caller can
// move the model to llama.cpp, which keeps 32-bit activations.
inline constexpr const char * kNonFinite = "MLX produced non-finite numbers";

class MlxLm {
public:
    virtual ~MlxLm() = default;
    virtual int  n_ctx() const = 0;
    virtual int  pos() const   = 0; // positions in the cache
    // Keeps the first n positions of the cache.
    virtual void truncate(int n) = 0;
    // Reads tokens at pos() and queues the sampling of the token that follows them.
    virtual void feed(const int32_t * tokens, int n, const MlxSampling & s, const std::function<bool()> & cancelled) = 0;
    // Waits for the queued token and returns it. With more, the token is fed straight away and its
    // successor queued, so the GPU never waits for the caller.
    virtual int32_t next(bool more) = 0;
    virtual nlohmann::json info() const = 0;
};

// The MLX version, or "" when this build has no MLX.
std::string mlx_version();

// Null, with the reason in why, when the build, the machine or the model cannot use MLX.
std::unique_ptr<MlxLm> open_mlx_lm(const std::string & gguf_path, const nlohmann::json & options, int n_ctx,
                                   std::string & why);

// An MLX folder (config.json, safetensors and tokenizer.json, as mlx-lm uses them).
std::unique_ptr<MlxLm> open_mlx_folder(const std::string & dir, const nlohmann::json & options, int n_ctx,
                                       std::string & why);

// Writes (once, into the user's cache) a vocabulary-only GGUF built from the folder's tokenizer.json
// and tokenizer_config.json, so llama.cpp can tokenize and apply the chat template. "" and why on failure.
std::string mlx_folder_vocab(const std::string & dir, std::string & why);

// Test hook: the largest relative difference between ggml's and MLX's values over every tensor of
// the file that is repacked (Q4_0, Q4_1, Q8_0 exactly; Q4_K up to 16-bit rounding of its scales). -1 without MLX.
double mlx_repack_error(const std::string & gguf_path, int * n_tensors);

} // namespace omni
