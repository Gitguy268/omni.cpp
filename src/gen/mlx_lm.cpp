// Text generation on MLX for GGUF decoder models. See mlx_lm.h.
//
// Weights are converted from GGUF blocks to MLX's affine quantization when the model is loaded.
// Q4_0, Q4_1, Q8_0 and Q4_K map onto MLX groups of 32 exactly (the same numbers, repacked);
// other block types are expanded and quantized again to the nearest MLX bit width.
// The decoder follows mlx-lm (MIT, Apple) for Llama and Qwen.
// SPDX-License-Identifier: MIT
#include "mlx_lm.h"

#include "../core/internal.h"

#ifdef OMNI_HAS_MLX
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <limits>
#include <optional>
#include <random>
#include <thread>
#include <unordered_map>
#include <vector>

#include <mlx/backend/metal/metal.h>
#include <mlx/mlx.h>

#include "ggml.h"
#include "gguf.h"
#endif

namespace omni {

#ifndef OMNI_HAS_MLX

std::string mlx_version() {
    return "";
}

std::unique_ptr<MlxLm> open_mlx_lm(const std::string &, const nlohmann::json &, int, std::string & why) {
    why = "this build has no MLX";
    return nullptr;
}

double mlx_repack_error(const std::string &, int *) {
    return -1;
}

#else

namespace mx = mlx::core;
using A      = mx::array;

std::string mlx_version() {
    return mx::version();
}

namespace {

// ------------------------------------------------------------------------------------- GGUF file

struct GgufFile {
    gguf_context *  g    = nullptr;
    ggml_context *  meta = nullptr;
    const uint8_t * data = nullptr; // start of the tensor data
    void *          map  = nullptr;
    size_t          size = 0;

    explicit GgufFile(const std::string & path) {
        gguf_init_params p{true, &meta};
        g = gguf_init_from_file(path.c_str(), p);
        if (!g) {
            fail(OMNI_ERR_FORMAT, "could not read " + path);
        }
        const int fd = open(path.c_str(), O_RDONLY);
        struct stat st {};
        if (fd < 0 || fstat(fd, &st) != 0) {
            if (fd >= 0) close(fd);
            fail(OMNI_ERR_LOAD, "could not open " + path);
        }
        size = size_t(st.st_size);
        map  = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (map == MAP_FAILED) {
            map = nullptr;
            fail(OMNI_ERR_LOAD, "could not map " + path);
        }
        data = static_cast<const uint8_t *>(map) + gguf_get_data_offset(g);
    }
    ~GgufFile() {
        if (map) munmap(map, size);
        if (meta) ggml_free(meta);
        if (g) gguf_free(g);
    }

    bool has(const std::string & key) const { return gguf_find_key(g, key.c_str()) >= 0; }

    double num(const std::string & key, double fallback) const {
        const int64_t id = gguf_find_key(g, key.c_str());
        if (id < 0) return fallback;
        switch (gguf_get_kv_type(g, id)) {
        case GGUF_TYPE_UINT8: return gguf_get_val_u8(g, id);
        case GGUF_TYPE_INT8: return gguf_get_val_i8(g, id);
        case GGUF_TYPE_UINT16: return gguf_get_val_u16(g, id);
        case GGUF_TYPE_INT16: return gguf_get_val_i16(g, id);
        case GGUF_TYPE_UINT32: return gguf_get_val_u32(g, id);
        case GGUF_TYPE_INT32: return gguf_get_val_i32(g, id);
        case GGUF_TYPE_UINT64: return double(gguf_get_val_u64(g, id));
        case GGUF_TYPE_INT64: return double(gguf_get_val_i64(g, id));
        case GGUF_TYPE_FLOAT32: return gguf_get_val_f32(g, id);
        case GGUF_TYPE_FLOAT64: return gguf_get_val_f64(g, id);
        default: return fallback;
        }
    }

    std::string str(const std::string & key) const {
        const int64_t id = gguf_find_key(g, key.c_str());
        return id >= 0 && gguf_get_kv_type(g, id) == GGUF_TYPE_STRING ? gguf_get_val_str(g, id) : "";
    }

    ggml_tensor * tensor(const std::string & name) const { return ggml_get_tensor(meta, name.c_str()); }

    const uint8_t * bytes(const std::string & name) const {
        const int64_t id = gguf_find_tensor(g, name.c_str());
        return data + gguf_get_tensor_offset(g, id);
    }
};

// ----------------------------------------------------------------------------- weight conversion

// A linear layer: float weights [out, in], or MLX affine quantization in groups of gs.
struct Lin {
    std::optional<A> w, scales, biases, bias;
    int              bits = 0, gs = 0;
};

float fp16(const uint8_t * p) {
    uint16_t h;
    memcpy(&h, p, 2);
    return ggml_fp16_to_fp32(h);
}

void parallel_rows(int64_t rows, const std::function<void(int64_t, int64_t)> & fn) {
    const int64_t n = std::max<int64_t>(1, std::min<int64_t>(std::thread::hardware_concurrency(), rows / 64));
    std::vector<std::thread> pool;
    for (int64_t t = 0; t < n; t++) {
        const int64_t a = rows * t / n, b = rows * (t + 1) / n;
        pool.emplace_back(fn, a, b);
    }
    for (auto & th : pool) th.join();
}

// Packs 32 values of `bits` (4 or 8) into MLX's little-endian uint32 words.
inline void pack32(const uint8_t * v, int bits, uint32_t * out) {
    const int per = 32 / bits;
    for (int w = 0; w < 32 / per; w++) {
        uint32_t word = 0;
        for (int i = 0; i < per; i++) {
            word |= uint32_t(v[w * per + i]) << (bits * i);
        }
        out[w] = word;
    }
}

inline void scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

// Exact repacking of one row of GGUF blocks into 4- or 8-bit MLX groups of 32.
// Returns false for block types that need a requantization instead.
bool repack_row(ggml_type type, const uint8_t * src, int64_t cols, uint32_t * wq, float * sc, float * bi) {
    uint8_t v[32];
    switch (type) {
    case GGML_TYPE_Q4_0:
        for (int64_t b = 0; b < cols / 32; b++, src += 18) {
            const float d = fp16(src);
            for (int j = 0; j < 16; j++) {
                v[j]      = src[2 + j] & 15;
                v[j + 16] = src[2 + j] >> 4;
            }
            pack32(v, 4, wq + b * 4);
            sc[b] = d;
            bi[b] = -8.0f * d;
        }
        return true;
    case GGML_TYPE_Q4_1:
        for (int64_t b = 0; b < cols / 32; b++, src += 20) {
            for (int j = 0; j < 16; j++) {
                v[j]      = src[4 + j] & 15;
                v[j + 16] = src[4 + j] >> 4;
            }
            pack32(v, 4, wq + b * 4);
            sc[b] = fp16(src);
            bi[b] = fp16(src + 2);
        }
        return true;
    case GGML_TYPE_Q8_0:
        for (int64_t b = 0; b < cols / 32; b++, src += 34) {
            const float d = fp16(src);
            for (int j = 0; j < 32; j++) {
                v[j] = uint8_t(int(int8_t(src[2 + j])) + 128);
            }
            pack32(v, 8, wq + b * 8);
            sc[b] = d;
            bi[b] = -128.0f * d;
        }
        return true;
    case GGML_TYPE_Q4_K:
        for (int64_t s = 0; s < cols / 256; s++, src += 144) {
            const float     d = fp16(src), dmin = fp16(src + 2);
            const uint8_t * scales = src + 4;
            const uint8_t * q      = src + 16;
            for (int j = 0; j < 4; j++, q += 32) {
                for (int half = 0; half < 2; half++) {
                    uint8_t s6, m6;
                    scale_min_k4(2 * j + half, scales, s6, m6);
                    for (int l = 0; l < 32; l++) {
                        v[l] = half ? q[l] >> 4 : q[l] & 15;
                    }
                    const int64_t g = s * 8 + 2 * j + half;
                    pack32(v, 4, wq + g * 4);
                    sc[g] = d * s6;
                    bi[g] = -dmin * m6;
                }
            }
        }
        return true;
    default: return false;
    }
}

int exact_bits(ggml_type t) {
    switch (t) {
    case GGML_TYPE_Q4_0:
    case GGML_TYPE_Q4_1:
    case GGML_TYPE_Q4_K: return 4;
    case GGML_TYPE_Q8_0: return 8;
    default: return 0;
    }
}

// MLX bit width used when a block type has to be quantized again.
int requant_bits(ggml_type t) {
    switch (t) {
    case GGML_TYPE_Q5_0:
    case GGML_TYPE_Q5_1:
    case GGML_TYPE_Q5_K: return 5;
    case GGML_TYPE_Q6_K: return 6;
    default: return 4;
    }
}

struct Loader {
    const GgufFile & f;
    mx::Dtype        dt;
    std::string      requant_note;

    // Float tensor in the compute type, shape as in the file (rows outermost).
    A floats(const std::string & name) {
        ggml_tensor * t = f.tensor(name);
        if (!t) fail(OMNI_ERR_FORMAT, "missing tensor " + name);
        mx::Shape shape;
        for (int i = ggml_n_dims(t) - 1; i >= 0; i--) shape.push_back(int(t->ne[i]));
        const uint8_t * p = f.bytes(name);
        const int64_t   n = ggml_nelements(t);
        if (t->type == GGML_TYPE_F32) {
            return mx::astype(A(reinterpret_cast<const float *>(p), shape, mx::float32), dt);
        }
        if (t->type == GGML_TYPE_F16) {
            return mx::astype(A(reinterpret_cast<const mx::float16_t *>(p), shape, mx::float16), dt);
        }
        if (t->type == GGML_TYPE_BF16) {
            return mx::astype(A(reinterpret_cast<const mx::bfloat16_t *>(p), shape, mx::bfloat16), dt);
        }
        std::vector<float> out(n);
        const auto *       tr  = ggml_get_type_traits(t->type);
        const int64_t      row = t->ne[0], rows = n / row;
        const size_t       rb  = ggml_row_size(t->type, row);
        parallel_rows(rows, [&](int64_t a, int64_t b) {
            for (int64_t r = a; r < b; r++) tr->to_float(p + r * rb, out.data() + r * row, row);
        });
        return mx::astype(A(out.data(), shape, mx::float32), dt);
    }

    Lin linear(const std::string & base) {
        Lin           l;
        ggml_tensor * t = f.tensor(base + ".weight");
        if (!t) fail(OMNI_ERR_FORMAT, "missing tensor " + base + ".weight");
        if (f.tensor(base + ".bias")) {
            l.bias = floats(base + ".bias");
        }
        const int64_t cols = t->ne[0], rows = ggml_nelements(t) / cols;
        const int     bits = exact_bits(t->type);
        if (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16) {
            l.w = mx::reshape(floats(base + ".weight"), {int(rows), int(cols)});
            return l;
        }
        if (bits && cols % 32 == 0) {
            const int64_t         groups = cols / 32;
            std::vector<uint32_t> wq(rows * groups * bits);
            std::vector<float>    sc(rows * groups), bi(rows * groups);
            const uint8_t *       p  = f.bytes(base + ".weight");
            const size_t          rb = ggml_row_size(t->type, cols);
            parallel_rows(rows, [&](int64_t a, int64_t b) {
                for (int64_t r = a; r < b; r++) {
                    repack_row(t->type, p + r * rb, cols, wq.data() + r * groups * bits, sc.data() + r * groups,
                               bi.data() + r * groups);
                }
            });
            l.w      = A(wq.data(), {int(rows), int(groups * bits)}, mx::uint32);
            l.scales = mx::astype(A(sc.data(), {int(rows), int(groups)}, mx::float32), dt);
            l.biases = mx::astype(A(bi.data(), {int(rows), int(groups)}, mx::float32), dt);
            l.bits   = bits;
            l.gs     = 32;
            mx::eval({*l.w, *l.scales, *l.biases});
            return l;
        }
        // Other block types: expand to floats and quantize again on the GPU, a slice of rows at a
        // time so a large embedding table never sits in memory as 32-bit floats.
        const int       q  = requant_bits(t->type);
        const int       gs = cols % 64 == 0 ? 64 : 32;
        const auto *    tr = ggml_get_type_traits(t->type);
        const uint8_t * p  = f.bytes(base + ".weight");
        const size_t    rb = ggml_row_size(t->type, cols);
        const int64_t   step = std::max<int64_t>(1, (int64_t(64) << 20) / (cols * 4));
        std::vector<A>  ws, ss, bs;
        std::vector<float> buf;
        for (int64_t r0 = 0; r0 < rows; r0 += step) {
            const int64_t n = std::min(step, rows - r0);
            buf.resize(n * cols);
            parallel_rows(n, [&](int64_t a, int64_t b) {
                for (int64_t r = a; r < b; r++) tr->to_float(p + (r0 + r) * rb, buf.data() + r * cols, cols);
            });
            auto part = mx::quantize(mx::astype(A(buf.data(), {int(n), int(cols)}, mx::float32), dt), gs, q);
            mx::eval(part);
            ws.push_back(part[0]), ss.push_back(part[1]), bs.push_back(part[2]);
        }
        l.w      = ws.size() == 1 ? ws[0] : mx::concatenate(ws, 0);
        l.scales = ss.size() == 1 ? ss[0] : mx::concatenate(ss, 0);
        l.biases = bs.size() == 1 ? bs[0] : mx::concatenate(bs, 0);
        l.bits = q, l.gs = gs;
        mx::eval({*l.w, *l.scales, *l.biases});
        requant_note = std::string(ggml_type_name(t->type)) + " requantized to " + std::to_string(q) + "-bit";
        return l;
    }
};

A apply(const Lin & l, const A & x) {
    A y = l.bits ? mx::quantized_matmul(x, *l.w, *l.scales, *l.biases, true, l.gs, l.bits)
                 : mx::matmul(x, mx::transpose(*l.w));
    return l.bias ? mx::add(y, *l.bias) : y;
}

A embed_rows(const Lin & e, const A & tok) {
    if (!e.bits) return mx::take(*e.w, tok, 0);
    return mx::dequantize(mx::take(*e.w, tok, 0), mx::take(*e.scales, tok, 0), mx::take(*e.biases, tok, 0), e.gs,
                          e.bits);
}

// ------------------------------------------------------------------------------------------ model

struct Layer {
    A                  attn_norm, ffn_norm;
    std::optional<A>   q_norm, k_norm;
    Lin                q, k, v, o, gate, up, down;
};

std::vector<A> swiglu_impl(const std::vector<A> & in) {
    const A & g = in[0];
    return {mx::multiply(mx::multiply(g, mx::sigmoid(g)), in[1])};
}

class Lm : public MlxLm {
public:
    Lm(GgufFile & f, const std::string & arch, const nlohmann::json & options, int n_ctx) : arch_(arch) {
        const std::string want = options.value("mlx_dtype", std::string("f16"));
        dt_ = want == "bf16" ? mx::bfloat16 : want == "f32" ? mx::float32 : mx::float16;
        auto k = [&](const char * s) { return arch + "." + s; };
        n_layer_ = int(f.num(k("block_count"), 0));
        n_embd_  = int(f.num(k("embedding_length"), 0));
        n_head_  = int(f.num(k("attention.head_count"), 0));
        n_kv_    = int(f.num(k("attention.head_count_kv"), n_head_));
        hd_      = int(f.num(k("attention.key_length"), n_head_ ? n_embd_ / n_head_ : 0));
        rope_d_  = int(f.num(k("rope.dimension_count"), hd_));
        eps_     = float(f.num(k("attention.layer_norm_rms_epsilon"), 1e-6));
        base_    = float(f.num(k("rope.freq_base"), 10000));
        // GGUF stores Llama's q and k rows interleaved for llama.cpp's rotation; Qwen keeps NeoX order.
        traditional_ = arch == "llama";
        const int train = int(f.num(k("context_length"), 4096));
        n_ctx_          = n_ctx > 0 ? std::min(n_ctx, train) : std::min(train, 8192);

        Loader ld{f, dt_, ""};
        tok_ = ld.linear("token_embd");
        out_ = f.tensor("output.weight") ? ld.linear("output") : tok_;
        out_norm_ = ld.floats("output_norm.weight");
        if (f.tensor("rope_freqs.weight")) {
            // Llama 3 stores per-frequency divisors; MLX takes the periods.
            A factors = mx::astype(ld.floats("rope_freqs.weight"), mx::float32);
            A dims    = mx::divide(mx::arange(0.0, double(rope_d_), 2.0), A(float(rope_d_)));
            freqs_    = mx::multiply(factors, mx::power(A(base_), dims));
        }
        for (int i = 0; i < n_layer_; i++) {
            const std::string p = "blk." + std::to_string(i) + ".";
            Layer             L{ld.floats(p + "attn_norm.weight"), ld.floats(p + "ffn_norm.weight")};
            if (f.tensor(p + "attn_q_norm.weight")) {
                L.q_norm = ld.floats(p + "attn_q_norm.weight");
                L.k_norm = ld.floats(p + "attn_k_norm.weight");
            }
            L.q    = ld.linear(p + "attn_q");
            L.k    = ld.linear(p + "attn_k");
            L.v    = ld.linear(p + "attn_v");
            L.o    = ld.linear(p + "attn_output");
            L.gate = ld.linear(p + "ffn_gate");
            L.up   = ld.linear(p + "ffn_up");
            L.down = ld.linear(p + "ffn_down");
            layers_.push_back(std::move(L));
        }
        note_ = ld.requant_note;
        std::vector<A> all = {out_norm_};
        for (auto & L : layers_) {
            all.push_back(L.attn_norm);
            all.push_back(L.ffn_norm);
            if (L.q_norm) all.push_back(*L.q_norm), all.push_back(*L.k_norm);
            for (Lin * l : {&L.q, &L.k, &L.v, &L.o}) if (l->bias) all.push_back(*l->bias);
        }
        if (freqs_) all.push_back(*freqs_);
        if (!tok_.bits) all.push_back(*tok_.w);
        if (!out_.bits) all.push_back(*out_.w);
        mx::eval(all);
        swiglu_ = mx::compile(swiglu_impl, true);
        key_    = mx::random::key(uint64_t(std::random_device{}()));
    }

    int n_ctx() const override { return n_ctx_; }
    int pos() const override { return pos_; }

    void truncate(int n) override {
        drop_pending();
        pos_ = std::min(pos_, std::max(0, n));
    }

    void feed(const int32_t * tokens, int n, const MlxSampling & s, const std::function<bool()> & cancelled) override {
        drop_pending();
        samp_ = s;
        if (s.seed != 0xFFFFFFFF) key_ = mx::random::key(s.seed);
        if (n <= 0) fail(OMNI_ERR_ARGUMENT, "nothing to read");
        const int chunk = 512;
        for (int done = 0; done < n;) {
            const int take = std::min(chunk, n - done);
            A         tok  = A(tokens + done, {1, take}, mx::int32);
            if (done + take < n) {
                forward(tok, false);
                std::vector<A> kv;
                for (auto & c : k_cache_) kv.push_back(c);
                for (auto & c : v_cache_) kv.push_back(c);
                mx::eval(kv);
                if (cancelled && cancelled()) {
                    pos_ -= done + take;
                    fail(OMNI_ERR_CANCELLED, "cancelled");
                }
            } else {
                A logits = forward(tok, true);
                A finite = mx::all(mx::isfinite(logits));
                pending_ = sample(logits);
                mx::eval({finite, *pending_});
                if (!finite.item<bool>()) {
                    pending_.reset();
                    pos_ -= n;
                    fail(OMNI_ERR_RUN, kNonFinite);
                }
            }
            done += take;
        }
    }

    int32_t next(bool more) override {
        if (!pending_) fail(OMNI_ERR_RUN, "nothing queued");
        if (!more) {
            const int32_t t = pending_->item<int32_t>();
            pending_.reset();
            return t;
        }
        // Build the next step before waiting, and queue it only after the wait: by then the previous
        // step is done, so its cache buffers are free and MLX updates them in place instead of copying.
        A             following = sample(forward(mx::reshape(*pending_, {1, 1}), true));
        const int32_t t         = pending_->item<int32_t>();
        mx::async_eval(following);
        pending_ = following;
        return t;
    }

    nlohmann::json info() const override {
        nlohmann::json j = {{"backend", "mlx"}, {"mlx", mx::version()}, {"architecture", arch_},
                            {"bits", tok_.bits ? layers_[0].q.bits : 16},
                            {"dtype", dt_ == mx::bfloat16 ? "bf16" : dt_ == mx::float32 ? "f32" : "f16"}};
        if (!note_.empty()) j["note"] = note_;
        return j;
    }

private:
    void drop_pending() {
        if (pending_) {
            mx::eval(*pending_);
            pending_.reset();
        }
    }

    void grow(int need) {
        if (need <= cap_) return;
        const int step = 256;
        const int cap  = std::min(n_ctx_ + step, (need + step - 1) / step * step);
        for (int l = 0; l < n_layer_; l++) {
            A k = mx::zeros({1, n_kv_, cap - cap_, hd_}, dt_), v = mx::zeros({1, n_kv_, cap - cap_, hd_}, dt_);
            if (cap_ == 0) {
                k_cache_.push_back(k);
                v_cache_.push_back(v);
            } else {
                k_cache_[l] = mx::concatenate({k_cache_[l], k}, 2);
                v_cache_[l] = mx::concatenate({v_cache_[l], v}, 2);
            }
        }
        cap_ = cap;
    }

    // tok: int32 [1, T] at positions pos_.. pos_+T-1. Returns the logits after the last token.
    A forward(const A & tok, bool logits) {
        const int T = tok.shape(1), p0 = pos_;
        if (p0 + T > n_ctx_) fail(OMNI_ERR_ARGUMENT, "the conversation no longer fits the context");
        grow(p0 + T);
        A x = mx::astype(embed_rows(tok_, tok), dt_);
        const std::optional<float> base = freqs_ ? std::nullopt : std::optional<float>(base_);
        for (int l = 0; l < n_layer_; l++) {
            const Layer & L = layers_[l];
            A             h = mx::fast::rms_norm(x, L.attn_norm, eps_);
            A             q = mx::reshape(apply(L.q, h), {1, T, n_head_, hd_});
            A             k = mx::reshape(apply(L.k, h), {1, T, n_kv_, hd_});
            A             v = mx::reshape(apply(L.v, h), {1, T, n_kv_, hd_});
            if (L.q_norm) {
                q = mx::fast::rms_norm(q, *L.q_norm, eps_);
                k = mx::fast::rms_norm(k, *L.k_norm, eps_);
            }
            q = mx::transpose(q, {0, 2, 1, 3});
            k = mx::transpose(k, {0, 2, 1, 3});
            v = mx::transpose(v, {0, 2, 1, 3});
            q = mx::fast::rope(q, rope_d_, traditional_, base, 1.0f, p0, freqs_);
            k = mx::fast::rope(k, rope_d_, traditional_, base, 1.0f, p0, freqs_);
            k_cache_[l] = mx::slice_update(k_cache_[l], k, {0, 0, p0, 0}, {1, n_kv_, p0 + T, hd_});
            v_cache_[l] = mx::slice_update(v_cache_[l], v, {0, 0, p0, 0}, {1, n_kv_, p0 + T, hd_});
            A kk = mx::slice(k_cache_[l], {0, 0, 0, 0}, {1, n_kv_, p0 + T, hd_});
            A vv = mx::slice(v_cache_[l], {0, 0, 0, 0}, {1, n_kv_, p0 + T, hd_});
            A o  = mx::fast::scaled_dot_product_attention(q, kk, vv, 1.0f / std::sqrt(float(hd_)), -1,
                                                          T > 1 ? "causal" : "");
            o    = mx::reshape(mx::transpose(o, {0, 2, 1, 3}), {1, T, n_head_ * hd_});
            x    = mx::add(x, apply(L.o, o));
            h    = mx::fast::rms_norm(x, L.ffn_norm, eps_);
            x = mx::add(x, apply(L.down, swiglu_({apply(L.gate, h), apply(L.up, h)})[0]));
        }
        pos_ = p0 + T;
        if (!logits) return x;
        x = mx::fast::rms_norm(mx::slice(x, {0, T - 1, 0}, {1, T, n_embd_}), out_norm_, eps_);
        return mx::astype(mx::reshape(apply(out_, x), {-1}), mx::float32);
    }

    // llama.cpp's order: top-k, top-p and min-p on the plain distribution, then the temperature.
    A sample(const A & logits) {
        if (samp_.temp <= 0) return mx::astype(mx::argmax(logits, 0), mx::int32);
        const int        V = logits.shape(0);
        A                cand = logits;
        std::optional<A> idx;
        if (samp_.top_k > 0 && samp_.top_k < V) {
            idx  = mx::slice(mx::argpartition(mx::negative(logits), samp_.top_k - 1), {0}, {samp_.top_k});
            cand = mx::take(logits, *idx);
        }
        const float ninf = -std::numeric_limits<float>::infinity();
        if (samp_.top_p > 0 && samp_.top_p < 1) {
            A order  = mx::argsort(mx::negative(cand));
            A sorted = mx::take(cand, order);
            A p      = mx::softmax(sorted, 0);
            A before = mx::subtract(mx::cumsum(p, 0), p);
            cand     = mx::where(mx::less(before, A(samp_.top_p)), sorted, A(ninf));
            idx      = idx ? mx::take(*idx, order) : order;
        }
        if (samp_.min_p > 0) {
            A p  = mx::softmax(cand, 0);
            cand = mx::where(mx::greater_equal(p, mx::multiply(mx::max(p), A(samp_.min_p))), cand, A(ninf));
        }
        auto keys = mx::random::split(key_);
        key_      = keys.first;
        A pick    = mx::random::categorical(mx::divide(cand, A(samp_.temp)), 0, keys.second);
        return mx::astype(idx ? mx::take(*idx, pick) : pick, mx::int32);
    }

    std::string        arch_, note_;
    mx::Dtype          dt_ = mx::float16;
    int                n_layer_ = 0, n_embd_ = 0, n_head_ = 0, n_kv_ = 0, hd_ = 0, rope_d_ = 0, n_ctx_ = 0;
    float              eps_ = 1e-6f, base_ = 10000;
    bool               traditional_ = false;
    Lin                tok_, out_;
    A                  out_norm_{0.0f};
    std::optional<A>   freqs_;
    std::vector<Layer> layers_;
    std::vector<A>     k_cache_, v_cache_;
    int                cap_ = 0, pos_ = 0;
    std::optional<A>   pending_;
    MlxSampling        samp_;
    A                  key_{0.0f};
    std::function<std::vector<A>(const std::vector<A> &)> swiglu_;
};

} // namespace

double mlx_repack_error(const std::string & path, int * n_tensors) {
    GgufFile f(path);
    Loader   ld{f, mx::float32, ""};
    double   worst = 0;
    int      n     = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(f.g); i++) {
        const std::string name = gguf_get_tensor_name(f.g, i);
        ggml_tensor *     t    = f.tensor(name);
        if (!exact_bits(t->type) || t->ne[0] % 32 != 0 || name.size() < 7 ||
            name.compare(name.size() - 7, 7, ".weight") != 0) {
            continue;
        }
        Lin           l    = ld.linear(name.substr(0, name.size() - 7));
        const int64_t cols = t->ne[0], rows = std::min<int64_t>(ggml_nelements(t) / cols, 64);
        A got = mx::dequantize(mx::slice(*l.w, {0, 0}, {int(rows), l.w->shape(1)}),
                               mx::slice(*l.scales, {0, 0}, {int(rows), l.scales->shape(1)}),
                               mx::slice(*l.biases, {0, 0}, {int(rows), l.biases->shape(1)}), l.gs, l.bits);
        got   = mx::astype(got, mx::float32);
        mx::eval(got);
        std::vector<float> want(rows * cols);
        const auto *       tr = ggml_get_type_traits(t->type);
        const size_t       rb = ggml_row_size(t->type, cols);
        for (int64_t r = 0; r < rows; r++) tr->to_float(f.bytes(name) + r * rb, want.data() + r * cols, cols);
        const float * g     = got.data<float>();
        double        scale = 1e-12, diff = 0;
        for (int64_t k = 0; k < rows * cols; k++) {
            scale = std::max(scale, double(std::fabs(want[k])));
            diff  = std::max(diff, double(std::fabs(want[k] - g[k])));
        }
        worst = std::max(worst, diff / scale);
        n++;
    }
    if (n_tensors) *n_tensors = n;
    return worst;
}

std::unique_ptr<MlxLm> open_mlx_lm(const std::string & path, const nlohmann::json & options, int n_ctx,
                                   std::string & why) {
    if (!mx::metal::is_available()) {
        why = "Metal is not available";
        return nullptr;
    }
    GgufFile          f(path);
    const std::string arch = f.str("general.architecture");
    if (arch != "llama" && arch != "qwen2" && arch != "qwen3") {
        why = "MLX runs llama, qwen2 and qwen3 models; this one is " + arch;
        return nullptr;
    }
    if (f.has(arch + ".pooling_type")) {
        why = "embedding models stay on llama.cpp";
        return nullptr;
    }
    const std::string scaling = f.str(arch + ".rope.scaling.type");
    if (!scaling.empty() && scaling != "none") {
        why = "rope scaling \"" + scaling + "\" is not done on MLX yet";
        return nullptr;
    }
    if (f.num(arch + ".attention.sliding_window", 0) > 0 && arch != "qwen2") {
        why = "sliding-window attention is not done on MLX yet";
        return nullptr;
    }
    for (int i = 0; i < int(f.num(arch + ".block_count", 0)); i++) {
        if (!f.tensor("blk." + std::to_string(i) + ".ffn_gate.weight")) {
            why = "this model's layers differ from Llama's";
            return nullptr;
        }
    }
    static bool wired = false;
    if (!wired) {
        wired = true;
        const auto & info = mx::device_info(mx::Device::gpu);
        auto       it   = info.find("max_recommended_working_set_size");
        if (it != info.end()) {
            if (const size_t * v = std::get_if<size_t>(&it->second)) mx::set_wired_limit(*v);
        }
    }
    return std::unique_ptr<MlxLm>(new Lm(f, arch, options, n_ctx));
}

#endif

} // namespace omni
