// SPDX-License-Identifier: MIT
#include "parallel.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#endif

namespace omni {
namespace graph {

namespace {

thread_local bool in_worker = false;

// Workers spin for a moment before they sleep, so the many small operators of one model run
// do not each pay a thread wake-up (tens of microseconds on macOS).
inline void cpu_relax() {
#if defined(__aarch64__) || defined(__arm64__)
    __asm__ __volatile__("yield");
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#endif
}

class Pool {
public:
    ~Pool() { stop(); }

    void resize(int n) {
        std::lock_guard<std::mutex> guard(run_mutex_);
        if (n == threads()) return;
        stop();
        quit_ = false;
        for (int i = 1; i < n; i++) {
            workers_.emplace_back([this] { work(); });
        }
    }

    int threads() const { return int(workers_.size()) + 1; }

    void run(int64_t n, int64_t chunk, const std::function<void(int64_t, int64_t)> & fn) {
        std::lock_guard<std::mutex> guard(run_mutex_);
        fn_    = &fn;
        n_     = n;
        chunk_ = chunk;
        next_.store(0);
        error_ = nullptr;
        pending_.store(int(workers_.size()));
        generation_.fetch_add(1);
        if (sleepers_.load() > 0) {
            std::lock_guard<std::mutex> lock(mutex_);
            start_.notify_all();
        }
        drain();
        for (int spins = 0; pending_.load() != 0; spins++) {
            if (spins < 20000) {
                cpu_relax();
            } else {
                std::unique_lock<std::mutex> lock(mutex_);
                done_.wait_for(lock, std::chrono::microseconds(100), [this] { return pending_.load() == 0; });
            }
        }
        fn_ = nullptr;
        if (error_) std::rethrow_exception(error_);
    }

private:
    void drain() {
        in_worker = true;
        try {
            for (;;) {
                const int64_t begin = next_.fetch_add(chunk_);
                if (begin >= n_) break;
                (*fn_)(begin, std::min(n_, begin + chunk_));
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!error_) error_ = std::current_exception();
            next_ = n_;
        }
        in_worker = false;
    }

    void work() {
        uint64_t seen = 0;
        for (;;) {
            // Spin about 50 microseconds for the next job, then sleep.
            for (int spins = 0; generation_.load() == seen && !quit_.load() && spins < 200; spins++) {
                cpu_relax();
            }
            if (generation_.load() == seen && !quit_.load()) {
                std::unique_lock<std::mutex> lock(mutex_);
                sleepers_.fetch_add(1);
                start_.wait(lock, [&] { return quit_.load() || generation_.load() != seen; });
                sleepers_.fetch_sub(1);
            }
            if (quit_.load()) return;
            seen = generation_.load();
            drain();
            if (pending_.fetch_sub(1) == 1) {
                std::lock_guard<std::mutex> lock(mutex_);
                done_.notify_one();
            }
        }
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            quit_.store(true);
        }
        start_.notify_all();
        for (auto & t : workers_) t.join();
        workers_.clear();
        generation_.store(0);
    }

    std::vector<std::thread>                      workers_;
    std::mutex                                    mutex_, run_mutex_;
    std::condition_variable                       start_, done_;
    const std::function<void(int64_t, int64_t)> * fn_ = nullptr;
    std::atomic<int64_t>                          next_{0};
    int64_t                                       n_ = 0, chunk_ = 1;
    std::atomic<uint64_t>                         generation_{0};
    std::atomic<int>                              pending_{0}, sleepers_{0};
    std::atomic<bool>                             quit_{false};
    std::exception_ptr                            error_;
};

int default_threads() {
    if (const char * env = getenv("OMNI_THREADS")) {
        const int n = atoi(env);
        if (n > 0) return std::min(n, 64);
    }
    int hw = int(std::thread::hardware_concurrency());
#if defined(__APPLE__)
    // Only the performance cores: a chunk on an efficiency core finishes last and holds up the rest.
    int    perf = 0;
    size_t len  = sizeof(perf);
    if (sysctlbyname("hw.perflevel0.logicalcpu", &perf, &len, nullptr, 0) == 0 && perf > 0) hw = perf;
#endif
#ifdef __EMSCRIPTEN__
    return std::max(1, std::min(4, hw));
#else
    return std::max(1, std::min(8, hw));
#endif
}

Pool & pool() {
    static Pool p;
    static const bool started = (p.resize(default_threads()), true);
    (void) started;
    return p;
}

} // namespace

void set_num_threads(int n) {
    pool().resize(n > 0 ? std::min(n, 64) : default_threads());
}

int num_threads() {
    return pool().threads();
}

void parallel_for(int64_t n, int64_t min_chunk, const std::function<void(int64_t, int64_t)> & fn) {
    if (n <= 0) return;
    const int64_t chunk = std::max<int64_t>(1, min_chunk);
    if (in_worker || n <= chunk || pool().threads() == 1) {
        fn(0, n);
        return;
    }
    // A few chunks per thread, so uneven cores do not leave the others waiting.
    const int64_t share = std::max<int64_t>(chunk, n / (pool().threads() * 4));
    pool().run(n, share, fn);
}

#if defined(__APPLE__)

void gemm_f32(bool trans_a, bool trans_b, int64_t m, int64_t n, int64_t k, float alpha, const float * a,
              int64_t lda, const float * b, int64_t ldb, float beta, float * c, int64_t ldc) {
    if (m <= 0 || n <= 0) return;
    if (k <= 0) {
        for (int64_t i = 0; i < m; i++)
            for (int64_t j = 0; j < n; j++) c[i * ldc + j] = beta == 0 ? 0 : beta * c[i * ldc + j];
        return;
    }
    cblas_sgemm(CblasRowMajor, trans_a ? CblasTrans : CblasNoTrans, trans_b ? CblasTrans : CblasNoTrans, int(m),
                int(n), int(k), alpha, a, int(lda), b, int(ldb), beta, c, int(ldc));
}

#else

namespace {

// Portable kernel on 4-wide vectors, which compiles to SSE, NEON or wasm SIMD.
typedef float v4 __attribute__((vector_size(16)));
constexpr int MR = 4, NR = 8;
constexpr int64_t KC = 256, MC = 128;

inline v4 load4(const float * p) {
    v4 v;
    memcpy(&v, p, sizeof(v));
    return v;
}

void kernel(int64_t kc, const float * a, const float * b, float * out) {
    v4 r0a{}, r0b{}, r1a{}, r1b{}, r2a{}, r2b{}, r3a{}, r3b{};
    for (int64_t p = 0; p < kc; p++) {
        const v4 b0 = load4(b), b1 = load4(b + 4);
        const float a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3];
        r0a += a0 * b0; r0b += a0 * b1;
        r1a += a1 * b0; r1b += a1 * b1;
        r2a += a2 * b0; r2b += a2 * b1;
        r3a += a3 * b0; r3b += a3 * b1;
        a += MR;
        b += NR;
    }
    const v4 rows[MR][2] = {{r0a, r0b}, {r1a, r1b}, {r2a, r2b}, {r3a, r3b}};
    memcpy(out, rows, sizeof(rows));
}

} // namespace

void gemm_f32(bool trans_a, bool trans_b, int64_t m, int64_t n, int64_t k, float alpha, const float * a,
              int64_t lda, const float * b, int64_t ldb, float beta, float * c, int64_t ldc) {
    if (m <= 0 || n <= 0) return;
    for (int64_t i = 0; i < m; i++)
        for (int64_t j = 0; j < n; j++) c[i * ldc + j] = beta == 0 ? 0 : beta * c[i * ldc + j];
    if (k <= 0 || alpha == 0) return;

    const int64_t a_rs = trans_a ? 1 : lda, a_cs = trans_a ? lda : 1;
    const int64_t b_rs = trans_b ? 1 : ldb, b_cs = trans_b ? ldb : 1;

    for (int64_t p0 = 0; p0 < k; p0 += KC) {
        const int64_t kc = std::min(KC, k - p0);
        // B is packed once into panels of NR columns and shared by the threads.
        const int64_t panels = (n + NR - 1) / NR;
        std::vector<float> bp(size_t(panels * NR * kc), 0.0f);
        parallel_for(panels, 4, [&](int64_t begin, int64_t end) {
            for (int64_t j = begin; j < end; j++) {
                float * out = bp.data() + j * NR * kc;
                const int64_t cols = std::min<int64_t>(NR, n - j * NR);
                for (int64_t p = 0; p < kc; p++)
                    for (int64_t x = 0; x < cols; x++) out[p * NR + x] = b[(p0 + p) * b_rs + (j * NR + x) * b_cs];
            }
        });
        const int64_t blocks = (m + MC - 1) / MC;
        const int64_t row_panels = (m + MR - 1) / MR;
        parallel_for(row_panels, blocks > 1 ? 4 : 2, [&](int64_t begin, int64_t end) {
            std::vector<float> ap(size_t(MR * kc), 0.0f);
            float res[MR * NR];
            for (int64_t i = begin; i < end; i++) {
                const int64_t rows = std::min<int64_t>(MR, m - i * MR);
                for (int64_t p = 0; p < kc; p++)
                    for (int64_t y = 0; y < MR; y++)
                        ap[p * MR + y] = y < rows ? a[(i * MR + y) * a_rs + (p0 + p) * a_cs] : 0.0f;
                for (int64_t j = 0; j < panels; j++) {
                    kernel(kc, ap.data(), bp.data() + j * NR * kc, res);
                    const int64_t cols = std::min<int64_t>(NR, n - j * NR);
                    for (int64_t y = 0; y < rows; y++)
                        for (int64_t x = 0; x < cols; x++) c[(i * MR + y) * ldc + j * NR + x] += alpha * res[y * NR + x];
                }
            }
        });
    }
}

#endif

} // namespace graph
} // namespace omni
