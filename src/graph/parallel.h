// A small thread pool and a float matrix multiply.
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <functional>

namespace omni {
namespace graph {

void set_num_threads(int n); // 0: one per performance core, roughly
int  num_threads();

// Calls fn(begin, end) over [0, n) on several threads, in chunks of at least min_chunk.
void parallel_for(int64_t n, int64_t min_chunk, const std::function<void(int64_t, int64_t)> & fn);

// C = alpha * op(A) * op(B) + beta * C, row-major, like cblas_sgemm.
void gemm_f32(bool trans_a, bool trans_b, int64_t m, int64_t n, int64_t k, float alpha, const float * a,
              int64_t lda, const float * b, int64_t ldb, float beta, float * c, int64_t ldc);

} // namespace graph
} // namespace omni
