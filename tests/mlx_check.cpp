// Checks that GGUF blocks repacked for MLX hold the same numbers as ggml's own reading.
// usage: mlx-check <model.gguf>...   exits 1 if any file differs by more than 2e-3 (relative).
// Q4_0, Q4_1 and Q8_0 come out exact; Q4_K differs only by rounding d*scale to 16 bits.
// SPDX-License-Identifier: MIT
#include <cstdio>
#include <string>

#include "../src/gen/mlx_lm.h"

int main(int argc, char ** argv) {
    int bad = 0;
    for (int i = 1; i < argc; i++) {
        int          n   = 0;
        const double err = omni::mlx_repack_error(argv[i], &n);
        if (err < 0) {
            std::printf("this build has no MLX\n");
            return 2;
        }
        std::printf("%s: %d tensors, largest relative difference %.3g\n", argv[i], n, err);
        bad += err > 2e-3;
    }
    return bad ? 1 : 0;
}
