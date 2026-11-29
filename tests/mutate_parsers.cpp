// Feeds corrupted copies of real model files to omni's own parsers (format detection, the GGUF
// header reader, the ONNX reader and executor set-up). Parsers must fail cleanly: run this under
// -DOMNI_ASAN=ON so memory errors abort.
// usage: mutate-parsers <iterations> <seed file>...
// SPDX-License-Identifier: MIT
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include <unistd.h>

#include "../src/core/media.h"
#include "../src/graph/exec.h"
#include "omni.h"

using namespace omni;

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: mutate-parsers <iterations> <seed file>...\n");
        return 2;
    }
    const int iterations = atoi(argv[1]);
    std::mt19937 rng(1234);
    char tmpl[] = "/tmp/omni-mutate-XXXXXX";
    const int fd = mkstemp(tmpl);
    if (fd < 0) return 2;
    close(fd);
    const std::string path = tmpl;
    int clean_failures = 0, accepted = 0;

    for (int s = 2; s < argc; s++) {
        // Only the first 4 MB: headers and graphs live there, and it keeps each case quick.
        std::vector<uint8_t> seed = media::read_file(argv[s]);
        if (seed.size() > (4u << 20)) seed.resize(4u << 20);
        for (int it = 0; it < iterations; it++) {
            std::vector<uint8_t> data = seed;
            const int kind = it % 4;
            std::uniform_int_distribution<size_t> pos(0, data.size() - 1);
            if (kind == 0) { // flip a few bytes near the start, where lengths and counts are
                for (int k = 0; k < 4; k++) data[pos(rng) % std::min<size_t>(data.size(), 4096)] ^= uint8_t(1 + rng() % 255);
            } else if (kind == 1) { // flip bytes anywhere
                for (int k = 0; k < 16; k++) data[pos(rng)] ^= uint8_t(1 + rng() % 255);
            } else if (kind == 2) { // truncate
                data.resize(pos(rng));
            } else { // overwrite a run with 0xff, which makes huge lengths
                const size_t at = pos(rng), n = std::min<size_t>(8, data.size() - at);
                for (size_t k = 0; k < n; k++) data[at + k] = 0xff;
            }
            media::write_file(path, data);

            char * info = omni_inspect(path.c_str());
            omni_string_free(info);
            try {
                const graph::Model m = graph::load_model(path);
                graph::Executor ex(m);
                ex.missing();
                accepted++;
            } catch (const Error &) {
                clean_failures++;
            } catch (const std::bad_alloc &) {
                clean_failures++;
            }
        }
        printf("%s: %d mutations done\n", argv[s], iterations);
    }
    unlink(path.c_str());
    printf("parsed %d, rejected cleanly %d, crashes 0\n", accepted, clean_failures);
    return 0;
}
