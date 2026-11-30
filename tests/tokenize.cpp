// Prints omni's WordPiece ids for each line of stdin, for comparison with the reference tokenizer.
// usage: tokenize <vocab.txt> [cased]
// SPDX-License-Identifier: MIT
#include <cstdio>
#include <iostream>
#include <string>

#include "../src/graph/tokenizer.h"

int main(int argc, char ** argv) {
    if (argc < 2) return 2;
    omni::graph::WordPiece wp;
    if (!wp.load(argv[1], argc < 3)) return 1;
    std::string line;
    while (std::getline(std::cin, line)) {
        const auto ids = wp.encode(line);
        for (size_t i = 0; i < ids.size(); i++) printf("%s%lld", i ? " " : "", (long long) ids[i]);
        printf("\n");
    }
}
