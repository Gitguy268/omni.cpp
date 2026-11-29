// WordPiece tokenizer (BERT family), for ONNX text models.
// SPDX-License-Identifier: MIT
#pragma once

#include <string>
#include <unordered_map>
#include <vector>

namespace omni {
namespace graph {

class WordPiece {
public:
    // vocab.txt: one token per line, the line number is the id.
    bool load(const std::string & path, bool lower_case);
    bool loaded() const { return !vocab_.empty(); }

    // [CLS] tokens [SEP], cut to max_len.
    std::vector<int64_t> encode(const std::string & text, size_t max_len = 512) const;

private:
    std::vector<std::string> basic_split(const std::string & text) const;
    int64_t                  id(const std::string & token) const;

    std::unordered_map<std::string, int64_t> vocab_;
    bool                                     lower_ = true;
    int64_t                                  unk_ = 0, cls_ = 101, sep_ = 102;
};

} // namespace graph
} // namespace omni
