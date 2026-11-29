// SPDX-License-Identifier: MIT
#include "tokenizer.h"

#include <cstdint>
#include <fstream>

namespace omni {
namespace graph {

namespace {

// Decodes one UTF-8 code point; invalid bytes become U+FFFD.
uint32_t next_code(const std::string & s, size_t & i) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
    if (len == 0 || i + len > s.size()) {
        i++;
        return 0xfffd;
    }
    uint32_t cp = len == 1 ? c : c & (0x7f >> len);
    for (int k = 1; k < len; k++) cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3f);
    i += len;
    return cp;
}

void append_code(std::string & out, uint32_t cp) {
    if (cp < 0x80) {
        out += char(cp);
    } else if (cp < 0x800) {
        out += char(0xc0 | (cp >> 6));
        out += char(0x80 | (cp & 0x3f));
    } else if (cp < 0x10000) {
        out += char(0xe0 | (cp >> 12));
        out += char(0x80 | ((cp >> 6) & 0x3f));
        out += char(0x80 | (cp & 0x3f));
    } else {
        out += char(0xf0 | (cp >> 18));
        out += char(0x80 | ((cp >> 12) & 0x3f));
        out += char(0x80 | ((cp >> 6) & 0x3f));
        out += char(0x80 | (cp & 0x3f));
    }
}

bool is_space(uint32_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == 0xa0 || c == 0x3000 || (c >= 0x2000 && c <= 0x200a);
}

bool is_punct(uint32_t c) {
    return (c >= 33 && c <= 47) || (c >= 58 && c <= 64) || (c >= 91 && c <= 96) || (c >= 123 && c <= 126) ||
           (c >= 0x2010 && c <= 0x2027) || (c >= 0x3001 && c <= 0x3003) || c == 0xbf || c == 0xa1;
}

bool is_cjk(uint32_t c) {
    return (c >= 0x4e00 && c <= 0x9fff) || (c >= 0x3400 && c <= 0x4dbf) || (c >= 0x20000 && c <= 0x2a6df) ||
           (c >= 0xf900 && c <= 0xfaff) || (c >= 0x2f800 && c <= 0x2fa1f);
}

// Lower case and accent removal for Latin letters, as BERT's uncased models do it (lower case,
// NFD, drop combining marks). '*' marks letters that do not decompose: they are only lower-cased.
uint32_t fold(uint32_t c) {
    if (c >= 'A' && c <= 'Z') return c + 32;
    if (c < 0xc0 || c > 0x17f) return c;
    static const char * table =
        "aaaaaa*ceeeeiiii*nooooo**uuuuy**" // U+00C0..U+00DF
        "aaaaaa*ceeeeiiii*nooooo**uuuuy*y" // U+00E0..U+00FF
        "aaaaaaccccccccdd**eeeeeeeeeegggg" // U+0100..U+011F
        "gggghh**iiiiiiiii***jjkk*llllll*" // U+0120..U+013F
        "***nnnnnn***oooooo**rrrrrrssssss" // U+0140..U+015F
        "sstttt**uuuuuuuuuuuuwwyyyzzzzzz*"; // U+0160..U+017F
    const char m = table[c - 0xc0];
    if (m != '*') return uint32_t(m);
    if (c >= 0xc0 && c <= 0xde && c != 0xd7) return c + 0x20; // Æ Ð Ø Þ
    switch (c) {
        case 0x110: case 0x126: case 0x132: case 0x13f: case 0x141: case 0x14a: case 0x152: case 0x166: return c + 1;
        default: return c;
    }
}

} // namespace

bool WordPiece::load(const std::string & path, bool lower_case) {
    std::ifstream in(path);
    if (!in) return false;
    std::string line;
    int64_t index = 0;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        vocab_.emplace(line, index++);
    }
    lower_ = lower_case;
    unk_   = id("[UNK]");
    cls_   = id("[CLS]");
    sep_   = id("[SEP]");
    return !vocab_.empty();
}

int64_t WordPiece::id(const std::string & token) const {
    auto it = vocab_.find(token);
    return it == vocab_.end() ? unk_ : it->second;
}

std::vector<std::string> WordPiece::basic_split(const std::string & text) const {
    std::vector<std::string> words;
    std::string cur;
    auto flush = [&] {
        if (!cur.empty()) words.push_back(cur);
        cur.clear();
    };
    for (size_t i = 0; i < text.size();) {
        uint32_t c = next_code(text, i);
        if (c == 0 || c == 0xfffd || (c < 32 && !is_space(c)) || (c >= 0x300 && c <= 0x36f && lower_)) {
            continue; // control characters and combining accents are dropped
        }
        if (lower_) c = fold(c);
        if (is_space(c)) {
            flush();
        } else if (is_punct(c) || is_cjk(c)) {
            flush();
            append_code(cur, c);
            flush();
        } else {
            append_code(cur, c);
        }
    }
    flush();
    return words;
}

std::vector<int64_t> WordPiece::encode(const std::string & text, size_t max_len) const {
    std::vector<int64_t> ids = {cls_};
    for (const std::string & word : basic_split(text)) {
        if (word.size() > 200) {
            ids.push_back(unk_);
            continue;
        }
        std::vector<int64_t> pieces;
        size_t start = 0;
        bool bad = false;
        while (start < word.size()) {
            size_t end = word.size();
            int64_t found = -1;
            while (end > start) {
                const std::string piece = (start ? "##" : "") + word.substr(start, end - start);
                auto it = vocab_.find(piece);
                if (it != vocab_.end()) {
                    found = it->second;
                    break;
                }
                end--;
                // Never split inside a UTF-8 sequence.
                while (end > start && (static_cast<unsigned char>(word[end]) & 0xc0) == 0x80) end--;
            }
            if (found < 0) {
                bad = true;
                break;
            }
            pieces.push_back(found);
            start = end;
        }
        if (bad) ids.push_back(unk_);
        else ids.insert(ids.end(), pieces.begin(), pieces.end());
    }
    if (ids.size() > max_len - 1) ids.resize(max_len - 1);
    ids.push_back(sep_);
    return ids;
}

} // namespace graph
} // namespace omni
