// A small, bounds-checked reader for the protobuf wire format (enough for ONNX).
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <cstring>
#include <string>

#include "../core/internal.h"

namespace omni {
namespace proto {

class Reader {
public:
    Reader(const uint8_t * data, size_t size) : p_(data), end_(data + size) {}
    Reader() : p_(nullptr), end_(nullptr) {}

    // Advances to the next field. Returns false at the end of the message.
    bool next() {
        if (p_ >= end_) {
            return false;
        }
        const uint64_t tag = varint();
        field_ = uint32_t(tag >> 3);
        wire_  = uint32_t(tag & 7);
        if (field_ == 0) {
            bad("field number 0");
        }
        return true;
    }
    uint32_t field() const { return field_; }
    uint32_t wire() const { return wire_; }
    bool     done() const { return p_ >= end_; }

    uint64_t varint() {
        uint64_t v = 0;
        for (int shift = 0; shift < 64; shift += 7) {
            if (p_ >= end_) {
                bad("truncated number");
            }
            const uint8_t b = *p_++;
            v |= uint64_t(b & 0x7f) << shift;
            if (!(b & 0x80)) {
                return v;
            }
        }
        bad("number is too long");
    }
    int64_t sint() { return int64_t(varint()); }

    uint32_t fixed32() {
        need(4);
        uint32_t v;
        memcpy(&v, p_, 4);
        p_ += 4;
        return v;
    }
    uint64_t fixed64() {
        need(8);
        uint64_t v;
        memcpy(&v, p_, 8);
        p_ += 8;
        return v;
    }
    float float32() {
        const uint32_t bits = fixed32();
        float f;
        memcpy(&f, &bits, 4);
        return f;
    }

    // Length-delimited payload.
    Reader sub() {
        expect(2);
        const uint64_t n = varint();
        need(n);
        Reader r(p_, size_t(n));
        p_ += n;
        return r;
    }
    std::string str() {
        Reader r = sub();
        return std::string(reinterpret_cast<const char *>(r.p_), r.size());
    }

    const uint8_t * data() const { return p_; }
    size_t          size() const { return size_t(end_ - p_); }

    void expect(uint32_t wire) const {
        if (wire_ != wire) {
            bad("unexpected wire type");
        }
    }

    void skip() {
        switch (wire_) {
            case 0: varint(); break;
            case 1: fixed64(); break;
            case 2: sub(); break;
            case 5: fixed32(); break;
            default: bad("unsupported wire type");
        }
    }

    [[noreturn]] static void bad(const char * what) {
        fail(OMNI_ERR_FORMAT, std::string("malformed protobuf: ") + what);
    }

private:
    void need(uint64_t n) const {
        if (n > uint64_t(end_ - p_)) {
            bad("length past the end");
        }
    }
    const uint8_t * p_;
    const uint8_t * end_;
    uint32_t        field_ = 0;
    uint32_t        wire_  = 0;
};

} // namespace proto
} // namespace omni
