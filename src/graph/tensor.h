// Tensors for the ONNX engine.
// SPDX-License-Identifier: MIT
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "../core/internal.h"

namespace omni {
namespace graph {

// Numbering of ONNX TensorProto.DataType.
enum DType {
    FLOAT = 1, UINT8 = 2, INT8 = 3, UINT16 = 4, INT16 = 5, INT32 = 6, INT64 = 7, STRING = 8, BOOL = 9,
    FLOAT16 = 10, DOUBLE = 11, UINT32 = 12, UINT64 = 13, BFLOAT16 = 16,
    SEQUENCE = 1000, // not an ONNX element type: a sequence of tensors
};

inline uint16_t float_to_half(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t  e    = int32_t((x >> 23) & 0xff) - 127 + 15;
    uint32_t       m    = x & 0x7fffffu;
    if (((x >> 23) & 0xff) == 0xff) {
        return uint16_t(sign | 0x7c00u | (m ? 0x200u : 0));
    }
    if (e >= 31) {
        return uint16_t(sign | 0x7c00u);
    }
    if (e <= 0) {
        if (e < -10) {
            return uint16_t(sign);
        }
        m |= 0x800000u;
        const int      shift = 14 - e;
        const uint32_t rest = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        uint32_t       v = m >> shift;
        if (rest > half || (rest == half && (v & 1))) v++;
        return uint16_t(sign | v);
    }
    uint32_t v = (uint32_t(e) << 10) | (m >> 13);
    const uint32_t rest = m & 0x1fffu;
    if (rest > 0x1000u || (rest == 0x1000u && (v & 1))) v++; // may carry into the exponent, which is correct
    return uint16_t(sign | v);
}

inline float half_to_float(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t       e = (h >> 10) & 0x1f, m = h & 0x3ffu, x;
    if (e == 0) {
        if (m == 0) {
            x = sign;
        } else {
            e = 127 - 15 + 1;
            while (!(m & 0x400u)) {
                m <<= 1;
                e--;
            }
            x = sign | (e << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (e == 31) {
        x = sign | 0x7f800000u | (m << 13);
    } else {
        x = sign | ((e + 127 - 15) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &x, 4);
    return f;
}

struct half {
    uint16_t bits;
    half() = default;
    half(float f) : bits(float_to_half(f)) {}
    operator float() const { return half_to_float(bits); }
};

struct bfloat16 {
    uint16_t bits;
    bfloat16() = default;
    bfloat16(float f) {
        uint32_t x;
        memcpy(&x, &f, 4);
        const uint32_t rounded = x + 0x7fffu + ((x >> 16) & 1u); // round to nearest even
        bits = std::isnan(f) ? uint16_t(0x7fc0) : uint16_t(rounded >> 16);
    }
    operator float() const {
        const uint32_t x = uint32_t(bits) << 16;
        float f;
        memcpy(&f, &x, 4);
        return f;
    }
};

// The type arithmetic is done in for a storage type.
template <typename T> struct compute { using type = T; };
template <> struct compute<half> { using type = float; };
template <> struct compute<bfloat16> { using type = float; };
template <typename T> using compute_t = typename compute<T>::type;

inline size_t dtype_size(int dtype) {
    switch (dtype) {
        case UINT8: case INT8: case BOOL: return 1;
        case UINT16: case INT16: case FLOAT16: case BFLOAT16: return 2;
        case FLOAT: case INT32: case UINT32: return 4;
        case INT64: case UINT64: case DOUBLE: return 8;
        case STRING: return 0;
        default: fail(OMNI_ERR_UNSUPPORTED, "ONNX element type " + std::to_string(dtype) + " is not supported");
    }
}

inline const char * dtype_name(int dtype) {
    switch (dtype) {
        case FLOAT: return "float"; case UINT8: return "uint8"; case INT8: return "int8";
        case UINT16: return "uint16"; case INT16: return "int16"; case INT32: return "int32";
        case INT64: return "int64"; case STRING: return "string"; case BOOL: return "bool";
        case FLOAT16: return "float16"; case DOUBLE: return "double"; case UINT32: return "uint32";
        case UINT64: return "uint64"; case BFLOAT16: return "bfloat16";
        default: return "unknown";
    }
}

constexpr int64_t max_elements = int64_t(1) << 31;

// Product of the dimensions, refusing negative and absurd sizes.
inline int64_t element_count(const std::vector<int64_t> & shape) {
    int64_t n = 1;
    for (int64_t d : shape) {
        if (d < 0 || (d > 0 && n > max_elements / d)) {
            fail(OMNI_ERR_FORMAT, "tensor dimensions are negative or too large");
        }
        n *= d;
    }
    return n;
}

struct Tensor {
    int                                       dtype = FLOAT;
    std::vector<int64_t>                      shape;
    std::shared_ptr<uint64_t>                 buf;  // 8-byte aligned storage
    std::shared_ptr<std::vector<std::string>> strs; // string tensors
    std::shared_ptr<std::vector<Tensor>>      seq;  // sequence values (dtype SEQUENCE)

    static Tensor make(int dtype, std::vector<int64_t> shape) {
        Tensor t;
        t.dtype = dtype;
        t.shape = std::move(shape);
        const int64_t n = element_count(t.shape);
        if (dtype == STRING) {
            t.strs = std::make_shared<std::vector<std::string>>(size_t(n));
        } else {
            const size_t words = (size_t(n) * dtype_size(dtype) + 7) / 8;
            t.buf = std::shared_ptr<uint64_t>(new uint64_t[words ? words : 1](), std::default_delete<uint64_t[]>());
        }
        return t;
    }

    // Like make, but numeric storage is left uninitialised: for kernels that write every element.
    static Tensor make_uninit(int dtype, std::vector<int64_t> shape) {
        if (dtype == STRING) return make(dtype, std::move(shape));
        Tensor t;
        t.dtype = dtype;
        t.shape = std::move(shape);
        const size_t words = (size_t(element_count(t.shape)) * dtype_size(dtype) + 7) / 8;
        t.buf = std::shared_ptr<uint64_t>(new uint64_t[words ? words : 1], std::default_delete<uint64_t[]>());
        return t;
    }

    int64_t size() const { return element_count(shape); }
    size_t  bytes() const { return size_t(size()) * dtype_size(dtype); }
    size_t  rank() const { return shape.size(); }
    bool    valid() const { return buf || strs || seq; }
    bool    is_sequence() const { return dtype == SEQUENCE; }

    uint8_t *       raw() { return reinterpret_cast<uint8_t *>(buf.get()); }
    const uint8_t * raw() const { return reinterpret_cast<const uint8_t *>(buf.get()); }
    template <typename T> T *       ptr() { return reinterpret_cast<T *>(buf.get()); }
    template <typename T> const T * ptr() const { return reinterpret_cast<const T *>(buf.get()); }

    // Same data under another shape.
    Tensor reshaped(std::vector<int64_t> to) const {
        if (element_count(to) != size()) {
            fail(OMNI_ERR_RUN, "reshape changes the number of elements");
        }
        Tensor t = *this;
        t.shape  = std::move(to);
        return t;
    }
};

// Calls f with a value of the storage type of a numeric tensor.
template <typename F>
void with_type(int dtype, F && f) {
    switch (dtype) {
        case FLOAT: f(float()); break;
        case DOUBLE: f(double()); break;
        case FLOAT16: f(half()); break;
        case BFLOAT16: f(bfloat16()); break;
        case INT8: f(int8_t()); break;
        case INT16: f(int16_t()); break;
        case INT32: f(int32_t()); break;
        case INT64: f(int64_t()); break;
        case UINT8: case BOOL: f(uint8_t()); break;
        case UINT16: f(uint16_t()); break;
        case UINT32: f(uint32_t()); break;
        case UINT64: f(uint64_t()); break;
        default: fail(OMNI_ERR_UNSUPPORTED, std::string("operator does not take ") + dtype_name(dtype));
    }
}

// Conversion between element types. Float to integer saturates instead of being undefined.
template <typename To, typename From>
inline To convert(From v) {
    using C = compute_t<From>;
    const C c = static_cast<C>(v);
    if constexpr (std::is_floating_point<C>::value && std::is_integral<To>::value) {
        if (std::isnan(c)) return To(0);
        const double d = double(c);
        if (d >= double(std::numeric_limits<To>::max())) return std::numeric_limits<To>::max();
        if (d <= double(std::numeric_limits<To>::min())) return std::numeric_limits<To>::min();
        return static_cast<To>(c);
    } else if constexpr (std::is_same<To, half>::value || std::is_same<To, bfloat16>::value) {
        return To(static_cast<float>(c));
    } else {
        return static_cast<To>(c);
    }
}

// Element i of a numeric tensor as the requested type.
template <typename T>
T at(const Tensor & t, int64_t i) {
    T out{};
    with_type(t.dtype, [&](auto tag) {
        using S = decltype(tag);
        out = convert<T>(t.ptr<S>()[i]);
    });
    return out;
}

template <typename T>
std::vector<T> to_vector(const Tensor & t) {
    std::vector<T> out(size_t(t.size()));
    with_type(t.dtype, [&](auto tag) {
        using S = decltype(tag);
        const S * p = t.ptr<S>();
        for (size_t i = 0; i < out.size(); i++) out[i] = convert<T>(p[i]);
    });
    return out;
}

template <typename T> int dtype_of();
template <> inline int dtype_of<float>() { return FLOAT; }
template <> inline int dtype_of<double>() { return DOUBLE; }
template <> inline int dtype_of<int64_t>() { return INT64; }
template <> inline int dtype_of<int32_t>() { return INT32; }
template <> inline int dtype_of<int8_t>() { return INT8; }
template <> inline int dtype_of<uint8_t>() { return UINT8; }

template <typename T>
Tensor from_vector(const std::vector<T> & v, std::vector<int64_t> shape, int dtype = dtype_of<T>()) {
    Tensor t = Tensor::make(dtype, std::move(shape));
    if (size_t(t.size()) != v.size()) {
        fail(OMNI_ERR_RUN, "data does not match the shape");
    }
    if (!v.empty()) {
        with_type(dtype, [&](auto tag) {
            using S = decltype(tag);
            S * p = t.ptr<S>();
            for (size_t i = 0; i < v.size(); i++) p[i] = convert<S>(v[i]);
        });
    }
    return t;
}

inline Tensor cast(const Tensor & in, int to) {
    if (in.dtype == to) {
        return in;
    }
    Tensor out = Tensor::make(to, in.shape);
    const int64_t n = in.size();
    if (to == STRING) {
        with_type(in.dtype, [&](auto tag) {
            using S = decltype(tag);
            for (int64_t i = 0; i < n; i++) {
                const auto v = static_cast<compute_t<S>>(in.ptr<S>()[i]);
                if constexpr (std::is_floating_point<compute_t<S>>::value) {
                    char buf[40];
                    snprintf(buf, sizeof(buf), "%.8g", double(v));
                    (*out.strs)[size_t(i)] = std::isnan(double(v)) ? "NaN" : std::isinf(double(v)) ? (v > 0 ? "INF" : "-INF") : buf;
                } else {
                    (*out.strs)[size_t(i)] = std::to_string(v);
                }
            }
        });
        return out;
    }
    if (in.dtype == STRING) {
        with_type(to, [&](auto tag) {
            using D = decltype(tag);
            for (int64_t i = 0; i < n; i++) {
                const std::string & s = (*in.strs)[size_t(i)];
                char * end = nullptr;
                const double d = strtod(s.c_str(), &end);
                if (end == s.c_str()) fail(OMNI_ERR_RUN, "cannot read \"" + s + "\" as a number");
                out.ptr<D>()[i] = convert<D>(d);
            }
        });
        return out;
    }
    with_type(in.dtype, [&](auto from_tag) {
        using S = decltype(from_tag);
        with_type(to, [&](auto to_tag) {
            using D = decltype(to_tag);
            const S * p = in.ptr<S>();
            D *       q = out.ptr<D>();
            if (to == BOOL) {
                for (int64_t i = 0; i < n; i++) q[i] = D(static_cast<compute_t<S>>(p[i]) != 0 ? 1 : 0);
            } else {
                for (int64_t i = 0; i < n; i++) q[i] = convert<D>(p[i]);
            }
        });
    });
    return out;
}

} // namespace graph
} // namespace omni
