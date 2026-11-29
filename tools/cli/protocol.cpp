// SPDX-License-Identifier: MIT
#include "protocol.h"

#include <cstring>

#include "../../src/core/media.h"

namespace protocol {

using omni::Value;

std::string base64_encode(const uint8_t * data, size_t size) {
    static const char table[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((size + 2) / 3 * 4);
    for (size_t i = 0; i < size; i += 3) {
        const uint32_t n = uint32_t(data[i]) << 16 | (i + 1 < size ? uint32_t(data[i + 1]) << 8 : 0) |
                           (i + 2 < size ? data[i + 2] : 0);
        out += table[(n >> 18) & 63];
        out += table[(n >> 12) & 63];
        out += i + 1 < size ? table[(n >> 6) & 63] : '=';
        out += i + 2 < size ? table[n & 63] : '=';
    }
    return out;
}

std::vector<uint8_t> base64_decode(const std::string & text) {
    // Data URLs carry a "data:...;base64," prefix.
    const size_t comma = text.compare(0, 5, "data:") == 0 ? text.find(',') : std::string::npos;
    const size_t start = comma == std::string::npos ? 0 : comma + 1;
    std::vector<uint8_t> out;
    out.reserve(text.size() / 4 * 3);
    uint32_t acc = 0;
    int bits = 0;
    for (size_t i = start; i < text.size(); i++) {
        const char c = text[i];
        int v;
        if (c >= 'A' && c <= 'Z') v = c - 'A';
        else if (c >= 'a' && c <= 'z') v = c - 'a' + 26;
        else if (c >= '0' && c <= '9') v = c - '0' + 52;
        else if (c == '+' || c == '-') v = 62;
        else if (c == '/' || c == '_') v = 63;
        else if (c == '=' || c == '\n' || c == '\r' || c == ' ') continue;
        else omni::fail(OMNI_ERR_ARGUMENT, "file data is not base64");
        acc = (acc << 6) | uint32_t(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(uint8_t((acc >> bits) & 0xff));
        }
    }
    return out;
}

static int dtype_from_name(const std::string & n) {
    static const std::pair<const char *, int> names[] = {
        {"float32", OMNI_F32}, {"float", OMNI_F32}, {"float64", OMNI_F64}, {"double", OMNI_F64}, {"int64", OMNI_I64},
        {"int32", OMNI_I32}, {"int8", OMNI_I8}, {"uint8", OMNI_U8}, {"bool", OMNI_BOOL}, {"string", OMNI_STRING},
        {"float16", OMNI_F16}};
    for (const auto & p : names) {
        if (n == p.first) return p.second;
    }
    omni::fail(OMNI_ERR_ARGUMENT, "unknown dtype " + n);
}

static const char * dtype_label(int d) {
    switch (d) {
        case OMNI_F32: return "float32";
        case OMNI_F64: return "float64";
        case OMNI_I64: return "int64";
        case OMNI_I32: return "int32";
        case OMNI_I8: return "int8";
        case OMNI_U8: return "uint8";
        case OMNI_BOOL: return "bool";
        case OMNI_STRING: return "string";
        case OMNI_F16: return "float16";
        default: return "other";
    }
}

Call parse_call(const json & body) {
    if (!body.is_object()) omni::fail(OMNI_ERR_ARGUMENT, "the request must be a JSON object");
    Call c;
    c.task = body.value("task", "");
    if (body.contains("options")) {
        if (!body["options"].is_object()) omni::fail(OMNI_ERR_ARGUMENT, "options must be an object");
        c.options = body["options"];
    }
    if (!body.contains("inputs")) return c;
    if (!body["inputs"].is_array()) omni::fail(OMNI_ERR_ARGUMENT, "inputs must be a list");
    for (const auto & in : body["inputs"]) {
        if (in.is_string()) {
            c.inputs.push_back(Value::text(in.get<std::string>()));
        } else if (in.contains("text")) {
            c.inputs.push_back(Value::text(in["text"].get<std::string>()));
        } else if (in.contains("json")) {
            c.inputs.push_back(Value::json_value(in["json"]));
        } else if (in.contains("file")) {
            Value v;
            v.kind = OMNI_FILE;
            v.name = in.value("name", "");
            v.data = base64_decode(in["file"].get<std::string>());
            // Text files are passed on as text.
            const std::string n = v.name;
            const bool text_file = n.size() > 4 && (n.compare(n.size() - 4, 4, ".txt") == 0);
            if (text_file) v.kind = OMNI_TEXT;
            c.inputs.push_back(std::move(v));
        } else if (in.contains("tensor")) {
            const json & t = in["tensor"];
            Value v;
            v.kind  = OMNI_TENSOR;
            v.name  = t.value("name", "");
            v.dtype = dtype_from_name(t.value("dtype", "float32"));
            v.shape = t.value("shape", std::vector<int64_t>());
            for (const auto & x : t["data"]) {
                if (v.dtype == OMNI_STRING) {
                    const std::string s = x.get<std::string>();
                    v.data.insert(v.data.end(), s.begin(), s.end());
                    v.data.push_back(0);
                    continue;
                }
                const double d = x.get<double>();
                auto put = [&](auto value) {
                    const uint8_t * p = reinterpret_cast<const uint8_t *>(&value);
                    v.data.insert(v.data.end(), p, p + sizeof(value));
                };
                switch (v.dtype) {
                    case OMNI_F32: put(float(d)); break;
                    case OMNI_F64: put(d); break;
                    case OMNI_I64: put(int64_t(d)); break;
                    case OMNI_I32: put(int32_t(d)); break;
                    case OMNI_I8: put(int8_t(d)); break;
                    case OMNI_U8: case OMNI_BOOL: put(uint8_t(d)); break;
                    default: omni::fail(OMNI_ERR_ARGUMENT, "unsupported tensor type");
                }
            }
            c.inputs.push_back(std::move(v));
        } else {
            omni::fail(OMNI_ERR_ARGUMENT, "each input needs text, file, json or tensor");
        }
    }
    return c;
}

json tensor_json(const Value & v) {
    json data = json::array();
    const size_t limit = 1 << 20;
    auto add = [&](auto tag) {
        using T = decltype(tag);
        const size_t n = v.data.size() / sizeof(T);
        for (size_t i = 0; i < n && i < limit; i++) {
            T x;
            memcpy(&x, v.data.data() + i * sizeof(T), sizeof(T));
            data.push_back(x);
        }
    };
    switch (v.dtype) {
        case OMNI_F32: add(float()); break;
        case OMNI_F64: add(double()); break;
        case OMNI_I64: add(int64_t()); break;
        case OMNI_I32: add(int32_t()); break;
        case OMNI_I8: add(int8_t()); break;
        case OMNI_U8: case OMNI_BOOL: add(uint8_t()); break;
        case OMNI_STRING: {
            std::string s;
            for (uint8_t ch : v.data) {
                if (ch == 0) {
                    data.push_back(s);
                    s.clear();
                } else {
                    s += char(ch);
                }
            }
            break;
        }
        default: break;
    }
    return {{"name", v.name}, {"dtype", dtype_label(v.dtype)}, {"shape", v.shape}, {"data", data}};
}

json output_json(const Value & v) {
    json j = {{"name", v.name}};
    std::vector<uint8_t> bytes;
    switch (v.kind) {
        case OMNI_TEXT: j["text"] = v.str(); return j;
        case OMNI_JSON: j["json"] = json::parse(v.str(), nullptr, false); return j;
        case OMNI_TENSOR: j["tensor"] = tensor_json(v); return j;
        case OMNI_IMAGE:
            bytes = omni::media::encode_png(v);
            j["type"] = "image/png";
            j["width"] = v.width;
            j["height"] = v.height;
            break;
        case OMNI_AUDIO:
            bytes = omni::media::encode_wav(v);
            j["type"] = "audio/wav";
            j["seconds"] = v.sample_rate > 0 ? double(v.data.size() / sizeof(float) / std::max(1, v.channels)) / v.sample_rate : 0.0;
            break;
        case OMNI_VIDEO:
            bytes = omni::media::encode_avi(v);
            j["type"] = "video/x-msvideo";
            j["frames"] = v.frames;
            break;
        default:
            bytes = v.data;
            j["type"] = "application/octet-stream";
    }
    j["data"] = base64_encode(bytes.data(), bytes.size());
    return j;
}

} // namespace protocol
