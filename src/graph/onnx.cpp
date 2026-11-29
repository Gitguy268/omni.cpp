// Parser for ONNX ModelProto. Model files are untrusted: every length is bounds-checked and
// external data may only come from the model's own folder.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>

#include "../core/media.h"
#include "../core/sniff.h"
#include "onnx.h"

namespace omni {
namespace graph {

using proto::Reader;

namespace {

constexpr int max_depth = 32; // nesting of subgraphs

void read_ints(Reader & r, std::vector<int64_t> & out) {
    if (r.wire() == 2) {
        Reader p = r.sub();
        while (!p.done()) out.push_back(p.sint());
    } else {
        r.expect(0);
        out.push_back(r.sint());
    }
}

void read_floats(Reader & r, std::vector<float> & out) {
    if (r.wire() == 2) {
        Reader p = r.sub();
        while (!p.done()) out.push_back(p.float32());
    } else {
        r.expect(5);
        out.push_back(r.float32());
    }
}

// Opens a file named by the model, which must stay inside the model's folder.
std::string external_path(const std::string & base_dir, const std::string & location) {
    if (location.empty() || location[0] == '/' || location.find('\0') != std::string::npos) {
        fail(OMNI_ERR_FORMAT, "external data path must be relative: " + location);
    }
    char base_real[PATH_MAX], file_real[PATH_MAX];
    const std::string joined = base_dir + "/" + location;
    if (!realpath(base_dir.c_str(), base_real) || !realpath(joined.c_str(), file_real)) {
        fail(OMNI_ERR_IO, "cannot open external data " + joined);
    }
    // realpath resolves ".." and symlinks, so a prefix test is enough.
    const std::string base = std::string(base_real) + "/";
    if (std::string(file_real).compare(0, base.size(), base) != 0) {
        fail(OMNI_ERR_FORMAT, "external data points outside the model folder: " + location);
    }
    return file_real;
}

} // namespace

Tensor parse_tensor(Reader r, const std::string & base_dir, std::string * name) {
    std::vector<int64_t> dims, int64_data, int32_data, uint64_data;
    std::vector<float>   float_data;
    std::vector<double>  double_data;
    std::vector<std::string> string_data;
    std::map<std::string, std::string> external;
    Reader raw;
    bool   has_raw = false;
    int    dtype = 0, location = 0;

    while (r.next()) {
        switch (r.field()) {
            case 1: read_ints(r, dims); break;
            case 2: dtype = int(r.varint()); break;
            case 4: read_floats(r, float_data); break;
            case 5: read_ints(r, int32_data); break;
            case 6: string_data.push_back(r.str()); break;
            case 7: read_ints(r, int64_data); break;
            case 8: { const std::string s = r.str(); if (name) *name = s; break; }
            case 9: raw = r.sub(); has_raw = true; break;
            case 10:
                if (r.wire() == 2) {
                    Reader p = r.sub();
                    while (!p.done()) {
                        const uint64_t bits = p.fixed64();
                        double d;
                        memcpy(&d, &bits, 8);
                        double_data.push_back(d);
                    }
                } else {
                    const uint64_t bits = r.fixed64();
                    double d;
                    memcpy(&d, &bits, 8);
                    double_data.push_back(d);
                }
                break;
            case 11: read_ints(r, uint64_data); break;
            case 13: {
                Reader e = r.sub();
                std::string key, value;
                while (e.next()) {
                    if (e.field() == 1) key = e.str();
                    else if (e.field() == 2) value = e.str();
                    else e.skip();
                }
                external[key] = value;
                break;
            }
            case 14: location = int(r.varint()); break;
            default: r.skip();
        }
    }
    if (dtype == 0) {
        fail(OMNI_ERR_FORMAT, "tensor without an element type");
    }

    Tensor t;
    t.dtype = dtype;
    t.shape = dims;
    const int64_t n = element_count(dims);

    if (dtype == STRING) {
        if (int64_t(string_data.size()) != n) fail(OMNI_ERR_FORMAT, "string tensor has the wrong number of values");
        t.strs = std::make_shared<std::vector<std::string>>(std::move(string_data));
        return t;
    }
    const size_t elem = dtype_size(dtype);
    const size_t bytes = size_t(n) * elem;

    if (location == 1) {
        const std::string path = external_path(base_dir, external["location"]);
        const long long offset = external.count("offset") ? atoll(external["offset"].c_str()) : 0;
        const long long length = external.count("length") ? atoll(external["length"].c_str()) : (long long) bytes;
        if (offset < 0 || length < 0 || size_t(length) != bytes) {
            fail(OMNI_ERR_FORMAT, "external data length does not match the tensor");
        }
        std::unique_ptr<FILE, int (*)(FILE *)> f(fopen(path.c_str(), "rb"), fclose);
        if (!f || fseeko(f.get(), off_t(offset), SEEK_SET) != 0) fail(OMNI_ERR_IO, "cannot read " + path);
        t = Tensor::make(dtype, dims);
        if (bytes && fread(t.raw(), 1, bytes, f.get()) != bytes) fail(OMNI_ERR_FORMAT, path + " is shorter than the model says");
        return t;
    }
    // The data must be present before the memory for it is allocated.
    if (has_raw) {
        if (raw.size() != bytes) fail(OMNI_ERR_FORMAT, "raw data does not match the tensor shape");
        t = Tensor::make(dtype, dims);
        if (bytes) memcpy(t.raw(), raw.data(), bytes);
        return t;
    }
    auto fill = [&](auto & src, auto convert_one) {
        if (int64_t(src.size()) != n) fail(OMNI_ERR_FORMAT, "tensor has the wrong number of values");
        t = Tensor::make(dtype, dims);
        with_type(dtype, [&](auto tag) {
            using T = decltype(tag);
            T * p = t.ptr<T>();
            for (int64_t i = 0; i < n; i++) p[i] = convert_one(src[size_t(i)], tag);
        });
    };
    if (dtype == FLOAT) {
        fill(float_data, [](float v, auto tag) { return convert<decltype(tag)>(v); });
    } else if (dtype == DOUBLE) {
        fill(double_data, [](double v, auto tag) { return convert<decltype(tag)>(v); });
    } else if (dtype == INT64) {
        fill(int64_data, [](int64_t v, auto tag) { return convert<decltype(tag)>(v); });
    } else if (dtype == UINT32 || dtype == UINT64) {
        fill(uint64_data, [](int64_t v, auto tag) { return convert<decltype(tag)>(uint64_t(v)); });
    } else if (dtype == FLOAT16 || dtype == BFLOAT16) {
        // int32_data holds the bit patterns.
        if (int64_t(int32_data.size()) != n) fail(OMNI_ERR_FORMAT, "tensor has the wrong number of values");
        t = Tensor::make(dtype, dims);
        for (int64_t i = 0; i < n; i++) t.ptr<uint16_t>()[i] = uint16_t(int32_data[size_t(i)]);
    } else {
        fill(int32_data, [](int64_t v, auto tag) { return convert<decltype(tag)>(v); });
    }
    return t;
}

namespace {

Graph parse_graph(Reader r, const std::string & base_dir, int depth);

std::pair<std::string, Attr> parse_attr(Reader r, const std::string & base_dir, int depth) {
    std::string name;
    Attr a;
    while (r.next()) {
        switch (r.field()) {
            case 1: name = r.str(); break;
            case 2: a.f = r.float32(); break;
            case 3: a.i = r.sint(); break;
            case 4: a.s = r.str(); break;
            case 5: a.t = parse_tensor(r.sub(), base_dir); break;
            case 6: a.g = std::make_shared<Graph>(parse_graph(r.sub(), base_dir, depth + 1)); break;
            case 7: read_floats(r, a.floats); break;
            case 8: read_ints(r, a.ints); break;
            case 9: a.strings.push_back(r.str()); break;
            case 10: a.tensors.push_back(parse_tensor(r.sub(), base_dir)); break;
            case 20: a.type = int(r.varint()); break;
            default: r.skip();
        }
    }
    return {name, std::move(a)};
}

Node parse_node(Reader r, const std::string & base_dir, int depth) {
    Node n;
    while (r.next()) {
        switch (r.field()) {
            case 1: n.in.push_back(r.str()); break;
            case 2: n.out.push_back(r.str()); break;
            case 3: n.name = r.str(); break;
            case 4: n.op = r.str(); break;
            case 5: n.attrs.insert(parse_attr(r.sub(), base_dir, depth)); break;
            case 7: n.domain = r.str(); break;
            default: r.skip();
        }
    }
    if (n.domain == "ai.onnx") n.domain.clear();
    return n;
}

ValueInfo parse_value_info(Reader r) {
    ValueInfo v;
    while (r.next()) {
        if (r.field() == 1) {
            v.name = r.str();
        } else if (r.field() == 2) {
            Reader type = r.sub();
            while (type.next()) {
                if (type.field() != 1) {
                    v.is_tensor = type.field() == 6; // 6 is the denotation, not a type
                    type.skip();
                    continue;
                }
                Reader tensor = type.sub();
                while (tensor.next()) {
                    if (tensor.field() == 1) {
                        v.dtype = int(tensor.varint());
                    } else if (tensor.field() == 2) {
                        Reader shape = tensor.sub();
                        while (shape.next()) {
                            if (shape.field() != 1) {
                                shape.skip();
                                continue;
                            }
                            Reader dim = shape.sub();
                            int64_t value = -1;
                            std::string param;
                            while (dim.next()) {
                                if (dim.field() == 1) value = dim.sint();
                                else if (dim.field() == 2) param = dim.str();
                                else dim.skip();
                            }
                            v.shape.push_back(value);
                            v.dim_names.push_back(param);
                        }
                    } else {
                        tensor.skip();
                    }
                }
            }
        } else {
            r.skip();
        }
    }
    return v;
}

Graph parse_graph(Reader r, const std::string & base_dir, int depth) {
    if (depth > max_depth) {
        fail(OMNI_ERR_FORMAT, "subgraphs are nested too deeply");
    }
    Graph g;
    while (r.next()) {
        switch (r.field()) {
            case 1: g.nodes.push_back(parse_node(r.sub(), base_dir, depth)); break;
            case 5: {
                std::string name;
                Tensor t = parse_tensor(r.sub(), base_dir, &name);
                g.init[name] = std::move(t);
                break;
            }
            case 11: g.inputs.push_back(parse_value_info(r.sub())); break;
            case 12: g.outputs.push_back(parse_value_info(r.sub())); break;
            case 13: g.values.push_back(parse_value_info(r.sub())); break;
            case 15: fail(OMNI_ERR_UNSUPPORTED, "sparse initializers are not supported");
            default: r.skip();
        }
    }
    return g;
}

} // namespace

Model load_model(const std::string & path) {
    // 8 GB, or what a 32-bit build can address.
    const std::vector<uint8_t> file = media::read_file(path, size_t(std::min<uint64_t>(uint64_t(8) << 30, SIZE_MAX / 2)));
    const std::string base_dir = dir_name(path);
    Model m;
    bool has_graph = false;
    Reader r(file.data(), file.size());
    while (r.next()) {
        switch (r.field()) {
            case 1: m.ir_version = int(r.varint()); break;
            case 2: m.producer = r.str(); break;
            case 7: m.graph = parse_graph(r.sub(), base_dir, 0); has_graph = true; break;
            case 8: {
                Reader o = r.sub();
                std::string domain;
                int version = 0;
                while (o.next()) {
                    if (o.field() == 1) domain = o.str();
                    else if (o.field() == 2) version = int(o.varint());
                    else o.skip();
                }
                if (domain == "ai.onnx") domain.clear();
                m.opsets[domain] = version;
                break;
            }
            case 14: {
                Reader e = r.sub();
                std::string key, value;
                while (e.next()) {
                    if (e.field() == 1) key = e.str();
                    else if (e.field() == 2) value = e.str();
                    else e.skip();
                }
                m.metadata[key] = value;
                break;
            }
            case 25: {
                Reader f = r.sub();
                while (f.next()) {
                    if (f.field() == 1) m.functions.push_back(f.str());
                    else f.skip();
                }
                break;
            }
            default: r.skip();
        }
    }
    if (!has_graph) {
        fail(OMNI_ERR_FORMAT, path + " has no graph: not an ONNX model");
    }
    return m;
}

} // namespace graph
} // namespace omni
