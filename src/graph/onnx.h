// ONNX model files.
// SPDX-License-Identifier: MIT
#pragma once

#include <map>
#include <string>
#include <vector>

#include "proto.h"
#include "tensor.h"

namespace omni {
namespace graph {

struct Graph;

struct Attr {
    int                      type = 0; // AttributeProto.AttributeType
    float                    f = 0;
    int64_t                  i = 0;
    std::string              s;
    Tensor                   t;
    std::shared_ptr<Graph>   g;
    std::vector<float>       floats;
    std::vector<int64_t>     ints;
    std::vector<std::string> strings;
    std::vector<Tensor>      tensors;
};

struct Node {
    std::string                 op, domain, name;
    std::vector<std::string>    in, out;
    std::map<std::string, Attr> attrs;
};

struct ValueInfo {
    std::string              name;
    int                      dtype = 0;
    bool                     is_tensor = true;
    std::vector<int64_t>     shape;     // -1 where symbolic
    std::vector<std::string> dim_names; // symbolic names, "" for fixed
};

struct Graph {
    std::vector<Node>             nodes;
    std::map<std::string, Tensor> init;
    std::vector<ValueInfo>        inputs, outputs, values;
};

struct Model {
    Graph                              graph;
    std::map<std::string, int>         opsets; // domain ("" is the default) to version
    std::map<std::string, std::string> metadata;
    std::string                        producer;
    int                                ir_version = 0;
    std::vector<std::string>           functions; // local functions, not supported

    int opset(const std::string & domain) const {
        auto it = opsets.find(domain);
        return it == opsets.end() ? 1 : it->second;
    }
};

// base_dir is where external tensor data may be read from.
Model  load_model(const std::string & path);
Tensor parse_tensor(proto::Reader r, const std::string & base_dir, std::string * name = nullptr);

} // namespace graph
} // namespace omni
