// The JSON form of requests and results, shared by `omni serve` and the browser build.
//
// request:  {"task": "chat", "inputs": [{"text": "..."}, {"file": "<base64>", "name": "a.png"},
//            {"json": {...}}, {"tensor": {"name": "x", "dtype": "float32", "shape": [..], "data": [..]}}],
//            "options": {...}}
// result:   {"outputs": [{"name": "text", "text": "..."}, {"name": "image", "type": "image/png",
//            "data": "<base64>"}, {"name": "rows", "json": ...}, {"name": "y", "tensor": {...}}],
//            "meta": {...}}
// SPDX-License-Identifier: MIT
#pragma once

#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "../../src/core/internal.h"

namespace protocol {

using nlohmann::json;

std::string base64_encode(const uint8_t * data, size_t size);
std::vector<uint8_t> base64_decode(const std::string & text);

struct Call {
    std::string               task;
    std::vector<omni::Value>  inputs;
    json                      options = json::object();
};

Call parse_call(const json & body); // throws omni::Error on bad input
json tensor_json(const omni::Value & v);
json output_json(const omni::Value & v); // media are encoded (PNG, WAV, AVI) and base64'd

} // namespace protocol
