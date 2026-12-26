// Conversions between the API's values and tensors, shared by the ONNX and Core ML engines.
// SPDX-License-Identifier: MIT
#pragma once

#include "tensor.h"

namespace omni {
namespace graph {

Value  to_value(const Tensor & t, const std::string & name);
Tensor from_value(const Value & v);
// {"data": [...], "shape": [...], "dtype": "..."} or a nested list. A hint of 0 means float.
Tensor tensor_from_json(const json & j, int dtype_hint);

} // namespace graph
} // namespace omni
