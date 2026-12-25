// Optional hand-over to ONNX Runtime, loaded at run time when it is installed.
// SPDX-License-Identifier: MIT
#pragma once

#include <map>
#include <string>
#include <vector>

#include "onnx.h"

namespace omni {
namespace graph {

struct OrtModel;

// nullptr when ONNX Runtime is not available; why says what was tried.
// With `coreml` it uses its Core ML provider for that model, on the Neural Engine.
OrtModel *          ort_open(const std::string & path, int threads, const Model * coreml, std::string & why);
void                ort_close(OrtModel * m);
std::vector<Tensor> ort_run(OrtModel & m, const std::map<std::string, Tensor> & feeds, const Model & model);

} // namespace graph
} // namespace omni
