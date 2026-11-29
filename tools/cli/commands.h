// SPDX-License-Identifier: MIT
#pragma once

#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "../../src/core/media.h"
#include "omni.h"

namespace cli {

// Loads a model or exits with the error.
class Model {
public:
    Model(const std::string & path, const nlohmann::json & options);
    ~Model();
    Model(const Model &)             = delete;
    Model & operator=(const Model &) = delete;
    omni_model *   get() { return m_; }
    nlohmann::json info() const;

private:
    omni_model * m_ = nullptr;
};

omni_value view(const omni::Value & v);

nlohmann::json run_model(Model & model, const std::string & task, const std::vector<omni::Value> & inputs,
                         const nlohmann::json & options, std::vector<omni::Value> & outputs, bool print_tokens);

int  cmd_doctor();
int  cmd_serve(const nlohmann::json & options, const std::vector<std::string> & positional);
int  run_policy_env(Model & model, const nlohmann::json & options, bool as_json);
void draw_boxes(const std::vector<omni::Value> & inputs, const std::vector<omni::Value> & outputs,
                const std::string & path);

} // namespace cli
