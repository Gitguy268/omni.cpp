// SPDX-License-Identifier: MIT
#pragma once

#include <string>

#include "internal.h"

namespace omni {

// The projector that belongs to a GGUF model: an "mmproj" file in the same folder.
// Returns "" when there is none or when the choice is ambiguous.
std::string find_mmproj(const std::string & model_path);

std::string base_name(const std::string & path);
std::string dir_name(const std::string & path);
std::string lower(std::string s);
bool        file_exists(const std::string & path);

} // namespace omni
