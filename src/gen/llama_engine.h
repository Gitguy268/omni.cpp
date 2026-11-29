// SPDX-License-Identifier: MIT
#pragma once

#include "llama.h"
#include "mtmd.h"

#include "../core/internal.h"

namespace omni {

// Full-duplex speech-to-speech (Moshi family), see duplex.cpp.
void run_duplex(llama_model * model, llama_context * lctx, mtmd_context * mctx, const Request & req,
                Response & res, Sink & sink);

} // namespace omni
