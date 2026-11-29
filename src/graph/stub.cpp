// Placeholder until the ONNX engine lands.
#include "../core/internal.h"
namespace omni {
std::unique_ptr<Engine> make_onnx_engine(const std::string &, const json &, const json &) {
    fail(OMNI_ERR_UNSUPPORTED, "the ONNX engine is not built yet");
}
}
