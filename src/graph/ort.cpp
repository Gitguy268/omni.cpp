// SPDX-License-Identifier: MIT
#include "ort.h"

#ifdef OMNI_HAS_ORT
#include <dlfcn.h>
#include <cstdlib>

#include <onnxruntime_c_api.h>
#endif

namespace omni {
namespace graph {

#ifndef OMNI_HAS_ORT

struct OrtModel {};

OrtModel * ort_open(const std::string &, int, const Model *, std::string & why) {
    why = "this build of omni has no ONNX Runtime support";
    return nullptr;
}
void ort_close(OrtModel * m) {
    delete m;
}
std::vector<Tensor> ort_run(OrtModel &, const std::map<std::string, Tensor> &, const Model &) {
    fail(OMNI_ERR_UNSUPPORTED, "no ONNX Runtime");
}

#else

namespace {

const OrtApi * load_api(std::string & why) {
    static const OrtApi * api = nullptr;
    static std::string error;
    static bool tried = false;
    if (tried) {
        why = error;
        return api;
    }
    tried = true;
    std::vector<std::string> candidates;
    if (const char * env = getenv("OMNI_ONNXRUNTIME")) candidates.push_back(env);
#ifdef __APPLE__
    candidates.insert(candidates.end(), {"/opt/homebrew/opt/onnxruntime/lib/libonnxruntime.dylib",
                                         "/usr/local/opt/onnxruntime/lib/libonnxruntime.dylib", "libonnxruntime.dylib"});
#else
    candidates.insert(candidates.end(), {"libonnxruntime.so", "libonnxruntime.so.1", "/usr/local/lib/libonnxruntime.so"});
#endif
    for (const auto & c : candidates) {
        void * lib = dlopen(c.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!lib) continue;
        using GetBase = const OrtApiBase * (*)();
        auto base = reinterpret_cast<GetBase>(dlsym(lib, "OrtGetApiBase"));
        // The API table only grows, and everything omni calls exists since version 16 (ONNX
        // Runtime 1.16), so asking for 16 keeps older installs working.
        constexpr uint32_t needed = ORT_API_VERSION < 16 ? ORT_API_VERSION : 16;
        if (base && (api = base()->GetApi(needed))) {
            return api;
        }
        error = c + " is too old (omni needs ONNX Runtime 1.16 or newer)";
        why = error;
        return nullptr;
    }
    error = "ONNX Runtime is not installed (set OMNI_ONNXRUNTIME to the library path)";
    why = error;
    return nullptr;
}

void check(const OrtApi * api, OrtStatus * status) {
    if (!status) return;
    const std::string msg = api->GetErrorMessage(status);
    api->ReleaseStatus(status);
    fail(OMNI_ERR_RUN, "ONNX Runtime: " + msg);
}

} // namespace

struct OrtModel {
    const OrtApi *      api     = nullptr;
    OrtEnv *            env     = nullptr;
    OrtSessionOptions * options = nullptr;
    OrtSession *        session = nullptr;
    ~OrtModel() {
        if (session) api->ReleaseSession(session);
        if (options) api->ReleaseSessionOptions(options);
        if (env) api->ReleaseEnv(env);
    }
};

OrtModel * ort_open(const std::string & path, int threads, const Model * coreml, std::string & why) {
    const OrtApi * api = load_api(why);
    if (!api) return nullptr;
    std::unique_ptr<OrtModel> m(new OrtModel());
    m->api = api;
    try {
        check(api, api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "omni", &m->env));
        check(api, api->CreateSessionOptions(&m->options));
        if (threads > 0) check(api, api->SetIntraOpNumThreads(m->options, threads));
        if (coreml) {
            // The older of its two formats: it runs in 16 bits, which the Neural Engine needs. The
            // other one, MLProgram, keeps 32 bits and ends up on the CPU.
            const char * keys[] = {"ModelFormat", "MLComputeUnits"}, * values[] = {"NeuralNetwork", "CPUAndNeuralEngine"};
            check(api, api->SessionOptionsAppendExecutionProvider(m->options, "CoreML", keys, values, 2));
            // It wants fixed shapes, and omni runs one item at a time.
            for (const auto & in : coreml->graph.inputs) {
                if (!in.shape.empty() && in.shape[0] < 0 && !in.dim_names[0].empty()) {
                    check(api, api->AddFreeDimensionOverrideByName(m->options, in.dim_names[0].c_str(), 1));
                }
            }
        }
        check(api, api->CreateSession(m->env, path.c_str(), m->options, &m->session));
    } catch (const Error & e) {
        why = e.what();
        return nullptr;
    }
    why.clear();
    return m.release();
}

void ort_close(OrtModel * m) {
    delete m;
}

std::vector<Tensor> ort_run(OrtModel & m, const std::map<std::string, Tensor> & feeds, const Model & model) {
    const OrtApi * api = m.api;
    OrtMemoryInfo * mem = nullptr;
    check(api, api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem));
    std::unique_ptr<OrtMemoryInfo, void (*)(OrtMemoryInfo *)> mem_guard(mem, api->ReleaseMemoryInfo);
    OrtAllocator * alloc = nullptr;
    check(api, api->GetAllocatorWithDefaultOptions(&alloc));

    std::vector<const char *> in_names;
    std::vector<OrtValue *> in_values;
    auto release_all = [&](std::vector<OrtValue *> & v) {
        for (OrtValue * x : v) if (x) api->ReleaseValue(x);
        v.clear();
    };
    std::vector<OrtValue *> out_values;
    try {
        for (const auto & f : feeds) {
            const Tensor & t = f.second;
            OrtValue * v = nullptr;
            if (t.dtype == STRING) {
                check(api, api->CreateTensorAsOrtValue(alloc, t.shape.data(), t.shape.size(),
                                                       ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING, &v));
                std::vector<const char *> s;
                for (const auto & x : *t.strs) s.push_back(x.c_str());
                in_values.push_back(v);
                check(api, api->FillStringTensor(v, s.data(), s.size()));
            } else {
                check(api, api->CreateTensorWithDataAsOrtValue(mem, const_cast<uint8_t *>(t.raw()), t.bytes(), t.shape.data(),
                                                               t.shape.size(), ONNXTensorElementDataType(t.dtype), &v));
                in_values.push_back(v);
            }
            in_names.push_back(f.first.c_str());
        }
        // Maps and sequences (ZipMap) are left out; the label and score tensors are enough.
        std::vector<const char *> out_names;
        for (const auto & o : model.graph.outputs) {
            if (o.is_tensor) out_names.push_back(o.name.c_str());
        }
        out_values.assign(out_names.size(), nullptr);
        check(api, api->Run(m.session, nullptr, in_names.data(), in_values.data(), in_values.size(), out_names.data(),
                            out_names.size(), out_values.data()));

        std::vector<Tensor> out;
        size_t k = 0;
        for (const auto & o : model.graph.outputs) {
            if (!o.is_tensor) {
                Tensor placeholder;
                placeholder.dtype = SEQUENCE;
                placeholder.seq = std::make_shared<std::vector<Tensor>>();
                out.push_back(placeholder);
                continue;
            }
            OrtValue * v = out_values[k++];
            OrtTensorTypeAndShapeInfo * info = nullptr;
            check(api, api->GetTensorTypeAndShape(v, &info));
            ONNXTensorElementDataType type;
            size_t rank = 0;
            check(api, api->GetTensorElementType(info, &type));
            check(api, api->GetDimensionsCount(info, &rank));
            std::vector<int64_t> shape(rank);
            check(api, api->GetDimensions(info, shape.data(), rank));
            api->ReleaseTensorTypeAndShapeInfo(info);
            Tensor t = Tensor::make(int(type), shape);
            if (t.dtype == STRING) {
                size_t len = 0;
                check(api, api->GetStringTensorDataLength(v, &len));
                std::string buf(len, '\0');
                std::vector<size_t> offsets(t.strs->size());
                check(api, api->GetStringTensorContent(v, &buf[0], len, offsets.data(), offsets.size()));
                for (size_t i = 0; i < offsets.size(); i++) {
                    const size_t end = i + 1 < offsets.size() ? offsets[i + 1] : len;
                    (*t.strs)[i] = buf.substr(offsets[i], end - offsets[i]);
                }
            } else if (t.bytes()) {
                void * data = nullptr;
                check(api, api->GetTensorMutableData(v, &data));
                memcpy(t.raw(), data, t.bytes());
            }
            out.push_back(std::move(t));
        }
        release_all(in_values);
        release_all(out_values);
        return out;
    } catch (...) {
        release_all(in_values);
        release_all(out_values);
        throw;
    }
}

#endif

} // namespace graph
} // namespace omni
