// Core ML models (.mlpackage, .mlmodel, .mlmodelc) through Apple's framework, which spreads the
// work over the CPU, the GPU and the Neural Engine by itself.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <chrono>

#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>

#include "../core/media.h"
#include "tensor.h"
#include "values.h"

namespace omni {

bool has_neural_engine() {
    if (@available(macOS 14.0, *)) {
        for (id<MLComputeDeviceProtocol> d in MLAllComputeDevices()) {
            if ([d isKindOfClass:[MLNeuralEngineComputeDevice class]]) return true;
        }
    }
    return false;
}

namespace graph {
namespace {

std::string str(NSString * s) {
    return s ? std::string([s UTF8String]) : std::string();
}

[[noreturn]] void fail_with(omni_status status, const std::string & what, NSError * e) {
    fail(status, "Core ML " + what + (e ? ": " + str(e.localizedDescription) : ""));
}

// ONNX numbering, 0 when omni has no such type.
int dtype_of(MLMultiArrayDataType t) {
    switch (t) {
        case MLMultiArrayDataTypeFloat16: return FLOAT16;
        case MLMultiArrayDataTypeFloat32: return FLOAT;
        case MLMultiArrayDataTypeDouble:  return DOUBLE;
        case MLMultiArrayDataTypeInt32:   return INT32;
        default:                          return 0;
    }
}

std::vector<int64_t> list(NSArray<NSNumber *> * a) {
    std::vector<int64_t> out;
    for (NSNumber * n in a) out.push_back(n.longLongValue);
    return out;
}

// Copies between omni's dense rows and Core ML's, which may have room between them.
void copy(uint8_t * dense, uint8_t * spaced, const std::vector<int64_t> & shape, const std::vector<int64_t> & strides, size_t size,
          bool to_dense, size_t dim = 0) {
    if (dim == shape.size()) {
        to_dense ? memcpy(dense, spaced, size) : memcpy(spaced, dense, size);
        return;
    }
    size_t step = size;
    for (size_t d = dim + 1; d < shape.size(); d++) step *= size_t(shape[d]);
    if (dim + 1 == shape.size() && strides[dim] == 1) {
        const size_t n = size * size_t(shape[dim]);
        to_dense ? memcpy(dense, spaced, n) : memcpy(spaced, dense, n);
        return;
    }
    for (int64_t i = 0; i < shape[dim]; i++) {
        copy(dense + size_t(i) * step, spaced + size_t(i * strides[dim]) * size, shape, strides, size, to_dense, dim + 1);
    }
}

Tensor to_tensor(MLMultiArray * a) {
    const int dtype = dtype_of(a.dataType);
    if (!dtype) fail(OMNI_ERR_UNSUPPORTED, "the Core ML model returns a number type omni does not have");
    __block Tensor t = Tensor::make(dtype, list(a.shape));
    [a getBytesWithHandler:^(const void * bytes, NSInteger) {
        copy(t.raw(), static_cast<uint8_t *>(const_cast<void *>(bytes)), t.shape, list(a.strides), dtype_size(dtype), true);
    }];
    return t;
}

MLFeatureValue * from_tensor(Tensor t, MLMultiArrayConstraint * want, const std::string & name) {
    const int dtype = dtype_of(want.dataType);
    if (!dtype || t.dtype == STRING) fail(OMNI_ERR_UNSUPPORTED, "input \"" + name + "\" has a type omni cannot fill");
    if (t.dtype != dtype) t = cast(t, dtype);
    NSMutableArray<NSNumber *> * shape = [NSMutableArray array];
    for (int64_t d : t.shape) [shape addObject:@(d)];
    NSError * e = nil;
    MLMultiArray * a = [[MLMultiArray alloc] initWithShape:shape dataType:want.dataType error:&e];
    if (!a) fail_with(OMNI_ERR_ARGUMENT, "input \"" + name + "\"", e);
    __block Tensor source = t;
    [a getMutableBytesWithHandler:^(void * bytes, NSInteger, NSArray<NSNumber *> * strides) {
        copy(source.raw(), static_cast<uint8_t *>(bytes), source.shape, list(strides), dtype_size(dtype), false);
    }];
    return [MLFeatureValue featureValueWithMultiArray:a];
}

// Core ML scales and crops the picture itself, to the size and pixel format the model asks for.
MLFeatureValue * from_image(const Value & input, MLImageConstraint * want) {
    const Value rgb = media::to_rgb(input);
    std::vector<uint8_t> rgba(size_t(rgb.width) * size_t(rgb.height) * 4, 255);
    for (size_t i = 0; i < rgba.size() / 4; i++) memcpy(&rgba[i * 4], &rgb.data[i * 3], 3);
    CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef ctx = CGBitmapContextCreate(rgba.data(), size_t(rgb.width), size_t(rgb.height), 8, size_t(rgb.width) * 4, space,
                                             uint32_t(kCGImageAlphaNoneSkipLast));
    CGImageRef image = ctx ? CGBitmapContextCreateImage(ctx) : nullptr;
    NSError * e = nil;
    MLFeatureValue * v = image ? [MLFeatureValue featureValueWithCGImage:image constraint:want options:nil error:&e] : nil;
    CGImageRelease(image);
    CGContextRelease(ctx);
    CGColorSpaceRelease(space);
    if (!v) fail_with(OMNI_ERR_ARGUMENT, "cannot use this image", e);
    return v;
}

class CoreMLEngine : public Engine {
public:
    CoreMLEngine(const std::string & path, const json & options) {
        @autoreleasepool {
            NSError * e = nil;
            NSURL * url = [NSURL fileURLWithPath:@(path.c_str())];
            if (![url.pathExtension.lowercaseString isEqualToString:@"mlmodelc"]) {
                compiled_ = url = [MLModel compileModelAtURL:url error:&e];
                if (!url) fail_with(OMNI_ERR_LOAD, "could not compile " + path, e);
            }
            MLModelConfiguration * config = [MLModelConfiguration new];
            ane_ = use_neural_engine(options);
            if (ane_) config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
            model_ = [MLModel modelWithContentsOfURL:url configuration:config error:&e];
            if (!model_) {
                remove_compiled();
                fail_with(OMNI_ERR_LOAD, "could not load " + path, e);
            }
            if (ane_) count_operations(url, config);
        }
    }
    ~CoreMLEngine() override { remove_compiled(); }

    json info() const override {
        @autoreleasepool {
            MLModelDescription * d = model_.modelDescription;
            json j = {{"engine", "coreml"}, {"backend", ane_ ? "cpu and neural engine" : "all"}, {"tasks", tasks()},
                      {"inputs", features(d.inputDescriptionsByName)}, {"outputs", features(d.outputDescriptionsByName)}};
            if (operations_) j["neural_engine_operations"] = {{"planned", on_ane_}, {"all", operations_}};
            return j;
        }
    }

    void run(const Request & req, Response & res, Sink & sink) override {
        const auto start = std::chrono::steady_clock::now();
        const auto offered = tasks();
        const std::string task = req.task.empty() ? offered.front() : req.task;
        if (std::find(offered.begin(), offered.end(), task) == offered.end()) {
            fail(OMNI_ERR_UNSUPPORTED, "this Core ML model cannot do \"" + task + "\"");
        }
        sink.check();
        @autoreleasepool {
            NSError * e = nil;
            MLDictionaryFeatureProvider * in = [[MLDictionaryFeatureProvider alloc] initWithDictionary:feeds(req) error:&e];
            id<MLFeatureProvider> out = in ? [model_ predictionFromFeatures:in error:&e] : nil;
            if (!out) fail_with(OMNI_ERR_RUN, "could not run the model", e);
            if (task == "classify") classes(out, req, res);
            else tensors(out, res);
        }
        res.meta["task"]     = task;
        res.meta["backend"]  = "coreml";
        res.meta["total_ms"] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    }

private:
    void remove_compiled() {
        if (compiled_) [[NSFileManager defaultManager] removeItemAtURL:compiled_ error:nil];
        compiled_ = nil;
    }

    // Core ML moves work to the CPU without saying so. This asks it for its plan.
    void count_operations(NSURL * url, MLModelConfiguration * config) {
        if (@available(macOS 14.4, *)) {
            __block MLComputePlan * plan = nil;
            dispatch_semaphore_t done = dispatch_semaphore_create(0);
            [MLComputePlan loadContentsOfURL:url configuration:config completionHandler:^(MLComputePlan * p, NSError *) {
                plan = p;
                dispatch_semaphore_signal(done);
            }];
            dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
            auto count = [&](MLComputePlanDeviceUsage * use) {
                if (!use) return; // constants
                operations_++;
                on_ane_ += [use.preferredComputeDevice isKindOfClass:[MLNeuralEngineComputeDevice class]];
            };
            for (MLModelStructureProgramOperation * op in plan.modelStructure.program.functions[@"main"].block.operations) {
                count([plan computeDeviceUsageForMLProgramOperation:op]);
            }
            for (MLModelStructureNeuralNetworkLayer * layer in plan.modelStructure.neuralNetwork.layers) {
                count([plan computeDeviceUsageForNeuralNetworkLayer:layer]);
            }
        }
    }

    std::vector<std::string> tasks() const {
        MLModelDescription * d = model_.modelDescription;
        const bool image = d.inputDescriptionsByName.count == 1 &&
                           d.inputDescriptionsByName.allValues.firstObject.type == MLFeatureTypeImage;
        if (image && d.predictedProbabilitiesName) return {"classify", "tensor"};
        return {"tensor"};
    }

    static json features(NSDictionary<NSString *, MLFeatureDescription *> * all) {
        json out = json::array();
        for (NSString * name in [all.allKeys sortedArrayUsingSelector:@selector(compare:)]) {
            MLFeatureDescription * f = all[name];
            json j = {{"name", str(name)}};
            if (f.type == MLFeatureTypeMultiArray) {
                const int dtype = dtype_of(f.multiArrayConstraint.dataType);
                j["dtype"] = dtype ? dtype_name(dtype) : "other";
                j["shape"] = list(f.multiArrayConstraint.shape);
            } else if (f.type == MLFeatureTypeImage) {
                j["dtype"] = "image";
                j["shape"] = {f.imageConstraint.pixelsHigh, f.imageConstraint.pixelsWide};
            } else {
                j["dtype"] = f.type == MLFeatureTypeString ? "string" : f.type == MLFeatureTypeDictionary ? "dictionary" : "number";
            }
            out.push_back(j);
        }
        return out;
    }

    // Inputs by name, or in alphabetical order when they have none.
    NSDictionary<NSString *, MLFeatureValue *> * feeds(const Request & req) const {
        NSDictionary<NSString *, MLFeatureDescription *> * want = model_.modelDescription.inputDescriptionsByName;
        NSArray<NSString *> * order = [want.allKeys sortedArrayUsingSelector:@selector(compare:)];
        NSMutableDictionary<NSString *, MLFeatureValue *> * out = [NSMutableDictionary dictionary];
        auto take = [&](const std::string & given) {
            for (NSString * n in order) {
                if (given.empty() ? out[n] == nil : given == str(n)) return want[n];
            }
            fail(OMNI_ERR_ARGUMENT, given.empty() ? "more inputs than the model has" : "the model has no input named \"" + given + "\"");
        };
        auto add = [&](MLFeatureDescription * f, const Tensor & t) {
            if (f.type != MLFeatureTypeMultiArray) fail(OMNI_ERR_ARGUMENT, "input \"" + str(f.name) + "\" is not a tensor");
            out[f.name] = from_tensor(t, f.multiArrayConstraint, str(f.name));
        };
        for (const auto & v : req.inputs) {
            if (v.kind == OMNI_TENSOR) {
                add(take(v.name), from_value(v));
            } else if (v.kind == OMNI_JSON || v.kind == OMNI_TEXT) {
                const json j = json::parse(v.str(), nullptr, false);
                if (j.is_discarded()) fail(OMNI_ERR_ARGUMENT, "tensor input must be JSON");
                if (j.is_object() && !j.contains("data")) {
                    for (auto it = j.begin(); it != j.end(); ++it) add(take(it.key()), tensor_from_json(it.value(), 0));
                } else {
                    add(take(""), tensor_from_json(j, 0));
                }
            } else {
                MLFeatureDescription * f = take("");
                if (f.type != MLFeatureTypeImage) fail(OMNI_ERR_ARGUMENT, "input \"" + str(f.name) + "\" is not an image");
                out[f.name] = from_image(v, f.imageConstraint);
            }
        }
        return out;
    }

    void classes(id<MLFeatureProvider> out, const Request & req, Response & res) const {
        NSDictionary<id, NSNumber *> * scores = [out featureValueForName:model_.modelDescription.predictedProbabilitiesName].dictionaryValue;
        const size_t top = size_t(std::max(1, req.opt("top", 5)));
        json best = json::array();
        for (id label in [scores keysSortedByValueUsingComparator:^(NSNumber * a, NSNumber * b) { return [b compare:a]; }]) {
            if (best.size() == top) break;
            best.push_back({{"label", str([label description])}, {"score", scores[label].doubleValue}});
        }
        res.outputs.push_back(Value::json_value({{"top", best}}, "classes"));
    }

    void tensors(id<MLFeatureProvider> out, Response & res) const {
        for (NSString * name in [out.featureNames.allObjects sortedArrayUsingSelector:@selector(compare:)]) {
            MLFeatureValue * v = [out featureValueForName:name];
            if (v.type == MLFeatureTypeMultiArray) res.outputs.push_back(to_value(to_tensor(v.multiArrayValue), str(name)));
            else res.meta["skipped_outputs"].push_back(str(name)); // pictures, text and dictionaries
        }
    }

    MLModel * model_    = nil;
    NSURL *   compiled_ = nil;
    bool      ane_      = false;
    size_t    operations_ = 0, on_ane_ = 0;
};

} // namespace
} // namespace graph

std::unique_ptr<Engine> make_coreml_engine(const std::string & path, const json & options, const json &) {
    return std::unique_ptr<Engine>(new graph::CoreMLEngine(path, options));
}

} // namespace omni
