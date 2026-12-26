// Decides what a model file is from its contents, and whether omni can run it.
// Nothing here loads weights or executes anything from the file.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <fstream>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <set>

#include <dirent.h>
#include <sys/stat.h>

#include "internal.h"
#include "sniff.h"
#include "../gen/mlx_lm.h"

namespace omni {

std::string base_name(const std::string & path) {
    const size_t end = path.find_last_not_of('/');
    if (end == std::string::npos) {
        return path;
    }
    const size_t slash = path.find_last_of('/', end);
    return path.substr(slash == std::string::npos ? 0 : slash + 1, end - (slash == std::string::npos ? 0 : slash + 1) + 1);
}

std::string dir_name(const std::string & path) {
    const size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? "." : path.substr(0, slash == 0 ? 1 : slash);
}

std::string lower(std::string s) {
    for (char & c : s) {
        c = char(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

bool file_exists(const std::string & path) {
    struct stat st;
    return stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

static bool ends_with(const std::string & s, const std::string & suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

static bool starts_with(const std::string & s, const std::string & prefix) {
    return s.compare(0, prefix.size(), prefix) == 0;
}

static std::vector<std::string> list_dir(const std::string & path) {
    std::vector<std::string> names;
    if (DIR * d = opendir(path.c_str())) {
        while (dirent * e = readdir(d)) {
            const std::string name = e->d_name;
            if (name != "." && name != ".." && !starts_with(name, "._")) {
                names.push_back(name);
            }
        }
        closedir(d);
    }
    std::sort(names.begin(), names.end());
    return names;
}

// The model name without extension and quantization suffix, used to pair files.
static std::string stem_of(std::string name) {
    name = lower(name);
    if (ends_with(name, ".gguf")) {
        name.resize(name.size() - 5);
    }
    static const char * quants[] = {"q2_k", "q3_k", "q4_0", "q4_1", "q4_k", "q4_k_m", "q4_k_s", "q5_0", "q5_k",
                                    "q5_k_m", "q6_k", "q8_0", "f16", "bf16", "f32", "fp16"};
    for (bool again = true; again;) {
        again = false;
        for (const char * q : quants) {
            for (const char * sep : {"-", "_", "."}) {
                const std::string suffix = std::string(sep) + q;
                if (ends_with(name, suffix)) {
                    name.resize(name.size() - suffix.size());
                    again = true;
                }
            }
        }
    }
    return name;
}

std::string find_mmproj(const std::string & model_path) {
    const std::string dir  = dir_name(model_path);
    const std::string stem = stem_of(base_name(model_path));
    std::vector<std::string> all, matching;
    for (const std::string & name : list_dir(dir)) {
        const std::string l = lower(name);
        if (!ends_with(l, ".gguf") || l.find("mmproj") == std::string::npos || name == base_name(model_path)) {
            continue;
        }
        all.push_back(dir + "/" + name);
        if (l.find(stem) != std::string::npos) {
            matching.push_back(dir + "/" + name);
        }
    }
    if (!matching.empty()) {
        // Several precisions of one projector: prefer the smaller 8-bit file.
        for (const auto & m : matching) {
            if (lower(m).find("q8_0") != std::string::npos) {
                return m;
            }
        }
        return matching.front();
    }
    return all.size() == 1 ? all.front() : "";
}

static json verdict(const char * format, const char * engine, const std::string & role) {
    json j = {{"format", format}, {"role", role}, {"runnable", engine != nullptr}};
    if (engine) {
        j["engine"] = engine;
    }
    return j;
}

static json refused(const char * format, const std::string & reason, const std::string & hint = "") {
    json j = {{"format", format}, {"role", "unsupported"}, {"runnable", false}, {"reason", reason}};
    if (!hint.empty()) {
        j["hint"] = hint;
    }
    return j;
}

static json coreml() {
#ifdef OMNI_HAS_COREML
    return verdict("coreml", "coreml", "model");
#else
    return refused("coreml", "Core ML models only run on Apple's frameworks.", "Use the original ONNX export.");
#endif
}

static json component(const char * format, const std::string & role, const std::string & hint) {
    json j = {{"format", format}, {"role", role}, {"runnable", false},
              {"reason", "This is a " + role + ", one part of a model."}};
    j["hint"] = hint;
    return j;
}

// Reads the key/value pairs and tensor names of a GGUF header. ggml's own parser rejects tensors
// with more than four dimensions, which some video models have, so this does not use it.
struct GgufHeader {
    std::string              arch, type, name;
    std::vector<std::string> tensors;
};

static bool read_gguf_header(const std::string & path, GgufHeader & h) {
    std::unique_ptr<FILE, int (*)(FILE *)> f(fopen(path.c_str(), "rb"), fclose);
    if (!f || fseeko(f.get(), 0, SEEK_END) != 0) {
        return false;
    }
    const uint64_t size = uint64_t(ftello(f.get()));
    if (fseeko(f.get(), 4, SEEK_SET) != 0) {
        return false;
    }
    auto read = [&](void * out, size_t n) { return fread(out, 1, n, f.get()) == n; };
    auto u32 = [&](uint32_t & v) { return read(&v, 4); };
    auto u64 = [&](uint64_t & v) { return read(&v, 8); };
    auto skip = [&](uint64_t n) {
        const uint64_t at = uint64_t(ftello(f.get()));
        return n <= size - std::min(size, at) && fseeko(f.get(), off_t(n), SEEK_CUR) == 0;
    };
    auto str = [&](std::string * out) {
        uint64_t n;
        if (!u64(n) || n > (64u << 20)) {
            return false;
        }
        if (!out || n > 4096) {
            return skip(n);
        }
        out->resize(size_t(n));
        return n == 0 || read(&(*out)[0], size_t(n));
    };
    // Bytes of each value type; 0 for strings (8) and arrays (9).
    static const uint64_t width[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};

    uint32_t version;
    uint64_t n_tensors, n_kv;
    if (!u32(version) || version < 2 || version > 3 || !u64(n_tensors) || !u64(n_kv) || n_tensors > (1u << 20) ||
        n_kv > (1u << 20)) {
        return false;
    }
    for (uint64_t i = 0; i < n_kv; i++) {
        std::string key;
        uint32_t t;
        if (!str(&key) || !u32(t) || t > 12) {
            return false;
        }
        if (t == 8) {
            std::string * out = key == "general.architecture" ? &h.arch
                              : key == "general.type"         ? &h.type
                              : key == "general.name"         ? &h.name
                                                              : nullptr;
            if (!str(out)) {
                return false;
            }
        } else if (t == 9) {
            uint32_t et;
            uint64_t n;
            if (!u32(et) || et > 12 || et == 9 || !u64(n) || n > (1u << 28)) {
                return false;
            }
            if (et == 8) {
                for (uint64_t k = 0; k < n; k++) {
                    if (!str(nullptr)) {
                        return false;
                    }
                }
            } else if (!skip(n * width[et])) {
                return false;
            }
        } else if (!skip(width[t])) {
            return false;
        }
    }
    for (uint64_t i = 0; i < n_tensors; i++) {
        std::string name;
        uint32_t n_dims, dtype;
        uint64_t offset;
        if (!str(&name) || !u32(n_dims) || n_dims > 8 || !skip(uint64_t(n_dims) * 8) || !u32(dtype) || !u64(offset)) {
            return false;
        }
        h.tensors.push_back(std::move(name));
    }
    return true;
}

static json inspect_gguf(const std::string & path) {
    GgufHeader header;
    if (!read_gguf_header(path, header)) {
        return refused("gguf", "The GGUF header is damaged or uses an unsupported version.");
    }
    const std::string & arch = header.arch;
    const std::string & type = header.type;
    const std::string & name = header.name;

    bool llm_tensors = false, diffusion_tensors = false, vae_tensors = false;
    const size_t n_tensors = header.tensors.size();
    for (const std::string & t : header.tensors) {
        if (t == "token_embd.weight" || starts_with(t, "blk.") || starts_with(t, "enc.blk.")) {
            llm_tensors = true;
        }
        if (starts_with(t, "model.diffusion_model.") || starts_with(t, "double_blocks.") ||
            starts_with(t, "joint_blocks.") || starts_with(t, "input_blocks.") ||
            starts_with(t, "blocks.0.cross_attn") || starts_with(t, "blocks.0.self_attn") ||
            starts_with(t, "unet.") || starts_with(t, "diffusion_model.")) {
            diffusion_tensors = true;
        }
        if (starts_with(t, "first_stage_model.") || starts_with(t, "decoder.conv_in")) {
            vae_tensors = true;
        }
    }

    json j;
    if (type == "adapter") {
        j = component("gguf", "LoRA adapter", "Load the base model and pass --lora with this file.");
    } else if (type == "mmproj" || arch == "clip") {
        j = component("gguf", "multimodal projector (mmproj)",
                      "Point omni at the main model; a projector next to it is picked up automatically.");
    } else if (diffusion_tensors && !llm_tensors) {
        j = verdict("gguf", "diffusion", "model");
    } else if (arch == "t5encoder" || arch == "umt5" || (arch == "t5" && lower(path).find("umt5") != std::string::npos)) {
        j = component("gguf", "text encoder", "Pass it to a video or image model with --t5xxl.");
    } else if (vae_tensors && !llm_tensors) {
        j = component("gguf", "VAE", "Pass it to an image or video model with --vae.");
    } else if (llm_tensors || !arch.empty()) {
        j = verdict("gguf", "llama", "model");
        const std::string mmproj = find_mmproj(path);
        if (!mmproj.empty()) {
            j["mmproj"] = mmproj;
        }
    } else {
        j = refused("gguf", "No architecture and no recognised tensors in this GGUF file.");
    }
    if (!arch.empty()) {
        j["architecture"] = arch;
    }
    if (!name.empty()) {
        j["name"] = name;
    }
    j["tensors"] = n_tensors;
    return j;
}

static json inspect_safetensors(const std::string & header_text) {
    const json header = json::parse(header_text, nullptr, false);
    if (header.is_discarded() || !header.is_object()) {
        return refused("safetensors", "The safetensors header is not valid JSON.");
    }
    bool diffusion = false, lora = false, llm = false, vae_only = true, unet_part = false, text_encoder = false;
    size_t n = 0;
    for (auto it = header.begin(); it != header.end(); ++it) {
        const std::string & t = it.key();
        if (t == "__metadata__") {
            continue;
        }
        n++;
        if (starts_with(t, "model.diffusion_model.") || starts_with(t, "double_blocks.")) diffusion = true;
        if (t.find("lora_") != std::string::npos || t.find(".lora.") != std::string::npos) lora = true;
        if (starts_with(t, "model.layers.") || starts_with(t, "lm_head.") || starts_with(t, "transformer.h.")) llm = true;
        if (starts_with(t, "down_blocks.") || starts_with(t, "transformer_blocks.")) unet_part = true;
        if (starts_with(t, "text_model.") || starts_with(t, "encoder.block.")) text_encoder = true;
        if (!starts_with(t, "encoder.") && !starts_with(t, "decoder.") && !starts_with(t, "quant") &&
            !starts_with(t, "post_quant") && !starts_with(t, "conv")) vae_only = false;
    }
    json j;
    if (lora) {
        j = component("safetensors", "LoRA adapter", "Load the base model and pass --lora with this file.");
    } else if (diffusion) {
        j = verdict("safetensors", "diffusion", "model");
    } else if (llm) {
        j = refused("safetensors", "Language model weights without a GGUF graph.",
                    "Convert the whole Hugging Face folder: omni convert <folder> -o model.gguf");
    } else if (unet_part) {
        j = component("safetensors", "diffusion network", "Point omni at the folder that has model_index.json.");
    } else if (text_encoder) {
        j = component("safetensors", "text encoder", "Pass it to an image or video model.");
    } else if (vae_only && n > 0) {
        j = component("safetensors", "VAE", "Pass it to an image or video model with --vae.");
    } else {
        j = refused("safetensors", "Weights only: safetensors holds no graph, and these tensor names are not recognised.",
                    "If this is a Hugging Face folder, run: omni convert <folder> -o model.gguf");
    }
    j["tensors"] = n;
    return j;
}

static uint32_t le32(const uint8_t * p) {
    return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}
static uint64_t le64(const uint8_t * p) {
    return uint64_t(le32(p)) | uint64_t(le32(p + 4)) << 32;
}
static uint16_t le16(const uint8_t * p) {
    return uint16_t(p[0] | p[1] << 8);
}

static std::vector<uint8_t> read_at(FILE * f, uint64_t offset, size_t n) {
    std::vector<uint8_t> buf(n);
    if (fseeko(f, off_t(offset), SEEK_SET) != 0) {
        return {};
    }
    buf.resize(fread(buf.data(), 1, n, f));
    return buf;
}

// Lists the entries of a zip archive from its central directory.
static std::vector<std::pair<std::string, uint64_t>> zip_entries(FILE * f, uint64_t size) {
    std::vector<std::pair<std::string, uint64_t>> out; // name, local header offset
    const uint64_t tail_size = std::min<uint64_t>(size, 65536 + 22 + 20);
    const auto tail = read_at(f, size - tail_size, size_t(tail_size));
    uint64_t cd_offset = 0, cd_size = 0;
    for (size_t i = tail.size() >= 22 ? tail.size() - 22 : 0; i + 22 <= tail.size(); i--) {
        if (le32(&tail[i]) == 0x06054b50) {
            cd_size   = le32(&tail[i + 12]);
            cd_offset = le32(&tail[i + 16]);
            // zip64 end of central directory, used by torch for large files
            if (i >= 20 && le32(&tail[i - 20]) == 0x07064b50) {
                const auto z = read_at(f, le64(&tail[i - 20 + 8]), 56);
                if (z.size() == 56 && le32(z.data()) == 0x06064b50) {
                    cd_size   = le64(&z[40]);
                    cd_offset = le64(&z[48]);
                }
            }
            break;
        }
        if (i == 0) {
            break;
        }
    }
    if (cd_size == 0 || cd_size > (16u << 20) || cd_offset >= size) {
        return out;
    }
    const auto cd = read_at(f, cd_offset, size_t(cd_size));
    for (size_t p = 0; p + 46 <= cd.size() && le32(&cd[p]) == 0x02014b50 && out.size() < 100000;) {
        const size_t name_len = le16(&cd[p + 28]), extra = le16(&cd[p + 30]), comment = le16(&cd[p + 32]);
        if (p + 46 + name_len > cd.size()) {
            break;
        }
        out.push_back({std::string(reinterpret_cast<const char *>(&cd[p + 46]), name_len), le32(&cd[p + 42])});
        p += 46 + name_len + extra + comment;
    }
    return out;
}

static json inspect_zip(FILE * f, uint64_t size, const std::string & ext) {
    const auto entries = zip_entries(f, size);
    std::string data_pkl;
    uint64_t data_pkl_offset = 0;
    bool torchscript = false, npy = false, keras_config = false, keras_weights = false;
    for (const auto & e : entries) {
        const std::string & n = e.first;
        if (ends_with(n, "data.pkl")) {
            data_pkl        = n;
            data_pkl_offset = e.second;
        }
        if (ends_with(n, "constants.pkl") || n.find("/code/") != std::string::npos) torchscript = true;
        if (ends_with(n, ".npy")) npy = true;
        if (n == "config.json") keras_config = true;
        if (n == "model.weights.h5") keras_weights = true;
    }
    if (torchscript) {
        return refused("torchscript", "TorchScript needs libtorch.", "Export the model to ONNX instead.");
    }
    if (!data_pkl.empty()) {
        // torch stores entries uncompressed, so tensor names can be searched without unpickling.
        const auto local = read_at(f, data_pkl_offset, 30);
        if (local.size() == 30 && le32(local.data()) == 0x04034b50) {
            const auto blob = read_at(f, data_pkl_offset + 30 + le16(&local[26]) + le16(&local[28]), 4u << 20);
            static const char key[] = "model.diffusion_model.";
            if (std::search(blob.begin(), blob.end(), key, key + sizeof(key) - 1) != blob.end()) {
                json j = verdict("torch checkpoint", "diffusion", "model");
                j["note"] = "Tensors are read by stable-diffusion.cpp without executing the pickle.";
                return j;
            }
        }
        return refused("pytorch", "PyTorch weights without a graph; loading them in Python can run code.",
                       "Export the model to ONNX, or use the safetensors release and omni convert.");
    }
    if (keras_config && keras_weights) {
        return refused("keras", "Keras files describe their layers as Python objects.", "Export the model to ONNX.");
    }
    if (npy) {
        return refused("npz", "NumPy arrays, not a model.");
    }
    if (ext == "task") {
        return refused("mediapipe task", "MediaPipe bundles need their own importer.");
    }
    return refused("zip", "A zip archive, not a model.", "Unpack it and point omni at the model file.");
}

// Walks the top level of a protobuf file without reading the payloads.
static bool proto_fields(FILE * f, uint64_t size, std::vector<std::pair<uint32_t, uint32_t>> & fields) {
    uint64_t pos = 0;
    auto varint = [&](uint64_t & v) {
        v = 0;
        for (int shift = 0; shift < 64; shift += 7) {
            const int c = fgetc(f);
            if (c == EOF) return false;
            pos++;
            v |= uint64_t(c & 0x7f) << shift;
            if (!(c & 0x80)) return true;
        }
        return false;
    };
    if (fseeko(f, 0, SEEK_SET) != 0) return false;
    while (pos < size && fields.size() < 4096) {
        uint64_t tag, v;
        if (!varint(tag)) return false;
        const uint32_t field = uint32_t(tag >> 3), wire = uint32_t(tag & 7);
        if (field == 0 || field > 100000) return false;
        fields.push_back({field, wire});
        if (wire == 0) {
            if (!varint(v)) return false;
        } else if (wire == 2) {
            if (!varint(v) || v > size - pos) return false;
            pos += v;
            if (fseeko(f, off_t(pos), SEEK_SET) != 0) return false;
        } else if (wire == 5 || wire == 1) {
            const uint64_t n = wire == 5 ? 4 : 8;
            if (n > size - pos) return false;
            pos += n;
            if (fseeko(f, off_t(pos), SEEK_SET) != 0) return false;
        } else {
            return false;
        }
    }
    return pos == size && !fields.empty();
}

static bool inspect_protobuf(FILE * f, uint64_t size, const std::string & ext, json & out) {
    std::vector<std::pair<uint32_t, uint32_t>> fields;
    if (!proto_fields(f, size, fields)) {
        return false;
    }
    std::set<uint32_t> seen;
    bool onnx_shape = true, graphdef = true;
    for (const auto & fw : fields) {
        const uint32_t n = fw.first, w = fw.second;
        seen.insert(n);
        const bool varint_field = n == 1 || n == 5;
        const bool len_field = n == 2 || n == 3 || n == 4 || n == 6 || n == 7 || n == 8 || n == 14 || n == 20 || n == 25;
        if (!(varint_field && w == 0) && !(len_field && w == 2)) onnx_shape = false;
        if (!((n == 1 && w == 2) || (n == 2 && w == 2) || n == 3 || n == 4)) graphdef = false;
    }
    if (onnx_shape && seen.count(7) && seen.count(8)) {
        out = verdict("onnx", "onnx", "model");
        return true;
    }
    if (ext == "pb" && (graphdef || (seen.count(1) && seen.count(2)))) {
        out = refused("tensorflow", "TensorFlow graphs need TensorFlow.", "Convert to ONNX with tf2onnx.");
        return true;
    }
    if (ext == "mlmodel" && seen.count(1)) {
        out = coreml();
        return true;
    }
    return false;
}

static json inspect_directory(const std::string & path) {
    const auto names = list_dir(path);
    auto has = [&](const std::string & n) { return std::find(names.begin(), names.end(), n) != names.end(); };
    if (has("model_index.json")) {
        return verdict("diffusers folder", "diffusion", "model");
    }
    if (has("saved_model.pb")) {
        return refused("tensorflow", "TensorFlow SavedModel needs TensorFlow.", "Convert to ONNX with tf2onnx.");
    }
    if (has("Manifest.json") && has("Data")) {
        return coreml();
    }
    if (has("coremldata.bin")) {
        return coreml(); // compiled, .mlmodelc
    }
    bool st = false;
    std::vector<std::string> ggufs, onnx;
    for (const auto & n : names) {
        const std::string l = lower(n);
        if (ends_with(l, ".safetensors")) st = true;
        if (ends_with(l, ".gguf") && l.find("mmproj") == std::string::npos) ggufs.push_back(n);
        if (ends_with(l, ".onnx")) onnx.push_back(n);
    }
    if (has("config.json") && st) {
        // Llama and Qwen folders (MLX quantized or plain) run on MLX when this build has it.
        std::ifstream in(path + "/config.json");
        const json    cfg  = json::parse(in, nullptr, false);
        const std::string type = cfg.is_object() ? cfg.value("model_type", std::string()) : "";
        if (!mlx_version().empty() && has("tokenizer.json") && (type == "llama" || type == "qwen2" || type == "qwen3")) {
            json j          = verdict(cfg.contains("quantization") ? "mlx folder" : "hugging face folder", "llama", "model");
            j["mlx_folder"] = true;
            j["architecture"] = type;
            return j;
        }
        return refused("hugging face folder", "Weights in Hugging Face layout.",
                       "Convert first: omni convert " + path + " -o model.gguf");
    }
    std::vector<std::string> models = ggufs;
    models.insert(models.end(), onnx.begin(), onnx.end());
    return refused("folder", models.empty() ? "No model found in this folder." : "This is a folder, not a model file.",
                   models.empty() ? "" : "Point omni at one file, for example " + path + "/" + models.front());
}

json inspect(const std::string & path) {
    struct stat st;
    if (path.empty() || stat(path.c_str(), &st) != 0) {
        fail(OMNI_ERR_IO, "cannot open " + (path.empty() ? std::string("(no path)") : path));
    }
    if (S_ISDIR(st.st_mode)) {
        json j = inspect_directory(path);
        j["path"] = path;
        return j;
    }
    if (!S_ISREG(st.st_mode)) {
        fail(OMNI_ERR_IO, path + " is not a regular file");
    }
    const uint64_t size = uint64_t(st.st_size);
    const std::string lname = lower(base_name(path));
    const size_t dot = lname.find_last_of('.');
    const std::string ext = dot == std::string::npos ? "" : lname.substr(dot + 1);

    std::unique_ptr<FILE, int (*)(FILE *)> f(fopen(path.c_str(), "rb"), fclose);
    if (!f) {
        fail(OMNI_ERR_IO, "cannot open " + path);
    }
    uint8_t head[64] = {0};
    const size_t n = fread(head, 1, sizeof(head), f.get());
    auto magic = [&](const char * m, size_t len, size_t at = 0) { return n >= at + len && memcmp(head + at, m, len) == 0; };

    json j;
    if (magic("GGUF", 4)) {
        j = inspect_gguf(path);
    } else if (n >= 12 && (le32(head) == 0x67676d6c || le32(head) == 0x67676d66 || le32(head) == 0x67676a74)) {
        // Whisper's header: magic, n_vocab, n_audio_ctx (always 1500).
        if (le32(head) == 0x67676d6c && le32(head + 8) == 1500) {
            j = verdict("whisper ggml", "whisper", "model");
        } else {
            j = refused("ggml (legacy)", "The old ggml format that GGUF replaced.",
                        "Convert with third_party/llama.cpp/convert_llama_ggml_to_gguf.py, or download a GGUF.");
        }
    } else if (magic("TFL3", 4, 4)) {
        j = refused("tflite", "TensorFlow Lite needs its own importer, which omni does not have yet.",
                    "Use an ONNX export of the model.");
    } else if (magic("ET12", 4, 4) || magic("ET13", 4, 4)) {
        j = refused("executorch", "ExecuTorch programs need the ExecuTorch runtime.", "Use an ONNX export.");
    } else if (magic("\x89HDF\r\n\x1a\n", 8)) {
        j = refused("hdf5", "Keras HDF5 files describe their layers for Python.", "Export the model to ONNX.");
    } else if (magic("\x93NUMPY", 6)) {
        j = refused("npy", "A NumPy array, not a model.");
    } else if (magic("PK\x03\x04", 4)) {
        j = inspect_zip(f.get(), size, ext);
    } else if (n >= 2 && head[0] == 0x80 && head[1] >= 2 && head[1] <= 5) {
        j = refused("pickle", "A Python pickle: loading it can run arbitrary code, and it holds no graph.",
                    "Export the model to ONNX or safetensors with the library that made it.");
    } else if (magic("LITERTLM", 8)) {
        j = refused("litert-lm", "LiteRT-LM bundles need the LiteRT runtime.", "Use a GGUF of the same model.");
    } else if (magic("RKNN", 4)) {
        j = refused("rknn", "Compiled for Rockchip NPUs only.");
    } else if (magic("ftrt", 4) || magic("ptrt", 4)) {
        j = refused("tensorrt", "TensorRT engines are tied to one NVIDIA GPU and TensorRT version.", "Use the ONNX file it was built from.");
    } else if (magic("7767517", 7)) {
        j = refused("ncnn", "ncnn models need the ncnn runtime.", "Use the ONNX file it was converted from.");
    } else if (n >= 9 && le64(head) >= 2 && le64(head) <= (100u << 20) && le64(head) <= size - 8 && head[8] == '{') {
        const auto header = read_at(f.get(), 8, size_t(le64(head)));
        j = inspect_safetensors(std::string(header.begin(), header.end()));
    } else if (inspect_protobuf(f.get(), size, ext, j)) {
        // filled in
    } else if (ext == "hef") {
        j = refused("hef", "Compiled for Hailo accelerators only.");
    } else if (ext == "mnn") {
        j = refused("mnn", "MNN models need the MNN runtime.", "Use the ONNX file it was converted from.");
    } else if (ext == "dlc") {
        j = refused("dlc", "Compiled for Qualcomm SNPE only.");
    } else if (ext == "pdmodel" || ext == "pdiparams") {
        j = refused("paddle", "PaddlePaddle models need Paddle.", "Convert to ONNX with paddle2onnx.");
    } else if (ext == "pkl" || ext == "joblib" || ext == "pt" || ext == "pth") {
        j = refused("pickle", "Pickled Python objects: loading them can run code.", "Export to ONNX (skl2onnx, torch.onnx).");
    } else {
        j = refused("unknown", "Not a model format omni recognises.");
    }
    j["path"]       = path;
    j["size_bytes"] = size;
    return j;
}

} // namespace omni
