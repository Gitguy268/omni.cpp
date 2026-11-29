// Image and audio decoding and encoding. The decoder libraries are compiled privately here
// (static), so they cannot clash with the copies inside the engines.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#define STBI_MAX_DIMENSIONS 16384
#include "stb_image.h"

#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#define MINIAUDIO_IMPLEMENTATION
#define MA_NO_DEVICE_IO
#define MA_NO_RESOURCE_MANAGER
#define MA_NO_NODE_GRAPH
#define MA_NO_ENGINE
#define MA_NO_GENERATION
#define MA_NO_ENCODING
#define MA_API static
#define ma_atomic_global_lock omni_ma_atomic_global_lock // libmtmd exports its own copy
#include "miniaudio.h"

#include "media.h"

namespace omni {
namespace media {

Type sniff(const uint8_t * d, size_t n) {
    auto starts = [&](const char * magic, size_t len, size_t at = 0) {
        return n >= at + len && memcmp(d + at, magic, len) == 0;
    };
    if (starts("\x89PNG", 4) || starts("\xff\xd8\xff", 3) || starts("GIF8", 4) || starts("BM", 2)) {
        return Type::image;
    }
    if ((starts("RIFF", 4) && starts("WAVE", 4, 8)) || starts("fLaC", 4) || starts("ID3", 3) ||
        (n >= 2 && d[0] == 0xff && (d[1] & 0xe0) == 0xe0)) {
        return Type::audio;
    }
    return Type::unknown;
}

Type type_of(const Value & v) {
    if (v.kind == OMNI_IMAGE) {
        return Type::image;
    }
    if (v.kind == OMNI_AUDIO) {
        return Type::audio;
    }
    if (v.kind == OMNI_FILE) {
        return sniff(v.data.data(), v.data.size());
    }
    return Type::unknown;
}

Value make_image(const uint8_t * rgb, int width, int height, const std::string & name) {
    Value v;
    v.kind     = OMNI_IMAGE;
    v.name     = name;
    v.width    = width;
    v.height   = height;
    v.channels = 3;
    v.data.assign(rgb, rgb + size_t(width) * height * 3);
    return v;
}

Value make_audio(const float * pcm, size_t n_frames, int channels, int rate, const std::string & name) {
    Value v;
    v.kind        = OMNI_AUDIO;
    v.name        = name;
    v.channels    = channels;
    v.sample_rate = rate;
    const uint8_t * p = reinterpret_cast<const uint8_t *>(pcm);
    v.data.assign(p, p + n_frames * channels * sizeof(float));
    return v;
}

Value to_rgb(const Value & v) {
    if (v.kind == OMNI_IMAGE) {
        if (v.width <= 0 || v.height <= 0 || v.data.size() != size_t(v.width) * v.height * 3) {
            fail(OMNI_ERR_ARGUMENT, "raw images must be width * height * 3 bytes of RGB");
        }
        return v;
    }
    if (v.data.size() > size_t(INT32_MAX)) {
        fail(OMNI_ERR_ARGUMENT, "image file is too large");
    }
    int w = 0, h = 0, c = 0;
    unsigned char * px = stbi_load_from_memory(v.data.data(), int(v.data.size()), &w, &h, &c, 3);
    if (!px) {
        fail(OMNI_ERR_ARGUMENT, std::string("cannot decode image: ") + stbi_failure_reason());
    }
    Value out = make_image(px, w, h, v.name);
    stbi_image_free(px);
    return out;
}

Value to_pcm(const Value & v, int channels, int rate) {
    if (v.kind == OMNI_AUDIO) {
        if (v.channels <= 0 || v.sample_rate <= 0 || v.data.size() % (sizeof(float) * v.channels) != 0) {
            fail(OMNI_ERR_ARGUMENT, "raw audio needs channels, sample_rate and whole float frames");
        }
        const int out_channels = channels > 0 ? channels : v.channels;
        const int out_rate     = rate > 0 ? rate : v.sample_rate;
        if (out_channels == v.channels && out_rate == v.sample_rate) {
            return v;
        }
        const ma_uint64 in_frames = v.data.size() / (sizeof(float) * v.channels);
        const ma_uint64 cap       = in_frames * out_rate / v.sample_rate + 64;
        std::vector<float> buf(cap * out_channels);
        const ma_uint64 got = ma_convert_frames(buf.data(), cap, ma_format_f32, out_channels, out_rate,
                                                v.data.data(), in_frames, ma_format_f32, v.channels, v.sample_rate);
        return make_audio(buf.data(), got, out_channels, out_rate, v.name);
    }
    ma_decoder_config cfg = ma_decoder_config_init(ma_format_f32, channels > 0 ? channels : 0, rate > 0 ? rate : 0);
    ma_decoder dec;
    if (ma_decoder_init_memory(v.data.data(), v.data.size(), &cfg, &dec) != MA_SUCCESS) {
        fail(OMNI_ERR_ARGUMENT, "cannot decode audio (WAV, MP3 and FLAC are supported)");
    }
    const int out_channels = int(dec.outputChannels);
    const int out_rate     = int(dec.outputSampleRate);
    std::vector<float> all, chunk(4096 * size_t(out_channels));
    for (;;) {
        ma_uint64 got = 0;
        const ma_result rc = ma_decoder_read_pcm_frames(&dec, chunk.data(), 4096, &got);
        all.insert(all.end(), chunk.begin(), chunk.begin() + got * out_channels);
        if (rc != MA_SUCCESS || got == 0) {
            break;
        }
        if (all.size() > size_t(48000) * 60 * 60 * 2) {
            ma_decoder_uninit(&dec);
            fail(OMNI_ERR_ARGUMENT, "audio is longer than one hour");
        }
    }
    ma_decoder_uninit(&dec);
    return make_audio(all.data(), all.size() / out_channels, out_channels, out_rate, v.name);
}

static void append_bytes(void * context, void * data, int size) {
    auto * out = static_cast<std::vector<uint8_t> *>(context);
    const uint8_t * p = static_cast<const uint8_t *>(data);
    out->insert(out->end(), p, p + size);
}

std::vector<uint8_t> encode_png(const Value & image) {
    std::vector<uint8_t> out;
    if (image.width <= 0 || image.height <= 0 || image.data.size() < size_t(image.width) * image.height * 3 ||
        !stbi_write_png_to_func(append_bytes, &out, image.width, image.height, 3, image.data.data(), image.width * 3)) {
        fail(OMNI_ERR_RUN, "cannot encode PNG");
    }
    return out;
}

static void put_u16(std::vector<uint8_t> & out, uint32_t v) {
    out.push_back(v & 255);
    out.push_back((v >> 8) & 255);
}
static void put_u32(std::vector<uint8_t> & out, uint32_t v) {
    put_u16(out, v & 0xffff);
    put_u16(out, v >> 16);
}
static void put_tag(std::vector<uint8_t> & out, const char * tag) {
    out.insert(out.end(), tag, tag + 4);
}
static void set_u32(std::vector<uint8_t> & out, size_t at, uint32_t v) {
    for (int i = 0; i < 4; i++) {
        out[at + i] = (v >> (8 * i)) & 255;
    }
}

std::vector<uint8_t> encode_wav(const Value & audio) {
    const int    channels = std::max(audio.channels, 1);
    const size_t n        = audio.data.size() / sizeof(float);
    std::vector<uint8_t> out;
    out.reserve(44 + n * 2);
    put_tag(out, "RIFF");
    put_u32(out, uint32_t(36 + n * 2));
    put_tag(out, "WAVE");
    put_tag(out, "fmt ");
    put_u32(out, 16);
    put_u16(out, 1); // PCM
    put_u16(out, channels);
    put_u32(out, audio.sample_rate);
    put_u32(out, audio.sample_rate * channels * 2);
    put_u16(out, channels * 2);
    put_u16(out, 16);
    put_tag(out, "data");
    put_u32(out, uint32_t(n * 2));
    for (size_t i = 0; i < n; i++) {
        float f;
        memcpy(&f, audio.data.data() + i * sizeof(float), sizeof(float));
        if (!std::isfinite(f)) {
            f = 0;
        }
        put_u16(out, uint16_t(int16_t(std::lround(std::max(-1.0f, std::min(1.0f, f)) * 32767.0f))));
    }
    return out;
}

std::vector<uint8_t> encode_avi(const Value & video) {
    const int w = video.width, h = video.height, frames = video.frames;
    const size_t frame_bytes = size_t(w) * h * 3;
    if (w <= 0 || h <= 0 || frames <= 0 || video.data.size() < frame_bytes * frames) {
        fail(OMNI_ERR_RUN, "cannot encode video");
    }
    const int fps = std::max(1, int(std::lround(video.fps > 0 ? video.fps : 16)));

    std::vector<std::vector<uint8_t>> jpegs(frames);
    size_t largest = 0;
    for (int i = 0; i < frames; i++) {
        stbi_write_jpg_to_func(append_bytes, &jpegs[i], w, h, 3, video.data.data() + frame_bytes * i, 90);
        if (jpegs[i].empty()) {
            fail(OMNI_ERR_RUN, "cannot encode a video frame");
        }
        largest = std::max(largest, jpegs[i].size());
    }

    std::vector<uint8_t> out;
    put_tag(out, "RIFF");
    put_u32(out, 0);
    put_tag(out, "AVI ");

    put_tag(out, "LIST");
    put_u32(out, 4 + 64 + 12 + 64 + 48);
    put_tag(out, "hdrl");
    put_tag(out, "avih");
    put_u32(out, 56);
    const uint32_t avih[14] = {uint32_t(1000000 / fps), uint32_t(largest * fps), 0, 0x10, uint32_t(frames), 0, 1,
                               uint32_t(largest), uint32_t(w), uint32_t(h), 0, 0, 0, 0};
    for (uint32_t v : avih) put_u32(out, v);

    put_tag(out, "LIST");
    put_u32(out, 4 + 64 + 48);
    put_tag(out, "strl");
    put_tag(out, "strh");
    put_u32(out, 56);
    put_tag(out, "vids");
    put_tag(out, "MJPG");
    const uint32_t strh[10] = {0, 0, 0, 1, uint32_t(fps), 0, uint32_t(frames), uint32_t(largest), 0xffffffffu, 0};
    for (uint32_t v : strh) put_u32(out, v);
    put_u16(out, 0);
    put_u16(out, 0);
    put_u16(out, w);
    put_u16(out, h);
    put_tag(out, "strf");
    put_u32(out, 40);
    put_u32(out, 40);
    put_u32(out, w);
    put_u32(out, h);
    put_u16(out, 1);
    put_u16(out, 24);
    put_tag(out, "MJPG");
    put_u32(out, uint32_t(frame_bytes));
    for (int i = 0; i < 4; i++) put_u32(out, 0);

    put_tag(out, "LIST");
    const size_t movi_size_at = out.size();
    put_u32(out, 0);
    const size_t movi_at = out.size();
    put_tag(out, "movi");
    std::vector<std::pair<uint32_t, uint32_t>> index;
    for (const auto & jpg : jpegs) {
        index.push_back({uint32_t(out.size() - movi_at), uint32_t(jpg.size())});
        put_tag(out, "00dc");
        put_u32(out, uint32_t(jpg.size()));
        out.insert(out.end(), jpg.begin(), jpg.end());
        if (jpg.size() & 1) out.push_back(0);
    }
    set_u32(out, movi_size_at, uint32_t(out.size() - movi_at));
    put_tag(out, "idx1");
    put_u32(out, uint32_t(index.size() * 16));
    for (const auto & e : index) {
        put_tag(out, "00dc");
        put_u32(out, 0x10);
        put_u32(out, e.first);
        put_u32(out, e.second);
    }
    set_u32(out, 4, uint32_t(out.size() - 8));
    return out;
}

std::vector<uint8_t> read_file(const std::string & path, size_t max_size) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        fail(OMNI_ERR_IO, "cannot open " + path);
    }
    std::vector<uint8_t> out;
    uint8_t buf[65536];
    size_t got;
    while ((got = fread(buf, 1, sizeof(buf), f)) > 0) {
        if (out.size() + got > max_size) {
            fclose(f);
            fail(OMNI_ERR_IO, path + " is too large");
        }
        out.insert(out.end(), buf, buf + got);
    }
    const bool bad = ferror(f) != 0;
    fclose(f);
    if (bad) {
        fail(OMNI_ERR_IO, "cannot read " + path);
    }
    return out;
}

void write_file(const std::string & path, const std::vector<uint8_t> & data) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) {
        fail(OMNI_ERR_IO, "cannot write " + path);
    }
    const bool ok = data.empty() || fwrite(data.data(), 1, data.size(), f) == data.size();
    if (fclose(f) != 0 || !ok) {
        fail(OMNI_ERR_IO, "cannot write " + path);
    }
}

} // namespace media
} // namespace omni
