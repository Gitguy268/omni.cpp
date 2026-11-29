// Image and audio decoding and encoding.
// SPDX-License-Identifier: MIT
#pragma once

#include "internal.h"

namespace omni {
namespace media {

enum class Type { unknown, image, audio };

Type sniff(const uint8_t * data, size_t size);
Type type_of(const Value & v); // FILE, IMAGE and AUDIO values

// FILE or IMAGE value to 8-bit RGB.
Value to_rgb(const Value & v);
// FILE or AUDIO value to float PCM. channels = 0 keeps the source count, rate = 0 the source rate.
Value to_pcm(const Value & v, int channels, int rate);

Value make_image(const uint8_t * rgb, int width, int height, const std::string & name = "image");
Value make_audio(const float * pcm, size_t n_frames, int channels, int rate, const std::string & name = "audio");

std::vector<uint8_t> encode_png(const Value & image);
std::vector<uint8_t> encode_wav(const Value & audio);           // 16-bit PCM
std::vector<uint8_t> encode_avi(const Value & video);           // motion JPEG, plays in common players

std::vector<uint8_t> read_file(const std::string & path, size_t max_size = SIZE_MAX);
void                 write_file(const std::string & path, const std::vector<uint8_t> & data);

} // namespace media
} // namespace omni
