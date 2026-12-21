#pragma once

#include "qwedit/types.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace qwedit::core {

// Encodes RGB or RGBA ImageData into PNG bytes in memory.
std::vector<std::uint8_t> encode_png_bytes(const ImageData& img);

// Atomically writes a PNG file (writes beside target, then renames).
void write_png_atomic(const std::filesystem::path& path, const ImageData& img);

// Decodes a PNG or JPEG image from disk into RGB (or RGBA if keep_alpha is true).
ImageData read_image_file(const std::filesystem::path& path, bool keep_alpha = false);

// Decodes PNG or JPEG from memory bytes.
ImageData read_image_bytes(const std::uint8_t* data, std::size_t size, bool keep_alpha = false);

// Base64 helpers for OpenAI Images API.
std::string base64_encode(const std::uint8_t* data, std::size_t size);
std::vector<std::uint8_t> base64_decode(const std::string& s);

}  // namespace qwedit::core
