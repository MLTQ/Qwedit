#include "core/png_io.h"

#include <jpeglib.h>
#include <png.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace qwedit::core {
namespace {

void png_write_vec_cb(png_structp png_ptr, png_bytep data, png_size_t length) {
  auto* out = static_cast<std::vector<std::uint8_t>*>(png_get_io_ptr(png_ptr));
  out->insert(out->end(), data, data + length);
}

void png_flush_noop(png_structp) {}

struct PngMemReader {
  const std::uint8_t* data;
  std::size_t size;
  std::size_t pos;
};

void png_read_mem_cb(png_structp png_ptr, png_bytep out, png_size_t length) {
  auto* r = static_cast<PngMemReader*>(png_get_io_ptr(png_ptr));
  if (r->pos + length > r->size) {
    png_error(png_ptr, "unexpected EOF in PNG memory buffer");
  }
  std::memcpy(out, r->data + r->pos, length);
  r->pos += length;
}

}  // namespace

std::vector<std::uint8_t> encode_png_bytes(const ImageData& img) {
  if (img.empty() || (img.channels != 3 && img.channels != 4)) {
    throw std::runtime_error("encode_png_bytes: invalid image dimensions/channels");
  }
  png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
  if (!png) throw std::runtime_error("png_create_write_struct failed");
  png_infop info = png_create_info_struct(png);
  if (!info) {
    png_destroy_write_struct(&png, nullptr);
    throw std::runtime_error("png_create_info_struct failed");
  }

  std::vector<std::uint8_t> out;
  out.reserve(static_cast<std::size_t>(img.width) * img.height * img.channels / 2);

  if (setjmp(png_jmpbuf(png))) {
    png_destroy_write_struct(&png, &info);
    throw std::runtime_error("libpng write error");
  }

  png_set_write_fn(png, &out, png_write_vec_cb, png_flush_noop);
  const int color_type = (img.channels == 4) ? PNG_COLOR_TYPE_RGBA : PNG_COLOR_TYPE_RGB;
  png_set_IHDR(png, info, static_cast<png_uint_32>(img.width), static_cast<png_uint_32>(img.height),
               8, color_type, PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT,
               PNG_FILTER_TYPE_DEFAULT);
  png_set_compression_level(png, 3);
  png_write_info(png, info);

  std::vector<png_bytep> rows(static_cast<std::size_t>(img.height));
  const std::size_t stride = static_cast<std::size_t>(img.width) * img.channels;
  for (std::int32_t y = 0; y < img.height; ++y) {
    rows[static_cast<std::size_t>(y)] =
        const_cast<png_bytep>(img.pixels.data() + static_cast<std::size_t>(y) * stride);
  }
  png_write_image(png, rows.data());
  png_write_end(png, nullptr);
  png_destroy_write_struct(&png, &info);
  return out;
}

void write_png_atomic(const std::filesystem::path& path, const ImageData& img) {
  auto bytes = encode_png_bytes(img);
  if (path.has_parent_path()) {
    std::filesystem::create_directories(path.parent_path());
  }
  auto tmp = path;
  tmp += ".tmp";
  {
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("Cannot open for writing: " + tmp.string());
    ofs.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    ofs.flush();
    if (!ofs) throw std::runtime_error("Failed writing PNG bytes to " + tmp.string());
  }
  std::filesystem::rename(tmp, path);
}

ImageData read_image_bytes(const std::uint8_t* data, std::size_t size, bool keep_alpha) {
  if (!data || size < 8) throw std::runtime_error("read_image_bytes: empty or too short");

  // Check PNG signature
  if (png_sig_cmp(data, 0, 8) == 0) {
    png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png) throw std::runtime_error("png_create_read_struct failed");
    png_infop info = png_create_info_struct(png);
    if (!info) {
      png_destroy_read_struct(&png, nullptr, nullptr);
      throw std::runtime_error("png_create_info_struct failed");
    }
    PngMemReader reader{data, size, 0};
    if (setjmp(png_jmpbuf(png))) {
      png_destroy_read_struct(&png, &info, nullptr);
      throw std::runtime_error("libpng read error");
    }
    png_set_read_fn(png, &reader, png_read_mem_cb);
    png_read_info(png, info);

    const png_uint_32 w = png_get_image_width(png, info);
    const png_uint_32 h = png_get_image_height(png, info);
    const png_byte color = png_get_color_type(png, info);
    const png_byte bit_depth = png_get_bit_depth(png, info);

    if (bit_depth == 16) png_set_strip_16(png);
    if (color == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png);
    if (color == PNG_COLOR_TYPE_GRAY && bit_depth < 8) png_set_expand_gray_1_2_4_to_8(png);
    if (color == PNG_COLOR_TYPE_GRAY || color == PNG_COLOR_TYPE_GRAY_ALPHA)
      png_set_gray_to_rgb(png);
    if (png_get_valid(png, info, PNG_INFO_tRNS)) png_set_tRNS_to_alpha(png);

    if (keep_alpha) {
      if (color == PNG_COLOR_TYPE_RGB || color == PNG_COLOR_TYPE_GRAY ||
          color == PNG_COLOR_TYPE_PALETTE) {
        png_set_filler(png, 0xFF, PNG_FILLER_AFTER);
      }
    } else {
      png_set_strip_alpha(png);
    }
    png_read_update_info(png, info);

    ImageData img;
    img.width = static_cast<std::int32_t>(w);
    img.height = static_cast<std::int32_t>(h);
    img.channels = keep_alpha ? 4 : 3;
    img.pixels.resize(static_cast<std::size_t>(w) * h * img.channels);
    std::vector<png_bytep> rows(h);
    const std::size_t stride = static_cast<std::size_t>(w) * img.channels;
    for (png_uint_32 y = 0; y < h; ++y) {
      rows[y] = img.pixels.data() + static_cast<std::size_t>(y) * stride;
    }
    png_read_image(png, rows.data());
    png_destroy_read_struct(&png, &info, nullptr);
    return img;
  }

  // Fallback: JPEG
  if (data[0] == 0xFF && data[1] == 0xD8) {
    jpeg_decompress_struct cinfo{};
    jpeg_error_mgr jerr{};
    cinfo.err = jpeg_std_error(&jerr);
    jpeg_create_decompress(&cinfo);
    jpeg_mem_src(&cinfo, data, static_cast<unsigned long>(size));
    if (jpeg_read_header(&cinfo, TRUE) != JPEG_HEADER_OK) {
      jpeg_destroy_decompress(&cinfo);
      throw std::runtime_error("libjpeg: invalid JPEG header");
    }
    cinfo.out_color_space = JCS_RGB;
    jpeg_start_decompress(&cinfo);

    ImageData img;
    img.width = static_cast<std::int32_t>(cinfo.output_width);
    img.height = static_cast<std::int32_t>(cinfo.output_height);
    img.channels = keep_alpha ? 4 : 3;
    img.pixels.resize(static_cast<std::size_t>(img.width) * img.height * img.channels);

    std::vector<std::uint8_t> row(static_cast<std::size_t>(img.width) * 3);
    while (cinfo.output_scanline < cinfo.output_height) {
      const auto y = cinfo.output_scanline;
      JSAMPROW rp = row.data();
      jpeg_read_scanlines(&cinfo, &rp, 1);
      auto* dst = img.pixels.data() + static_cast<std::size_t>(y) * img.width * img.channels;
      if (img.channels == 3) {
        std::memcpy(dst, row.data(), row.size());
      } else {
        for (std::int32_t x = 0; x < img.width; ++x) {
          dst[4 * x + 0] = row[3 * x + 0];
          dst[4 * x + 1] = row[3 * x + 1];
          dst[4 * x + 2] = row[3 * x + 2];
          dst[4 * x + 3] = 255;
        }
      }
    }
    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);
    return img;
  }

  throw std::runtime_error("read_image_bytes: unsupported format (expected PNG or JPEG)");
}

ImageData read_image_file(const std::filesystem::path& path, bool keep_alpha) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) throw std::runtime_error("Cannot open image file: " + path.string());
  const auto sz = ifs.tellg();
  if (sz <= 0) throw std::runtime_error("Empty image file: " + path.string());
  ifs.seekg(0);
  std::vector<std::uint8_t> buf(static_cast<std::size_t>(sz));
  ifs.read(reinterpret_cast<char*>(buf.data()), sz);
  return read_image_bytes(buf.data(), buf.size(), keep_alpha);
}

std::string base64_encode(const std::uint8_t* data, std::size_t size) {
  static constexpr char kTab[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((size + 2) / 3) * 4);
  for (std::size_t i = 0; i < size; i += 3) {
    const std::uint32_t a = data[i];
    const std::uint32_t b = (i + 1 < size) ? data[i + 1] : 0;
    const std::uint32_t c = (i + 2 < size) ? data[i + 2] : 0;
    const std::uint32_t triple = (a << 16) | (b << 8) | c;
    out.push_back(kTab[(triple >> 18) & 0x3F]);
    out.push_back(kTab[(triple >> 12) & 0x3F]);
    out.push_back((i + 1 < size) ? kTab[(triple >> 6) & 0x3F] : '=');
    out.push_back((i + 2 < size) ? kTab[triple & 0x3F] : '=');
  }
  return out;
}

std::vector<std::uint8_t> base64_decode(const std::string& s) {
  static constexpr std::int8_t kDec[256] = {
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
      -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
      -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  };
  std::vector<std::uint8_t> out;
  out.reserve((s.size() * 3) / 4);
  int val = 0, valb = -8;
  for (unsigned char c : s) {
    if (c == '=') break;
    const int d = kDec[c];
    if (d < 0) continue;
    val = (val << 6) + d;
    valb += 6;
    if (valb >= 0) {
      out.push_back(static_cast<std::uint8_t>((val >> valb) & 0xFF));
      valb -= 8;
    }
  }
  return out;
}

}  // namespace qwedit::core
