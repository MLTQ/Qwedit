#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwedit::core {

enum class DType : std::uint8_t {
  FP32 = 0,
  FP16 = 1,
  INT4_G64 = 2,  // Packed signed nibbles (q+8 in [0..15]), 2/byte + FP16 scale per 64 elements
  INT6_G64 = 3,  // Packed signed 6-bit (q+32 in [0..63]), 4/3 bytes + FP16 scale per 64 elements
};

const char* dtype_name(DType dt) noexcept;
DType parse_dtype(const std::string& s);

struct QPackTensorInfo {
  std::string name;
  DType dtype = DType::FP32;
  std::vector<std::int64_t> shape;
  std::uint64_t data_offset = 0;
  std::uint64_t data_bytes = 0;
  std::uint64_t scale_offset = 0;
  std::uint64_t scale_bytes = 0;

  [[nodiscard]] std::int64_t numel() const noexcept {
    if (shape.empty()) return 0;
    std::int64_t n = 1;
    for (auto d : shape) n *= d;
    return n;
  }
};

// Zero-copy mmap reader for QWPK v1 files.
class QPackFile {
 public:
  QPackFile() = default;
  explicit QPackFile(const std::filesystem::path& path) { open(path); }
  ~QPackFile() { close(); }

  QPackFile(const QPackFile&) = delete;
  QPackFile& operator=(const QPackFile&) = delete;

  QPackFile(QPackFile&& other) noexcept;
  QPackFile& operator=(QPackFile&& other) noexcept;

  void open(const std::filesystem::path& path);
  void close() noexcept;

  [[nodiscard]] bool is_open() const noexcept { return mapped_ != nullptr; }
  [[nodiscard]] std::size_t file_bytes() const noexcept { return file_size_; }
  [[nodiscard]] bool has(const std::string& name) const noexcept {
    return tensors_.find(name) != tensors_.end();
  }
  [[nodiscard]] const QPackTensorInfo& info(const std::string& name) const;
  [[nodiscard]] const std::unordered_map<std::string, QPackTensorInfo>& tensors() const noexcept {
    return tensors_;
  }

  [[nodiscard]] const std::uint8_t* data_ptr(const QPackTensorInfo& t) const noexcept {
    return mapped_ + t.data_offset;
  }
  [[nodiscard]] const std::uint8_t* scale_ptr(const QPackTensorInfo& t) const noexcept {
    return t.scale_bytes ? (mapped_ + t.scale_offset) : nullptr;
  }

 private:
  int fd_ = -1;
  const std::uint8_t* mapped_ = nullptr;
  std::size_t file_size_ = 0;
  std::unordered_map<std::string, QPackTensorInfo> tensors_;
};

}  // namespace qwedit::core
