#include "core/qpack.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace qwedit::core {

const char* dtype_name(DType dt) noexcept {
  switch (dt) {
    case DType::FP32: return "fp32";
    case DType::FP16: return "fp16";
    case DType::INT4_G64: return "int4_g64";
    case DType::INT6_G64: return "int6_g64";
  }
  return "unknown";
}

DType parse_dtype(const std::string& s) {
  if (s == "fp32") return DType::FP32;
  if (s == "fp16") return DType::FP16;
  if (s == "int4_g64") return DType::INT4_G64;
  if (s == "int6_g64") return DType::INT6_G64;
  throw std::runtime_error("Unknown QPack dtype: " + s);
}

QPackFile::QPackFile(QPackFile&& other) noexcept
    : fd_(other.fd_),
      mapped_(other.mapped_),
      file_size_(other.file_size_),
      tensors_(std::move(other.tensors_)) {
  other.fd_ = -1;
  other.mapped_ = nullptr;
  other.file_size_ = 0;
}

QPackFile& QPackFile::operator=(QPackFile&& other) noexcept {
  if (this != &other) {
    close();
    fd_ = other.fd_;
    mapped_ = other.mapped_;
    file_size_ = other.file_size_;
    tensors_ = std::move(other.tensors_);
    other.fd_ = -1;
    other.mapped_ = nullptr;
    other.file_size_ = 0;
  }
  return *this;
}

void QPackFile::open(const std::filesystem::path& path) {
  close();
  fd_ = ::open(path.c_str(), O_RDONLY);
  if (fd_ < 0) {
    throw std::runtime_error("QPackFile: cannot open " + path.string());
  }
  struct stat st{};
  if (::fstat(fd_, &st) != 0 || st.st_size < 16) {
    close();
    throw std::runtime_error("QPackFile: invalid file size for " + path.string());
  }
  file_size_ = static_cast<std::size_t>(st.st_size);
  void* ptr = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
  if (ptr == MAP_FAILED) {
    close();
    throw std::runtime_error("QPackFile: mmap failed for " + path.string());
  }
  mapped_ = static_cast<const std::uint8_t*>(ptr);

  if (std::memcmp(mapped_, "QWPK", 4) != 0) {
    close();
    throw std::runtime_error("QPackFile: bad magic in " + path.string());
  }
  std::uint32_t version = 0;
  std::uint64_t header_len = 0;
  std::memcpy(&version, mapped_ + 4, 4);
  std::memcpy(&header_len, mapped_ + 8, 8);
  if (version != 1) {
    close();
    throw std::runtime_error("QPackFile: unsupported version " + std::to_string(version));
  }
  if (16 + header_len > file_size_) {
    close();
    throw std::runtime_error("QPackFile: truncated header in " + path.string());
  }
  auto j = nlohmann::json::parse(mapped_ + 16, mapped_ + 16 + header_len);
  const auto& jt = j.at("tensors");
  tensors_.reserve(jt.size());
  for (auto it = jt.begin(); it != jt.end(); ++it) {
    QPackTensorInfo info;
    info.name = it.key();
    const auto& v = it.value();
    info.dtype = parse_dtype(v.at("dtype").get<std::string>());
    info.shape = v.at("shape").get<std::vector<std::int64_t>>();
    info.data_offset = v.at("data_offset").get<std::uint64_t>();
    info.data_bytes = v.at("data_bytes").get<std::uint64_t>();
    info.scale_offset = v.value("scale_offset", std::uint64_t(0));
    info.scale_bytes = v.value("scale_bytes", std::uint64_t(0));
    if (info.data_offset + info.data_bytes > file_size_ ||
        info.scale_offset + info.scale_bytes > file_size_) {
      close();
      throw std::runtime_error("QPackFile: tensor out of bounds: " + info.name);
    }
    tensors_.emplace(info.name, std::move(info));
  }
}

void QPackFile::close() noexcept {
  tensors_.clear();
  if (mapped_) {
    ::munmap(const_cast<std::uint8_t*>(mapped_), file_size_);
    mapped_ = nullptr;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  file_size_ = 0;
}

const QPackTensorInfo& QPackFile::info(const std::string& name) const {
  auto it = tensors_.find(name);
  if (it == tensors_.end()) {
    throw std::runtime_error("QPackFile: missing tensor `" + name + "`");
  }
  return it->second;
}

}  // namespace qwedit::core
