#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwedit::core {

void cuda_check(cudaError_t err, const char* expr, const char* file, int line);
void cublas_check(cublasStatus_t err, const char* expr, const char* file, int line);

#define QWEDIT_CUDA_CHECK(expr) ::qwedit::core::cuda_check((expr), #expr, __FILE__, __LINE__)
#define QWEDIT_CUBLAS_CHECK(expr) ::qwedit::core::cublas_check((expr), #expr, __FILE__, __LINE__)

struct GpuMemoryInfo {
  std::int32_t device_index = 0;
  std::string device_name;
  int sm_major = 0;
  int sm_minor = 0;
  std::size_t total_bytes = 0;
  std::size_t free_bytes = 0;
  std::size_t used_bytes = 0;
};

std::vector<GpuMemoryInfo> enumerate_cuda_devices();

class DeviceContext {
 public:
  explicit DeviceContext(std::int32_t device_index = 0,
                         std::size_t vram_limit_bytes = std::size_t(5888) * 1024 * 1024);
  ~DeviceContext();

  DeviceContext(const DeviceContext&) = delete;
  DeviceContext& operator=(const DeviceContext&) = delete;

  void bind() const;
  void select_device(std::int32_t device_index);
  void init_handles();
  void release_handles();

  [[nodiscard]] std::int32_t device_index() const noexcept { return device_index_; }
  [[nodiscard]] const std::string& device_name() const noexcept { return device_name_; }
  [[nodiscard]] int sm_version() const noexcept { return sm_major_ * 10 + sm_minor_; }
  [[nodiscard]] cudaStream_t compute_stream() const noexcept { return compute_stream_; }
  [[nodiscard]] cudaStream_t copy_stream() const noexcept { return copy_stream_; }
  [[nodiscard]] cublasHandle_t cublas() const noexcept { return cublas_; }

  void* alloc_device(std::size_t bytes);
  void free_device(void* ptr, std::size_t bytes) noexcept;

  [[nodiscard]] std::size_t allocated_bytes() const noexcept {
    return allocated_bytes_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::size_t peak_allocated_bytes() const noexcept {
    return peak_allocated_bytes_.load(std::memory_order_relaxed);
  }
  void reset_peak() noexcept {
    peak_allocated_bytes_.store(allocated_bytes_.load(std::memory_order_relaxed),
                                std::memory_order_relaxed);
  }
  [[nodiscard]] std::size_t vram_limit_bytes() const noexcept { return vram_limit_bytes_; }

  [[nodiscard]] GpuMemoryInfo query_memory() const;

 private:
  std::int32_t device_index_ = 0;
  std::string device_name_;
  int sm_major_ = 0;
  int sm_minor_ = 0;
  std::size_t vram_limit_bytes_ = 0;
  std::atomic<std::size_t> allocated_bytes_{0};
  std::atomic<std::size_t> peak_allocated_bytes_{0};
  cudaStream_t compute_stream_ = nullptr;
  cudaStream_t copy_stream_ = nullptr;
  cublasHandle_t cublas_ = nullptr;
};

class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  DeviceBuffer(DeviceContext* ctx, std::size_t bytes) { allocate(ctx, bytes); }
  ~DeviceBuffer() { reset(); }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  DeviceBuffer(DeviceBuffer&& other) noexcept
      : ctx_(other.ctx_), ptr_(other.ptr_), bytes_(other.bytes_) {
    other.ctx_ = nullptr;
    other.ptr_ = nullptr;
    other.bytes_ = 0;
  }

  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      reset();
      ctx_ = other.ctx_;
      ptr_ = other.ptr_;
      bytes_ = other.bytes_;
      other.ctx_ = nullptr;
      other.ptr_ = nullptr;
      other.bytes_ = 0;
    }
    return *this;
  }

  void allocate(DeviceContext* ctx, std::size_t bytes) {
    reset();
    if (bytes == 0) return;
    ctx_ = ctx;
    ptr_ = ctx_->alloc_device(bytes);
    bytes_ = bytes;
  }

  void reset() noexcept {
    if (ptr_ && ctx_) {
      ctx_->free_device(ptr_, bytes_);
    }
    ctx_ = nullptr;
    ptr_ = nullptr;
    bytes_ = 0;
  }

  [[nodiscard]] void* data() noexcept { return ptr_; }
  [[nodiscard]] const void* data() const noexcept { return ptr_; }
  template <typename T>
  [[nodiscard]] T* as() noexcept {
    return static_cast<T*>(ptr_);
  }
  template <typename T>
  [[nodiscard]] const T* as() const noexcept {
    return static_cast<const T*>(ptr_);
  }
  [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
  [[nodiscard]] bool empty() const noexcept { return ptr_ == nullptr; }

 private:
  DeviceContext* ctx_ = nullptr;
  void* ptr_ = nullptr;
  std::size_t bytes_ = 0;
};

class PinnedHostBuffer {
 public:
  PinnedHostBuffer() = default;
  explicit PinnedHostBuffer(std::size_t bytes) { allocate(bytes); }
  ~PinnedHostBuffer() { reset(); }

  PinnedHostBuffer(const PinnedHostBuffer&) = delete;
  PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;

  PinnedHostBuffer(PinnedHostBuffer&& other) noexcept
      : ptr_(other.ptr_), bytes_(other.bytes_) {
    other.ptr_ = nullptr;
    other.bytes_ = 0;
  }

  PinnedHostBuffer& operator=(PinnedHostBuffer&& other) noexcept {
    if (this != &other) {
      reset();
      ptr_ = other.ptr_;
      bytes_ = other.bytes_;
      other.ptr_ = nullptr;
      other.bytes_ = 0;
    }
    return *this;
  }

  void allocate(std::size_t bytes);
  void reset() noexcept;

  [[nodiscard]] void* data() noexcept { return ptr_; }
  [[nodiscard]] const void* data() const noexcept { return ptr_; }
  [[nodiscard]] std::uint8_t* bytes_ptr() noexcept { return static_cast<std::uint8_t*>(ptr_); }
  [[nodiscard]] const std::uint8_t* bytes_ptr() const noexcept {
    return static_cast<const std::uint8_t*>(ptr_);
  }
  [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
  [[nodiscard]] bool empty() const noexcept { return ptr_ == nullptr; }

 private:
  void* ptr_ = nullptr;
  std::size_t bytes_ = 0;
};

}  // namespace qwedit::core
