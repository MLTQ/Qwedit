#include "core/device.h"

#include <sstream>

namespace qwedit::core {

void cuda_check(cudaError_t err, const char* expr, const char* file, int line) {
  if (err != cudaSuccess) {
    std::ostringstream oss;
    oss << "CUDA error at " << file << ":" << line << " in `" << expr << "`: "
        << cudaGetErrorString(err) << " (" << static_cast<int>(err) << ")";
    throw std::runtime_error(oss.str());
  }
}

void cublas_check(cublasStatus_t err, const char* expr, const char* file, int line) {
  if (err != CUBLAS_STATUS_SUCCESS) {
    std::ostringstream oss;
    oss << "cuBLAS error at " << file << ":" << line << " in `" << expr << "`: status "
        << static_cast<int>(err);
    throw std::runtime_error(oss.str());
  }
}

std::vector<GpuMemoryInfo> enumerate_cuda_devices() {
  std::vector<GpuMemoryInfo> out;
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return out;
  int prev = 0;
  const bool had_prev = (cudaGetDevice(&prev) == cudaSuccess);
  out.reserve(static_cast<std::size_t>(count));
  for (int i = 0; i < count; ++i) {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, i) != cudaSuccess) continue;
    GpuMemoryInfo info;
    info.device_index = i;
    info.device_name = prop.name;
    info.sm_major = prop.major;
    info.sm_minor = prop.minor;
    if (cudaSetDevice(i) == cudaSuccess) {
      std::size_t free_b = 0, total_b = 0;
      if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        info.total_bytes = total_b;
        info.free_bytes = free_b;
        info.used_bytes = total_b >= free_b ? total_b - free_b : 0;
      }
    }
    out.push_back(std::move(info));
  }
  if (had_prev && prev >= 0 && prev < count) {
    cudaSetDevice(prev);
  }
  return out;
}

DeviceContext::DeviceContext(std::int32_t device_index, std::size_t vram_limit_bytes)
    : device_index_(device_index), vram_limit_bytes_(vram_limit_bytes) {
  select_device(device_index);
}

void DeviceContext::select_device(std::int32_t device_index) {
  if (allocated_bytes_.load(std::memory_order_relaxed) != 0) {
    throw std::runtime_error("Cannot switch CUDA device while GPU buffers are still allocated");
  }
  release_handles();
  int count = 0;
  QWEDIT_CUDA_CHECK(cudaGetDeviceCount(&count));
  if (device_index < 0 || device_index >= count) {
    throw std::runtime_error("Requested CUDA device " + std::to_string(device_index) +
                             " out of range (count=" + std::to_string(count) + ")");
  }
  cudaDeviceProp prop{};
  QWEDIT_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_index));
  device_index_ = device_index;
  device_name_ = prop.name;
  sm_major_ = prop.major;
  sm_minor_ = prop.minor;
}

DeviceContext::~DeviceContext() {
  release_handles();
}

void DeviceContext::bind() const {
  QWEDIT_CUDA_CHECK(cudaSetDevice(device_index_));
}

void DeviceContext::init_handles() {
  bind();
  if (!compute_stream_) {
    QWEDIT_CUDA_CHECK(cudaStreamCreateWithFlags(&compute_stream_, cudaStreamNonBlocking));
  }
  if (!copy_stream_) {
    QWEDIT_CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking));
  }
  if (!cublas_) {
    QWEDIT_CUBLAS_CHECK(cublasCreate(&cublas_));
    QWEDIT_CUBLAS_CHECK(cublasSetStream(cublas_, compute_stream_));
    // Enable Tensor Core math (FP16 inputs with FP32 accumulate on sm_75+).
    QWEDIT_CUBLAS_CHECK(cublasSetMathMode(cublas_, CUBLAS_DEFAULT_MATH));
  }
}

void DeviceContext::release_handles() {
  if (cublas_ || compute_stream_ || copy_stream_) {
    cudaSetDevice(device_index_);
  }
  if (cublas_) {
    cublasDestroy(cublas_);
    cublas_ = nullptr;
  }
  if (compute_stream_) {
    cudaStreamDestroy(compute_stream_);
    compute_stream_ = nullptr;
  }
  if (copy_stream_) {
    cudaStreamDestroy(copy_stream_);
    copy_stream_ = nullptr;
  }
}

void* DeviceContext::alloc_device(std::size_t bytes) {
  if (bytes == 0) return nullptr;
  bind();
  const std::size_t cur = allocated_bytes_.load(std::memory_order_relaxed);
  if (vram_limit_bytes_ > 0 && cur + bytes > vram_limit_bytes_) {
    std::ostringstream oss;
    oss << "VRAM budget exceeded on GPU " << device_index_ << " (" << device_name_ << "): "
        << "current=" << (cur / (1024.0 * 1024.0)) << " MiB + request="
        << (bytes / (1024.0 * 1024.0)) << " MiB > limit="
        << (vram_limit_bytes_ / (1024.0 * 1024.0)) << " MiB";
    throw std::runtime_error(oss.str());
  }
  void* ptr = nullptr;
  QWEDIT_CUDA_CHECK(cudaMalloc(&ptr, bytes));
  const std::size_t next = allocated_bytes_.fetch_add(bytes, std::memory_order_relaxed) + bytes;
  std::size_t peak = peak_allocated_bytes_.load(std::memory_order_relaxed);
  while (next > peak &&
         !peak_allocated_bytes_.compare_exchange_weak(peak, next, std::memory_order_relaxed)) {
  }
  return ptr;
}

void DeviceContext::free_device(void* ptr, std::size_t bytes) noexcept {
  if (!ptr) return;
  cudaSetDevice(device_index_);
  cudaFree(ptr);
  allocated_bytes_.fetch_sub(bytes, std::memory_order_relaxed);
}

GpuMemoryInfo DeviceContext::query_memory() const {
  GpuMemoryInfo info;
  info.device_index = device_index_;
  info.device_name = device_name_;
  info.sm_major = sm_major_;
  info.sm_minor = sm_minor_;
  int prev = 0;
  cudaGetDevice(&prev);
  if (cudaSetDevice(device_index_) == cudaSuccess) {
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
      info.total_bytes = total_b;
      info.free_bytes = free_b;
      info.used_bytes = total_b >= free_b ? total_b - free_b : 0;
    }
    if (prev != device_index_) cudaSetDevice(prev);
  }
  return info;
}

void PinnedHostBuffer::allocate(std::size_t bytes) {
  reset();
  if (bytes == 0) return;
  QWEDIT_CUDA_CHECK(cudaHostAlloc(&ptr_, bytes, cudaHostAllocDefault));
  bytes_ = bytes;
}

void PinnedHostBuffer::reset() noexcept {
  if (ptr_) {
    cudaFreeHost(ptr_);
    ptr_ = nullptr;
    bytes_ = 0;
  }
}

}  // namespace qwedit::core
