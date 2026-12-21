#include "kernels/common/gemm.h"

#include "core/device.h"

#include <stdexcept>

namespace qwedit::kernels {
namespace {

__global__ void dequant_int4_g64_kernel(const std::uint8_t* __restrict__ packed,
                                        const __half* __restrict__ scales,
                                        __half* __restrict__ out, std::int64_t total_groups) {
  // Each block of 256 threads processes 8 groups of 64 weights (32 threads = 1 warp per group).
  // Wait: simpler & super fast — 1 thread handles 8 consecutive weights (4 packed bytes = uint32).
  // 8 threads cover 1 group of 64 weights.
  const std::int64_t tid = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t total_chunks = total_groups * 8;
  if (tid >= total_chunks) return;

  const std::int64_t group_idx = tid >> 3;
  const float scale = __half2float(scales[group_idx]);
  const std::uint32_t word = reinterpret_cast<const std::uint32_t*>(packed)[tid];

  __half2* out2 = reinterpret_cast<__half2*>(out) + tid * 4;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const std::uint32_t byte = (word >> (i * 8)) & 0xFFu;
    const float v0 = (static_cast<int>(byte & 0xFu) - 8) * scale;
    const float v1 = (static_cast<int>((byte >> 4) & 0xFu) - 8) * scale;
    out2[i] = __floats2half2_rn(v0, v1);
  }
}

__global__ void dequant_int6_g64_kernel(const std::uint8_t* __restrict__ packed,
                                        const __half* __restrict__ scales,
                                        __half* __restrict__ out, std::int64_t total_groups) {
  // Each thread unpacks 4 weights from 3 packed bytes (16 threads per 64-weight group).
  const std::int64_t tid = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t total_quads = total_groups * 16;
  if (tid >= total_quads) return;

  const std::int64_t group_idx = tid >> 4;
  const float scale = __half2float(scales[group_idx]);
  const std::uint8_t* p = packed + tid * 3;
  const std::uint32_t b0 = p[0];
  const std::uint32_t b1 = p[1];
  const std::uint32_t b2 = p[2];
  const std::uint32_t bits = b0 | (b1 << 8) | (b2 << 16);

  const float v0 = (static_cast<int>(bits & 0x3Fu) - 32) * scale;
  const float v1 = (static_cast<int>((bits >> 6) & 0x3Fu) - 32) * scale;
  const float v2 = (static_cast<int>((bits >> 12) & 0x3Fu) - 32) * scale;
  const float v3 = (static_cast<int>((bits >> 18) & 0x3Fu) - 32) * scale;

  __half2* out2 = reinterpret_cast<__half2*>(out) + tid * 2;
  out2[0] = __floats2half2_rn(v0, v1);
  out2[1] = __floats2half2_rn(v2, v3);
}

__global__ void add_bias_fp16_kernel(__half* __restrict__ y, const __half* __restrict__ bias,
                                     std::int32_t M, std::int32_t N) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t total = static_cast<std::int64_t>(M) * N;
  if (idx >= total) return;
  const std::int32_t col = static_cast<std::int32_t>(idx % N);
  y[idx] = __float2half(__half2float(y[idx]) + __half2float(bias[col]));
}

__global__ void add_bias_fp32_kernel(float* __restrict__ y, const float* __restrict__ bias,
                                     std::int32_t M, std::int32_t N) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t total = static_cast<std::int64_t>(M) * N;
  if (idx >= total) return;
  const std::int32_t col = static_cast<std::int32_t>(idx % N);
  y[idx] += bias[col];
}

}  // namespace

void dequant_int4_g64_to_fp16(const std::uint8_t* packed, const __half* scales, __half* out,
                              std::int32_t N, std::int32_t K, cudaStream_t stream) {
  if ((K % 64) != 0) throw std::runtime_error("dequant_int4_g64: K must be divisible by 64");
  const std::int64_t total_groups = static_cast<std::int64_t>(N) * (K / 64);
  const std::int64_t total_chunks = total_groups * 8;
  constexpr int kThreads = 256;
  const int blocks = static_cast<int>((total_chunks + kThreads - 1) / kThreads);
  dequant_int4_g64_kernel<<<blocks, kThreads, 0, stream>>>(packed, scales, out, total_groups);
  QWEDIT_CUDA_CHECK(cudaGetLastError());
}

void dequant_int6_g64_to_fp16(const std::uint8_t* packed, const __half* scales, __half* out,
                              std::int32_t N, std::int32_t K, cudaStream_t stream) {
  if ((K % 64) != 0) throw std::runtime_error("dequant_int6_g64: K must be divisible by 64");
  const std::int64_t total_groups = static_cast<std::int64_t>(N) * (K / 64);
  const std::int64_t total_quads = total_groups * 16;
  constexpr int kThreads = 256;
  const int blocks = static_cast<int>((total_quads + kThreads - 1) / kThreads);
  dequant_int6_g64_kernel<<<blocks, kThreads, 0, stream>>>(packed, scales, out, total_groups);
  QWEDIT_CUDA_CHECK(cudaGetLastError());
}

void add_bias_fp16(__half* y, const __half* bias, std::int32_t M, std::int32_t N,
                   cudaStream_t stream) {
  const std::int64_t total = static_cast<std::int64_t>(M) * N;
  constexpr int kThreads = 256;
  const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
  add_bias_fp16_kernel<<<blocks, kThreads, 0, stream>>>(y, bias, M, N);
  QWEDIT_CUDA_CHECK(cudaGetLastError());
}

void add_bias_fp32(float* y, const float* bias, std::int32_t M, std::int32_t N,
                   cudaStream_t stream) {
  const std::int64_t total = static_cast<std::int64_t>(M) * N;
  constexpr int kThreads = 256;
  const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
  add_bias_fp32_kernel<<<blocks, kThreads, 0, stream>>>(y, bias, M, N);
  QWEDIT_CUDA_CHECK(cudaGetLastError());
}

void linear_fp16(cublasHandle_t cublas, const __half* x, const QuantMatrixView& w, __half* y,
                 std::int32_t M, __half* scratch_fp16, cudaStream_t stream, float beta) {
  const __half* w_fp16 = nullptr;
  if (w.dtype == core::DType::FP16) {
    w_fp16 = static_cast<const __half*>(w.data);
  } else if (w.dtype == core::DType::INT4_G64) {
    dequant_int4_g64_to_fp16(static_cast<const std::uint8_t*>(w.data), w.scales, scratch_fp16,
                             w.out_features, w.in_features, stream);
    w_fp16 = scratch_fp16;
  } else if (w.dtype == core::DType::INT6_G64) {
    dequant_int6_g64_to_fp16(static_cast<const std::uint8_t*>(w.data), w.scales, scratch_fp16,
                             w.out_features, w.in_features, stream);
    w_fp16 = scratch_fp16;
  } else {
    throw std::runtime_error("linear_fp16: unsupported weight dtype");
  }

  const float alpha = 1.0f;
  QWEDIT_CUBLAS_CHECK(cublasGemmEx(
      cublas, CUBLAS_OP_T, CUBLAS_OP_N,
      w.out_features, M, w.in_features,
      &alpha,
      w_fp16, CUDA_R_16F, w.in_features,
      x, CUDA_R_16F, w.in_features,
      &beta,
      y, CUDA_R_16F, w.out_features,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

  if (w.bias != nullptr) {
    add_bias_fp16(y, w.bias, M, w.out_features, stream);
  }
}

void apply_lora_fp16(cublasHandle_t cublas, const __half* x, const LoraView& lora, __half* y,
                     std::int32_t M, std::int32_t N, std::int32_t K, __half* lora_scratch) {
  if (!lora.valid()) return;
  const float one = 1.0f;
  const float zero = 0.0f;
  // h [M, rank] = x [M, K] @ down [rank, K]^T
  QWEDIT_CUBLAS_CHECK(cublasGemmEx(
      cublas, CUBLAS_OP_T, CUBLAS_OP_N,
      lora.rank, M, K,
      &one,
      lora.down, CUDA_R_16F, K,
      x, CUDA_R_16F, K,
      &zero,
      lora_scratch, CUDA_R_16F, lora.rank,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  // y [M, N] += eff_scale * (h [M, rank] @ up [N, rank]^T)
  const float alpha = lora.eff_scale;
  QWEDIT_CUBLAS_CHECK(cublasGemmEx(
      cublas, CUBLAS_OP_T, CUBLAS_OP_N,
      N, M, lora.rank,
      &alpha,
      lora.up, CUDA_R_16F, lora.rank,
      lora_scratch, CUDA_R_16F, lora.rank,
      &one,
      y, CUDA_R_16F, N,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void linear_fp16_to_fp32(cublasHandle_t cublas, const __half* x, const QuantMatrixView& w, float* y,
                         std::int32_t M, __half* scratch_fp16, cudaStream_t stream) {
  const __half* w_fp16 = nullptr;
  if (w.dtype == core::DType::FP16) {
    w_fp16 = static_cast<const __half*>(w.data);
  } else if (w.dtype == core::DType::INT4_G64) {
    dequant_int4_g64_to_fp16(static_cast<const std::uint8_t*>(w.data), w.scales, scratch_fp16,
                             w.out_features, w.in_features, stream);
    w_fp16 = scratch_fp16;
  } else if (w.dtype == core::DType::INT6_G64) {
    dequant_int6_g64_to_fp16(static_cast<const std::uint8_t*>(w.data), w.scales, scratch_fp16,
                             w.out_features, w.in_features, stream);
    w_fp16 = scratch_fp16;
  } else {
    throw std::runtime_error("linear_fp16_to_fp32: unsupported weight dtype");
  }

  const float alpha = 1.0f;
  const float beta = 0.0f;
  QWEDIT_CUBLAS_CHECK(cublasGemmEx(
      cublas, CUBLAS_OP_T, CUBLAS_OP_N,
      w.out_features, M, w.in_features,
      &alpha,
      w_fp16, CUDA_R_16F, w.in_features,
      x, CUDA_R_16F, w.in_features,
      &beta,
      y, CUDA_R_32F, w.out_features,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void linear_fp32(cublasHandle_t cublas, const float* x, const float* w, const float* bias, float* y,
                 std::int32_t M, std::int32_t N, std::int32_t K, cudaStream_t stream) {
  const float alpha = 1.0f;
  const float beta = 0.0f;
  QWEDIT_CUBLAS_CHECK(cublasSgemm(
      cublas, CUBLAS_OP_T, CUBLAS_OP_N,
      N, M, K,
      &alpha,
      w, K,
      x, K,
      &beta,
      y, N));
  if (bias != nullptr) {
    add_bias_fp32(y, bias, M, N, stream);
  }
}

}  // namespace qwedit::kernels
