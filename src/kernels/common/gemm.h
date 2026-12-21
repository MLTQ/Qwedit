#pragma once

#include "core/qpack.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwedit::kernels {

struct QuantMatrixView {
  core::DType dtype = core::DType::FP16;
  std::int32_t out_features = 0;  // N (rows)
  std::int32_t in_features = 0;   // K (cols)
  const void* data = nullptr;
  const __half* scales = nullptr;  // For INT4_G64 / INT6_G64: [N, K / 64]
  const __half* bias = nullptr;    // Optional [N] in FP16
};

struct LoraView {
  const __half* down = nullptr;  // [rank, K] FP16 (rescaled to max_abs=1)
  const __half* up = nullptr;    // [N, rank] FP16 (rescaled to max_abs=1)
  std::int32_t rank = 0;
  float eff_scale = 0.0f;        // (alpha / rank) * scale_down * scale_up
  [[nodiscard]] bool valid() const noexcept { return down != nullptr && up != nullptr && rank > 0; }
};

// Accumulates Y [M, N] += eff_scale * ((X [M, K] @ down^T) @ up^T) in FP32 accumulate.
// `lora_scratch` must hold at least M * rank halfs.
void apply_lora_fp16(cublasHandle_t cublas, const __half* x, const LoraView& lora, __half* y,
                     std::int32_t M, std::int32_t N, std::int32_t K, __half* lora_scratch);

// Unpacks INT4_G64 [N, K] into contiguous FP16 [N, K]. K must be a multiple of 64.
void dequant_int4_g64_to_fp16(const std::uint8_t* packed, const __half* scales, __half* out,
                              std::int32_t N, std::int32_t K, cudaStream_t stream);

// Unpacks INT6_G64 [N, K] into contiguous FP16 [N, K]. K must be a multiple of 64.
void dequant_int6_g64_to_fp16(const std::uint8_t* packed, const __half* scales, __half* out,
                              std::int32_t N, std::int32_t K, cudaStream_t stream);

// Computes Y [M, N] = X [M, K] @ W [N, K]^T (+ bias [N] if present) using Turing FP16 Tensor Cores
// with FP32 accumulation. `scratch_fp16` must hold at least N*K halfs when W is quantized.
void linear_fp16(cublasHandle_t cublas, const __half* x, const QuantMatrixView& w, __half* y,
                 std::int32_t M, __half* scratch_fp16, cudaStream_t stream, float beta = 0.0f);

// Same as linear_fp16, but writes FP32 output Y [M, N] (used for GDN a/b and output projections).
void linear_fp16_to_fp32(cublasHandle_t cublas, const __half* x, const QuantMatrixView& w, float* y,
                         std::int32_t M, __half* scratch_fp16, cudaStream_t stream);

// Standard row-major FP32 linear: Y [M, N] = X [M, K] @ W [N, K]^T + bias [N] (optional).
void linear_fp32(cublasHandle_t cublas, const float* x, const float* w, const float* bias, float* y,
                 std::int32_t M, std::int32_t N, std::int32_t K, cudaStream_t stream);

// Adds bias [N] to every row of Y [M, N] in place.
void add_bias_fp16(__half* y, const __half* bias, std::int32_t M, std::int32_t N,
                   cudaStream_t stream);
void add_bias_fp32(float* y, const float* bias, std::int32_t M, std::int32_t N,
                   cudaStream_t stream);

}  // namespace qwedit::kernels
