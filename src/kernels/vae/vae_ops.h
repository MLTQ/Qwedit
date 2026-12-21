#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwedit::kernels {

// Flux2 VAE FP32 operations (cuDNN-free: im2col + cuBLAS SGEMM).

// Computes col buffer bytes needed for conv2d_fp32 (returns 0 for 1x1 stride-1 pad-0).
std::size_t conv2d_col_bytes(std::int32_t C_in, std::int32_t kH, std::int32_t kW,
                             std::int32_t H_out, std::int32_t W_out);

// 2D convolution on CHW FP32 tensors with automatic row-strip chunking so im2col never exceeds
// `col_scratch_bytes` (pass 0 for 1x1 stride-1 pad-0 convs). Bit-identical to full-frame Conv2D.
void conv2d_fp32(cublasHandle_t cublas, const float* in, const float* w, const float* bias,
                 float* out, std::int32_t C_in, std::int32_t H, std::int32_t W, std::int32_t C_out,
                 std::int32_t kH, std::int32_t kW, std::int32_t stride, std::int32_t pad,
                 float* col_scratch, std::size_t col_scratch_bytes, cudaStream_t stream);

// GroupNorm + optional SiLU on CHW FP32 tensor [C, H, W].
void groupnorm_silu_fp32(const float* in, const float* w, const float* b, float* out,
                         std::int32_t C, std::int32_t H, std::int32_t W, std::int32_t num_groups,
                         float eps, bool apply_silu, cudaStream_t stream);

// Nearest-neighbor 2x spatial upsample: [C, H, W] -> [C, 2H, 2W]
void upsample_nearest2x_fp32(const float* in, float* out, std::int32_t C, std::int32_t H,
                             std::int32_t W, cudaStream_t stream);

// Residual add: out[i] = a[i] + b[i]
void add_fp32(const float* a, const float* b, float* out, std::int64_t n, cudaStream_t stream);

// Single-head spatial self-attention for Flux2 VAE mid_block (Q, K, V, Out are [C, HW] CHW):
// Computes Attention(Q^T, K^T, V^T)^T using cuBLAS SGEMM + row softmax.
void vae_spatial_attn_fp32(cublasHandle_t cublas, const float* q_chw, const float* k_chw,
                           const float* v_chw, float* out_chw, std::int32_t C, std::int32_t HW,
                           float* attn_scores_scratch, cudaStream_t stream);

// Exact MOSS/Flux2 latent BN un-normalization + 2x2 unpatchify:
//   in:  [128, H, W]
//   out: [32, 2H, 2W]
void vae_bn_unpatchify_fp32(const float* latents, const float* bn_mean, const float* bn_var,
                            float bn_eps, float* out, std::int32_t C_patch, std::int32_t H,
                            std::int32_t W, cudaStream_t stream);

// Clamps CHW [3, H, W] to [-1, 1] and converts to packed RGB8 [H, W, 3]
void vae_chw_to_rgb8(const float* chw, std::uint8_t* rgb8, std::int32_t H, std::int32_t W,
                     cudaStream_t stream);

}  // namespace qwedit::kernels
