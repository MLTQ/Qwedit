#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace qwedit::kernels {

// Qwen3.5 Gated DeltaNet prefill kernels (exact FP32 recurrence for text encoder).
//
// 1. Causal depthwise conv1d (width=4, left zero-padded) + SiLU:
//    qkv:    [T, C] FP16
//    conv_w: [C, 4] FP32 (tap 3 multiplies current token t)
//    out:    [T, C] FP16
void gdn_conv1d_silu_fp16(const __half* qkv, const float* conv_w, __half* out, std::int32_t T,
                          std::int32_t C, cudaStream_t stream);

// 2. Recurrent gated delta rule prefill over T tokens (zero initial state):
//    qkv_silu: [T, 2*Hk*D + Hv*D] FP16 ([Q | K | V])
//    a:        [T, Hv] FP32
//    b:        [T, Hv] FP32
//    A_log:    [Hv] FP32
//    dt_bias:  [Hv] FP32
//    core_out: [T, Hv*D] FP16
void gdn_prefill_fp16(const __half* qkv_silu, const float* a, const float* b, const float* A_log,
                      const float* dt_bias, __half* core_out, std::int32_t T, std::int32_t Hk,
                      std::int32_t Hv, std::int32_t D, float l2_eps, cudaStream_t stream);

// 3. Qwen3_5RMSNormGated:
//    out[r, d] = (core[r, d] / rms(core[r])) * w[d] * silu(z[r, d])
void gdn_rmsnorm_gated_fp16(const __half* core, const __half* z, const float* w, __half* out,
                            std::int32_t rows, std::int32_t D, float eps, cudaStream_t stream);

}  // namespace qwedit::kernels
