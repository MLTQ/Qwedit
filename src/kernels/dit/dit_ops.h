#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace qwedit::kernels {

// Row-wise RMSNorm: out[r, c] = (x[r, c] / rms(x[r])) * (zero_centered ? (1 + w[c]) : w[c])
void rmsnorm_fp16(const __half* x, const __half* w, __half* out, std::int32_t rows,
                  std::int32_t dim, float eps, bool zero_centered, cudaStream_t stream);

// Fused AdaLN RMSNorm: out[r, c] = (norm(x[r, c]) * w[c]) * (1 + scale[c]) + shift[c]
// Matches MOSSImage: `self.norm1(x) * (1 + scale) + shift`
void adaln_rmsnorm_fp16(const __half* x, const __half* w, const float* shift, const float* scale,
                        __half* out, std::int32_t rows, std::int32_t dim, float eps,
                        cudaStream_t stream);

// Fused gated residual: x[r, c] += delta[r, c] * gate[c]
void gated_residual_add_fp16(__half* x, const __half* delta, const float* gate, std::int32_t rows,
                             std::int32_t dim, cudaStream_t stream);

// Plain residual add: x[i] += delta[i]
void residual_add_fp16(__half* x, const __half* delta, std::int64_t n, cudaStream_t stream);

// Per-head RMSNorm in-place on [rows, heads, head_dim]
void qk_norm_inplace_fp16(__half* x, const __half* w, std::int32_t rows, std::int32_t heads,
                          std::int32_t head_dim, float eps, bool zero_centered,
                          cudaStream_t stream);

// MOSS _situ activation on interleaved [rows, 2*ffn_dim] -> [rows, ffn_dim]
// where hidden = in[r, 0..F-1], gate = in[r, F..2F-1]:
//   (4 * tanh(gate / 4) * sigmoid(gate)) * (25 * tanh(hidden / 25))
void situ_fused_fp16(const __half* up_gate, __half* out, std::int32_t rows, std::int32_t ffn_dim,
                     cudaStream_t stream);

// MOSS _situ activation from separate up [rows, F] and gate [rows, F] (for _TextBlock)
void situ_split_fp16(const __half* up, const __half* gate, __half* out, std::int32_t rows,
                     std::int32_t ffn_dim, cudaStream_t stream);

// Standard SwiGLU: out = silu(gate) * up
void swiglu_fp16(const __half* gate, const __half* up, __half* out, std::int32_t rows,
                 std::int32_t ffn_dim, cudaStream_t stream);

// Builds MOSS 4D RoPE table [H*W + text_len, head_dim] where first half is sin, second half is cos.
void moss_build_rope_fp16(std::int32_t lat_h, std::int32_t lat_w, std::int32_t text_len,
                          std::int32_t head_dim, float rope_base, __half* rope_out,
                          cudaStream_t stream);

// Applies MOSS half-split RoPE in-place on x [seq_len, heads, head_dim] using rope [seq_len, head_dim]
void moss_apply_rope_inplace_fp16(__half* x, const __half* rope, std::int32_t seq_len,
                                  std::int32_t heads, std::int32_t head_dim, cudaStream_t stream);

// Splits fused QKV [S, 3*D] into separate Q, K, V [S, D] (for MOSS _TextBlock)
void split_qkv_fp16(const __half* qkv, __half* q, __half* k, __half* v, std::int32_t seq_len,
                    std::int32_t dim, cudaStream_t stream);

// Qwen3.5 full-attention helpers:
// Splits q_proj output [T, H, 2*D] into Q [T, H, D] and Gate [T, H, D]
void qwen_split_q_gate_fp16(const __half* qg, __half* q, __half* gate, std::int32_t T,
                            std::int32_t heads, std::int32_t head_dim, cudaStream_t stream);

// Applies 1D partial RoPE to first `rotary_dim` dims of each head of x [T, H, head_dim]
void qwen_apply_partial_rope_inplace_fp16(__half* x, std::int32_t T, std::int32_t heads,
                                          std::int32_t head_dim, std::int32_t rotary_dim,
                                          float rope_theta, cudaStream_t stream);

// Multiplies attn_out [N] in-place by sigmoid(gate [N])
void sigmoid_gate_mul_inplace_fp16(__half* attn, const __half* gate, std::int64_t n,
                                   cudaStream_t stream);

// Transpose latent layout:
//   [C, H*W] (FP32) <-> [H*W, C] (FP16) for MOSS video_embedder & final_linear_video
void chw_fp32_to_hwc_fp16(const float* chw, __half* hwc, std::int32_t C, std::int32_t HW,
                          cudaStream_t stream);
void hwc_fp16_to_chw_fp32(const __half* hwc, float* chw, std::int32_t HW, std::int32_t C,
                          cudaStream_t stream);

// Conversions & Euler step
void cast_fp32_to_fp16(const float* in, __half* out, std::int64_t n, cudaStream_t stream);
void cast_fp16_to_fp32(const __half* in, float* out, std::int64_t n, cudaStream_t stream);
void silu_inplace_fp32(float* x, std::int64_t n, cudaStream_t stream);
void euler_step_fp32(float* latents, const float* pred, float dt, std::int64_t n,
                     cudaStream_t stream);
void cfg_combine_fp32(const float* cond, const float* uncond, float guidance_scale, float* out,
                      std::int64_t n, cudaStream_t stream);

// --- Autobrane Tap Capture, Spatial Grid Pooling & Live Residual Concept Steering ---

// Mean-pools `x [rows, dim]` FP16 into `out [dim]` FP16 (accumulating in FP32 with finite guard).
void mean_pool_rows_fp16(const __half* x, __half* out, std::int32_t rows, std::int32_t dim,
                         cudaStream_t stream);

// Box-averages spatial image tokens `x [lat_h * lat_w, dim]` FP16 onto `[grid_h * grid_w, dim]` FP16.
void downsample_spatial_grid_fp16(const __half* x, __half* out, std::int32_t lat_h,
                                  std::int32_t lat_w, std::int32_t grid_h, std::int32_t grid_w,
                                  std::int32_t dim, cudaStream_t stream);

// Applies RMS-matched concept excitation (`!ablate`) or exact orthogonal directional ablation
// (`ablate`) along `unit_dir [dim]` in-place on `x [lat_h*lat_w + text_len, dim]` FP16.
// Image patches are filtered by normalized spatial box `[box_x0..box_x1] x [box_y0..box_y1]`.
void steer_residual_fp16(__half* x, const float* unit_dir, std::int32_t lat_h, std::int32_t lat_w,
                         std::int32_t text_len, std::int32_t dim, float strength, bool ablate,
                         bool apply_image, bool apply_text, float box_x0, float box_y0,
                         float box_x1, float box_y1, cudaStream_t stream);

}  // namespace qwedit::kernels
