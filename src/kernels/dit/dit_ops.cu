#include "kernels/dit/dit_ops.h"

#include "core/device.h"

#include <cmath>

namespace qwedit::kernels {
namespace {

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
  __shared__ float smem[32];
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  v = warp_reduce_sum(v);
  if (lane == 0) smem[wid] = v;
  __syncthreads();
  const int nwarps = blockDim.x >> 5;
  v = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
  if (wid == 0) v = warp_reduce_sum(v);
  return v;
}

__global__ void rmsnorm_fp16_kernel(const __half* __restrict__ x, const __half* __restrict__ w,
                                    __half* __restrict__ out, std::int32_t dim, float eps,
                                    bool zero_centered) {
  const std::int32_t row = blockIdx.x;
  const __half* xr = x + static_cast<std::int64_t>(row) * dim;
  __half* yr = out + static_cast<std::int64_t>(row) * dim;

  float sq = 0.0f;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    const float v = __half2float(xr[c]);
    sq += v * v;
  }
  sq = block_reduce_sum(sq);
  __shared__ float inv_rms;
  if (threadIdx.x == 0) inv_rms = rsqrtf(sq / static_cast<float>(dim) + eps);
  __syncthreads();
  const float r = inv_rms;

  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    const float v = __half2float(xr[c]) * r;
    const float wc = __half2float(w[c]);
    const float y = zero_centered ? (v * (1.0f + wc)) : (v * wc);
    yr[c] = __float2half(y);
  }
}

__global__ void adaln_rmsnorm_fp16_kernel(const __half* __restrict__ x,
                                          const __half* __restrict__ w,
                                          const float* __restrict__ shift,
                                          const float* __restrict__ scale,
                                          __half* __restrict__ out, std::int32_t dim, float eps) {
  const std::int32_t row = blockIdx.x;
  const __half* xr = x + static_cast<std::int64_t>(row) * dim;
  __half* yr = out + static_cast<std::int64_t>(row) * dim;

  float sq = 0.0f;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    const float v = __half2float(xr[c]);
    sq += v * v;
  }
  sq = block_reduce_sum(sq);
  __shared__ float inv_rms;
  if (threadIdx.x == 0) inv_rms = rsqrtf(sq / static_cast<float>(dim) + eps);
  __syncthreads();
  const float r = inv_rms;

  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    const float normed = __half2float(xr[c]) * r * __half2float(w[c]);
    const float mod = normed * (1.0f + scale[c]) + shift[c];
    yr[c] = __float2half(mod);
  }
}

__global__ void gated_residual_add_fp16_kernel(__half* __restrict__ x,
                                               const __half* __restrict__ delta,
                                               const float* __restrict__ gate, std::int32_t rows,
                                               std::int32_t dim) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t total = static_cast<std::int64_t>(rows) * dim;
  if (idx >= total) return;
  const std::int32_t c = static_cast<std::int32_t>(idx % dim);
  const float v = __half2float(x[idx]) + __half2float(delta[idx]) * gate[c];
  x[idx] = __float2half(v);
}

__global__ void residual_add_fp16_kernel(__half* __restrict__ x, const __half* __restrict__ delta,
                                         std::int64_t n) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  x[idx] = __float2half(__half2float(x[idx]) + __half2float(delta[idx]));
}

__global__ void qk_norm_inplace_fp16_kernel(__half* __restrict__ x, const __half* __restrict__ w,
                                            std::int32_t total_heads, std::int32_t head_dim,
                                            float eps, bool zero_centered) {
  // 1 warp per (row, head)
  const std::int32_t warp_id =
      (static_cast<std::int32_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (warp_id >= total_heads) return;

  __half* ptr = x + static_cast<std::int64_t>(warp_id) * head_dim;
  float sq = 0.0f;
  for (int d = lane; d < head_dim; d += 32) {
    const float v = __half2float(ptr[d]);
    sq += v * v;
  }
  sq = warp_reduce_sum(sq);
  const float inv_rms = rsqrtf(__shfl_sync(0xFFFFFFFFu, sq, 0) / static_cast<float>(head_dim) + eps);
  for (int d = lane; d < head_dim; d += 32) {
    const float v = __half2float(ptr[d]) * inv_rms;
    const float wd = __half2float(w[d]);
    ptr[d] = __float2half(zero_centered ? (v * (1.0f + wd)) : (v * wd));
  }
}

__device__ __forceinline__ float situ_math(float hidden, float gate) {
  const float sig = 1.0f / (1.0f + expf(-gate));
  return (4.0f * tanhf(gate * 0.25f) * sig) * (25.0f * tanhf(hidden * 0.04f));
}

__global__ void situ_fused_fp16_kernel(const __half* __restrict__ up_gate,
                                       __half* __restrict__ out, std::int32_t rows,
                                       std::int32_t ffn_dim) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t total = static_cast<std::int64_t>(rows) * ffn_dim;
  if (idx >= total) return;
  const std::int32_t r = static_cast<std::int32_t>(idx / ffn_dim);
  const std::int32_t c = static_cast<std::int32_t>(idx % ffn_dim);
  const __half* row_ptr = up_gate + static_cast<std::int64_t>(r) * (2 * ffn_dim);
  const float h = __half2float(row_ptr[c]);
  const float g = __half2float(row_ptr[c + ffn_dim]);
  out[idx] = __float2half(situ_math(h, g));
}

__global__ void situ_split_fp16_kernel(const __half* __restrict__ up,
                                       const __half* __restrict__ gate, __half* __restrict__ out,
                                       std::int64_t total) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  out[idx] = __float2half(situ_math(__half2float(up[idx]), __half2float(gate[idx])));
}

__global__ void swiglu_fp16_kernel(const __half* __restrict__ gate, const __half* __restrict__ up,
                                   __half* __restrict__ out, std::int64_t total) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const float g = __half2float(gate[idx]);
  const float u = __half2float(up[idx]);
  const float silu_g = g / (1.0f + expf(-g));
  out[idx] = __float2half(silu_g * u);
}

__global__ void moss_build_rope_fp16_kernel(std::int32_t lat_h, std::int32_t lat_w,
                                            std::int32_t text_len, std::int32_t head_dim,
                                            float rope_base, __half* __restrict__ rope_out) {
  // Matches MOSS _RoPE.forward exactly:
  //   num_bands = head_dim / 8; bands[b] = 1 / (base ** (b / num_bands))
  //   coords = (r, f, h, w), sequence = [image (lat_h*lat_w), text (text_len)]
  //   phase[s, axis, b] = coords[s, axis] * bands[b]  (shape [S, 4, num_bands])
  //   output = cat(sin(phase), cos(phase), dim=-2).flatten(-2)
  //   -> first half [0 .. head_dim/2 - 1] = sin flattened over (4, num_bands)
  //   -> second half [head_dim/2 .. head_dim - 1] = cos flattened over (4, num_bands)
  const std::int32_t img_len = lat_h * lat_w;
  const std::int32_t seq_len = img_len + text_len;
  const std::int32_t half_d = head_dim / 2;
  const std::int32_t num_bands = head_dim / 8;

  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t total = static_cast<std::int64_t>(seq_len) * half_d;
  if (idx >= total) return;

  const std::int32_t s = static_cast<std::int32_t>(idx / half_d);
  const std::int32_t k = static_cast<std::int32_t>(idx % half_d);
  const std::int32_t axis = k / num_bands;  // 0=r, 1=f, 2=h, 3=w
  const std::int32_t b = k % num_bands;

  float coord = 0.0f;
  if (s < img_len) {
    if (axis == 0) {
      coord = 0.0f;
    } else if (axis == 1) {
      coord = static_cast<float>(text_len);
    } else if (axis == 2) {
      const std::int32_t ih = s / lat_w;
      coord = static_cast<float>(ih) - 0.5f * static_cast<float>(lat_h - 1);
    } else {
      const std::int32_t iw = s % lat_w;
      coord = static_cast<float>(iw) - 0.5f * static_cast<float>(lat_w - 1);
    }
  } else {
    coord = (axis == 1) ? static_cast<float>(s - img_len) : 0.0f;
  }

  const float exp_val = static_cast<float>(b) / static_cast<float>(num_bands);
  const float band = 1.0f / powf(rope_base, exp_val);
  const float phase = coord * band;

  __half* row = rope_out + static_cast<std::int64_t>(s) * head_dim;
  row[k] = __float2half(sinf(phase));
  row[k + half_d] = __float2half(cosf(phase));
}

__global__ void moss_apply_rope_inplace_fp16_kernel(__half* __restrict__ x,
                                                    const __half* __restrict__ rope,
                                                    std::int32_t seq_len, std::int32_t heads,
                                                    std::int32_t head_dim) {
  const std::int32_t half_d = head_dim / 2;
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t total = static_cast<std::int64_t>(seq_len) * heads * half_d;
  if (idx >= total) return;

  const std::int32_t d = static_cast<std::int32_t>(idx % half_d);
  const std::int64_t tmp = idx / half_d;
  const std::int32_t h = static_cast<std::int32_t>(tmp % heads);
  const std::int32_t s = static_cast<std::int32_t>(tmp / heads);

  const __half* rrow = rope + static_cast<std::int64_t>(s) * head_dim;
  const float sin_v = __half2float(rrow[d]);
  const float cos_v = __half2float(rrow[d + half_d]);

  __half* xptr = x + (static_cast<std::int64_t>(s) * heads + h) * head_dim;
  const float a = __half2float(xptr[d]);
  const float b = __half2float(xptr[d + half_d]);
  xptr[d] = __float2half(a * cos_v - b * sin_v);
  xptr[d + half_d] = __float2half(b * cos_v + a * sin_v);
}

__global__ void split_qkv_fp16_kernel(const __half* __restrict__ qkv, __half* __restrict__ q,
                                      __half* __restrict__ k, __half* __restrict__ v,
                                      std::int32_t seq_len, std::int32_t dim) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t total = static_cast<std::int64_t>(seq_len) * dim;
  if (idx >= total) return;
  const std::int32_t s = static_cast<std::int32_t>(idx / dim);
  const std::int32_t d = static_cast<std::int32_t>(idx % dim);
  const __half* row = qkv + static_cast<std::int64_t>(s) * (3 * dim);
  q[idx] = row[d];
  k[idx] = row[d + dim];
  v[idx] = row[d + 2 * dim];
}

__global__ void qwen_split_q_gate_fp16_kernel(const __half* __restrict__ qg,
                                              __half* __restrict__ q, __half* __restrict__ gate,
                                              std::int32_t T, std::int32_t heads,
                                              std::int32_t head_dim) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t total = static_cast<std::int64_t>(T) * heads * head_dim;
  if (idx >= total) return;
  const std::int32_t d = static_cast<std::int32_t>(idx % head_dim);
  const std::int64_t th = idx / head_dim;  // token * heads + head
  const __half* src = qg + th * (2 * head_dim);
  q[idx] = src[d];
  gate[idx] = src[d + head_dim];
}

__global__ void qwen_apply_partial_rope_kernel(__half* __restrict__ x, std::int32_t T,
                                               std::int32_t heads, std::int32_t head_dim,
                                               std::int32_t rotary_dim, float rope_theta) {
  const std::int32_t half_r = rotary_dim / 2;
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t total = static_cast<std::int64_t>(T) * heads * half_r;
  if (idx >= total) return;

  const std::int32_t d = static_cast<std::int32_t>(idx % half_r);
  const std::int64_t tmp = idx / half_r;
  const std::int32_t h = static_cast<std::int32_t>(tmp % heads);
  const std::int32_t t = static_cast<std::int32_t>(tmp / heads);

  const float inv_freq = 1.0f / powf(rope_theta, static_cast<float>(2 * d) / static_cast<float>(rotary_dim));
  const float angle = static_cast<float>(t) * inv_freq;
  const float c = cosf(angle);
  const float s = sinf(angle);

  __half* ptr = x + (static_cast<std::int64_t>(t) * heads + h) * head_dim;
  const float a = __half2float(ptr[d]);
  const float b = __half2float(ptr[d + half_r]);
  ptr[d] = __float2half(a * c - b * s);
  ptr[d + half_r] = __float2half(b * c + a * s);
}

__global__ void sigmoid_gate_mul_kernel(__half* __restrict__ attn, const __half* __restrict__ gate,
                                        std::int64_t n) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  const float g = __half2float(gate[idx]);
  const float sig = 1.0f / (1.0f + expf(-g));
  attn[idx] = __float2half(__half2float(attn[idx]) * sig);
}

__global__ void chw_fp32_to_hwc_fp16_kernel(const float* __restrict__ chw,
                                            __half* __restrict__ hwc, std::int32_t C,
                                            std::int32_t HW) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t total = static_cast<std::int64_t>(C) * HW;
  if (idx >= total) return;
  const std::int32_t hw = static_cast<std::int32_t>(idx / C);
  const std::int32_t c = static_cast<std::int32_t>(idx % C);
  hwc[idx] = __float2half(chw[static_cast<std::int64_t>(c) * HW + hw]);
}

__global__ void hwc_fp16_to_chw_fp32_kernel(const __half* __restrict__ hwc,
                                            float* __restrict__ chw, std::int32_t HW,
                                            std::int32_t C) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t total = static_cast<std::int64_t>(C) * HW;
  if (idx >= total) return;
  const std::int32_t c = static_cast<std::int32_t>(idx / HW);
  const std::int32_t hw = static_cast<std::int32_t>(idx % HW);
  chw[idx] = __half2float(hwc[static_cast<std::int64_t>(hw) * C + c]);
}

__global__ void cast_f32_to_f16_kernel(const float* __restrict__ in, __half* __restrict__ out,
                                       std::int64_t n) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) out[idx] = __float2half(in[idx]);
}

__global__ void cast_f16_to_f32_kernel(const __half* __restrict__ in, float* __restrict__ out,
                                       std::int64_t n) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) out[idx] = __half2float(in[idx]);
}

__global__ void silu_f32_kernel(float* __restrict__ x, std::int64_t n) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    const float v = x[idx];
    x[idx] = v / (1.0f + expf(-v));
  }
}

__global__ void euler_step_kernel(float* __restrict__ latents, const float* __restrict__ pred,
                                  float dt, std::int64_t n) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) latents[idx] += dt * pred[idx];
}

__global__ void cfg_combine_kernel(const float* __restrict__ cond, const float* __restrict__ uncond,
                                   float scale, float* __restrict__ out, std::int64_t n) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    const float u = uncond[idx];
    out[idx] = u + scale * (cond[idx] - u);
  }
}

inline int div_up(std::int64_t n, int blk) {
  return static_cast<int>((n + blk - 1) / blk);
}

}  // namespace

void rmsnorm_fp16(const __half* x, const __half* w, __half* out, std::int32_t rows,
                  std::int32_t dim, float eps, bool zero_centered, cudaStream_t stream) {
  rmsnorm_fp16_kernel<<<rows, 256, 0, stream>>>(x, w, out, dim, eps, zero_centered);
  QWEDIT_CUDA_CHECK(cudaGetLastError());
}

void adaln_rmsnorm_fp16(const __half* x, const __half* w, const float* shift, const float* scale,
                        __half* out, std::int32_t rows, std::int32_t dim, float eps,
                        cudaStream_t stream) {
  adaln_rmsnorm_fp16_kernel<<<rows, 256, 0, stream>>>(x, w, shift, scale, out, dim, eps);
  QWEDIT_CUDA_CHECK(cudaGetLastError());
}

void gated_residual_add_fp16(__half* x, const __half* delta, const float* gate, std::int32_t rows,
                             std::int32_t dim, cudaStream_t stream) {
  const std::int64_t total = static_cast<std::int64_t>(rows) * dim;
  gated_residual_add_fp16_kernel<<<div_up(total, 256), 256, 0, stream>>>(x, delta, gate, rows, dim);
  QWEDIT_CUDA_CHECK(cudaGetLastError());
}

void residual_add_fp16(__half* x, const __half* delta, std::int64_t n, cudaStream_t stream) {
  residual_add_fp16_kernel<<<div_up(n, 256), 256, 0, stream>>>(x, delta, n);
  QWEDIT_CUDA_CHECK(cudaGetLastError());
}

void qk_norm_inplace_fp16(__half* x, const __half* w, std::int32_t rows, std::int32_t heads,
                          std::int32_t head_dim, float eps, bool zero_centered,
                          cudaStream_t stream) {
  const std::int32_t total_heads = rows * heads;
  constexpr int kWarpsPerBlock = 8;
  const int blocks = (total_heads + kWarpsPerBlock - 1) / kWarpsPerBlock;
  qk_norm_inplace_fp16_kernel<<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
      x, w, total_heads, head_dim, eps, zero_centered);
  QWEDIT_CUDA_CHECK(cudaGetLastError());
}

void situ_fused_fp16(const __half* up_gate, __half* out, std::int32_t rows, std::int32_t ffn_dim,
                     cudaStream_t stream) {
  const std::int64_t total = static_cast<std::int64_t>(rows) * ffn_dim;
  situ_fused_fp16_kernel<<<div_up(total, 256), 256, 0, stream>>>(up_gate, out, rows, ffn_dim);
  QWEDIT_CUDA_CHECK(cudaGetLastError());
}

void situ_split_fp16(const __half* up, const __half* gate, __half* out, std::int32_t rows,
                     std::int32_t ffn_dim, cudaStream_t stream) {
  const std::int64_t total = static_cast<std::int64_t>(rows) * ffn_dim;
  situ_split_fp16_kernel<<<div_up(total, 256), 256, 0, stream>>>(up, gate, out, total);
  QWEDIT_CUDA_CHECK(cudaGetLastError());
}

void swiglu_fp16(const __half* gate, const __half* up, __half* out, std::int32_t rows,
                 std::int32_t ffn_dim, cudaStream_t stream) {
  const std::int64_t total = static_cast<std::int64_t>(rows) * ffn_dim;
  swiglu_fp16_kernel<<<div_up(total, 256), 256, 0, stream>>>(gate, up, out, total);
  QWEDIT_CUDA_CHECK(cudaGetLastError());
}

void moss_build_rope_fp16(std::int32_t lat_h, std::int32_t lat_w, std::int32_t text_len,
                          std::int32_t head_dim, float rope_base, __half* rope_out,
                          cudaStream_t stream) {
  const std::int64_t total = static_cast<std::int64_t>(lat_h * lat_w + text_len) * (head_dim / 2);
  moss_build_rope_fp16_kernel<<<div_up(total, 256), 256, 0, stream>>>(
      lat_h, lat_w, text_len, head_dim, rope_base, rope_out);
  QWEDIT_CUDA_CHECK(cudaGetLastError());
}

void moss_apply_rope_inplace_fp16(__half* x, const __half* rope, std::int32_t seq_len,
                                  std::int32_t heads, std::int32_t head_dim, cudaStream_t stream) {
  const std::int64_t total = static_cast<std::int64_t>(seq_len) * heads * (head_dim / 2);
  moss_apply_rope_inplace_fp16_kernel<<<div_up(total, 256), 256, 0, stream>>>(
      x, rope, seq_len, heads, head_dim);
  QWEDIT_CUDA_CHECK(cudaGetLastError());
}

void split_qkv_fp16(const __half* qkv, __half* q, __half* k, __half* v, std::int32_t seq_len,
                    std::int32_t dim, cudaStream_t stream) {
  const std::int64_t total = static_cast<std::int64_t>(seq_len) * dim;
  split_qkv_fp16_kernel<<<div_up(total, 256), 256, 0, stream>>>(qkv, q, k, v, seq_len, dim);
  QWEDIT_CUDA_CHECK(cudaGetLastError());
}

void qwen_split_q_gate_fp16(const __half* qg, __half* q, __half* gate, std::int32_t T,
                            std::int32_t heads, std::int32_t head_dim, cudaStream_t stream) {
  const std::int64_t total = static_cast<std::int64_t>(T) * heads * head_dim;
  qwen_split_q_gate_fp16_kernel<<<div_up(total, 256), 256, 0, stream>>>(
      qg, q, gate, T, heads, head_dim);
  QWEDIT_CUDA_CHECK(cudaGetLastError());
}

void qwen_apply_partial_rope_inplace_fp16(__half* x, std::int32_t T, std::int32_t heads,
                                          std::int32_t head_dim, std::int32_t rotary_dim,
                                          float rope_theta, cudaStream_t stream) {
  const std::int64_t total = static_cast<std::int64_t>(T) * heads * (rotary_dim / 2);
  qwen_apply_partial_rope_kernel<<<div_up(total, 256), 256, 0, stream>>>(
      x, T, heads, head_dim, rotary_dim, rope_theta);
  QWEDIT_CUDA_CHECK(cudaGetLastError());
}

void sigmoid_gate_mul_inplace_fp16(__half* attn, const __half* gate, std::int64_t n,
                                   cudaStream_t stream) {
  sigmoid_gate_mul_kernel<<<div_up(n, 256), 256, 0, stream>>>(attn, gate, n);
  QWEDIT_CUDA_CHECK(cudaGetLastError());
}

void chw_fp32_to_hwc_fp16(const float* chw, __half* hwc, std::int32_t C, std::int32_t HW,
                          cudaStream_t stream) {
  const std::int64_t total = static_cast<std::int64_t>(C) * HW;
  chw_fp32_to_hwc_fp16_kernel<<<div_up(total, 256), 256, 0, stream>>>(chw, hwc, C, HW);
  QWEDIT_CUDA_CHECK(cudaGetLastError());
}

void hwc_fp16_to_chw_fp32(const __half* hwc, float* chw, std::int32_t HW, std::int32_t C,
                          cudaStream_t stream) {
  const std::int64_t total = static_cast<std::int64_t>(C) * HW;
  hwc_fp16_to_chw_fp32_kernel<<<div_up(total, 256), 256, 0, stream>>>(hwc, chw, HW, C);
  QWEDIT_CUDA_CHECK(cudaGetLastError());
}

void cast_fp32_to_fp16(const float* in, __half* out, std::int64_t n, cudaStream_t stream) {
  cast_f32_to_f16_kernel<<<div_up(n, 256), 256, 0, stream>>>(in, out, n);
  QWEDIT_CUDA_CHECK(cudaGetLastError());
}

void cast_fp16_to_fp32(const __half* in, float* out, std::int64_t n, cudaStream_t stream) {
  cast_f16_to_f32_kernel<<<div_up(n, 256), 256, 0, stream>>>(in, out, n);
  QWEDIT_CUDA_CHECK(cudaGetLastError());
}

void silu_inplace_fp32(float* x, std::int64_t n, cudaStream_t stream) {
  silu_f32_kernel<<<div_up(n, 256), 256, 0, stream>>>(x, n);
  QWEDIT_CUDA_CHECK(cudaGetLastError());
}

void euler_step_fp32(float* latents, const float* pred, float dt, std::int64_t n,
                     cudaStream_t stream) {
  euler_step_kernel<<<div_up(n, 256), 256, 0, stream>>>(latents, pred, dt, n);
  QWEDIT_CUDA_CHECK(cudaGetLastError());
}

namespace {

__global__ void mean_pool_rows_fp16_kernel(const __half* __restrict__ x, __half* __restrict__ out,
                                           std::int32_t rows, std::int32_t dim) {
  const std::int32_t c = static_cast<std::int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= dim) return;
  float acc = 0.0f;
  std::int32_t valid = 0;
  for (std::int32_t r = 0; r < rows; ++r) {
    const float v = __half2float(x[static_cast<std::int64_t>(r) * dim + c]);
    if (isfinite(v)) {
      acc += v;
      ++valid;
    }
  }
  out[c] = __float2half(valid > 0 ? (acc / static_cast<float>(valid)) : 0.0f);
}

__global__ void downsample_spatial_grid_fp16_kernel(const __half* __restrict__ x,
                                                    __half* __restrict__ out, std::int32_t lat_h,
                                                    std::int32_t lat_w, std::int32_t grid_h,
                                                    std::int32_t grid_w, std::int32_t dim) {
  const std::int32_t cell = static_cast<std::int32_t>(blockIdx.y);
  const std::int32_t c = static_cast<std::int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (cell >= grid_h * grid_w || c >= dim) return;

  const std::int32_t gy = cell / grid_w;
  const std::int32_t gx = cell % grid_w;

  const std::int32_t y0 = (gy * lat_h) / grid_h;
  const std::int32_t y1 = max(y0 + 1, ((gy + 1) * lat_h) / grid_h);
  const std::int32_t x0 = (gx * lat_w) / grid_w;
  const std::int32_t x1 = max(x0 + 1, ((gx + 1) * lat_w) / grid_w);

  float acc = 0.0f;
  std::int32_t cnt = 0;
  for (std::int32_t y = y0; y < y1 && y < lat_h; ++y) {
    for (std::int32_t xx = x0; xx < x1 && xx < lat_w; ++xx) {
      const std::int64_t row = static_cast<std::int64_t>(y) * lat_w + xx;
      const float v = __half2float(x[row * dim + c]);
      if (isfinite(v)) {
        acc += v;
        ++cnt;
      }
    }
  }
  out[static_cast<std::int64_t>(cell) * dim + c] =
      __float2half(cnt > 0 ? (acc / static_cast<float>(cnt)) : 0.0f);
}

__global__ void steer_residual_fp16_kernel(__half* __restrict__ x,
                                           const float* __restrict__ unit_dir,
                                           std::int32_t lat_h, std::int32_t lat_w,
                                           std::int32_t dim, float strength, bool ablate,
                                           bool apply_image, bool apply_text, float box_x0,
                                           float box_y0, float box_x1, float box_y1) {
  const std::int32_t row = static_cast<std::int32_t>(blockIdx.x);
  const std::int32_t img_len = lat_h * lat_w;

  if (row < img_len) {
    if (!apply_image) return;
    const std::int32_t iy = row / lat_w;
    const std::int32_t ix = row % lat_w;
    const float cx = (static_cast<float>(ix) + 0.5f) / static_cast<float>(lat_w);
    const float cy = (static_cast<float>(iy) + 0.5f) / static_cast<float>(lat_h);
    if (cx < box_x0 || cx > box_x1 || cy < box_y0 || cy > box_y1) return;
  } else {
    if (!apply_text) return;
  }

  __half* xr = x + static_cast<std::int64_t>(row) * dim;

  float sq = 0.0f;
  float dot = 0.0f;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    const float v = __half2float(xr[c]);
    sq += v * v;
    dot += v * unit_dir[c];
  }
  sq = block_reduce_sum(sq);
  __syncthreads();
  dot = block_reduce_sum(dot);

  __shared__ float s_scale;
  if (threadIdx.x == 0) {
    if (ablate) {
      s_scale = -strength * dot;
    } else {
      const float rms = sqrtf(sq / static_cast<float>(dim) + 1e-6f);
      s_scale = strength * rms;
    }
  }
  __syncthreads();
  const float coeff = s_scale;

  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    const float v = __half2float(xr[c]) + coeff * unit_dir[c];
    xr[c] = __float2half(v);
  }
}

}  // namespace

void cfg_combine_fp32(const float* cond, const float* uncond, float guidance_scale, float* out,
                      std::int64_t n, cudaStream_t stream) {
  cfg_combine_kernel<<<div_up(n, 256), 256, 0, stream>>>(cond, uncond, guidance_scale, out, n);
  QWEDIT_CUDA_CHECK(cudaGetLastError());
}

void mean_pool_rows_fp16(const __half* x, __half* out, std::int32_t rows, std::int32_t dim,
                         cudaStream_t stream) {
  if (rows <= 0 || dim <= 0) return;
  mean_pool_rows_fp16_kernel<<<div_up(dim, 256), 256, 0, stream>>>(x, out, rows, dim);
  QWEDIT_CUDA_CHECK(cudaGetLastError());
}

void downsample_spatial_grid_fp16(const __half* x, __half* out, std::int32_t lat_h,
                                  std::int32_t lat_w, std::int32_t grid_h, std::int32_t grid_w,
                                  std::int32_t dim, cudaStream_t stream) {
  if (lat_h <= 0 || lat_w <= 0 || grid_h <= 0 || grid_w <= 0 || dim <= 0) return;
  dim3 grid(static_cast<unsigned>(div_up(dim, 256)), static_cast<unsigned>(grid_h * grid_w));
  downsample_spatial_grid_fp16_kernel<<<grid, 256, 0, stream>>>(x, out, lat_h, lat_w, grid_h,
                                                                grid_w, dim);
  QWEDIT_CUDA_CHECK(cudaGetLastError());
}

void steer_residual_fp16(__half* x, const float* unit_dir, std::int32_t lat_h, std::int32_t lat_w,
                         std::int32_t text_len, std::int32_t dim, float strength, bool ablate,
                         bool apply_image, bool apply_text, float box_x0, float box_y0,
                         float box_x1, float box_y1, cudaStream_t stream) {
  const std::int32_t seq_len = lat_h * lat_w + text_len;
  if (seq_len <= 0 || dim <= 0 || (!apply_image && !apply_text) || std::abs(strength) < 1e-7f) {
    return;
  }
  steer_residual_fp16_kernel<<<static_cast<unsigned>(seq_len), 256, 0, stream>>>(
      x, unit_dir, lat_h, lat_w, dim, strength, ablate, apply_image, apply_text, box_x0, box_y0,
      box_x1, box_y1);
  QWEDIT_CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwedit::kernels
