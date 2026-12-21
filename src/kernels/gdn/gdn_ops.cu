#include "kernels/gdn/gdn_ops.h"

#include "core/device.h"

#include <cmath>
#include <stdexcept>

namespace qwedit::kernels {
namespace {

__global__ void gdn_conv1d_silu_kernel(const __half* __restrict__ qkv,
                                       const float* __restrict__ conv_w,
                                       __half* __restrict__ out, std::int32_t T, std::int32_t C) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t total = static_cast<std::int64_t>(T) * C;
  if (idx >= total) return;

  const std::int32_t t = static_cast<std::int32_t>(idx / C);
  const std::int32_t c = static_cast<std::int32_t>(idx % C);
  const float* w = conv_w + static_cast<std::int64_t>(c) * 4;

  float acc = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const std::int32_t src_t = t - (3 - k);
    if (src_t >= 0) {
      acc += __half2float(qkv[static_cast<std::int64_t>(src_t) * C + c]) * w[k];
    }
  }
  const float silu = acc / (1.0f + expf(-acc));
  out[idx] = __float2half(silu);
}

// 1 block per V-head (Hv blocks), 128 threads/block (thread `j` owns column `j` of S[128, 128]
// — wait: S is [K_dim=128, V_dim=128], so if thread `v` owns column `v` of S (S[0..127][v]),
// then v_pred[v] = sum_k S[k][v] * k[k], delta[v] = (val[v] - v_pred[v]) * beta,
// S[k][v] = S[k][v] * decay + k[k] * delta[v], and out[v] = sum_k S[k][v] * q[k]!
// ZERO cross-thread reductions inside the inner recurrence loop!! Only 2 tiny warp reductions
// for L2 norm of q and k!)
__global__ void gdn_prefill_d128_kernel(const __half* __restrict__ qkv_silu,
                                        const float* __restrict__ a,
                                        const float* __restrict__ b,
                                        const float* __restrict__ A_log,
                                        const float* __restrict__ dt_bias,
                                        __half* __restrict__ core_out,
                                        std::int32_t T,
                                        std::int32_t Hk,
                                        std::int32_t Hv,
                                        float l2_eps) {
  constexpr int D = 128;
  const std::int32_t hv = static_cast<std::int32_t>(blockIdx.x);
  const std::int32_t hk = hv / (Hv / Hk);
  const int tid = threadIdx.x;  // 0..127 -> owns V-dimension `tid`

  const std::int32_t key_dim = Hk * D;
  const std::int32_t val_dim = Hv * D;
  const std::int32_t C = 2 * key_dim + val_dim;

  const float neg_exp_A = -expf(A_log[hv]);
  const float bias_h = dt_bias[hv];
  const float q_scale = rsqrtf(static_cast<float>(D));

  __shared__ float q_s[D];
  __shared__ float k_s[D];
  __shared__ float red_q[4];
  __shared__ float red_k[4];
  __shared__ float q_inv_norm;
  __shared__ float k_inv_norm;

  // S_col[k] holds S[k, tid] entirely in registers (128 floats/thread)!
  float S_col[D];
#pragma unroll
  for (int k = 0; k < D; ++k) S_col[k] = 0.0f;

  const int lane = tid & 31;
  const int wid = tid >> 5;

  for (std::int32_t t = 0; t < T; ++t) {
    const __half* row = qkv_silu + static_cast<std::int64_t>(t) * C;
    const float qv = __half2float(row[hk * D + tid]);
    const float kv = __half2float(row[key_dim + hk * D + tid]);
    const float vv = __half2float(row[2 * key_dim + hv * D + tid]);

    // L2 norms of q and k across 128 dims
    float sq = qv * qv;
    float sk = kv * kv;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
      sk += __shfl_down_sync(0xFFFFFFFFu, sk, off);
    }
    if (lane == 0) {
      red_q[wid] = sq;
      red_k[wid] = sk;
    }
    __syncthreads();
    if (tid == 0) {
      const float tot_q = red_q[0] + red_q[1] + red_q[2] + red_q[3];
      const float tot_k = red_k[0] + red_k[1] + red_k[2] + red_k[3];
      q_inv_norm = rsqrtf(tot_q + l2_eps) * q_scale;
      k_inv_norm = rsqrtf(tot_k + l2_eps);
    }
    __syncthreads();

    q_s[tid] = qv * q_inv_norm;
    k_s[tid] = kv * k_inv_norm;
    __syncthreads();

    const float a_val = a[static_cast<std::int64_t>(t) * Hv + hv] + bias_h;
    // Numerically stable softplus
    const float sp = (a_val > 20.0f) ? a_val : log1pf(expf(a_val));
    const float decay = expf(neg_exp_A * sp);
    const float b_val = b[static_cast<std::int64_t>(t) * Hv + hv];
    const float beta = 1.0f / (1.0f + expf(-b_val));

    // Step 1: decay S and compute v_pred = S^T @ k
    float v_pred = 0.0f;
#pragma unroll 8
    for (int k = 0; k < D; ++k) {
      const float s_dec = S_col[k] * decay;
      S_col[k] = s_dec;
      v_pred += s_dec * k_s[k];
    }

    // Step 2: delta update + readout out = S^T @ q
    const float delta = (vv - v_pred) * beta;
    float out_v = 0.0f;
#pragma unroll 8
    for (int k = 0; k < D; ++k) {
      const float s_new = S_col[k] + k_s[k] * delta;
      S_col[k] = s_new;
      out_v += s_new * q_s[k];
    }

    core_out[(static_cast<std::int64_t>(t) * Hv + hv) * D + tid] = __float2half(out_v);
    __syncthreads();
  }
}

__global__ void gdn_rmsnorm_gated_kernel(const __half* __restrict__ core,
                                         const __half* __restrict__ z,
                                         const float* __restrict__ w,
                                         __half* __restrict__ out,
                                         std::int32_t rows,
                                         std::int32_t D,
                                         float eps) {
  // 1 warp per row
  const std::int32_t row =
      (static_cast<std::int32_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (row >= rows) return;

  const __half* cptr = core + static_cast<std::int64_t>(row) * D;
  const __half* zptr = z + static_cast<std::int64_t>(row) * D;
  __half* optr = out + static_cast<std::int64_t>(row) * D;

  float sq = 0.0f;
  for (int d = lane; d < D; d += 32) {
    const float v = __half2float(cptr[d]);
    sq += v * v;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
  }
  const float inv_rms = rsqrtf(sq / static_cast<float>(D) + eps);

  for (int d = lane; d < D; d += 32) {
    const float normed = __half2float(cptr[d]) * inv_rms * w[d];
    const float gv = __half2float(zptr[d]);
    const float silu_g = gv / (1.0f + expf(-gv));
    optr[d] = __float2half(normed * silu_g);
  }
}

}  // namespace

void gdn_conv1d_silu_fp16(const __half* qkv, const float* conv_w, __half* out, std::int32_t T,
                          std::int32_t C, cudaStream_t stream) {
  const std::int64_t total = static_cast<std::int64_t>(T) * C;
  constexpr int kThreads = 256;
  const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
  gdn_conv1d_silu_kernel<<<blocks, kThreads, 0, stream>>>(qkv, conv_w, out, T, C);
  QWEDIT_CUDA_CHECK(cudaGetLastError());
}

void gdn_prefill_fp16(const __half* qkv_silu, const float* a, const float* b, const float* A_log,
                      const float* dt_bias, __half* core_out, std::int32_t T, std::int32_t Hk,
                      std::int32_t Hv, std::int32_t D, float l2_eps, cudaStream_t stream) {
  if (D != 128) throw std::runtime_error("gdn_prefill_fp16: only D=128 supported");
  gdn_prefill_d128_kernel<<<Hv, 128, 0, stream>>>(
      qkv_silu, a, b, A_log, dt_bias, core_out, T, Hk, Hv, l2_eps);
  QWEDIT_CUDA_CHECK(cudaGetLastError());
}

void gdn_rmsnorm_gated_fp16(const __half* core, const __half* z, const float* w, __half* out,
                            std::int32_t rows, std::int32_t D, float eps, cudaStream_t stream) {
  constexpr int kWarps = 8;
  const int blocks = (rows + kWarps - 1) / kWarps;
  gdn_rmsnorm_gated_kernel<<<blocks, kWarps * 32, 0, stream>>>(core, z, w, out, rows, D, eps);
  QWEDIT_CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwedit::kernels
