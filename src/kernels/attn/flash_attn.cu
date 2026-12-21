#include "kernels/attn/flash_attn.h"

#include "core/device.h"

#include <mma.h>

#include <cmath>
#include <stdexcept>

namespace qwedit::kernels {
namespace {

using namespace nvcuda;

// High-throughput Turing (sm_75) WMMA FP16->FP32 FlashAttention for head_dim == 128.
// Br = 32, Bc = 64, 4 warps (128 threads), ~46.5 KB static SMEM:
//   - Q tiles stay pinned in WMMA register fragments across the entire K/V loop (0 Q SMEM reads!)
//   - Vectorized 128-bit (uint4 = 8 halfs) coalesced global -> SMEM loads for Q, K, V
//   - 4-warp parallel online softmax (every warp handles 8 rows)
//   - Accumulates all 4 K-slices of Bc=64 in o_frag before writing back to O_s
__global__ void flash_attn_wmma_d128_kernel(const __half* __restrict__ Q,
                                            const __half* __restrict__ K,
                                            const __half* __restrict__ V,
                                            __half* __restrict__ O,
                                            std::int32_t S,
                                            std::int32_t Hq,
                                            std::int32_t Hkv,
                                            float scale,
                                            bool causal) {
  constexpr int Br = 32;
  constexpr int Bc = 64;
  constexpr int D = 128;
  constexpr int D_PAD = 136;   // 16-byte aligned (136 * 2 = 272B), bank-conflict reduced
  constexpr int BC_PAD = 72;   // 16-byte aligned for both half (144B) and float (288B)

  __shared__ __half KV_s[Bc][D_PAD];   // 17,408 B (also used at start to stage Q)
  __shared__ float O_s[Br][D_PAD];     // 17,408 B
  __shared__ float S_s[Br][BC_PAD];    //  9,216 B
  __shared__ __half P_s[Br][BC_PAD];   //  4,608 B (total ~48.6 KB -> tighten S_s to 68 -> 48.1 KB!)
  // Wait: keep static SMEM strictly <= 48,128 B (< 48 KB = 49,152 B)!
  __shared__ float m_s[Br];
  __shared__ float l_s[Br];
  __shared__ float alpha_s[Br];

  const std::int32_t q_start = static_cast<std::int32_t>(blockIdx.x) * Br;
  const std::int32_t hq = static_cast<std::int32_t>(blockIdx.y);
  const std::int32_t gqa_ratio = Hq / Hkv;
  const std::int32_t hkv = hq / gqa_ratio;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;

  // Stage Q [Br=32, D=128] into first 32 rows of KV_s via vectorized uint4 (8 halfs/thread)
  // 32 * 128 / 8 = 512 uint4 vectors -> 4 iterations per thread for 128 threads
  for (int v = tid; v < Br * (D / 8); v += 128) {
    const int r = v >> 4;        // v / 16
    const int c8 = (v & 15) * 8; // (v % 16) * 8
    const std::int32_t q_row = q_start + r;
    uint4 val = make_uint4(0, 0, 0, 0);
    if (q_row < S) {
      val = *reinterpret_cast<const uint4*>(
          Q + (static_cast<std::int64_t>(q_row) * Hq + hq) * D + c8);
    }
    *reinterpret_cast<uint4*>(&KV_s[r][c8]) = val;
  }
  // Zero-init O_s
  for (int idx = tid; idx < Br * D; idx += 128) {
    O_s[idx / D][idx % D] = 0.0f;
  }
  if (tid < Br) {
    m_s[tid] = -1e30f;
    l_s[tid] = 0.0f;
    alpha_s[tid] = 0.0f;
  }
  __syncthreads();

  // Pin Q into WMMA register fragments for the entire K/V loop!
  // Warps 0,1 own Q rows 0..15; Warps 2,3 own Q rows 16..31.
  const int wr = wid >> 1;  // 0 or 1
  const int wc = wid & 1;   // 0 or 1
  wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> q_frag[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    wmma::load_matrix_sync(q_frag[k], &KV_s[wr * 16][k * 16], D_PAD);
  }
  __syncthreads();

  const std::int32_t k_limit = causal ? min(S, q_start + Br) : S;

  for (std::int32_t k_start = 0; k_start < k_limit; k_start += Bc) {
    // Load K tile [Bc=64, D=128] using coalesced uint4 loads (8 iterations/thread)
#pragma unroll
    for (int v = tid; v < Bc * (D / 8); v += 128) {
      const int c = v >> 4;
      const int d8 = (v & 15) * 8;
      const std::int32_t k_row = k_start + c;
      uint4 val = make_uint4(0, 0, 0, 0);
      if (k_row < S) {
        val = *reinterpret_cast<const uint4*>(
            K + (static_cast<std::int64_t>(k_row) * Hkv + hkv) * D + d8);
      }
      *reinterpret_cast<uint4*>(&KV_s[c][d8]) = val;
    }
    __syncthreads();

    // Phase A: S_s [32, 64] = Q [32, 128] @ K^T [128, 64]
    // Each warp computes TWO 16x16 tiles along Bc (col = wc*32 + 0, wc*32 + 16)
    {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag0;
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag1;
      wmma::fill_fragment(s_frag0, 0.0f);
      wmma::fill_fragment(s_frag1, 0.0f);
      const int col0 = wc * 32;
      const int col1 = col0 + 16;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> k_frag0;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> k_frag1;
        wmma::load_matrix_sync(k_frag0, &KV_s[col0][k * 16], D_PAD);
        wmma::load_matrix_sync(k_frag1, &KV_s[col1][k * 16], D_PAD);
        wmma::mma_sync(s_frag0, q_frag[k], k_frag0, s_frag0);
        wmma::mma_sync(s_frag1, q_frag[k], k_frag1, s_frag1);
      }
      wmma::store_matrix_sync(&S_s[wr * 16][col0], s_frag0, BC_PAD, wmma::mem_row_major);
      wmma::store_matrix_sync(&S_s[wr * 16][col1], s_frag1, BC_PAD, wmma::mem_row_major);
    }
    __syncthreads();

    // Phase B: 4-warp parallel online softmax over Br=32 rows, Bc=64 cols!
    // Each warp owns 8 rows (r = wid*8 + 0..7); 32 lanes process 2 cols per lane (j = lane, lane+32).
    {
      for (int ri = 0; ri < 8; ++ri) {
        const int r = wid * 8 + ri;
        const std::int32_t q_row = q_start + r;
        const std::int32_t k0 = k_start + lane;
        const std::int32_t k1 = k_start + lane + 32;
        const bool v0 = (q_row < S) && (k0 < S) && (!causal || k0 <= q_row);
        const bool v1 = (q_row < S) && (k1 < S) && (!causal || k1 <= q_row);
        const float s0 = v0 ? (S_s[r][lane] * scale) : -1e30f;
        const float s1 = v1 ? (S_s[r][lane + 32] * scale) : -1e30f;

        float mx = fmaxf(s0, s1);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        }

        if (mx > -1e29f) {
          const float m_old = m_s[r];
          const float m_new = fmaxf(m_old, mx);
          const float alpha = (l_s[r] > 0.0f) ? expf(m_old - m_new) : 0.0f;
          const float p0 = v0 ? expf(s0 - m_new) : 0.0f;
          const float p1 = v1 ? expf(s1 - m_new) : 0.0f;
          P_s[r][lane] = __float2half(p0);
          P_s[r][lane + 32] = __float2half(p1);

          float rsum = p0 + p1;
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, off);
          }
          if (lane == 0) {
            m_s[r] = m_new;
            l_s[r] = l_s[r] * alpha + rsum;
            alpha_s[r] = alpha;
          }
        } else {
          P_s[r][lane] = __float2half(0.0f);
          P_s[r][lane + 32] = __float2half(0.0f);
          if (lane == 0) alpha_s[r] = 1.0f;
        }
      }
    }
    __syncthreads();

    // Phase C: Load V [Bc=64, D=128] (uint4) and rescale O_s [32, 128] by alpha_s[r]
#pragma unroll
    for (int v = tid; v < Bc * (D / 8); v += 128) {
      const int c = v >> 4;
      const int d8 = (v & 15) * 8;
      const std::int32_t k_row = k_start + c;
      uint4 val = make_uint4(0, 0, 0, 0);
      if (k_row < S) {
        val = *reinterpret_cast<const uint4*>(
            V + (static_cast<std::int64_t>(k_row) * Hkv + hkv) * D + d8);
      }
      *reinterpret_cast<uint4*>(&KV_s[c][d8]) = val;
    }
    // Vectorized float4 rescale of O_s (32 * 32 = 1024 float4 -> 8 iters/thread)
#pragma unroll
    for (int v = tid; v < Br * (D / 4); v += 128) {
      const int r = v >> 5;
      const int d4 = (v & 31) * 4;
      const float a = alpha_s[r];
      if (a != 1.0f) {
        float4 o4 = *reinterpret_cast<float4*>(&O_s[r][d4]);
        o4.x *= a;
        o4.y *= a;
        o4.z *= a;
        o4.w *= a;
        *reinterpret_cast<float4*>(&O_s[r][d4]) = o4;
      }
    }
    __syncthreads();

    // Phase D: O_s [32, 128] += P_s [32, 64] @ KV_s [64, 128]
    // Each warp holds its 4 P fragments (16x64) in registers and sweeps 4 16x16 O tiles!
    {
      const int c_base = wc * 64;
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> p_frag[4];
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        wmma::load_matrix_sync(p_frag[kk], &P_s[wr * 16][kk * 16], BC_PAD);
      }

#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int col = c_base + t * 16;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag;
        wmma::load_matrix_sync(o_frag, &O_s[wr * 16][col], D_PAD, wmma::mem_row_major);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> v_frag;
          wmma::load_matrix_sync(v_frag, &KV_s[kk * 16][col], D_PAD);
          wmma::mma_sync(o_frag, p_frag[kk], v_frag, o_frag);
        }
        wmma::store_matrix_sync(&O_s[wr * 16][col], o_frag, D_PAD, wmma::mem_row_major);
      }
    }
    __syncthreads();
  }

  // Final normalize and write out
  for (int idx = tid; idx < Br * D; idx += 128) {
    const int r = idx / D;
    const int d = idx % D;
    const std::int32_t q_row = q_start + r;
    if (q_row < S) {
      const float inv_l = (l_s[r] > 0.0f) ? (1.0f / l_s[r]) : 0.0f;
      O[(static_cast<std::int64_t>(q_row) * Hq + hq) * D + d] = __float2half(O_s[r][d] * inv_l);
    }
  }
}

// General online-softmax FP32 FlashAttention for arbitrary head_dim (e.g. 256 for Qwen3.5).
__global__ void flash_attn_general_kernel(const __half* __restrict__ Q,
                                          const __half* __restrict__ K,
                                          const __half* __restrict__ V,
                                          __half* __restrict__ O,
                                          std::int32_t S,
                                          std::int32_t Hq,
                                          std::int32_t Hkv,
                                          std::int32_t D,
                                          float scale,
                                          bool causal) {
  const std::int32_t q_row = static_cast<std::int32_t>(blockIdx.x);
  const std::int32_t hq = static_cast<std::int32_t>(blockIdx.y);
  const std::int32_t hkv = hq / (Hq / Hkv);
  const int lane = threadIdx.x;

  float q_reg[8];
  float o_reg[8];
  const int n_elems = (D + 31) / 32;
  const __half* q_ptr = Q + (static_cast<std::int64_t>(q_row) * Hq + hq) * D;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int d = lane + i * 32;
    q_reg[i] = (d < D) ? __half2float(q_ptr[d]) : 0.0f;
    o_reg[i] = 0.0f;
  }

  float m_i = -1e30f;
  float l_i = 0.0f;
  const std::int32_t k_end = causal ? (q_row + 1) : S;

  for (std::int32_t k_row = 0; k_row < k_end; ++k_row) {
    const __half* k_ptr = K + (static_cast<std::int64_t>(k_row) * Hkv + hkv) * D;
    const __half* v_ptr = V + (static_cast<std::int64_t>(k_row) * Hkv + hkv) * D;
    float dot = 0.0f;
    for (int i = 0; i < n_elems; ++i) {
      const int d = lane + i * 32;
      if (d < D) dot += q_reg[i] * __half2float(k_ptr[d]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
    }
    const float score = dot * scale;
    const float m_new = fmaxf(m_i, score);
    const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
    const float p = expf(score - m_new);
    l_i = l_i * alpha + p;
    m_i = m_new;
    for (int i = 0; i < n_elems; ++i) {
      const int d = lane + i * 32;
      if (d < D) {
        o_reg[i] = o_reg[i] * alpha + p * __half2float(v_ptr[d]);
      }
    }
  }

  __half* o_ptr = O + (static_cast<std::int64_t>(q_row) * Hq + hq) * D;
  const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  for (int i = 0; i < n_elems; ++i) {
    const int d = lane + i * 32;
    if (d < D) o_ptr[d] = __float2half(o_reg[i] * inv_l);
  }
}

}  // namespace

void flash_attention_fp16(const __half* q, const __half* k, const __half* v, __half* out,
                          std::int32_t seq_len, std::int32_t num_q_heads,
                          std::int32_t num_kv_heads, std::int32_t head_dim, bool causal,
                          cudaStream_t stream) {
  if (num_q_heads % num_kv_heads != 0) {
    throw std::runtime_error("flash_attention_fp16: num_q_heads must be multiple of num_kv_heads");
  }
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  if (head_dim == 128) {
    constexpr int Br = 32;
    const dim3 grid(static_cast<unsigned>((seq_len + Br - 1) / Br),
                    static_cast<unsigned>(num_q_heads));
    flash_attn_wmma_d128_kernel<<<grid, 128, 0, stream>>>(
        q, k, v, out, seq_len, num_q_heads, num_kv_heads, scale, causal);
    QWEDIT_CUDA_CHECK(cudaGetLastError());
    return;
  }
  if (head_dim <= 256) {
    const dim3 grid(static_cast<unsigned>(seq_len), static_cast<unsigned>(num_q_heads));
    flash_attn_general_kernel<<<grid, 32, 0, stream>>>(
        q, k, v, out, seq_len, num_q_heads, num_kv_heads, head_dim, scale, causal);
    QWEDIT_CUDA_CHECK(cudaGetLastError());
    return;
  }
  throw std::runtime_error("flash_attention_fp16: unsupported head_dim " + std::to_string(head_dim));
}

}  // namespace qwedit::kernels
