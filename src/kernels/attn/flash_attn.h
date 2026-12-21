#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace qwedit::kernels {

// Memory-efficient O(N) tiled FlashAttention on sm_75+.
//   Q:   [seq_len, num_q_heads, head_dim]  (FP16)
//   K:   [seq_len, num_kv_heads, head_dim] (FP16)
//   V:   [seq_len, num_kv_heads, head_dim] (FP16)
//   Out: [seq_len, num_q_heads, head_dim]  (FP16)
// Uses FP16 Tensor Core WMMA (FP32 accumulate) for head_dim == 128, and a general
// online-softmax FP32 kernel for arbitrary head_dim (e.g. 256 for Qwen3.5).
void flash_attention_fp16(const __half* q, const __half* k, const __half* v, __half* out,
                          std::int32_t seq_len, std::int32_t num_q_heads,
                          std::int32_t num_kv_heads, std::int32_t head_dim, bool causal,
                          cudaStream_t stream);

}  // namespace qwedit::kernels
