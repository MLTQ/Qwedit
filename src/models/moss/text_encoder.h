#pragma once

#include "core/device.h"
#include "core/qpack.h"
#include "kernels/common/gemm.h"
#include "models/moss/config.h"

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace qwedit::moss {

// Double-buffered PCIe layer-streaming Qwen3.5-9B text encoder.
// Keeps 0 B persistent GPU VRAM; layers live in pinned host RAM and stream asynchronously
// through two ~115 MiB ping-pong slots inside the shared GPU scratch workspace.
class Qwen35TextEncoder {
 public:
  Qwen35TextEncoder(core::DeviceContext* ctx, const Qwen35TextConfig& cfg);
  ~Qwen35TextEncoder();

  void load(const std::filesystem::path& qpack_path);
  void unload();
  [[nodiscard]] bool is_loaded() const noexcept { return loaded_; }

  [[nodiscard]] std::size_t max_layer_bytes() const noexcept { return max_layer_bytes_; }
  [[nodiscard]] std::size_t required_workspace_bytes(std::int32_t max_seq_len) const noexcept;

  // Runs prefill on `token_ids` [T], writing FP16 hidden states [T, hidden_size] to `out_gpu`.
  // `workspace` must provide at least `required_workspace_bytes(T)` bytes on GPU.
  void encode(const std::vector<std::int32_t>& token_ids, __half* out_gpu, void* workspace,
              std::size_t workspace_bytes);

 private:
  struct TensorSlice {
    core::DType dtype = core::DType::FP16;
    std::int32_t rows = 0;
    std::int32_t cols = 0;
    std::size_t data_off = 0;   // offset inside layer blob
    std::size_t scale_off = 0;  // offset inside layer blob
  };

  struct LayerLayout {
    bool is_full_attn = false;
    std::size_t host_offset = 0;
    std::size_t total_bytes = 0;

    TensorSlice input_norm;
    TensorSlice post_norm;
    TensorSlice mlp_gate;
    TensorSlice mlp_up;
    TensorSlice mlp_down;

    // Linear attention (GDN)
    TensorSlice gdn_qkv;
    TensorSlice gdn_z;
    TensorSlice gdn_a;
    TensorSlice gdn_b;
    TensorSlice gdn_out;
    TensorSlice gdn_conv_w;
    TensorSlice gdn_A_log;
    TensorSlice gdn_dt_bias;
    TensorSlice gdn_norm;

    // Full attention
    TensorSlice attn_q;
    TensorSlice attn_k;
    TensorSlice attn_v;
    TensorSlice attn_o;
    TensorSlice attn_q_norm;
    TensorSlice attn_k_norm;
  };

  core::DeviceContext* ctx_ = nullptr;
  Qwen35TextConfig cfg_;
  core::QPackFile qpack_;
  core::PinnedHostBuffer pinned_layers_;
  std::vector<LayerLayout> layers_;
  std::size_t max_layer_bytes_ = 0;

  // CPU mmap pointer to embed_tokens [vocab_size, hidden_size] FP16
  const __half* embed_tokens_cpu_ = nullptr;
  // Final norm weight [hidden_size] FP16 (only 8 KB, stored on host and copied with last layer)
  std::vector<__half> final_norm_cpu_;

  cudaEvent_t copy_done_[2] = {nullptr, nullptr};
  cudaEvent_t compute_done_[2] = {nullptr, nullptr};
  bool loaded_ = false;
};

}  // namespace qwedit::moss
