#pragma once

#include "core/device.h"
#include "core/qpack.h"
#include "kernels/common/gemm.h"
#include "models/moss/config.h"

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <unordered_set>
#include <vector>

namespace qwedit::moss {

struct DiTSteerOp {
  const float* unit_dir_gpu = nullptr;  // [dim] FP32 unit vector on GPU
  float strength = 0.0f;
  bool ablate = false;
  std::int32_t layer_min = 14;
  std::int32_t layer_max = 28;
  bool apply_image = true;
  bool apply_text = false;
  float box_x0 = 0.0f;
  float box_y0 = 0.0f;
  float box_x1 = 1.0f;
  float box_y1 = 1.0f;
};

struct DiTTapCapture {
  const std::int32_t* tap_layers = nullptr;  // Layer indices [num_taps]
  std::int32_t num_taps = 0;
  __half* taps_out_gpu = nullptr;            // [num_taps, dim] FP16 mean-pooled image tokens
  std::int32_t spatial_layer = -1;           // e.g. 22 (negative = disabled)
  std::int32_t spatial_grid_h = 0;           // e.g. 16
  std::int32_t spatial_grid_w = 0;           // e.g. 16
  __half* spatial_grid_out_gpu = nullptr;    // [grid_h * grid_w, dim] FP16
};

// 100% GPU-resident quantized MOSSImageTransformer (5.08B params, 42 single-stream layers).
// Zero PCIe traffic during denoising. Uses shared GPU scratch workspace for activations &
// per-matrix FP16 dequantization -> cuBLAS FP16 Tensor Core GEMM + WMMA FlashAttention.
class MossDiT {
 public:
  MossDiT(core::DeviceContext* ctx, const MossDiTConfig& cfg);
  ~MossDiT();

  void load(const std::filesystem::path& qpack_path,
            const std::filesystem::path& lora_qpack_path = {});
  void unload();
  [[nodiscard]] bool is_loaded() const noexcept { return loaded_; }
  [[nodiscard]] std::size_t weight_bytes() const noexcept {
    return gpu_weights_.bytes() + gpu_lora_.bytes();
  }

  [[nodiscard]] std::size_t required_workspace_bytes(std::int32_t lat_h, std::int32_t lat_w,
                                                     std::int32_t text_len) const noexcept;

  // Precomputes refined text tokens (`text_embedder` = linear + 2 _TextBlocks) ONCE per prompt
  // before the denoising loop. Writes [text_len, dim] FP16 to `refined_text_out`.
  void prepare_text(const __half* context_gpu, std::int32_t text_len, const __half* rope_text,
                    __half* refined_text_out, void* workspace, std::size_t workspace_bytes);

  // Single denoising forward pass:
  //   latents_fp32:   [latent_channels, lat_h, lat_w] FP32
  //   timestep:       scalar float (e.g. sigma * 1000)
  //   refined_text:   [text_len, dim] FP16 (from prepare_text)
  //   rope_full:      [lat_h * lat_w + text_len, head_dim] FP16
  //   pred_out_fp32:  [latent_channels, lat_h, lat_w] FP32
  void forward(const float* latents_fp32, std::int32_t lat_h, std::int32_t lat_w, float timestep,
               const __half* refined_text, std::int32_t text_len, const __half* rope_full,
               const std::unordered_set<std::int32_t>& skip_layers, float* pred_out_fp32,
               void* workspace, std::size_t workspace_bytes,
               const DiTTapCapture* tap_cap = nullptr,
               const std::vector<DiTSteerOp>* steer_ops = nullptr);

 private:
  struct MatRef {
    core::DType dtype = core::DType::FP16;
    std::int32_t rows = 0;
    std::int32_t cols = 0;
    std::size_t data_off = 0;
    std::size_t scale_off = 0;
    std::size_t bias_off = 0;
    bool has_bias = false;
  };

  struct VecRef {
    std::size_t off = 0;
  };

  struct TextBlockRefs {
    VecRef norm1, norm2, q_norm, k_norm;
    MatRef qkv, proj, ffn_gate, ffn_up, ffn_down;
  };

  struct LoraRef {
    std::size_t down_off = 0;
    std::size_t up_off = 0;
    std::int32_t rank = 0;
    float eff_scale = 0.0f;
  };

  struct BlockRefs {
    VecRef norm1, norm2, q_norm, k_norm;
    MatRef q, k, v, o, ffn_up_gate, ffn_down;
    LoraRef lora_q, lora_k, lora_v, lora_o, lora_ffn_up_gate, lora_ffn_down;
  };

  kernels::QuantMatrixView view(const MatRef& m) const noexcept;
  kernels::LoraView lora_view(const LoraRef& lr) const noexcept;
  const __half* half_ptr(const VecRef& v) const noexcept;
  const float* fp32_ptr(const VecRef& v) const noexcept;

  core::DeviceContext* ctx_ = nullptr;
  MossDiTConfig cfg_;
  core::DeviceBuffer gpu_weights_;
  core::DeviceBuffer gpu_lora_;
  std::int32_t max_lora_rank_ = 0;

  MatRef video_embedder_;
  MatRef text_proj_;
  TextBlockRefs text_blocks_[2];

  // Timestep/modulation layers kept in FP32 for exact parity with pipeline_moss_image.py
  VecRef time_fc1_w_, time_fc1_b_, time_fc2_w_, time_fc2_b_;
  VecRef shared_mod_w_, shared_mod_b_;
  VecRef head_mod_w_, head_mod_b_;

  std::vector<BlockRefs> blocks_;
  VecRef final_norm_video_;
  MatRef final_linear_video_;

  bool loaded_ = false;
};

}  // namespace qwedit::moss
