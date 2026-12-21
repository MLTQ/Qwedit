#pragma once

#include "core/device.h"
#include "core/qpack.h"
#include "models/moss/config.h"
#include "qwedit/types.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace qwedit::moss {

// Resident FP32 Flux2 VAE decoder (~135 MiB weights) with automatic tiled decode
// (tile_lat = 36, overlap = 4 -> 576x576 tiles, 64px linear feathering) so even 1024^2
// and 2048^2 images stay inside a ~440 MiB shared workspace.
class Flux2VaeDecoder {
 public:
  Flux2VaeDecoder(core::DeviceContext* ctx, const Flux2VaeConfig& cfg);
  ~Flux2VaeDecoder();

  void load(const std::filesystem::path& qpack_path);
  void unload();
  [[nodiscard]] bool is_loaded() const noexcept { return loaded_; }
  [[nodiscard]] std::size_t weight_bytes() const noexcept { return gpu_weights_.bytes(); }
  [[nodiscard]] std::size_t required_workspace_bytes() const noexcept;

  // Decodes patchified latents [128, lat_h, lat_w] FP32 on GPU into packed RGB8 ImageData
  // of size (lat_w * 16) x (lat_h * 16).
  ImageData decode(const float* latents_gpu, std::int32_t lat_h, std::int32_t lat_w,
                   void* workspace, std::size_t workspace_bytes);

 private:
  struct ConvRef {
    std::size_t w_off = 0;
    std::size_t b_off = 0;
    std::int32_t c_out = 0;
    std::int32_t c_in = 0;
    std::int32_t k = 3;
  };
  struct NormRef {
    std::size_t w_off = 0;
    std::size_t b_off = 0;
  };
  struct ResnetRef {
    NormRef norm1, norm2;
    ConvRef conv1, conv2;
    bool has_shortcut = false;
    ConvRef shortcut;
  };
  struct AttnRef {
    NormRef group_norm;
    ConvRef to_q, to_k, to_v, to_out;
  };
  struct UpBlockRef {
    std::vector<ResnetRef> resnets;
    bool has_upsampler = false;
    ConvRef upsampler;
  };

  const float* fp32(std::size_t off) const noexcept {
    return reinterpret_cast<const float*>(gpu_weights_.as<std::uint8_t>() + off);
  }

  void run_resnet(const ResnetRef& r, const float* in, float* out, float* tmp, float* col,
                  std::size_t col_bytes, std::int32_t H, std::int32_t W);

  // Decodes a single unpatchified tile [32, 2*tile_h, 2*tile_w] into CHW FP32 [3, 16*tile_h, 16*tile_w] on CPU.
  void decode_tile_to_host(const float* lat_tile_gpu, std::int32_t tile_h, std::int32_t tile_w,
                           void* workspace, std::size_t workspace_bytes,
                           std::vector<float>& out_chw_host);

  core::DeviceContext* ctx_ = nullptr;
  Flux2VaeConfig cfg_;
  core::DeviceBuffer gpu_weights_;

  std::size_t bn_mean_off_ = 0;
  std::size_t bn_var_off_ = 0;
  ConvRef post_quant_conv_;
  ConvRef conv_in_;
  ResnetRef mid_res0_, mid_res1_;
  bool has_mid_attn_ = true;
  AttnRef mid_attn_;
  std::vector<UpBlockRef> up_blocks_;
  NormRef conv_norm_out_;
  ConvRef conv_out_;

  bool loaded_ = false;
};

}  // namespace qwedit::moss
