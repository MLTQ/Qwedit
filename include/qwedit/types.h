#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace qwedit {

struct ImageData {
  std::int32_t width = 0;
  std::int32_t height = 0;
  std::int32_t channels = 3;  // 3 = RGB, 4 = RGBA (for Qwen-Image-2.1)
  std::vector<std::uint8_t> pixels;

  [[nodiscard]] bool empty() const noexcept {
    return width <= 0 || height <= 0 || pixels.empty();
  }
};

struct GenerateRequest {
  std::string prompt;
  std::string negative_prompt;
  std::int32_t width = 1024;
  std::int32_t height = 1024;
  std::int32_t steps = 0;          // 0 = use model manifest default (e.g. 4 for MOSS 4-step)
  float guidance_scale = -1.0f;    // <0 = use model manifest default (e.g. 1.0 for 4-step)
  float shift = -1.0f;             // <0 = use model manifest default (e.g. 5.0 for MOSS)
  std::uint64_t seed = 0;          // 0 = random seed unless seed_specified is true
  bool seed_specified = false;
  std::vector<std::int32_t> uncond_skip_layers;  // e.g. {22} for CFG>1 MOSS
  std::vector<ImageData> reference_images;       // For edit-capable models / Qwen-Image-2.1
  bool rgba = false;                             // Request native alpha if model supports it
  float strength = 0.75f;                        // For img2img strength when editing without edit LoRA
};

struct ProgressEvent {
  std::string stage;  // "encode", "denoise", "decode", "done"
  std::int32_t step = 0;
  std::int32_t total_steps = 0;
  double elapsed_ms = 0.0;
  std::string message;
};

using ProgressCallback = std::function<bool(const ProgressEvent&)>;  // return false to cancel

struct GenerateResult {
  ImageData image;
  std::uint64_t seed = 0;
  std::int32_t steps_used = 0;
  double encode_ms = 0.0;
  double denoise_ms = 0.0;
  double decode_ms = 0.0;
  double total_ms = 0.0;
  std::size_t peak_vram_bytes = 0;
};

struct GpuDeviceInfo {
  std::int32_t device_index = 0;
  std::string device_name;
  int sm_major = 0;
  int sm_minor = 0;
  std::size_t total_bytes = 0;
  std::size_t free_bytes = 0;
  std::size_t used_bytes = 0;
};

struct VramStats {
  std::int32_t device_index = 0;
  std::string device_name;
  std::size_t total_bytes = 0;
  std::size_t free_bytes = 0;
  std::size_t used_bytes = 0;
  std::size_t engine_bytes = 0;
  bool loaded = false;
  std::string model_id;
  std::string model_family;
  std::string quant_mode;
  std::int32_t default_steps = 4;
  float default_guidance = 1.0f;
};

struct AutobraneSteerLock {
  std::string id;
  std::string label;
  std::vector<float> direction;  // Unit vector [H] (3072 for MOSS DiT)
  float strength = 0.0f;         // Excitation: signed; Ablation: [0..1.5]
  bool ablate = false;           // Orthogonal directional ablation vs RMS-matched excitation
  std::int32_t layer_min = 14;   // Inclusive DiT layer band
  std::int32_t layer_max = 28;
  bool apply_image = true;       // Steer image patch tokens x[0 : img_len]
  bool apply_text = false;       // Optionally also steer text tokens x[img_len :]
  float box_x0 = 0.0f;           // Normalized spatial box [0..1] for localized sculpting
  float box_y0 = 0.0f;
  float box_x1 = 1.0f;
  float box_y1 = 1.0f;
  float sigma_min = 0.0f;        // Optional denoising sigma window [sigma_min, sigma_max]
  float sigma_max = 2.0f;
};

struct AutobraneStepFrame {
  std::int32_t step_index = 0;
  std::int32_t total_steps = 0;
  float sigma = 0.0f;
  float timestep = 0.0f;
  std::vector<std::uint16_t> taps_fp16;  // [num_taps * hidden_dim] raw IEEE-754 FP16 bits
};

struct AutobraneRunSnapshot {
  std::uint64_t run_id = 0;
  std::string prompt;
  std::string negative_prompt;
  std::string image_path;
  std::uint64_t seed = 0;
  std::int32_t width = 0;
  std::int32_t height = 0;
  std::int32_t hidden_dim = 0;
  std::int32_t num_layers = 0;
  std::vector<std::int32_t> tap_layers;           // e.g. {3, 9, 15, 21, 22, 27, 33, 39}
  std::vector<AutobraneStepFrame> frames;         // Updated live after each denoising step
  std::int32_t spatial_layer = 22;                // Primary semantic mid-layer for spatial probing
  std::int32_t spatial_grid_h = 0;                // Downsampled spatial grid height (16)
  std::int32_t spatial_grid_w = 0;                // Downsampled spatial grid width (16)
  std::vector<std::uint16_t> spatial_grid_fp16;   // [grid_h * grid_w * hidden_dim] FP16 bits
  bool complete = false;
};

}  // namespace qwedit
