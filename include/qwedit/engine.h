#pragma once

#include "qwedit/types.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

namespace qwedit {

struct EngineOptions {
  std::filesystem::path model_dir;
  std::int32_t device_index = 0;
  std::size_t max_vram_bytes = std::size_t(5888) * 1024 * 1024;  // 5.75 GiB hard cap
  bool start_unloaded = false;
  bool cache_prompt_embeddings = true;
};

class ImageEngine {
 public:
  virtual ~ImageEngine() = default;

  virtual void load() = 0;
  virtual void unload() = 0;
  [[nodiscard]] virtual bool is_loaded() const noexcept = 0;
  virtual void set_device(std::int32_t /*device_index*/, bool /*reload_if_loaded*/ = true) {}

  virtual GenerateResult generate(const GenerateRequest& req,
                                  const ProgressCallback& cb = nullptr) = 0;

  [[nodiscard]] virtual VramStats stats() const = 0;
  [[nodiscard]] virtual std::string model_id() const = 0;
  [[nodiscard]] virtual std::string model_family() const = 0;

  // --- Autobrane Telemetry, Concept Extraction, Live Steering & Visual SelfIE ---
  [[nodiscard]] virtual AutobraneRunSnapshot last_autobrane_run() const { return {}; }
  virtual void set_last_autobrane_image_path(const std::string& /*path*/) {}

  [[nodiscard]] virtual std::vector<AutobraneSteerLock> get_sculpt_locks() const { return {}; }
  virtual void set_sculpt_locks(const std::vector<AutobraneSteerLock>& /*locks*/) {}

  // Runs a fast 256x256 2-step DiT probe returning [num_taps * hidden_dim] FP16 bits.
  virtual std::vector<std::uint16_t> extract_concept_taps(
      const std::string& /*prompt*/, std::vector<std::int32_t>* /*tap_layers_out*/ = nullptr,
      std::int32_t* /*hidden_dim_out*/ = nullptr) {
    return {};
  }

  // Visual SelfIE: renders a steered neutral-prompt image of a single lifted 3072-D Autobrane peak.
  virtual GenerateResult render_peak_visual_selfie(const std::vector<float>& /*dir_unit*/,
                                                   float /*strength*/, std::int32_t /*width*/,
                                                   std::int32_t /*height*/, std::uint64_t /*seed*/,
                                                   std::int32_t /*steps*/,
                                                   bool /*try_lock*/ = false,
                                                   bool* /*busy_out*/ = nullptr,
                                                   const std::string& /*base_prompt*/ = "",
                                                   std::int32_t /*layer_min*/ = 14,
                                                   std::int32_t /*layer_max*/ = 28,
                                                   float /*sigma_min*/ = 0.45f,
                                                   bool /*apply_image*/ = true,
                                                   bool /*apply_text*/ = true) {
    return {};
  }
};

// Enumerates all available CUDA GPUs (respecting CUDA_DEVICE_ORDER / CUDA_VISIBLE_DEVICES).
std::vector<GpuDeviceInfo> list_cuda_devices();

// Creates an ImageEngine by inspecting `opts.model_dir / "manifest.json"`.
// Currently supports "moss_image" (with extension slot for "qwen_image_21").
std::unique_ptr<ImageEngine> create_engine(const EngineOptions& opts);

}  // namespace qwedit
