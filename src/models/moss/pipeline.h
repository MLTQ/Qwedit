#pragma once

#include "core/device.h"
#include "models/moss/config.h"
#include "models/moss/dit.h"
#include "models/moss/text_encoder.h"
#include "models/moss/vae.h"
#include "qwedit/engine.h"
#include "text/bpe_tokenizer.h"

#include <list>
#include <mutex>
#include <unordered_map>

namespace qwedit::moss {

class MossImageEngine final : public ImageEngine {
 public:
  explicit MossImageEngine(const EngineOptions& opts);
  ~MossImageEngine() override;

  void load() override;
  void unload() override;
  [[nodiscard]] bool is_loaded() const noexcept override;
  void set_device(std::int32_t device_index, bool reload_if_loaded = true) override;

  GenerateResult generate(const GenerateRequest& req,
                          const ProgressCallback& cb = nullptr) override;

  [[nodiscard]] VramStats stats() const override;
  [[nodiscard]] std::string model_id() const override { return manifest_.model_id; }
  [[nodiscard]] std::string model_family() const override { return manifest_.model_family; }

  // Autobrane telemetry, sculpting locks, concept extraction & Visual SelfIE
  [[nodiscard]] AutobraneRunSnapshot last_autobrane_run() const override;
  void set_last_autobrane_image_path(const std::string& path) override;
  [[nodiscard]] std::vector<AutobraneSteerLock> get_sculpt_locks() const override;
  void set_sculpt_locks(const std::vector<AutobraneSteerLock>& locks) override;
  std::vector<std::uint16_t> extract_concept_taps(
      const std::string& prompt, std::vector<std::int32_t>* tap_layers_out = nullptr,
      std::int32_t* hidden_dim_out = nullptr) override;
  GenerateResult render_peak_visual_selfie(const std::vector<float>& dir_unit, float strength,
                                           std::int32_t width, std::int32_t height,
                                           std::uint64_t seed, std::int32_t steps,
                                           bool try_lock = false,
                                           bool* busy_out = nullptr,
                                           const std::string& base_prompt = "",
                                           std::int32_t layer_min = 14,
                                           std::int32_t layer_max = 28,
                                           float sigma_min = 0.45f,
                                           bool apply_image = true,
                                           bool apply_text = true) override;

 private:
  struct CachedEmbed {
    std::int32_t seq_len = 0;
    std::vector<std::uint16_t> data_fp16;  // [seq_len, hidden_size] on host
  };

  void ensure_loaded_locked();
  const CachedEmbed& encode_or_get_cached(const std::string& prompt, void* ws, std::size_t ws_bytes);
  void ensure_workspace(std::size_t bytes);
  GenerateResult generate_internal(const GenerateRequest& req, const ProgressCallback& cb,
                                   const std::vector<AutobraneSteerLock>& active_locks,
                                   bool record_autobrane, bool try_lock = false,
                                   bool* busy_out = nullptr);

  EngineOptions opts_;
  MossManifest manifest_;
  mutable std::mutex mu_;
  mutable std::mutex autobrane_mu_;

  core::DeviceContext ctx_;
  text::BpeTokenizer tokenizer_;
  bool tokenizer_loaded_ = false;

  Qwen35TextEncoder text_encoder_;
  MossDiT dit_;
  Flux2VaeDecoder vae_;
  core::DeviceBuffer workspace_;

  // Host-RAM LRU prompt embedding cache (up to 16 prompts) so seed re-rolls skip 2.2s encode!
  std::list<std::pair<std::string, CachedEmbed>> embed_cache_lru_;
  std::unordered_map<std::string, decltype(embed_cache_lru_)::iterator> embed_cache_map_;

  // Live Autobrane state (guarded by autobrane_mu_ so HTTP polling never blocks during generation)
  std::vector<std::int32_t> tap_layers_ = {3, 9, 15, 21, 22, 27, 33, 39};
  AutobraneRunSnapshot last_run_;
  std::vector<AutobraneSteerLock> sculpt_locks_;
  std::uint64_t run_counter_ = 0;

  bool loaded_ = false;
};

}  // namespace qwedit::moss
