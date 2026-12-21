#include "models/moss/pipeline.h"

#include "kernels/dit/dit_ops.h"
#include "models/moss/scheduler.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>
#include <unordered_set>

namespace qwedit::moss {
namespace {

using Clock = std::chrono::steady_clock;
double elapsed_ms(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::vector<float> sample_gaussian_fp32(std::size_t n, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> nd(0.0, 1.0);
  std::vector<float> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    out[i] = static_cast<float>(nd(rng));
  }
  return out;
}

}  // namespace

MossImageEngine::MossImageEngine(const EngineOptions& opts)
    : opts_(opts),
      manifest_(MossManifest::load(opts.model_dir)),
      ctx_(opts.device_index, opts.max_vram_bytes),
      text_encoder_(&ctx_, manifest_.text_encoder),
      dit_(&ctx_, manifest_.dit),
      vae_(&ctx_, manifest_.vae) {
  if (!opts_.start_unloaded) {
    load();
  }
}

MossImageEngine::~MossImageEngine() { unload(); }

void MossImageEngine::load() {
  std::lock_guard<std::mutex> lk(mu_);
  if (loaded_) return;

  ctx_.init_handles();
  ctx_.reset_peak();

  if (!tokenizer_loaded_) {
    tokenizer_ = text::BpeTokenizer::load(opts_.model_dir / manifest_.tokenizer_file);
    tokenizer_loaded_ = true;
  }

  // Load 100% resident DiT (+ optional unmerged LoRA) & FP32 VAE decoder on GPU.
  const std::filesystem::path lora_path =
      manifest_.lora_file.empty() ? std::filesystem::path{} : (opts_.model_dir / manifest_.lora_file);
  dit_.load(opts_.model_dir / manifest_.dit_file, lora_path);
  vae_.load(opts_.model_dir / manifest_.vae_file);
  text_encoder_.load(opts_.model_dir / manifest_.text_encoder_file);

  // Pre-allocate shared workspace large enough for 1024x1024 DiT + 512-tok TE + Tiled VAE.
  const std::size_t ws_need = std::max({
      text_encoder_.required_workspace_bytes(512),
      dit_.required_workspace_bytes(64, 64, 512),
      vae_.required_workspace_bytes(),
  });
  ensure_workspace(ws_need);
  loaded_ = true;
}

void MossImageEngine::unload() {
  std::lock_guard<std::mutex> lk(mu_);
  workspace_.reset();
  vae_.unload();
  dit_.unload();
  text_encoder_.unload();
  ctx_.release_handles();
  loaded_ = false;
}

void MossImageEngine::set_device(std::int32_t device_index, bool reload_if_loaded) {
  std::lock_guard<std::mutex> lk(mu_);
  if (device_index == ctx_.device_index()) {
    if (reload_if_loaded && !loaded_) {
      ensure_loaded_locked();
    }
    return;
  }
  const bool was_loaded = loaded_;
  workspace_.reset();
  vae_.unload();
  dit_.unload();
  text_encoder_.unload();
  ctx_.release_handles();
  loaded_ = false;
  ctx_.select_device(device_index);
  opts_.device_index = device_index;
  if (was_loaded && reload_if_loaded) {
    ensure_loaded_locked();
  }
}

bool MossImageEngine::is_loaded() const noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  return loaded_;
}

void MossImageEngine::ensure_workspace(std::size_t bytes) {
  if (workspace_.bytes() < bytes) {
    workspace_.reset();
    workspace_.allocate(&ctx_, bytes);
  }
}

const MossImageEngine::CachedEmbed& MossImageEngine::encode_or_get_cached(const std::string& prompt,
                                                                          void* ws,
                                                                          std::size_t ws_bytes) {
  if (opts_.cache_prompt_embeddings) {
    auto it = embed_cache_map_.find(prompt);
    if (it != embed_cache_map_.end()) {
      embed_cache_lru_.splice(embed_cache_lru_.begin(), embed_cache_lru_, it->second);
      return it->second->second;
    }
  }

  auto token_ids = tokenizer_.encode_moss_prompt(prompt, 4096);
  const std::int32_t T = static_cast<std::int32_t>(token_ids.size());
  const std::size_t H = static_cast<std::size_t>(manifest_.text_encoder.hidden_size);

  core::DeviceBuffer emb_gpu(&ctx_, static_cast<std::size_t>(T) * H * sizeof(__half));
  text_encoder_.encode(token_ids, emb_gpu.as<__half>(), ws, ws_bytes);

  CachedEmbed ce;
  ce.seq_len = T;
  ce.data_fp16.resize(static_cast<std::size_t>(T) * H);
  QWEDIT_CUDA_CHECK(cudaMemcpyAsync(ce.data_fp16.data(), emb_gpu.data(), emb_gpu.bytes(),
                                    cudaMemcpyDeviceToHost, ctx_.compute_stream()));
  QWEDIT_CUDA_CHECK(cudaStreamSynchronize(ctx_.compute_stream()));

  if (!opts_.cache_prompt_embeddings) {
    embed_cache_lru_.clear();
    embed_cache_map_.clear();
  } else if (embed_cache_lru_.size() >= 16) {
    const auto& oldest_key = embed_cache_lru_.back().first;
    embed_cache_map_.erase(oldest_key);
    embed_cache_lru_.pop_back();
  }
  embed_cache_lru_.emplace_front(prompt, std::move(ce));
  embed_cache_map_[prompt] = embed_cache_lru_.begin();
  return embed_cache_lru_.front().second;
}

void MossImageEngine::ensure_loaded_locked() {
  if (loaded_) return;
  ctx_.init_handles();
  ctx_.reset_peak();
  if (!tokenizer_loaded_) {
    tokenizer_ = text::BpeTokenizer::load(opts_.model_dir / manifest_.tokenizer_file);
    tokenizer_loaded_ = true;
  }
  const std::filesystem::path lora_path =
      manifest_.lora_file.empty() ? std::filesystem::path{} : (opts_.model_dir / manifest_.lora_file);
  dit_.load(opts_.model_dir / manifest_.dit_file, lora_path);
  vae_.load(opts_.model_dir / manifest_.vae_file);
  text_encoder_.load(opts_.model_dir / manifest_.text_encoder_file);
  loaded_ = true;
}

GenerateResult MossImageEngine::generate(const GenerateRequest& req, const ProgressCallback& cb) {
  std::vector<AutobraneSteerLock> active_locks;
  {
    std::lock_guard<std::mutex> alk(autobrane_mu_);
    active_locks = sculpt_locks_;
  }
  return generate_internal(req, cb, active_locks, /*record_autobrane=*/true);
}

GenerateResult MossImageEngine::generate_internal(
    const GenerateRequest& req, const ProgressCallback& cb,
    const std::vector<AutobraneSteerLock>& active_locks, bool record_autobrane, bool try_lock,
    bool* busy_out) {
  if (busy_out) *busy_out = false;
  std::unique_lock<std::mutex> lk(mu_, std::defer_lock);
  if (try_lock) {
    if (!lk.try_lock()) {
      if (busy_out) *busy_out = true;
      return {};
    }
    if (!loaded_) {
      if (busy_out) *busy_out = true;
      return {};
    }
  } else {
    lk.lock();
  }
  ensure_loaded_locked();

  if (req.width <= 0 || req.height <= 0 || (req.width % 16) != 0 || (req.height % 16) != 0) {
    throw std::runtime_error("MOSS-Image requires width and height to be positive multiples of 16");
  }
  if (req.prompt.empty() && active_locks.empty()) {
    throw std::runtime_error("Prompt must not be empty");
  }

  const auto t_total0 = Clock::now();
  const std::int32_t steps = (req.steps > 0) ? req.steps : manifest_.default_steps;
  const float guidance = (req.guidance_scale >= 0.0f) ? req.guidance_scale : manifest_.default_guidance;
  const float shift = (req.shift > 0.0f) ? req.shift : manifest_.default_shift;
  const std::uint64_t seed = req.seed_specified ? req.seed : std::random_device{}();

  const std::int32_t lat_h = req.height / 16;
  const std::int32_t lat_w = req.width / 16;
  const std::int32_t img_len = lat_h * lat_w;
  const std::int32_t C_lat = manifest_.dit.latent_channels;  // 128
  const std::int32_t D = manifest_.dit.dim;                  // 3072
  const std::int32_t head_dim = D / manifest_.dit.num_heads; // 128
  const bool do_cfg = (std::abs(guidance - 1.0f) > 1e-4f);

  // Measure token counts to ensure shared workspace is sized cleanly
  const auto pos_ids = tokenizer_.encode_moss_prompt(req.prompt, 4096);
  const auto neg_ids = do_cfg ? tokenizer_.encode_moss_prompt(req.negative_prompt, 4096)
                              : std::vector<std::int32_t>{};
  const std::int32_t max_tok = static_cast<std::int32_t>(
      std::max<std::size_t>({pos_ids.size(), neg_ids.size(), 64}));

  const std::size_t ws_need = std::max({
      text_encoder_.required_workspace_bytes(max_tok),
      dit_.required_workspace_bytes(lat_h, lat_w, max_tok),
      vae_.required_workspace_bytes(),
  });
  ensure_workspace(ws_need);

  auto notify = [&](const char* stage, int step, int total, const std::string& msg) {
    if (cb && !cb(ProgressEvent{stage, step, total, elapsed_ms(t_total0), msg})) {
      throw std::runtime_error("Generation cancelled by caller");
    }
  };

  // --- STAGE 1: Streamed Qwen3.5-9B Text Encoding ---
  const auto t_enc0 = Clock::now();
  notify("encode", 0, steps, "Encoding prompt with Qwen3.5-9B...");
  const auto pos_embed = encode_or_get_cached(req.prompt, workspace_.data(), workspace_.bytes());
  CachedEmbed neg_embed;
  if (do_cfg) {
    neg_embed = encode_or_get_cached(req.negative_prompt, workspace_.data(), workspace_.bytes());
  }
  const double enc_ms = elapsed_ms(t_enc0);

  // --- STAGE 2: Resident MOSS DiT Denoising ---
  const auto t_den0 = Clock::now();
  cudaStream_t stream = ctx_.compute_stream();

  // Build RoPE & run text_embedder ONCE for positive (and optional negative) prompt
  const std::int32_t pos_len = pos_embed.seq_len;
  core::DeviceBuffer pos_rope(&ctx_, static_cast<std::size_t>(img_len + pos_len) * head_dim * 2);
  kernels::moss_build_rope_fp16(lat_h, lat_w, pos_len, head_dim, manifest_.dit.rope_base,
                                pos_rope.as<__half>(), stream);

  core::DeviceBuffer pos_refined(&ctx_, static_cast<std::size_t>(pos_len) * D * sizeof(__half));
  {
    core::DeviceBuffer pos_ctx_gpu(&ctx_, pos_embed.data_fp16.size() * 2);
    QWEDIT_CUDA_CHECK(cudaMemcpyAsync(pos_ctx_gpu.data(), pos_embed.data_fp16.data(),
                                      pos_ctx_gpu.bytes(), cudaMemcpyHostToDevice, stream));
    dit_.prepare_text(pos_ctx_gpu.as<__half>(), pos_len,
                      pos_rope.as<__half>() + static_cast<std::size_t>(img_len) * head_dim,
                      pos_refined.as<__half>(), workspace_.data(), workspace_.bytes());
  }

  core::DeviceBuffer neg_rope, neg_refined;
  if (do_cfg) {
    const std::int32_t neg_len = neg_embed.seq_len;
    neg_rope.allocate(&ctx_, static_cast<std::size_t>(img_len + neg_len) * head_dim * 2);
    kernels::moss_build_rope_fp16(lat_h, lat_w, neg_len, head_dim, manifest_.dit.rope_base,
                                  neg_rope.as<__half>(), stream);
    neg_refined.allocate(&ctx_, static_cast<std::size_t>(neg_len) * D * sizeof(__half));
    core::DeviceBuffer neg_ctx_gpu(&ctx_, neg_embed.data_fp16.size() * 2);
    QWEDIT_CUDA_CHECK(cudaMemcpyAsync(neg_ctx_gpu.data(), neg_embed.data_fp16.data(),
                                      neg_ctx_gpu.bytes(), cudaMemcpyHostToDevice, stream));
    dit_.prepare_text(neg_ctx_gpu.as<__half>(), neg_len,
                      neg_rope.as<__half>() + static_cast<std::size_t>(img_len) * head_dim,
                      neg_refined.as<__half>(), workspace_.data(), workspace_.bytes());
  }

  // Upload active Autobrane steering lock unit directions (if any) into one small GPU buffer
  core::DeviceBuffer steer_dirs_gpu;
  struct ActiveSteerEntry {
    DiTSteerOp op;
    float sigma_min = 0.0f;
    float sigma_max = 2.0f;
  };
  std::vector<ActiveSteerEntry> steer_entries;
  if (!active_locks.empty()) {
    std::vector<float> flat_dirs;
    flat_dirs.reserve(active_locks.size() * static_cast<std::size_t>(D));
    std::vector<std::size_t> lock_offsets;
    std::vector<std::size_t> valid_lock_idx;
    for (std::size_t li = 0; li < active_locks.size(); ++li) {
      const auto& lk_item = active_locks[li];
      if (static_cast<std::int32_t>(lk_item.direction.size()) != D) continue;
      if (std::abs(lk_item.strength) < 1e-6f) continue;
      double norm_sq = 0.0;
      for (float v : lk_item.direction) {
        if (std::isfinite(v)) norm_sq += static_cast<double>(v) * static_cast<double>(v);
      }
      if (norm_sq < 1e-12) continue;
      const float inv_n = static_cast<float>(1.0 / std::sqrt(norm_sq));
      lock_offsets.push_back(flat_dirs.size());
      valid_lock_idx.push_back(li);
      for (float v : lk_item.direction) {
        flat_dirs.push_back(std::isfinite(v) ? (v * inv_n) : 0.0f);
      }
    }
    if (!flat_dirs.empty()) {
      steer_dirs_gpu.allocate(&ctx_, flat_dirs.size() * sizeof(float));
      QWEDIT_CUDA_CHECK(cudaMemcpyAsync(steer_dirs_gpu.data(), flat_dirs.data(),
                                        steer_dirs_gpu.bytes(), cudaMemcpyHostToDevice, stream));
      const float* base_dir = steer_dirs_gpu.as<float>();
      for (std::size_t k = 0; k < valid_lock_idx.size(); ++k) {
        const auto& lk_item = active_locks[valid_lock_idx[k]];
        DiTSteerOp op;
        op.unit_dir_gpu = base_dir + lock_offsets[k];
        op.strength = lk_item.strength;
        op.ablate = lk_item.ablate;
        op.layer_min = lk_item.layer_min;
        op.layer_max = lk_item.layer_max;
        op.apply_image = lk_item.apply_image;
        op.apply_text = lk_item.apply_text;
        op.box_x0 = lk_item.box_x0;
        op.box_y0 = lk_item.box_y0;
        op.box_x1 = lk_item.box_x1;
        op.box_y1 = lk_item.box_y1;
        steer_entries.push_back({op, lk_item.sigma_min, lk_item.sigma_max});
      }
    }
  }

  // Initial FP32 Gaussian noise
  const std::size_t lat_elems = static_cast<std::size_t>(C_lat) * img_len;
  auto init_noise = sample_gaussian_fp32(lat_elems, seed);
  core::DeviceBuffer latents_gpu(&ctx_, lat_elems * sizeof(float));
  core::DeviceBuffer pred_gpu(&ctx_, lat_elems * sizeof(float));
  core::DeviceBuffer uncond_gpu;
  if (do_cfg) uncond_gpu.allocate(&ctx_, lat_elems * sizeof(float));

  QWEDIT_CUDA_CHECK(cudaMemcpyAsync(latents_gpu.data(), init_noise.data(), latents_gpu.bytes(),
                                    cudaMemcpyHostToDevice, stream));

  const auto sched = build_moss_schedule(steps, shift);
  const std::int32_t actual_steps = static_cast<std::int32_t>(sched.timesteps.size());

  // Tiny Autobrane tap buffers (8 x 3072 FP16 = 48 KiB; 16x16 x 3072 FP16 = 1.5 MiB)
  constexpr std::int32_t kSpatialGrid = 16;
  constexpr std::int32_t kSpatialLayer = 22;
  const std::int32_t num_taps = static_cast<std::int32_t>(tap_layers_.size());
  const std::int32_t spatial_step =
      std::min(actual_steps - 1, std::max<std::int32_t>(0, (actual_steps * 2) / 3));
  core::DeviceBuffer taps_gpu;
  core::DeviceBuffer spatial_grid_gpu;
  if (record_autobrane && num_taps > 0) {
    taps_gpu.allocate(&ctx_, static_cast<std::size_t>(num_taps) * D * sizeof(__half));
    spatial_grid_gpu.allocate(&ctx_,
                              static_cast<std::size_t>(kSpatialGrid) * kSpatialGrid * D * sizeof(__half));
    std::lock_guard<std::mutex> alk(autobrane_mu_);
    last_run_ = AutobraneRunSnapshot{};
    last_run_.run_id = ++run_counter_;
    last_run_.prompt = req.prompt;
    last_run_.negative_prompt = req.negative_prompt;
    last_run_.seed = seed;
    last_run_.width = req.width;
    last_run_.height = req.height;
    last_run_.hidden_dim = D;
    last_run_.num_layers = manifest_.dit.num_layers;
    last_run_.tap_layers = tap_layers_;
    last_run_.spatial_layer = kSpatialLayer;
    last_run_.spatial_grid_h = kSpatialGrid;
    last_run_.spatial_grid_w = kSpatialGrid;
    last_run_.complete = false;
  }

  const std::unordered_set<std::int32_t> empty_skip;
  std::unordered_set<std::int32_t> uncond_skip;
  const auto& skip_src =
      req.uncond_skip_layers.empty() ? manifest_.default_uncond_skip_layers : req.uncond_skip_layers;
  for (auto idx : skip_src) uncond_skip.insert(idx);

  for (std::int32_t i = 0; i < actual_steps; ++i) {
    notify("denoise", i + 1, actual_steps,
           "Denoising step " + std::to_string(i + 1) + "/" + std::to_string(actual_steps));
    const float t_val = sched.timesteps[static_cast<std::size_t>(i)];
    const float sigma_val = sched.sigmas[static_cast<std::size_t>(i)];
    const float dt = sched.sigmas[static_cast<std::size_t>(i + 1)] - sigma_val;

    DiTTapCapture cap;
    const DiTTapCapture* cap_ptr = nullptr;
    const bool capture_spatial_now = record_autobrane && (i == spatial_step);
    if (record_autobrane && num_taps > 0) {
      cap.tap_layers = tap_layers_.data();
      cap.num_taps = num_taps;
      cap.taps_out_gpu = taps_gpu.as<__half>();
      if (capture_spatial_now) {
        cap.spatial_layer = kSpatialLayer;
        cap.spatial_grid_h = kSpatialGrid;
        cap.spatial_grid_w = kSpatialGrid;
        cap.spatial_grid_out_gpu = spatial_grid_gpu.as<__half>();
      }
      cap_ptr = &cap;
    }

    std::vector<DiTSteerOp> step_steer_ops;
    for (const auto& e : steer_entries) {
      if (sigma_val >= e.sigma_min && sigma_val <= e.sigma_max) {
        step_steer_ops.push_back(e.op);
      }
    }

    dit_.forward(latents_gpu.as<float>(), lat_h, lat_w, t_val, pos_refined.as<__half>(), pos_len,
                 pos_rope.as<__half>(), empty_skip, pred_gpu.as<float>(), workspace_.data(),
                 workspace_.bytes(), cap_ptr, step_steer_ops.empty() ? nullptr : &step_steer_ops);

    if (do_cfg) {
      dit_.forward(latents_gpu.as<float>(), lat_h, lat_w, t_val, neg_refined.as<__half>(),
                   neg_embed.seq_len, neg_rope.as<__half>(), uncond_skip, uncond_gpu.as<float>(),
                   workspace_.data(), workspace_.bytes());
      kernels::cfg_combine_fp32(pred_gpu.as<float>(), uncond_gpu.as<float>(), guidance,
                                pred_gpu.as<float>(), static_cast<std::int64_t>(lat_elems), stream);
    }

    kernels::euler_step_fp32(latents_gpu.as<float>(), pred_gpu.as<float>(), dt,
                             static_cast<std::int64_t>(lat_elems), stream);

    if (record_autobrane && num_taps > 0) {
      AutobraneStepFrame frame;
      frame.step_index = i;
      frame.total_steps = actual_steps;
      frame.sigma = sigma_val;
      frame.timestep = t_val;
      frame.taps_fp16.resize(static_cast<std::size_t>(num_taps) * D);
      QWEDIT_CUDA_CHECK(cudaMemcpyAsync(frame.taps_fp16.data(), taps_gpu.data(), taps_gpu.bytes(),
                                        cudaMemcpyDeviceToHost, stream));
      std::vector<std::uint16_t> spatial_host;
      if (capture_spatial_now) {
        spatial_host.resize(static_cast<std::size_t>(kSpatialGrid) * kSpatialGrid * D);
        QWEDIT_CUDA_CHECK(cudaMemcpyAsync(spatial_host.data(), spatial_grid_gpu.data(),
                                          spatial_grid_gpu.bytes(), cudaMemcpyDeviceToHost, stream));
      }
      QWEDIT_CUDA_CHECK(cudaStreamSynchronize(stream));
      std::lock_guard<std::mutex> alk(autobrane_mu_);
      last_run_.frames.push_back(std::move(frame));
      if (capture_spatial_now) {
        last_run_.spatial_grid_fp16 = std::move(spatial_host);
      }
    } else {
      QWEDIT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
  }
  const double den_ms = elapsed_ms(t_den0);

  // Release temporary denoising buffers before VAE decode to keep VRAM extra tidy
  taps_gpu.reset();
  spatial_grid_gpu.reset();
  steer_dirs_gpu.reset();
  pred_gpu.reset();
  uncond_gpu.reset();
  pos_rope.reset();
  pos_refined.reset();
  neg_rope.reset();
  neg_refined.reset();

  // --- STAGE 3: Flux2 VAE Decode ---
  const auto t_dec0 = Clock::now();
  notify("decode", actual_steps, actual_steps, "Decoding latents with Flux2 VAE...");
  ImageData img = vae_.decode(latents_gpu.as<float>(), lat_h, lat_w, workspace_.data(),
                              workspace_.bytes());
  const double dec_ms = elapsed_ms(t_dec0);

  if (record_autobrane) {
    std::lock_guard<std::mutex> alk(autobrane_mu_);
    last_run_.complete = true;
  }

  notify("done", actual_steps, actual_steps, "Complete");

  GenerateResult res;
  res.image = std::move(img);
  res.seed = seed;
  res.steps_used = actual_steps;
  res.encode_ms = enc_ms;
  res.denoise_ms = den_ms;
  res.decode_ms = dec_ms;
  res.total_ms = elapsed_ms(t_total0);
  res.peak_vram_bytes = ctx_.peak_allocated_bytes();
  return res;
}

AutobraneRunSnapshot MossImageEngine::last_autobrane_run() const {
  std::lock_guard<std::mutex> alk(autobrane_mu_);
  return last_run_;
}

void MossImageEngine::set_last_autobrane_image_path(const std::string& path) {
  std::lock_guard<std::mutex> alk(autobrane_mu_);
  last_run_.image_path = path;
}

std::vector<AutobraneSteerLock> MossImageEngine::get_sculpt_locks() const {
  std::lock_guard<std::mutex> alk(autobrane_mu_);
  return sculpt_locks_;
}

void MossImageEngine::set_sculpt_locks(const std::vector<AutobraneSteerLock>& locks) {
  std::lock_guard<std::mutex> alk(autobrane_mu_);
  sculpt_locks_ = locks;
}

std::vector<std::uint16_t> MossImageEngine::extract_concept_taps(
    const std::string& prompt, std::vector<std::int32_t>* tap_layers_out,
    std::int32_t* hidden_dim_out) {
  std::lock_guard<std::mutex> lk(mu_);
  ensure_loaded_locked();

  const std::int32_t lat_h = 16;  // 256x256 fast probe (256 image tokens)
  const std::int32_t lat_w = 16;
  const std::int32_t img_len = lat_h * lat_w;
  const std::int32_t C_lat = manifest_.dit.latent_channels;
  const std::int32_t D = manifest_.dit.dim;
  const std::int32_t head_dim = D / manifest_.dit.num_heads;
  const std::int32_t num_taps = static_cast<std::int32_t>(tap_layers_.size());

  const auto ids = tokenizer_.encode_moss_prompt(prompt, 4096);
  const std::int32_t max_tok = std::max<std::int32_t>(static_cast<std::int32_t>(ids.size()), 64);
  const std::size_t ws_need = std::max(text_encoder_.required_workspace_bytes(max_tok),
                                       dit_.required_workspace_bytes(lat_h, lat_w, max_tok));
  ensure_workspace(ws_need);

  const auto embed = encode_or_get_cached(prompt, workspace_.data(), workspace_.bytes());
  const std::int32_t pos_len = embed.seq_len;
  cudaStream_t stream = ctx_.compute_stream();

  core::DeviceBuffer rope(&ctx_, static_cast<std::size_t>(img_len + pos_len) * head_dim * 2);
  kernels::moss_build_rope_fp16(lat_h, lat_w, pos_len, head_dim, manifest_.dit.rope_base,
                                rope.as<__half>(), stream);
  core::DeviceBuffer refined(&ctx_, static_cast<std::size_t>(pos_len) * D * sizeof(__half));
  {
    core::DeviceBuffer ctx_gpu(&ctx_, embed.data_fp16.size() * 2);
    QWEDIT_CUDA_CHECK(cudaMemcpyAsync(ctx_gpu.data(), embed.data_fp16.data(), ctx_gpu.bytes(),
                                      cudaMemcpyHostToDevice, stream));
    dit_.prepare_text(ctx_gpu.as<__half>(), pos_len,
                      rope.as<__half>() + static_cast<std::size_t>(img_len) * head_dim,
                      refined.as<__half>(), workspace_.data(), workspace_.bytes());
  }

  const std::size_t lat_elems = static_cast<std::size_t>(C_lat) * img_len;
  auto init_noise = sample_gaussian_fp32(lat_elems, 424242ULL);
  core::DeviceBuffer latents_gpu(&ctx_, lat_elems * sizeof(float));
  core::DeviceBuffer pred_gpu(&ctx_, lat_elems * sizeof(float));
  core::DeviceBuffer taps_gpu(&ctx_, static_cast<std::size_t>(num_taps) * D * sizeof(__half));
  QWEDIT_CUDA_CHECK(cudaMemcpyAsync(latents_gpu.data(), init_noise.data(), latents_gpu.bytes(),
                                    cudaMemcpyHostToDevice, stream));

  // Run 3 steps of the canonical 4-step schedule (steps 0, 1, 2) and capture Step 2 (sigma=0.717)
  // matching tools/build_moss_autobrane.py exactly!
  const auto sched = build_moss_schedule(4, manifest_.default_shift);
  const std::unordered_set<std::int32_t> empty_skip;
  const std::int32_t target_step = std::min<std::int32_t>(2, static_cast<std::int32_t>(sched.timesteps.size()) - 1);

  for (std::int32_t i = 0; i <= target_step; ++i) {
    const float t_val = sched.timesteps[static_cast<std::size_t>(i)];
    const float dt = sched.sigmas[static_cast<std::size_t>(i + 1)] - sched.sigmas[static_cast<std::size_t>(i)];
    DiTTapCapture cap;
    cap.tap_layers = tap_layers_.data();
    cap.num_taps = num_taps;
    cap.taps_out_gpu = taps_gpu.as<__half>();
    dit_.forward(latents_gpu.as<float>(), lat_h, lat_w, t_val, refined.as<__half>(), pos_len,
                 rope.as<__half>(), empty_skip, pred_gpu.as<float>(), workspace_.data(),
                 workspace_.bytes(), (i == target_step) ? &cap : nullptr, nullptr);
    if (i < target_step) {
      kernels::euler_step_fp32(latents_gpu.as<float>(), pred_gpu.as<float>(), dt,
                               static_cast<std::int64_t>(lat_elems), stream);
    }
  }

  std::vector<std::uint16_t> out(static_cast<std::size_t>(num_taps) * D);
  QWEDIT_CUDA_CHECK(cudaMemcpyAsync(out.data(), taps_gpu.data(), taps_gpu.bytes(),
                                    cudaMemcpyDeviceToHost, stream));
  QWEDIT_CUDA_CHECK(cudaStreamSynchronize(stream));

  if (tap_layers_out) *tap_layers_out = tap_layers_;
  if (hidden_dim_out) *hidden_dim_out = D;
  return out;
}

GenerateResult MossImageEngine::render_peak_visual_selfie(const std::vector<float>& dir_unit,
                                                          float strength, std::int32_t width,
                                                          std::int32_t height, std::uint64_t seed,
                                                          std::int32_t steps, bool try_lock,
                                                          bool* busy_out,
                                                          const std::string& base_prompt,
                                                          std::int32_t layer_min,
                                                          std::int32_t layer_max,
                                                          float sigma_min,
                                                          bool apply_image,
                                                          bool apply_text) {
  GenerateRequest req;
  req.prompt = base_prompt;
  req.width = (width > 0 && (width % 16) == 0) ? width : 512;
  req.height = (height > 0 && (height % 16) == 0) ? height : 512;
  req.steps = (steps > 0) ? steps : std::min<std::int32_t>(manifest_.default_steps, 6);
  req.guidance_scale = 1.0f;
  req.seed = seed;
  req.seed_specified = true;

  AutobraneSteerLock lk;
  lk.id = "visual_selfie";
  lk.label = "Visual SelfIE Peak";
  lk.direction = dir_unit;
  lk.strength = strength;
  lk.ablate = false;
  lk.layer_min = layer_min;
  lk.layer_max = layer_max;
  lk.apply_image = apply_image;
  lk.apply_text = apply_text;
  lk.sigma_min = sigma_min;
  lk.sigma_max = 2.0f;

  return generate_internal(req, nullptr, {lk}, /*record_autobrane=*/false, try_lock, busy_out);
}

VramStats MossImageEngine::stats() const {
  std::lock_guard<std::mutex> lk(mu_);
  const auto mem = ctx_.query_memory();
  VramStats s;
  s.device_index = mem.device_index;
  s.device_name = mem.device_name;
  s.total_bytes = mem.total_bytes;
  s.free_bytes = mem.free_bytes;
  s.used_bytes = mem.used_bytes;
  s.engine_bytes = ctx_.allocated_bytes();
  s.loaded = loaded_;
  s.model_id = manifest_.model_id;
  s.model_family = manifest_.model_family;
  s.quant_mode = manifest_.quant_mode;
  s.default_steps = manifest_.default_steps;
  s.default_guidance = manifest_.default_guidance;
  return s;
}

}  // namespace qwedit::moss
