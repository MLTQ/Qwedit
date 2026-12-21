#include "models/moss/dit.h"

#include "kernels/attn/flash_attn.h"
#include "kernels/dit/dit_ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace qwedit::moss {
namespace {

constexpr std::size_t align64(std::size_t n) { return (n + 63u) & ~std::size_t(63u); }

}  // namespace

MossDiT::MossDiT(core::DeviceContext* ctx, const MossDiTConfig& cfg) : ctx_(ctx), cfg_(cfg) {}

MossDiT::~MossDiT() { unload(); }

kernels::QuantMatrixView MossDiT::view(const MatRef& m) const noexcept {
  const auto* base = gpu_weights_.as<std::uint8_t>();
  kernels::QuantMatrixView mv;
  mv.dtype = m.dtype;
  mv.out_features = m.rows;
  mv.in_features = m.cols;
  mv.data = base + m.data_off;
  mv.scales = (m.dtype == core::DType::INT4_G64 || m.dtype == core::DType::INT6_G64)
                  ? reinterpret_cast<const __half*>(base + m.scale_off)
                  : nullptr;
  mv.bias = m.has_bias ? reinterpret_cast<const __half*>(base + m.bias_off) : nullptr;
  return mv;
}

kernels::LoraView MossDiT::lora_view(const LoraRef& lr) const noexcept {
  kernels::LoraView lv;
  if (lr.rank <= 0 || gpu_lora_.empty()) return lv;
  const auto* base = gpu_lora_.as<std::uint8_t>();
  lv.down = reinterpret_cast<const __half*>(base + lr.down_off);
  lv.up = reinterpret_cast<const __half*>(base + lr.up_off);
  lv.rank = lr.rank;
  lv.eff_scale = lr.eff_scale;
  return lv;
}

const __half* MossDiT::half_ptr(const VecRef& v) const noexcept {
  return reinterpret_cast<const __half*>(gpu_weights_.as<std::uint8_t>() + v.off);
}

const float* MossDiT::fp32_ptr(const VecRef& v) const noexcept {
  return reinterpret_cast<const float*>(gpu_weights_.as<std::uint8_t>() + v.off);
}

void MossDiT::load(const std::filesystem::path& qpack_path,
                   const std::filesystem::path& lora_qpack_path) {
  unload();
  core::QPackFile qf(qpack_path);

  struct UploadItem {
    std::string name;
    std::size_t gpu_data_off = 0;
    std::size_t gpu_scale_off = 0;
  };
  std::vector<UploadItem> uploads;
  std::size_t cur = 0;

  auto reg_vec = [&](const std::string& name, VecRef& vr) {
    const auto& info = qf.info(name);
    vr.off = cur;
    uploads.push_back({name, cur, 0});
    cur += align64(info.data_bytes);
  };

  auto reg_mat = [&](const std::string& w_name, const std::string& b_name, MatRef& mr) {
    const auto& wi = qf.info(w_name);
    mr.dtype = wi.dtype;
    mr.rows = static_cast<std::int32_t>(wi.shape[0]);
    mr.cols = static_cast<std::int32_t>(wi.shape[1]);
    mr.data_off = cur;
    std::size_t soff = 0;
    cur += align64(wi.data_bytes);
    if (wi.scale_bytes > 0) {
      soff = cur;
      cur += align64(wi.scale_bytes);
    }
    mr.scale_off = soff;
    uploads.push_back({w_name, mr.data_off, soff});

    if (!b_name.empty() && qf.has(b_name)) {
      const auto& bi = qf.info(b_name);
      mr.has_bias = true;
      mr.bias_off = cur;
      uploads.push_back({b_name, cur, 0});
      cur += align64(bi.data_bytes);
    } else {
      mr.has_bias = false;
      mr.bias_off = 0;
    }
  };

  reg_mat("video_embedder.weight", "video_embedder.bias", video_embedder_);
  reg_mat("text_embedder.proj.weight", "text_embedder.proj.bias", text_proj_);
  for (int i = 0; i < 2; ++i) {
    const std::string p = "text_embedder.blocks." + std::to_string(i) + ".";
    reg_vec(p + "norm1.weight", text_blocks_[i].norm1);
    reg_vec(p + "norm2.weight", text_blocks_[i].norm2);
    reg_vec(p + "q_norm.weight", text_blocks_[i].q_norm);
    reg_vec(p + "k_norm.weight", text_blocks_[i].k_norm);
    reg_mat(p + "qkv.weight", p + "qkv.bias", text_blocks_[i].qkv);
    reg_mat(p + "proj.weight", p + "proj.bias", text_blocks_[i].proj);
    reg_mat(p + "ffn_gate.weight", p + "ffn_gate.bias", text_blocks_[i].ffn_gate);
    reg_mat(p + "ffn_up.weight", p + "ffn_up.bias", text_blocks_[i].ffn_up);
    reg_mat(p + "ffn_down.weight", p + "ffn_down.bias", text_blocks_[i].ffn_down);
  }

  reg_vec("time_embedding.0.weight", time_fc1_w_);
  reg_vec("time_embedding.0.bias", time_fc1_b_);
  reg_vec("time_embedding.2.weight", time_fc2_w_);
  reg_vec("time_embedding.2.bias", time_fc2_b_);
  reg_vec("shared_block_modulation.weight", shared_mod_w_);
  reg_vec("shared_block_modulation.bias", shared_mod_b_);
  reg_vec("video_head_modulation.weight", head_mod_w_);
  reg_vec("video_head_modulation.bias", head_mod_b_);

  blocks_.resize(static_cast<std::size_t>(cfg_.num_layers));
  for (std::int32_t l = 0; l < cfg_.num_layers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    auto& b = blocks_[static_cast<std::size_t>(l)];
    reg_vec(p + "norm1.weight", b.norm1);
    reg_vec(p + "norm2.weight", b.norm2);
    reg_vec(p + "q_norm.weight", b.q_norm);
    reg_vec(p + "k_norm.weight", b.k_norm);
    reg_mat(p + "proj.q.weight", "", b.q);
    reg_mat(p + "proj.k.weight", "", b.k);
    reg_mat(p + "proj.v.weight", "", b.v);
    reg_mat(p + "proj.o.weight", "", b.o);
    reg_mat(p + "proj.ffn_up_gate.weight", "", b.ffn_up_gate);
    reg_mat(p + "proj.ffn_down.weight", "", b.ffn_down);
  }

  reg_vec("final_norm_video.weight", final_norm_video_);
  reg_mat("final_linear_video.weight", "", final_linear_video_);

  // Allocate single contiguous GPU buffer for all DiT weights and upload cleanly.
  ctx_->bind();
  gpu_weights_.allocate(ctx_, cur);
  cudaStream_t stream = ctx_->compute_stream();
  auto* dst_base = gpu_weights_.as<std::uint8_t>();
  for (const auto& item : uploads) {
    const auto& info = qf.info(item.name);
    QWEDIT_CUDA_CHECK(cudaMemcpyAsync(dst_base + item.gpu_data_off, qf.data_ptr(info),
                                      info.data_bytes, cudaMemcpyHostToDevice, stream));
    if (info.scale_bytes > 0) {
      QWEDIT_CUDA_CHECK(cudaMemcpyAsync(dst_base + item.gpu_scale_off, qf.scale_ptr(info),
                                        info.scale_bytes, cudaMemcpyHostToDevice, stream));
    }
  }
  QWEDIT_CUDA_CHECK(cudaStreamSynchronize(stream));

  // Optional unmerged rescaled-FP16 LoRA pack (preserves tiny sub-quantization distillation deltas!)
  max_lora_rank_ = 0;
  if (!lora_qpack_path.empty() && std::filesystem::exists(lora_qpack_path)) {
    core::QPackFile lf(lora_qpack_path);
    struct LoraUpload {
      std::string name;
      std::size_t off = 0;
    };
    std::vector<LoraUpload> luploads;
    std::size_t lcur = 0;

    auto reg_lora = [&](const std::string& pfx, LoraRef& lr) {
      const std::string dk = pfx + ".lora_down";
      const std::string uk = pfx + ".lora_up";
      const std::string sk = pfx + ".eff_scale";
      if (!lf.has(dk) || !lf.has(uk) || !lf.has(sk)) return;
      const auto& di = lf.info(dk);
      const auto& ui = lf.info(uk);
      const auto& si = lf.info(sk);
      lr.rank = static_cast<std::int32_t>(di.shape[0]);
      std::memcpy(&lr.eff_scale, lf.data_ptr(si), sizeof(float));
      lr.down_off = lcur;
      luploads.push_back({dk, lcur});
      lcur += align64(di.data_bytes);
      lr.up_off = lcur;
      luploads.push_back({uk, lcur});
      lcur += align64(ui.data_bytes);
      max_lora_rank_ = std::max(max_lora_rank_, lr.rank);
    };

    for (std::int32_t l = 0; l < cfg_.num_layers; ++l) {
      const std::string p = "layers." + std::to_string(l) + ".proj.";
      auto& b = blocks_[static_cast<std::size_t>(l)];
      reg_lora(p + "q", b.lora_q);
      reg_lora(p + "k", b.lora_k);
      reg_lora(p + "v", b.lora_v);
      reg_lora(p + "o", b.lora_o);
      reg_lora(p + "ffn_up_gate", b.lora_ffn_up_gate);
      reg_lora(p + "ffn_down", b.lora_ffn_down);
    }

    if (lcur > 0) {
      gpu_lora_.allocate(ctx_, lcur);
      auto* ldst = gpu_lora_.as<std::uint8_t>();
      for (const auto& u : luploads) {
        const auto& info = lf.info(u.name);
        QWEDIT_CUDA_CHECK(cudaMemcpyAsync(ldst + u.off, lf.data_ptr(info), info.data_bytes,
                                          cudaMemcpyHostToDevice, stream));
      }
      QWEDIT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
  }

  loaded_ = true;
}

void MossDiT::unload() {
  gpu_lora_.reset();
  gpu_weights_.reset();
  blocks_.clear();
  max_lora_rank_ = 0;
  loaded_ = false;
}

std::size_t MossDiT::required_workspace_bytes(std::int32_t lat_h, std::int32_t lat_w,
                                              std::int32_t text_len) const noexcept {
  const std::size_t S = static_cast<std::size_t>(lat_h) * lat_w + static_cast<std::size_t>(text_len);
  const std::size_t D = static_cast<std::size_t>(cfg_.dim);
  const std::size_t F = static_cast<std::size_t>(cfg_.ffn_dim);
  const std::size_t max_mat_elems = static_cast<std::size_t>(2 * cfg_.ffn_dim) * cfg_.dim;  // 16384 * 3072

  std::size_t total = 0;
  total += align64(max_mat_elems * sizeof(__half));    // dequant_scratch (~96 MiB)
  total += align64(S * D * sizeof(__half));            // x [S, D]
  total += align64(S * D * sizeof(__half));            // y [S, D]
  // Shared union buffer: either (q, k, v, attn_out = 4*S*D) OR (ffn_up_gate = S*2F, ffn_act = S*F)
  const std::size_t attn_bytes = 4 * align64(S * D * sizeof(__half));
  const std::size_t ffn_bytes =
      align64(S * (2 * F) * sizeof(__half)) + align64(S * F * sizeof(__half));
  total += std::max(attn_bytes, ffn_bytes);
  // Small FP32 buffers for timestep / modulation / video_in / out_hwc
  total += align64(static_cast<std::size_t>(cfg_.freq_dim) * sizeof(float));
  total += align64(D * sizeof(float));       // t_hid1
  total += align64(D * sizeof(float));       // t_emb
  total += align64(6 * D * sizeof(float));   // mod [6, D]
  total += align64(2 * D * sizeof(float));   // head_mod [2, D]
  total += align64(static_cast<std::size_t>(lat_h) * lat_w * cfg_.latent_channels * sizeof(__half));
  if (max_lora_rank_ > 0) {
    total += align64(S * static_cast<std::size_t>(max_lora_rank_) * sizeof(__half));
  }
  return total;
}

void MossDiT::prepare_text(const __half* context_gpu, std::int32_t text_len,
                           const __half* rope_text, __half* refined_text_out, void* workspace,
                           std::size_t workspace_bytes) {
  if (!loaded_) throw std::runtime_error("MossDiT::prepare_text: not loaded");
  const std::size_t S = static_cast<std::size_t>(text_len);
  const std::size_t D = static_cast<std::size_t>(cfg_.dim);
  const std::size_t F = static_cast<std::size_t>(cfg_.ffn_dim);
  const std::size_t max_mat_elems = static_cast<std::size_t>(2 * cfg_.ffn_dim) * cfg_.dim;

  auto* base = static_cast<std::uint8_t*>(workspace);
  std::size_t off = 0;
  auto alloc = [&](std::size_t n) -> std::uint8_t* {
    if (off + align64(n) > workspace_bytes) {
      throw std::runtime_error("MossDiT::prepare_text: workspace overflow");
    }
    std::uint8_t* p = base + off;
    off += align64(n);
    return p;
  };

  auto* dequant = reinterpret_cast<__half*>(alloc(max_mat_elems * sizeof(__half)));
  auto* y = reinterpret_cast<__half*>(alloc(S * D * sizeof(__half)));
  auto* qkv = reinterpret_cast<__half*>(alloc(S * 3 * D * sizeof(__half)));
  auto* q = reinterpret_cast<__half*>(alloc(S * D * sizeof(__half)));
  auto* k = reinterpret_cast<__half*>(alloc(S * D * sizeof(__half)));
  auto* v = reinterpret_cast<__half*>(alloc(S * D * sizeof(__half)));
  auto* attn_out = reinterpret_cast<__half*>(alloc(S * D * sizeof(__half)));
  auto* ffn_up = reinterpret_cast<__half*>(alloc(S * F * sizeof(__half)));
  auto* ffn_gate = reinterpret_cast<__half*>(alloc(S * F * sizeof(__half)));

  cudaStream_t stream = ctx_->compute_stream();
  cublasHandle_t cublas = ctx_->cublas();
  const std::int32_t head_dim = cfg_.dim / cfg_.num_heads;

  // x = text_embedder.proj(context) -> refined_text_out [text_len, dim]
  kernels::linear_fp16(cublas, context_gpu, view(text_proj_), refined_text_out, text_len, dequant,
                       stream);

  for (int b = 0; b < 2; ++b) {
    const auto& tb = text_blocks_[b];
    kernels::rmsnorm_fp16(refined_text_out, half_ptr(tb.norm1), y, text_len, cfg_.dim, cfg_.rms_eps,
                          /*zero_centered=*/false, stream);
    kernels::linear_fp16(cublas, y, view(tb.qkv), qkv, text_len, dequant, stream);
    kernels::split_qkv_fp16(qkv, q, k, v, text_len, cfg_.dim, stream);
    kernels::qk_norm_inplace_fp16(q, half_ptr(tb.q_norm), text_len, cfg_.num_heads, head_dim,
                                  cfg_.rms_eps, false, stream);
    kernels::qk_norm_inplace_fp16(k, half_ptr(tb.k_norm), text_len, cfg_.num_heads, head_dim,
                                  cfg_.rms_eps, false, stream);
    kernels::moss_apply_rope_inplace_fp16(q, rope_text, text_len, cfg_.num_heads, head_dim, stream);
    kernels::moss_apply_rope_inplace_fp16(k, rope_text, text_len, cfg_.num_heads, head_dim, stream);
    kernels::flash_attention_fp16(q, k, v, attn_out, text_len, cfg_.num_heads, cfg_.num_heads,
                                  head_dim, /*causal=*/false, stream);
    kernels::linear_fp16(cublas, attn_out, view(tb.proj), y, text_len, dequant, stream);
    kernels::residual_add_fp16(refined_text_out, y, static_cast<std::int64_t>(text_len) * cfg_.dim,
                               stream);

    kernels::rmsnorm_fp16(refined_text_out, half_ptr(tb.norm2), y, text_len, cfg_.dim, cfg_.rms_eps,
                          /*zero_centered=*/false, stream);
    kernels::linear_fp16(cublas, y, view(tb.ffn_up), ffn_up, text_len, dequant, stream);
    kernels::linear_fp16(cublas, y, view(tb.ffn_gate), ffn_gate, text_len, dequant, stream);
    kernels::situ_split_fp16(ffn_up, ffn_gate, ffn_up, text_len, cfg_.ffn_dim, stream);
    kernels::linear_fp16(cublas, ffn_up, view(tb.ffn_down), y, text_len, dequant, stream);
    kernels::residual_add_fp16(refined_text_out, y, static_cast<std::int64_t>(text_len) * cfg_.dim,
                               stream);
  }
}

void MossDiT::forward(const float* latents_fp32, std::int32_t lat_h, std::int32_t lat_w,
                      float timestep, const __half* refined_text, std::int32_t text_len,
                      const __half* rope_full, const std::unordered_set<std::int32_t>& skip_layers,
                      float* pred_out_fp32, void* workspace, std::size_t workspace_bytes,
                      const DiTTapCapture* tap_cap,
                      const std::vector<DiTSteerOp>* steer_ops) {
  if (!loaded_) throw std::runtime_error("MossDiT::forward: not loaded");
  const std::int32_t img_len = lat_h * lat_w;
  const std::int32_t seq_len = img_len + text_len;
  const std::size_t need = required_workspace_bytes(lat_h, lat_w, text_len);
  if (workspace_bytes < need) {
    throw std::runtime_error("MossDiT::forward: workspace too small (" +
                             std::to_string(workspace_bytes) + " < " + std::to_string(need) + ")");
  }

  const std::size_t S = static_cast<std::size_t>(seq_len);
  const std::size_t D = static_cast<std::size_t>(cfg_.dim);
  const std::size_t F = static_cast<std::size_t>(cfg_.ffn_dim);
  const std::size_t max_mat_elems = static_cast<std::size_t>(2 * cfg_.ffn_dim) * cfg_.dim;

  auto* base = static_cast<std::uint8_t*>(workspace);
  std::size_t off = 0;
  auto alloc = [&](std::size_t n) -> std::uint8_t* {
    std::uint8_t* p = base + off;
    off += align64(n);
    return p;
  };

  auto* dequant = reinterpret_cast<__half*>(alloc(max_mat_elems * sizeof(__half)));
  auto* x = reinterpret_cast<__half*>(alloc(S * D * sizeof(__half)));
  auto* y = reinterpret_cast<__half*>(alloc(S * D * sizeof(__half)));

  // Union region for attention vs FFN
  const std::size_t attn_bytes = 4 * align64(S * D * sizeof(__half));
  const std::size_t ffn_bytes =
      align64(S * (2 * F) * sizeof(__half)) + align64(S * F * sizeof(__half));
  std::uint8_t* union_ptr = alloc(std::max(attn_bytes, ffn_bytes));

  auto* q_buf = reinterpret_cast<__half*>(union_ptr);
  auto* k_buf = reinterpret_cast<__half*>(union_ptr + align64(S * D * sizeof(__half)));
  auto* v_buf = reinterpret_cast<__half*>(union_ptr + 2 * align64(S * D * sizeof(__half)));
  auto* attn_out = reinterpret_cast<__half*>(union_ptr + 3 * align64(S * D * sizeof(__half)));

  auto* ffn_up_gate = reinterpret_cast<__half*>(union_ptr);
  auto* ffn_act = reinterpret_cast<__half*>(union_ptr + align64(S * (2 * F) * sizeof(__half)));

  auto* t_sin_gpu = reinterpret_cast<float*>(alloc(static_cast<std::size_t>(cfg_.freq_dim) * sizeof(float)));
  auto* t_hid1 = reinterpret_cast<float*>(alloc(D * sizeof(float)));
  auto* t_emb = reinterpret_cast<float*>(alloc(D * sizeof(float)));
  auto* mod_gpu = reinterpret_cast<float*>(alloc(6 * D * sizeof(float)));
  auto* head_mod_gpu = reinterpret_cast<float*>(alloc(2 * D * sizeof(float)));
  auto* lat_hwc = reinterpret_cast<__half*>(
      alloc(static_cast<std::size_t>(img_len) * cfg_.latent_channels * sizeof(__half)));
  __half* lora_scratch =
      (max_lora_rank_ > 0)
          ? reinterpret_cast<__half*>(alloc(S * static_cast<std::size_t>(max_lora_rank_) * sizeof(__half)))
          : nullptr;

  cudaStream_t stream = ctx_->compute_stream();
  cublasHandle_t cublas = ctx_->cublas();
  const std::int32_t head_dim = cfg_.dim / cfg_.num_heads;

  // 1. Exact FP64 sinusoid timestep embedding -> FP32 MLP -> mod [6, D] & head_mod [2, D]
  const std::int32_t half_f = cfg_.freq_dim / 2;
  std::vector<float> t_sin_host(static_cast<std::size_t>(cfg_.freq_dim));
  const double td = static_cast<double>(timestep);
  for (std::int32_t i = 0; i < half_f; ++i) {
    const double freq = std::pow(10000.0, -static_cast<double>(i) / static_cast<double>(half_f));
    const double phase = td * freq;
    t_sin_host[static_cast<std::size_t>(i)] = static_cast<float>(std::cos(phase));
    t_sin_host[static_cast<std::size_t>(i + half_f)] = static_cast<float>(std::sin(phase));
  }
  QWEDIT_CUDA_CHECK(cudaMemcpyAsync(t_sin_gpu, t_sin_host.data(),
                                    t_sin_host.size() * sizeof(float), cudaMemcpyHostToDevice,
                                    stream));
  kernels::linear_fp32(cublas, t_sin_gpu, fp32_ptr(time_fc1_w_), fp32_ptr(time_fc1_b_), t_hid1,
                       1, cfg_.dim, cfg_.freq_dim, stream);
  kernels::silu_inplace_fp32(t_hid1, cfg_.dim, stream);
  kernels::linear_fp32(cublas, t_hid1, fp32_ptr(time_fc2_w_), fp32_ptr(time_fc2_b_), t_emb,
                       1, cfg_.dim, cfg_.dim, stream);
  kernels::linear_fp32(cublas, t_emb, fp32_ptr(shared_mod_w_), fp32_ptr(shared_mod_b_), mod_gpu,
                       1, 6 * cfg_.dim, cfg_.dim, stream);
  kernels::linear_fp32(cublas, t_emb, fp32_ptr(head_mod_w_), fp32_ptr(head_mod_b_), head_mod_gpu,
                       1, 2 * cfg_.dim, cfg_.dim, stream);

  const float* shift_a = mod_gpu + 0 * D;
  const float* scale_a = mod_gpu + 1 * D;
  const float* gate_a = mod_gpu + 2 * D;
  const float* shift_f = mod_gpu + 3 * D;
  const float* scale_f = mod_gpu + 4 * D;
  const float* gate_f = mod_gpu + 5 * D;

  // 2. Embed image latents [C, HW] FP32 -> [HW, C] FP16 -> video_embedder -> x[0 : img_len]
  kernels::chw_fp32_to_hwc_fp16(latents_fp32, lat_hwc, cfg_.latent_channels, img_len, stream);
  kernels::linear_fp16(cublas, lat_hwc, view(video_embedder_), x, img_len, dequant, stream);
  // Concatenate refined text tokens right after image tokens: x[img_len : seq_len]
  QWEDIT_CUDA_CHECK(cudaMemcpyAsync(x + static_cast<std::size_t>(img_len) * D, refined_text,
                                    static_cast<std::size_t>(text_len) * D * sizeof(__half),
                                    cudaMemcpyDeviceToDevice, stream));

  // 3. 42 Single-Stream DiT Layers (with optional skip_layers)
  for (std::int32_t l = 0; l < cfg_.num_layers; ++l) {
    if (!skip_layers.empty() && skip_layers.count(l)) continue;
    const auto& blk = blocks_[static_cast<std::size_t>(l)];

    // Attention branch
    kernels::adaln_rmsnorm_fp16(x, half_ptr(blk.norm1), shift_a, scale_a, y, seq_len, cfg_.dim,
                                cfg_.rms_eps, stream);
    kernels::linear_fp16(cublas, y, view(blk.q), q_buf, seq_len, dequant, stream);
    kernels::apply_lora_fp16(cublas, y, lora_view(blk.lora_q), q_buf, seq_len, cfg_.dim, cfg_.dim,
                             lora_scratch);
    kernels::linear_fp16(cublas, y, view(blk.k), k_buf, seq_len, dequant, stream);
    kernels::apply_lora_fp16(cublas, y, lora_view(blk.lora_k), k_buf, seq_len, cfg_.dim, cfg_.dim,
                             lora_scratch);
    kernels::linear_fp16(cublas, y, view(blk.v), v_buf, seq_len, dequant, stream);
    kernels::apply_lora_fp16(cublas, y, lora_view(blk.lora_v), v_buf, seq_len, cfg_.dim, cfg_.dim,
                             lora_scratch);

    kernels::qk_norm_inplace_fp16(q_buf, half_ptr(blk.q_norm), seq_len, cfg_.num_heads, head_dim,
                                  cfg_.rms_eps, false, stream);
    kernels::qk_norm_inplace_fp16(k_buf, half_ptr(blk.k_norm), seq_len, cfg_.num_heads, head_dim,
                                  cfg_.rms_eps, false, stream);
    kernels::moss_apply_rope_inplace_fp16(q_buf, rope_full, seq_len, cfg_.num_heads, head_dim,
                                          stream);
    kernels::moss_apply_rope_inplace_fp16(k_buf, rope_full, seq_len, cfg_.num_heads, head_dim,
                                          stream);

    kernels::flash_attention_fp16(q_buf, k_buf, v_buf, attn_out, seq_len, cfg_.num_heads,
                                  cfg_.num_heads, head_dim, /*causal=*/false, stream);

    kernels::linear_fp16(cublas, attn_out, view(blk.o), y, seq_len, dequant, stream);
    kernels::apply_lora_fp16(cublas, attn_out, lora_view(blk.lora_o), y, seq_len, cfg_.dim,
                             cfg_.dim, lora_scratch);
    kernels::gated_residual_add_fp16(x, y, gate_a, seq_len, cfg_.dim, stream);

    // FFN branch
    kernels::adaln_rmsnorm_fp16(x, half_ptr(blk.norm2), shift_f, scale_f, y, seq_len, cfg_.dim,
                                cfg_.rms_eps, stream);
    kernels::linear_fp16(cublas, y, view(blk.ffn_up_gate), ffn_up_gate, seq_len, dequant, stream);
    kernels::apply_lora_fp16(cublas, y, lora_view(blk.lora_ffn_up_gate), ffn_up_gate, seq_len,
                             2 * cfg_.ffn_dim, cfg_.dim, lora_scratch);
    kernels::situ_fused_fp16(ffn_up_gate, ffn_act, seq_len, cfg_.ffn_dim, stream);
    kernels::linear_fp16(cublas, ffn_act, view(blk.ffn_down), y, seq_len, dequant, stream);
    kernels::apply_lora_fp16(cublas, ffn_act, lora_view(blk.lora_ffn_down), y, seq_len, cfg_.dim,
                             cfg_.ffn_dim, lora_scratch);
    kernels::gated_residual_add_fp16(x, y, gate_f, seq_len, cfg_.dim, stream);

    // Optional live Autobrane concept sculpting / orthogonal directional ablation
    if (steer_ops != nullptr && !steer_ops->empty()) {
      for (const auto& op : *steer_ops) {
        if (op.unit_dir_gpu != nullptr && l >= op.layer_min && l <= op.layer_max) {
          kernels::steer_residual_fp16(x, op.unit_dir_gpu, lat_h, lat_w, text_len, cfg_.dim,
                                       op.strength, op.ablate, op.apply_image, op.apply_text,
                                       op.box_x0, op.box_y0, op.box_x1, op.box_y1, stream);
        }
      }
    }

    // Optional live Autobrane 8-layer tap pooling & 16x16 L22 spatial patch capture
    if (tap_cap != nullptr) {
      if (tap_cap->taps_out_gpu != nullptr && tap_cap->tap_layers != nullptr) {
        for (std::int32_t ti = 0; ti < tap_cap->num_taps; ++ti) {
          if (tap_cap->tap_layers[ti] == l) {
            kernels::mean_pool_rows_fp16(x, tap_cap->taps_out_gpu + static_cast<std::size_t>(ti) * D,
                                         img_len, cfg_.dim, stream);
          }
        }
      }
      if (l == tap_cap->spatial_layer && tap_cap->spatial_grid_out_gpu != nullptr &&
          tap_cap->spatial_grid_h > 0 && tap_cap->spatial_grid_w > 0) {
        kernels::downsample_spatial_grid_fp16(x, tap_cap->spatial_grid_out_gpu, lat_h, lat_w,
                                              tap_cap->spatial_grid_h, tap_cap->spatial_grid_w,
                                              cfg_.dim, stream);
      }
    }
  }

  // 4. Final video head: norm + head_mod (shift=head[0], scale=head[1]) + final_linear_video
  const float* head_shift = head_mod_gpu;
  const float* head_scale = head_mod_gpu + D;
  kernels::adaln_rmsnorm_fp16(x, half_ptr(final_norm_video_), head_shift, head_scale, y, img_len,
                              cfg_.dim, cfg_.rms_eps, stream);
  kernels::linear_fp16(cublas, y, view(final_linear_video_), lat_hwc, img_len, dequant, stream);
  kernels::hwc_fp16_to_chw_fp32(lat_hwc, pred_out_fp32, img_len, cfg_.latent_channels, stream);
}

}  // namespace qwedit::moss
