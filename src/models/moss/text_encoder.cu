#include "models/moss/text_encoder.h"

#include "kernels/attn/flash_attn.h"
#include "kernels/dit/dit_ops.h"
#include "kernels/gdn/gdn_ops.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace qwedit::moss {
namespace {

constexpr std::size_t align64(std::size_t n) { return (n + 63u) & ~std::size_t(63u); }

kernels::QuantMatrixView make_mat(const std::uint8_t* base,
                                  const auto& sl) {
  kernels::QuantMatrixView mv;
  mv.dtype = sl.dtype;
  mv.out_features = sl.rows;
  mv.in_features = sl.cols;
  mv.data = base + sl.data_off;
  mv.scales = (sl.dtype == core::DType::INT4_G64 || sl.dtype == core::DType::INT6_G64)
                  ? reinterpret_cast<const __half*>(base + sl.scale_off)
                  : nullptr;
  mv.bias = nullptr;
  return mv;
}

}  // namespace

Qwen35TextEncoder::Qwen35TextEncoder(core::DeviceContext* ctx, const Qwen35TextConfig& cfg)
    : ctx_(ctx), cfg_(cfg) {}

Qwen35TextEncoder::~Qwen35TextEncoder() { unload(); }

void Qwen35TextEncoder::load(const std::filesystem::path& qpack_path) {
  unload();
  qpack_.open(qpack_path);

  const auto& emb_info = qpack_.info("language_model.embed_tokens.weight");
  if (emb_info.dtype != core::DType::FP16) {
    throw std::runtime_error("Qwen35TextEncoder: embed_tokens must be fp16");
  }
  embed_tokens_cpu_ = reinterpret_cast<const __half*>(qpack_.data_ptr(emb_info));

  const auto& fn_info = qpack_.info("language_model.norm.weight");
  final_norm_cpu_.resize(static_cast<std::size_t>(cfg_.hidden_size));
  std::memcpy(final_norm_cpu_.data(), qpack_.data_ptr(fn_info),
              final_norm_cpu_.size() * sizeof(__half));

  // First pass: measure each layer blob size so we allocate one contiguous pinned buffer.
  layers_.resize(static_cast<std::size_t>(cfg_.num_layers));
  std::size_t total_pinned = 0;
  max_layer_bytes_ = 0;

  auto plan_tensor = [&](const std::string& name, TensorSlice& sl, std::size_t& cursor) {
    const auto& info = qpack_.info(name);
    sl.dtype = info.dtype;
    if (info.shape.size() >= 2) {
      sl.rows = static_cast<std::int32_t>(info.shape[0]);
      sl.cols = static_cast<std::int32_t>(info.shape[1]);
    } else if (info.shape.size() == 1) {
      sl.rows = static_cast<std::int32_t>(info.shape[0]);
      sl.cols = 1;
    }
    sl.data_off = cursor;
    cursor += align64(info.data_bytes);
    if (info.scale_bytes > 0) {
      sl.scale_off = cursor;
      cursor += align64(info.scale_bytes);
    } else {
      sl.scale_off = 0;
    }
  };

  for (std::int32_t l = 0; l < cfg_.num_layers; ++l) {
    const std::string pfx = "language_model.layers." + std::to_string(l) + ".";
    auto& lay = layers_[static_cast<std::size_t>(l)];
    lay.is_full_attn = (cfg_.layer_types[static_cast<std::size_t>(l)] == "full_attention");
    lay.host_offset = total_pinned;

    std::size_t cur = 0;
    plan_tensor(pfx + "input_layernorm.weight", lay.input_norm, cur);
    plan_tensor(pfx + "post_attention_layernorm.weight", lay.post_norm, cur);
    plan_tensor(pfx + "mlp.gate_proj.weight", lay.mlp_gate, cur);
    plan_tensor(pfx + "mlp.up_proj.weight", lay.mlp_up, cur);
    plan_tensor(pfx + "mlp.down_proj.weight", lay.mlp_down, cur);

    if (lay.is_full_attn) {
      plan_tensor(pfx + "self_attn.q_proj.weight", lay.attn_q, cur);
      plan_tensor(pfx + "self_attn.k_proj.weight", lay.attn_k, cur);
      plan_tensor(pfx + "self_attn.v_proj.weight", lay.attn_v, cur);
      plan_tensor(pfx + "self_attn.o_proj.weight", lay.attn_o, cur);
      plan_tensor(pfx + "self_attn.q_norm.weight", lay.attn_q_norm, cur);
      plan_tensor(pfx + "self_attn.k_norm.weight", lay.attn_k_norm, cur);
    } else {
      plan_tensor(pfx + "linear_attn.in_proj_qkv.weight", lay.gdn_qkv, cur);
      plan_tensor(pfx + "linear_attn.in_proj_z.weight", lay.gdn_z, cur);
      plan_tensor(pfx + "linear_attn.in_proj_a.weight", lay.gdn_a, cur);
      plan_tensor(pfx + "linear_attn.in_proj_b.weight", lay.gdn_b, cur);
      plan_tensor(pfx + "linear_attn.out_proj.weight", lay.gdn_out, cur);
      plan_tensor(pfx + "linear_attn.conv1d.weight", lay.gdn_conv_w, cur);
      plan_tensor(pfx + "linear_attn.A_log", lay.gdn_A_log, cur);
      plan_tensor(pfx + "linear_attn.dt_bias", lay.gdn_dt_bias, cur);
      plan_tensor(pfx + "linear_attn.norm.weight", lay.gdn_norm, cur);
    }

    lay.total_bytes = align64(cur);
    total_pinned += lay.total_bytes;
    max_layer_bytes_ = std::max(max_layer_bytes_, lay.total_bytes);
  }

  // Copy all layer payloads into pinned host RAM for peak PCIe DMA throughput.
  ctx_->bind();
  pinned_layers_.allocate(total_pinned);
  auto copy_tensor = [&](const std::string& name, const TensorSlice& sl, std::uint8_t* dst_base) {
    const auto& info = qpack_.info(name);
    std::memcpy(dst_base + sl.data_off, qpack_.data_ptr(info), info.data_bytes);
    if (info.scale_bytes > 0) {
      std::memcpy(dst_base + sl.scale_off, qpack_.scale_ptr(info), info.scale_bytes);
    }
  };

  for (std::int32_t l = 0; l < cfg_.num_layers; ++l) {
    const std::string pfx = "language_model.layers." + std::to_string(l) + ".";
    const auto& lay = layers_[static_cast<std::size_t>(l)];
    std::uint8_t* dst = pinned_layers_.bytes_ptr() + lay.host_offset;

    copy_tensor(pfx + "input_layernorm.weight", lay.input_norm, dst);
    copy_tensor(pfx + "post_attention_layernorm.weight", lay.post_norm, dst);
    copy_tensor(pfx + "mlp.gate_proj.weight", lay.mlp_gate, dst);
    copy_tensor(pfx + "mlp.up_proj.weight", lay.mlp_up, dst);
    copy_tensor(pfx + "mlp.down_proj.weight", lay.mlp_down, dst);

    if (lay.is_full_attn) {
      copy_tensor(pfx + "self_attn.q_proj.weight", lay.attn_q, dst);
      copy_tensor(pfx + "self_attn.k_proj.weight", lay.attn_k, dst);
      copy_tensor(pfx + "self_attn.v_proj.weight", lay.attn_v, dst);
      copy_tensor(pfx + "self_attn.o_proj.weight", lay.attn_o, dst);
      copy_tensor(pfx + "self_attn.q_norm.weight", lay.attn_q_norm, dst);
      copy_tensor(pfx + "self_attn.k_norm.weight", lay.attn_k_norm, dst);
    } else {
      copy_tensor(pfx + "linear_attn.in_proj_qkv.weight", lay.gdn_qkv, dst);
      copy_tensor(pfx + "linear_attn.in_proj_z.weight", lay.gdn_z, dst);
      copy_tensor(pfx + "linear_attn.in_proj_a.weight", lay.gdn_a, dst);
      copy_tensor(pfx + "linear_attn.in_proj_b.weight", lay.gdn_b, dst);
      copy_tensor(pfx + "linear_attn.out_proj.weight", lay.gdn_out, dst);
      copy_tensor(pfx + "linear_attn.conv1d.weight", lay.gdn_conv_w, dst);
      copy_tensor(pfx + "linear_attn.A_log", lay.gdn_A_log, dst);
      copy_tensor(pfx + "linear_attn.dt_bias", lay.gdn_dt_bias, dst);
      copy_tensor(pfx + "linear_attn.norm.weight", lay.gdn_norm, dst);
    }
  }

  for (int i = 0; i < 2; ++i) {
    QWEDIT_CUDA_CHECK(cudaEventCreateWithFlags(&copy_done_[i], cudaEventDisableTiming));
    QWEDIT_CUDA_CHECK(cudaEventCreateWithFlags(&compute_done_[i], cudaEventDisableTiming));
  }
  loaded_ = true;
}

void Qwen35TextEncoder::unload() {
  for (int i = 0; i < 2; ++i) {
    if (copy_done_[i]) {
      cudaEventDestroy(copy_done_[i]);
      copy_done_[i] = nullptr;
    }
    if (compute_done_[i]) {
      cudaEventDestroy(compute_done_[i]);
      compute_done_[i] = nullptr;
    }
  }
  pinned_layers_.reset();
  layers_.clear();
  final_norm_cpu_.clear();
  embed_tokens_cpu_ = nullptr;
  qpack_.close();
  max_layer_bytes_ = 0;
  loaded_ = false;
}

std::size_t Qwen35TextEncoder::required_workspace_bytes(std::int32_t max_seq_len) const noexcept {
  const std::size_t H = static_cast<std::size_t>(cfg_.hidden_size);
  const std::size_t I = static_cast<std::size_t>(cfg_.intermediate_size);
  const std::size_t T = static_cast<std::size_t>(max_seq_len);
  const std::size_t qkv_c = static_cast<std::size_t>(
      2 * cfg_.linear_num_key_heads * cfg_.linear_head_dim +
      cfg_.linear_num_value_heads * cfg_.linear_head_dim);
  const std::size_t q_full_c = static_cast<std::size_t>(cfg_.num_attention_heads * cfg_.head_dim * 2);

  std::size_t total = 0;
  total += 2 * align64(max_layer_bytes_);                           // 2 ping-pong layer slots
  total += align64(std::max(I, qkv_c) * H * sizeof(__half));        // dequant scratch (~96 MiB)
  total += align64(T * H * sizeof(__half));                         // x_cur
  total += align64(T * H * sizeof(__half));                         // x_norm
  total += align64(T * std::max({qkv_c, q_full_c, I}) * sizeof(__half));  // buf_a
  total += align64(T * std::max({qkv_c, I}) * sizeof(__half));      // buf_b
  total += align64(T * H * sizeof(__half));                         // buf_c (z / q / attn_out)
  total += align64(T * H * sizeof(__half));                         // buf_d (gate / core)
  total += align64(T * H * sizeof(__half));                         // buf_e (k+v / out)
  total += align64(T * static_cast<std::size_t>(cfg_.linear_num_value_heads) * 2 * sizeof(float));  // a, b fp32
  total += align64(H * sizeof(__half));                             // final_norm_gpu
  return total;
}

void Qwen35TextEncoder::encode(const std::vector<std::int32_t>& token_ids, __half* out_gpu,
                               void* workspace, std::size_t workspace_bytes) {
  if (!loaded_) throw std::runtime_error("Qwen35TextEncoder::encode: not loaded");
  const std::int32_t T = static_cast<std::int32_t>(token_ids.size());
  if (T <= 0) throw std::runtime_error("Qwen35TextEncoder::encode: empty token_ids");

  const std::size_t need = required_workspace_bytes(T);
  if (workspace_bytes < need) {
    throw std::runtime_error("Qwen35TextEncoder: workspace too small (" +
                             std::to_string(workspace_bytes) + " < " + std::to_string(need) + ")");
  }

  ctx_->bind();
  const std::size_t H = static_cast<std::size_t>(cfg_.hidden_size);
  const std::size_t I = static_cast<std::size_t>(cfg_.intermediate_size);
  const std::size_t qkv_c = static_cast<std::size_t>(
      2 * cfg_.linear_num_key_heads * cfg_.linear_head_dim +
      cfg_.linear_num_value_heads * cfg_.linear_head_dim);
  const std::size_t q_full_c = static_cast<std::size_t>(cfg_.num_attention_heads * cfg_.head_dim * 2);

  // Carve workspace deterministically
  auto* base = static_cast<std::uint8_t*>(workspace);
  std::size_t off = 0;
  auto alloc = [&](std::size_t n) -> std::uint8_t* {
    std::uint8_t* p = base + off;
    off += align64(n);
    return p;
  };

  std::uint8_t* slot_gpu[2];
  slot_gpu[0] = alloc(max_layer_bytes_);
  slot_gpu[1] = alloc(max_layer_bytes_);
  auto* dequant_scratch = reinterpret_cast<__half*>(alloc(std::max(I, qkv_c) * H * sizeof(__half)));
  auto* x_cur = reinterpret_cast<__half*>(alloc(static_cast<std::size_t>(T) * H * sizeof(__half)));
  auto* x_norm = reinterpret_cast<__half*>(alloc(static_cast<std::size_t>(T) * H * sizeof(__half)));
  auto* buf_a = reinterpret_cast<__half*>(
      alloc(static_cast<std::size_t>(T) * std::max({qkv_c, q_full_c, I}) * sizeof(__half)));
  auto* buf_b = reinterpret_cast<__half*>(
      alloc(static_cast<std::size_t>(T) * std::max({qkv_c, I}) * sizeof(__half)));
  auto* buf_c = reinterpret_cast<__half*>(alloc(static_cast<std::size_t>(T) * H * sizeof(__half)));
  auto* buf_d = reinterpret_cast<__half*>(alloc(static_cast<std::size_t>(T) * H * sizeof(__half)));
  auto* buf_e = reinterpret_cast<__half*>(alloc(static_cast<std::size_t>(T) * H * sizeof(__half)));
  auto* ab_fp32 = reinterpret_cast<float*>(
      alloc(static_cast<std::size_t>(T) * cfg_.linear_num_value_heads * 2 * sizeof(float)));
  auto* final_norm_gpu = reinterpret_cast<__half*>(alloc(H * sizeof(__half)));

  // 1. CPU embed_tokens lookup -> H2D
  std::vector<__half> emb_host(static_cast<std::size_t>(T) * H);
  for (std::int32_t t = 0; t < T; ++t) {
    const std::int32_t id = token_ids[static_cast<std::size_t>(t)];
    if (id < 0 || id >= cfg_.vocab_size) {
      throw std::runtime_error("Qwen35TextEncoder: token id out of range: " + std::to_string(id));
    }
    std::memcpy(emb_host.data() + static_cast<std::size_t>(t) * H,
                embed_tokens_cpu_ + static_cast<std::size_t>(id) * H,
                H * sizeof(__half));
  }

  cudaStream_t cstream = ctx_->compute_stream();
  cudaStream_t dstream = ctx_->copy_stream();
  cublasHandle_t cublas = ctx_->cublas();

  QWEDIT_CUDA_CHECK(cudaMemcpyAsync(x_cur, emb_host.data(), emb_host.size() * sizeof(__half),
                                    cudaMemcpyHostToDevice, cstream));
  QWEDIT_CUDA_CHECK(cudaMemcpyAsync(final_norm_gpu, final_norm_cpu_.data(), H * sizeof(__half),
                                    cudaMemcpyHostToDevice, cstream));

  // Kick off layer 0 async H2D copy into slot 0
  QWEDIT_CUDA_CHECK(cudaMemcpyAsync(slot_gpu[0],
                                    pinned_layers_.bytes_ptr() + layers_[0].host_offset,
                                    layers_[0].total_bytes, cudaMemcpyHostToDevice, dstream));
  QWEDIT_CUDA_CHECK(cudaEventRecord(copy_done_[0], dstream));

  const std::int32_t rotary_dim =
      static_cast<std::int32_t>(cfg_.head_dim * cfg_.partial_rotary_factor);
  const std::int32_t kv_dim = cfg_.num_key_value_heads * cfg_.head_dim;

  for (std::int32_t l = 0; l < cfg_.num_layers; ++l) {
    const int cur_slot = l & 1;
    const int nxt_slot = (l + 1) & 1;

    // Wait for current layer weights to finish transferring
    QWEDIT_CUDA_CHECK(cudaStreamWaitEvent(cstream, copy_done_[cur_slot], 0));

    // Prefetch layer l+1 into nxt_slot (waiting for prior compute on nxt_slot if l >= 1)
    if (l + 1 < cfg_.num_layers) {
      if (l >= 1) {
        QWEDIT_CUDA_CHECK(cudaStreamWaitEvent(dstream, compute_done_[nxt_slot], 0));
      }
      const auto& nxt = layers_[static_cast<std::size_t>(l + 1)];
      QWEDIT_CUDA_CHECK(cudaMemcpyAsync(slot_gpu[nxt_slot],
                                        pinned_layers_.bytes_ptr() + nxt.host_offset,
                                        nxt.total_bytes, cudaMemcpyHostToDevice, dstream));
      QWEDIT_CUDA_CHECK(cudaEventRecord(copy_done_[nxt_slot], dstream));
    }

    const auto& lay = layers_[static_cast<std::size_t>(l)];
    const std::uint8_t* wbase = slot_gpu[cur_slot];

    // Pre-norm (Qwen3.5 uses zero-centered RMSNorm: 1 + weight)
    kernels::rmsnorm_fp16(x_cur, reinterpret_cast<const __half*>(wbase + lay.input_norm.data_off),
                          x_norm, T, cfg_.hidden_size, cfg_.rms_eps, /*zero_centered=*/true,
                          cstream);

    if (lay.is_full_attn) {
      // q_proj -> [T, Hq * 2 * D] -> split Q [T, Hq*D], Gate [T, Hq*D]
      kernels::linear_fp16(cublas, x_norm, make_mat(wbase, lay.attn_q), buf_a, T, dequant_scratch,
                           cstream);
      kernels::qwen_split_q_gate_fp16(buf_a, buf_c, buf_d, T, cfg_.num_attention_heads,
                                      cfg_.head_dim, cstream);
      // k_proj, v_proj -> buf_e [T, kv_dim] and buf_e + T*kv_dim
      __half* k_buf = buf_e;
      __half* v_buf = buf_e + static_cast<std::size_t>(T) * kv_dim;
      kernels::linear_fp16(cublas, x_norm, make_mat(wbase, lay.attn_k), k_buf, T, dequant_scratch,
                           cstream);
      kernels::linear_fp16(cublas, x_norm, make_mat(wbase, lay.attn_v), v_buf, T, dequant_scratch,
                           cstream);

      // QK RMSNorm (zero-centered)
      kernels::qk_norm_inplace_fp16(buf_c,
                                    reinterpret_cast<const __half*>(wbase + lay.attn_q_norm.data_off),
                                    T, cfg_.num_attention_heads, cfg_.head_dim, cfg_.rms_eps,
                                    /*zero_centered=*/true, cstream);
      kernels::qk_norm_inplace_fp16(k_buf,
                                    reinterpret_cast<const __half*>(wbase + lay.attn_k_norm.data_off),
                                    T, cfg_.num_key_value_heads, cfg_.head_dim, cfg_.rms_eps,
                                    /*zero_centered=*/true, cstream);

      // Partial 1D RoPE (rotary_dim = 64 of 256)
      kernels::qwen_apply_partial_rope_inplace_fp16(buf_c, T, cfg_.num_attention_heads,
                                                    cfg_.head_dim, rotary_dim, cfg_.rope_theta,
                                                    cstream);
      kernels::qwen_apply_partial_rope_inplace_fp16(k_buf, T, cfg_.num_key_value_heads,
                                                    cfg_.head_dim, rotary_dim, cfg_.rope_theta,
                                                    cstream);

      // Causal GQA FlashAttention -> buf_b [T, Hq * D]
      kernels::flash_attention_fp16(buf_c, k_buf, v_buf, buf_b, T, cfg_.num_attention_heads,
                                    cfg_.num_key_value_heads, cfg_.head_dim, /*causal=*/true,
                                    cstream);

      // Output gate: attn *= sigmoid(gate)
      kernels::sigmoid_gate_mul_inplace_fp16(
          buf_b, buf_d, static_cast<std::int64_t>(T) * cfg_.num_attention_heads * cfg_.head_dim,
          cstream);

      // o_proj -> buf_c -> residual add into x_cur
      kernels::linear_fp16(cublas, buf_b, make_mat(wbase, lay.attn_o), buf_c, T, dequant_scratch,
                           cstream);
      kernels::residual_add_fp16(x_cur, buf_c, static_cast<std::int64_t>(T) * cfg_.hidden_size,
                                 cstream);
    } else {
      // Gated DeltaNet
      const std::int32_t C_qkv = static_cast<std::int32_t>(qkv_c);
      kernels::linear_fp16(cublas, x_norm, make_mat(wbase, lay.gdn_qkv), buf_a, T, dequant_scratch,
                           cstream);
      kernels::linear_fp16(cublas, x_norm, make_mat(wbase, lay.gdn_z), buf_c, T, dequant_scratch,
                           cstream);
      float* a_ptr = ab_fp32;
      float* b_ptr = ab_fp32 + static_cast<std::size_t>(T) * cfg_.linear_num_value_heads;
      kernels::linear_fp16_to_fp32(cublas, x_norm, make_mat(wbase, lay.gdn_a), a_ptr, T,
                                   dequant_scratch, cstream);
      kernels::linear_fp16_to_fp32(cublas, x_norm, make_mat(wbase, lay.gdn_b), b_ptr, T,
                                   dequant_scratch, cstream);

      // Causal conv1d + SiLU -> buf_b [T, C_qkv]
      kernels::gdn_conv1d_silu_fp16(buf_a,
                                    reinterpret_cast<const float*>(wbase + lay.gdn_conv_w.data_off),
                                    buf_b, T, C_qkv, cstream);

      // GDN recurrent prefill -> buf_d [T, Hv * D]
      kernels::gdn_prefill_fp16(buf_b, a_ptr, b_ptr,
                                reinterpret_cast<const float*>(wbase + lay.gdn_A_log.data_off),
                                reinterpret_cast<const float*>(wbase + lay.gdn_dt_bias.data_off),
                                buf_d, T, cfg_.linear_num_key_heads, cfg_.linear_num_value_heads,
                                cfg_.linear_head_dim, 1e-6f, cstream);

      // Gated RMSNorm -> buf_e [T, Hv * D]
      kernels::gdn_rmsnorm_gated_fp16(buf_d, buf_c,
                                      reinterpret_cast<const float*>(wbase + lay.gdn_norm.data_off),
                                      buf_e, T * cfg_.linear_num_value_heads, cfg_.linear_head_dim,
                                      cfg_.rms_eps, cstream);

      // out_proj -> buf_c -> residual add into x_cur
      kernels::linear_fp16(cublas, buf_e, make_mat(wbase, lay.gdn_out), buf_c, T, dequant_scratch,
                           cstream);
      kernels::residual_add_fp16(x_cur, buf_c, static_cast<std::int64_t>(T) * cfg_.hidden_size,
                                 cstream);
    }

    // Post-attention RMSNorm + SwiGLU MLP
    kernels::rmsnorm_fp16(x_cur, reinterpret_cast<const __half*>(wbase + lay.post_norm.data_off),
                          x_norm, T, cfg_.hidden_size, cfg_.rms_eps, /*zero_centered=*/true,
                          cstream);
    kernels::linear_fp16(cublas, x_norm, make_mat(wbase, lay.mlp_gate), buf_a, T, dequant_scratch,
                         cstream);
    kernels::linear_fp16(cublas, x_norm, make_mat(wbase, lay.mlp_up), buf_b, T, dequant_scratch,
                         cstream);
    kernels::swiglu_fp16(buf_a, buf_b, buf_a, T, cfg_.intermediate_size, cstream);
    kernels::linear_fp16(cublas, buf_a, make_mat(wbase, lay.mlp_down), buf_c, T, dequant_scratch,
                         cstream);
    kernels::residual_add_fp16(x_cur, buf_c, static_cast<std::int64_t>(T) * cfg_.hidden_size,
                               cstream);

    // Signal slot is safe to overwrite by next copy
    QWEDIT_CUDA_CHECK(cudaEventRecord(compute_done_[cur_slot], cstream));
  }

  // Final zero-centered RMSNorm -> out_gpu [T, H]
  kernels::rmsnorm_fp16(x_cur, final_norm_gpu, out_gpu, T, cfg_.hidden_size, cfg_.rms_eps,
                        /*zero_centered=*/true, cstream);
  QWEDIT_CUDA_CHECK(cudaStreamSynchronize(cstream));
}

}  // namespace qwedit::moss
