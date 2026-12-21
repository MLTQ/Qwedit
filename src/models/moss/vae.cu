#include "models/moss/vae.h"

#include "kernels/vae/vae_ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace qwedit::moss {
namespace {

constexpr std::size_t align64(std::size_t n) { return (n + 63u) & ~std::size_t(63u); }
constexpr std::int32_t kMaxTileLat = 36;  // 36 * 16 = 576 px -> 1024x1024 is just 2x2 tiles!
constexpr std::int32_t kOverlapLat = 4;   // 64 px overlap
constexpr std::size_t kColScratchBytes = std::size_t(64) * 1024 * 1024;  // 64 MiB strip cap

}  // namespace

Flux2VaeDecoder::Flux2VaeDecoder(core::DeviceContext* ctx, const Flux2VaeConfig& cfg)
    : ctx_(ctx), cfg_(cfg) {}

Flux2VaeDecoder::~Flux2VaeDecoder() { unload(); }

void Flux2VaeDecoder::load(const std::filesystem::path& qpack_path) {
  unload();
  core::QPackFile qf(qpack_path);

  struct Item {
    std::string name;
    std::size_t off = 0;
  };
  std::vector<Item> items;
  std::size_t cur = 0;

  auto reg_vec = [&](const std::string& name) -> std::size_t {
    const auto& info = qf.info(name);
    const std::size_t off = cur;
    items.push_back({name, off});
    cur += align64(info.data_bytes);
    return off;
  };

  auto reg_norm = [&](const std::string& pfx, NormRef& nr) {
    nr.w_off = reg_vec(pfx + ".weight");
    nr.b_off = reg_vec(pfx + ".bias");
  };

  auto reg_conv = [&](const std::string& pfx, ConvRef& cr) {
    const auto& wi = qf.info(pfx + ".weight");
    cr.w_off = reg_vec(pfx + ".weight");
    cr.b_off = reg_vec(pfx + ".bias");
    cr.c_out = static_cast<std::int32_t>(wi.shape[0]);
    cr.c_in = static_cast<std::int32_t>(wi.shape[1]);
    cr.k = (wi.shape.size() == 4) ? static_cast<std::int32_t>(wi.shape[2]) : 1;
  };

  auto reg_resnet = [&](const std::string& pfx, ResnetRef& r) {
    reg_norm(pfx + ".norm1", r.norm1);
    reg_conv(pfx + ".conv1", r.conv1);
    reg_norm(pfx + ".norm2", r.norm2);
    reg_conv(pfx + ".conv2", r.conv2);
    if (qf.has(pfx + ".conv_shortcut.weight")) {
      r.has_shortcut = true;
      reg_conv(pfx + ".conv_shortcut", r.shortcut);
    } else {
      r.has_shortcut = false;
    }
  };

  bn_mean_off_ = reg_vec("bn.running_mean");
  bn_var_off_ = reg_vec("bn.running_var");
  reg_conv("post_quant_conv", post_quant_conv_);
  reg_conv("decoder.conv_in", conv_in_);

  reg_resnet("decoder.mid_block.resnets.0", mid_res0_);
  has_mid_attn_ = cfg_.mid_block_add_attention &&
                  qf.has("decoder.mid_block.attentions.0.to_q.weight");
  if (has_mid_attn_) {
    const std::string ap = "decoder.mid_block.attentions.0";
    reg_norm(ap + ".group_norm", mid_attn_.group_norm);
    reg_conv(ap + ".to_q", mid_attn_.to_q);
    reg_conv(ap + ".to_k", mid_attn_.to_k);
    reg_conv(ap + ".to_v", mid_attn_.to_v);
    reg_conv(ap + ".to_out.0", mid_attn_.to_out);
  }
  reg_resnet("decoder.mid_block.resnets.1", mid_res1_);

  const std::size_t n_up = cfg_.decoder_block_out_channels.size();
  up_blocks_.clear();
  up_blocks_.resize(n_up);
  for (std::size_t i = 0; i < n_up; ++i) {
    const std::string up = "decoder.up_blocks." + std::to_string(i);
    auto& blk = up_blocks_[i];
    const int n_res = cfg_.layers_per_block + 1;
    blk.resnets.resize(static_cast<std::size_t>(n_res));
    for (int r = 0; r < n_res; ++r) {
      reg_resnet(up + ".resnets." + std::to_string(r), blk.resnets[static_cast<std::size_t>(r)]);
    }
    if (qf.has(up + ".upsamplers.0.conv.weight")) {
      blk.has_upsampler = true;
      reg_conv(up + ".upsamplers.0.conv", blk.upsampler);
    }
  }

  reg_norm("decoder.conv_norm_out", conv_norm_out_);
  reg_conv("decoder.conv_out", conv_out_);

  ctx_->bind();
  gpu_weights_.allocate(ctx_, cur);
  cudaStream_t stream = ctx_->compute_stream();
  auto* dst = gpu_weights_.as<std::uint8_t>();
  for (const auto& it : items) {
    const auto& info = qf.info(it.name);
    QWEDIT_CUDA_CHECK(cudaMemcpyAsync(dst + it.off, qf.data_ptr(info), info.data_bytes,
                                      cudaMemcpyHostToDevice, stream));
  }
  QWEDIT_CUDA_CHECK(cudaStreamSynchronize(stream));
  loaded_ = true;
}

void Flux2VaeDecoder::unload() {
  gpu_weights_.reset();
  up_blocks_.clear();
  loaded_ = false;
}

std::size_t Flux2VaeDecoder::required_workspace_bytes() const noexcept {
  // Max spatial size for a kMaxTileLat x kMaxTileLat tile:
  //   up_blocks.3 input/output: C <= 192 at 576x576 (wait: up_blocks.2 upsampler outputs
  //   C=192 at 576x576 = 192 * 576 * 576 * 4 = 243 MiB! Then resnet.0 takes 192 -> 96 = 121.5 MiB!)
  // Let's keep tile_lat = 32 (512x512 px):
  //   C=192 at 512x512 = 192 * 512 * 512 * 4 = 192 MiB
  //   C=96  at 512x512 =  96 * 512 * 512 * 4 =  96 MiB
  //   buf_a (192 MiB) + buf_b (128 MiB) + buf_c (96 MiB) + col (64 MiB) = 480 MiB!
  const std::size_t tile_px = static_cast<std::size_t>(kMaxTileLat) * 16;
  const std::int32_t c_last = cfg_.decoder_block_out_channels.empty()
                                  ? 96
                                  : cfg_.decoder_block_out_channels[0];
  const std::int32_t c_prev = (cfg_.decoder_block_out_channels.size() >= 2)
                                  ? cfg_.decoder_block_out_channels[1]
                                  : (c_last * 2);
  const std::size_t max_in_buf = static_cast<std::size_t>(c_prev) * tile_px * tile_px * sizeof(float);
  const std::size_t max_out_buf = static_cast<std::size_t>(c_last) * tile_px * tile_px * sizeof(float);
  // Need 1 big buffer (up to c_prev @ full res) + 2 medium buffers (c_last @ full res) + col + tile_lat
  return align64(max_in_buf) + 2 * align64(std::max(max_out_buf, max_in_buf / 2)) +
         align64(kColScratchBytes) + align64(static_cast<std::size_t>(128) * kMaxTileLat * kMaxTileLat * 4);
}

void Flux2VaeDecoder::run_resnet(const ResnetRef& r, const float* in, float* out, float* tmp,
                                 float* col, std::size_t col_bytes, std::int32_t H,
                                 std::int32_t W) {
  cudaStream_t s = ctx_->compute_stream();
  cublasHandle_t cb = ctx_->cublas();
  constexpr float kEps = 1e-6f;

  // norm1 + silu -> tmp [c_in, H, W]
  kernels::groupnorm_silu_fp32(in, fp32(r.norm1.w_off), fp32(r.norm1.b_off), tmp,
                               r.conv1.c_in, H, W, cfg_.norm_num_groups, kEps, true, s);
  // conv1 -> out [c_out, H, W]
  kernels::conv2d_fp32(cb, tmp, fp32(r.conv1.w_off), fp32(r.conv1.b_off), out,
                       r.conv1.c_in, H, W, r.conv1.c_out, 3, 3, 1, 1, col, col_bytes, s);
  // norm2 + silu -> tmp [c_out, H, W]
  kernels::groupnorm_silu_fp32(out, fp32(r.norm2.w_off), fp32(r.norm2.b_off), tmp,
                               r.conv2.c_out, H, W, cfg_.norm_num_groups, kEps, true, s);
  // conv2 -> out [c_out, H, W]
  kernels::conv2d_fp32(cb, tmp, fp32(r.conv2.w_off), fp32(r.conv2.b_off), out,
                       r.conv2.c_in, H, W, r.conv2.c_out, 3, 3, 1, 1, col, col_bytes, s);

  const std::int64_t n = static_cast<std::int64_t>(r.conv2.c_out) * H * W;
  if (r.has_shortcut) {
    // shortcut(in) -> tmp [c_out, H, W]
    kernels::conv2d_fp32(cb, in, fp32(r.shortcut.w_off), fp32(r.shortcut.b_off), tmp,
                         r.shortcut.c_in, H, W, r.shortcut.c_out, 1, 1, 1, 0, nullptr, 0, s);
    kernels::add_fp32(out, tmp, out, n, s);
  } else {
    kernels::add_fp32(out, in, out, n, s);
  }
}

void Flux2VaeDecoder::decode_tile_to_host(const float* lat_tile_gpu, std::int32_t tile_h,
                                          std::int32_t tile_w, void* workspace,
                                          std::size_t workspace_bytes,
                                          std::vector<float>& out_chw_host) {
  cudaStream_t s = ctx_->compute_stream();
  cublasHandle_t cb = ctx_->cublas();

  const std::size_t tile_px = static_cast<std::size_t>(kMaxTileLat) * 16;
  const std::int32_t c_last = cfg_.decoder_block_out_channels[0];
  const std::int32_t c_prev = cfg_.decoder_block_out_channels[1];
  const std::size_t sz_big = align64(static_cast<std::size_t>(c_prev) * tile_px * tile_px * sizeof(float));
  const std::size_t sz_med = align64(std::max(
      static_cast<std::size_t>(c_last) * tile_px * tile_px * sizeof(float), sz_big / 2));

  auto* base = static_cast<std::uint8_t*>(workspace);
  std::size_t off = 0;
  auto alloc = [&](std::size_t n) -> float* {
    if (off + align64(n) > workspace_bytes) {
      throw std::runtime_error("Flux2VaeDecoder: workspace overflow");
    }
    auto* p = reinterpret_cast<float*>(base + off);
    off += align64(n);
    return p;
  };

  float* buf_big = alloc(sz_big);  // Holds up to 192 x 576 x 576
  float* buf_m1 = alloc(sz_med);   // Holds up to 96 x 576 x 576 (or 192 x 288 x 288)
  float* buf_m2 = alloc(sz_med);   // Holds up to 96 x 576 x 576
  float* col = alloc(kColScratchBytes);

  std::int32_t H = tile_h * 2;
  std::int32_t W = tile_w * 2;
  const std::int32_t C_lat = cfg_.latent_channels;  // 32

  // 1. BN unnorm + 2x2 unpatchify: [128, tile_h, tile_w] -> buf_m1 [32, 2*tile_h, 2*tile_w]
  kernels::vae_bn_unpatchify_fp32(lat_tile_gpu, fp32(bn_mean_off_), fp32(bn_var_off_),
                                  cfg_.batch_norm_eps, buf_m1, C_lat * 4, tile_h, tile_w, s);

  // 2. post_quant_conv (1x1): buf_m1 -> buf_m2 [32, H, W]
  kernels::conv2d_fp32(cb, buf_m1, fp32(post_quant_conv_.w_off), fp32(post_quant_conv_.b_off),
                       buf_m2, C_lat, H, W, C_lat, 1, 1, 1, 0, nullptr, 0, s);

  // 3. conv_in (3x3): buf_m2 -> buf_big [384, H, W]
  kernels::conv2d_fp32(cb, buf_m2, fp32(conv_in_.w_off), fp32(conv_in_.b_off), buf_big,
                       conv_in_.c_in, H, W, conv_in_.c_out, 3, 3, 1, 1, col, kColScratchBytes, s);

  // Helper pointer tracking where current feature map lives
  float* cur_buf = buf_big;
  float* alt_buf = buf_m1;
  float* tmp_buf = buf_m2;

  // 4. mid_block
  run_resnet(mid_res0_, cur_buf, alt_buf, tmp_buf, col, kColScratchBytes, H, W);
  std::swap(cur_buf, alt_buf);

  if (has_mid_attn_) {
    const std::int32_t C = mid_attn_.to_q.c_out;
    const std::int32_t HW = H * W;
    // Note: at mid_block, H,W <= 72 so C*HW <= 384*5184*4 = 7.6 MiB!
    // Put normed in alt_buf, Q/K/V packed inside tmp_buf (3*7.6 = 23 MiB), scores in col + overflow?
    // Even safer: buf_big is 243 MiB! Put cur in buf_m1 (7.6 MiB), normed in buf_m2 (7.6 MiB),
    // and carve Q, K, V, out, scores (<= 102 MiB) all cleanly inside buf_big!
    if (cur_buf != buf_m1) {
      QWEDIT_CUDA_CHECK(cudaMemcpyAsync(buf_m1, cur_buf, static_cast<std::size_t>(C) * HW * 4,
                                        cudaMemcpyDeviceToDevice, s));
      cur_buf = buf_m1;
    }
    float* normed = buf_m2;
    kernels::groupnorm_silu_fp32(cur_buf, fp32(mid_attn_.group_norm.w_off),
                                 fp32(mid_attn_.group_norm.b_off), normed, C, H, W,
                                 cfg_.norm_num_groups, 1e-6f, false, s);
    const std::size_t mat_floats = align64(static_cast<std::size_t>(C) * HW * sizeof(float)) / 4;
    float* q_p = buf_big;
    float* k_p = q_p + mat_floats;
    float* v_p = k_p + mat_floats;
    float* o_p = v_p + mat_floats;
    float* scores_p = o_p + mat_floats;  // HW*HW floats (<= 102 MiB for 72x72)

    kernels::conv2d_fp32(cb, normed, fp32(mid_attn_.to_q.w_off), fp32(mid_attn_.to_q.b_off),
                         q_p, C, H, W, C, 1, 1, 1, 0, nullptr, 0, s);
    kernels::conv2d_fp32(cb, normed, fp32(mid_attn_.to_k.w_off), fp32(mid_attn_.to_k.b_off),
                         k_p, C, H, W, C, 1, 1, 1, 0, nullptr, 0, s);
    kernels::conv2d_fp32(cb, normed, fp32(mid_attn_.to_v.w_off), fp32(mid_attn_.to_v.b_off),
                         v_p, C, H, W, C, 1, 1, 1, 0, nullptr, 0, s);
    kernels::vae_spatial_attn_fp32(cb, q_p, k_p, v_p, o_p, C, HW, scores_p, s);
    kernels::conv2d_fp32(cb, o_p, fp32(mid_attn_.to_out.w_off), fp32(mid_attn_.to_out.b_off),
                         normed, C, H, W, C, 1, 1, 1, 0, nullptr, 0, s);
    kernels::add_fp32(cur_buf, normed, cur_buf, static_cast<std::int64_t>(C) * HW, s);
    alt_buf = buf_big;
    tmp_buf = buf_m2;
  }

  run_resnet(mid_res1_, cur_buf, alt_buf, tmp_buf, col, kColScratchBytes, H, W);
  std::swap(cur_buf, alt_buf);

  // 5. Up blocks: at the final upsample (up_blocks[2] -> 192 x 576 x 576), make sure
  // the 192-channel full-res tensor lands in `buf_big` (243 MiB), and up_blocks[3].resnets[0]
  // uses `buf_big` as input while writing 96-channel output into `buf_m1`/`buf_m2`!
  for (std::size_t bi = 0; bi < up_blocks_.size(); ++bi) {
    const auto& blk = up_blocks_[bi];
    for (std::size_t ri = 0; ri < blk.resnets.size(); ++ri) {
      const auto& r = blk.resnets[ri];
      // Guarantee `tmp` can hold max(c_in, c_out) * H * W and `out` can hold c_out * H * W.
      // For up_blocks.3 resnet.0 (c_in=192, c_out=96 at full tile_px):
      //   in is in buf_big (243 MiB); norm1+silu writes c_in (192) ->Wait!
      //   We can run norm1+silu IN-PLACE? No, shortcut needs original `in`!
      //   Let's check: at tile_lat = 32 (512x512 px): 192*512*512*4 = 192 MiB.
      //   Even simpler: if bi == up_blocks_.size()-1 && ri == 0 && r.conv1.c_in > r.conv1.c_out:
      //   shortcut(in) is 1x1 -> c_out (96) -> save shortcut into `out` first!
      //   Then overwrite `in` IN-PLACE with norm1+silu(in)! Zero extra 192-ch buffer needed!!
      if (r.has_shortcut && r.conv1.c_in > r.conv1.c_out &&
          static_cast<std::size_t>(r.conv1.c_in) * H * W * 4 > sz_med) {
        // Compute shortcut(in) -> alt_buf (c_out)
        kernels::conv2d_fp32(cb, cur_buf, fp32(r.shortcut.w_off), fp32(r.shortcut.b_off), alt_buf,
                             r.shortcut.c_in, H, W, r.shortcut.c_out, 1, 1, 1, 0, nullptr, 0, s);
        // norm1 + silu IN-PLACE on cur_buf (c_in)
        kernels::groupnorm_silu_fp32(cur_buf, fp32(r.norm1.w_off), fp32(r.norm1.b_off), cur_buf,
                                     r.conv1.c_in, H, W, cfg_.norm_num_groups, 1e-6f, true, s);
        // conv1: cur_buf (c_in) -> tmp_buf (c_out)
        kernels::conv2d_fp32(cb, cur_buf, fp32(r.conv1.w_off), fp32(r.conv1.b_off), tmp_buf,
                             r.conv1.c_in, H, W, r.conv1.c_out, 3, 3, 1, 1, col, kColScratchBytes, s);
        // norm2 + silu: tmp_buf -> cur_buf (c_out)
        kernels::groupnorm_silu_fp32(tmp_buf, fp32(r.norm2.w_off), fp32(r.norm2.b_off), cur_buf,
                                     r.conv2.c_out, H, W, cfg_.norm_num_groups, 1e-6f, true, s);
        // conv2: cur_buf -> tmp_buf (c_out)
        kernels::conv2d_fp32(cb, cur_buf, fp32(r.conv2.w_off), fp32(r.conv2.b_off), tmp_buf,
                             r.conv2.c_in, H, W, r.conv2.c_out, 3, 3, 1, 1, col, kColScratchBytes, s);
        // out = tmp_buf + alt_buf -> cur_buf
        kernels::add_fp32(tmp_buf, alt_buf, cur_buf,
                          static_cast<std::int64_t>(r.conv2.c_out) * H * W, s);
      } else {
        run_resnet(r, cur_buf, alt_buf, tmp_buf, col, kColScratchBytes, H, W);
        std::swap(cur_buf, alt_buf);
      }
    }

    if (blk.has_upsampler) {
      const auto& upc = blk.upsampler;
      const std::int32_t H2 = H * 2;
      const std::int32_t W2 = W * 2;
      // If upsampled tensor exceeds sz_med (e.g. 192 x 576 x 576), ensure cur_buf is in buf_m1,
      // upsample into buf_big, and conv into buf_big? Wait: conv needs separate src & dst!
      // Check sizes: at 192 x 576 x 576 = 243 MiB, buf_m1 + buf_m2 combined = 243 MiB!
      // Wait: buf_m1 and buf_m2 are CONTIGUOUS right after buf_big!!
      // So `[buf_m1 .. buf_m2 + sz_med]` is a contiguous `2 * sz_med >= sz_big` buffer!!
      const std::size_t up_bytes = static_cast<std::size_t>(upc.c_in) * H2 * W2 * sizeof(float);
      if (up_bytes > sz_med) {
        // Put current (H x W, only 1/4 size <= 61 MiB) safely at end of buf_m2!
        const std::size_t cur_bytes = static_cast<std::size_t>(upc.c_in) * H * W * sizeof(float);
        float* safe_in = reinterpret_cast<float*>(
            reinterpret_cast<std::uint8_t*>(buf_m2) + sz_med - align64(cur_bytes));
        if (cur_buf != safe_in) {
          QWEDIT_CUDA_CHECK(cudaMemcpyAsync(safe_in, cur_buf, cur_bytes, cudaMemcpyDeviceToDevice, s));
        }
        // Upsample safe_in -> buf_big (sz_big)
        kernels::upsample_nearest2x_fp32(safe_in, buf_big, upc.c_in, H, W, s);
        // Conv buf_big -> buf_m1 (contiguous buf_m1+buf_m2 >= sz_big!)
        kernels::conv2d_fp32(cb, buf_big, fp32(upc.w_off), fp32(upc.b_off), buf_m1,
                             upc.c_in, H2, W2, upc.c_out, 3, 3, 1, 1, col, kColScratchBytes, s);
        // Copy result back into buf_big so buf_m1 & buf_m2 are free for next resnet!
        QWEDIT_CUDA_CHECK(cudaMemcpyAsync(buf_big, buf_m1, up_bytes, cudaMemcpyDeviceToDevice, s));
        cur_buf = buf_big;
        alt_buf = buf_m1;
        tmp_buf = buf_m2;
      } else {
        kernels::upsample_nearest2x_fp32(cur_buf, alt_buf, upc.c_in, H, W, s);
        kernels::conv2d_fp32(cb, alt_buf, fp32(upc.w_off), fp32(upc.b_off), tmp_buf,
                             upc.c_in, H2, W2, upc.c_out, 3, 3, 1, 1, col, kColScratchBytes, s);
        float* old_cur = cur_buf;
        cur_buf = tmp_buf;
        tmp_buf = alt_buf;
        alt_buf = old_cur;
      }
      H = H2;
      W = W2;
    }
  }

  // 6. conv_norm_out + SiLU + conv_out -> [3, H, W]
  kernels::groupnorm_silu_fp32(cur_buf, fp32(conv_norm_out_.w_off), fp32(conv_norm_out_.b_off),
                               alt_buf, conv_out_.c_in, H, W, cfg_.norm_num_groups, 1e-6f, true, s);
  kernels::conv2d_fp32(cb, alt_buf, fp32(conv_out_.w_off), fp32(conv_out_.b_off), tmp_buf,
                       conv_out_.c_in, H, W, conv_out_.c_out, 3, 3, 1, 1, col, kColScratchBytes, s);

  out_chw_host.resize(static_cast<std::size_t>(3) * H * W);
  QWEDIT_CUDA_CHECK(cudaMemcpyAsync(out_chw_host.data(), tmp_buf,
                                    out_chw_host.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
  QWEDIT_CUDA_CHECK(cudaStreamSynchronize(s));
}

ImageData Flux2VaeDecoder::decode(const float* latents_gpu, std::int32_t lat_h, std::int32_t lat_w,
                                  void* workspace, std::size_t workspace_bytes) {
  if (!loaded_) throw std::runtime_error("Flux2VaeDecoder::decode: not loaded");
  const std::size_t need = required_workspace_bytes();
  if (workspace_bytes < need) {
    throw std::runtime_error("Flux2VaeDecoder: workspace too small (" +
                             std::to_string(workspace_bytes) + " < " + std::to_string(need) + ")");
  }

  const std::int32_t out_h = lat_h * 16;
  const std::int32_t out_w = lat_w * 16;

  // Fast single-tile path when image fits inside kMaxTileLat x kMaxTileLat (<= 576x576)
  if (lat_h <= kMaxTileLat && lat_w <= kMaxTileLat) {
    std::vector<float> chw;
    decode_tile_to_host(latents_gpu, lat_h, lat_w, workspace, workspace_bytes, chw);
    ImageData img;
    img.width = out_w;
    img.height = out_h;
    img.channels = 3;
    img.pixels.resize(static_cast<std::size_t>(out_w) * out_h * 3);
    const std::size_t hw = static_cast<std::size_t>(out_h) * out_w;
    for (std::size_t i = 0; i < hw; ++i) {
      for (int c = 0; c < 3; ++c) {
        float v = std::clamp(chw[static_cast<std::size_t>(c) * hw + i], -1.0f, 1.0f);
        int q = static_cast<int>(std::lrint((v * 0.5f + 0.5f) * 255.0f));
        img.pixels[i * 3 + c] = static_cast<std::uint8_t>(std::clamp(q, 0, 255));
      }
    }
    return img;
  }

  // Tiled decode with smooth linear feathering across kOverlapLat*16 px overlap
  const std::int32_t stride_lat = kMaxTileLat - kOverlapLat;
  auto make_starts = [&](std::int32_t total) {
    std::vector<std::int32_t> st;
    if (total <= kMaxTileLat) {
      st.push_back(0);
      return st;
    }
    for (std::int32_t p = 0; p < total; p += stride_lat) {
      if (p + kMaxTileLat >= total) {
        st.push_back(std::max(0, total - kMaxTileLat));
        break;
      }
      st.push_back(p);
    }
    return st;
  };

  const auto y_starts = make_starts(lat_h);
  const auto x_starts = make_starts(lat_w);

  // Pull full latents [128, lat_h, lat_w] to host (only ~2 MiB for 1024x1024) to slice tiles cleanly
  cudaStream_t s = ctx_->compute_stream();
  const std::int32_t C_patch = cfg_.latent_channels * 4;
  std::vector<float> lat_host(static_cast<std::size_t>(C_patch) * lat_h * lat_w);
  QWEDIT_CUDA_CHECK(cudaMemcpyAsync(lat_host.data(), latents_gpu, lat_host.size() * sizeof(float),
                                    cudaMemcpyDeviceToHost, s));
  QWEDIT_CUDA_CHECK(cudaStreamSynchronize(s));

  // Tile latent buffer sits at the tail of workspace
  const std::size_t tile_lat_bytes =
      align64(static_cast<std::size_t>(C_patch) * kMaxTileLat * kMaxTileLat * sizeof(float));
  float* tile_lat_gpu = reinterpret_cast<float*>(
      static_cast<std::uint8_t*>(workspace) + workspace_bytes - tile_lat_bytes);
  const std::size_t sub_ws_bytes = workspace_bytes - tile_lat_bytes;

  std::vector<float> accum(static_cast<std::size_t>(3) * out_h * out_w, 0.0f);
  std::vector<float> weight_map(static_cast<std::size_t>(out_h) * out_w, 0.0f);
  std::vector<float> tile_lat_host;
  std::vector<float> tile_rgb_host;
  const float blend_px = static_cast<float>(kOverlapLat * 16);

  for (std::size_t yi = 0; yi < y_starts.size(); ++yi) {
    const std::int32_t ly0 = y_starts[yi];
    const std::int32_t th = std::min(kMaxTileLat, lat_h - ly0);
    for (std::size_t xi = 0; xi < x_starts.size(); ++xi) {
      const std::int32_t lx0 = x_starts[xi];
      const std::int32_t tw = std::min(kMaxTileLat, lat_w - lx0);

      tile_lat_host.resize(static_cast<std::size_t>(C_patch) * th * tw);
      for (std::int32_t c = 0; c < C_patch; ++c) {
        for (std::int32_t y = 0; y < th; ++y) {
          const float* src =
              lat_host.data() + (static_cast<std::size_t>(c) * lat_h + (ly0 + y)) * lat_w + lx0;
          float* dst = tile_lat_host.data() + (static_cast<std::size_t>(c) * th + y) * tw;
          std::memcpy(dst, src, static_cast<std::size_t>(tw) * sizeof(float));
        }
      }
      QWEDIT_CUDA_CHECK(cudaMemcpyAsync(tile_lat_gpu, tile_lat_host.data(),
                                        tile_lat_host.size() * sizeof(float),
                                        cudaMemcpyHostToDevice, s));

      decode_tile_to_host(tile_lat_gpu, th, tw, workspace, sub_ws_bytes, tile_rgb_host);

      const std::int32_t ph = th * 16;
      const std::int32_t pw = tw * 16;
      const std::int32_t py0 = ly0 * 16;
      const std::int32_t px0 = lx0 * 16;
      const std::size_t tile_hw = static_cast<std::size_t>(ph) * pw;
      const std::size_t full_hw = static_cast<std::size_t>(out_h) * out_w;

      for (std::int32_t y = 0; y < ph; ++y) {
        float wy = 1.0f;
        if (yi > 0 && y < blend_px) wy = std::min(wy, (y + 0.5f) / blend_px);
        if (yi + 1 < y_starts.size() && ph - 1 - y < blend_px)
          wy = std::min(wy, (ph - 1 - y + 0.5f) / blend_px);

        for (std::int32_t x = 0; x < pw; ++x) {
          float wx = 1.0f;
          if (xi > 0 && x < blend_px) wx = std::min(wx, (x + 0.5f) / blend_px);
          if (xi + 1 < x_starts.size() && pw - 1 - x < blend_px)
            wx = std::min(wx, (pw - 1 - x + 0.5f) / blend_px);
          const float w = wy * wx;
          const std::size_t dst_idx = static_cast<std::size_t>(py0 + y) * out_w + (px0 + x);
          const std::size_t src_idx = static_cast<std::size_t>(y) * pw + x;
          weight_map[dst_idx] += w;
          for (int c = 0; c < 3; ++c) {
            accum[static_cast<std::size_t>(c) * full_hw + dst_idx] +=
                w * tile_rgb_host[static_cast<std::size_t>(c) * tile_hw + src_idx];
          }
        }
      }
    }
  }

  ImageData img;
  img.width = out_w;
  img.height = out_h;
  img.channels = 3;
  img.pixels.resize(static_cast<std::size_t>(out_w) * out_h * 3);
  const std::size_t full_hw = static_cast<std::size_t>(out_h) * out_w;
  for (std::size_t i = 0; i < full_hw; ++i) {
    const float inv_w = (weight_map[i] > 0.0f) ? (1.0f / weight_map[i]) : 1.0f;
    for (int c = 0; c < 3; ++c) {
      float v = std::clamp(accum[static_cast<std::size_t>(c) * full_hw + i] * inv_w, -1.0f, 1.0f);
      int q = static_cast<int>(std::lrint((v * 0.5f + 0.5f) * 255.0f));
      img.pixels[i * 3 + c] = static_cast<std::uint8_t>(std::clamp(q, 0, 255));
    }
  }
  return img;
}

}  // namespace qwedit::moss
