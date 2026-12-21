#include "core/device.h"
#include "kernels/dit/dit_ops.h"
#include "models/moss/config.h"
#include "models/moss/dit.h"
#include "models/moss/text_encoder.h"
#include "models/moss/vae.h"

#include <cuda_fp16.h>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <unordered_set>
#include <vector>

using namespace qwedit;
using namespace qwedit::core;
using namespace qwedit::moss;

static std::vector<float> read_f32(const char* path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  std::size_t n = static_cast<std::size_t>(ifs.tellg()) / 4;
  ifs.seekg(0);
  std::vector<float> v(n);
  ifs.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * 4));
  return v;
}

static std::vector<std::int32_t> read_i32(const char* path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  std::size_t n = static_cast<std::size_t>(ifs.tellg()) / 4;
  ifs.seekg(0);
  std::vector<std::int32_t> v(n);
  ifs.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * 4));
  return v;
}

static void report(const char* name, const std::vector<float>& ref, const std::vector<float>& got) {
  double dot = 0, nr = 0, ng = 0, diff = 0, mean_g = 0, max_g = 0;
  int nans = 0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    float g = got[i];
    if (!std::isfinite(g)) { ++nans; continue; }
    double r = ref[i], d = g - r;
    dot += r * g;
    nr += r * r;
    ng += g * g;
    diff += d * d;
    mean_g += g;
    if (std::abs(g) > max_g) max_g = std::abs(g);
  }
  double cos_sim = dot / (std::sqrt(nr * ng) + 1e-12);
  double rel_rms = std::sqrt(diff) / (std::sqrt(nr) + 1e-12);
  std::printf("%-18s cos=%.6f rel_rms=%.4e mean_got=%.4f max_got=%.4f nans=%d\n",
              name, cos_sim, rel_rms, mean_g / ref.size(), max_g, nans);
}

int main(int argc, char** argv) {
  const char* env_root = std::getenv("QWEDIT_ROOT");
  const std::filesystem::path model_dir =
      (argc > 1) ? std::filesystem::path(argv[1])
                 : (env_root ? (std::filesystem::path(env_root) / "models/moss-sft-4step-q4")
                             : std::filesystem::path("models/moss-sft-4step-q4"));
  auto manifest = MossManifest::load(model_dir);
  DeviceContext ctx(0);
  ctx.init_handles();

  auto token_ids = read_i32("/tmp/oracle_ids.bin");
  auto te_ref = read_f32("/tmp/oracle_te.bin");
  auto lat_in = read_f32("/tmp/oracle_lat.bin");
  auto dit_ref = read_f32("/tmp/oracle_dit.bin");
  auto vae_ref = read_f32("/tmp/oracle_vae.bin");

  // 1. Check Text Encoder
  {
    Qwen35TextEncoder te(&ctx, manifest.text_encoder);
    te.load(model_dir / manifest.text_encoder_file);
    const std::size_t ws_b = te.required_workspace_bytes(static_cast<std::int32_t>(token_ids.size()));
    DeviceBuffer ws(&ctx, ws_b);
    DeviceBuffer out_gpu(&ctx, te_ref.size() * 2);
    te.encode(token_ids, out_gpu.as<__half>(), ws.data(), ws.bytes());
    std::vector<__half> got_h(te_ref.size());
    QWEDIT_CUDA_CHECK(cudaMemcpyAsync(got_h.data(), out_gpu.data(), out_gpu.bytes(),
                                      cudaMemcpyDeviceToHost, ctx.compute_stream()));
    QWEDIT_CUDA_CHECK(cudaStreamSynchronize(ctx.compute_stream()));
    std::vector<float> got_f(te_ref.size());
    for (std::size_t i = 0; i < got_f.size(); ++i) got_f[i] = __half2float(got_h[i]);
    report("1. Qwen3.5 TE", te_ref, got_f);
  }

  // 2. Check DiT with EXACT PyTorch TE input!
  {
    MossDiT dit(&ctx, manifest.dit);
    const std::filesystem::path lp =
        manifest.lora_file.empty() ? std::filesystem::path{} : (model_dir / manifest.lora_file);
    dit.load(model_dir / manifest.dit_file, lp);
    const int T = static_cast<int>(token_ids.size());
    const int H = 16, W = 16, img_len = H * W;
    const int D = manifest.dit.dim, head_dim = D / manifest.dit.num_heads;
    const std::size_t ws_b = dit.required_workspace_bytes(H, W, T);
    DeviceBuffer ws(&ctx, ws_b);

    std::vector<__half> ctx_h(te_ref.size());
    for (std::size_t i = 0; i < te_ref.size(); ++i) ctx_h[i] = __float2half(te_ref[i]);
    DeviceBuffer ctx_gpu(&ctx, ctx_h.size() * 2);
    QWEDIT_CUDA_CHECK(cudaMemcpyAsync(ctx_gpu.data(), ctx_h.data(), ctx_gpu.bytes(),
                                      cudaMemcpyHostToDevice, ctx.compute_stream()));

    DeviceBuffer rope(&ctx, static_cast<std::size_t>(img_len + T) * head_dim * 2);
    kernels::moss_build_rope_fp16(H, W, T, head_dim, manifest.dit.rope_base, rope.as<__half>(),
                                  ctx.compute_stream());
    DeviceBuffer refined(&ctx, static_cast<std::size_t>(T) * D * 2);
    dit.prepare_text(ctx_gpu.as<__half>(), T, rope.as<__half>() + img_len * head_dim,
                     refined.as<__half>(), ws.data(), ws.bytes());

    DeviceBuffer lat_gpu(&ctx, lat_in.size() * 4);
    DeviceBuffer pred_gpu(&ctx, dit_ref.size() * 4);
    QWEDIT_CUDA_CHECK(cudaMemcpyAsync(lat_gpu.data(), lat_in.data(), lat_gpu.bytes(),
                                      cudaMemcpyHostToDevice, ctx.compute_stream()));
    std::unordered_set<std::int32_t> empty_skip;
    dit.forward(lat_gpu.as<float>(), H, W, 1000.0f, refined.as<__half>(), T, rope.as<__half>(),
                empty_skip, pred_gpu.as<float>(), ws.data(), ws.bytes());
    std::vector<float> got_dit(dit_ref.size());
    QWEDIT_CUDA_CHECK(cudaMemcpyAsync(got_dit.data(), pred_gpu.data(), pred_gpu.bytes(),
                                      cudaMemcpyDeviceToHost, ctx.compute_stream()));
    QWEDIT_CUDA_CHECK(cudaStreamSynchronize(ctx.compute_stream()));
    report("2. MOSS DiT", dit_ref, got_dit);
  }

  // 3. Check Flux2 VAE with EXACT PyTorch lat_in + tiled 64x64 stream-ordering regression!
  {
    Flux2VaeDecoder vae(&ctx, manifest.vae);
    vae.load(model_dir / manifest.vae_file);
    DeviceBuffer ws(&ctx, vae.required_workspace_bytes());
    if (!vae_ref.empty()) {
      DeviceBuffer lat_gpu(&ctx, lat_in.size() * 4);
      QWEDIT_CUDA_CHECK(cudaMemcpyAsync(lat_gpu.data(), lat_in.data(), lat_gpu.bytes(),
                                        cudaMemcpyHostToDevice, ctx.compute_stream()));
      ImageData img = vae.decode(lat_gpu.as<float>(), 16, 16, ws.data(), ws.bytes());
      const int H = img.height, W = img.width;
      std::vector<float> got_chw(3 * H * W), ref_clamped(3 * H * W);
      for (int i = 0; i < H * W; ++i) {
        for (int c = 0; c < 3; ++c) {
          got_chw[c * H * W + i] = (img.pixels[i * 3 + c] / 255.0f) * 2.0f - 1.0f;
          ref_clamped[c * H * W + i] = std::clamp(vae_ref[c * H * W + i], -1.0f, 1.0f);
        }
      }
      report("3. Flux2 VAE", ref_clamped, got_chw);
    }

    // 4. Tiled 64x64 (1024x1024 px) regression: y-invariant left/right split latent MUST yield
    //    symmetric top-vs-bottom quadrants and strong left-vs-right contrast (catches H2D stream race).
    const int C = 128, LH = 64, LW = 64;
    std::vector<float> lat64(static_cast<std::size_t>(C) * LH * LW);
    for (int c = 0; c < C; ++c) {
      const float sgn = (c % 2 == 0) ? 1.0f : -0.5f;
      for (int y = 0; y < LH; ++y) {
        for (int x = 0; x < LW; ++x) {
          lat64[(static_cast<std::size_t>(c) * LH + y) * LW + x] = (x < 32 ? -1.5f : 1.5f) * sgn;
        }
      }
    }
    DeviceBuffer lat64_gpu(&ctx, lat64.size() * 4);
    QWEDIT_CUDA_CHECK(cudaMemcpyAsync(lat64_gpu.data(), lat64.data(), lat64_gpu.bytes(),
                                      cudaMemcpyHostToDevice, ctx.compute_stream()));
    ImageData tiled = vae.decode(lat64_gpu.as<float>(), LH, LW, ws.data(), ws.bytes());
    auto quad_mean = [&](int y0, int y1, int x0, int x1, double rgb[3]) {
      rgb[0] = rgb[1] = rgb[2] = 0.0;
      double cnt = 0.0;
      for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
          const std::size_t idx = (static_cast<std::size_t>(y) * tiled.width + x) * 3;
          rgb[0] += tiled.pixels[idx + 0];
          rgb[1] += tiled.pixels[idx + 1];
          rgb[2] += tiled.pixels[idx + 2];
          cnt += 1.0;
        }
      }
      for (int c = 0; c < 3; ++c) rgb[c] /= cnt;
    };
    double tl[3], tr[3], bl[3], br[3];
    quad_mean(128, 384, 128, 384, tl);
    quad_mean(128, 384, 640, 896, tr);
    quad_mean(640, 896, 128, 384, bl);
    quad_mean(640, 896, 640, 896, br);
    double tb_left = std::abs(tl[0] - bl[0]) + std::abs(tl[1] - bl[1]) + std::abs(tl[2] - bl[2]);
    double tb_right = std::abs(tr[0] - br[0]) + std::abs(tr[1] - br[1]) + std::abs(tr[2] - br[2]);
    double lr_diff = std::abs(tl[0] - tr[0]) + std::abs(tl[1] - tr[1]) + std::abs(tl[2] - tr[2]);
    const bool ok = (tb_left < 0.5 && tb_right < 0.5 && lr_diff > 50.0);
    std::printf("4. Tiled 1024 VAE  TL=(%.1f,%.1f,%.1f) TR=(%.1f,%.1f,%.1f) BL=(%.1f,%.1f,%.1f) BR=(%.1f,%.1f,%.1f) | tb_err=(%.2f,%.2f) lr_diff=%.1f -> %s\n",
                tl[0], tl[1], tl[2], tr[0], tr[1], tr[2], bl[0], bl[1], bl[2], br[0], br[1], br[2],
                tb_left, tb_right, lr_diff, ok ? "PASS" : "FAIL");
    if (!ok) return 1;
  }

  return 0;
}
