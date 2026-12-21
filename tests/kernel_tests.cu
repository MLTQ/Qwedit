#include "core/device.h"
#include "core/png_io.h"
#include "kernels/attn/flash_attn.h"
#include "kernels/common/gemm.h"
#include "kernels/dit/dit_ops.h"
#include "kernels/gdn/gdn_ops.h"
#include "kernels/vae/vae_ops.h"
#include "text/bpe_tokenizer.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <vector>

using namespace qwedit;
using namespace qwedit::core;
using namespace qwedit::kernels;

namespace {

int g_failures = 0;

void check_rms(const char* name, const std::vector<double>& ref, const std::vector<float>& got,
               double tol_rel, double tol_abs = 1e-3) {
  double num = 0.0, den = 0.0, max_abs = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double d = static_cast<double>(got[i]) - ref[i];
    num += d * d;
    den += ref[i] * ref[i];
    if (std::abs(d) > max_abs) max_abs = std::abs(d);
  }
  const double rel = std::sqrt(num) / (std::sqrt(den) + 1e-12);
  const bool ok = (rel <= tol_rel) || (max_abs <= tol_abs);
  std::printf("[%s] %-32s rel_rms=%.3e max_abs=%.3e (tol=%.1e)\n",
              ok ? "PASS" : "FAIL", name, rel, max_abs, tol_rel);
  if (!ok) ++g_failures;
}

std::vector<__half> to_half(const std::vector<float>& v) {
  std::vector<__half> out(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) out[i] = __float2half(v[i]);
  return out;
}

std::vector<float> from_half(const std::vector<__half>& v) {
  std::vector<float> out(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) out[i] = __half2float(v[i]);
  return out;
}

void test_int4_int6_gemm(DeviceContext& ctx) {
  std::mt19937 rng(42);
  std::normal_distribution<float> nd(0.0f, 0.5f);
  const int M = 73, K = 256, N = 192;

  std::vector<float> x_f(M * K), w_f(N * K), b_f(N);
  for (auto& v : x_f) v = nd(rng);
  for (auto& v : w_f) v = nd(rng);
  for (auto& v : b_f) v = nd(rng);

  // Pack INT4_G64
  std::vector<std::uint8_t> q4(N * (K / 2));
  std::vector<__half> s4(N * (K / 64));
  std::vector<double> w4_deq(N * K);
  for (int r = 0; r < N; ++r) {
    for (int g = 0; g < K / 64; ++g) {
      float mx = 0.0f;
      for (int i = 0; i < 64; ++i) mx = std::max(mx, std::abs(w_f[r * K + g * 64 + i]));
      float scale = mx / 7.0f;
      if (scale == 0.0f) scale = 1.0f;
      __half sh = __float2half(scale);
      s4[r * (K / 64) + g] = sh;
      double sd = __half2float(sh);
      for (int i = 0; i < 64; i += 2) {
        int q0 = std::clamp(static_cast<int>(std::lrint(w_f[r * K + g * 64 + i] / sd)), -7, 7);
        int q1 = std::clamp(static_cast<int>(std::lrint(w_f[r * K + g * 64 + i + 1] / sd)), -7, 7);
        q4[(r * K + g * 64 + i) / 2] = static_cast<std::uint8_t>((q0 + 8) | ((q1 + 8) << 4));
        w4_deq[r * K + g * 64 + i] = q0 * sd;
        w4_deq[r * K + g * 64 + i + 1] = q1 * sd;
      }
    }
  }

  // Pack INT6_G64
  std::vector<std::uint8_t> q6(N * (K * 3 / 4));
  std::vector<__half> s6(N * (K / 64));
  std::vector<double> w6_deq(N * K);
  for (int r = 0; r < N; ++r) {
    for (int g = 0; g < K / 64; ++g) {
      float mx = 0.0f;
      for (int i = 0; i < 64; ++i) mx = std::max(mx, std::abs(w_f[r * K + g * 64 + i]));
      float scale = mx / 31.0f;
      if (scale == 0.0f) scale = 1.0f;
      __half sh = __float2half(scale);
      s6[r * (K / 64) + g] = sh;
      double sd = __half2float(sh);
      for (int i = 0; i < 64; i += 4) {
        int q[4];
        for (int j = 0; j < 4; ++j) {
          q[j] = std::clamp(static_cast<int>(std::lrint(w_f[r * K + g * 64 + i + j] / sd)), -31, 31);
          w6_deq[r * K + g * 64 + i + j] = q[j] * sd;
        }
        std::uint32_t bits = static_cast<std::uint32_t>(q[0] + 32) |
                             (static_cast<std::uint32_t>(q[1] + 32) << 6) |
                             (static_cast<std::uint32_t>(q[2] + 32) << 12) |
                             (static_cast<std::uint32_t>(q[3] + 32) << 18);
        std::size_t off = (static_cast<std::size_t>(r) * K + g * 64 + i) * 3 / 4;
        q6[off + 0] = static_cast<std::uint8_t>(bits & 0xFF);
        q6[off + 1] = static_cast<std::uint8_t>((bits >> 8) & 0xFF);
        q6[off + 2] = static_cast<std::uint8_t>((bits >> 16) & 0xFF);
      }
    }
  }

  auto x_h = to_half(x_f);
  auto b_h = to_half(b_f);

  // FP64 reference against quantized weights
  std::vector<double> ref4(M * N, 0.0), ref6(M * N, 0.0);
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      double acc4 = __half2float(b_h[n]), acc6 = __half2float(b_h[n]);
      for (int k = 0; k < K; ++k) {
        double xv = __half2float(x_h[m * K + k]);
        acc4 += xv * w4_deq[n * K + k];
        acc6 += xv * w6_deq[n * K + k];
      }
      ref4[m * N + n] = acc4;
      ref6[m * N + n] = acc6;
    }
  }

  DeviceBuffer dx(&ctx, x_h.size() * 2), db(&ctx, b_h.size() * 2), dy(&ctx, M * N * 2);
  DeviceBuffer dscratch(&ctx, N * K * 2);
  DeviceBuffer dq4(&ctx, q4.size()), ds4(&ctx, s4.size() * 2);
  DeviceBuffer dq6(&ctx, q6.size()), ds6(&ctx, s6.size() * 2);

  QWEDIT_CUDA_CHECK(cudaMemcpy(dx.data(), x_h.data(), dx.bytes(), cudaMemcpyHostToDevice));
  QWEDIT_CUDA_CHECK(cudaMemcpy(db.data(), b_h.data(), db.bytes(), cudaMemcpyHostToDevice));
  QWEDIT_CUDA_CHECK(cudaMemcpy(dq4.data(), q4.data(), dq4.bytes(), cudaMemcpyHostToDevice));
  QWEDIT_CUDA_CHECK(cudaMemcpy(ds4.data(), s4.data(), ds4.bytes(), cudaMemcpyHostToDevice));
  QWEDIT_CUDA_CHECK(cudaMemcpy(dq6.data(), q6.data(), dq6.bytes(), cudaMemcpyHostToDevice));
  QWEDIT_CUDA_CHECK(cudaMemcpy(ds6.data(), s6.data(), ds6.bytes(), cudaMemcpyHostToDevice));

  QuantMatrixView wv4{DType::INT4_G64, N, K, dq4.data(), ds4.as<__half>(), db.as<__half>()};
  linear_fp16(ctx.cublas(), dx.as<__half>(), wv4, dy.as<__half>(), M, dscratch.as<__half>(),
              ctx.compute_stream());
  QWEDIT_CUDA_CHECK(cudaStreamSynchronize(ctx.compute_stream()));
  std::vector<__half> y_h(M * N);
  QWEDIT_CUDA_CHECK(cudaMemcpy(y_h.data(), dy.data(), dy.bytes(), cudaMemcpyDeviceToHost));
  check_rms("INT4_G64 dequant+GEMM+bias", ref4, from_half(y_h), 2e-3);

  QuantMatrixView wv6{DType::INT6_G64, N, K, dq6.data(), ds6.as<__half>(), db.as<__half>()};
  linear_fp16(ctx.cublas(), dx.as<__half>(), wv6, dy.as<__half>(), M, dscratch.as<__half>(),
              ctx.compute_stream());
  QWEDIT_CUDA_CHECK(cudaStreamSynchronize(ctx.compute_stream()));
  QWEDIT_CUDA_CHECK(cudaMemcpy(y_h.data(), dy.data(), dy.bytes(), cudaMemcpyDeviceToHost));
  check_rms("INT6_G64 dequant+GEMM+bias", ref6, from_half(y_h), 2e-3);
}

void test_flash_attn(DeviceContext& ctx, int S, int Hq, int Hkv, int D, bool causal,
                     const char* label) {
  std::mt19937 rng(123 + S + D + (causal ? 1 : 0));
  std::normal_distribution<float> nd(0.0f, 0.5f);
  std::vector<float> qf(S * Hq * D), kf(S * Hkv * D), vf(S * Hkv * D);
  for (auto& v : qf) v = nd(rng);
  for (auto& v : kf) v = nd(rng);
  for (auto& v : vf) v = nd(rng);
  auto qh = to_half(qf), kh = to_half(kf), vh = to_half(vf);

  // FP64 reference
  std::vector<double> ref(S * Hq * D, 0.0);
  const double scale = 1.0 / std::sqrt(static_cast<double>(D));
  for (int hq = 0; hq < Hq; ++hq) {
    const int hkv = hq / (Hq / Hkv);
    for (int i = 0; i < S; ++i) {
      const int j_end = causal ? (i + 1) : S;
      std::vector<double> scores(j_end);
      double mx = -1e30;
      for (int j = 0; j < j_end; ++j) {
        double dot = 0.0;
        for (int d = 0; d < D; ++d) {
          dot += static_cast<double>(__half2float(qh[(i * Hq + hq) * D + d])) *
                 static_cast<double>(__half2float(kh[(j * Hkv + hkv) * D + d]));
        }
        scores[j] = dot * scale;
        if (scores[j] > mx) mx = scores[j];
      }
      double sum = 0.0;
      for (int j = 0; j < j_end; ++j) {
        scores[j] = std::exp(scores[j] - mx);
        sum += scores[j];
      }
      for (int d = 0; d < D; ++d) {
        double acc = 0.0;
        for (int j = 0; j < j_end; ++j) {
          acc += (scores[j] / sum) * static_cast<double>(__half2float(vh[(j * Hkv + hkv) * D + d]));
        }
        ref[(i * Hq + hq) * D + d] = acc;
      }
    }
  }

  DeviceBuffer dq(&ctx, qh.size() * 2), dk(&ctx, kh.size() * 2), dv(&ctx, vh.size() * 2);
  DeviceBuffer dout(&ctx, qh.size() * 2);
  QWEDIT_CUDA_CHECK(cudaMemcpy(dq.data(), qh.data(), dq.bytes(), cudaMemcpyHostToDevice));
  QWEDIT_CUDA_CHECK(cudaMemcpy(dk.data(), kh.data(), dk.bytes(), cudaMemcpyHostToDevice));
  QWEDIT_CUDA_CHECK(cudaMemcpy(dv.data(), vh.data(), dv.bytes(), cudaMemcpyHostToDevice));

  flash_attention_fp16(dq.as<__half>(), dk.as<__half>(), dv.as<__half>(), dout.as<__half>(),
                       S, Hq, Hkv, D, causal, ctx.compute_stream());
  QWEDIT_CUDA_CHECK(cudaStreamSynchronize(ctx.compute_stream()));
  std::vector<__half> oh(qh.size());
  QWEDIT_CUDA_CHECK(cudaMemcpy(oh.data(), dout.data(), dout.bytes(), cudaMemcpyDeviceToHost));
  check_rms(label, ref, from_half(oh), 2e-3);
}

void test_gdn(DeviceContext& ctx) {
  std::mt19937 rng(777);
  std::normal_distribution<float> nd(0.0f, 0.3f);
  const int T = 19, Hk = 4, Hv = 8, D = 128;
  const int C = 2 * Hk * D + Hv * D;

  std::vector<float> qkv_f(T * C), conv_w(C * 4), af(T * Hv), bf(T * Hv);
  std::vector<float> A_log(Hv), dt_bias(Hv), zf(T * Hv * D), nw(D);
  for (auto& v : qkv_f) v = nd(rng);
  for (auto& v : conv_w) v = nd(rng);
  for (auto& v : af) v = nd(rng);
  for (auto& v : bf) v = nd(rng);
  for (auto& v : A_log) v = -1.0f + nd(rng);
  for (auto& v : dt_bias) v = nd(rng);
  for (auto& v : zf) v = nd(rng);
  for (auto& v : nw) v = 1.0f + 0.1f * nd(rng);

  auto qkv_h = to_half(qkv_f);
  auto z_h = to_half(zf);

  // FP64 CPU reference: conv1d+silu -> GDN -> gated rmsnorm
  std::vector<double> conv_ref(T * C, 0.0);
  for (int t = 0; t < T; ++t) {
    for (int c = 0; c < C; ++c) {
      double acc = 0.0;
      for (int k = 0; k < 4; ++k) {
        int st = t - (3 - k);
        if (st >= 0) acc += static_cast<double>(__half2float(qkv_h[st * C + c])) * conv_w[c * 4 + k];
      }
      conv_ref[t * C + c] = acc / (1.0 + std::exp(-acc));
    }
  }

  std::vector<double> out_ref(T * Hv * D, 0.0);
  const int key_dim = Hk * D;
  for (int hv = 0; hv < Hv; ++hv) {
    const int hk = hv / (Hv / Hk);
    std::vector<double> S(D * D, 0.0);
    for (int t = 0; t < T; ++t) {
      std::vector<double> q(D), k(D), v(D);
      double sq = 0.0, sk = 0.0;
      for (int d = 0; d < D; ++d) {
        q[d] = conv_ref[t * C + hk * D + d];
        k[d] = conv_ref[t * C + key_dim + hk * D + d];
        v[d] = conv_ref[t * C + 2 * key_dim + hv * D + d];
        sq += q[d] * q[d];
        sk += k[d] * k[d];
      }
      const double qi = 1.0 / (std::sqrt(sq + 1e-6) * std::sqrt(static_cast<double>(D)));
      const double ki = 1.0 / std::sqrt(sk + 1e-6);
      for (int d = 0; d < D; ++d) { q[d] *= qi; k[d] *= ki; }

      const double av = af[t * Hv + hv] + dt_bias[hv];
      const double sp = av > 20.0 ? av : std::log1p(std::exp(av));
      const double decay = std::exp(-std::exp(static_cast<double>(A_log[hv])) * sp);
      const double beta = 1.0 / (1.0 + std::exp(-static_cast<double>(bf[t * Hv + hv])));

      std::vector<double> v_pred(D, 0.0);
      for (int i = 0; i < D; ++i) {
        for (int j = 0; j < D; ++j) {
          S[i * D + j] *= decay;
          v_pred[j] += S[i * D + j] * k[i];
        }
      }
      for (int i = 0; i < D; ++i) {
        for (int j = 0; j < D; ++j) {
          S[i * D + j] += k[i] * ((v[j] - v_pred[j]) * beta);
        }
      }
      std::vector<double> core(D, 0.0);
      double csq = 0.0;
      for (int j = 0; j < D; ++j) {
        for (int i = 0; i < D; ++i) core[j] += S[i * D + j] * q[i];
        csq += core[j] * core[j];
      }
      const double inv_rms = 1.0 / std::sqrt(csq / D + 1e-6);
      for (int j = 0; j < D; ++j) {
        const double gv = __half2float(z_h[(t * Hv + hv) * D + j]);
        const double sg = gv / (1.0 + std::exp(-gv));
        out_ref[(t * Hv + hv) * D + j] = core[j] * inv_rms * nw[j] * sg;
      }
    }
  }

  DeviceBuffer dqkv(&ctx, qkv_h.size() * 2), dconvw(&ctx, conv_w.size() * 4);
  DeviceBuffer dconvout(&ctx, qkv_h.size() * 2), da(&ctx, af.size() * 4), db(&ctx, bf.size() * 4);
  DeviceBuffer dA(&ctx, A_log.size() * 4), ddt(&ctx, dt_bias.size() * 4);
  DeviceBuffer dcore(&ctx, T * Hv * D * 2), dz(&ctx, z_h.size() * 2), dnw(&ctx, nw.size() * 4);
  DeviceBuffer dout(&ctx, T * Hv * D * 2);

  QWEDIT_CUDA_CHECK(cudaMemcpy(dqkv.data(), qkv_h.data(), dqkv.bytes(), cudaMemcpyHostToDevice));
  QWEDIT_CUDA_CHECK(cudaMemcpy(dconvw.data(), conv_w.data(), dconvw.bytes(), cudaMemcpyHostToDevice));
  QWEDIT_CUDA_CHECK(cudaMemcpy(da.data(), af.data(), da.bytes(), cudaMemcpyHostToDevice));
  QWEDIT_CUDA_CHECK(cudaMemcpy(db.data(), bf.data(), db.bytes(), cudaMemcpyHostToDevice));
  QWEDIT_CUDA_CHECK(cudaMemcpy(dA.data(), A_log.data(), dA.bytes(), cudaMemcpyHostToDevice));
  QWEDIT_CUDA_CHECK(cudaMemcpy(ddt.data(), dt_bias.data(), ddt.bytes(), cudaMemcpyHostToDevice));
  QWEDIT_CUDA_CHECK(cudaMemcpy(dz.data(), z_h.data(), dz.bytes(), cudaMemcpyHostToDevice));
  QWEDIT_CUDA_CHECK(cudaMemcpy(dnw.data(), nw.data(), dnw.bytes(), cudaMemcpyHostToDevice));

  gdn_conv1d_silu_fp16(dqkv.as<__half>(), dconvw.as<float>(), dconvout.as<__half>(), T, C,
                       ctx.compute_stream());
  gdn_prefill_fp16(dconvout.as<__half>(), da.as<float>(), db.as<float>(), dA.as<float>(),
                   ddt.as<float>(), dcore.as<__half>(), T, Hk, Hv, D, 1e-6f, ctx.compute_stream());
  gdn_rmsnorm_gated_fp16(dcore.as<__half>(), dz.as<__half>(), dnw.as<float>(), dout.as<__half>(),
                         T * Hv, D, 1e-6f, ctx.compute_stream());
  QWEDIT_CUDA_CHECK(cudaStreamSynchronize(ctx.compute_stream()));

  std::vector<__half> got_h(T * Hv * D);
  QWEDIT_CUDA_CHECK(cudaMemcpy(got_h.data(), dout.data(), dout.bytes(), cudaMemcpyDeviceToHost));
  check_rms("Qwen3.5 GDN conv+delta+norm", out_ref, from_half(got_h), 5e-3);
}

void test_vae_conv_and_attn(DeviceContext& ctx) {
  std::mt19937 rng(999);
  std::normal_distribution<float> nd(0.0f, 0.4f);
  const int C_in = 16, C_out = 24, H = 9, W = 11;
  std::vector<float> in(C_in * H * W), w(C_out * C_in * 9), b(C_out);
  for (auto& v : in) v = nd(rng);
  for (auto& v : w) v = nd(rng);
  for (auto& v : b) v = nd(rng);

  std::vector<double> ref(C_out * H * W, 0.0);
  for (int oc = 0; oc < C_out; ++oc) {
    for (int oh = 0; oh < H; ++oh) {
      for (int ow = 0; ow < W; ++ow) {
        double acc = b[oc];
        for (int ic = 0; ic < C_in; ++ic) {
          for (int kh = 0; kh < 3; ++kh) {
            for (int kw = 0; kw < 3; ++kw) {
              int ih = oh - 1 + kh, iw = ow - 1 + kw;
              if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                acc += in[(ic * H + ih) * W + iw] * w[((oc * C_in + ic) * 3 + kh) * 3 + kw];
              }
            }
          }
        }
        ref[(oc * H + oh) * W + ow] = acc;
      }
    }
  }

  DeviceBuffer din(&ctx, in.size() * 4), dw(&ctx, w.size() * 4), db(&ctx, b.size() * 4);
  DeviceBuffer dout(&ctx, ref.size() * 4);
  DeviceBuffer dcol(&ctx, conv2d_col_bytes(C_in, 3, 3, H, W));
  QWEDIT_CUDA_CHECK(cudaMemcpy(din.data(), in.data(), din.bytes(), cudaMemcpyHostToDevice));
  QWEDIT_CUDA_CHECK(cudaMemcpy(dw.data(), w.data(), dw.bytes(), cudaMemcpyHostToDevice));
  QWEDIT_CUDA_CHECK(cudaMemcpy(db.data(), b.data(), db.bytes(), cudaMemcpyHostToDevice));

  conv2d_fp32(ctx.cublas(), din.as<float>(), dw.as<float>(), db.as<float>(), dout.as<float>(),
              C_in, H, W, C_out, 3, 3, 1, 1, dcol.as<float>(), dcol.bytes() / 3,
              ctx.compute_stream());
  QWEDIT_CUDA_CHECK(cudaStreamSynchronize(ctx.compute_stream()));
  std::vector<float> got(ref.size());
  QWEDIT_CUDA_CHECK(cudaMemcpy(got.data(), dout.data(), dout.bytes(), cudaMemcpyDeviceToHost));
  check_rms("VAE Conv2D 3x3 im2col+SGEMM", ref, got, 1e-5);

  // GroupNorm + SiLU FP64 oracle (verifies zero shared-memory race between sum & sq!)
  const int C_gn = 64, Hg = 13, Wg = 15, groups = 32;
  std::vector<float> gn_in(C_gn * Hg * Wg), gn_w(C_gn), gn_b(C_gn);
  for (auto& v : gn_in) v = nd(rng);
  for (auto& v : gn_w) v = 1.0f + 0.2f * nd(rng);
  for (auto& v : gn_b) v = 0.1f * nd(rng);

  std::vector<double> gn_ref(gn_in.size());
  const int cpg = C_gn / groups;
  const int hw = Hg * Wg;
  for (int g = 0; g < groups; ++g) {
    double sum = 0.0, sq = 0.0;
    for (int c = g * cpg; c < (g + 1) * cpg; ++c) {
      for (int i = 0; i < hw; ++i) {
        double v = gn_in[c * hw + i];
        sum += v;
        sq += v * v;
      }
    }
    double n = static_cast<double>(cpg * hw);
    double mean = sum / n;
    double inv_std = 1.0 / std::sqrt(std::max(sq / n - mean * mean, 0.0) + 1e-6);
    for (int c = g * cpg; c < (g + 1) * cpg; ++c) {
      for (int i = 0; i < hw; ++i) {
        double v = (gn_in[c * hw + i] - mean) * inv_std * gn_w[c] + gn_b[c];
        gn_ref[c * hw + i] = v / (1.0 + std::exp(-v));
      }
    }
  }
  DeviceBuffer dgi(&ctx, gn_in.size() * 4), dgw(&ctx, gn_w.size() * 4), dgb(&ctx, gn_b.size() * 4);
  DeviceBuffer dgo(&ctx, gn_in.size() * 4);
  QWEDIT_CUDA_CHECK(cudaMemcpy(dgi.data(), gn_in.data(), dgi.bytes(), cudaMemcpyHostToDevice));
  QWEDIT_CUDA_CHECK(cudaMemcpy(dgw.data(), gn_w.data(), dgw.bytes(), cudaMemcpyHostToDevice));
  QWEDIT_CUDA_CHECK(cudaMemcpy(dgb.data(), gn_b.data(), dgb.bytes(), cudaMemcpyHostToDevice));
  groupnorm_silu_fp32(dgi.as<float>(), dgw.as<float>(), dgb.as<float>(), dgo.as<float>(),
                      C_gn, Hg, Wg, groups, 1e-6f, true, ctx.compute_stream());
  QWEDIT_CUDA_CHECK(cudaStreamSynchronize(ctx.compute_stream()));
  std::vector<float> gn_got(gn_in.size());
  QWEDIT_CUDA_CHECK(cudaMemcpy(gn_got.data(), dgo.data(), dgo.bytes(), cudaMemcpyDeviceToHost));
  check_rms("VAE GroupNorm+SiLU (32g)", gn_ref, gn_got, 1e-5);
}

void test_unmerged_lora(DeviceContext& ctx) {
  std::mt19937 rng(31415);
  std::normal_distribution<float> nd(0.0f, 0.5f);
  const int M = 41, K = 128, N = 96, R = 32;
  std::vector<float> xf(M * K), yf(M * N), downf(R * K), upf(N * R);
  for (auto& v : xf) v = nd(rng);
  for (auto& v : yf) v = nd(rng);
  for (auto& v : downf) v = nd(rng);
  for (auto& v : upf) v = nd(rng);
  const float eff_scale = 1.25e-4f;

  auto xh = to_half(xf), yh = to_half(yf), dh = to_half(downf), uh = to_half(upf);
  std::vector<double> ref(M * N, 0.0);
  for (int m = 0; m < M; ++m) {
    std::vector<double> h(R, 0.0);
    for (int r = 0; r < R; ++r) {
      for (int k = 0; k < K; ++k) h[r] += __half2float(xh[m * K + k]) * __half2float(dh[r * K + k]);
    }
    for (int n = 0; n < N; ++n) {
      double delta = 0.0;
      for (int r = 0; r < R; ++r) delta += h[r] * __half2float(uh[n * R + r]);
      ref[m * N + n] = __half2float(yh[m * N + n]) + eff_scale * delta;
    }
  }

  DeviceBuffer dx(&ctx, xh.size() * 2), dy(&ctx, yh.size() * 2);
  DeviceBuffer dd(&ctx, dh.size() * 2), du(&ctx, uh.size() * 2), dsc(&ctx, M * R * 2);
  QWEDIT_CUDA_CHECK(cudaMemcpy(dx.data(), xh.data(), dx.bytes(), cudaMemcpyHostToDevice));
  QWEDIT_CUDA_CHECK(cudaMemcpy(dy.data(), yh.data(), dy.bytes(), cudaMemcpyHostToDevice));
  QWEDIT_CUDA_CHECK(cudaMemcpy(dd.data(), dh.data(), dd.bytes(), cudaMemcpyHostToDevice));
  QWEDIT_CUDA_CHECK(cudaMemcpy(du.data(), uh.data(), du.bytes(), cudaMemcpyHostToDevice));

  LoraView lv{dd.as<__half>(), du.as<__half>(), R, eff_scale};
  apply_lora_fp16(ctx.cublas(), dx.as<__half>(), lv, dy.as<__half>(), M, N, K, dsc.as<__half>());
  QWEDIT_CUDA_CHECK(cudaStreamSynchronize(ctx.compute_stream()));
  std::vector<__half> got_h(M * N);
  QWEDIT_CUDA_CHECK(cudaMemcpy(got_h.data(), dy.data(), dy.bytes(), cudaMemcpyDeviceToHost));
  check_rms("Unmerged rescaled-FP16 LoRA", ref, from_half(got_h), 2e-3);
}

void test_autobrane_kernels(DeviceContext& ctx) {
  std::mt19937 rng(202612);
  std::normal_distribution<float> nd(0.0f, 0.7f);

  // 1. mean_pool_rows_fp16
  const int rows = 64, dim = 256;
  std::vector<float> xf(rows * dim);
  for (auto& v : xf) v = nd(rng);
  auto xh = to_half(xf);
  std::vector<double> mean_ref(dim, 0.0);
  for (int c = 0; c < dim; ++c) {
    for (int r = 0; r < rows; ++r) mean_ref[c] += __half2float(xh[r * dim + c]);
    mean_ref[c] /= static_cast<double>(rows);
  }
  DeviceBuffer dx(&ctx, xh.size() * 2), dmean(&ctx, dim * 2);
  QWEDIT_CUDA_CHECK(cudaMemcpy(dx.data(), xh.data(), dx.bytes(), cudaMemcpyHostToDevice));
  mean_pool_rows_fp16(dx.as<__half>(), dmean.as<__half>(), rows, dim, ctx.compute_stream());
  QWEDIT_CUDA_CHECK(cudaStreamSynchronize(ctx.compute_stream()));
  std::vector<__half> got_m(dim);
  QWEDIT_CUDA_CHECK(cudaMemcpy(got_m.data(), dmean.data(), dmean.bytes(), cudaMemcpyDeviceToHost));
  check_rms("Autobrane mean_pool_rows_fp16", mean_ref, from_half(got_m), 2e-3);

  // 2. downsample_spatial_grid_fp16 (8x8 -> 4x4)
  const int lh = 8, lw = 8, gh = 4, gw = 4;
  std::vector<double> grid_ref(gh * gw * dim, 0.0);
  for (int gy = 0; gy < gh; ++gy) {
    for (int gx = 0; gx < gw; ++gx) {
      int y0 = (gy * lh) / gh, y1 = std::max(y0 + 1, ((gy + 1) * lh) / gh);
      int x0 = (gx * lw) / gw, x1 = std::max(x0 + 1, ((gx + 1) * lw) / gw);
      int cnt = (y1 - y0) * (x1 - x0);
      for (int c = 0; c < dim; ++c) {
        double acc = 0.0;
        for (int y = y0; y < y1; ++y)
          for (int x = x0; x < x1; ++x) acc += __half2float(xh[(y * lw + x) * dim + c]);
        grid_ref[(gy * gw + gx) * dim + c] = acc / static_cast<double>(cnt);
      }
    }
  }
  DeviceBuffer dgrid(&ctx, gh * gw * dim * 2);
  downsample_spatial_grid_fp16(dx.as<__half>(), dgrid.as<__half>(), lh, lw, gh, gw, dim,
                               ctx.compute_stream());
  QWEDIT_CUDA_CHECK(cudaStreamSynchronize(ctx.compute_stream()));
  std::vector<__half> got_g(gh * gw * dim);
  QWEDIT_CUDA_CHECK(cudaMemcpy(got_g.data(), dgrid.data(), dgrid.bytes(), cudaMemcpyDeviceToHost));
  check_rms("Autobrane spatial_grid 8x8->4x4", grid_ref, from_half(got_g), 2e-3);

  // 3. steer_residual_fp16 (excitation + spatial box + exact orthogonal directional ablation)
  const int tlen = 8;
  const int seq = lh * lw + tlen;
  std::vector<float> sf(seq * dim), dir(dim);
  for (auto& v : sf) v = nd(rng);
  double dn = 0.0;
  for (auto& v : dir) { v = nd(rng); dn += static_cast<double>(v) * v; }
  dn = std::sqrt(dn);
  for (auto& v : dir) v = static_cast<float>(v / dn);
  auto sh = to_half(sf);

  // Test A: RMS-matched excitation restricted to bottom-right quadrant [0.5..1.0]x[0.5..1.0], image only
  const float strength_exc = 0.75f;
  std::vector<double> exc_ref(seq * dim);
  for (int r = 0; r < seq; ++r) {
    bool hit = false;
    if (r < lh * lw) {
      float cx = (static_cast<float>(r % lw) + 0.5f) / static_cast<float>(lw);
      float cy = (static_cast<float>(r / lw) + 0.5f) / static_cast<float>(lh);
      hit = (cx >= 0.5f && cx <= 1.0f && cy >= 0.5f && cy <= 1.0f);
    }
    double sq = 0.0;
    for (int c = 0; c < dim; ++c) {
      double v = __half2float(sh[r * dim + c]);
      sq += v * v;
    }
    double rms = std::sqrt(sq / dim + 1e-6);
    for (int c = 0; c < dim; ++c) {
      double v = __half2float(sh[r * dim + c]);
      exc_ref[r * dim + c] = hit ? (v + strength_exc * rms * dir[c]) : v;
    }
  }
  DeviceBuffer ds(&ctx, sh.size() * 2), ddir(&ctx, dim * 4);
  QWEDIT_CUDA_CHECK(cudaMemcpy(ds.data(), sh.data(), ds.bytes(), cudaMemcpyHostToDevice));
  QWEDIT_CUDA_CHECK(cudaMemcpy(ddir.data(), dir.data(), ddir.bytes(), cudaMemcpyHostToDevice));
  steer_residual_fp16(ds.as<__half>(), ddir.as<float>(), lh, lw, tlen, dim, strength_exc,
                      /*ablate=*/false, /*apply_image=*/true, /*apply_text=*/false,
                      0.5f, 0.5f, 1.0f, 1.0f, ctx.compute_stream());
  QWEDIT_CUDA_CHECK(cudaStreamSynchronize(ctx.compute_stream()));
  std::vector<__half> got_exc(seq * dim);
  QWEDIT_CUDA_CHECK(cudaMemcpy(got_exc.data(), ds.data(), ds.bytes(), cudaMemcpyDeviceToHost));
  check_rms("Autobrane steer_exc + spatial box", exc_ref, from_half(got_exc), 2e-3);

  // Test B: Exact orthogonal ablation (strength=1.0 -> dot(x_new, dir) == 0 for every image token!)
  QWEDIT_CUDA_CHECK(cudaMemcpy(ds.data(), sh.data(), ds.bytes(), cudaMemcpyHostToDevice));
  steer_residual_fp16(ds.as<__half>(), ddir.as<float>(), lh, lw, tlen, dim, 1.0f,
                      /*ablate=*/true, /*apply_image=*/true, /*apply_text=*/false,
                      0.0f, 0.0f, 1.0f, 1.0f, ctx.compute_stream());
  QWEDIT_CUDA_CHECK(cudaStreamSynchronize(ctx.compute_stream()));
  std::vector<__half> got_abl(seq * dim);
  QWEDIT_CUDA_CHECK(cudaMemcpy(got_abl.data(), ds.data(), ds.bytes(), cudaMemcpyDeviceToHost));
  std::vector<double> zero_ref(lh * lw, 0.0);
  std::vector<float> got_dots(lh * lw, 0.0f);
  for (int r = 0; r < lh * lw; ++r) {
    double dot = 0.0;
    for (int c = 0; c < dim; ++c) dot += __half2float(got_abl[r * dim + c]) * dir[c];
    got_dots[r] = static_cast<float>(dot);
  }
  check_rms("Autobrane orthogonal ablation dot=0", zero_ref, got_dots, 1e-2, 5e-3);
}

void test_tokenizer() {
  const char* env_root = std::getenv("QWEDIT_ROOT");
  std::filesystem::path tok_path =
      env_root ? (std::filesystem::path(env_root) / "models/MOSS-Image-SFT/tokenizer/tokenizer.json")
               : std::filesystem::path("models/MOSS-Image-SFT/tokenizer/tokenizer.json");
  if (!std::filesystem::exists(tok_path)) {
    tok_path = std::filesystem::path("../models/MOSS-Image-SFT/tokenizer/tokenizer.json");
  }
  if (!std::filesystem::exists(tok_path)) {
    std::printf("[SKIP] BPE tokenizer (model not present)\n");
    return;
  }
  auto tok = text::BpeTokenizer::load(tok_path);
  auto ids = tok.encode_moss_prompt("A neon sign reading HELLO");
  const std::vector<std::int32_t> expected = {
      248045, 846, 198, 32, 45092, 1777, 5122, 36410, 1537, 248046, 198, 248045, 74455, 198, 248068,
      198};
  const bool ok = (ids == expected);
  std::printf("[%s] %-32s len=%zu (expected=%zu)\n", ok ? "PASS" : "FAIL",
              "Qwen3.5 BPE tokenizer parity", ids.size(), expected.size());
  if (!ok) {
    std::printf("  got: ");
    for (auto i : ids) std::printf("%d ", i);
    std::printf("\n");
    ++g_failures;
  }
}

}  // namespace

int main() {
  DeviceContext ctx(0);
  ctx.init_handles();
  std::printf("Running Qwedit FP64 oracle tests on GPU %d: %s (sm_%d)\n",
              ctx.device_index(), ctx.device_name().c_str(), ctx.sm_version());

  test_int4_int6_gemm(ctx);
  test_flash_attn(ctx, 97, 6, 6, 128, false, "FlashAttn WMMA D=128 bidir");
  test_flash_attn(ctx, 71, 8, 2, 128, true, "FlashAttn WMMA D=128 causal+GQA");
  test_flash_attn(ctx, 43, 8, 2, 256, true, "FlashAttn Gen  D=256 causal+GQA");
  test_gdn(ctx);
  test_vae_conv_and_attn(ctx);
  test_unmerged_lora(ctx);
  test_autobrane_kernels(ctx);
  test_tokenizer();

  std::printf("\nSummary: %d failures\n", g_failures);
  return g_failures == 0 ? 0 : 1;
}
