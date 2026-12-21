#include "kernels/vae/vae_ops.h"

#include "core/device.h"

#include <cmath>

namespace qwedit::kernels {
namespace {

__global__ void im2col_strip_kernel(const float* __restrict__ in, float* __restrict__ col,
                                    std::int32_t C_in, std::int32_t H, std::int32_t W,
                                    std::int32_t kH, std::int32_t kW, std::int32_t stride,
                                    std::int32_t pad, std::int32_t oh_start,
                                    std::int32_t strip_h, std::int32_t W_out) {
  // col shape: [C_in * kH * kW, strip_h * W_out] (row-major)
  const std::int64_t strip_hw = static_cast<std::int64_t>(strip_h) * W_out;
  const std::int64_t K = static_cast<std::int64_t>(C_in) * kH * kW;
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= K * strip_hw) return;

  const std::int64_t row = idx / strip_hw;
  const std::int64_t pos = idx % strip_hw;
  const std::int32_t oh = oh_start + static_cast<std::int32_t>(pos / W_out);
  const std::int32_t ow = static_cast<std::int32_t>(pos % W_out);

  const std::int32_t kw = static_cast<std::int32_t>(row % kW);
  const std::int32_t tmp = static_cast<std::int32_t>(row / kW);
  const std::int32_t kh = tmp % kH;
  const std::int32_t c = tmp / kH;

  const std::int32_t ih = oh * stride - pad + kh;
  const std::int32_t iw = ow * stride - pad + kw;
  if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
    col[idx] = in[(static_cast<std::int64_t>(c) * H + ih) * W + iw];
  } else {
    col[idx] = 0.0f;
  }
}

__global__ void add_chw_bias_kernel(float* __restrict__ out, const float* __restrict__ bias,
                                    std::int32_t C, std::int64_t HW) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<std::int64_t>(C) * HW) return;
  const std::int32_t c = static_cast<std::int32_t>(idx / HW);
  out[idx] += bias[c];
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
  return v;
}

__device__ __forceinline__ float block_sum(float v) {
  __shared__ float sm[32];
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  v = warp_sum(v);
  if (lane == 0) sm[wid] = v;
  __syncthreads();
  const int nwarps = blockDim.x >> 5;
  v = (threadIdx.x < nwarps) ? sm[threadIdx.x] : 0.0f;
  if (wid == 0) v = warp_sum(v);
  __syncthreads();  // Prevent next block_sum call from overwriting sm before warp 0 finishes reading
  return v;
}

__global__ void groupnorm_silu_kernel(const float* __restrict__ in, const float* __restrict__ w,
                                      const float* __restrict__ b, float* __restrict__ out,
                                      std::int32_t C, std::int64_t HW, std::int32_t num_groups,
                                      float eps, bool apply_silu) {
  const std::int32_t g = static_cast<std::int32_t>(blockIdx.x);
  const std::int32_t c_per_g = C / num_groups;
  const std::int32_t c_start = g * c_per_g;
  const std::int64_t group_elems = static_cast<std::int64_t>(c_per_g) * HW;
  const float* base = in + static_cast<std::int64_t>(c_start) * HW;
  float* obase = out + static_cast<std::int64_t>(c_start) * HW;

  float sum = 0.0f;
  float sq = 0.0f;
  for (std::int64_t i = threadIdx.x; i < group_elems; i += blockDim.x) {
    const float v = base[i];
    sum += v;
    sq += v * v;
  }
  sum = block_sum(sum);
  sq = block_sum(sq);

  __shared__ float mean_s;
  __shared__ float inv_std_s;
  if (threadIdx.x == 0) {
    const float inv_n = 1.0f / static_cast<float>(group_elems);
    mean_s = sum * inv_n;
    const float var = fmaxf(sq * inv_n - mean_s * mean_s, 0.0f);
    inv_std_s = rsqrtf(var + eps);
  }
  __syncthreads();

  const float mean = mean_s;
  const float inv_std = inv_std_s;
  for (std::int64_t i = threadIdx.x; i < group_elems; i += blockDim.x) {
    const std::int32_t c = c_start + static_cast<std::int32_t>(i / HW);
    float v = (base[i] - mean) * inv_std * w[c] + b[c];
    if (apply_silu) v = v / (1.0f + expf(-v));
    obase[i] = v;
  }
}

__global__ void upsample_nearest2x_kernel(const float* __restrict__ in, float* __restrict__ out,
                                          std::int32_t C, std::int32_t H, std::int32_t W) {
  const std::int32_t H2 = H * 2;
  const std::int32_t W2 = W * 2;
  const std::int64_t total = static_cast<std::int64_t>(C) * H2 * W2;
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const std::int32_t ow = static_cast<std::int32_t>(idx % W2);
  const std::int64_t tmp = idx / W2;
  const std::int32_t oh = static_cast<std::int32_t>(tmp % H2);
  const std::int32_t c = static_cast<std::int32_t>(tmp / H2);
  out[idx] = in[(static_cast<std::int64_t>(c) * H + (oh >> 1)) * W + (ow >> 1)];
}

__global__ void add_fp32_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                float* __restrict__ out, std::int64_t n) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) out[idx] = a[idx] + b[idx];
}

__global__ void row_softmax_scale_kernel(float* __restrict__ scores, std::int32_t rows,
                                         std::int32_t cols, float scale) {
  const std::int32_t r = static_cast<std::int32_t>(blockIdx.x);
  if (r >= rows) return;
  float* row = scores + static_cast<std::int64_t>(r) * cols;

  float mx = -1e30f;
  for (std::int32_t c = threadIdx.x; c < cols; c += blockDim.x) {
    const float v = row[c] * scale;
    row[c] = v;
    if (v > mx) mx = v;
  }
  __shared__ float sm[32];
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xFFFFFFFFu, mx, off));
  if (lane == 0) sm[wid] = mx;
  __syncthreads();
  const int nwarps = blockDim.x >> 5;
  mx = (threadIdx.x < nwarps) ? sm[threadIdx.x] : -1e30f;
  if (wid == 0) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xFFFFFFFFu, mx, off));
    if (lane == 0) sm[0] = mx;
  }
  __syncthreads();
  const float row_max = sm[0];

  float sum = 0.0f;
  for (std::int32_t c = threadIdx.x; c < cols; c += blockDim.x) {
    const float e = expf(row[c] - row_max);
    row[c] = e;
    sum += e;
  }
  sum = block_sum(sum);
  __shared__ float inv_sum_s;
  if (threadIdx.x == 0) inv_sum_s = 1.0f / sum;
  __syncthreads();
  const float inv_s = inv_sum_s;
  for (std::int32_t c = threadIdx.x; c < cols; c += blockDim.x) {
    row[c] *= inv_s;
  }
}

__global__ void vae_bn_unpatchify_kernel(const float* __restrict__ latents,
                                         const float* __restrict__ bn_mean,
                                         const float* __restrict__ bn_var, float bn_eps,
                                         float* __restrict__ out, std::int32_t C_patch,
                                         std::int32_t H, std::int32_t W) {
  // Exact match to pipeline_moss_image.py lines 434-436:
  //   z = z * sqrt(bn_var + eps) + bn_mean
  //   z.reshape(b, c//4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c//4, 2*h, 2*w)
  // So patch channel idx c = ((c_out * 2 + ph) * 2 + pw) maps to out[c_out, h*2 + ph, w*2 + pw]!
  const std::int64_t total = static_cast<std::int64_t>(C_patch) * H * W;
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const std::int32_t w = static_cast<std::int32_t>(idx % W);
  const std::int64_t tmp = idx / W;
  const std::int32_t h = static_cast<std::int32_t>(tmp % H);
  const std::int32_t c = static_cast<std::int32_t>(tmp / H);

  const float val = latents[idx] * sqrtf(bn_var[c] + bn_eps) + bn_mean[c];

  const std::int32_t pw = c & 1;
  const std::int32_t ph = (c >> 1) & 1;
  const std::int32_t c_out = c >> 2;
  const std::int32_t oh = h * 2 + ph;
  const std::int32_t ow = w * 2 + pw;
  out[(static_cast<std::int64_t>(c_out) * (H * 2) + oh) * (W * 2) + ow] = val;
}

__global__ void vae_chw_to_rgb8_kernel(const float* __restrict__ chw,
                                       std::uint8_t* __restrict__ rgb8, std::int32_t H,
                                       std::int32_t W) {
  const std::int64_t HW = static_cast<std::int64_t>(H) * W;
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= HW) return;
  for (int c = 0; c < 3; ++c) {
    float v = chw[static_cast<std::int64_t>(c) * HW + idx];
    v = fminf(fmaxf(v, -1.0f), 1.0f);
    v = (v * 0.5f + 0.5f) * 255.0f;
    const int q = static_cast<int>(lrintf(v));
    rgb8[idx * 3 + c] = static_cast<std::uint8_t>(q < 0 ? 0 : (q > 255 ? 255 : q));
  }
}

inline int div_up(std::int64_t n, int blk) {
  return static_cast<int>((n + blk - 1) / blk);
}

}  // namespace

std::size_t conv2d_col_bytes(std::int32_t C_in, std::int32_t kH, std::int32_t kW,
                             std::int32_t H_out, std::int32_t W_out) {
  if (kH == 1 && kW == 1) return 0;
  return static_cast<std::size_t>(C_in) * kH * kW * H_out * W_out * sizeof(float);
}

void conv2d_fp32(cublasHandle_t cublas, const float* in, const float* w, const float* bias,
                 float* out, std::int32_t C_in, std::int32_t H, std::int32_t W, std::int32_t C_out,
                 std::int32_t kH, std::int32_t kW, std::int32_t stride, std::int32_t pad,
                 float* col_scratch, std::size_t col_scratch_bytes, cudaStream_t stream) {
  const std::int32_t H_out = (H + 2 * pad - kH) / stride + 1;
  const std::int32_t W_out = (W + 2 * pad - kW) / stride + 1;
  const std::int32_t HW_out = H_out * W_out;
  const std::int32_t K = C_in * kH * kW;
  const float alpha = 1.0f;
  const float beta = 0.0f;

  if (kH == 1 && kW == 1 && stride == 1 && pad == 0) {
    QWEDIT_CUBLAS_CHECK(cublasSgemm(
        cublas, CUBLAS_OP_N, CUBLAS_OP_N,
        HW_out, C_out, K,
        &alpha,
        in, HW_out,
        w, K,
        &beta,
        out, HW_out));
  } else {
    const std::size_t bytes_per_row = static_cast<std::size_t>(K) * W_out * sizeof(float);
    std::int32_t max_strip_h = H_out;
    if (col_scratch_bytes > 0 && bytes_per_row > 0) {
      max_strip_h = static_cast<std::int32_t>(col_scratch_bytes / bytes_per_row);
      if (max_strip_h < 1) max_strip_h = 1;
      if (max_strip_h > H_out) max_strip_h = H_out;
    }

    for (std::int32_t oh = 0; oh < H_out; oh += max_strip_h) {
      const std::int32_t strip_h = (oh + max_strip_h <= H_out) ? max_strip_h : (H_out - oh);
      const std::int32_t strip_hw = strip_h * W_out;
      const std::int64_t total = static_cast<std::int64_t>(K) * strip_hw;
      im2col_strip_kernel<<<div_up(total, 256), 256, 0, stream>>>(
          in, col_scratch, C_in, H, W, kH, kW, stride, pad, oh, strip_h, W_out);
      QWEDIT_CUDA_CHECK(cudaGetLastError());

      QWEDIT_CUBLAS_CHECK(cublasSgemm(
          cublas, CUBLAS_OP_N, CUBLAS_OP_N,
          strip_hw, C_out, K,
          &alpha,
          col_scratch, strip_hw,
          w, K,
          &beta,
          out + static_cast<std::int64_t>(oh) * W_out, HW_out));
    }
  }

  if (bias != nullptr) {
    const std::int64_t total = static_cast<std::int64_t>(C_out) * HW_out;
    add_chw_bias_kernel<<<div_up(total, 256), 256, 0, stream>>>(out, bias, C_out, HW_out);
    QWEDIT_CUDA_CHECK(cudaGetLastError());
  }
}

void groupnorm_silu_fp32(const float* in, const float* w, const float* b, float* out,
                         std::int32_t C, std::int32_t H, std::int32_t W, std::int32_t num_groups,
                         float eps, bool apply_silu, cudaStream_t stream) {
  groupnorm_silu_kernel<<<num_groups, 256, 0, stream>>>(
      in, w, b, out, C, static_cast<std::int64_t>(H) * W, num_groups, eps, apply_silu);
  QWEDIT_CUDA_CHECK(cudaGetLastError());
}

void upsample_nearest2x_fp32(const float* in, float* out, std::int32_t C, std::int32_t H,
                             std::int32_t W, cudaStream_t stream) {
  const std::int64_t total = static_cast<std::int64_t>(C) * (H * 2) * (W * 2);
  upsample_nearest2x_kernel<<<div_up(total, 256), 256, 0, stream>>>(in, out, C, H, W);
  QWEDIT_CUDA_CHECK(cudaGetLastError());
}

void add_fp32(const float* a, const float* b, float* out, std::int64_t n, cudaStream_t stream) {
  add_fp32_kernel<<<div_up(n, 256), 256, 0, stream>>>(a, b, out, n);
  QWEDIT_CUDA_CHECK(cudaGetLastError());
}

void vae_spatial_attn_fp32(cublasHandle_t cublas, const float* q_chw, const float* k_chw,
                           const float* v_chw, float* out_chw, std::int32_t C, std::int32_t HW,
                           float* attn_scores_scratch, cudaStream_t stream) {
  // q_chw, k_chw, v_chw are row-major [C, HW] -> col-major [HW, C].
  // Row-major scores [HW, HW] = Q^T [HW, C] @ K [C, HW].
  // In col-major: scores_col [HW, HW] = K_col^T [HW, C]? Wait:
  //   scores_row(i, j) = sum_c Q_row(c, i) * K_row(c, j) = sum_c Q_col(i, c) * K_col(j, c).
  //   scores_col(j, i) = scores_row(i, j) = sum_c K_col(j, c) * Q_col^T(c, i)
  //   => scores_col = K_col [HW, C] @ Q_col^T [C, HW]  (OP_N, OP_T)!
  const float alpha = 1.0f;
  const float beta = 0.0f;
  QWEDIT_CUBLAS_CHECK(cublasSgemm(
      cublas, CUBLAS_OP_N, CUBLAS_OP_T,
      HW, HW, C,
      &alpha,
      k_chw, HW,
      q_chw, HW,
      &beta,
      attn_scores_scratch, HW));

  // Softmax over each row i (j = 0..HW-1) of scores_row [HW, HW]
  const float scale = 1.0f / std::sqrt(static_cast<float>(C));
  row_softmax_scale_kernel<<<HW, 256, 0, stream>>>(attn_scores_scratch, HW, HW, scale);
  QWEDIT_CUDA_CHECK(cudaGetLastError());

  // out_row [C, HW] = V_row [C, HW] @ P_row^T [HW, HW]
  //   out_row(c, i) = sum_j P_row(i, j) * V_row(c, j)
  // In col-major: out_col [HW, C] = P_col^T [HW, HW] @ V_col [HW, C] (OP_T, OP_N)!
  QWEDIT_CUBLAS_CHECK(cublasSgemm(
      cublas, CUBLAS_OP_T, CUBLAS_OP_N,
      HW, C, HW,
      &alpha,
      attn_scores_scratch, HW,
      v_chw, HW,
      &beta,
      out_chw, HW));
}

void vae_bn_unpatchify_fp32(const float* latents, const float* bn_mean, const float* bn_var,
                            float bn_eps, float* out, std::int32_t C_patch, std::int32_t H,
                            std::int32_t W, cudaStream_t stream) {
  const std::int64_t total = static_cast<std::int64_t>(C_patch) * H * W;
  vae_bn_unpatchify_kernel<<<div_up(total, 256), 256, 0, stream>>>(
      latents, bn_mean, bn_var, bn_eps, out, C_patch, H, W);
  QWEDIT_CUDA_CHECK(cudaGetLastError());
}

void vae_chw_to_rgb8(const float* chw, std::uint8_t* rgb8, std::int32_t H, std::int32_t W,
                     cudaStream_t stream) {
  const std::int64_t HW = static_cast<std::int64_t>(H) * W;
  vae_chw_to_rgb8_kernel<<<div_up(HW, 256), 256, 0, stream>>>(chw, rgb8, H, W);
  QWEDIT_CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwedit::kernels
