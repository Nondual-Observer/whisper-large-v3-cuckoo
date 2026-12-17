/*
 * whisper_kernels_quant.cuh - Warp FWHT-64, Q4/Q8 dequant, LayerNorm, Embeddings, and GEMV kernels
 * =================================================================================================
 * Covers both single-clip (`M = 1`, CUDA Graph safe) and batched (`M = B_act`) operations,
 * including a strict row-independent batched GEMV path whose K-accumulation order is bit-invariant
 * to batch size `M` and active-slot compaction.
 */
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <float.h>
#include <math.h>
#include <stdint.h>

namespace cuckoo_cuda {

static constexpr int kCrossNSplits = 32;

__constant__ float c_lut16[16];

__device__ __forceinline__ float warp_sum32(float v) {
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ double warp_sum32_f64(double v) {
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_max32(float v) {
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__device__ __forceinline__ double warp_max32_f64(double v) {
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        v = fmax(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

/**
 * Exact 64-point orthonormal FWHT mapping unpermuted `(2*l, 2*l+1)` across 32 warp lanes
 * directly into Planar-32 `(lo[l] = even, hi[l] = odd)`. Works identically in inverse direction
 * when passed Planar-32 `(lo[l], hi[l])` to recover unpermuted `(2*l, 2*l+1)`.
 */
__device__ __forceinline__ void fwht64_to_planar32_warp(float a, float b, float &out_lo, float &out_hi) {
    const int lane = threadIdx.x & 31;
    float s = a + b;
    float d = a - b;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float os = __shfl_xor_sync(0xFFFFFFFFu, s, mask);
        float od = __shfl_xor_sync(0xFFFFFFFFu, d, mask);
        bool hi = (lane & mask) != 0;
        s = hi ? (os - s) : (s + os);
        d = hi ? (od - d) : (d + od);
    }
    out_lo = s * 0.125f;
    out_hi = d * 0.125f;
}

/** Load-time GPU permutation for INT8 weights: [0..63] -> Planar-32 [0,2..62, 1,3..63] (supports src == dst in-place). */
__global__ void permute_i8_planar32_kernel(const int8_t *src, int8_t *dst, int64_t n_groups) {
    const int64_t g = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (g >= n_groups) return;
    const int lane = threadIdx.x & 31;
    const int64_t base = g * 64;
    const int8_t e = src[base + lane * 2];
    const int8_t o = src[base + lane * 2 + 1];
    __syncwarp();
    dst[base + lane] = e;
    dst[base + 32 + lane] = o;
}

/** Transpose conv weights [C_out, C_in, 3] -> [C_out, 3, C_in] on GPU. */
__global__ void transpose_conv_k3_kernel(const half *__restrict__ src, half *__restrict__ dst, int C_out, int C_in) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tot = int64_t(C_out) * int64_t(C_in) * 3;
    if (idx >= tot) return;
    const int k = int(idx % 3);
    const int64_t tmp = idx / 3;
    const int ci = int(tmp % C_in);
    const int co = int(tmp / C_in);
    dst[(int64_t(co) * 3 + k) * C_in + ci] = src[idx];
}

/** Dequantize Planar-32 Q4_LUT16_G64 into FP16 scratch for cuBLAS GEMM (1 warp / group). */
__global__ void u4_planar32_dequant_kernel(
    const uint8_t *__restrict__ u4,
    const half *__restrict__ sc,
    half *__restrict__ out,
    int64_t n_groups_tot
) {
    const int64_t warp_id = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (warp_id >= n_groups_tot) return;
    const int lane = threadIdx.x & 31;
    const float lut_val = c_lut16[lane & 15];
    const uint8_t b = __ldg(&u4[warp_id * 32 + lane]);
    const float g = __half2float(__ldg(&sc[warp_id]));
    const float lo = __shfl_sync(0xFFFFFFFFu, lut_val, b & 0x0F) * g;
    const float hi = __shfl_sync(0xFFFFFFFFu, lut_val, b >> 4) * g;
    const int64_t base = warp_id * 64;
    out[base + lane] = __float2half(lo);
    out[base + 32 + lane] = __float2half(hi);
}

/** Dequantize Planar-32 Q8_0_G64 into FP16 scratch for cuBLAS GEMM (1 warp / group). */
__global__ void i8_planar32_dequant_kernel(
    const int8_t *__restrict__ i8,
    const half *__restrict__ sc,
    half *__restrict__ out,
    int64_t n_groups_tot
) {
    const int64_t warp_id = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (warp_id >= n_groups_tot) return;
    const int lane = threadIdx.x & 31;
    const float g = __half2float(__ldg(&sc[warp_id])) * (1.0f / 127.0f);
    const int64_t base = warp_id * 64;
    out[base + lane] = __float2half(float(__ldg(&i8[base + lane])) * g);
    out[base + 32 + lane] = __float2half(float(__ldg(&i8[base + 32 + lane])) * g);
}

/** Add FP32 bias [R] to Row-Major FP16 matrix Y[M, R]. */
__global__ void add_bias_f16_kernel(half *__restrict__ y, const float *__restrict__ bias, int M, int R) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tot = int64_t(M) * R;
    if (idx >= tot) return;
    const int r = int(idx % R);
    y[idx] = __float2half(__half2float(y[idx]) + __ldg(&bias[r]));
}

/**
 * Fused Residual Add (`x = x + res`), FP32 LayerNorm, and Planar-32 FWHT-64 rotation.
 * Expects D % 64 == 0. Runs 8 warps (256 threads) per row; works for both M=1 and M>1.
 */
template <bool HAS_RES>
__global__ void fused_add_ln_fwht64_kernel(
    half *__restrict__ x,
    const half *__restrict__ res,
    const float *__restrict__ w,
    const float *__restrict__ b,
    half *__restrict__ y_rot,
    int D
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;
    const int n_groups = D >> 6;

    half *row_x = x + int64_t(m) * D;
    const half *row_r = HAS_RES ? (res + int64_t(m) * D) : nullptr;
    half *row_y = y_rot + int64_t(m) * D;
    half2 *row_x2 = reinterpret_cast<half2 *>(row_x);
    const half2 *row_r2 = HAS_RES ? reinterpret_cast<const half2 *>(row_r) : nullptr;

    float sum = 0.0f;
    for (int g = warp; g < n_groups; g += n_warps) {
        const int idx2 = g * 32 + lane;
        half2 hx = row_x2[idx2];
        float v0 = __half2float(hx.x);
        float v1 = __half2float(hx.y);
        if constexpr (HAS_RES) {
            half2 hr = __ldg(&row_r2[idx2]);
            v0 += __half2float(hr.x);
            v1 += __half2float(hr.y);
            row_x2[idx2] = __floats2half2_rn(v0, v1);
        }
        sum += v0 + v1;
    }

    sum = warp_sum32(sum);
    __shared__ float smem[8];
    if (lane == 0) smem[warp] = sum;
    __syncthreads();

    if (tid == 0) {
        float ts = 0.0f;
        for (int i = 0; i < n_warps; ++i) ts += smem[i];
        smem[0] = ts / float(D);
    }
    __syncthreads();
    const float mu = smem[0];
    __syncthreads(); // All warps finish reading smem[0] before Pass 2 reuses smem[warp]

    float cvar = 0.0f;
    for (int g = warp; g < n_groups; g += n_warps) {
        const int idx2 = g * 32 + lane;
        half2 hx = row_x2[idx2];
        float d0 = __half2float(hx.x) - mu;
        float d1 = __half2float(hx.y) - mu;
        cvar += d0 * d0 + d1 * d1;
    }
    cvar = warp_sum32(cvar);
    if (lane == 0) smem[warp] = cvar;
    __syncthreads();
    if (tid == 0) {
        float tv = 0.0f;
        for (int i = 0; i < n_warps; ++i) tv += smem[i];
        smem[0] = rsqrtf(tv / float(D) + 1e-5f);
    }
    __syncthreads();

    const float rstd = smem[0];
    for (int g = warp; g < n_groups; g += n_warps) {
        const int c0 = g * 64 + lane * 2;
        const int idx2 = g * 32 + lane;
        half2 hx = row_x2[idx2];
        float h0 = (__half2float(hx.x) - mu) * rstd * __ldg(&w[c0]) + __ldg(&b[c0]);
        float h1 = (__half2float(hx.y) - mu) * rstd * __ldg(&w[c0 + 1]) + __ldg(&b[c0 + 1]);
        float lo, hi;
        fwht64_to_planar32_warp(h0, h1, lo, hi);
        row_y[g * 64 + lane] = __float2half(lo);
        row_y[g * 64 + 32 + lane] = __float2half(hi);
    }
}

/** Fused [Optional Bias Add] + [Optional Exact ERF GELU] + Planar-32 FWHT-64 rotation (1 warp / 64 elems). */
template <bool HAS_BIAS, bool APPLY_GELU>
__global__ void fused_bias_gelu_fwht64_kernel(
    const half *__restrict__ x,
    const float *__restrict__ bias,
    half *__restrict__ y_rot,
    int M,
    int D
) {
    const int64_t n_groups_tot = int64_t(M) * (D >> 6);
    const int64_t g_idx = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (g_idx >= n_groups_tot) return;
    const int lane = threadIdx.x & 31;
    const int64_t elem_base = g_idx * 64;
    const int c0 = int(elem_base % D) + lane * 2;
    const half2 hx = *reinterpret_cast<const half2 *>(x + elem_base + lane * 2);
    float v0 = __half2float(hx.x);
    float v1 = __half2float(hx.y);
    if constexpr (HAS_BIAS) {
        v0 += __ldg(&bias[c0]);
        v1 += __ldg(&bias[c0 + 1]);
    }
    if constexpr (APPLY_GELU) {
        constexpr float kInvSqrt2 = 0.7071067811865475244f;
        v0 = 0.5f * v0 * (1.0f + erff(v0 * kInvSqrt2));
        v1 = 0.5f * v1 * (1.0f + erff(v1 * kInvSqrt2));
    }
    float lo, hi;
    fwht64_to_planar32_warp(v0, v1, lo, hi);
    y_rot[elem_base + lane] = __float2half(lo);
    y_rot[elem_base + 32 + lane] = __float2half(hi);
}

/** Standalone FP32 LayerNorm with optional residual add (used for encoder.ln_post; supports res == y in-place). */
template <bool HAS_RES>
__global__ void layernorm_f16_kernel(
    const half *__restrict__ x,
    const half *res,
    const float *__restrict__ w,
    const float *__restrict__ b,
    half *y,
    int D
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;

    const half *row_x = x + int64_t(m) * D;
    const half *row_r = HAS_RES ? (res + int64_t(m) * D) : nullptr;
    half *row_y = y + int64_t(m) * D;
    float sum = 0.0f;
    for (int c = tid; c < D; c += blockDim.x) {
        float v = __half2float(__ldg(&row_x[c]));
        if constexpr (HAS_RES) v += __half2float(row_r[c]);
        sum += v;
    }
    sum = warp_sum32(sum);
    __shared__ float smem[8];
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int i = 0; i < n_warps; ++i) s += smem[i];
        smem[0] = s / float(D);
    }
    __syncthreads();
    const float mu = smem[0];
    __syncthreads(); // All warps finish reading smem[0] before Pass 2 reuses smem[warp]

    float cvar = 0.0f;
    for (int c = tid; c < D; c += blockDim.x) {
        float v = __half2float(__ldg(&row_x[c]));
        if constexpr (HAS_RES) v += __half2float(row_r[c]);
        float d = v - mu;
        cvar += d * d;
    }
    cvar = warp_sum32(cvar);
    if (lane == 0) smem[warp] = cvar;
    __syncthreads();
    if (tid == 0) {
        float v = 0.0f;
        for (int i = 0; i < n_warps; ++i) v += smem[i];
        smem[0] = rsqrtf(v / float(D) + 1e-5f);
    }
    __syncthreads();
    const float rstd = smem[0];
    for (int c = tid; c < D; c += blockDim.x) {
        float v = __half2float(__ldg(&row_x[c]));
        if constexpr (HAS_RES) v += __half2float(row_r[c]);
        float val = (v - mu) * rstd * __ldg(&w[c]) + __ldg(&b[c]);
        row_y[c] = __float2half(val);
    }
}

/** M=1 Decode Token Embedding (Q4_LUT16_G64 -> inverse Planar-32 FWHT64 -> + dec_pos[pos]). */
__global__ void embed_u4_add_pos_kernel(
    const int32_t *__restrict__ tok_ptr,
    const int32_t *__restrict__ pos_ptr,
    const uint8_t *__restrict__ u4,
    const half *__restrict__ sc,
    const half *__restrict__ dec_pos,
    half *__restrict__ out,
    int D,
    int n_vocab,
    int n_ctx
) {
    const int tid = *tok_ptr;
    const int pos = *pos_ptr;
    if (tid < 0 || tid >= n_vocab || pos < 0 || pos >= n_ctx) return;
    const int n_groups = D >> 6;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;
    const float lut_val = c_lut16[lane & 15];

    const uint8_t *u4_row = u4 + int64_t(tid) * (D >> 1);
    const half *sc_row = sc + int64_t(tid) * n_groups;
    const half2 *pos2 = reinterpret_cast<const half2 *>(dec_pos + int64_t(pos) * D);
    half2 *out2 = reinterpret_cast<half2 *>(out);

    for (int g = warp; g < n_groups; g += n_warps) {
        const uint8_t b = __ldg(&u4_row[g * 32 + lane]);
        const float s = __half2float(__ldg(&sc_row[g]));
        const float r_lo = __shfl_sync(0xFFFFFFFFu, lut_val, b & 0x0F) * s;
        const float r_hi = __shfl_sync(0xFFFFFFFFu, lut_val, b >> 4) * s;
        float e0, o1;
        fwht64_to_planar32_warp(r_lo, r_hi, e0, o1);
        half2 hp = __ldg(&pos2[g * 32 + lane]);
        out2[g * 32 + lane] = __floats2half2_rn(e0 + __half2float(hp.x), o1 + __half2float(hp.y));
    }
}

/** Optional Q8_0_G64 fallback for M=1 Token Embedding (Planar-32 INT8 -> inverse FWHT64 -> + dec_pos). */
__global__ void embed_i8_add_pos_kernel(
    const int32_t *__restrict__ tok_ptr,
    const int32_t *__restrict__ pos_ptr,
    const int8_t *__restrict__ i8,
    const half *__restrict__ sc,
    const half *__restrict__ dec_pos,
    half *__restrict__ out,
    int D,
    int n_vocab,
    int n_ctx
) {
    const int tid = *tok_ptr;
    const int pos = *pos_ptr;
    if (tid < 0 || tid >= n_vocab || pos < 0 || pos >= n_ctx) return;
    const int n_groups = D >> 6;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;

    const int8_t *i8_row = i8 + int64_t(tid) * D;
    const half *sc_row = sc + int64_t(tid) * n_groups;
    const half2 *pos2 = reinterpret_cast<const half2 *>(dec_pos + int64_t(pos) * D);
    half2 *out2 = reinterpret_cast<half2 *>(out);

    for (int g = warp; g < n_groups; g += n_warps) {
        const float s = __half2float(__ldg(&sc_row[g])) * (1.0f / 127.0f);
        const float r_lo = float(__ldg(&i8_row[g * 64 + lane])) * s;
        const float r_hi = float(__ldg(&i8_row[g * 64 + 32 + lane])) * s;
        float e0, o1;
        fwht64_to_planar32_warp(r_lo, r_hi, e0, o1);
        half2 hp = __ldg(&pos2[g * 32 + lane]);
        out2[g * 32 + lane] = __floats2half2_rn(e0 + __half2float(hp.x), o1 + __half2float(hp.y));
    }
}

/** Batched Decode Token Embedding (`grid = B_act`, `block = 320`): Q4_LUT16_G64 + dec_pos[pos[m]]. */
__global__ void embed_u4_add_pos_batch_kernel(
    const int32_t *__restrict__ tok_arr,
    const int32_t *__restrict__ pos_arr,
    const uint8_t *__restrict__ u4,
    const half *__restrict__ sc,
    const half *__restrict__ dec_pos,
    half *__restrict__ out,
    int B_act,
    int D,
    int n_vocab,
    int n_ctx
) {
    const int m = blockIdx.x;
    if (m >= B_act) return;
    const int tid = tok_arr[m];
    const int pos = pos_arr[m];
    if (tid < 0 || tid >= n_vocab || pos < 0 || pos >= n_ctx) return;
    const int n_groups = D >> 6;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;
    const float lut_val = c_lut16[lane & 15];

    const uint8_t *u4_row = u4 + int64_t(tid) * (D >> 1);
    const half *sc_row = sc + int64_t(tid) * n_groups;
    const half2 *pos2 = reinterpret_cast<const half2 *>(dec_pos + int64_t(pos) * D);
    half2 *out2 = reinterpret_cast<half2 *>(out + int64_t(m) * D);

    for (int g = warp; g < n_groups; g += n_warps) {
        const uint8_t b = __ldg(&u4_row[g * 32 + lane]);
        const float s = __half2float(__ldg(&sc_row[g]));
        const float r_lo = __shfl_sync(0xFFFFFFFFu, lut_val, b & 0x0F) * s;
        const float r_hi = __shfl_sync(0xFFFFFFFFu, lut_val, b >> 4) * s;
        float e0, o1;
        fwht64_to_planar32_warp(r_lo, r_hi, e0, o1);
        half2 hp = __ldg(&pos2[g * 32 + lane]);
        out2[g * 32 + lane] = __floats2half2_rn(e0 + __half2float(hp.x), o1 + __half2float(hp.y));
    }
}

/** Batched Decode Token Embedding (`grid = B_act`, `block = 320`): Q8_0_G64 + dec_pos[pos[m]]. */
__global__ void embed_i8_add_pos_batch_kernel(
    const int32_t *__restrict__ tok_arr,
    const int32_t *__restrict__ pos_arr,
    const int8_t *__restrict__ i8,
    const half *__restrict__ sc,
    const half *__restrict__ dec_pos,
    half *__restrict__ out,
    int B_act,
    int D,
    int n_vocab,
    int n_ctx
) {
    const int m = blockIdx.x;
    if (m >= B_act) return;
    const int tid = tok_arr[m];
    const int pos = pos_arr[m];
    if (tid < 0 || tid >= n_vocab || pos < 0 || pos >= n_ctx) return;
    const int n_groups = D >> 6;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;

    const int8_t *i8_row = i8 + int64_t(tid) * D;
    const half *sc_row = sc + int64_t(tid) * n_groups;
    const half2 *pos2 = reinterpret_cast<const half2 *>(dec_pos + int64_t(pos) * D);
    half2 *out2 = reinterpret_cast<half2 *>(out + int64_t(m) * D);

    for (int g = warp; g < n_groups; g += n_warps) {
        const float s = __half2float(__ldg(&sc_row[g])) * (1.0f / 127.0f);
        const float r_lo = float(__ldg(&i8_row[g * 64 + lane])) * s;
        const float r_hi = float(__ldg(&i8_row[g * 64 + 32 + lane])) * s;
        float e0, o1;
        fwht64_to_planar32_warp(r_lo, r_hi, e0, o1);
        half2 hp = __ldg(&pos2[g * 32 + lane]);
        out2[g * 32 + lane] = __floats2half2_rn(e0 + __half2float(hp.x), o1 + __half2float(hp.y));
    }
}

/** High-Bandwidth Q4_LUT16_G64 Planar-32 Decode GEMV (`M = 1`). */
template <typename OutT, bool HAS_BIAS, int SMEM_K>
__global__ void s63_planar32_gemv_kernel(
    const half *__restrict__ x_rot,
    const uint8_t *__restrict__ u4,
    const half *__restrict__ sc,
    const float *__restrict__ bias,
    OutT *__restrict__ y,
    int R,
    int K
) {
    __shared__ half sx[SMEM_K > 0 ? SMEM_K : 1];
    if constexpr (SMEM_K > 0) {
        const half2 *x2 = reinterpret_cast<const half2 *>(x_rot);
        half2 *s2 = reinterpret_cast<half2 *>(sx);
        for (int c = threadIdx.x; c < (K >> 1); c += blockDim.x) {
            s2[c] = __ldg(&x2[c]);
        }
        __syncthreads();
    }

    const int warp_in_blk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float lut_val = c_lut16[lane & 15];
    const int r = blockIdx.x * (blockDim.x >> 5) + warp_in_blk;
    if (r >= R) return;

    const int n_groups = K >> 6;
    const int k_half = K >> 1;
    const uint8_t *u4_row = u4 + int64_t(r) * k_half;
    const uint32_t *u4_u32 = reinterpret_cast<const uint32_t *>(u4_row);
    const half *sc_row = sc + int64_t(r) * n_groups;
    const half *xsrc = (SMEM_K > 0) ? sx : x_rot;

    float acc = 0.0f;
    int g = 0;
    for (; g + 4 <= n_groups; g += 4) {
        const uint32_t word = __ldg(&u4_u32[g * 8 + lane]);
        const int sub_g = lane >> 3;
        const int j0 = (lane & 7) * 4;
        const int x_base = (g + sub_g) * 64 + j0;
        const float scale = __half2float(__ldg(&sc_row[g + sub_g]));

        const half2 h0a = *reinterpret_cast<const half2 *>(&xsrc[x_base]);
        const half2 h0b = *reinterpret_cast<const half2 *>(&xsrc[x_base + 2]);
        const half2 h1a = *reinterpret_cast<const half2 *>(&xsrc[x_base + 32]);
        const half2 h1b = *reinterpret_cast<const half2 *>(&xsrc[x_base + 34]);
        const float fx[4] = { __half2float(h0a.x), __half2float(h0a.y), __half2float(h0b.x), __half2float(h0b.y) };
        const float gx[4] = { __half2float(h1a.x), __half2float(h1a.y), __half2float(h1b.x), __half2float(h1b.y) };

        float sub = 0.0f;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t byte_v = (word >> (b * 8)) & 0xFFu;
            const float w0 = __shfl_sync(0xFFFFFFFFu, lut_val, byte_v & 0x0Fu);
            const float w1 = __shfl_sync(0xFFFFFFFFu, lut_val, byte_v >> 4);
            sub += w0 * fx[b] + w1 * gx[b];
        }
        acc += sub * scale;
    }

    for (; g < n_groups; ++g) {
        const uint8_t byte_v = __ldg(&u4_row[g * 32 + lane]);
        const float scale = __half2float(__ldg(&sc_row[g]));
        const int x_base = g * 64 + lane;
        const float x0 = __half2float((SMEM_K > 0) ? sx[x_base] : __ldg(&x_rot[x_base]));
        const float x1 = __half2float((SMEM_K > 0) ? sx[x_base + 32] : __ldg(&x_rot[x_base + 32]));
        const float w0 = __shfl_sync(0xFFFFFFFFu, lut_val, byte_v & 0x0Fu);
        const float w1 = __shfl_sync(0xFFFFFFFFu, lut_val, byte_v >> 4);
        acc += (w0 * x0 + w1 * x1) * scale;
    }

    acc = warp_sum32(acc);
    if (lane == 0) {
        if constexpr (HAS_BIAS) acc += __ldg(&bias[r]);
        if constexpr (sizeof(OutT) == 2) y[r] = __float2half(acc);
        else y[r] = acc;
    }
}

/** 128-bit LDG.E.128 Q4_LUT16_G64 GEMV (`K % 256 == 0`, 4 rows/warp). */
template <typename OutT, bool HAS_BIAS>
__global__ void s63_planar32_gemv_u4vec_kernel(
    const half *__restrict__ x_rot,
    const uint8_t *__restrict__ u4,
    const half *__restrict__ sc,
    const float *__restrict__ bias,
    OutT *__restrict__ y,
    int R,
    int K
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int sub_lane = lane & 7;
    const int row_in_warp = lane >> 3;
    const int r = (blockIdx.x * (blockDim.x >> 5) + warp) * 4 + row_in_warp;
    const bool active = (r < R);
    const float lut_val = c_lut16[lane & 15];

    const int n_groups = K >> 6;
    const int k_half = K >> 1;
    const uint4 *u4_16 = active ? reinterpret_cast<const uint4 *>(u4 + int64_t(r) * k_half) : nullptr;
    const half *sc_row = active ? (sc + int64_t(r) * n_groups) : nullptr;
    const half2 *x2_ptr = reinterpret_cast<const half2 *>(x_rot);

    float acc = 0.0f;
    for (int g = 0; g < n_groups; g += 4) {
        const uint4 wv = active ? __ldg(&u4_16[(g >> 2) * 8 + sub_lane]) : make_uint4(0u, 0u, 0u, 0u);
        const int sub_g = g + (sub_lane >> 1);
        const int half_off = (sub_lane & 1) * 16;
        const float scale = active ? __half2float(__ldg(&sc_row[sub_g])) : 0.0f;

        const uint32_t words[4] = { wv.x, wv.y, wv.z, wv.w };
        float sub = 0.0f;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const uint32_t word = words[wi];
            const int x_elem = sub_g * 64 + half_off + wi * 4;
            const uint2 hx0 = __ldg(reinterpret_cast<const uint2 *>(x2_ptr + (x_elem >> 1)));
            const uint2 hx1 = __ldg(reinterpret_cast<const uint2 *>(x2_ptr + ((x_elem + 32) >> 1)));
            const half2 a0 = *reinterpret_cast<const half2 *>(&hx0.x);
            const half2 a1 = *reinterpret_cast<const half2 *>(&hx0.y);
            const half2 b0 = *reinterpret_cast<const half2 *>(&hx1.x);
            const half2 b1 = *reinterpret_cast<const half2 *>(&hx1.y);
            const float fx[4] = { __half2float(a0.x), __half2float(a0.y), __half2float(a1.x), __half2float(a1.y) };
            const float gx[4] = { __half2float(b0.x), __half2float(b0.y), __half2float(b1.x), __half2float(b1.y) };
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t byte_v = (word >> (b * 8)) & 0xFFu;
                const float w0 = __shfl_sync(0xFFFFFFFFu, lut_val, byte_v & 0x0Fu);
                const float w1 = __shfl_sync(0xFFFFFFFFu, lut_val, byte_v >> 4);
                sub += w0 * fx[b] + w1 * gx[b];
            }
        }
        acc += sub * scale;
    }

    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    if (active && sub_lane == 0) {
        if constexpr (HAS_BIAS) acc += __ldg(&bias[r]);
        if constexpr (sizeof(OutT) == 2) y[r] = __float2half(acc);
        else y[r] = acc;
    }
}

/** 128-bit LDG.E.128 Q8_0_G64 GEMV (`K % 128 == 0`, 4 rows/warp). */
template <typename OutT, bool HAS_BIAS>
__global__ void s255_planar32_gemv_u4vec_kernel(
    const half *__restrict__ x_rot,
    const int8_t *__restrict__ i8,
    const half *__restrict__ sc,
    const float *__restrict__ bias,
    OutT *__restrict__ y,
    int R,
    int K
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int sub_lane = lane & 7;
    const int row_in_warp = lane >> 3;
    const int r = (blockIdx.x * (blockDim.x >> 5) + warp) * 4 + row_in_warp;
    const bool active = (r < R);

    const int n_groups = K >> 6;
    const uint4 *i8_16 = active ? reinterpret_cast<const uint4 *>(i8 + int64_t(r) * K) : nullptr;
    const half *sc_row = active ? (sc + int64_t(r) * n_groups) : nullptr;
    const half2 *x2_ptr = reinterpret_cast<const half2 *>(x_rot);

    float acc = 0.0f;
    for (int g = 0; g < n_groups; g += 2) {
        const uint4 wv = active ? __ldg(&i8_16[(g >> 1) * 8 + sub_lane]) : make_uint4(0u, 0u, 0u, 0u);
        const int sub_g = g + (sub_lane >> 2);
        const int c0 = (sub_lane & 3) * 16;
        const float scale = active ? (__half2float(__ldg(&sc_row[sub_g])) * (1.0f / 127.0f)) : 0.0f;

        const uint32_t words[4] = { wv.x, wv.y, wv.z, wv.w };
        float sub = 0.0f;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const uint32_t word = words[wi];
            const int x_elem = sub_g * 64 + c0 + wi * 4;
            const uint2 hx = __ldg(reinterpret_cast<const uint2 *>(x2_ptr + (x_elem >> 1)));
            const half2 a0 = *reinterpret_cast<const half2 *>(&hx.x);
            const half2 a1 = *reinterpret_cast<const half2 *>(&hx.y);
            const float fx[4] = { __half2float(a0.x), __half2float(a0.y), __half2float(a1.x), __half2float(a1.y) };
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int8_t iv = static_cast<int8_t>((word >> (b * 8)) & 0xFFu);
                sub += float(iv) * fx[b];
            }
        }
        acc += sub * scale;
    }

    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    if (active && sub_lane == 0) {
        if constexpr (HAS_BIAS) acc += __ldg(&bias[r]);
        if constexpr (sizeof(OutT) == 2) y[r] = __float2half(acc);
        else y[r] = acc;
    }
}

/** High-Bandwidth Q8_0_G64 Planar-32 Decode GEMV (`M = 1`). */
template <typename OutT, bool HAS_BIAS, int SMEM_K>
__global__ void s255_planar32_gemv_kernel(
    const half *__restrict__ x_rot,
    const int8_t *__restrict__ i8,
    const half *__restrict__ sc,
    const float *__restrict__ bias,
    OutT *__restrict__ y,
    int R,
    int K
) {
    __shared__ float sx[SMEM_K > 0 ? SMEM_K : 1];
    if constexpr (SMEM_K > 0) {
        for (int c = threadIdx.x; c < K; c += blockDim.x) {
            sx[c] = __half2float(__ldg(&x_rot[c]));
        }
        __syncthreads();
    }

    const int warp_in_blk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + warp_in_blk;
    if (r >= R) return;

    const int n_groups = K >> 6;
    const int8_t *i8_row = i8 + int64_t(r) * K;
    const uint32_t *i8_u32 = reinterpret_cast<const uint32_t *>(i8_row);
    const half *sc_row = sc + int64_t(r) * n_groups;

    float acc = 0.0f;
    int g = 0;
    for (; g + 2 <= n_groups; g += 2) {
        const uint32_t word = __ldg(&i8_u32[g * 16 + lane]);
        const int sub_g = lane >> 4;
        const int j0 = (lane & 15) * 4;
        const int x_base = (g + sub_g) * 64 + j0;
        const float scale = __half2float(__ldg(&sc_row[g + sub_g])) * (1.0f / 127.0f);

        float sub = 0.0f;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int8_t wv = static_cast<int8_t>((word >> (b * 8)) & 0xFFu);
            float xv;
            if constexpr (SMEM_K > 0) xv = sx[x_base + b];
            else xv = __half2float(__ldg(&x_rot[x_base + b]));
            sub += float(wv) * xv;
        }
        acc += sub * scale;
    }

    for (; g < n_groups; ++g) {
        const float scale = __half2float(__ldg(&sc_row[g])) * (1.0f / 127.0f);
        const int8_t w0 = __ldg(&i8_row[g * 64 + lane]);
        const int8_t w1 = __ldg(&i8_row[g * 64 + 32 + lane]);
        float x0, x1;
        if constexpr (SMEM_K > 0) {
            x0 = sx[g * 64 + lane];
            x1 = sx[g * 64 + 32 + lane];
        } else {
            x0 = __half2float(__ldg(&x_rot[g * 64 + lane]));
            x1 = __half2float(__ldg(&x_rot[g * 64 + 32 + lane]));
        }
        acc += (float(w0) * x0 + float(w1) * x1) * scale;
    }

    acc = warp_sum32(acc);
    if (lane == 0) {
        if constexpr (HAS_BIAS) acc += __ldg(&bias[r]);
        if constexpr (sizeof(OutT) == 2) y[r] = __float2half(acc);
        else y[r] = acc;
    }
}

/**
 * Strict row-independent batched Q4_LUT16_G64 GEMV (`grid = ((R+7)/8, (M+7)/8)`, `block = 256`).
 * Loads each quantized weight group ONCE per 8 batch rows (`8x` bandwidth amortization) while
 * keeping an identical per-row K-group reduction order regardless of `M` or active-slot compaction.
 */
template <typename OutT, bool HAS_BIAS>
__global__ void s63_planar32_batch_gemv_kernel(
    const half *__restrict__ x_rot, // [M, K]
    const uint8_t *__restrict__ u4, // [R, K/2]
    const half *__restrict__ sc,    // [R, K/64]
    const float *__restrict__ bias, // [R] or nullptr
    OutT *__restrict__ y,           // [M, R]
    int M,
    int R,
    int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= R) return;

    const int m0 = blockIdx.y * 8;
    const int m_cnt = min(8, M - m0);
    if (m_cnt <= 0) return;

    const float lut_val = c_lut16[lane & 15];
    const int n_groups = K >> 6;
    const uint8_t *u4_row = u4 + int64_t(r) * (K >> 1);
    const half *sc_row = sc + int64_t(r) * n_groups;

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (int g = 0; g < n_groups; ++g) {
        const uint8_t byte_v = __ldg(&u4_row[g * 32 + lane]);
        const float scale = __half2float(__ldg(&sc_row[g]));
        const float w0 = __shfl_sync(0xFFFFFFFFu, lut_val, byte_v & 0x0Fu) * scale;
        const float w1 = __shfl_sync(0xFFFFFFFFu, lut_val, byte_v >> 4) * scale;
        const int col0 = g * 64 + lane;
        const int col1 = col0 + 32;
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            if (mi < m_cnt) {
                const half *xm = x_rot + int64_t(m0 + mi) * K;
                acc[mi] += w0 * __half2float(__ldg(&xm[col0])) + w1 * __half2float(__ldg(&xm[col1]));
            }
        }
    }

    const float bval = HAS_BIAS ? __ldg(&bias[r]) : 0.0f;
    #pragma unroll
    for (int mi = 0; mi < 8; ++mi) {
        if (mi < m_cnt) {
            float v = warp_sum32(acc[mi]);
            if (lane == 0) {
                if constexpr (HAS_BIAS) v += bval;
                if constexpr (sizeof(OutT) == 2) y[int64_t(m0 + mi) * R + r] = __float2half(v);
                else y[int64_t(m0 + mi) * R + r] = v;
            }
        }
    }
}

/**
 * Strict row-independent batched Q8_0_G64 GEMV (`grid = ((R+7)/8, (M+7)/8)`, `block = 256`).
 * Loads each INT8 weight group ONCE per 8 batch rows while preserving exact row-independent K order.
 */
template <typename OutT, bool HAS_BIAS>
__global__ void s255_planar32_batch_gemv_kernel(
    const half *__restrict__ x_rot, // [M, K]
    const int8_t *__restrict__ i8,  // [R, K]
    const half *__restrict__ sc,    // [R, K/64]
    const float *__restrict__ bias, // [R] or nullptr
    OutT *__restrict__ y,           // [M, R]
    int M,
    int R,
    int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= R) return;

    const int m0 = blockIdx.y * 8;
    const int m_cnt = min(8, M - m0);
    if (m_cnt <= 0) return;

    const int n_groups = K >> 6;
    const int8_t *i8_row = i8 + int64_t(r) * K;
    const half *sc_row = sc + int64_t(r) * n_groups;

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (int g = 0; g < n_groups; ++g) {
        const float scale = __half2float(__ldg(&sc_row[g])) * (1.0f / 127.0f);
        const float w0 = float(__ldg(&i8_row[g * 64 + lane])) * scale;
        const float w1 = float(__ldg(&i8_row[g * 64 + 32 + lane])) * scale;
        const int col0 = g * 64 + lane;
        const int col1 = col0 + 32;
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            if (mi < m_cnt) {
                const half *xm = x_rot + int64_t(m0 + mi) * K;
                acc[mi] += w0 * __half2float(__ldg(&xm[col0])) + w1 * __half2float(__ldg(&xm[col1]));
            }
        }
    }

    const float bval = HAS_BIAS ? __ldg(&bias[r]) : 0.0f;
    #pragma unroll
    for (int mi = 0; mi < 8; ++mi) {
        if (mi < m_cnt) {
            float v = warp_sum32(acc[mi]);
            if (lane == 0) {
                if constexpr (HAS_BIAS) v += bval;
                if constexpr (sizeof(OutT) == 2) y[int64_t(m0 + mi) * R + r] = __float2half(v);
                else y[int64_t(m0 + mi) * R + r] = v;
            }
        }
    }
}

} // namespace cuckoo_cuda
