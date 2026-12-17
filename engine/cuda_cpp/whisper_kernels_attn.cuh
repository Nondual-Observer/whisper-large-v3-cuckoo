/*
 * whisper_kernels_attn.cuh - Single-clip and batched Conv1d, Pi0, Attention, and Logit-Filter kernels
 * ===================================================================================================
 * Provides 1-to-1 mathematical equivalence between single-clip (`M = 1`) and batched (`B_enc / B_act`)
 * paths, including per-clip Pi0 length boundaries and on-GPU Whisper timestamp/suppress filtering.
 */
#pragma once

#include "whisper_kernels_quant.cuh"

namespace cuckoo_cuda {

// =================================================================================================
// Single-clip (M = 1) Decode Attention & Encoder Helpers (CUDA Graph safe)
// =================================================================================================

/** M=1 Decode Self-Attention (`grid = nh`, `block = 32`): KV write + causal SDPA + Planar-32 FWHT64. */
__global__ void fused_m1_self_attn_fwht64_kernel(
    const half *__restrict__ qkv,
    half *__restrict__ k_cache,
    half *__restrict__ v_cache,
    const int32_t *__restrict__ pos_ptr,
    half *__restrict__ out_rot,
    float scale,
    int d_model,
    int n_ctx
) {
    const int h = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int pos = *pos_ptr;
    if (pos < 0 || pos >= n_ctx) return;

    const half2 *q2_ptr = reinterpret_cast<const half2 *>(qkv + h * 64);
    const half2 *k2_cur_ptr = reinterpret_cast<const half2 *>(qkv + d_model + h * 64);
    const half2 *v2_cur_ptr = reinterpret_cast<const half2 *>(qkv + 2 * d_model + h * 64);

    const half2 hq = __ldg(&q2_ptr[lane]);
    const float q0 = __half2float(hq.x) * scale;
    const float q1 = __half2float(hq.y) * scale;

    const half2 k_cur = __ldg(&k2_cur_ptr[lane]);
    const half2 v_cur = __ldg(&v2_cur_ptr[lane]);

    half2 *kc2 = reinterpret_cast<half2 *>(k_cache + int64_t(h) * n_ctx * 64);
    half2 *vc2 = reinterpret_cast<half2 *>(v_cache + int64_t(h) * n_ctx * 64);
    kc2[pos * 32 + lane] = k_cur;
    vc2[pos * 32 + lane] = v_cur;

    float m_i = -1e38f;
    float l_i = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int t = 0; t <= pos; ++t) {
        const half2 hk = (t == pos) ? k_cur : kc2[t * 32 + lane];
        const float dot = warp_sum32(q0 * __half2float(hk.x) + q1 * __half2float(hk.y));
        const float m_new = fmaxf(m_i, dot);
        const float alpha = (m_i > -1e30f) ? __expf(m_i - m_new) : 0.0f;
        const float p = __expf(dot - m_new);
        l_i = l_i * alpha + p;
        const half2 hv = (t == pos) ? v_cur : vc2[t * 32 + lane];
        acc0 = acc0 * alpha + p * __half2float(hv.x);
        acc1 = acc1 * alpha + p * __half2float(hv.y);
        m_i = m_new;
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    float lo, hi;
    fwht64_to_planar32_warp(acc0 * inv_l, acc1 * inv_l, lo, hi);
    out_rot[h * 64 + lane] = __float2half(lo);
    out_rot[h * 64 + 32 + lane] = __float2half(hi);
}

/** Flash-Decoding Split-KV Cross-Attention Stage 1 (`grid = (nh, kCrossNSplits)`, `block = 32`). */
__global__ void m1_cross_attn_split_kernel(
    const half *__restrict__ q,
    const half *__restrict__ k_cache,
    const half *__restrict__ v_cache,
    const float *__restrict__ bias_ptr,
    float *__restrict__ part_o,
    float *__restrict__ part_m,
    float *__restrict__ part_l,
    float scale,
    const int32_t *__restrict__ mxa_ptr,
    int cap
) {
    const int h = blockIdx.x;
    const int s = blockIdx.y;
    const int lane = threadIdx.x & 31;

    const int M_xa = min(cap, max(0, *mxa_ptr));
    const int per_split = (M_xa + kCrossNSplits - 1) / kCrossNSplits;
    const int n_start = s * per_split;
    const int n_end = min(n_start + per_split, M_xa);

    const half2 hq = __ldg(&reinterpret_cast<const half2 *>(q + h * 64)[lane]);
    const float q0 = __half2float(hq.x) * scale;
    const float q1 = __half2float(hq.y) * scale;

    const half2 *kc2 = reinterpret_cast<const half2 *>(k_cache + int64_t(h) * cap * 64);
    const half2 *vc2 = reinterpret_cast<const half2 *>(v_cache + int64_t(h) * cap * 64);

    float m_i = -1e38f;
    float l_i = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int t = n_start; t < n_end; ++t) {
        const float bias_t = __ldg(&bias_ptr[t]);
        const half2 hk = __ldg(&kc2[int64_t(t) * 32 + lane]);
        const float score = warp_sum32(q0 * __half2float(hk.x) + q1 * __half2float(hk.y)) + bias_t;
        const float m_new = fmaxf(m_i, score);
        const float alpha = (m_i > -1e30f) ? __expf(m_i - m_new) : 0.0f;
        const float p = __expf(score - m_new);
        l_i = l_i * alpha + p;
        const half2 hv = __ldg(&vc2[int64_t(t) * 32 + lane]);
        acc0 = acc0 * alpha + p * __half2float(hv.x);
        acc1 = acc1 * alpha + p * __half2float(hv.y);
        m_i = m_new;
    }

    const int slot = h * kCrossNSplits + s;
    if (lane == 0) {
        part_m[slot] = m_i;
        part_l[slot] = l_i;
    }
    part_o[slot * 64 + lane * 2] = acc0;
    part_o[slot * 64 + lane * 2 + 1] = acc1;
}

/** Flash-Decoding Split-KV Stage 2: merge splits + Planar-32 FWHT-64 (`grid = nh`, `block = 32`). */
__global__ void m1_cross_attn_reduce_fwht64_kernel(
    const float *__restrict__ part_o,
    const float *__restrict__ part_m,
    const float *__restrict__ part_l,
    half *__restrict__ out_rot
) {
    const int h = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int base = h * kCrossNSplits;

    float m_s = (lane < kCrossNSplits) ? part_m[base + lane] : -1e38f;
    float m_max = warp_max32(m_s);

    float w_s = (lane < kCrossNSplits && isfinite(m_s) && m_s > -1e30f) ? __expf(m_s - m_max) : 0.0f;
    float l_s = (lane < kCrossNSplits) ? part_l[base + lane] * w_s : 0.0f;
    float l_tot = warp_sum32(l_s);

    float o0 = 0.0f, o1 = 0.0f;
    #pragma unroll
    for (int s = 0; s < kCrossNSplits; ++s) {
        const float ms = __shfl_sync(0xFFFFFFFFu, m_s, s);
        if (isfinite(ms) && ms > -1e30f) {
            const float ws = __expf(ms - m_max);
            o0 += ws * part_o[(base + s) * 64 + lane * 2];
            o1 += ws * part_o[(base + s) * 64 + lane * 2 + 1];
        }
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    float lo, hi;
    fwht64_to_planar32_warp(o0 * inv_l, o1 * inv_l, lo, hi);
    out_rot[h * 64 + lane] = __float2half(lo);
    out_rot[h * 64 + 32 + lane] = __float2half(hi);
}

/** Copy `[M_xa, nh*64]` slice (at `src_row_stride` elements per frame) into head-major `[nh, cap, 64]`. */
__global__ void pack_head_major_f16_kernel(
    const half *__restrict__ src,
    int src_row_stride,
    half *__restrict__ dst_hm,
    int M_xa,
    int cap,
    int nh
) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int D = nh * 64;
    const int64_t tot = int64_t(M_xa) * D;
    if (idx >= tot) return;
    const int d = int(idx % 64);
    const int64_t tmp = idx / 64;
    const int h = int(tmp % nh);
    const int t = int(tmp / nh);
    dst_hm[(int64_t(h) * cap + t) * 64 + d] = __ldg(&src[int64_t(t) * src_row_stride + h * 64 + d]);
}

__global__ void fill_f32_kernel(float *ptr, int n, float val) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) ptr[idx] = val;
}

/** Argmax over FP32 logits (`grid = 1`, `block = 512`), NaN-safe with smallest-index tie-break. */
__global__ void argmax_f32_kernel(const float *__restrict__ logits, int32_t *__restrict__ out_tok, int n_vocab) {
    const int tid = threadIdx.x;
    if (n_vocab <= 0) {
        if (tid == 0) *out_tok = 0;
        return;
    }
    float best_v = -INFINITY;
    int best_i = -1;
    for (int i = tid; i < n_vocab; i += blockDim.x) {
        float v = __ldg(&logits[i]);
        if (!isnan(v) && (best_i < 0 || v > best_v)) { best_v = v; best_i = i; }
    }
    for (int off = 16; off >= 1; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        int oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (oi >= 0 && (best_i < 0 || ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
    }
    __shared__ float s_v[16];
    __shared__ int s_i[16];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) { s_v[warp] = best_v; s_i[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        const int nw = blockDim.x >> 5;
        float v = (lane < nw) ? s_v[lane] : -INFINITY;
        int i = (lane < nw) ? s_i[lane] : -1;
        for (int off = 16; off >= 1; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, i, off);
            if (oi >= 0 && (i < 0 || ov > v || (ov == v && oi < i))) { v = ov; i = oi; }
        }
        if (lane == 0) *out_tok = (i < 0) ? 0 : i;
    }
}

/** Row-wise Softmax + optional 1D tail_bias for Encoder Attention scores S[nh_c, M, M] (FP32) -> P (FP16). */
__global__ void enc_softmax_bias_f32_to_f16_kernel(
    const float *__restrict__ scores,
    const float *__restrict__ tail_bias,
    half *__restrict__ probs,
    int M,
    int nh_c
) {
    const int row_glob = blockIdx.x;
    if (row_glob >= nh_c * M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;

    const float *s_row = scores + int64_t(row_glob) * M;
    half *p_row = probs + int64_t(row_glob) * M;

    float lmax = -1e38f;
    for (int j = tid; j < M; j += blockDim.x) {
        float v = __ldg(&s_row[j]);
        if (tail_bias) v += __ldg(&tail_bias[j]);
        lmax = fmaxf(lmax, v);
    }
    lmax = warp_max32(lmax);
    __shared__ float smem[8];
    if (lane == 0) smem[warp] = lmax;
    __syncthreads();
    if (tid == 0) {
        float gmax = -1e38f;
        for (int i = 0; i < n_warps; ++i) gmax = fmaxf(gmax, smem[i]);
        smem[0] = gmax;
    }
    __syncthreads();
    const float gmax = smem[0];
    __syncthreads(); // Avoid WAR hazard on smem[0] before Pass 2 writes smem[warp]

    float lsum = 0.0f;
    for (int j = tid; j < M; j += blockDim.x) {
        float v = __ldg(&s_row[j]);
        if (tail_bias) v += __ldg(&tail_bias[j]);
        lsum += __expf(v - gmax);
    }
    lsum = warp_sum32(lsum);
    if (lane == 0) smem[warp] = lsum;
    __syncthreads();
    if (tid == 0) {
        float gsum = 0.0f;
        for (int i = 0; i < n_warps; ++i) gsum += smem[i];
        smem[0] = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
    }
    __syncthreads();
    const float inv_s = smem[0];
    for (int j = tid; j < M; j += blockDim.x) {
        float v = __ldg(&s_row[j]);
        if (tail_bias) v += __ldg(&tail_bias[j]);
        p_row[j] = __float2half(__expf(v - gmax) * inv_s);
    }
}

/** im2col for Conv1d (kernel=3, padding=1): x[T_in, C_in] -> x_col[T_out, 3 * C_in]. */
__global__ void im2col_conv1d_k3_kernel(
    const half *__restrict__ in,
    half *__restrict__ x_col,
    int T_in,
    int C_in,
    int stride,
    int T_out
) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int K_col = 3 * C_in;
    const int64_t tot = int64_t(T_out) * K_col;
    if (idx >= tot) return;
    const int col = int(idx % K_col);
    const int t = int(idx / K_col);
    const int k = col / C_in;
    const int ci = col - k * C_in;
    const int t_in = t * stride + (k - 1);
    x_col[idx] = (t_in >= 0 && t_in < T_in) ? __ldg(&in[int64_t(t_in) * C_in + ci]) : __float2half(0.0f);
}

/** Bias + exact ERF GELU + optional positional embedding add for Conv1d outputs. */
template <bool ADD_POS>
__global__ void conv_bias_gelu_pos_f16_kernel(
    half *__restrict__ x,
    const float *__restrict__ bias,
    const half *__restrict__ pos_emb,
    int T_out,
    int D
) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tot = int64_t(T_out) * D;
    if (idx >= tot) return;
    const int d = int(idx % D);
    float v = __half2float(x[idx]) + __ldg(&bias[d]);
    constexpr float kInvSqrt2 = 0.7071067811865475244f;
    v = 0.5f * v * (1.0f + erff(v * kInvSqrt2));
    if constexpr (ADD_POS) v += __half2float(__ldg(&pos_emb[idx]));
    x[idx] = __float2half(v);
}

/** Assemble compressed Pi_0 encoder stem x[0..n_win + n_tail) from silence vec + enc_pos[tail_pos]. */
__global__ void pi0_fill_tail_kernel(
    const half *__restrict__ sil_vec,
    const half *__restrict__ enc_pos,
    const int32_t *__restrict__ tail_pos,
    half *__restrict__ x_tail,
    int n_tail,
    int D
) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tot = int64_t(n_tail) * D;
    if (idx >= tot) return;
    const int d = int(idx % D);
    const int j = int(idx / D);
    const int pos = __ldg(&tail_pos[j]);
    const float v = __half2float(__ldg(&sil_vec[d])) + __half2float(__ldg(&enc_pos[int64_t(pos) * D + d]));
    x_tail[idx] = __float2half(v);
}

// =================================================================================================
// Batched Encoder & Decoder Kernels (variable-length safe, zero padding leakage)
// =================================================================================================

/** Batched im2col Conv1d (k=3, pad=1): respects per-clip `T_in_b[b]` so padding never bleeds into valid edges. */
__global__ void im2col_conv1d_k3_batch_kernel(
    const half *__restrict__ in,        // [B_enc, T_in_stride, C_in]
    const int32_t *__restrict__ T_in_b, // [B_enc]
    half *__restrict__ x_col,           // [B_enc, T_out_stride, 3 * C_in]
    int B_enc,
    int T_in_stride,
    int C_in,
    int stride,
    int T_out_stride
) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int K_col = 3 * C_in;
    const int64_t tot = int64_t(B_enc) * int64_t(T_out_stride) * K_col;
    if (idx >= tot) return;
    const int col = int(idx % K_col);
    const int64_t bt = idx / K_col;
    const int t = int(bt % T_out_stride);
    const int b = int(bt / T_out_stride);
    const int k = col / C_in;
    const int ci = col - k * C_in;
    const int T_cur = __ldg(&T_in_b[b]);
    const int t_in = t * stride + (k - 1);
    x_col[idx] = (t_in >= 0 && t_in < T_cur)
                     ? __ldg(&in[(int64_t(b) * T_in_stride + t_in) * C_in + ci])
                     : __float2half(0.0f);
}

/** Batched Conv1d bias + ERF GELU + optional enc_pos[t] add, strictly zeroing `t >= T_out_b[b]`. */
template <bool ADD_POS>
__global__ void conv_bias_gelu_pos_batch_f16_kernel(
    half *__restrict__ x,                // [B_enc, T_out_stride, D]
    const int32_t *__restrict__ T_out_b, // [B_enc]
    const float *__restrict__ bias,      // [D]
    const half *__restrict__ pos_emb,    // [n_audio_ctx, D] or nullptr
    int B_enc,
    int T_out_stride,
    int D
) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tot = int64_t(B_enc) * int64_t(T_out_stride) * D;
    if (idx >= tot) return;
    const int d = int(idx % D);
    const int64_t bt = idx / D;
    const int t = int(bt % T_out_stride);
    const int b = int(bt / T_out_stride);
    if (t >= __ldg(&T_out_b[b])) {
        x[idx] = __float2half(0.0f);
        return;
    }
    float v = __half2float(x[idx]) + __ldg(&bias[d]);
    constexpr float kInvSqrt2 = 0.7071067811865475244f;
    v = 0.5f * v * (1.0f + erff(v * kInvSqrt2));
    if constexpr (ADD_POS) v += __half2float(__ldg(&pos_emb[int64_t(t) * D + d]));
    x[idx] = __float2half(v);
}

/** Batched Pi_0 tail assembly into `enc_x[b, n_win[b] + j, d]` from shared `sil_vec[D]` + `enc_pos[tail_pos]`. */
__global__ void pi0_assemble_batch_kernel(
    const half *__restrict__ sil_vec,     // [D]
    const half *__restrict__ enc_pos,     // [n_audio_ctx, D]
    const int32_t *__restrict__ n_win_b,  // [B_enc]
    const int32_t *__restrict__ n_tail_b, // [B_enc]
    const int32_t *__restrict__ tail_pos, // [B_enc, M_cap]
    half *__restrict__ enc_x,             // [B_enc, M_blk, D]
    int B_enc,
    int M_blk,
    int M_cap,
    int D
) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tot = int64_t(B_enc) * int64_t(M_blk) * D;
    if (idx >= tot) return;
    const int d = int(idx % D);
    const int64_t bt = idx / D;
    const int t = int(bt % M_blk);
    const int b = int(bt / M_blk);
    const int nw = __ldg(&n_win_b[b]);
    const int nt = __ldg(&n_tail_b[b]);
    if (t < nw) return; // active stem frames already placed
    const int j = t - nw;
    if (j < nt) {
        const int pos = __ldg(&tail_pos[int64_t(b) * M_cap + j]);
        const float v = __half2float(__ldg(&sil_vec[d])) + __half2float(__ldg(&enc_pos[int64_t(pos) * D + d]));
        enc_x[idx] = __float2half(v);
    } else {
        enc_x[idx] = __float2half(0.0f);
    }
}

/**
 * Batched Encoder Softmax + per-clip Pi_0 `tail_bias` + hard length mask `j < mxa_b[b]` (zero `-inf` NaN hazard).
 * Processes one head across `b_chunk` clips (`grid = b_chunk * M_max`, `block = 256`).
 */
__global__ void enc_softmax_bias_batch_f32_to_f16_kernel(
    const float *__restrict__ scores,    // [b_chunk, M_max, M_max]
    const int32_t *__restrict__ mxa_b,   // [b_chunk]
    const float *__restrict__ tail_bias, // [b_chunk, M_cap]
    half *__restrict__ probs,            // [b_chunk, M_max, M_max]
    int M_max,
    int M_cap,
    int b_chunk
) {
    const int row_glob = blockIdx.x;
    if (row_glob >= b_chunk * M_max) return;
    const int b = row_glob / M_max;
    const int qt = row_glob - b * M_max;
    const int M_b = __ldg(&mxa_b[b]);

    const float *s_row = scores + int64_t(row_glob) * M_max;
    half *p_row = probs + int64_t(row_glob) * M_max;
    const int tid = threadIdx.x;

    if (qt >= M_b || M_b <= 0) {
        for (int j = tid; j < M_max; j += blockDim.x) p_row[j] = __float2half(0.0f);
        return;
    }

    const float *tb = tail_bias + int64_t(b) * M_cap;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;

    float lmax = -1e38f;
    for (int j = tid; j < M_b; j += blockDim.x) {
        float v = __ldg(&s_row[j]) + __ldg(&tb[j]);
        lmax = fmaxf(lmax, v);
    }
    lmax = warp_max32(lmax);
    __shared__ float smem[8];
    if (lane == 0) smem[warp] = lmax;
    __syncthreads();
    if (tid == 0) {
        float gmax = -1e38f;
        for (int i = 0; i < n_warps; ++i) gmax = fmaxf(gmax, smem[i]);
        smem[0] = gmax;
    }
    __syncthreads();
    const float gmax = smem[0];
    __syncthreads(); // Avoid WAR hazard on smem[0] before Pass 2 writes smem[warp]

    float lsum = 0.0f;
    for (int j = tid; j < M_b; j += blockDim.x) {
        float v = __ldg(&s_row[j]) + __ldg(&tb[j]);
        lsum += __expf(v - gmax);
    }
    lsum = warp_sum32(lsum);
    if (lane == 0) smem[warp] = lsum;
    __syncthreads();
    if (tid == 0) {
        float gsum = 0.0f;
        for (int i = 0; i < n_warps; ++i) gsum += smem[i];
        smem[0] = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
    }
    __syncthreads();
    const float inv_s = smem[0];

    for (int j = tid; j < M_max; j += blockDim.x) {
        if (j < M_b) {
            float v = __ldg(&s_row[j]) + __ldg(&tb[j]);
            p_row[j] = __float2half(__expf(v - gmax) * inv_s);
        } else {
            p_row[j] = __float2half(0.0f);
        }
    }
}

/** Pack batched `[B_enc, M_max, D]` (strided `src_row_stride`) into layer Cross-KV `[B_dec, nh, M_cap, 64]` at `slot_off`. */
__global__ void pack_head_major_batch_f16_kernel(
    const half *__restrict__ src,
    int src_row_stride,
    half *__restrict__ dst_layer_hm,
    int slot_off,
    int B_enc,
    int M_max,
    int M_cap,
    int nh
) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int D = nh * 64;
    const int64_t tot = int64_t(B_enc) * int64_t(M_max) * D;
    if (idx >= tot) return;
    const int d = int(idx % 64);
    const int64_t tmp1 = idx / 64;
    const int h = int(tmp1 % nh);
    const int64_t tmp2 = tmp1 / nh;
    const int t = int(tmp2 % M_max);
    const int b = int(tmp2 / M_max);
    const int slot = slot_off + b;
    const int64_t src_row = int64_t(b) * M_max + t;
    dst_layer_hm[((int64_t(slot) * nh + h) * M_cap + t) * 64 + d] =
        __ldg(&src[src_row * src_row_stride + h * 64 + d]);
}

/**
 * Batched Decode Self-Attention (`grid = (nh, B_act)`, `block = 32`):
 * Supports active-slot compaction (`slot = active_slots[m]`) while keeping Self-KV fixed per slot.
 */
__global__ void fused_batch_self_attn_fwht64_kernel(
    const half *__restrict__ qkv,         // [B_act, qkv_ld]
    int qkv_ld,
    int k_off,
    int v_off,
    half *__restrict__ k_cache_layer,     // [B_dec, nh, T_self_cap, 64]
    half *__restrict__ v_cache_layer,     // [B_dec, nh, T_self_cap, 64]
    const int32_t *__restrict__ active_slots, // [B_act]
    const int32_t *__restrict__ pos_arr,  // [B_act]
    half *__restrict__ out_rot,           // [B_act, D]
    float scale,
    int nh,
    int D,
    int T_self_cap
) {
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int slot = __ldg(&active_slots[m]);
    const int pos = __ldg(&pos_arr[m]);
    if (pos < 0 || pos >= T_self_cap) return;

    const half *row_qkv = qkv + int64_t(m) * qkv_ld;
    const half2 *q2_ptr = reinterpret_cast<const half2 *>(row_qkv + h * 64);
    const half2 *k2_cur_ptr = reinterpret_cast<const half2 *>(row_qkv + k_off + h * 64);
    const half2 *v2_cur_ptr = reinterpret_cast<const half2 *>(row_qkv + v_off + h * 64);

    const half2 hq = __ldg(&q2_ptr[lane]);
    const float q0 = __half2float(hq.x) * scale;
    const float q1 = __half2float(hq.y) * scale;

    const half2 k_cur = __ldg(&k2_cur_ptr[lane]);
    const half2 v_cur = __ldg(&v2_cur_ptr[lane]);

    const int64_t sh_off = (int64_t(slot) * nh + h) * int64_t(T_self_cap) * 64;
    half2 *kc2 = reinterpret_cast<half2 *>(k_cache_layer + sh_off);
    half2 *vc2 = reinterpret_cast<half2 *>(v_cache_layer + sh_off);
    kc2[pos * 32 + lane] = k_cur;
    vc2[pos * 32 + lane] = v_cur;

    float m_i = -1e38f;
    float l_i = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int t = 0; t <= pos; ++t) {
        const half2 hk = (t == pos) ? k_cur : kc2[t * 32 + lane];
        const float dot = warp_sum32(q0 * __half2float(hk.x) + q1 * __half2float(hk.y));
        const float m_new = fmaxf(m_i, dot);
        const float alpha = (m_i > -1e30f) ? __expf(m_i - m_new) : 0.0f;
        const float p = __expf(dot - m_new);
        l_i = l_i * alpha + p;
        const half2 hv = (t == pos) ? v_cur : vc2[t * 32 + lane];
        acc0 = acc0 * alpha + p * __half2float(hv.x);
        acc1 = acc1 * alpha + p * __half2float(hv.y);
        m_i = m_new;
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    float lo, hi;
    fwht64_to_planar32_warp(acc0 * inv_l, acc1 * inv_l, lo, hi);
    half *out_m = out_rot + int64_t(m) * D;
    out_m[h * 64 + lane] = __float2half(lo);
    out_m[h * 64 + 32 + lane] = __float2half(hi);
}

/** Batched Flash-Decoding Split-KV Cross-Attention Stage 1 (`grid = (nh, kCrossNSplits, B_act)`, `block = 32`). */
__global__ void batch_cross_attn_split_kernel(
    const half *__restrict__ q,               // [B_act, D]
    const half *__restrict__ k_cache_layer,   // [B_dec, nh, M_cap, 64]
    const half *__restrict__ v_cache_layer,   // [B_dec, nh, M_cap, 64]
    const float *__restrict__ bias_slots,     // [B_dec, M_cap]
    const int32_t *__restrict__ active_slots, // [B_act]
    const int32_t *__restrict__ mxa_slots,    // [B_dec]
    float *__restrict__ part_o,               // [B_act * nh * kCrossNSplits * 64]
    float *__restrict__ part_m,               // [B_act * nh * kCrossNSplits]
    float *__restrict__ part_l,               // [B_act * nh * kCrossNSplits]
    float scale,
    int nh,
    int M_cap
) {
    const int h = blockIdx.x;
    const int s = blockIdx.y;
    const int m = blockIdx.z;
    const int lane = threadIdx.x & 31;
    const int slot = __ldg(&active_slots[m]);
    const int M_xa = min(M_cap, max(0, __ldg(&mxa_slots[slot])));

    const int per_split = (M_xa + kCrossNSplits - 1) / kCrossNSplits;
    const int n_start = s * per_split;
    const int n_end = min(n_start + per_split, M_xa);

    const int D = nh * 64;
    const half2 hq = __ldg(&reinterpret_cast<const half2 *>(q + int64_t(m) * D + h * 64)[lane]);
    const float q0 = __half2float(hq.x) * scale;
    const float q1 = __half2float(hq.y) * scale;

    const int64_t ch_off = (int64_t(slot) * nh + h) * int64_t(M_cap) * 64;
    const half2 *kc2 = reinterpret_cast<const half2 *>(k_cache_layer + ch_off);
    const half2 *vc2 = reinterpret_cast<const half2 *>(v_cache_layer + ch_off);
    const float *bias_ptr = bias_slots + int64_t(slot) * M_cap;

    float m_i = -1e38f;
    float l_i = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int t = n_start; t < n_end; ++t) {
        const float bias_t = __ldg(&bias_ptr[t]);
        const half2 hk = __ldg(&kc2[int64_t(t) * 32 + lane]);
        const float score = warp_sum32(q0 * __half2float(hk.x) + q1 * __half2float(hk.y)) + bias_t;
        const float m_new = fmaxf(m_i, score);
        const float alpha = (m_i > -1e30f) ? __expf(m_i - m_new) : 0.0f;
        const float p = __expf(score - m_new);
        l_i = l_i * alpha + p;
        const half2 hv = __ldg(&vc2[int64_t(t) * 32 + lane]);
        acc0 = acc0 * alpha + p * __half2float(hv.x);
        acc1 = acc1 * alpha + p * __half2float(hv.y);
        m_i = m_new;
    }

    const int64_t po_slot = (int64_t(m) * nh + h) * kCrossNSplits + s;
    if (lane == 0) {
        part_m[po_slot] = m_i;
        part_l[po_slot] = l_i;
    }
    part_o[po_slot * 64 + lane * 2] = acc0;
    part_o[po_slot * 64 + lane * 2 + 1] = acc1;
}

/** Batched Flash-Decoding Split-KV Stage 2 (`grid = (nh, B_act)`, `block = 32`). */
__global__ void batch_cross_attn_reduce_fwht64_kernel(
    const float *__restrict__ part_o,
    const float *__restrict__ part_m,
    const float *__restrict__ part_l,
    half *__restrict__ out_rot, // [B_act, nh * 64]
    int nh
) {
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int64_t base = (int64_t(m) * nh + h) * kCrossNSplits;

    float m_s = (lane < kCrossNSplits) ? part_m[base + lane] : -1e38f;
    float m_max = warp_max32(m_s);

    float w_s = (lane < kCrossNSplits && isfinite(m_s) && m_s > -1e30f) ? __expf(m_s - m_max) : 0.0f;
    float l_s = (lane < kCrossNSplits) ? part_l[base + lane] * w_s : 0.0f;
    float l_tot = warp_sum32(l_s);

    float o0 = 0.0f, o1 = 0.0f;
    #pragma unroll
    for (int s = 0; s < kCrossNSplits; ++s) {
        const float ms = __shfl_sync(0xFFFFFFFFu, m_s, s);
        if (isfinite(ms) && ms > -1e30f) {
            const float ws = __expf(ms - m_max);
            o0 += ws * part_o[(base + s) * 64 + lane * 2];
            o1 += ws * part_o[(base + s) * 64 + lane * 2 + 1];
        }
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    float lo, hi;
    fwht64_to_planar32_warp(o0 * inv_l, o1 * inv_l, lo, hi);
    half *out_m = out_rot + int64_t(m) * (nh * 64);
    out_m[h * 64 + lane] = __float2half(lo);
    out_m[h * 64 + 32 + lane] = __float2half(hi);
}

// =================================================================================================
// On-GPU Whisper SOT Stats (no_speech_prob + auto language detection) & Greedy Logit Filter + Argmax
// Eliminates B * 51866 * 4B (~53 MiB/step) D2H logit transfers!
// =================================================================================================

/** Compute no_speech_prob and (optionally) detected language directly on GPU from SOT logits (`grid = B_act`, `block = 256`). */
__global__ void batch_sot_stats_kernel(
    const float *__restrict__ logits,       // [B_act, V]
    int B_act,
    int V,
    int no_speech_id,
    int detect_lang,
    const int32_t *__restrict__ lang_ids,   // [num_langs]
    int num_langs,
    float *__restrict__ out_no_speech_prob, // [B_act]
    int32_t *__restrict__ out_lang_idx,     // [B_act]
    float *__restrict__ out_lang_prob       // [B_act]
) {
    const int m = blockIdx.x;
    if (m >= B_act) return;
    const float *row = logits + int64_t(m) * V;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;

    __shared__ double sm_d[8];

    // 1. no_speech_prob over full vocab
    double lmax = -1e38;
    for (int i = tid; i < V; i += blockDim.x) {
        float v = __ldg(&row[i]);
        if (isfinite(v) && double(v) > lmax) lmax = double(v);
    }
    lmax = warp_max32_f64(lmax);
    if (lane == 0) sm_d[warp] = lmax;
    __syncthreads();
    if (tid == 0) {
        double g = -1e38;
        for (int i = 0; i < n_warps; ++i) if (sm_d[i] > g) g = sm_d[i];
        sm_d[0] = g;
    }
    __syncthreads();
    const double gmax = sm_d[0];
    __syncthreads(); // Avoid WAR hazard on sm_d[0] before Pass 2 writes sm_d[warp]

    double lsum = 0.0;
    for (int i = tid; i < V; i += blockDim.x) {
        float v = __ldg(&row[i]);
        if (isfinite(v)) lsum += exp(double(v) - gmax);
    }
    lsum = warp_sum32_f64(lsum);
    if (lane == 0) sm_d[warp] = lsum;
    __syncthreads();
    if (tid == 0) {
        double gs = 0.0;
        for (int i = 0; i < n_warps; ++i) gs += sm_d[i];
        double nsp = 0.0;
        if (no_speech_id >= 0 && no_speech_id < V && gs > 0.0) {
            float nsv = row[no_speech_id];
            if (isfinite(nsv)) nsp = exp(double(nsv) - gmax) / gs;
        }
        out_no_speech_prob[m] = float(nsp);

        if (detect_lang && lang_ids && num_langs > 0) {
            double best_v = -1e38;
            int best_i = 0;
            bool found = false;
            for (int i = 0; i < num_langs; ++i) {
                int lid = lang_ids[i];
                if (lid < 0 || lid >= V) continue;
                float lv = row[lid];
                if (isfinite(lv) && (!found || double(lv) > best_v)) {
                    best_v = double(lv);
                    best_i = i;
                    found = true;
                }
            }
            double l_sum = 0.0;
            if (found) {
                for (int i = 0; i < num_langs; ++i) {
                    int lid = lang_ids[i];
                    if (lid < 0 || lid >= V) continue;
                    float lv = row[lid];
                    if (isfinite(lv)) l_sum += exp(double(lv) - best_v);
                }
            }
            out_lang_idx[m] = best_i;
            out_lang_prob[m] = (isfinite(l_sum) && l_sum > 0.0) ? float(1.0 / l_sum) : 1.0f;
        } else {
            out_lang_idx[m] = -1;
            out_lang_prob[m] = 1.0f;
        }
    }
}

/**
 * Exact on-GPU Whisper greedy logit filtering + FP64 logsumexp + argmax (`grid = B_act`, `block = 256`).
 * Matches `cuckoo_whisper::apply_whisper_logit_filters` + `sample_whisper_token(temperature = 0.0)`
 * 1-for-1 while transferring only 12 bytes/clip (int32 tok + double logprob) to host.
 */
__global__ void batch_whisper_greedy_step_kernel(
    const float *__restrict__ logits,          // [B_act, V]
    const uint8_t *__restrict__ suppress_mask, // [V], 1 = suppressed
    const uint8_t *__restrict__ last_was_ts,   // [B_act]
    const uint8_t *__restrict__ penult_was_ts, // [B_act]
    const int32_t *__restrict__ last_seen_ts,  // [B_act]
    int B_act,
    int V,
    int step,
    int with_timestamps,
    int max_initial_ts_idx,
    int blank_space,
    int eot,
    int no_timestamps,
    int timestamp_begin,
    int32_t *__restrict__ out_tok,             // [B_act]
    double *__restrict__ out_logprob           // [B_act]
) {
    const int m = blockIdx.x;
    if (m >= B_act) return;
    const float *row = logits + int64_t(m) * V;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;

    const bool is_step0 = (step == 0);
    const int ts0 = min(timestamp_begin, V);
    const bool l_ts = (with_timestamps != 0) && (last_was_ts[m] != 0);
    const bool p_ts = (with_timestamps != 0) && (penult_was_ts[m] != 0);
    const int seen_ts = (with_timestamps != 0) ? last_seen_ts[m] : -1;
    const int end_forbid_ts = (seen_ts >= 0) ? min(V, seen_ts + (p_ts ? 1 : 0)) : -1;
    const int start_forbid_init = (max_initial_ts_idx >= 0) ? (timestamp_begin + max_initial_ts_idx + 1) : V;

    auto is_base_ok = [&](int i, float v) -> bool {
        if (!isfinite(v)) return false;
        if (__ldg(&suppress_mask[i]) != 0) return false;
        if (is_step0 && (i == blank_space || i == eot)) return false;
        return true;
    };

    __shared__ double sm_d[8];
    __shared__ double sm_d2[8];
    __shared__ int sm_i[8];
    __shared__ int sm_force_ts;

    if (with_timestamps) {
        // Pass 1a: max_all and max_txt over base-unmasked logits (exact match with common.hpp:709-722)
        double loc_max_all = -INFINITY;
        double loc_max_txt = -INFINITY;
        for (int i = tid; i < V; i += blockDim.x) {
            float v = __ldg(&row[i]);
            if (is_base_ok(i, v)) {
                double dv = double(v);
                if (dv > loc_max_all) loc_max_all = dv;
                if (i < ts0 && dv > loc_max_txt) loc_max_txt = dv;
            }
        }
        loc_max_all = warp_max32_f64(loc_max_all);
        loc_max_txt = warp_max32_f64(loc_max_txt);
        if (lane == 0) { sm_d[warp] = loc_max_all; sm_d2[warp] = loc_max_txt; }
        __syncthreads();
        if (tid == 0) {
            double ga = -INFINITY, gt = -INFINITY;
            for (int i = 0; i < n_warps; ++i) {
                if (sm_d[i] > ga) ga = sm_d[i];
                if (sm_d2[i] > gt) gt = sm_d2[i];
            }
            sm_d[0] = ga;
            sm_d2[0] = gt;
        }
        __syncthreads();
        const double max_all = sm_d[0];
        const double max_txt = sm_d2[0];
        __syncthreads(); // Avoid WAR hazard on sm_d[0]/sm_d2[0] before Pass 1b writes sm_d[warp]

        // Pass 1b: sum_all and sum_ts
        double loc_sum_all = 0.0, loc_sum_ts = 0.0;
        if (isfinite(max_all)) {
            for (int i = tid; i < V; i += blockDim.x) {
                float v = __ldg(&row[i]);
                if (is_base_ok(i, v)) {
                    double e = exp(double(v) - max_all);
                    loc_sum_all += e;
                    if (i >= ts0) loc_sum_ts += e;
                }
            }
        }
        loc_sum_all = warp_sum32_f64(loc_sum_all);
        loc_sum_ts = warp_sum32_f64(loc_sum_ts);
        if (lane == 0) { sm_d[warp] = loc_sum_all; sm_d2[warp] = loc_sum_ts; }
        __syncthreads();
        if (tid == 0) {
            double sa = 0.0, st = 0.0;
            for (int i = 0; i < n_warps; ++i) { sa += sm_d[i]; st += sm_d2[i]; }
            int fts = 0;
            if (isfinite(max_all) && sa > 0.0 && st > 0.0 && isfinite(max_txt)) {
                if (log(st) > (max_txt - max_all)) fts = 1;
            }
            sm_force_ts = fts;
        }
        __syncthreads();
    } else {
        if (tid == 0) sm_force_ts = 0;
        __syncthreads();
    }

    const bool force_ts = (sm_force_ts != 0);

    auto is_final_ok = [&](int i, float v) -> bool {
        if (!is_base_ok(i, v)) return false;
        if (!with_timestamps) return true;
        if (i == no_timestamps) return false;
        if (l_ts) {
            if (p_ts && i >= timestamp_begin) return false;
            if (!p_ts && i < eot) return false;
        }
        if (end_forbid_ts >= 0 && i >= timestamp_begin && i < end_forbid_ts) return false;
        if (is_step0) {
            if (i < ts0) return false;
            if (i >= start_forbid_init) return false;
        }
        if (force_ts && i < ts0) return false;
        return true;
    };

    // Pass 2: argmax + lmax over final unmasked finite logits (smallest-index tie-break)
    double best_v = -INFINITY;
    int best_i = -1;
    for (int i = tid; i < V; i += blockDim.x) {
        float v = __ldg(&row[i]);
        if (is_final_ok(i, v)) {
            double dv = double(v);
            if (best_i < 0 || dv > best_v || (dv == best_v && i < best_i)) {
                best_v = dv;
                best_i = i;
            }
        }
    }
    for (int off = 16; off >= 1; off >>= 1) {
        double ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        int oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (oi >= 0 && (best_i < 0 || ov > best_v || (ov == best_v && oi < best_i))) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) { sm_d[warp] = best_v; sm_i[warp] = best_i; }
    __syncthreads();
    if (tid == 0) {
        double gv = -INFINITY;
        int gi = -1;
        for (int i = 0; i < n_warps; ++i) {
            int oi = sm_i[i];
            double ov = sm_d[i];
            if (oi >= 0 && (gi < 0 || ov > gv || (ov == gv && oi < gi))) {
                gv = ov;
                gi = oi;
            }
        }
        sm_d[0] = gv;
        sm_i[0] = gi;
    }
    __syncthreads();

    const double gmax = sm_d[0];
    const int gbest = sm_i[0];
    __syncthreads(); // Avoid WAR hazard on sm_d[0] before Pass 3 writes sm_d[warp]
    if (gbest < 0 || !isfinite(gmax)) {
        if (tid == 0) {
            out_tok[m] = eot;
            out_logprob[m] = 0.0;
        }
        return;
    }

    // Pass 3: exact FP64 logsumexp over final unmasked logits
    double loc_lsum = 0.0;
    for (int i = tid; i < V; i += blockDim.x) {
        float v = __ldg(&row[i]);
        if (is_final_ok(i, v)) {
            loc_lsum += exp(double(v) - gmax);
        }
    }
    loc_lsum = warp_sum32_f64(loc_lsum);
    if (lane == 0) sm_d[warp] = loc_lsum;
    __syncthreads();
    if (tid == 0) {
        double gs = 0.0;
        for (int i = 0; i < n_warps; ++i) gs += sm_d[i];
        const double lse = gmax + log(fmax(1e-300, gs));
        out_tok[m] = gbest;
        out_logprob[m] = isfinite(lse) ? (gmax - lse) : 0.0;
    }
}

} // namespace cuckoo_cuda
