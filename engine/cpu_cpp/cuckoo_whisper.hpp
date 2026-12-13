/*
 * cuckoo_whisper.hpp - Standalone C++17 (AVX2 + ARM64 NEON) Whisper-Large-v3 SPH3V30 Engine
 * =================================================================================================
 * Zero-dependency pure C++17 runtime:
 *   - Streams unified `SPH3V30\0` v3 `.sph` files directly into packed SIMD weight buffers
 *   - Multi-threaded load-time block repack (`sph3_u4_fp16` -> `Q4_LUT16_G64` 34B, `sph3_i8_fp16` -> `Q8_0_G64` 66B with /127)
 *   - Block-64 FWHT orthonormal rotation (`1/8` butterfly) + `linear_forward_bias` (`AVX2` / `ARM64 NEON` / scalar)
 *   - Standalone 16kHz PCM16/F32 WAV reader + Hann STFT (N_FFT=400, HOP=160) -> 128-Mel via embedded `mel_filters_128`
 *   - Embedded Whisper `multilingual_tiktoken` decoder, automatic language detection (`-l auto`), 100 languages,
 *     smart >30s silence-valley chunking, silence condensation (`--no-pi0` disables), `transcribe` & `translate`
 */
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#ifndef _WIN32
#  include <fcntl.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

#include "cuckoo_format.hpp"
#include "cuckoo_simd.hpp"
#include "cuckoo_whisper_common.hpp"

namespace cuckoo_whisper {

using cuckoo::JVal;
using cuckoo::LinearBiasTarget;
using cuckoo::QuantTables;
using cuckoo::TensorDType;
using cuckoo::TensorView;
using cuckoo::ThreadPool;
using cuckoo::f32_to_fp16;
using cuckoo::fp16_to_f32;
using cuckoo::linear_forward_bias;
using cuckoo::linear_multi_q_forward_bias;
using cuckoo::dequant_row;

// Register-resident SIMD FWHT-64 butterfly (bit-exact to scalar 6-stage butterfly + 1/8 scale)
inline void fwht64_vec(float *x) {
#if defined(CUCKOO_SIMD_AVX2)
    __m256 v[8];
    for (int i = 0; i < 8; ++i) v[i] = _mm256_loadu_ps(x + i * 8);
    const __m256 s1 = _mm256_setr_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
    const __m256 s2 = _mm256_setr_ps(0.0f, 0.0f, -0.0f, -0.0f, 0.0f, 0.0f, -0.0f, -0.0f);
    const __m256 s4 = _mm256_setr_ps(0.0f, 0.0f, 0.0f, 0.0f, -0.0f, -0.0f, -0.0f, -0.0f);
    for (int i = 0; i < 8; ++i) {
        __m256 r = v[i];
        r = _mm256_add_ps(_mm256_moveldup_ps(r), _mm256_xor_ps(_mm256_movehdup_ps(r), s1));
        r = _mm256_add_ps(_mm256_permute_ps(r, 0x44), _mm256_xor_ps(_mm256_permute_ps(r, 0xEE), s2));
        r = _mm256_add_ps(_mm256_permute2f128_ps(r, r, 0x00), _mm256_xor_ps(_mm256_permute2f128_ps(r, r, 0x11), s4));
        v[i] = r;
    }
    for (int i = 0; i < 8; i += 2) {
        __m256 a = v[i], b = v[i + 1];
        v[i] = _mm256_add_ps(a, b); v[i + 1] = _mm256_sub_ps(a, b);
    }
    for (int i = 0; i < 8; i += 4) {
        for (int j = 0; j < 2; ++j) {
            __m256 a = v[i + j], b = v[i + j + 2];
            v[i + j] = _mm256_add_ps(a, b); v[i + j + 2] = _mm256_sub_ps(a, b);
        }
    }
    const __m256 scale = _mm256_set1_ps(0.125f);
    for (int j = 0; j < 4; ++j) {
        __m256 a = v[j], b = v[j + 4];
        _mm256_storeu_ps(x + j * 8,       _mm256_mul_ps(_mm256_add_ps(a, b), scale));
        _mm256_storeu_ps(x + (j + 4) * 8, _mm256_mul_ps(_mm256_sub_ps(a, b), scale));
    }
#elif defined(CUCKOO_SIMD_NEON)
    float32x4_t v[16];
    for (int i = 0; i < 16; ++i) v[i] = vld1q_f32(x + i * 4);
    for (int k = 0; k < 8; ++k) {
        float32x4_t ev = vuzp1q_f32(v[2 * k], v[2 * k + 1]);
        float32x4_t od = vuzp2q_f32(v[2 * k], v[2 * k + 1]);
        float32x4_t s1 = vaddq_f32(ev, od);
        float32x4_t d1 = vsubq_f32(ev, od);
        float32x4_t p0 = vzip1q_f32(s1, d1);
        float32x4_t p1 = vzip2q_f32(s1, d1);
        float32x4_t lo = vcombine_f32(vget_low_f32(p0), vget_low_f32(p1));
        float32x4_t hi = vcombine_f32(vget_high_f32(p0), vget_high_f32(p1));
        float32x4_t s2 = vaddq_f32(lo, hi);
        float32x4_t d2 = vsubq_f32(lo, hi);
        v[2 * k]     = vcombine_f32(vget_low_f32(s2),  vget_low_f32(d2));
        v[2 * k + 1] = vcombine_f32(vget_high_f32(s2), vget_high_f32(d2));
    }
    for (int i = 0; i < 16; i += 2) {
        float32x4_t a = v[i], b = v[i + 1];
        v[i] = vaddq_f32(a, b); v[i + 1] = vsubq_f32(a, b);
    }
    for (int i = 0; i < 16; i += 4) {
        for (int j = 0; j < 2; ++j) {
            float32x4_t a = v[i + j], b = v[i + j + 2];
            v[i + j] = vaddq_f32(a, b); v[i + j + 2] = vsubq_f32(a, b);
        }
    }
    for (int i = 0; i < 16; i += 8) {
        for (int j = 0; j < 4; ++j) {
            float32x4_t a = v[i + j], b = v[i + j + 4];
            v[i + j] = vaddq_f32(a, b); v[i + j + 4] = vsubq_f32(a, b);
        }
    }
    float32x4_t scale = vdupq_n_f32(0.125f);
    for (int j = 0; j < 8; ++j) {
        float32x4_t a = v[j], b = v[j + 8];
        vst1q_f32(x + j * 4,       vmulq_f32(vaddq_f32(a, b), scale));
        vst1q_f32(x + (j + 8) * 4, vmulq_f32(vsubq_f32(a, b), scale));
    }
#else
    for (int len = 1; len < 64; len <<= 1) {
        for (int i = 0; i < 64; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float a = x[i + j];
                float b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 64; ++i) x[i] *= 0.125f;
#endif
}

inline void fwht64_rows(const float *src, float *dst, int M, int C, ThreadPool &pool) {
    const int nb = C / 64;
    if (M <= 4 || pool.num_threads() <= 1) {
        std::memcpy(dst, src, sizeof(float) * size_t(M) * size_t(C));
        for (int b = 0; b < M * nb; ++b) fwht64_vec(dst + size_t(b) * 64);
        return;
    }
    pool.parallel_for(M, [&](int m0, int m1, int) {
        for (int m = m0; m < m1; ++m) {
            float *row = dst + size_t(m) * size_t(C);
            std::memcpy(row, src + size_t(m) * size_t(C), sizeof(float) * size_t(C));
            for (int b = 0; b < nb; ++b) fwht64_vec(row + size_t(b) * 64);
        }
    });
}

inline void layernorm_row_simd(const float *xm, const float *w, const float *b, float *ym, int C, float eps) {
#if defined(CUCKOO_SIMD_AVX2)
    int c = 0;
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    for (; c + 16 <= C; c += 16) {
        s0 = _mm256_add_ps(s0, _mm256_loadu_ps(xm + c + 0));
        s1 = _mm256_add_ps(s1, _mm256_loadu_ps(xm + c + 8));
    }
    float sum = cuckoo::hsum256_ps(_mm256_add_ps(s0, s1));
    for (; c < C; ++c) sum += xm[c];
    float mu = sum / float(C);
    __m256 vmu = _mm256_set1_ps(mu);
    __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
    c = 0;
    for (; c + 16 <= C; c += 16) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(xm + c + 0), vmu);
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(xm + c + 8), vmu);
        v0 = _mm256_fmadd_ps(d0, d0, v0);
        v1 = _mm256_fmadd_ps(d1, d1, v1);
    }
    float var = cuckoo::hsum256_ps(_mm256_add_ps(v0, v1));
    for (; c < C; ++c) { float d = xm[c] - mu; var += d * d; }
    float inv = 1.0f / std::sqrt(var / float(C) + eps);
    __m256 vinv = _mm256_set1_ps(inv);
    c = 0;
    for (; c + 8 <= C; c += 8) {
        __m256 nrm = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(xm + c), vmu), vinv);
        _mm256_storeu_ps(ym + c, _mm256_fmadd_ps(nrm, _mm256_loadu_ps(w + c), _mm256_loadu_ps(b + c)));
    }
    for (; c < C; ++c) ym[c] = (xm[c] - mu) * inv * w[c] + b[c];
#elif defined(CUCKOO_SIMD_NEON)
    int c = 0;
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    for (; c + 16 <= C; c += 16) {
        s0 = vaddq_f32(s0, vld1q_f32(xm + c +  0));
        s1 = vaddq_f32(s1, vld1q_f32(xm + c +  4));
        s2 = vaddq_f32(s2, vld1q_f32(xm + c +  8));
        s3 = vaddq_f32(s3, vld1q_f32(xm + c + 12));
    }
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; c < C; ++c) sum += xm[c];
    float mu = sum / float(C);
    float32x4_t vmu = vdupq_n_f32(mu);
    float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
    float32x4_t v2 = vdupq_n_f32(0.0f), v3 = vdupq_n_f32(0.0f);
    c = 0;
    for (; c + 16 <= C; c += 16) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(xm + c +  0), vmu);
        float32x4_t d1 = vsubq_f32(vld1q_f32(xm + c +  4), vmu);
        float32x4_t d2 = vsubq_f32(vld1q_f32(xm + c +  8), vmu);
        float32x4_t d3 = vsubq_f32(vld1q_f32(xm + c + 12), vmu);
        v0 = vfmaq_f32(v0, d0, d0);
        v1 = vfmaq_f32(v1, d1, d1);
        v2 = vfmaq_f32(v2, d2, d2);
        v3 = vfmaq_f32(v3, d3, d3);
    }
    float var = vaddvq_f32(vaddq_f32(vaddq_f32(v0, v1), vaddq_f32(v2, v3)));
    for (; c < C; ++c) { float d = xm[c] - mu; var += d * d; }
    float inv = 1.0f / std::sqrt(var / float(C) + eps);
    float32x4_t vinv = vdupq_n_f32(inv);
    c = 0;
    for (; c + 8 <= C; c += 8) {
        float32x4_t n0 = vmulq_f32(vsubq_f32(vld1q_f32(xm + c + 0), vmu), vinv);
        float32x4_t n1 = vmulq_f32(vsubq_f32(vld1q_f32(xm + c + 4), vmu), vinv);
        vst1q_f32(ym + c + 0, vfmaq_f32(vld1q_f32(b + c + 0), n0, vld1q_f32(w + c + 0)));
        vst1q_f32(ym + c + 4, vfmaq_f32(vld1q_f32(b + c + 4), n1, vld1q_f32(w + c + 4)));
    }
    for (; c < C; ++c) ym[c] = (xm[c] - mu) * inv * w[c] + b[c];
#else
    double mean = 0.0;
    for (int i = 0; i < C; ++i) mean += xm[i];
    float mu = float(mean / double(C));
    double var = 0.0;
    for (int i = 0; i < C; ++i) { double d = double(xm[i]) - double(mu); var += d * d; }
    float inv = 1.0f / std::sqrt(float(var / double(C)) + eps);
    for (int i = 0; i < C; ++i) ym[i] = (xm[i] - mu) * inv * w[i] + b[i];
#endif
}

inline void layernorm_f32(const float *x, const float *w, const float *b, float *y, int M, int C, float eps = 1e-5f, ThreadPool *pool = nullptr) {
    if (pool && M >= 8 && pool->num_threads() > 1) {
        pool->parallel_for(M, [&](int m0, int m1, int) {
            for (int m = m0; m < m1; ++m) {
                layernorm_row_simd(x + size_t(m) * size_t(C), w, b, y + size_t(m) * size_t(C), C, eps);
            }
        });
    } else {
        for (int m = 0; m < M; ++m) {
            layernorm_row_simd(x + size_t(m) * size_t(C), w, b, y + size_t(m) * size_t(C), C, eps);
        }
    }
}

// Fast exact-erf SIMD GELU (Abramowitz & Stegun 7.1.26, max err < 1.5e-7 vs std::erff!)
inline void gelu_inplace_range(float *x, size_t n) {
    constexpr float INV_SQRT2 = 0.7071067811865475244f;
    size_t i = 0;
#if defined(CUCKOO_SIMD_AVX2)
    const __m256 v_inv_s2 = _mm256_set1_ps(INV_SQRT2);
    const __m256 v_abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 v_sgn_mask = _mm256_castsi256_ps(_mm256_set1_epi32(int(0x80000000u)));
    const __m256 v_p   = _mm256_set1_ps(0.3275911f);
    const __m256 v_a1  = _mm256_set1_ps(0.254829592f);
    const __m256 v_a2  = _mm256_set1_ps(-0.284496736f);
    const __m256 v_a3  = _mm256_set1_ps(1.421413741f);
    const __m256 v_a4  = _mm256_set1_ps(-1.453152027f);
    const __m256 v_a5  = _mm256_set1_ps(1.061405429f);
    const __m256 v_one = _mm256_set1_ps(1.0f);
    const __m256 v_half = _mm256_set1_ps(0.5f);
    const __m256 v_nhalf = _mm256_set1_ps(-0.5f);
    for (; i + 8 <= n; i += 8) {
        __m256 xv = _mm256_loadu_ps(x + i);
        __m256 ax = _mm256_and_ps(xv, v_abs_mask);
        __m256 sgn = _mm256_and_ps(xv, v_sgn_mask);
        __m256 z = _mm256_mul_ps(ax, v_inv_s2);
        __m256 t = _mm256_div_ps(v_one, _mm256_fmadd_ps(v_p, z, v_one));
        __m256 poly = _mm256_fmadd_ps(t, v_a5, v_a4);
        poly = _mm256_fmadd_ps(poly, t, v_a3);
        poly = _mm256_fmadd_ps(poly, t, v_a2);
        poly = _mm256_fmadd_ps(poly, t, v_a1);
        poly = _mm256_mul_ps(poly, t);
        __m256 ex = cuckoo::simd_exp256_f32(_mm256_mul_ps(v_nhalf, _mm256_mul_ps(xv, xv)));
        __m256 erf_abs = _mm256_fnmadd_ps(poly, ex, v_one);
        __m256 erf_x = _mm256_or_ps(erf_abs, sgn);
        _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_mul_ps(v_half, xv), _mm256_add_ps(v_one, erf_x)));
    }
#elif defined(CUCKOO_SIMD_NEON)
    const float32x4_t v_inv_s2 = vdupq_n_f32(INV_SQRT2);
    const uint32x4_t v_sgn_mask = vdupq_n_u32(0x80000000u);
    const float32x4_t v_p   = vdupq_n_f32(0.3275911f);
    const float32x4_t v_a1  = vdupq_n_f32(0.254829592f);
    const float32x4_t v_a2  = vdupq_n_f32(-0.284496736f);
    const float32x4_t v_a3  = vdupq_n_f32(1.421413741f);
    const float32x4_t v_a4  = vdupq_n_f32(-1.453152027f);
    const float32x4_t v_a5  = vdupq_n_f32(1.061405429f);
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_half = vdupq_n_f32(0.5f);
    const float32x4_t v_nhalf = vdupq_n_f32(-0.5f);
    for (; i + 4 <= n; i += 4) {
        float32x4_t xv = vld1q_f32(x + i);
        float32x4_t ax = vabsq_f32(xv);
        uint32x4_t sgn = vandq_u32(vreinterpretq_u32_f32(xv), v_sgn_mask);
        float32x4_t z = vmulq_f32(ax, v_inv_s2);
        float32x4_t t = vdivq_f32(v_one, vfmaq_f32(v_one, v_p, z));
        float32x4_t poly = vfmaq_f32(v_a4, t, v_a5);
        poly = vfmaq_f32(v_a3, poly, t);
        poly = vfmaq_f32(v_a2, poly, t);
        poly = vfmaq_f32(v_a1, poly, t);
        poly = vmulq_f32(poly, t);
        float32x4_t ex = cuckoo::simd_exp128_f32(vmulq_f32(v_nhalf, vmulq_f32(xv, xv)));
        float32x4_t erf_abs = vfmsq_f32(v_one, poly, ex);
        float32x4_t erf_x = vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(erf_abs), sgn));
        vst1q_f32(x + i, vmulq_f32(vmulq_f32(v_half, xv), vaddq_f32(v_one, erf_x)));
    }
#endif
    for (; i < n; ++i) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + std::erff(v * INV_SQRT2));
    }
}

inline void gelu_inplace(float *x, size_t n, ThreadPool *pool = nullptr) {
    if (pool && n >= 16384 && pool->num_threads() > 1) {
        int chunks = int((n + 4095) / 4096);
        pool->parallel_for(chunks, [&](int c0, int c1, int) {
            size_t s0 = size_t(c0) * 4096;
            size_t s1 = std::min(n, size_t(c1) * 4096);
            if (s0 < s1) gelu_inplace_range(x + s0, s1 - s0);
        });
    } else {
        gelu_inplace_range(x, n);
    }
}

inline void vec_add_inplace_par(float *dst, const float *src, size_t n, ThreadPool *pool = nullptr) {
    if (pool && n >= 32768 && pool->num_threads() > 1) {
        int chunks = int((n + 4095) / 4096);
        pool->parallel_for(chunks, [&](int c0, int c1, int) {
            size_t s0 = size_t(c0) * 4096;
            size_t s1 = std::min(n, size_t(c1) * 4096);
            if (s0 < s1) cuckoo::simd_vec_add_inplace(dst + s0, src + s0, int(s1 - s0));
        });
    } else {
        cuckoo::simd_vec_add_inplace(dst, src, int(n));
    }
}

inline float add_bias_and_max_simd(float *s, const float *bias, int n) {
    int t = 0;
    float max_s = -1e30f;
#if defined(CUCKOO_SIMD_AVX2)
    __m256 vmax = _mm256_set1_ps(-1e30f);
    if (bias) {
        for (; t + 8 <= n; t += 8) {
            __m256 v = _mm256_add_ps(_mm256_loadu_ps(s + t), _mm256_loadu_ps(bias + t));
            _mm256_storeu_ps(s + t, v);
            vmax = _mm256_max_ps(vmax, v);
        }
    } else {
        for (; t + 8 <= n; t += 8) vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(s + t));
    }
    __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_movehdup_ps(m128));
    max_s = _mm_cvtss_f32(m128);
#elif defined(CUCKOO_SIMD_NEON)
    float32x4_t vmax0 = vdupq_n_f32(-1e30f), vmax1 = vdupq_n_f32(-1e30f);
    if (bias) {
        for (; t + 8 <= n; t += 8) {
            float32x4_t v0 = vaddq_f32(vld1q_f32(s + t + 0), vld1q_f32(bias + t + 0));
            float32x4_t v1 = vaddq_f32(vld1q_f32(s + t + 4), vld1q_f32(bias + t + 4));
            vst1q_f32(s + t + 0, v0);
            vst1q_f32(s + t + 4, v1);
            vmax0 = vmaxq_f32(vmax0, v0);
            vmax1 = vmaxq_f32(vmax1, v1);
        }
    } else {
        for (; t + 8 <= n; t += 8) {
            vmax0 = vmaxq_f32(vmax0, vld1q_f32(s + t + 0));
            vmax1 = vmaxq_f32(vmax1, vld1q_f32(s + t + 4));
        }
    }
    max_s = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
#endif
    for (; t < n; ++t) {
        float v = bias ? (s[t] + bias[t]) : s[t];
        if (bias) s[t] = v;
        if (v > max_s) max_s = v;
    }
    return max_s;
}

inline void softmax_inplace_simd(float *scores, int n, float max_s) {
    int t = 0;
    float sum_e = 0.0f;
#if defined(CUCKOO_SIMD_AVX2)
    __m256 vmax = _mm256_set1_ps(max_s);
    __m256 vsum = _mm256_setzero_ps();
    for (; t + 8 <= n; t += 8) {
        __m256 e = cuckoo::simd_exp256_f32(_mm256_sub_ps(_mm256_loadu_ps(scores + t), vmax));
        _mm256_storeu_ps(scores + t, e);
        vsum = _mm256_add_ps(vsum, e);
    }
    sum_e = cuckoo::hsum256_ps(vsum);
#elif defined(CUCKOO_SIMD_NEON)
    float32x4_t vmax = vdupq_n_f32(max_s);
    float32x4_t vsum = vdupq_n_f32(0.0f);
    for (; t + 4 <= n; t += 4) {
        float32x4_t e = cuckoo::simd_exp128_f32(vsubq_f32(vld1q_f32(scores + t), vmax));
        vst1q_f32(scores + t, e);
        vsum = vaddq_f32(vsum, e);
    }
    sum_e = vaddvq_f32(vsum);
#endif
    for (; t < n; ++t) {
        float e = cuckoo::fast_exp_scalar_f32(scores[t] - max_s);
        scores[t] = e;
        sum_e += e;
    }
    float inv_sum = (std::isfinite(sum_e) && sum_e > 1e-12f) ? (1.0f / sum_e) : 0.0f;
    t = 0;
#if defined(CUCKOO_SIMD_AVX2)
    __m256 vinv = _mm256_set1_ps(inv_sum);
    for (; t + 8 <= n; t += 8) _mm256_storeu_ps(scores + t, _mm256_mul_ps(_mm256_loadu_ps(scores + t), vinv));
#elif defined(CUCKOO_SIMD_NEON)
    float32x4_t vinv = vdupq_n_f32(inv_sum);
    for (; t + 4 <= n; t += 4) vst1q_f32(scores + t, vmulq_f32(vld1q_f32(scores + t), vinv));
#endif
    for (; t < n; ++t) scores[t] *= inv_sum;
}

struct RawBuffer {
    std::string name;
    std::string fmt;
    std::vector<int> shape;
    const uint8_t *ptr = nullptr;
    size_t nbytes = 0;
};

struct LinearQ {
    TensorView w;
    const float *bias = nullptr; // optional FP32 bias [R]
};

struct EncBlock {
    const float *attn_ln_w = nullptr, *attn_ln_b = nullptr;
    LinearQ q, k, v, o;
    const float *mlp_ln_w = nullptr, *mlp_ln_b = nullptr;
    LinearQ mlp1, mlp2;
};

struct DecBlock {
    const float *attn_ln_w = nullptr, *attn_ln_b = nullptr;
    LinearQ q, k, v, o;
    const float *ca_ln_w = nullptr, *ca_ln_b = nullptr;
    LinearQ ca_q, ca_k, ca_v, ca_o;
    const float *mlp_ln_w = nullptr, *mlp_ln_b = nullptr;
    LinearQ mlp1, mlp2;
};

class WhisperCPUModel {
public:
    WhisperArch arch;
    QuantTables qt;
    WhisperTiktoken tokenizer;
    std::unique_ptr<ThreadPool> pool;

    std::unordered_map<std::string, TensorView> q_tensors;
    std::deque<std::vector<uint8_t>> raw_arena;
    std::vector<std::vector<uint8_t>> packed_arena;
    std::deque<std::vector<float>> f32_arena;

    // Preconverted FP32 conv weights [out_ch, k, in_ch] & stems
    std::vector<float> conv1_w, conv2_w, enc_pos_f32, dec_pos_f32;
    const float *conv1_b = nullptr, *conv2_b = nullptr;
    const float *enc_ln_post_w = nullptr, *enc_ln_post_b = nullptr;
    const float *dec_ln_w = nullptr, *dec_ln_b = nullptr;
    const float *pi0_tail_imp = nullptr;
    const float *mel_filters_128 = nullptr;

    LinearQ tok_emb;
    std::vector<EncBlock> enc_blocks;
    std::vector<DecBlock> dec_blocks;

    bool load(const std::string &sph_path, int n_threads, std::string &err) {
        Sph3ContainerReader reader;
        if (!reader.open_and_parse(sph_path, err)) return false;
        arch = reader.arch;
        if (arch.n_audio_layer <= 0 || arch.n_audio_layer > 256 ||
            arch.n_text_layer <= 0 || arch.n_text_layer > 256 ||
            arch.n_audio_state <= 0 || arch.n_audio_head <= 0 || arch.n_text_head <= 0 ||
            arch.n_text_state != arch.n_audio_state || arch.n_text_head != arch.n_audio_head ||
            (arch.n_audio_state % 64) != 0 || (arch.n_audio_state / arch.n_audio_head) != 64 ||
            arch.n_audio_ctx < 256 || arch.n_audio_ctx > 16384 ||
            arch.n_text_ctx < 8 || arch.n_text_ctx > 4096 ||
            arch.n_vocab <= 50365 || arch.n_vocab > (1 << 20) || arch.n_mels != 128) {
            err = "Invalid or unsupported Whisper architecture metadata in .sph header";
            return false;
        }
        qt.init(reader.lut16);
        pool = std::make_unique<ThreadPool>(std::max(1, n_threads));

        struct PendingQ {
            std::string name;
            bool is_i8;
            int R, C;
            size_t off_w, len_w, off_sc, len_sc, arena_idx;
        };
        std::vector<PendingQ> pqs;
        std::unordered_map<std::string, RawBuffer> raw_map;
        raw_arena.clear();
        q_tensors.clear();
        packed_arena.clear();
        f32_arena.clear();

        pqs.reserve(reader.quants.size());
        for (const Sph3QuantEntry &qe : reader.quants) {
            int nb = qe.C / 64;
            size_t blk_b = qe.is_i8 ? 66ULL : 34ULL;
            packed_arena.emplace_back(size_t(qe.R) * size_t(nb) * blk_b);
            pqs.push_back({qe.name, qe.is_i8, qe.R, qe.C, qe.off_w, qe.len_w, qe.off_sc, qe.len_sc, packed_arena.size() - 1});
        }
        for (const auto &kv : reader.raws) {
            const Sph3RawEntry &re = kv.second;
            RawBuffer rb;
            rb.name = re.name;
            rb.fmt = re.fmt;
            rb.shape = re.shape;
            rb.nbytes = re.nbytes;
            raw_arena.emplace_back(rb.nbytes);
            if (rb.nbytes > 0 && !reader.pread_exact(reader.data_base + re.offset, raw_arena.back().data(), rb.nbytes)) {
                err = "Read error on " + re.name;
                return false;
            }
            rb.ptr = raw_arena.back().data();
            raw_map[re.name] = rb;
        }

        // Stream and repack quantized matrices directly from file (zero 1.43 GiB mmap double-buffer!)
        std::atomic<bool> io_ok{true};
        pool->parallel_for(int(pqs.size()), [&](int p0, int p1, int) {
            std::vector<uint8_t> w_buf, sc_buf;
            for (int pi = p0; pi < p1; ++pi) {
                const PendingQ &pq = pqs[size_t(pi)];
                w_buf.resize(pq.len_w);
                sc_buf.resize(pq.len_sc);
                if (!reader.pread_exact(reader.data_base + pq.off_w, w_buf.data(), pq.len_w) ||
                    !reader.pread_exact(reader.data_base + pq.off_sc, sc_buf.data(), pq.len_sc)) {
                    io_ok.store(false, std::memory_order_relaxed);
                    return;
                }
                int nb = pq.C / 64;
                const uint8_t *w_src = w_buf.data();
                const uint8_t *sc_bytes = sc_buf.data();
                uint8_t *dst = packed_arena[pq.arena_idx].data();
                if (pq.is_i8) {
                    for (int r = 0; r < pq.R; ++r) {
                        const uint8_t *wr = w_src + size_t(r) * size_t(pq.C);
                        const uint8_t *sr = sc_bytes + size_t(r) * size_t(nb) * 2ULL;
                        uint8_t *dr = dst + size_t(r) * size_t(nb) * 66ULL;
                        for (int b = 0; b < nb; ++b) {
                            std::memcpy(dr + size_t(b) * 66ULL, wr + size_t(b) * 64ULL, 64);
                            uint16_t raw_sc = 0;
                            std::memcpy(&raw_sc, sr + size_t(b) * 2ULL, 2);
                            uint16_t s16 = f32_to_fp16(fp16_to_f32(raw_sc) * (1.0f / 127.0f));
                            std::memcpy(dr + size_t(b) * 66ULL + 64, &s16, 2);
                        }
                    }
                } else {
                    for (int r = 0; r < pq.R; ++r) {
                        const uint8_t *wr = w_src + size_t(r) * size_t(pq.C / 2);
                        const uint8_t *sr = sc_bytes + size_t(r) * size_t(nb) * 2ULL;
                        uint8_t *dr = dst + size_t(r) * size_t(nb) * 34ULL;
                        for (int b = 0; b < nb; ++b) {
                            std::memcpy(dr + size_t(b) * 34ULL, wr + size_t(b) * 32ULL, 32);
                            std::memcpy(dr + size_t(b) * 34ULL + 32, sr + size_t(b) * 2ULL, 2);
                        }
                    }
                }
                if (pq.len_w > (16ULL << 20)) {
                    std::vector<uint8_t>().swap(w_buf);
                    std::vector<uint8_t>().swap(sc_buf);
                }
            }
        });
        reader.close();
        if (!io_ok.load()) { err = "Failed reading quantized payload from " + sph_path; return false; }

        for (const PendingQ &pq : pqs) {
            TensorView tv;
            tv.name = pq.name;
            tv.dtype = pq.is_i8 ? TensorDType::Q8_0_G64 : TensorDType::Q4_LUT16_G64;
            tv.rows = pq.R;
            tv.cols = pq.C;
            tv.ptr = packed_arena[pq.arena_idx].data();
            tv.nbytes = packed_arena[pq.arena_idx].size();
            q_tensors[pq.name] = tv;
        }

        bool missing_ok = true;
        const int D_arch = arch.n_audio_state;
        const int FFN_arch = 4 * D_arch;
        auto get_f32 = [&](const std::string &nm, bool required = false, size_t min_elems = 0) -> const float * {
            auto it = raw_map.find(nm);
            if (it == raw_map.end()) {
                if (required && missing_ok) { missing_ok = false; err = "Missing required tensor: " + nm; }
                return nullptr;
            }
            if (it->second.nbytes < min_elems * sizeof(float)) {
                if (missing_ok) { missing_ok = false; err = "Truncated raw tensor: " + nm; }
                return nullptr;
            }
            size_t nf = it->second.nbytes / sizeof(float);
            f32_arena.emplace_back(nf);
            if (nf > 0) std::memcpy(f32_arena.back().data(), it->second.ptr, nf * sizeof(float));
            return f32_arena.back().data();
        };
        auto conv_f16_vec = [&](const std::string &nm, std::vector<float> &out, size_t min_elems = 0) -> bool {
            auto it = raw_map.find(nm);
            if (it == raw_map.end()) {
                if (missing_ok) { missing_ok = false; err = "Missing required tensor: " + nm; }
                return false;
            }
            const RawBuffer &rb = it->second;
            size_t n = rb.nbytes / 2;
            if (n < min_elems) {
                if (missing_ok) { missing_ok = false; err = "Truncated FP16 tensor: " + nm; }
                return false;
            }
            out.resize(n);
            for (size_t i = 0; i < n; ++i) {
                uint16_t h16 = 0;
                std::memcpy(&h16, rb.ptr + i * 2ULL, 2);
                out[i] = fp16_to_f32(h16);
            }
            return true;
        };
        auto get_lq = [&](const std::string &wname, int exp_r = 0, int exp_c = 0) -> LinearQ {
            LinearQ lq;
            auto it = q_tensors.find(wname);
            if (it == q_tensors.end()) {
                if (missing_ok) { missing_ok = false; err = "Missing quantized tensor: " + wname; }
                return lq;
            }
            lq.w = it->second;
            if ((exp_r > 0 && lq.w.rows != exp_r) || (exp_c > 0 && lq.w.cols != exp_c)) {
                if (missing_ok) { missing_ok = false; err = "Shape mismatch for quantized tensor: " + wname; }
                return lq;
            }
            if (wname.size() > 7 && wname.substr(wname.size() - 7) == ".weight") {
                lq.bias = get_f32(wname.substr(0, wname.size() - 7) + ".bias", false, size_t(lq.w.rows));
            }
            return lq;
        };

        auto load_conv_f16 = [&](const std::string &nm, std::vector<float> &out, int C_out, int C_in) -> bool {
            auto it = raw_map.find(nm);
            if (it == raw_map.end()) {
                if (missing_ok) { missing_ok = false; err = "Missing required tensor: " + nm; }
                return false;
            }
            const RawBuffer &rb = it->second;
            const size_t expected_elems = size_t(C_out) * 3ULL * size_t(C_in);
            if (rb.nbytes != expected_elems * 2ULL) {
                if (missing_ok) { missing_ok = false; err = "Unexpected conv weight size for " + nm; }
                return false;
            }
            out.resize(expected_elems);
            auto rd_f16 = [&](size_t idx) -> float {
                uint16_t h16 = 0;
                std::memcpy(&h16, rb.ptr + idx * 2ULL, 2);
                return fp16_to_f32(h16);
            };
            if (rb.shape.size() == 3 && rb.shape[2] == 3 && rb.shape[1] == C_in) {
                for (int co = 0; co < C_out; ++co) {
                    for (int k = 0; k < 3; ++k) {
                        for (int ci = 0; ci < C_in; ++ci) {
                            out[(size_t(co) * 3ULL + size_t(k)) * size_t(C_in) + size_t(ci)] =
                                rd_f16((size_t(co) * size_t(C_in) + size_t(ci)) * 3ULL + size_t(k));
                        }
                    }
                }
            } else {
                for (size_t i = 0; i < expected_elems; ++i) out[i] = rd_f16(i);
            }
            return true;
        };

        load_conv_f16("encoder.conv1.weight", conv1_w, arch.n_audio_state, arch.n_mels);
        conv1_b = get_f32("encoder.conv1.bias", true, size_t(D_arch));
        load_conv_f16("encoder.conv2.weight", conv2_w, arch.n_audio_state, arch.n_audio_state);
        conv2_b = get_f32("encoder.conv2.bias", true, size_t(D_arch));
        conv_f16_vec("encoder.positional_embedding", enc_pos_f32, size_t(arch.n_audio_ctx) * size_t(D_arch));
        enc_ln_post_w = get_f32("encoder.ln_post.weight", true, size_t(D_arch));
        enc_ln_post_b = get_f32("encoder.ln_post.bias", true, size_t(D_arch));

        tok_emb = get_lq("decoder.token_embedding.weight", arch.n_vocab, D_arch);
        tok_emb.bias = nullptr;
        conv_f16_vec("decoder.positional_embedding", dec_pos_f32, size_t(arch.n_text_ctx) * size_t(D_arch));
        dec_ln_w = get_f32("decoder.ln.weight", true, size_t(D_arch));
        dec_ln_b = get_f32("decoder.ln.bias", true, size_t(D_arch));

        pi0_tail_imp = get_f32("pi0_tail_importance", true, size_t(arch.n_audio_ctx));
        mel_filters_128 = get_f32("mel_filters_128", true, 128ULL * 201ULL);
        auto it_tb = raw_map.find("multilingual_tiktoken");
        if (it_tb == raw_map.end() || it_tb->second.nbytes == 0) {
            if (missing_ok) { missing_ok = false; err = "Missing required asset: multilingual_tiktoken"; }
        } else {
            tokenizer.init_from_bytes(it_tb->second.ptr, it_tb->second.nbytes, arch.num_languages);
        }

        enc_blocks.resize(size_t(arch.n_audio_layer));
        for (int i = 0; i < arch.n_audio_layer; ++i) {
            std::string p = "encoder.blocks." + std::to_string(i);
            EncBlock &b = enc_blocks[size_t(i)];
            b.attn_ln_w = get_f32(p + ".attn_ln.weight", true, size_t(D_arch));
            b.attn_ln_b = get_f32(p + ".attn_ln.bias", true, size_t(D_arch));
            b.q = get_lq(p + ".attn.query.weight", D_arch, D_arch);
            b.k = get_lq(p + ".attn.key.weight", D_arch, D_arch);
            b.v = get_lq(p + ".attn.value.weight", D_arch, D_arch);
            b.o = get_lq(p + ".attn.out.weight", D_arch, D_arch);
            b.mlp_ln_w = get_f32(p + ".mlp_ln.weight", true, size_t(D_arch));
            b.mlp_ln_b = get_f32(p + ".mlp_ln.bias", true, size_t(D_arch));
            b.mlp1 = get_lq(p + ".mlp1.weight", FFN_arch, D_arch);
            b.mlp2 = get_lq(p + ".mlp2.weight", D_arch, FFN_arch);
        }

        dec_blocks.resize(size_t(arch.n_text_layer));
        for (int i = 0; i < arch.n_text_layer; ++i) {
            std::string p = "decoder.blocks." + std::to_string(i);
            DecBlock &b = dec_blocks[size_t(i)];
            b.attn_ln_w = get_f32(p + ".attn_ln.weight", true, size_t(D_arch));
            b.attn_ln_b = get_f32(p + ".attn_ln.bias", true, size_t(D_arch));
            b.q = get_lq(p + ".attn.query.weight", D_arch, D_arch);
            b.k = get_lq(p + ".attn.key.weight", D_arch, D_arch);
            b.v = get_lq(p + ".attn.value.weight", D_arch, D_arch);
            b.o = get_lq(p + ".attn.out.weight", D_arch, D_arch);
            b.ca_ln_w = get_f32(p + ".cross_attn_ln.weight", true, size_t(D_arch));
            b.ca_ln_b = get_f32(p + ".cross_attn_ln.bias", true, size_t(D_arch));
            b.ca_q = get_lq(p + ".cross_attn.query.weight", D_arch, D_arch);
            b.ca_k = get_lq(p + ".cross_attn.key.weight", D_arch, D_arch);
            b.ca_v = get_lq(p + ".cross_attn.value.weight", D_arch, D_arch);
            b.ca_o = get_lq(p + ".cross_attn.out.weight", D_arch, D_arch);
            b.mlp_ln_w = get_f32(p + ".mlp_ln.weight", true, size_t(D_arch));
            b.mlp_ln_b = get_f32(p + ".mlp_ln.bias", true, size_t(D_arch));
            b.mlp1 = get_lq(p + ".mlp1.weight", FFN_arch, D_arch);
            b.mlp2 = get_lq(p + ".mlp2.weight", D_arch, FFN_arch);
        }
        raw_map.clear();
        raw_arena.clear();
        return missing_ok;
    }

    void run_linear(const LinearQ &lq, const float *x, float *y, int M) const {
        const int C = lq.w.cols;
        thread_local std::vector<float> xr;
        xr.resize(size_t(M) * size_t(C));
        fwht64_rows(x, xr.data(), M, C, *pool);
        linear_forward_bias(lq.w, lq.bias, xr.data(), y, M, qt, *pool, false);
    }

    // Fused multi-projection (e.g. Q+K+V) sharing ONE FWHT-64, ONE quantization, and ONE ThreadPool barrier!
    void run_linear_multi(const LinearQ *lqs, float *const *ys, int n_targets, const float *x, int M) const {
        if (n_targets <= 0) return;
        const int C = lqs[0].w.cols;
        thread_local std::vector<float> xr;
        xr.resize(size_t(M) * size_t(C));
        fwht64_rows(x, xr.data(), M, C, *pool);
        LinearBiasTarget tgts[4];
        for (int t = 0; t < n_targets; ++t) tgts[t] = { &lqs[t].w, lqs[t].bias, ys[t] };
        linear_multi_q_forward_bias(tgts, n_targets, xr.data(), M, qt, *pool);
    }

    // Fused multi-projection when input `x_rot` is ALREADY FWHT-64 rotated (used across all 32 decoder ca_k/ca_v layers!)
    void run_linear_multi_prerot(const LinearQ *lqs, float *const *ys, int n_targets, const float *x_rot, int M) const {
        if (n_targets <= 0) return;
        LinearBiasTarget tgts[4];
        for (int t = 0; t < n_targets; ++t) tgts[t] = { &lqs[t].w, lqs[t].bias, ys[t] };
        linear_multi_q_forward_bias(tgts, n_targets, x_rot, M, qt, *pool);
    }

    static bool read_wav_16k_mono(const std::string &wav_path, std::vector<float> &samples, std::string &err) {
        return cuckoo_whisper::read_wav_16k_mono(wav_path, samples, err);
    }

    static std::vector<std::pair<size_t, size_t>> split_audio_30s(const std::vector<float> &wav, bool experimental_silence_split = false) {
        return cuckoo_whisper::split_audio_30s(wav, experimental_silence_split);
    }

    static std::vector<std::pair<size_t, size_t>> split_audio_smart_30s(const std::vector<float> &wav) {
        return cuckoo_whisper::split_audio_smart_30s(wav);
    }

    // Exact Whisper Hann(400) STFT + 128-Mel log10 spectrogram -> padded [3000, 128] + n_act
    void compute_log_mel_128_slice(const float *wav_in_ptr, size_t wav_in_len, std::vector<float> &mel_3000x128, int &n_act) const {
        constexpr int N_FFT = 400;
        constexpr int HOP = 160;
        constexpr int PAD = 200;
        if (!wav_in_ptr || wav_in_len == 0) {
            mel_3000x128.assign(3000ULL * 128ULL, 0.0f);
            n_act = 0;
            return;
        }
        std::vector<float> wav_pad;
        size_t w_len = std::min<size_t>(wav_in_len, 480000ULL);
        const float *w_ptr = wav_in_ptr;
        if (w_len < size_t(PAD + 1)) {
            wav_pad.assign(size_t(PAD + 1), 0.0f);
            std::memcpy(wav_pad.data(), wav_in_ptr, sizeof(float) * w_len);
            w_ptr = wav_pad.data();
            w_len = wav_pad.size();
        }
        n_act = std::min(arch.n_audio_ctx, int(w_len / 320) + 1);

        // Reflect pad [200] on left and right matching mlx_whisper.audio.stft
        std::vector<float> x(w_len + 2 * PAD, 0.0f);
        for (int i = 0; i < PAD; ++i) {
            size_t idx = std::min<size_t>(w_len - 1, size_t(PAD - i));
            x[size_t(i)] = w_ptr[idx];
        }
        std::memcpy(x.data() + PAD, w_ptr, sizeof(float) * w_len);
        for (int i = 0; i < PAD; ++i) {
            size_t idx = (w_len >= size_t(i + 2)) ? (w_len - 2 - size_t(i)) : 0;
            x[PAD + w_len + size_t(i)] = w_ptr[idx];
        }

        // np.hanning(401)[:-1]
        std::vector<float> win(N_FFT);
        constexpr double TWO_PI = 6.28318530717958647692;
        for (int n = 0; n < N_FFT; ++n) win[size_t(n)] = float(0.5 * (1.0 - std::cos(TWO_PI * double(n) / double(N_FFT))));

        // Precompute cosine/sine table once safely across threads for 201 real DFT bins over 400 samples
        static std::vector<float> dft_cos, dft_sin;
        static std::once_flag dft_once;
        std::call_once(dft_once, [&]() {
            dft_cos.resize(201 * N_FFT);
            dft_sin.resize(201 * N_FFT);
            for (int k = 0; k <= 200; ++k) {
                for (int n = 0; n < N_FFT; ++n) {
                    double ang = -TWO_PI * double(k * n) / double(N_FFT);
                    dft_cos[size_t(k * N_FFT + n)] = float(std::cos(ang));
                    dft_sin[size_t(k * N_FFT + n)] = float(std::sin(ang));
                }
            }
        });

        int n_total_frames = int((x.size() - N_FFT) / HOP) + 1;
        int n_frames = std::max(0, std::min(3000, n_total_frames - 1));
        std::vector<float> mel_raw(size_t(n_frames) * 128, 0.0f);
        float global_max = -10.0f;

        pool->parallel_for(n_frames, [&](int f0, int f1, int) {
            float xw[N_FFT], mags[201];
            for (int t = f0; t < f1; ++t) {
                const float *xt = x.data() + size_t(t) * HOP;
                for (int n = 0; n < N_FFT; ++n) xw[n] = xt[n] * win[size_t(n)];
                for (int k = 0; k <= 200; ++k) {
                    const float *ck = dft_cos.data() + size_t(k) * N_FFT;
                    const float *sk = dft_sin.data() + size_t(k) * N_FFT;
                    float re = cuckoo::simd_dot_f32(xw, ck, N_FFT);
                    float im = cuckoo::simd_dot_f32(xw, sk, N_FFT);
                    mags[size_t(k)] = re * re + im * im;
                }
                float *dst = mel_raw.data() + size_t(t) * 128;
                for (int m = 0; m < 128; ++m) {
                    const float *fm = mel_filters_128 + size_t(m) * 201;
                    float s = cuckoo::simd_dot_f32(mags, fm, 201);
                    dst[m] = std::log10(std::max(s, 1e-10f));
                }
            }
        });
        for (float v : mel_raw) global_max = std::max(global_max, v);
        float floor_v = global_max - 8.0f;
        mel_3000x128.assign(3000ULL * 128ULL, 0.0f);
        for (size_t i = 0; i < mel_raw.size(); ++i) {
            mel_3000x128[i] = (std::max(mel_raw[i], floor_v) + 4.0f) * 0.25f;
        }
    }

    void compute_log_mel_128(const std::vector<float> &wav, std::vector<float> &mel_3000x128, int &n_act) const {
        compute_log_mel_128_slice(wav.data(), wav.size(), mel_3000x128, n_act);
    }

    // im2col + AMX BLAS (macOS) / 4x4 SIMD GEMM (x86/Linux) Conv1d k=3 + bias + fast SIMD GELU
    void conv1d_k3(const float *in, int T_in, int C_in, const std::vector<float> &w, const float *b, int C_out, int stride, float *out, int T_out) const {
        const int K_col = 3 * C_in;
        std::vector<float> x_col(size_t(T_out) * size_t(K_col), 0.0f);
        auto build_col = [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                int center = t * stride;
                float *row = x_col.data() + size_t(t) * size_t(K_col);
                if (center - 1 >= 0 && center - 1 < T_in) {
                    std::memcpy(row, in + size_t(center - 1) * size_t(C_in), sizeof(float) * size_t(C_in));
                }
                if (center >= 0 && center < T_in) {
                    std::memcpy(row + C_in, in + size_t(center) * size_t(C_in), sizeof(float) * size_t(C_in));
                }
                if (center + 1 >= 0 && center + 1 < T_in) {
                    std::memcpy(row + 2 * C_in, in + size_t(center + 1) * size_t(C_in), sizeof(float) * size_t(C_in));
                }
            }
        };
        if (T_out >= 16 && pool->num_threads() > 1) {
            pool->parallel_for(T_out, [&](int t0, int t1, int) { build_col(t0, t1); });
        } else {
            build_col(0, T_out);
        }

#if defined(__APPLE__) && defined(CUCKOO_USE_ACCELERATE)
        cuckoo::set_blas_threading_tls(pool->num_threads() > 1);
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasTrans,
            T_out, C_out, K_col,
            1.0f, x_col.data(), K_col, w.data(), K_col,
            0.0f, out, C_out);
        if (pool->num_threads() > 1 && T_out >= 16) {
            pool->parallel_for(T_out, [&](int t0, int t1, int) {
                for (int t = t0; t < t1; ++t) {
                    cuckoo::add_bias_f32_slice(out + size_t(t) * size_t(C_out), b, C_out);
                }
            });
        } else {
            for (int t = 0; t < T_out; ++t) {
                cuckoo::add_bias_f32_slice(out + size_t(t) * size_t(C_out), b, C_out);
            }
        }
#else
        const int n_chunks = (C_out + 15) / 16;
        pool->parallel_for(n_chunks, [&](int g0, int g1, int) {
            int c0 = g0 * 16;
            int c1 = std::min(C_out, g1 * 16);
            for (int co = c0; co < c1; co += 4) {
                int cn = std::min(4, c1 - co);
                if (cn == 4) {
                    const float *w0 = w.data() + size_t(co + 0) * size_t(K_col);
                    const float *w1 = w.data() + size_t(co + 1) * size_t(K_col);
                    const float *w2 = w.data() + size_t(co + 2) * size_t(K_col);
                    const float *w3 = w.data() + size_t(co + 3) * size_t(K_col);
                    float b0 = b[co + 0], b1 = b[co + 1], b2 = b[co + 2], b3 = b[co + 3];
                    for (int t = 0; t < T_out; ++t) {
                        const float *xr = x_col.data() + size_t(t) * size_t(K_col);
                        float *yt = out + size_t(t) * size_t(C_out) + co;
                        yt[0] = b0 + cuckoo::simd_dot_f32(xr, w0, K_col);
                        yt[1] = b1 + cuckoo::simd_dot_f32(xr, w1, K_col);
                        yt[2] = b2 + cuckoo::simd_dot_f32(xr, w2, K_col);
                        yt[3] = b3 + cuckoo::simd_dot_f32(xr, w3, K_col);
                    }
                } else {
                    for (int j = 0; j < cn; ++j) {
                        const float *wj = w.data() + size_t(co + j) * size_t(K_col);
                        float bj = b[co + j];
                        for (int t = 0; t < T_out; ++t) {
                            const float *xr = x_col.data() + size_t(t) * size_t(K_col);
                            out[size_t(t) * size_t(C_out) + co + j] = bj + cuckoo::simd_dot_f32(xr, wj, K_col);
                        }
                    }
                }
            }
        });
#endif
        gelu_inplace(out, size_t(T_out) * size_t(C_out), pool.get());
    }

    // Fast tiled head-major encoder self-attention:
    // - macOS Accelerate: multi-cluster AMX cblas_sgemm (BQ=512) + ALL-core parallel SIMD softmax!
    // - x86/Linux: head-parallel contiguous SIMD dot/axpy + SIMD softmax!
    static void mha_encoder_fast(
        const float *q, const float *k, const float *v, float *out,
        int M, int nh, int hd, float attn_scale,
        const float *tail_bias, ThreadPool &pool
    ) {
        const int D = nh * hd;
        const float scale2 = attn_scale * attn_scale;
#if defined(__APPLE__) && defined(CUCKOO_USE_ACCELERATE)
        constexpr int BQ = 512;
        thread_local std::vector<float> qh_buf, kh_buf, vh_buf, s_buf, oh_buf;
        const size_t h_sz = size_t(M) * size_t(hd);
        if (qh_buf.size() < h_sz) { qh_buf.resize(h_sz); kh_buf.resize(h_sz); vh_buf.resize(h_sz); }
        const size_t s_sz = size_t(std::min(M, BQ)) * size_t(M);
        if (s_buf.size() < s_sz) s_buf.resize(s_sz);
        const size_t o_sz = size_t(std::min(M, BQ)) * size_t(hd);
        if (oh_buf.size() < o_sz) oh_buf.resize(o_sz);
        float *qh_ptr = qh_buf.data(), *kh_ptr = kh_buf.data(), *vh_ptr = vh_buf.data();
        float *s_ptr = s_buf.data(), *oh_ptr = oh_buf.data();
        cuckoo::set_blas_threading_tls(pool.num_threads() > 1);

        for (int h = 0; h < nh; ++h) {
            const size_t h_off = size_t(h) * size_t(hd);
            for (int t = 0; t < M; ++t) {
                const size_t src_off = size_t(t) * size_t(D) + h_off;
                const size_t dst_off = size_t(t) * size_t(hd);
                std::memcpy(qh_ptr + dst_off, q + src_off, sizeof(float) * size_t(hd));
                std::memcpy(kh_ptr + dst_off, k + src_off, sizeof(float) * size_t(hd));
                std::memcpy(vh_ptr + dst_off, v + src_off, sizeof(float) * size_t(hd));
            }
            for (int q0 = 0; q0 < M; q0 += BQ) {
                int bq = std::min(BQ, M - q0);
                cblas_sgemm(
                    CblasRowMajor, CblasNoTrans, CblasTrans,
                    bq, M, hd,
                    scale2, qh_ptr + size_t(q0) * size_t(hd), hd, kh_ptr, hd,
                    0.0f, s_ptr, M);
                if (pool.num_threads() > 1 && bq >= 16) {
                    pool.parallel_for(bq, [&](int i0, int i1, int) {
                        for (int i = i0; i < i1; ++i) {
                            float *si = s_ptr + size_t(i) * size_t(M);
                            float max_s = add_bias_and_max_simd(si, tail_bias, M);
                            softmax_inplace_simd(si, M, max_s);
                        }
                    });
                } else {
                    for (int i = 0; i < bq; ++i) {
                        float *si = s_ptr + size_t(i) * size_t(M);
                        float max_s = add_bias_and_max_simd(si, tail_bias, M);
                        softmax_inplace_simd(si, M, max_s);
                    }
                }
                cblas_sgemm(
                    CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    bq, hd, M,
                    1.0f, s_ptr, M, vh_ptr, hd,
                    0.0f, oh_ptr, hd);
                for (int i = 0; i < bq; ++i) {
                    std::memcpy(out + size_t(q0 + i) * size_t(D) + h_off,
                                oh_ptr + size_t(i) * size_t(hd), sizeof(float) * size_t(hd));
                }
            }
        }
#else
        constexpr int BQ = 128;
        pool.parallel_for(nh, [&](int h0, int h1, int) {
            thread_local std::vector<float> qh_buf, kh_buf, vh_buf, s_buf, oh_buf;
            const size_t h_sz = size_t(M) * size_t(hd);
            if (qh_buf.size() < h_sz) { qh_buf.resize(h_sz); kh_buf.resize(h_sz); vh_buf.resize(h_sz); }
            const size_t s_sz = size_t(BQ) * size_t(M);
            if (s_buf.size() < s_sz) s_buf.resize(s_sz);
            const size_t o_sz = size_t(BQ) * size_t(hd);
            if (oh_buf.size() < o_sz) oh_buf.resize(o_sz);
            for (int h = h0; h < h1; ++h) {
                for (int t = 0; t < M; ++t) {
                    const size_t src_off = size_t(t) * size_t(D) + size_t(h) * size_t(hd);
                    const size_t dst_off = size_t(t) * size_t(hd);
                    std::memcpy(qh_buf.data() + dst_off, q + src_off, sizeof(float) * size_t(hd));
                    std::memcpy(kh_buf.data() + dst_off, k + src_off, sizeof(float) * size_t(hd));
                    std::memcpy(vh_buf.data() + dst_off, v + src_off, sizeof(float) * size_t(hd));
                }
                for (int q0 = 0; q0 < M; q0 += BQ) {
                    int bq = std::min(BQ, M - q0);
                    float *S = s_buf.data();
                    float *Oh = oh_buf.data();
                    for (int i = 0; i < bq; ++i) {
                        const float *qi = qh_buf.data() + size_t(q0 + i) * size_t(hd);
                        float *si = S + size_t(i) * size_t(M);
                        for (int t = 0; t < M; ++t) {
                            si[t] = cuckoo::simd_dot_f32(qi, kh_buf.data() + size_t(t) * size_t(hd), hd) * scale2;
                        }
                    }
                    for (int i = 0; i < bq; ++i) {
                        float *si = S + size_t(i) * size_t(M);
                        float max_s = add_bias_and_max_simd(si, tail_bias, M);
                        softmax_inplace_simd(si, M, max_s);
                    }
                    std::memset(Oh, 0, sizeof(float) * size_t(bq) * size_t(hd));
                    for (int i = 0; i < bq; ++i) {
                        const float *si = S + size_t(i) * size_t(M);
                        float *oi = Oh + size_t(i) * size_t(hd);
                        for (int t = 0; t < M; ++t) {
                            cuckoo::simd_axpy_f32(oi, si[t], vh_buf.data() + size_t(t) * size_t(hd), hd);
                        }
                    }
                    for (int i = 0; i < bq; ++i) {
                        std::memcpy(out + size_t(q0 + i) * size_t(D) + size_t(h) * size_t(hd),
                                    Oh + size_t(i) * size_t(hd), sizeof(float) * size_t(hd));
                    }
                }
            }
        });
#endif
    }

    // Head-major FP16 KV-cache parallel attention across (M_q * nh) jobs!
    // Even for M_q == 1 decode, distributes all 20 heads cleanly across -t N threads.
    static void mha_f16_kv_parallel(
        const float *q, const uint16_t *k16, const uint16_t *v16, float *out,
        int M_q, int M_kv, int kv_stride, int nh, int hd, float attn_scale,
        const float *mask_1d, bool is_causal, int causal_off, ThreadPool &pool
    ) {
        const int D = nh * hd;
        const float scale2 = attn_scale * attn_scale;
        const int total_jobs = M_q * nh;
        auto run_jobs = [&](int j0, int j1) {
            thread_local std::vector<float> scores;
            if (int(scores.size()) < M_kv) scores.resize(size_t(M_kv));
            for (int j = j0; j < j1; ++j) {
                int m = j / nh;
                int h = j % nh;
                const float *qh = q + size_t(m) * size_t(D) + size_t(h) * size_t(hd);
                float *oh = out + size_t(m) * size_t(D) + size_t(h) * size_t(hd);
                const uint16_t *kh_base = k16 + size_t(h) * size_t(kv_stride) * size_t(hd);
                const uint16_t *vh_base = v16 + size_t(h) * size_t(kv_stride) * size_t(hd);
                int limit = is_causal ? std::min(M_kv, causal_off + m + 1) : M_kv;
                float max_s = -1e30f;
                for (int t = 0; t < limit; ++t) {
                    float s = cuckoo::simd_dot_f32_f16(qh, kh_base + size_t(t) * size_t(hd), hd) * scale2;
                    if (mask_1d) s += mask_1d[t];
                    scores[size_t(t)] = s;
                    if (s > max_s) max_s = s;
                }
                softmax_inplace_simd(scores.data(), limit, max_s);
                std::memset(oh, 0, sizeof(float) * size_t(hd));
                for (int t = 0; t < limit; ++t) {
                    cuckoo::simd_axpy_f32_f16(oh, scores[size_t(t)], vh_base + size_t(t) * size_t(hd), hd);
                }
            }
        };
        if (pool.num_threads() > 1 && size_t(total_jobs) * size_t(M_kv) >= 2048) {
            pool.parallel_for(total_jobs, [&](int j0, int j1, int) { run_jobs(j0, j1); });
        } else {
            run_jobs(0, total_jobs);
        }
    }

    // Reference FP32 MHA (kept for unit testing & parity checks)
    static void mha_scores_and_v(
        const float *q, const float *k, const float *v, float *out,
        int M_q, int M_kv, int nh, int hd, float attn_scale,
        const float *mask_1d_or_causal, bool is_causal, int causal_off, ThreadPool &pool
    ) {
        const int D = nh * hd;
        const float scale2 = attn_scale * attn_scale;
        pool.parallel_for(M_q * nh, [&](int j0, int j1, int) {
            std::vector<float> scores(static_cast<size_t>(M_kv));
            for (int j = j0; j < j1; ++j) {
                int m = j / nh;
                int h = j % nh;
                const float *qh = q + size_t(m) * size_t(D) + size_t(h) * size_t(hd);
                float *oh = out + size_t(m) * size_t(D) + size_t(h) * size_t(hd);
                float max_s = -1e30f;
                int limit = is_causal ? std::min(M_kv, causal_off + m + 1) : M_kv;
                for (int t = 0; t < limit; ++t) {
                    const float *kh = k + size_t(t) * size_t(D) + size_t(h) * size_t(hd);
                    float s = cuckoo::simd_dot_f32(qh, kh, hd) * scale2;
                    if (mask_1d_or_causal) s += mask_1d_or_causal[t];
                    scores[size_t(t)] = s;
                    if (s > max_s) max_s = s;
                }
                softmax_inplace_simd(scores.data(), limit, max_s);
                std::memset(oh, 0, sizeof(float) * size_t(hd));
                for (int t = 0; t < limit; ++t) {
                    cuckoo::simd_axpy_f32(oh, scores[size_t(t)], v + size_t(t) * size_t(D) + size_t(h) * size_t(hd), hd);
                }
            }
        });
    }

    // Encode keeping Pi_0 silence condensation compressed (exact log-multiplicity bias for decoder cross-attention!)
    void encode_compressed(
        const std::vector<float> &mel_3000x128, int n_act, bool use_pi0,
        std::vector<float> &af_out, std::vector<float> &af_bias, int &M_xa,
        int ka = 96, int kg = 48
    ) const {
        const int D = arch.n_audio_state;
        const int H = arch.n_audio_head;
        const int HD = D / H;
        const float sc = std::pow(float(HD), -0.25f);
        const int FFN = 4 * D;

        int n_win = 0;
        std::vector<int> tail_pos;
        std::vector<float> tail_bias;
        bool pi0 = cuckoo_whisper::compute_pi0_schedule(n_act, use_pi0, pi0_tail_imp, n_win, tail_pos, tail_bias, arch.n_audio_ctx, ka, kg);

        std::vector<float> x;
        int M = 1500;

        if (!pi0) {
            std::vector<float> h1(3000ULL * size_t(D));
            conv1d_k3(mel_3000x128.data(), 3000, arch.n_mels, conv1_w, conv1_b, D, 1, h1.data(), 3000);
            x.resize(1500ULL * size_t(D));
            conv1d_k3(h1.data(), 3000, D, conv2_w, conv2_b, D, 2, x.data(), 1500);
            vec_add_inplace_par(x.data(), enc_pos_f32.data(), x.size(), pool.get());
        } else {
            int T_mel_act = n_win * 2;
            std::vector<float> h1(size_t(T_mel_act) * size_t(D));
            conv1d_k3(mel_3000x128.data(), T_mel_act, arch.n_mels, conv1_w, conv1_b, D, 1, h1.data(), T_mel_act);
            std::vector<float> x_act(size_t(n_win) * size_t(D));
            conv1d_k3(h1.data(), T_mel_act, D, conv2_w, conv2_b, D, 2, x_act.data(), n_win);
            vec_add_inplace_par(x_act.data(), enc_pos_f32.data(), x_act.size(), pool.get());
            M = n_win + int(tail_pos.size());

            // Compute exact silence conv stem on last 4 mel frames
            const float *mel_sil = mel_3000x128.data() + (3000ULL - 4ULL) * 128ULL;
            std::vector<float> sh1(4ULL * size_t(D)), sh2(2ULL * size_t(D));
            conv1d_k3(mel_sil, 4, arch.n_mels, conv1_w, conv1_b, D, 1, sh1.data(), 4);
            conv1d_k3(sh1.data(), 4, D, conv2_w, conv2_b, D, 2, sh2.data(), 2);
            const float *sil_vec = sh2.data() + D;

            x.resize(size_t(M) * size_t(D));
            std::memcpy(x.data(), x_act.data(), sizeof(float) * x_act.size());
            for (size_t j = 0; j < tail_pos.size(); ++j) {
                float *dst = x.data() + size_t(n_win + int(j)) * size_t(D);
                const float *pe = enc_pos_f32.data() + size_t(tail_pos[j]) * size_t(D);
                for (int d = 0; d < D; ++d) dst[d] = sil_vec[d] + pe[d];
            }
        }

        std::vector<float> ln_buf(size_t(M) * size_t(D));
        std::vector<float> q(size_t(M) * size_t(D)), k(size_t(M) * size_t(D)), v(size_t(M) * size_t(D));
        std::vector<float> a_ctx(size_t(M) * size_t(D)), a_out(size_t(M) * size_t(D));
        std::vector<float> mlp_h(size_t(M) * size_t(FFN)), mlp_o(size_t(M) * size_t(D));

        for (const EncBlock &b : enc_blocks) {
            layernorm_f32(x.data(), b.attn_ln_w, b.attn_ln_b, ln_buf.data(), M, D, 1e-5f, pool.get());
            LinearQ qkv_w[3] = { b.q, b.k, b.v };
            float *qkv_y[3] = { q.data(), k.data(), v.data() };
            run_linear_multi(qkv_w, qkv_y, 3, ln_buf.data(), M);
            mha_encoder_fast(q.data(), k.data(), v.data(), a_ctx.data(), M, H, HD, sc,
                             tail_bias.empty() ? nullptr : tail_bias.data(), *pool);
            run_linear(b.o, a_ctx.data(), a_out.data(), M);
            vec_add_inplace_par(x.data(), a_out.data(), x.size(), pool.get());

            layernorm_f32(x.data(), b.mlp_ln_w, b.mlp_ln_b, ln_buf.data(), M, D, 1e-5f, pool.get());
            run_linear(b.mlp1, ln_buf.data(), mlp_h.data(), M);
            gelu_inplace(mlp_h.data(), mlp_h.size(), pool.get());
            run_linear(b.mlp2, mlp_h.data(), mlp_o.data(), M);
            vec_add_inplace_par(x.data(), mlp_o.data(), x.size(), pool.get());
        }
        layernorm_f32(x.data(), enc_ln_post_w, enc_ln_post_b, ln_buf.data(), M, D, 1e-5f, pool.get());
        af_out = std::move(ln_buf);
        af_bias = std::move(tail_bias);
        M_xa = M;
    }

    using DecodeResult = cuckoo_whisper::DecodeResult;

    bool decode_window_slice(
        const float *wav_ptr, size_t wav_len,
        std::string &lang_inout, double &lang_prob_out, const std::string &task,
        bool use_pi0, int max_tok, bool with_timestamps,
        cuckoo_whisper::WhisperWindowResult &res_out,
        double &t_enc_ms_out, double &t_dec_ms_out
    ) const {
        std::vector<float> mel, af, af_bias;
        int n_act = 0, M_xa = 1500;
        compute_log_mel_128_slice(wav_ptr, wav_len, mel, n_act);

        auto t0 = std::chrono::steady_clock::now();
#if defined(__APPLE__) && defined(CUCKOO_USE_ACCELERATE)
        pool->set_spin_limit(2048);
#endif
        encode_compressed(mel, n_act, use_pi0, af, af_bias, M_xa);
        t_enc_ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        const int D = arch.n_text_state;
        const int H = arch.n_text_head;
        const int HD = D / H;
        const int NL = arch.n_text_layer;
        const int FFN = 4 * D;
        const float sc = std::pow(float(HD), -0.25f);
        const float *ca_bias_ptr = af_bias.empty() ? nullptr : af_bias.data();

        bool auto_lang = lang_inout.empty();
        const int safe_max_tok = std::max(1, std::min(max_tok, std::max(1, arch.n_text_ctx - 4)));
        const int sa_cap = std::min(arch.n_text_ctx, 4 + safe_max_tok);
        const int max_M = 4;

        std::vector<std::vector<uint16_t>> sa_k(static_cast<size_t>(NL)), sa_v(static_cast<size_t>(NL));
        std::vector<std::vector<uint16_t>> ca_k(static_cast<size_t>(NL)), ca_v(static_cast<size_t>(NL));
        for (int i = 0; i < NL; ++i) {
            sa_k[size_t(i)].resize(size_t(H) * size_t(sa_cap) * size_t(HD));
            sa_v[size_t(i)].resize(size_t(H) * size_t(sa_cap) * size_t(HD));
        }

        std::vector<float> row_emb(static_cast<size_t>(D));
        std::vector<float> logits(static_cast<size_t>(arch.n_vocab));
        std::vector<float> x(size_t(max_M) * size_t(D));
        std::vector<float> ln(size_t(max_M) * size_t(D));
        std::vector<float> q(size_t(max_M) * size_t(D));
        std::vector<float> k_cur(size_t(max_M) * size_t(D));
        std::vector<float> v_cur(size_t(max_M) * size_t(D));
        std::vector<float> ctx(size_t(max_M) * size_t(D));
        std::vector<float> proj(size_t(max_M) * size_t(D));
        std::vector<float> mlp_h(size_t(max_M) * size_t(FFN));
        std::vector<float> last_ln(static_cast<size_t>(D));

        auto t1 = std::chrono::steady_clock::now();

        std::vector<float> af_rot(af.size());
        fwht64_rows(af.data(), af_rot.data(), M_xa, D, *pool);
        std::vector<float> ca_k_tmp(size_t(M_xa) * size_t(D));
        std::vector<float> ca_v_tmp(size_t(M_xa) * size_t(D));
        for (int l = 0; l < NL; ++l) {
            const DecBlock &b = dec_blocks[size_t(l)];
            LinearQ cakv_w[2] = { b.ca_k, b.ca_v };
            float *cakv_y[2] = { ca_k_tmp.data(), ca_v_tmp.data() };
            run_linear_multi_prerot(cakv_w, cakv_y, 2, af_rot.data(), M_xa);
            ca_k[size_t(l)].resize(size_t(H) * size_t(M_xa) * size_t(HD));
            ca_v[size_t(l)].resize(size_t(H) * size_t(M_xa) * size_t(HD));
            uint16_t *ck_dst = ca_k[size_t(l)].data();
            uint16_t *cv_dst = ca_v[size_t(l)].data();
            pool->parallel_for(H, [&](int h0, int h1, int) {
                for (int h = h0; h < h1; ++h) {
                    uint16_t *kh_d = ck_dst + size_t(h) * size_t(M_xa) * size_t(HD);
                    uint16_t *vh_d = cv_dst + size_t(h) * size_t(M_xa) * size_t(HD);
                    for (int t = 0; t < M_xa; ++t) {
                        const size_t src_off = size_t(t) * size_t(D) + size_t(h) * size_t(HD);
                        cuckoo::simd_pack_f32_to_f16(ca_k_tmp.data() + src_off, kh_d + size_t(t) * size_t(HD), HD);
                        cuckoo::simd_pack_f32_to_f16(ca_v_tmp.data() + src_off, vh_d + size_t(t) * size_t(HD), HD);
                    }
                }
            });
        }
        std::vector<float>().swap(af_rot);
        std::vector<float>().swap(ca_k_tmp);
        std::vector<float>().swap(ca_v_tmp);
        std::vector<float>().swap(af);

#if defined(__APPLE__) && defined(CUCKOO_USE_ACCELERATE)
        pool->set_spin_limit(200000);
#endif

        int cur_pos = 0;
        auto forward_tokens = [&](const int *toks, int M) {
            if (M <= 0 || cur_pos + M > sa_cap) return;
            for (int m = 0; m < M; ++m) {
                int tid = (toks[m] >= 0 && toks[m] < tok_emb.w.rows) ? toks[m] : 0;
                dequant_row(tok_emb.w, tid, row_emb.data(), qt);
                float *xm = x.data() + size_t(m) * size_t(D);
                for (int b = 0; b < D / 64; ++b) fwht64_vec(row_emb.data() + b * 64);
                const float *pe = dec_pos_f32.data() + size_t(cur_pos + m) * size_t(D);
                for (int d = 0; d < D; ++d) xm[d] = row_emb[size_t(d)] + pe[d];
            }
            const size_t md = size_t(M) * size_t(D);
            const size_t mffn = size_t(M) * size_t(FFN);
            const int M_kv = cur_pos + M;
            for (int l = 0; l < NL; ++l) {
                const DecBlock &b = dec_blocks[size_t(l)];
                layernorm_f32(x.data(), b.attn_ln_w, b.attn_ln_b, ln.data(), M, D);
                LinearQ qkv_w[3] = { b.q, b.k, b.v };
                float *qkv_y[3] = { q.data(), k_cur.data(), v_cur.data() };
                run_linear_multi(qkv_w, qkv_y, 3, ln.data(), M);

                uint16_t *sk_l = sa_k[size_t(l)].data();
                uint16_t *sv_l = sa_v[size_t(l)].data();
                for (int m = 0; m < M; ++m) {
                    const float *km = k_cur.data() + size_t(m) * size_t(D);
                    const float *vm = v_cur.data() + size_t(m) * size_t(D);
                    const int pos = cur_pos + m;
                    for (int h = 0; h < H; ++h) {
                        const size_t dst_off = (size_t(h) * size_t(sa_cap) + size_t(pos)) * size_t(HD);
                        cuckoo::simd_pack_f32_to_f16(km + size_t(h) * size_t(HD), sk_l + dst_off, HD);
                        cuckoo::simd_pack_f32_to_f16(vm + size_t(h) * size_t(HD), sv_l + dst_off, HD);
                    }
                }
                mha_f16_kv_parallel(q.data(), sk_l, sv_l, ctx.data(),
                                    M, M_kv, sa_cap, H, HD, sc, nullptr, true, cur_pos, *pool);
                run_linear(b.o, ctx.data(), proj.data(), M);
                cuckoo::simd_vec_add_inplace(x.data(), proj.data(), int(md));

                layernorm_f32(x.data(), b.ca_ln_w, b.ca_ln_b, ln.data(), M, D);
                run_linear(b.ca_q, ln.data(), q.data(), M);
                mha_f16_kv_parallel(q.data(), ca_k[size_t(l)].data(), ca_v[size_t(l)].data(), ctx.data(),
                                    M, M_xa, M_xa, H, HD, sc, ca_bias_ptr, false, 0, *pool);
                run_linear(b.ca_o, ctx.data(), proj.data(), M);
                cuckoo::simd_vec_add_inplace(x.data(), proj.data(), int(md));

                layernorm_f32(x.data(), b.mlp_ln_w, b.mlp_ln_b, ln.data(), M, D);
                run_linear(b.mlp1, ln.data(), mlp_h.data(), M);
                gelu_inplace(mlp_h.data(), mffn);
                run_linear(b.mlp2, mlp_h.data(), proj.data(), M);
                cuckoo::simd_vec_add_inplace(x.data(), proj.data(), int(md));
            }
            cur_pos += M;
            const float *last_x = x.data() + size_t(M - 1) * size_t(D);
            layernorm_f32(last_x, dec_ln_w, dec_ln_b, last_ln.data(), 1, D);
            run_linear(tok_emb, last_ln.data(), logits.data(), 1);
        };

        auto run_single_temp = [&](double temp, std::mt19937 &rng, cuckoo_whisper::WhisperWindowResult &rw) {
            cur_pos = 0;
            rw = cuckoo_whisper::WhisperWindowResult{};
            int sot_tok = tokenizer.sot;
            forward_tokens(&sot_tok, 1);

            double nsp = 0.0;
            if (tokenizer.no_speech >= 0 && size_t(tokenizer.no_speech) < logits.size()) {
                double lmax = -1e38;
                for (float v : logits) if (std::isfinite(v) && double(v) > lmax) lmax = double(v);
                double lsum = 0.0;
                for (float v : logits) if (std::isfinite(v)) lsum += std::exp(double(v) - lmax);
                if (lsum > 0.0 && std::isfinite(logits[size_t(tokenizer.no_speech)])) {
                    nsp = std::exp(double(logits[size_t(tokenizer.no_speech)]) - lmax) / lsum;
                }
            }
            rw.no_speech_prob = nsp;

            if (auto_lang && lang_inout.empty()) {
                size_t best_idx = 0;
                float best_val = -std::numeric_limits<float>::infinity();
                bool found_finite = false;
                for (size_t i = 0; i < tokenizer.lang_token_ids.size(); ++i) {
                    int tid = tokenizer.lang_token_ids[i];
                    if (tid >= 0 && tid < int(logits.size())) {
                        float v = logits[size_t(tid)];
                        if (std::isfinite(v) && (!found_finite || v > best_val)) {
                            best_val = v; best_idx = i; found_finite = true;
                        }
                    }
                }
                double lsum = 0.0;
                for (int tid : tokenizer.lang_token_ids) {
                    if (tid >= 0 && tid < int(logits.size()) && found_finite && std::isfinite(logits[size_t(tid)])) {
                        lsum += std::exp(double(logits[size_t(tid)]) - double(best_val));
                    }
                }
                lang_inout = (tokenizer.lang_codes.empty() || best_idx >= tokenizer.lang_codes.size()) ? "en" : tokenizer.lang_codes[best_idx];
                lang_prob_out = (std::isfinite(lsum) && lsum > 0.0) ? (1.0 / lsum) : 1.0;
                auto_lang = false;
            }

            if (with_timestamps) {
                int rest[2] = { tokenizer.lang_token_for(lang_inout), tokenizer.task_token_for(task) };
                forward_tokens(rest, 2);
            } else {
                int rest[3] = { tokenizer.lang_token_for(lang_inout), tokenizer.task_token_for(task), tokenizer.no_timestamps };
                forward_tokens(rest, 3);
            }

            double sum_logprobs = 0.0;
            const int step_lim = std::min(safe_max_tok, std::max(1, sa_cap - cur_pos));
            for (int step = 0; step < step_lim; ++step) {
                std::vector<float> flt = logits;
                cuckoo_whisper::apply_whisper_logit_filters(flt, rw.gen_ids, tokenizer, with_timestamps, 50);
                double lse = 0.0;
                int nxt = cuckoo_whisper::sample_whisper_token(flt, temp, rng, tokenizer, lse);
                if (std::isfinite(lse) && nxt >= 0 && size_t(nxt) < flt.size() && std::isfinite(flt[size_t(nxt)])) {
                    sum_logprobs += double(flt[size_t(nxt)]) - lse;
                }
                rw.gen_ids.push_back(nxt);
                if (nxt == tokenizer.eot) break;
                if (cur_pos + 1 > sa_cap) break;
                forward_tokens(&nxt, 1);
            }

            const bool ended_eot = (!rw.gen_ids.empty() && rw.gen_ids.back() == tokenizer.eot);
            rw.tokens.assign(rw.gen_ids.begin(), ended_eot ? (rw.gen_ids.end() - 1) : rw.gen_ids.end());
            rw.text = cuckoo_whisper::trim_ascii_ws(tokenizer.decode_tokens(rw.tokens));
            rw.compression_ratio = cuckoo_whisper::whisper_compression_ratio(rw.text);
            rw.avg_logprob = sum_logprobs / double(rw.tokens.size() + 1);
        };

        std::mt19937 rng(0);
        if (!with_timestamps) {
            run_single_temp(0.0, rng, res_out);
        } else {
            static const double kTemps[6] = {0.0, 0.2, 0.4, 0.6, 0.8, 1.0};
            for (double temp : kTemps) {
                run_single_temp(temp, rng, res_out);
                bool needs_fb = false;
                if (res_out.compression_ratio > 2.4) needs_fb = true;
                if (res_out.avg_logprob < -1.0) needs_fb = true;
                if (res_out.no_speech_prob > 0.6) needs_fb = false;
                if (!needs_fb) break;
            }
        }
        t_dec_ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        return true;
    }

    DecodeResult transcribe_chunk(const std::vector<float> &wav, std::string &lang_inout, const std::string &task, bool use_pi0, int max_tok) const {
        if (task != "transcribe" && task != "translate") {
            DecodeResult r; r.ok = false; r.error = "Invalid task (expected transcribe or translate): " + task; return r;
        }
        std::string norm_lang;
        if (!cuckoo_whisper::normalize_language(lang_inout, norm_lang)) {
            DecodeResult r; r.ok = false; r.error = "Unsupported language: " + lang_inout; return r;
        }
        lang_inout = norm_lang;
        cuckoo_whisper::WhisperWindowResult rw;
        double lp = 1.0, te = 0.0, td = 0.0;
        decode_window_slice(wav.data(), wav.size(), lang_inout, lp, task, use_pi0, max_tok, false, rw, te, td);
        DecodeResult res;
        res.ok = true;
        res.language = lang_inout;
        res.language_prob = lp;
        res.text = std::move(rw.text);
        res.gen_ids = std::move(rw.gen_ids);
        res.t_enc_ms = te;
        res.t_dec_ms = td;
        return res;
    }

    DecodeResult transcribe_pcm(const std::vector<float> &wav, const std::string &lang, const std::string &task, bool use_pi0, int max_tok = 224, bool experimental_silence_split = false) const {
        if (task != "transcribe" && task != "translate") {
            DecodeResult r; r.ok = false; r.error = "Invalid task (expected transcribe or translate): " + task; return r;
        }
        std::string active_lang;
        if (!cuckoo_whisper::normalize_language(lang, active_lang)) {
            DecodeResult r; r.ok = false; r.error = "Unsupported language: " + lang; return r;
        }
        if (wav.empty()) {
            DecodeResult out; out.ok = true; out.language = active_lang.empty() ? "en" : active_lang; return out;
        }
        DecodeResult out;
        out.ok = true;
        out.duration_s = double(wav.size()) / 16000.0;
        double tot_enc = 0.0, tot_dec = 0.0, first_lp = 1.0;
        bool have_lp = false;

        if (experimental_silence_split) {
            auto spans = split_audio_30s(wav, true);
            for (const auto &sp : spans) {
                std::vector<float> chunk(wav.begin() + std::ptrdiff_t(sp.first), wav.begin() + std::ptrdiff_t(sp.second));
                if (spans.size() > 1) {
                    double sq = 0.0;
                    for (float v : chunk) sq += double(v) * double(v);
                    if (std::sqrt(sq / std::max<size_t>(1, chunk.size()) + 1e-12) < 1e-4) continue;
                }
                DecodeResult r = transcribe_chunk(chunk, active_lang, task, use_pi0, max_tok);
                if (!r.ok) return r;
                if (!have_lp) { first_lp = r.language_prob; have_lp = true; }
                tot_enc += r.t_enc_ms;
                tot_dec += r.t_dec_ms;
                out.gen_ids.insert(out.gen_ids.end(), r.gen_ids.begin(), r.gen_ids.end());
                if (!r.text.empty()) {
                    out.segments.push_back({double(sp.first) / 16000.0, double(sp.second) / 16000.0, r.text});
                    if (!out.text.empty()) out.text += " ";
                    out.text += r.text;
                }
            }
        } else {
            const int content_frames = std::max(1, int(wav.size() / 160ULL));
            int seek = 0;
            bool last_ended_eot = false;
            while (seek < content_frames) {
                if (seek > 0 && (content_frames - seek) < 20) break;
                const int segment_size = std::min(3000, content_frames - seek);
                const size_t s_samp = std::min<size_t>(wav.size(), size_t(seek) * size_t(160));
                const size_t e_samp = std::min<size_t>(wav.size(), s_samp + size_t(480000));
                cuckoo_whisper::WhisperWindowResult rw;
                double lp = 1.0, te = 0.0, td = 0.0;
                decode_window_slice(wav.data() + s_samp, e_samp - s_samp, active_lang, lp, task, use_pi0, max_tok, true, rw, te, td);
                if (!have_lp) { first_lp = lp; have_lp = true; }
                tot_enc += te;
                tot_dec += td;
                cuckoo_whisper::whisper_advance_window(
                    rw, tokenizer, seek, content_frames, segment_size,
                    double(seek) * 0.01, double(segment_size) * 0.01,
                    out.segments, out.gen_ids, last_ended_eot
                );
            }
            if (last_ended_eot && (out.gen_ids.empty() || out.gen_ids.back() != tokenizer.eot)) {
                out.gen_ids.push_back(tokenizer.eot);
            }
            for (const auto &seg : out.segments) {
                if (!seg.text.empty()) {
                    if (!out.text.empty()) out.text += " ";
                    out.text += seg.text;
                }
            }
        }
        out.language = active_lang.empty() ? "en" : active_lang;
        out.language_prob = first_lp;
        out.t_enc_ms = tot_enc;
        out.t_dec_ms = tot_dec;
        return out;
    }

    DecodeResult transcribe_wav(const std::string &wav_path, const std::string &lang, const std::string &task, bool use_pi0, int max_tok = 224, bool experimental_silence_split = false) const {
        std::vector<float> wav;
        std::string err;
        if (!read_wav_16k_mono(wav_path, wav, err)) {
            DecodeResult r; r.ok = false; r.error = err; return r;
        }
        return transcribe_pcm(wav, lang, task, use_pi0, max_tok, experimental_silence_split);
    }
};

} // namespace cuckoo_whisper
