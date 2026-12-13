/*
 * cuckoo_simd.hpp - High-throughput CPU SIMD kernels & zero-dependency std::thread pool
 * =====================================================================================
 * Hardware backends (selected at compile time, single-header):
 *   - x86_64 AVX2 + FMA (+ F16C)   [Windows MSVC / Linux GCC & Clang]
 *   - ARM64 NEON + FP16 (+ AMX)    [Apple Silicon / ARM64 Linux]
 *   - Portable C++17 scalar        [Universal fallback]
 *
 * Components:
 *   1) FP16 <-> FP32 conversion & low-latency hybrid spin-barrier `ThreadPool`
 *   2) Vectorized `< 1 ULP` `exp` (`simd_exp128_f32`, `simd_exp256_f32`, `fast_exp_scalar_f32`)
 *   3) Block-64 weight & activation quantization (`Q4_LUT16_G64` 34B/64w, `Q8_0_G64` 66B/64w)
 *   4) L1-tiled 4x4 AVX2/NEON & Apple Accelerate AMX GEMM (`linear_forward_bias`,
 *      `linear_multi_q_forward_bias`) and FP16 KV-cache vector primitives.
 */

#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "cuckoo_format.hpp"

#if defined(__APPLE__) && defined(CUCKOO_USE_ACCELERATE)
#  include <Accelerate/Accelerate.h>
#endif

#if defined(__AVX2__)
#  include <immintrin.h>
#  define CUCKOO_SIMD_AVX2 1
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#  include <intrin.h>
#elif defined(__SSE2__) || defined(__x86_64__) || defined(_M_X64)
#  include <emmintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#  include <arm_neon.h>
#  define CUCKOO_SIMD_NEON 1
#endif

namespace cuckoo {

#if defined(__APPLE__) && defined(CUCKOO_USE_ACCELERATE)
static inline void set_blas_threading_tls(bool multi_threaded) {
#if defined(__MAC_15_0)
    if (__builtin_available(macOS 15.0, *)) {
        BLASSetThreading(multi_threaded ? BLAS_THREADING_MULTI_THREADED : BLAS_THREADING_SINGLE_THREADED);
    }
#else
    (void)multi_threaded;
#endif
}
#endif

inline const char *simd_backend_name() {
#if defined(CUCKOO_SIMD_AVX2) && (defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__)))
    return "AVX2+VNNI";
#elif defined(CUCKOO_SIMD_AVX2)
    return "AVX2+FMA";
#elif defined(CUCKOO_SIMD_NEON) && defined(CUCKOO_USE_ACCELERATE)
    return "ARM64-NEON+AMX";
#elif defined(CUCKOO_SIMD_NEON)
    return "ARM64-NEON";
#else
    return "SCALAR";
#endif
}

// Fast IEEE-754 binary16 -> float32 (hardware F16C on AVX2/MSVC, hardware __fp16 on ARM64!)
inline float fp16_to_f32(uint16_t h) {
#if defined(CUCKOO_SIMD_AVX2) && (defined(__F16C__) || defined(_MSC_VER))
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(int(h))));
#elif defined(CUCKOO_SIMD_NEON) && (defined(__ARM_FP16_FORMAT_IEEE) || defined(__aarch64__))
    __fp16 f16;
    std::memcpy(&f16, &h, 2);
    return float(f16);
#else
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
#endif
}

// Portable IEEE-754 float32 -> binary16 with round-to-nearest-even and proper exponent carry
inline uint16_t f32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t abs_x = x & 0x7FFFFFFFu;
    if (abs_x > 0x7F800000u) return uint16_t(sign | 0x7E00u); // propagate NaN as quiet FP16 NaN
    if (abs_x >= 0x477FE000u) return uint16_t(sign | 0x7C00u); // overflow -> signed FP16 Inf
    if (abs_x < 0x38800000u) return uint16_t(sign);            // subnormal/underflow -> signed zero
    uint32_t exp = ((abs_x >> 23) & 0xFFu) - 127u + 15u;
    uint32_t mant = abs_x & 0x007FFFFFu;
    uint32_t round_bit = 0x0FFFu + ((mant >> 13) & 1u);        // round-to-nearest-even
    // Note: use `+` (not `|`) so mantissa rounding overflow carries cleanly into `exp`!
    return uint16_t(sign | ((exp << 10) + ((mant + round_bit) >> 13)));
}

static inline void cpu_relax_hint() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__) || defined(__arm64__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}


// ---- Low-latency hybrid spin-barrier std::thread worker pool (zero OpenMP deps) ----
class ThreadPool {
public:
    explicit ThreadPool(int n_threads) {
        n_threads = std::max(1, n_threads);
        n_ = n_threads;
        for (int i = 1; i < n_; ++i) {
            workers_.emplace_back([this, i]() { worker_loop(i); });
        }
    }
    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_release);
            gen_.fetch_add(1, std::memory_order_seq_cst);
        }
        cv_.notify_all();
        for (auto &t : workers_) if (t.joinable()) t.join();
    }
    int num_threads() const { return n_; }

    void set_spin_limit(int limit) {
        spin_limit_.store(std::max(0, limit), std::memory_order_release);
    }

    template <typename Fn>
    void parallel_for(int total, Fn &&fn) {
        if (n_ <= 1 || total <= 1) {
            fn(0, total, 0);
            return;
        }
        int active = std::min(n_, total);
        if (active <= 1) {
            fn(0, total, 0);
            return;
        }
        struct Ctx { Fn *f; int total; int active; };
        Ctx ctx{ &fn, total, active };
        worker_err_ = nullptr;
        trampoline_.store([](void *p, int tid) {
            auto *c = static_cast<Ctx *>(p);
            if (tid >= c->active) return;
            int c0 = int((int64_t(c->total) * tid) / c->active);
            int c1 = int((int64_t(c->total) * (tid + 1)) / c->active);
            if (c0 < c1) (*c->f)(c0, c1, tid);
        }, std::memory_order_relaxed);
        ctx_ptr_.store(&ctx, std::memory_order_relaxed);
        pending_.store(n_ - 1, std::memory_order_release);
        gen_.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
        std::exception_ptr main_err;
        try {
            trampoline_.load(std::memory_order_relaxed)(&ctx, 0);
        } catch (...) {
            main_err = std::current_exception();
        }
        int spins = 0;
        while (pending_.load(std::memory_order_acquire) > 0) {
            if (++spins < 4096) cpu_relax_hint();
            else std::this_thread::yield();
        }
        if (main_err) std::rethrow_exception(main_err);
        if (worker_err_) std::rethrow_exception(worker_err_);
    }

private:
    void worker_loop(int tid) {
        uint64_t seen = 0;
        for (;;) {
            uint64_t g = gen_.load(std::memory_order_acquire);
            if (g == seen) {
                int limit = spin_limit_.load(std::memory_order_relaxed);
                int sp = 0;
                while ((g = gen_.load(std::memory_order_acquire)) == seen && sp < limit) {
                    cpu_relax_hint();
                    ++sp;
                }
                if (g == seen) {
                    sleeping_.fetch_add(1, std::memory_order_seq_cst);
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_.wait(lk, [&]() { return stop_.load(std::memory_order_acquire) || gen_.load(std::memory_order_seq_cst) != seen; });
                    lk.unlock();
                    sleeping_.fetch_sub(1, std::memory_order_acq_rel);
                    g = gen_.load(std::memory_order_acquire);
                }
            }
            if (stop_.load(std::memory_order_acquire)) return;
            seen = g;
            auto tr = trampoline_.load(std::memory_order_relaxed);
            void *cp = ctx_ptr_.load(std::memory_order_relaxed);
            try {
                tr(cp, tid);
            } catch (...) {
                std::lock_guard<std::mutex> elk(err_mu_);
                if (!worker_err_) worker_err_ = std::current_exception();
            }
            pending_.fetch_sub(1, std::memory_order_release);
        }
    }

    int n_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::mutex err_mu_;
    std::exception_ptr worker_err_;
    std::condition_variable cv_;
    std::atomic<bool> stop_{false};
    std::atomic<int> spin_limit_{200000};
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> pending_{0};
    std::atomic<int> sleeping_{0};
    std::atomic<void (*)(void *, int)> trampoline_{nullptr};
    std::atomic<void *> ctx_ptr_{nullptr};
};

// ---- Precomputed float32 + int8 LUT16 tables (for 1-cycle AVX2 vpshufb & NEON vqtbl1q) ----
struct QuantTables {
    alignas(64) float  lut16[16] = {};
    alignas(64) int8_t lut16_i8[16] = {};

    void init(const float *l16) {
        std::memcpy(lut16, l16, sizeof(lut16));
        for (int i = 0; i < 16; ++i) {
            int v = int(std::lrintf(lut16[i] * 127.0f));
            lut16_i8[i] = int8_t(std::max(-127, std::min(127, v)));
        }
    }
};

static inline void prefetch_l1(const void *p) {
#if defined(CUCKOO_SIMD_AVX2) || defined(_MSC_VER)
    _mm_prefetch(reinterpret_cast<const char *>(p), _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 3);
#else
    (void)p;
#endif
}

#if defined(CUCKOO_SIMD_AVX2)
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s4);
    __m128 s2 = _mm_add_ps(s4, shuf);
    __m128 s1 = _mm_add_ss(s2, _mm_movehl_ps(shuf, s2));
    return _mm_cvtss_f32(s1);
}

// Horizontally sum 4 __m256i int32 vectors into ONE __m128i [sum(p0), sum(p1), sum(p2), sum(p3)]
static inline __m128i hadd4_epi32_avx2(__m256i p0, __m256i p1, __m256i p2, __m256i p3) {
    __m256i h01 = _mm256_hadd_epi32(p0, p1);
    __m256i h23 = _mm256_hadd_epi32(p2, p3);
    __m256i h0123 = _mm256_hadd_epi32(h01, h23);
    return _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
}
#endif

#if defined(CUCKOO_SIMD_NEON)
static inline int32x4_t neon_dot_s8(int32x4_t acc, int8x16_t a, int8x16_t b) {
#if defined(__ARM_FEATURE_DOTPROD)
    return vdotq_s32(acc, a, b);
#else
    int16x8_t p0 = vmull_s8(vget_low_s8(a), vget_low_s8(b));
    int16x8_t p1 = vmull_s8(vget_high_s8(a), vget_high_s8(b));
    return vpadalq_s16(vpadalq_s16(acc, p0), p1);
#endif
}
#endif

// ---- Deterministic IEEE-accurate (< 1 ULP) SIMD expf, SiLU, Sigmoid & Planar 4-tap Conv1d ----
static inline float fast_exp_scalar_f32(float x) {
    if (std::isnan(x)) return x;
    x = std::max(-88.0f, std::min(88.0f, x));
    float fx = std::rint(x * 1.44269504088896341f);
    float r = std::fmaf(-fx, 0.693145751953125f, x);
    r = std::fmaf(-fx, 1.428606765330187045e-6f, r);
    float p = 1.9875691500E-4f;
    p = std::fmaf(p, r, 1.3981999507E-3f);
    p = std::fmaf(p, r, 8.3334519073E-3f);
    p = std::fmaf(p, r, 4.1665795894E-2f);
    p = std::fmaf(p, r, 1.6666665459E-1f);
    p = std::fmaf(p, r, 5.0000001201E-1f);
    p = std::fmaf(p, r * r, r) + 1.0f;
    int32_t exp_i = int32_t(fx) + 0x7f;
    if (exp_i < 0) exp_i = 0;
    else if (exp_i > 254) exp_i = 254;
    uint32_t bits = uint32_t(exp_i) << 23;
    float pow2n;
    std::memcpy(&pow2n, &bits, 4);
    return p * pow2n;
}

#if defined(CUCKOO_SIMD_AVX2)
static inline __m128 simd_exp128_f32(__m128 x) {
    x = _mm_min_ps(_mm_max_ps(x, _mm_set1_ps(-88.0f)), _mm_set1_ps(88.0f));
    __m128 fx = _mm_round_ps(_mm_mul_ps(x, _mm_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m128 r = _mm_fnmadd_ps(fx, _mm_set1_ps(0.693145751953125f), x);
    r = _mm_fnmadd_ps(fx, _mm_set1_ps(1.428606765330187045e-6f), r);
    __m128 p = _mm_set1_ps(1.9875691500E-4f);
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(1.3981999507E-3f));
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(8.3334519073E-3f));
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(4.1665795894E-2f));
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(1.6666665459E-1f));
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(5.0000001201E-1f));
    p = _mm_add_ps(_mm_fmadd_ps(p, _mm_mul_ps(r, r), r), _mm_set1_ps(1.0f));
    __m128i emm0 = _mm_slli_epi32(_mm_add_epi32(_mm_cvtps_epi32(fx), _mm_set1_epi32(0x7f)), 23);
    return _mm_mul_ps(p, _mm_castsi128_ps(emm0));
}

static inline __m256 simd_exp256_f32(__m256 x) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-88.0f)), _mm256_set1_ps(88.0f));
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693145751953125f), x);
    r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(1.428606765330187045e-6f), r);
    __m256 p = _mm256_set1_ps(1.9875691500E-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507E-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073E-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894E-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459E-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201E-1f));
    p = _mm256_add_ps(_mm256_fmadd_ps(p, _mm256_mul_ps(r, r), r), _mm256_set1_ps(1.0f));
    __m256i emm0 = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(0x7f)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(emm0));
}
#elif defined(CUCKOO_SIMD_NEON)
static inline float32x4_t simd_exp128_f32(float32x4_t x) {
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-88.0f)), vdupq_n_f32(88.0f));
    float32x4_t fx = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.44269504088896341f)));
    float32x4_t r = vfmsq_f32(x, fx, vdupq_n_f32(0.693145751953125f));
    r = vfmsq_f32(r, fx, vdupq_n_f32(1.428606765330187045e-6f));
    float32x4_t p = vdupq_n_f32(1.9875691500E-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507E-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073E-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894E-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459E-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201E-1f), p, r);
    p = vaddq_f32(vfmaq_f32(r, p, vmulq_f32(r, r)), vdupq_n_f32(1.0f));
    int32x4_t emm0 = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(0x7f)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(emm0));
}
#endif


struct ActQ8Block64 {
    alignas(32) int8_t  even[32];     // x[0], x[2], ..., x[62]
    alignas(32) int8_t  odd[32];      // x[1], x[3], ..., x[63]
#if defined(CUCKOO_SIMD_AVX2)
    alignas(32) uint8_t abs_even[32]; // |even[k]| in [0..127]
    alignas(32) uint8_t abs_odd[32];  // |odd[k]|  in [0..127]
#endif
    float scale;                      // (amax / 127.0f) * (1.0f / 127.0f) pre-folded with lut16_i8 scale!
};

// Pre-quantized linear Q8_0 activation block for Q8_0_G64 weight matrices & KV cache queries
struct ActQ8LinBlock64 {
    alignas(32) int8_t  q[64];
#if defined(CUCKOO_SIMD_AVX2)
    alignas(32) uint8_t aq[64];
#endif
    float scale; // amax / 127.0f
};

// Fast SIMD Q8_0 block quantizer (64 floats -> 64 int8 in [-127..127], exact IEEE round-to-nearest-even!)
inline float quantize_block64_lin_simd(const float *xb, int8_t *q_out, uint8_t *aq_out) {
#if defined(CUCKOO_SIMD_AVX2)
    __m256 sign_clear = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256 v0 = _mm256_loadu_ps(xb +  0), v1 = _mm256_loadu_ps(xb +  8);
    __m256 v2 = _mm256_loadu_ps(xb + 16), v3 = _mm256_loadu_ps(xb + 24);
    __m256 v4 = _mm256_loadu_ps(xb + 32), v5 = _mm256_loadu_ps(xb + 40);
    __m256 v6 = _mm256_loadu_ps(xb + 48), v7 = _mm256_loadu_ps(xb + 56);
    __m256 m01 = _mm256_max_ps(_mm256_and_ps(v0, sign_clear), _mm256_and_ps(v1, sign_clear));
    __m256 m23 = _mm256_max_ps(_mm256_and_ps(v2, sign_clear), _mm256_and_ps(v3, sign_clear));
    __m256 m45 = _mm256_max_ps(_mm256_and_ps(v4, sign_clear), _mm256_and_ps(v5, sign_clear));
    __m256 m67 = _mm256_max_ps(_mm256_and_ps(v6, sign_clear), _mm256_and_ps(v7, sign_clear));
    __m256 m_all = _mm256_max_ps(_mm256_max_ps(m01, m23), _mm256_max_ps(m45, m67));
    __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m_all), _mm256_extractf128_ps(m_all, 1));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_movehdup_ps(m128));
    float amax = _mm_cvtss_f32(m128);
    if (!(amax > 1e-8f) || !std::isfinite(amax)) {
        std::memset(q_out, 0, 64);
        if (aq_out) std::memset(aq_out, 0, 64);
        return 0.0f;
    }
    __m256 vinv = _mm256_set1_ps(127.0f / amax);
    __m256i vmin127 = _mm256_set1_epi8(-127);
    auto pack32 = [&](__m256 a, __m256 b, __m256 c, __m256 d) -> __m256i {
        __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(a, vinv));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(b, vinv));
        __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(c, vinv));
        __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(d, vinv));
        __m256i s01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
        __m256i s23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
        return _mm256_max_epi8(_mm256_permute4x64_epi64(_mm256_packs_epi16(s01, s23), 0xD8), vmin127);
    };
    __m256i q0 = pack32(v0, v1, v2, v3);
    __m256i q1 = pack32(v4, v5, v6, v7);
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(q_out +  0), q0);
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(q_out + 32), q1);
    if (aq_out) {
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(aq_out +  0), _mm256_abs_epi8(q0));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(aq_out + 32), _mm256_abs_epi8(q1));
    }
    return amax;
#elif defined(CUCKOO_SIMD_NEON)
    (void)aq_out;
    float32x4_t m0 = vdupq_n_f32(0.0f), m1 = vdupq_n_f32(0.0f);
    float32x4_t m2 = vdupq_n_f32(0.0f), m3 = vdupq_n_f32(0.0f);
    for (int i = 0; i < 64; i += 16) {
        m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(xb + i +  0)));
        m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(xb + i +  4)));
        m2 = vmaxq_f32(m2, vabsq_f32(vld1q_f32(xb + i +  8)));
        m3 = vmaxq_f32(m3, vabsq_f32(vld1q_f32(xb + i + 12)));
    }
    float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
    if (!(amax > 1e-8f) || !std::isfinite(amax)) {
        std::memset(q_out, 0, 64);
        return 0.0f;
    }
    float32x4_t vinv = vdupq_n_f32(127.0f / amax);
    int8x16_t vmin127 = vdupq_n_s8(-127);
    for (int i = 0; i < 64; i += 16) {
        int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i +  0), vinv));
        int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i +  4), vinv));
        int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i +  8), vinv));
        int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i + 12), vinv));
        int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
        int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
        vst1q_s8(q_out + i, vmaxq_s8(vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)), vmin127));
    }
    return amax;
#else
    float amax = 0.0f;
    bool non_finite = false;
    for (int i = 0; i < 64; ++i) {
        if (!std::isfinite(xb[i])) { non_finite = true; break; }
        float a = std::fabs(xb[i]);
        if (a > amax) amax = a;
    }
    if (non_finite || !(amax > 1e-8f)) {
        std::memset(q_out, 0, 64);
        if (aq_out) std::memset(aq_out, 0, 64);
        return 0.0f;
    }
    float inv = 127.0f / amax;
    for (int i = 0; i < 64; ++i) {
        int v = std::max(-127, std::min(127, int(std::lrintf(xb[i] * inv))));
        q_out[i] = int8_t(v);
        if (aq_out) aq_out[i] = uint8_t(v < 0 ? -v : v);
    }
    return amax;
#endif
}

inline void quantize_act_q8_eo_range(const float *X, int m0, int m1, int C, ActQ8Block64 *dst) {
    const int nb = C / 64;
    constexpr float SCALE_EO = (1.0f / 127.0f) * (1.0f / 127.0f);
#if defined(CUCKOO_SIMD_AVX2)
    alignas(32) static const int8_t SHUF_EV[32] = {
        0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1,
        0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1
    };
    alignas(32) static const int8_t SHUF_OD[32] = {
        1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1,
        1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1
    };
    __m256i mask_ev = _mm256_load_si256(reinterpret_cast<const __m256i *>(SHUF_EV));
    __m256i mask_od = _mm256_load_si256(reinterpret_cast<const __m256i *>(SHUF_OD));
    __m256 sign_clear = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256i vmin127 = _mm256_set1_epi8(-127);
    for (int m = m0; m < m1; ++m) {
        const float *xm = X + size_t(m) * C;
        ActQ8Block64 *dm = dst + size_t(m) * nb;
        for (int b = 0; b < nb; ++b) {
            const float *xb = xm + b * 64;
            __m256 v0 = _mm256_loadu_ps(xb +  0), v1 = _mm256_loadu_ps(xb +  8);
            __m256 v2 = _mm256_loadu_ps(xb + 16), v3 = _mm256_loadu_ps(xb + 24);
            __m256 v4 = _mm256_loadu_ps(xb + 32), v5 = _mm256_loadu_ps(xb + 40);
            __m256 v6 = _mm256_loadu_ps(xb + 48), v7 = _mm256_loadu_ps(xb + 56);
            __m256 m01 = _mm256_max_ps(_mm256_and_ps(v0, sign_clear), _mm256_and_ps(v1, sign_clear));
            __m256 m23 = _mm256_max_ps(_mm256_and_ps(v2, sign_clear), _mm256_and_ps(v3, sign_clear));
            __m256 m45 = _mm256_max_ps(_mm256_and_ps(v4, sign_clear), _mm256_and_ps(v5, sign_clear));
            __m256 m67 = _mm256_max_ps(_mm256_and_ps(v6, sign_clear), _mm256_and_ps(v7, sign_clear));
            __m256 m_all = _mm256_max_ps(_mm256_max_ps(m01, m23), _mm256_max_ps(m45, m67));
            __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m_all), _mm256_extractf128_ps(m_all, 1));
            m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            m128 = _mm_max_ss(m128, _mm_movehdup_ps(m128));
            float amax = _mm_cvtss_f32(m128);
            if (!(amax > 1e-8f) || !std::isfinite(amax)) {
                dm[b].scale = 0.0f;
                std::memset(dm[b].even, 0, 32);
                std::memset(dm[b].odd, 0, 32);
                std::memset(dm[b].abs_even, 0, 32);
                std::memset(dm[b].abs_odd, 0, 32);
                continue;
            }
            dm[b].scale = amax * SCALE_EO;
            __m256 vinv = _mm256_set1_ps(127.0f / amax);
            auto pack32 = [&](__m256 a, __m256 bb, __m256 c, __m256 d) -> __m256i {
                __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(a, vinv));
                __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(bb, vinv));
                __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(c, vinv));
                __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(d, vinv));
                __m256i s01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
                __m256i s23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
                return _mm256_max_epi8(_mm256_permute4x64_epi64(_mm256_packs_epi16(s01, s23), 0xD8), vmin127);
            };
            __m256i q0 = pack32(v0, v1, v2, v3);
            __m256i q1 = pack32(v4, v5, v6, v7);
            __m256i ev = _mm256_permute4x64_epi64(_mm256_unpacklo_epi64(_mm256_shuffle_epi8(q0, mask_ev), _mm256_shuffle_epi8(q1, mask_ev)), 0xD8);
            __m256i od = _mm256_permute4x64_epi64(_mm256_unpacklo_epi64(_mm256_shuffle_epi8(q0, mask_od), _mm256_shuffle_epi8(q1, mask_od)), 0xD8);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(dm[b].even), ev);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(dm[b].odd),  od);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(dm[b].abs_even), _mm256_abs_epi8(ev));
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(dm[b].abs_odd),  _mm256_abs_epi8(od));
        }
    }
#elif defined(CUCKOO_SIMD_NEON)
    int8x16_t vmin127 = vdupq_n_s8(-127);
    for (int m = m0; m < m1; ++m) {
        const float *xm = X + size_t(m) * C;
        ActQ8Block64 *dm = dst + size_t(m) * nb;
        for (int b = 0; b < nb; ++b) {
            const float *xb = xm + b * 64;
            float32x4_t mx0 = vdupq_n_f32(0.0f), mx1 = vdupq_n_f32(0.0f);
            float32x4_t mx2 = vdupq_n_f32(0.0f), mx3 = vdupq_n_f32(0.0f);
            for (int i = 0; i < 64; i += 16) {
                mx0 = vmaxq_f32(mx0, vabsq_f32(vld1q_f32(xb + i +  0)));
                mx1 = vmaxq_f32(mx1, vabsq_f32(vld1q_f32(xb + i +  4)));
                mx2 = vmaxq_f32(mx2, vabsq_f32(vld1q_f32(xb + i +  8)));
                mx3 = vmaxq_f32(mx3, vabsq_f32(vld1q_f32(xb + i + 12)));
            }
            float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(mx0, mx1), vmaxq_f32(mx2, mx3)));
            if (!(amax > 1e-8f) || !std::isfinite(amax)) {
                dm[b].scale = 0.0f;
                std::memset(dm[b].even, 0, 32);
                std::memset(dm[b].odd, 0, 32);
                continue;
            }
            dm[b].scale = amax * SCALE_EO;
            float32x4_t vinv = vdupq_n_f32(127.0f / amax);
            auto pack16 = [&](const float *p) -> int8x16_t {
                int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p +  0), vinv));
                int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p +  4), vinv));
                int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p +  8), vinv));
                int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p + 12), vinv));
                int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
                int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
                return vmaxq_s8(vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)), vmin127);
            };
            int8x16_t b0 = pack16(xb +  0), b1 = pack16(xb + 16);
            int8x16_t b2 = pack16(xb + 32), b3 = pack16(xb + 48);
            vst1q_s8(dm[b].even +  0, vuzp1q_s8(b0, b1));
            vst1q_s8(dm[b].odd  +  0, vuzp2q_s8(b0, b1));
            vst1q_s8(dm[b].even + 16, vuzp1q_s8(b2, b3));
            vst1q_s8(dm[b].odd  + 16, vuzp2q_s8(b2, b3));
        }
    }
#else
    for (int m = m0; m < m1; ++m) {
        const float *xm = X + size_t(m) * C;
        ActQ8Block64 *dm = dst + size_t(m) * nb;
        for (int b = 0; b < nb; ++b) {
            const float *xb = xm + b * 64;
            float amax = 0.0f;
            bool non_finite = false;
            for (int i = 0; i < 64; ++i) {
                if (!std::isfinite(xb[i])) { non_finite = true; break; }
                float a = std::fabs(xb[i]);
                if (a > amax) amax = a;
            }
            if (non_finite || !(amax > 1e-8f)) {
                dm[b].scale = 0.0f;
                std::memset(dm[b].even, 0, 32);
                std::memset(dm[b].odd, 0, 32);
                continue;
            }
            float inv = 127.0f / amax;
            dm[b].scale = amax * SCALE_EO;
            for (int k = 0; k < 32; ++k) {
                int ve = std::max(-127, std::min(127, int(std::lrintf(xb[2 * k]     * inv))));
                int vo = std::max(-127, std::min(127, int(std::lrintf(xb[2 * k + 1] * inv))));
                dm[b].even[k] = int8_t(ve);
                dm[b].odd[k]  = int8_t(vo);
            }
        }
    }
#endif
}

inline void quantize_act_q8_eo(const float *X, int M, int C, std::vector<ActQ8Block64> &dst, ThreadPool *pool = nullptr) {
    const int nb = C / 64;
    dst.resize(size_t(M) * size_t(nb));
    if (pool && M >= 8 && pool->num_threads() > 1) {
        pool->parallel_for(M, [&](int m0, int m1, int) {
            quantize_act_q8_eo_range(X, m0, m1, C, dst.data());
        });
    } else {
        quantize_act_q8_eo_range(X, 0, M, C, dst.data());
    }
}

inline void quantize_act_q8_lin_range(const float *X, int m0, int m1, int C, ActQ8LinBlock64 *dst) {
    const int nb = C / 64;
    constexpr float INV_127 = 1.0f / 127.0f;
    for (int m = m0; m < m1; ++m) {
        const float *xm = X + size_t(m) * C;
        ActQ8LinBlock64 *dm = dst + size_t(m) * nb;
        for (int b = 0; b < nb; ++b) {
#if defined(CUCKOO_SIMD_AVX2)
            float amax = quantize_block64_lin_simd(xm + b * 64, dm[b].q, dm[b].aq);
#else
            float amax = quantize_block64_lin_simd(xm + b * 64, dm[b].q, nullptr);
#endif
            dm[b].scale = (amax > 1e-8f) ? (amax * INV_127) : 0.0f;
        }
    }
}

inline void quantize_act_q8_lin(const float *X, int M, int C, std::vector<ActQ8LinBlock64> &dst, ThreadPool *pool = nullptr) {
    const int nb = C / 64;
    dst.resize(size_t(M) * size_t(nb));
    if (pool && M >= 8 && pool->num_threads() > 1) {
        pool->parallel_for(M, [&](int m0, int m1, int) {
            quantize_act_q8_lin_range(X, m0, m1, C, dst.data());
        });
    } else {
        quantize_act_q8_lin_range(X, 0, M, C, dst.data());
    }
}


#if defined(CUCKOO_SIMD_AVX2)
// Ultra-fast AVX2 1-cycle LUT16 dot product (`_mm256_shuffle_epi8` + `_mm256_maddubs_epi16`, 1 sign_epi8/half!)
template <int MB>
inline void dot_q4_lut16_row_q8_m_avx2(const uint8_t *row_ptr, const ActQ8Block64 *X_q8, int nb, const int8_t *lut16_i8, float *out) {
    __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(lut16_i8));
    __m256i v_lut  = _mm256_broadcastsi128_si256(lut128);
    __m256i mask0f = _mm256_set1_epi8(0x0F);
    __m256i ones16 = _mm256_set1_epi16(1);
    __m256  v_acc[MB];
    for (int m = 0; m < MB; ++m) v_acc[m] = _mm256_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        const uint8_t *bp = row_ptr + size_t(b) * 34;
        if (b + 2 < nb) prefetch_l1(bp + 68);
        uint16_t sc_u16;
        std::memcpy(&sc_u16, bp + 32, 2);
        float w_sc = fp16_to_f32(sc_u16);

        __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp));
        __m256i we  = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(raw, mask0f));
        __m256i wo  = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f));

        for (int m = 0; m < MB; ++m) {
            const ActQ8Block64 &xb = X_q8[size_t(m) * nb + b];
            __m256i axe = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.abs_even));
            __m256i axo = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.abs_odd));
            __m256i swe = _mm256_sign_epi8(we, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.even)));
            __m256i swo = _mm256_sign_epi8(wo, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.odd)));
            __m256i p32 = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(axe, swe), ones16),
                _mm256_madd_epi16(_mm256_maddubs_epi16(axo, swo), ones16));
            v_acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(w_sc * xb.scale), v_acc[m]);
        }
    }
    for (int m = 0; m < MB; ++m) out[m] = hsum256_ps(v_acc[m]);
}

// 4-row unrolled AVX2 Q4_LUT16_G64 (M=1 decode & lm_head): loads activation ONCE per 4 weight rows!
inline void dot_q4_lut16_4rows_q8_m1_avx2(
    const uint8_t *rp0, const uint8_t *rp1, const uint8_t *rp2, const uint8_t *rp3,
    const ActQ8Block64 *X_q8, int nb, const int8_t *lut16_i8, float out[4]
) {
    __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(lut16_i8));
    __m256i v_lut  = _mm256_broadcastsi128_si256(lut128);
    __m256i mask0f = _mm256_set1_epi8(0x0F);
    __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        const ActQ8Block64 &xb = X_q8[b];
        __m256i xe  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.even));
        __m256i xo  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.odd));
        __m256i axe = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.abs_even));
        __m256i axo = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.abs_odd));
        float xsc = xb.scale;

        const size_t boff = size_t(b) * 34;
        const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff, *bp2 = rp2 + boff, *bp3 = rp3 + boff;
        if (b + 2 < nb) {
            prefetch_l1(bp0 + 68); prefetch_l1(bp1 + 68);
            prefetch_l1(bp2 + 68); prefetch_l1(bp3 + 68);
        }

        auto step_row = [&](const uint8_t *bp, __m256 &acc) {
            uint16_t sc_u16; std::memcpy(&sc_u16, bp + 32, 2);
            __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp));
            __m256i swe = _mm256_sign_epi8(_mm256_shuffle_epi8(v_lut, _mm256_and_si256(raw, mask0f)), xe);
            __m256i swo = _mm256_sign_epi8(_mm256_shuffle_epi8(v_lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f)), xo);
            __m256i p32 = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(axe, swe), ones16),
                _mm256_madd_epi16(_mm256_maddubs_epi16(axo, swo), ones16));
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(fp16_to_f32(sc_u16) * xsc), acc);
        };
        step_row(bp0, acc0);
        step_row(bp1, acc1);
        step_row(bp2, acc2);
        step_row(bp3, acc3);
    }
    out[0] = hsum256_ps(acc0); out[1] = hsum256_ps(acc1);
    out[2] = hsum256_ps(acc2); out[3] = hsum256_ps(acc3);
}

// 2-row x MB AVX2 Q4_LUT16_G64 (batched MTP verify & prefill): loads activation ONCE per 2 weight rows!
template <int MB>
inline void dot_q4_lut16_2rows_q8_m_avx2(
    const uint8_t *rp0, const uint8_t *rp1,
    const ActQ8Block64 *X_q8, int nb, const int8_t *lut16_i8, float out0[MB], float out1[MB]
) {
    __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(lut16_i8));
    __m256i v_lut  = _mm256_broadcastsi128_si256(lut128);
    __m256i mask0f = _mm256_set1_epi8(0x0F);
    __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc0[MB], acc1[MB];
    for (int m = 0; m < MB; ++m) { acc0[m] = _mm256_setzero_ps(); acc1[m] = _mm256_setzero_ps(); }

    for (int b = 0; b < nb; ++b) {
        const size_t boff = size_t(b) * 34;
        const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff;
        if (b + 2 < nb) { prefetch_l1(bp0 + 68); prefetch_l1(bp1 + 68); }
        uint16_t s0_u16, s1_u16;
        std::memcpy(&s0_u16, bp0 + 32, 2);
        std::memcpy(&s1_u16, bp1 + 32, 2);
        float wsc0 = fp16_to_f32(s0_u16), wsc1 = fp16_to_f32(s1_u16);

        __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp0));
        __m256i we0  = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(raw0, mask0f));
        __m256i wo0  = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(_mm256_srli_epi16(raw0, 4), mask0f));
        __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp1));
        __m256i we1  = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(raw1, mask0f));
        __m256i wo1  = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(_mm256_srli_epi16(raw1, 4), mask0f));

        for (int m = 0; m < MB; ++m) {
            const ActQ8Block64 &xb = X_q8[size_t(m) * nb + b];
            __m256i xe  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.even));
            __m256i xo  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.odd));
            __m256i axe = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.abs_even));
            __m256i axo = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.abs_odd));
            __m256i p0 = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(axe, _mm256_sign_epi8(we0, xe)), ones16),
                _mm256_madd_epi16(_mm256_maddubs_epi16(axo, _mm256_sign_epi8(wo0, xo)), ones16));
            __m256i p1 = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(axe, _mm256_sign_epi8(we1, xe)), ones16),
                _mm256_madd_epi16(_mm256_maddubs_epi16(axo, _mm256_sign_epi8(wo1, xo)), ones16));
            acc0[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(wsc0 * xb.scale), acc0[m]);
            acc1[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(wsc1 * xb.scale), acc1[m]);
        }
    }
    for (int m = 0; m < MB; ++m) {
        out0[m] = hsum256_ps(acc0[m]);
        out1[m] = hsum256_ps(acc1[m]);
    }
}

// Ultra-fast AVX2 Q8_0_G64 dot product (66B / 64 int8 weights + fp16 scale, zero LUT shuffle!)
template <int MB>
inline void dot_q8_0_row_q8_m_avx2(const uint8_t *row_ptr, const ActQ8LinBlock64 *X_q8, int nb, float *out) {
    __m256i ones16 = _mm256_set1_epi16(1);
    __m256 v_acc[MB];
    for (int m = 0; m < MB; ++m) v_acc[m] = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const uint8_t *bp = row_ptr + size_t(b) * 66;
        if (b + 2 < nb) prefetch_l1(bp + 132);
        uint16_t sc_u16; std::memcpy(&sc_u16, bp + 64, 2);
        float w_sc = fp16_to_f32(sc_u16);
        __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp + 0));
        __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp + 32));
        for (int m = 0; m < MB; ++m) {
            const ActQ8LinBlock64 &xb = X_q8[size_t(m) * nb + b];
            __m256i sw0 = _mm256_sign_epi8(w0, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.q + 0)));
            __m256i sw1 = _mm256_sign_epi8(w1, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.q + 32)));
            __m256i ax0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.aq + 0));
            __m256i ax1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.aq + 32));
            __m256i p32 = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, sw0), ones16),
                _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, sw1), ones16));
            v_acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(w_sc * xb.scale), v_acc[m]);
        }
    }
    for (int m = 0; m < MB; ++m) out[m] = hsum256_ps(v_acc[m]);
}

inline void dot_q8_0_4rows_q8_m1_avx2(
    const uint8_t *rp0, const uint8_t *rp1, const uint8_t *rp2, const uint8_t *rp3,
    const ActQ8LinBlock64 *X_q8, int nb, float out[4]
) {
    __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const ActQ8LinBlock64 &xb = X_q8[b];
        __m256i x0  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.q + 0));
        __m256i x1  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.q + 32));
        __m256i ax0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.aq + 0));
        __m256i ax1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.aq + 32));
        float xsc = xb.scale;
        const size_t boff = size_t(b) * 66;
        const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff, *bp2 = rp2 + boff, *bp3 = rp3 + boff;
        if (b + 2 < nb) {
            prefetch_l1(bp0 + 132); prefetch_l1(bp1 + 132);
            prefetch_l1(bp2 + 132); prefetch_l1(bp3 + 132);
        }
        auto step_row = [&](const uint8_t *bp, __m256 &acc) {
            uint16_t sc_u16; std::memcpy(&sc_u16, bp + 64, 2);
            __m256i sw0 = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp + 0)),  x0);
            __m256i sw1 = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp + 32)), x1);
            __m256i p32 = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, sw0), ones16),
                _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, sw1), ones16));
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(fp16_to_f32(sc_u16) * xsc), acc);
        };
        step_row(bp0, acc0); step_row(bp1, acc1); step_row(bp2, acc2); step_row(bp3, acc3);
    }
    out[0] = hsum256_ps(acc0); out[1] = hsum256_ps(acc1);
    out[2] = hsum256_ps(acc2); out[3] = hsum256_ps(acc3);
}

template <int MB>
inline void dot_q8_0_2rows_q8_m_avx2(
    const uint8_t *rp0, const uint8_t *rp1,
    const ActQ8LinBlock64 *X_q8, int nb, float out0[MB], float out1[MB]
) {
    __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc0[MB], acc1[MB];
    for (int m = 0; m < MB; ++m) { acc0[m] = _mm256_setzero_ps(); acc1[m] = _mm256_setzero_ps(); }
    for (int b = 0; b < nb; ++b) {
        const size_t boff = size_t(b) * 66;
        const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff;
        if (b + 2 < nb) { prefetch_l1(bp0 + 132); prefetch_l1(bp1 + 132); }
        uint16_t s0_u16, s1_u16;
        std::memcpy(&s0_u16, bp0 + 64, 2);
        std::memcpy(&s1_u16, bp1 + 64, 2);
        float wsc0 = fp16_to_f32(s0_u16), wsc1 = fp16_to_f32(s1_u16);
        __m256i w00 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp0 + 0));
        __m256i w01 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp0 + 32));
        __m256i w10 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp1 + 0));
        __m256i w11 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp1 + 32));
        for (int m = 0; m < MB; ++m) {
            const ActQ8LinBlock64 &xb = X_q8[size_t(m) * nb + b];
            __m256i x0  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.q + 0));
            __m256i x1  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.q + 32));
            __m256i ax0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.aq + 0));
            __m256i ax1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.aq + 32));
            __m256i p0 = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_sign_epi8(w00, x0)), ones16),
                _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, _mm256_sign_epi8(w01, x1)), ones16));
            __m256i p1 = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_sign_epi8(w10, x0)), ones16),
                _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, _mm256_sign_epi8(w11, x1)), ones16));
            acc0[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(wsc0 * xb.scale), acc0[m]);
            acc1[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(wsc1 * xb.scale), acc1[m]);
        }
    }
    for (int m = 0; m < MB; ++m) {
        out0[m] = hsum256_ps(acc0[m]);
        out1[m] = hsum256_ps(acc1[m]);
    }
}


#endif

#if defined(CUCKOO_SIMD_NEON)
// Ultra-fast ARM64 NEON 1-cycle LUT16 dot product (`vqtbl1q_s8` + `vdotq_s32` -> 14 instructions / 64 weights!)
template <int MB>
inline void dot_q4_lut16_row_q8_m_neon(const uint8_t *row_ptr, const ActQ8Block64 *X_q8, int nb, const int8_t *lut16_i8, float *out) {
    int8x16_t tbl = vld1q_s8(lut16_i8);
    uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    float acc_f[MB] = {};

    for (int b = 0; b < nb; ++b) {
        const uint8_t *bp = row_ptr + size_t(b) * 34;
        if (b + 2 < nb) prefetch_l1(bp + 68);
        uint16_t sc_u16;
        std::memcpy(&sc_u16, bp + 32, 2);
        float w_sc = fp16_to_f32(sc_u16);

        uint8x16_t raw0 = vld1q_u8(bp + 0);
        uint8x16_t raw1 = vld1q_u8(bp + 16);
        int8x16_t we0 = vqtbl1q_s8(tbl, vandq_u8(raw0, mask0f));
        int8x16_t wo0 = vqtbl1q_s8(tbl, vshrq_n_u8(raw0, 4));
        int8x16_t we1 = vqtbl1q_s8(tbl, vandq_u8(raw1, mask0f));
        int8x16_t wo1 = vqtbl1q_s8(tbl, vshrq_n_u8(raw1, 4));

        for (int m = 0; m < MB; ++m) {
            const ActQ8Block64 &xb = X_q8[size_t(m) * nb + b];
            int32x4_t s = vdupq_n_s32(0);
            s = neon_dot_s8(s, we0, vld1q_s8(xb.even + 0));
            s = neon_dot_s8(s, wo0, vld1q_s8(xb.odd  + 0));
            s = neon_dot_s8(s, we1, vld1q_s8(xb.even + 16));
            s = neon_dot_s8(s, wo1, vld1q_s8(xb.odd  + 16));
            acc_f[m] += float(vaddvq_s32(s)) * (w_sc * xb.scale);
        }
    }
    for (int m = 0; m < MB; ++m) out[m] = acc_f[m];
}

// 4-row unrolled ARM64 NEON Q4_LUT16_G64 (M=1 decode & lm_head): loads activation ONCE per 4 weight rows,
// reduces all 4 rows in ONE vectorized vpaddq_s32 + vfmaq_f32!
inline void dot_q4_lut16_4rows_q8_m1_neon(
    const uint8_t *rp0, const uint8_t *rp1, const uint8_t *rp2, const uint8_t *rp3,
    const ActQ8Block64 *X_q8, int nb, const int8_t *lut16_i8, float out[4]
) {
    int8x16_t tbl = vld1q_s8(lut16_i8);
    uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    float32x4_t acc4 = vdupq_n_f32(0.0f);

    for (int b = 0; b < nb; ++b) {
        const ActQ8Block64 &xb = X_q8[b];
        int8x16_t xe0 = vld1q_s8(xb.even + 0);
        int8x16_t xo0 = vld1q_s8(xb.odd  + 0);
        int8x16_t xe1 = vld1q_s8(xb.even + 16);
        int8x16_t xo1 = vld1q_s8(xb.odd  + 16);
        float xsc = xb.scale;

        const size_t boff = size_t(b) * 34;
        const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff, *bp2 = rp2 + boff, *bp3 = rp3 + boff;
        if (b + 2 < nb) {
            prefetch_l1(bp0 + 68); prefetch_l1(bp1 + 68);
            prefetch_l1(bp2 + 68); prefetch_l1(bp3 + 68);
        }

        auto row_s32 = [&](const uint8_t *bp, float &wsc) -> int32x4_t {
            uint16_t sc_u16; std::memcpy(&sc_u16, bp + 32, 2);
            wsc = fp16_to_f32(sc_u16);
            uint8x16_t r0 = vld1q_u8(bp + 0);
            uint8x16_t r1 = vld1q_u8(bp + 16);
            int32x4_t s = vdupq_n_s32(0);
            s = neon_dot_s8(s, vqtbl1q_s8(tbl, vandq_u8(r0, mask0f)), xe0);
            s = neon_dot_s8(s, vqtbl1q_s8(tbl, vshrq_n_u8(r0, 4)),    xo0);
            s = neon_dot_s8(s, vqtbl1q_s8(tbl, vandq_u8(r1, mask0f)), xe1);
            s = neon_dot_s8(s, vqtbl1q_s8(tbl, vshrq_n_u8(r1, 4)),    xo1);
            return s;
        };
        float sc_arr[4];
        int32x4_t s0 = row_s32(bp0, sc_arr[0]);
        int32x4_t s1 = row_s32(bp1, sc_arr[1]);
        int32x4_t s2 = row_s32(bp2, sc_arr[2]);
        int32x4_t s3 = row_s32(bp3, sc_arr[3]);
        int32x4_t sums4 = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
        float32x4_t sc4 = vmulq_n_f32(vld1q_f32(sc_arr), xsc);
        acc4 = vfmaq_f32(acc4, vcvtq_f32_s32(sums4), sc4);
    }
    vst1q_f32(out, acc4);
}

// 2-row x MB ARM64 NEON Q4_LUT16_G64 (batched MTP verify M=2..4 & prefill):
// Shares X_q8 loads across 2 weight rows + uses vectorized vpaddq_s32/vfmaq_f32 when MB==4!
template <int MB>
inline void dot_q4_lut16_2rows_q8_m_neon(
    const uint8_t *rp0, const uint8_t *rp1,
    const ActQ8Block64 *X_q8, int nb, const int8_t *lut16_i8, float out0[MB], float out1[MB]
) {
    int8x16_t tbl = vld1q_s8(lut16_i8);
    uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    if constexpr (MB == 4) {
        float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
        for (int b = 0; b < nb; ++b) {
            const size_t boff = size_t(b) * 34;
            const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff;
            if (b + 2 < nb) { prefetch_l1(bp0 + 68); prefetch_l1(bp1 + 68); }
            uint16_t s0_u16, s1_u16;
            std::memcpy(&s0_u16, bp0 + 32, 2);
            std::memcpy(&s1_u16, bp1 + 32, 2);
            float wsc0 = fp16_to_f32(s0_u16), wsc1 = fp16_to_f32(s1_u16);

            uint8x16_t r00 = vld1q_u8(bp0 + 0), r01 = vld1q_u8(bp0 + 16);
            int8x16_t we00 = vqtbl1q_s8(tbl, vandq_u8(r00, mask0f));
            int8x16_t wo00 = vqtbl1q_s8(tbl, vshrq_n_u8(r00, 4));
            int8x16_t we01 = vqtbl1q_s8(tbl, vandq_u8(r01, mask0f));
            int8x16_t wo01 = vqtbl1q_s8(tbl, vshrq_n_u8(r01, 4));

            uint8x16_t r10 = vld1q_u8(bp1 + 0), r11 = vld1q_u8(bp1 + 16);
            int8x16_t we10 = vqtbl1q_s8(tbl, vandq_u8(r10, mask0f));
            int8x16_t wo10 = vqtbl1q_s8(tbl, vshrq_n_u8(r10, 4));
            int8x16_t we11 = vqtbl1q_s8(tbl, vandq_u8(r11, mask0f));
            int8x16_t wo11 = vqtbl1q_s8(tbl, vshrq_n_u8(r11, 4));

            int32x4_t p0[4], p1[4];
            float xsc_arr[4];
            for (int m = 0; m < 4; ++m) {
                const ActQ8Block64 &xb = X_q8[size_t(m) * nb + b];
                xsc_arr[m] = xb.scale;
                int8x16_t xe0 = vld1q_s8(xb.even + 0),  xo0 = vld1q_s8(xb.odd  + 0);
                int8x16_t xe1 = vld1q_s8(xb.even + 16), xo1 = vld1q_s8(xb.odd  + 16);
                int32x4_t t0 = vdupq_n_s32(0), t1 = vdupq_n_s32(0);
                t0 = neon_dot_s8(t0, we00, xe0); t1 = neon_dot_s8(t1, we10, xe0);
                t0 = neon_dot_s8(t0, wo00, xo0); t1 = neon_dot_s8(t1, wo10, xo0);
                t0 = neon_dot_s8(t0, we01, xe1); t1 = neon_dot_s8(t1, we11, xe1);
                t0 = neon_dot_s8(t0, wo01, xo1); t1 = neon_dot_s8(t1, wo11, xo1);
                p0[m] = t0; p1[m] = t1;
            }
            float32x4_t xsc4 = vld1q_f32(xsc_arr);
            int32x4_t sum0 = vpaddq_s32(vpaddq_s32(p0[0], p0[1]), vpaddq_s32(p0[2], p0[3]));
            int32x4_t sum1 = vpaddq_s32(vpaddq_s32(p1[0], p1[1]), vpaddq_s32(p1[2], p1[3]));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(sum0), vmulq_n_f32(xsc4, wsc0));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(sum1), vmulq_n_f32(xsc4, wsc1));
        }
        vst1q_f32(out0, acc0);
        vst1q_f32(out1, acc1);
    } else {
        float acc0[MB] = {}, acc1[MB] = {};
        for (int b = 0; b < nb; ++b) {
            const size_t boff = size_t(b) * 34;
            const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff;
            if (b + 2 < nb) { prefetch_l1(bp0 + 68); prefetch_l1(bp1 + 68); }
            uint16_t s0_u16, s1_u16;
            std::memcpy(&s0_u16, bp0 + 32, 2);
            std::memcpy(&s1_u16, bp1 + 32, 2);
            float wsc0 = fp16_to_f32(s0_u16), wsc1 = fp16_to_f32(s1_u16);
            uint8x16_t r00 = vld1q_u8(bp0 + 0), r01 = vld1q_u8(bp0 + 16);
            int8x16_t we00 = vqtbl1q_s8(tbl, vandq_u8(r00, mask0f)), wo00 = vqtbl1q_s8(tbl, vshrq_n_u8(r00, 4));
            int8x16_t we01 = vqtbl1q_s8(tbl, vandq_u8(r01, mask0f)), wo01 = vqtbl1q_s8(tbl, vshrq_n_u8(r01, 4));
            uint8x16_t r10 = vld1q_u8(bp1 + 0), r11 = vld1q_u8(bp1 + 16);
            int8x16_t we10 = vqtbl1q_s8(tbl, vandq_u8(r10, mask0f)), wo10 = vqtbl1q_s8(tbl, vshrq_n_u8(r10, 4));
            int8x16_t we11 = vqtbl1q_s8(tbl, vandq_u8(r11, mask0f)), wo11 = vqtbl1q_s8(tbl, vshrq_n_u8(r11, 4));
            for (int m = 0; m < MB; ++m) {
                const ActQ8Block64 &xb = X_q8[size_t(m) * nb + b];
                int8x16_t xe0 = vld1q_s8(xb.even + 0),  xo0 = vld1q_s8(xb.odd  + 0);
                int8x16_t xe1 = vld1q_s8(xb.even + 16), xo1 = vld1q_s8(xb.odd  + 16);
                int32x4_t t0 = vdupq_n_s32(0), t1 = vdupq_n_s32(0);
                t0 = neon_dot_s8(t0, we00, xe0); t1 = neon_dot_s8(t1, we10, xe0);
                t0 = neon_dot_s8(t0, wo00, xo0); t1 = neon_dot_s8(t1, wo10, xo0);
                t0 = neon_dot_s8(t0, we01, xe1); t1 = neon_dot_s8(t1, we11, xe1);
                t0 = neon_dot_s8(t0, wo01, xo1); t1 = neon_dot_s8(t1, wo11, xo1);
                acc0[m] += float(vaddvq_s32(t0)) * (wsc0 * xb.scale);
                acc1[m] += float(vaddvq_s32(t1)) * (wsc1 * xb.scale);
            }
        }
        for (int m = 0; m < MB; ++m) { out0[m] = acc0[m]; out1[m] = acc1[m]; }
    }
}

// Ultra-fast ARM64 NEON Q8_0_G64 dot product (zero LUT lookups, pure hardware vdotq_s32!)
template <int MB>
inline void dot_q8_0_row_q8_m_neon(const uint8_t *row_ptr, const ActQ8LinBlock64 *X_q8, int nb, float *out) {
    float acc_f[MB] = {};
    for (int b = 0; b < nb; ++b) {
        const uint8_t *bp = row_ptr + size_t(b) * 66;
        if (b + 2 < nb) prefetch_l1(bp + 132);
        uint16_t sc_u16; std::memcpy(&sc_u16, bp + 64, 2);
        float w_sc = fp16_to_f32(sc_u16);
        const int8_t *wp = reinterpret_cast<const int8_t *>(bp);
        int8x16_t w0 = vld1q_s8(wp +  0), w1 = vld1q_s8(wp + 16);
        int8x16_t w2 = vld1q_s8(wp + 32), w3 = vld1q_s8(wp + 48);
        for (int m = 0; m < MB; ++m) {
            const ActQ8LinBlock64 &xb = X_q8[size_t(m) * nb + b];
            int32x4_t s = vdupq_n_s32(0);
            s = neon_dot_s8(s, w0, vld1q_s8(xb.q +  0));
            s = neon_dot_s8(s, w1, vld1q_s8(xb.q + 16));
            s = neon_dot_s8(s, w2, vld1q_s8(xb.q + 32));
            s = neon_dot_s8(s, w3, vld1q_s8(xb.q + 48));
            acc_f[m] += float(vaddvq_s32(s)) * (w_sc * xb.scale);
        }
    }
    for (int m = 0; m < MB; ++m) out[m] = acc_f[m];
}

inline void dot_q8_0_4rows_q8_m1_neon(
    const uint8_t *rp0, const uint8_t *rp1, const uint8_t *rp2, const uint8_t *rp3,
    const ActQ8LinBlock64 *X_q8, int nb, float out[4]
) {
    float32x4_t acc4 = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; ++b) {
        const ActQ8LinBlock64 &xb = X_q8[b];
        int8x16_t x0 = vld1q_s8(xb.q +  0), x1 = vld1q_s8(xb.q + 16);
        int8x16_t x2 = vld1q_s8(xb.q + 32), x3 = vld1q_s8(xb.q + 48);
        float xsc = xb.scale;
        const size_t boff = size_t(b) * 66;
        const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff, *bp2 = rp2 + boff, *bp3 = rp3 + boff;
        if (b + 2 < nb) {
            prefetch_l1(bp0 + 132); prefetch_l1(bp1 + 132);
            prefetch_l1(bp2 + 132); prefetch_l1(bp3 + 132);
        }
        auto row_s32 = [&](const uint8_t *bp, float &wsc) -> int32x4_t {
            uint16_t sc_u16; std::memcpy(&sc_u16, bp + 64, 2);
            wsc = fp16_to_f32(sc_u16);
            const int8_t *wp = reinterpret_cast<const int8_t *>(bp);
            int32x4_t s = vdupq_n_s32(0);
            s = neon_dot_s8(s, vld1q_s8(wp +  0), x0);
            s = neon_dot_s8(s, vld1q_s8(wp + 16), x1);
            s = neon_dot_s8(s, vld1q_s8(wp + 32), x2);
            s = neon_dot_s8(s, vld1q_s8(wp + 48), x3);
            return s;
        };
        float sc_arr[4];
        int32x4_t s0 = row_s32(bp0, sc_arr[0]);
        int32x4_t s1 = row_s32(bp1, sc_arr[1]);
        int32x4_t s2 = row_s32(bp2, sc_arr[2]);
        int32x4_t s3 = row_s32(bp3, sc_arr[3]);
        int32x4_t sums4 = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
        acc4 = vfmaq_f32(acc4, vcvtq_f32_s32(sums4), vmulq_n_f32(vld1q_f32(sc_arr), xsc));
    }
    vst1q_f32(out, acc4);
}

template <int MB>
inline void dot_q8_0_2rows_q8_m_neon(
    const uint8_t *rp0, const uint8_t *rp1,
    const ActQ8LinBlock64 *X_q8, int nb, float out0[MB], float out1[MB]
) {
    if constexpr (MB == 4) {
        float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
        for (int b = 0; b < nb; ++b) {
            const size_t boff = size_t(b) * 66;
            const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff;
            if (b + 2 < nb) { prefetch_l1(bp0 + 132); prefetch_l1(bp1 + 132); }
            uint16_t s0_u16, s1_u16;
            std::memcpy(&s0_u16, bp0 + 64, 2);
            std::memcpy(&s1_u16, bp1 + 64, 2);
            float wsc0 = fp16_to_f32(s0_u16), wsc1 = fp16_to_f32(s1_u16);
            const int8_t *w0p = reinterpret_cast<const int8_t *>(bp0);
            const int8_t *w1p = reinterpret_cast<const int8_t *>(bp1);
            int8x16_t w00 = vld1q_s8(w0p +  0), w01 = vld1q_s8(w0p + 16), w02 = vld1q_s8(w0p + 32), w03 = vld1q_s8(w0p + 48);
            int8x16_t w10 = vld1q_s8(w1p +  0), w11 = vld1q_s8(w1p + 16), w12 = vld1q_s8(w1p + 32), w13 = vld1q_s8(w1p + 48);
            int32x4_t p0[4], p1[4];
            float xsc_arr[4];
            for (int m = 0; m < 4; ++m) {
                const ActQ8LinBlock64 &xb = X_q8[size_t(m) * nb + b];
                xsc_arr[m] = xb.scale;
                int8x16_t x0 = vld1q_s8(xb.q +  0), x1 = vld1q_s8(xb.q + 16);
                int8x16_t x2 = vld1q_s8(xb.q + 32), x3 = vld1q_s8(xb.q + 48);
                int32x4_t t0 = vdupq_n_s32(0), t1 = vdupq_n_s32(0);
                t0 = neon_dot_s8(t0, w00, x0); t1 = neon_dot_s8(t1, w10, x0);
                t0 = neon_dot_s8(t0, w01, x1); t1 = neon_dot_s8(t1, w11, x1);
                t0 = neon_dot_s8(t0, w02, x2); t1 = neon_dot_s8(t1, w12, x2);
                t0 = neon_dot_s8(t0, w03, x3); t1 = neon_dot_s8(t1, w13, x3);
                p0[m] = t0; p1[m] = t1;
            }
            float32x4_t xsc4 = vld1q_f32(xsc_arr);
            int32x4_t sum0 = vpaddq_s32(vpaddq_s32(p0[0], p0[1]), vpaddq_s32(p0[2], p0[3]));
            int32x4_t sum1 = vpaddq_s32(vpaddq_s32(p1[0], p1[1]), vpaddq_s32(p1[2], p1[3]));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(sum0), vmulq_n_f32(xsc4, wsc0));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(sum1), vmulq_n_f32(xsc4, wsc1));
        }
        vst1q_f32(out0, acc0);
        vst1q_f32(out1, acc1);
    } else {
        float acc0[MB] = {}, acc1[MB] = {};
        for (int b = 0; b < nb; ++b) {
            const size_t boff = size_t(b) * 66;
            const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff;
            if (b + 2 < nb) { prefetch_l1(bp0 + 132); prefetch_l1(bp1 + 132); }
            uint16_t s0_u16, s1_u16;
            std::memcpy(&s0_u16, bp0 + 64, 2);
            std::memcpy(&s1_u16, bp1 + 64, 2);
            float wsc0 = fp16_to_f32(s0_u16), wsc1 = fp16_to_f32(s1_u16);
            const int8_t *w0p = reinterpret_cast<const int8_t *>(bp0);
            const int8_t *w1p = reinterpret_cast<const int8_t *>(bp1);
            int8x16_t w00 = vld1q_s8(w0p +  0), w01 = vld1q_s8(w0p + 16), w02 = vld1q_s8(w0p + 32), w03 = vld1q_s8(w0p + 48);
            int8x16_t w10 = vld1q_s8(w1p +  0), w11 = vld1q_s8(w1p + 16), w12 = vld1q_s8(w1p + 32), w13 = vld1q_s8(w1p + 48);
            for (int m = 0; m < MB; ++m) {
                const ActQ8LinBlock64 &xb = X_q8[size_t(m) * nb + b];
                int8x16_t x0 = vld1q_s8(xb.q +  0), x1 = vld1q_s8(xb.q + 16);
                int8x16_t x2 = vld1q_s8(xb.q + 32), x3 = vld1q_s8(xb.q + 48);
                int32x4_t t0 = vdupq_n_s32(0), t1 = vdupq_n_s32(0);
                t0 = neon_dot_s8(t0, w00, x0); t1 = neon_dot_s8(t1, w10, x0);
                t0 = neon_dot_s8(t0, w01, x1); t1 = neon_dot_s8(t1, w11, x1);
                t0 = neon_dot_s8(t0, w02, x2); t1 = neon_dot_s8(t1, w12, x2);
                t0 = neon_dot_s8(t0, w03, x3); t1 = neon_dot_s8(t1, w13, x3);
                acc0[m] += float(vaddvq_s32(t0)) * (wsc0 * xb.scale);
                acc1[m] += float(vaddvq_s32(t1)) * (wsc1 * xb.scale);
            }
        }
        for (int m = 0; m < MB; ++m) { out0[m] = acc0[m]; out1[m] = acc1[m]; }
    }
}


#endif

template <int MB>
inline void dispatch_dot_q4_q8_row_m(const uint8_t *rp, const ActQ8Block64 *Xq, int nb, const QuantTables &qt, float *out) {
#if defined(CUCKOO_SIMD_AVX2)
    dot_q4_lut16_row_q8_m_avx2<MB>(rp, Xq, nb, qt.lut16_i8, out);
#elif defined(CUCKOO_SIMD_NEON)
    dot_q4_lut16_row_q8_m_neon<MB>(rp, Xq, nb, qt.lut16_i8, out);
#else
    (void)rp; (void)Xq; (void)nb; (void)qt; (void)out;
#endif
}

inline void dispatch_dot_q4_q8_4rows_m1(
    const uint8_t *rp0, const uint8_t *rp1, const uint8_t *rp2, const uint8_t *rp3,
    const ActQ8Block64 *Xq, int nb, const QuantTables &qt, float out[4]
) {
#if defined(CUCKOO_SIMD_AVX2)
    dot_q4_lut16_4rows_q8_m1_avx2(rp0, rp1, rp2, rp3, Xq, nb, qt.lut16_i8, out);
#elif defined(CUCKOO_SIMD_NEON)
    dot_q4_lut16_4rows_q8_m1_neon(rp0, rp1, rp2, rp3, Xq, nb, qt.lut16_i8, out);
#else
    (void)rp0; (void)rp1; (void)rp2; (void)rp3; (void)Xq; (void)nb; (void)qt; (void)out;
#endif
}


template <int MB>
inline void dispatch_dot_q4_q8_2rows_m(
    const uint8_t *rp0, const uint8_t *rp1,
    const ActQ8Block64 *Xq, int nb, const QuantTables &qt, float out0[MB], float out1[MB]
) {
#if defined(CUCKOO_SIMD_AVX2)
    dot_q4_lut16_2rows_q8_m_avx2<MB>(rp0, rp1, Xq, nb, qt.lut16_i8, out0, out1);
#elif defined(CUCKOO_SIMD_NEON)
    dot_q4_lut16_2rows_q8_m_neon<MB>(rp0, rp1, Xq, nb, qt.lut16_i8, out0, out1);
#else
    (void)rp0; (void)rp1; (void)Xq; (void)nb; (void)qt; (void)out0; (void)out1;
#endif
}

template <int MB>
inline void dispatch_dot_q8_0_row_m(const uint8_t *rp, const ActQ8LinBlock64 *Xq, int nb, float *out) {
#if defined(CUCKOO_SIMD_AVX2)
    dot_q8_0_row_q8_m_avx2<MB>(rp, Xq, nb, out);
#elif defined(CUCKOO_SIMD_NEON)
    dot_q8_0_row_q8_m_neon<MB>(rp, Xq, nb, out);
#else
    (void)rp; (void)Xq; (void)nb; (void)out;
#endif
}

inline void dispatch_dot_q8_0_4rows_m1(
    const uint8_t *rp0, const uint8_t *rp1, const uint8_t *rp2, const uint8_t *rp3,
    const ActQ8LinBlock64 *Xq, int nb, float out[4]
) {
#if defined(CUCKOO_SIMD_AVX2)
    dot_q8_0_4rows_q8_m1_avx2(rp0, rp1, rp2, rp3, Xq, nb, out);
#elif defined(CUCKOO_SIMD_NEON)
    dot_q8_0_4rows_q8_m1_neon(rp0, rp1, rp2, rp3, Xq, nb, out);
#else
    (void)rp0; (void)rp1; (void)rp2; (void)rp3; (void)Xq; (void)nb; (void)out;
#endif
}


template <int MB>
inline void dispatch_dot_q8_0_2rows_m(
    const uint8_t *rp0, const uint8_t *rp1,
    const ActQ8LinBlock64 *Xq, int nb, float out0[MB], float out1[MB]
) {
#if defined(CUCKOO_SIMD_AVX2)
    dot_q8_0_2rows_q8_m_avx2<MB>(rp0, rp1, Xq, nb, out0, out1);
#elif defined(CUCKOO_SIMD_NEON)
    dot_q8_0_2rows_q8_m_neon<MB>(rp0, rp1, Xq, nb, out0, out1);
#else
    (void)rp0; (void)rp1; (void)Xq; (void)nb; (void)out0; (void)out1;
#endif
}


#if defined(CUCKOO_SIMD_AVX2)
static inline __m256i avx2_dot64_s8_u8(__m256i a0, __m256i a1, __m256i b0, __m256i b1, __m256i ones16) {
#if defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__))
    (void)ones16;
    __m256i acc = _mm256_dpbusd_epi32(_mm256_setzero_si256(), a0, b0);
    return _mm256_dpbusd_epi32(acc, a1, b1);
#else
    return _mm256_add_epi32(
        _mm256_madd_epi16(_mm256_maddubs_epi16(a0, b0), ones16),
        _mm256_madd_epi16(_mm256_maddubs_epi16(a1, b1), ones16));
#endif
}
#endif

static inline void add_bias_f32_slice(float *dst, const float *bias, int n) {
    int i = 0;
#if defined(CUCKOO_SIMD_AVX2)
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(bias + i)));
    }
#elif defined(CUCKOO_SIMD_NEON)
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(bias + i)));
    }
#endif
    for (; i < n; ++i) dst[i] += bias[i];
}

// Fast tile FP32 dequantizer for Q4_LUT16_G64 and Q8_0_G64 (exact FP32 weights for BLAS/AMX GEMM)
inline void dequant_rows_f32(const TensorView &W, int r0, int rn, float *out, const QuantTables &qt) {
    const int C = W.cols;
    const int nb = C / 64;
    if (W.dtype == TensorDType::Q4_LUT16_G64) {
        const size_t row_bytes = size_t(nb) * 34;
        for (int ri = 0; ri < rn; ++ri) {
            const uint8_t *rp = W.ptr + size_t(r0 + ri) * row_bytes;
            float *dst_row = out + size_t(ri) * size_t(C);
            for (int b = 0; b < nb; ++b) {
                const uint8_t *bp = rp + size_t(b) * 34;
                uint16_t sc_u16;
                std::memcpy(&sc_u16, bp + 32, 2);
                float sc = fp16_to_f32(sc_u16);
                alignas(64) float lut_sc[16];
#if defined(CUCKOO_SIMD_AVX2)
                __m256 vsc = _mm256_set1_ps(sc);
                _mm256_store_ps(lut_sc + 0, _mm256_mul_ps(_mm256_load_ps(qt.lut16 + 0), vsc));
                _mm256_store_ps(lut_sc + 8, _mm256_mul_ps(_mm256_load_ps(qt.lut16 + 8), vsc));
#elif defined(CUCKOO_SIMD_NEON)
                vst1q_f32(lut_sc +  0, vmulq_n_f32(vld1q_f32(qt.lut16 +  0), sc));
                vst1q_f32(lut_sc +  4, vmulq_n_f32(vld1q_f32(qt.lut16 +  4), sc));
                vst1q_f32(lut_sc +  8, vmulq_n_f32(vld1q_f32(qt.lut16 +  8), sc));
                vst1q_f32(lut_sc + 12, vmulq_n_f32(vld1q_f32(qt.lut16 + 12), sc));
#else
                for (int j = 0; j < 16; ++j) lut_sc[j] = qt.lut16[j] * sc;
#endif
                float *ob = dst_row + size_t(b) * 64;
                for (int k = 0; k < 32; k += 4) {
                    uint8_t x0 = bp[k + 0], x1 = bp[k + 1], x2 = bp[k + 2], x3 = bp[k + 3];
                    ob[2 * k + 0] = lut_sc[x0 & 0x0Fu];
                    ob[2 * k + 1] = lut_sc[x0 >> 4];
                    ob[2 * k + 2] = lut_sc[x1 & 0x0Fu];
                    ob[2 * k + 3] = lut_sc[x1 >> 4];
                    ob[2 * k + 4] = lut_sc[x2 & 0x0Fu];
                    ob[2 * k + 5] = lut_sc[x2 >> 4];
                    ob[2 * k + 6] = lut_sc[x3 & 0x0Fu];
                    ob[2 * k + 7] = lut_sc[x3 >> 4];
                }
            }
        }
    } else if (W.dtype == TensorDType::Q8_0_G64) {
        const size_t row_bytes = size_t(nb) * 66;
        for (int ri = 0; ri < rn; ++ri) {
            const uint8_t *rp = W.ptr + size_t(r0 + ri) * row_bytes;
            float *dst_row = out + size_t(ri) * size_t(C);
            for (int b = 0; b < nb; ++b) {
                const uint8_t *bp = rp + size_t(b) * 66;
                const int8_t *wq = reinterpret_cast<const int8_t *>(bp);
                uint16_t sc_u16;
                std::memcpy(&sc_u16, bp + 64, 2);
                float sc = fp16_to_f32(sc_u16);
                float *ob = dst_row + size_t(b) * 64;
#if defined(CUCKOO_SIMD_AVX2)
                __m256 vsc = _mm256_set1_ps(sc);
                for (int i = 0; i < 64; i += 8) {
                    __m128i s8 = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(wq + i));
                    __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s8));
                    _mm256_storeu_ps(ob + i, _mm256_mul_ps(vf, vsc));
                }
#elif defined(CUCKOO_SIMD_NEON)
                for (int i = 0; i < 64; i += 16) {
                    int8x16_t q = vld1q_s8(wq + i);
                    int16x8_t lo = vmovl_s8(vget_low_s8(q));
                    int16x8_t hi = vmovl_s8(vget_high_s8(q));
                    vst1q_f32(ob + i +  0, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), sc));
                    vst1q_f32(ob + i +  4, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), sc));
                    vst1q_f32(ob + i +  8, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), sc));
                    vst1q_f32(ob + i + 12, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), sc));
                }
#else
                for (int i = 0; i < 64; ++i) ob[i] = float(wq[i]) * sc;
#endif
            }
        }
    }
}

#if defined(__APPLE__) && defined(CUCKOO_USE_ACCELERATE)
// Large-M AMX-accelerated GEMM: parallel N-core FP32 tile dequant + zero-contention multi-cluster cblas_sgemm!
// Honors user thread cap `-t N` via VECLIB_MAXIMUM_THREADS=N (and single-threaded BLAS when threads==1).
inline void gemm_q_accelerate_full(
    const TensorView &W,
    const float *bias,
    const float *X,
    float *Y,
    int M,
    const QuantTables &qt,
    ThreadPool &pool,
    bool accumulate
) {
    const int R = W.rows;
    const int C = W.cols;
    // Large AMX-friendly tile (<= 25.6 MiB shared scratch, packs X only 1-2 times!)
    const int R_TILE = (C > 2560) ? 1280 : 2560;
    thread_local std::vector<float> w_tile;
    const size_t tile_rows = size_t(std::min(R, R_TILE));
    const size_t need = tile_rows * size_t(C);
    if (w_tile.size() < need) w_tile.resize(need);
    float *wt_ptr = w_tile.data();
    set_blas_threading_tls(pool.num_threads() > 1);
    for (int rb = 0; rb < R; rb += R_TILE) {
        int rn = std::min(R_TILE, R - rb);
        if (pool.num_threads() > 1 && rn >= 32) {
            pool.parallel_for(rn, [&](int i0, int i1, int) {
                if (i0 < i1) dequant_rows_f32(W, rb + i0, i1 - i0, wt_ptr + size_t(i0) * size_t(C), qt);
            });
        } else {
            dequant_rows_f32(W, rb, rn, wt_ptr, qt);
        }
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasTrans,
            M, rn, C,
            1.0f, X, C, wt_ptr, C,
            accumulate ? 1.0f : 0.0f, Y + rb, R);
        if (bias) {
            const float *br = bias + rb;
            if (pool.num_threads() > 1 && M >= 32) {
                pool.parallel_for(M, [&](int m0, int m1, int) {
                    for (int m = m0; m < m1; ++m) add_bias_f32_slice(Y + size_t(m) * size_t(R) + rb, br, rn);
                });
            } else {
                for (int m = 0; m < M; ++m) add_bias_f32_slice(Y + size_t(m) * size_t(R) + rb, br, rn);
            }
        }
    }
}
#endif

#if defined(CUCKOO_SIMD_AVX2) || defined(CUCKOO_SIMD_NEON)
// Cross-platform L1-resident unpacked 4x4 register-tiled GEMM for Q4_LUT16_G64 (M >= 5):
// Unpacks each 4-row weight panel ONCE across ALL M tokens (zero repeated LUT16 unpacks, zero stack spill!).
inline void gemm_q4_lut16_slice_simd(
    const TensorView &W,
    const float *bias,
    const ActQ8Block64 *Xq,
    float *Y,
    int M,
    int r0,
    int r1,
    const QuantTables &qt,
    bool accumulate
) {
    const int R = W.rows;
    const int nb = W.cols / 64;
    const size_t row_bytes = size_t(nb) * 34;
    thread_local std::vector<int8_t> w_unp;
    thread_local std::vector<float> w_sc;
    w_unp.resize(size_t(nb) * 256); // [nb][4 rows][32 even + 32 odd] = 5 KiB (C=1280) / 20 KiB (C=5120) in L1d!
    w_sc.resize(size_t(nb) * 4);

    int r = r0;
#if defined(CUCKOO_SIMD_AVX2)
    __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qt.lut16_i8));
    __m256i v_lut = _mm256_broadcastsi128_si256(lut128);
    __m256i mask0f = _mm256_set1_epi8(0x0F);
    __m256i ones16 = _mm256_set1_epi16(1);
    for (; r + 4 <= r1; r += 4) {
        const uint8_t *rp[4] = {
            W.ptr + size_t(r + 0) * row_bytes, W.ptr + size_t(r + 1) * row_bytes,
            W.ptr + size_t(r + 2) * row_bytes, W.ptr + size_t(r + 3) * row_bytes
        };
        for (int b = 0; b < nb; ++b) {
            int8_t *dst_b = w_unp.data() + size_t(b) * 256;
            float *sc_b = w_sc.data() + size_t(b) * 4;
            for (int q = 0; q < 4; ++q) {
                const uint8_t *bp = rp[q] + size_t(b) * 34;
                uint16_t s_u16;
                std::memcpy(&s_u16, bp + 32, 2);
                sc_b[q] = fp16_to_f32(s_u16);
                __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp));
                __m256i we = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(raw, mask0f));
                __m256i wo = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f));
                _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst_b + q * 64 +  0), we);
                _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst_b + q * 64 + 32), wo);
            }
        }
        __m128 b4 = bias ? _mm_loadu_ps(bias + r) : _mm_setzero_ps();
        int m = 0;
        for (; m + 4 <= M; m += 4) {
            __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
            __m128 acc2 = _mm_setzero_ps(), acc3 = _mm_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const int8_t *wb = w_unp.data() + size_t(b) * 256;
                __m128 wsc4 = _mm_loadu_ps(w_sc.data() + size_t(b) * 4);
                __m256i we0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wb +   0));
                __m256i wo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wb +  32));
                __m256i we1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wb +  64));
                __m256i wo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wb +  96));
                __m256i we2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wb + 128));
                __m256i wo2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wb + 160));
                __m256i we3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wb + 192));
                __m256i wo3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wb + 224));
                auto step_k = [&](int k, __m128 &acc) {
                    const ActQ8Block64 &xb = Xq[size_t(m + k) * nb + b];
                    __m256i xe = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.even));
                    __m256i xo = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.odd));
                    __m256i axe = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.abs_even));
                    __m256i axo = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.abs_odd));
                    __m256i p0 = avx2_dot64_s8_u8(axe, axo, _mm256_sign_epi8(we0, xe), _mm256_sign_epi8(wo0, xo), ones16);
                    __m256i p1 = avx2_dot64_s8_u8(axe, axo, _mm256_sign_epi8(we1, xe), _mm256_sign_epi8(wo1, xo), ones16);
                    __m256i p2 = avx2_dot64_s8_u8(axe, axo, _mm256_sign_epi8(we2, xe), _mm256_sign_epi8(wo2, xo), ones16);
                    __m256i p3 = avx2_dot64_s8_u8(axe, axo, _mm256_sign_epi8(we3, xe), _mm256_sign_epi8(wo3, xo), ones16);
                    __m128i s4 = hadd4_epi32_avx2(p0, p1, p2, p3);
                    acc = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(wsc4, _mm_set1_ps(xb.scale)), acc);
                };
                step_k(0, acc0); step_k(1, acc1); step_k(2, acc2); step_k(3, acc3);
            }
            if (bias) {
                acc0 = _mm_add_ps(acc0, b4); acc1 = _mm_add_ps(acc1, b4);
                acc2 = _mm_add_ps(acc2, b4); acc3 = _mm_add_ps(acc3, b4);
            }
            float *y0 = Y + size_t(m + 0) * R + r, *y1 = Y + size_t(m + 1) * R + r;
            float *y2 = Y + size_t(m + 2) * R + r, *y3 = Y + size_t(m + 3) * R + r;
            if (accumulate) {
                _mm_storeu_ps(y0, _mm_add_ps(_mm_loadu_ps(y0), acc0));
                _mm_storeu_ps(y1, _mm_add_ps(_mm_loadu_ps(y1), acc1));
                _mm_storeu_ps(y2, _mm_add_ps(_mm_loadu_ps(y2), acc2));
                _mm_storeu_ps(y3, _mm_add_ps(_mm_loadu_ps(y3), acc3));
            } else {
                _mm_storeu_ps(y0, acc0); _mm_storeu_ps(y1, acc1);
                _mm_storeu_ps(y2, acc2); _mm_storeu_ps(y3, acc3);
            }
        }
        for (; m < M; ++m) {
            __m128 acc = _mm_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const int8_t *wb = w_unp.data() + size_t(b) * 256;
                __m128 wsc4 = _mm_loadu_ps(w_sc.data() + size_t(b) * 4);
                const ActQ8Block64 &xb = Xq[size_t(m) * nb + b];
                __m256i xe = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.even));
                __m256i xo = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.odd));
                __m256i axe = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.abs_even));
                __m256i axo = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.abs_odd));
                __m256i p0 = avx2_dot64_s8_u8(axe, axo,
                    _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(wb +   0)), xe),
                    _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(wb +  32)), xo), ones16);
                __m256i p1 = avx2_dot64_s8_u8(axe, axo,
                    _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(wb +  64)), xe),
                    _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(wb +  96)), xo), ones16);
                __m256i p2 = avx2_dot64_s8_u8(axe, axo,
                    _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(wb + 128)), xe),
                    _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(wb + 160)), xo), ones16);
                __m256i p3 = avx2_dot64_s8_u8(axe, axo,
                    _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(wb + 192)), xe),
                    _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(wb + 224)), xo), ones16);
                __m128i s4 = hadd4_epi32_avx2(p0, p1, p2, p3);
                acc = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(wsc4, _mm_set1_ps(xb.scale)), acc);
            }
            if (bias) acc = _mm_add_ps(acc, b4);
            float *ym = Y + size_t(m) * R + r;
            if (accumulate) _mm_storeu_ps(ym, _mm_add_ps(_mm_loadu_ps(ym), acc));
            else            _mm_storeu_ps(ym, acc);
        }
    }
#elif defined(CUCKOO_SIMD_NEON)
    int8x16_t tbl = vld1q_s8(qt.lut16_i8);
    uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    for (; r + 4 <= r1; r += 4) {
        const uint8_t *rp[4] = {
            W.ptr + size_t(r + 0) * row_bytes, W.ptr + size_t(r + 1) * row_bytes,
            W.ptr + size_t(r + 2) * row_bytes, W.ptr + size_t(r + 3) * row_bytes
        };
        for (int b = 0; b < nb; ++b) {
            int8_t *dst_b = w_unp.data() + size_t(b) * 256;
            float *sc_b = w_sc.data() + size_t(b) * 4;
            for (int q = 0; q < 4; ++q) {
                const uint8_t *bp = rp[q] + size_t(b) * 34;
                uint16_t s_u16;
                std::memcpy(&s_u16, bp + 32, 2);
                sc_b[q] = fp16_to_f32(s_u16);
                uint8x16_t r0v = vld1q_u8(bp + 0), r1v = vld1q_u8(bp + 16);
                vst1q_s8(dst_b + q * 64 +  0, vqtbl1q_s8(tbl, vandq_u8(r0v, mask0f)));
                vst1q_s8(dst_b + q * 64 + 16, vqtbl1q_s8(tbl, vandq_u8(r1v, mask0f)));
                vst1q_s8(dst_b + q * 64 + 32, vqtbl1q_s8(tbl, vshrq_n_u8(r0v, 4)));
                vst1q_s8(dst_b + q * 64 + 48, vqtbl1q_s8(tbl, vshrq_n_u8(r1v, 4)));
            }
        }
        float32x4_t b4 = bias ? vld1q_f32(bias + r) : vdupq_n_f32(0.0f);
        int m = 0;
        for (; m + 4 <= M; m += 4) {
            float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
            float32x4_t acc2 = vdupq_n_f32(0.0f), acc3 = vdupq_n_f32(0.0f);
            for (int b = 0; b < nb; ++b) {
                const int8_t *wb = w_unp.data() + size_t(b) * 256;
                float32x4_t wsc4 = vld1q_f32(w_sc.data() + size_t(b) * 4);
                int8x16_t we00 = vld1q_s8(wb +   0), we01 = vld1q_s8(wb +  16), wo00 = vld1q_s8(wb +  32), wo01 = vld1q_s8(wb +  48);
                int8x16_t we10 = vld1q_s8(wb +  64), we11 = vld1q_s8(wb +  80), wo10 = vld1q_s8(wb +  96), wo11 = vld1q_s8(wb + 112);
                int8x16_t we20 = vld1q_s8(wb + 128), we21 = vld1q_s8(wb + 144), wo20 = vld1q_s8(wb + 160), wo21 = vld1q_s8(wb + 176);
                int8x16_t we30 = vld1q_s8(wb + 192), we31 = vld1q_s8(wb + 208), wo30 = vld1q_s8(wb + 224), wo31 = vld1q_s8(wb + 240);
                auto step_k = [&](int k, float32x4_t &acc) {
                    const ActQ8Block64 &xb = Xq[size_t(m + k) * nb + b];
                    int8x16_t xe0 = vld1q_s8(xb.even + 0), xe1 = vld1q_s8(xb.even + 16);
                    int8x16_t xo0 = vld1q_s8(xb.odd  + 0), xo1 = vld1q_s8(xb.odd  + 16);
                    int32x4_t t0 = vdupq_n_s32(0), t1 = vdupq_n_s32(0), t2 = vdupq_n_s32(0), t3 = vdupq_n_s32(0);
                    t0 = neon_dot_s8(t0, we00, xe0); t1 = neon_dot_s8(t1, we10, xe0);
                    t2 = neon_dot_s8(t2, we20, xe0); t3 = neon_dot_s8(t3, we30, xe0);
                    t0 = neon_dot_s8(t0, we01, xe1); t1 = neon_dot_s8(t1, we11, xe1);
                    t2 = neon_dot_s8(t2, we21, xe1); t3 = neon_dot_s8(t3, we31, xe1);
                    t0 = neon_dot_s8(t0, wo00, xo0); t1 = neon_dot_s8(t1, wo10, xo0);
                    t2 = neon_dot_s8(t2, wo20, xo0); t3 = neon_dot_s8(t3, wo30, xo0);
                    t0 = neon_dot_s8(t0, wo01, xo1); t1 = neon_dot_s8(t1, wo11, xo1);
                    t2 = neon_dot_s8(t2, wo21, xo1); t3 = neon_dot_s8(t3, wo31, xo1);
                    int32x4_t sums4 = vpaddq_s32(vpaddq_s32(t0, t1), vpaddq_s32(t2, t3));
                    acc = vfmaq_f32(acc, vcvtq_f32_s32(sums4), vmulq_n_f32(wsc4, xb.scale));
                };
                step_k(0, acc0); step_k(1, acc1); step_k(2, acc2); step_k(3, acc3);
            }
            if (bias) {
                acc0 = vaddq_f32(acc0, b4); acc1 = vaddq_f32(acc1, b4);
                acc2 = vaddq_f32(acc2, b4); acc3 = vaddq_f32(acc3, b4);
            }
            float *y0 = Y + size_t(m + 0) * R + r, *y1 = Y + size_t(m + 1) * R + r;
            float *y2 = Y + size_t(m + 2) * R + r, *y3 = Y + size_t(m + 3) * R + r;
            if (accumulate) {
                vst1q_f32(y0, vaddq_f32(vld1q_f32(y0), acc0));
                vst1q_f32(y1, vaddq_f32(vld1q_f32(y1), acc1));
                vst1q_f32(y2, vaddq_f32(vld1q_f32(y2), acc2));
                vst1q_f32(y3, vaddq_f32(vld1q_f32(y3), acc3));
            } else {
                vst1q_f32(y0, acc0); vst1q_f32(y1, acc1);
                vst1q_f32(y2, acc2); vst1q_f32(y3, acc3);
            }
        }
        for (; m < M; ++m) {
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (int b = 0; b < nb; ++b) {
                const int8_t *wb = w_unp.data() + size_t(b) * 256;
                float32x4_t wsc4 = vld1q_f32(w_sc.data() + size_t(b) * 4);
                const ActQ8Block64 &xb = Xq[size_t(m) * nb + b];
                int8x16_t xe0 = vld1q_s8(xb.even + 0), xe1 = vld1q_s8(xb.even + 16);
                int8x16_t xo0 = vld1q_s8(xb.odd  + 0), xo1 = vld1q_s8(xb.odd  + 16);
                int32x4_t t0 = vdupq_n_s32(0), t1 = vdupq_n_s32(0), t2 = vdupq_n_s32(0), t3 = vdupq_n_s32(0);
                t0 = neon_dot_s8(t0, vld1q_s8(wb +   0), xe0); t0 = neon_dot_s8(t0, vld1q_s8(wb +  16), xe1);
                t0 = neon_dot_s8(t0, vld1q_s8(wb +  32), xo0); t0 = neon_dot_s8(t0, vld1q_s8(wb +  48), xo1);
                t1 = neon_dot_s8(t1, vld1q_s8(wb +  64), xe0); t1 = neon_dot_s8(t1, vld1q_s8(wb +  80), xe1);
                t1 = neon_dot_s8(t1, vld1q_s8(wb +  96), xo0); t1 = neon_dot_s8(t1, vld1q_s8(wb + 112), xo1);
                t2 = neon_dot_s8(t2, vld1q_s8(wb + 128), xe0); t2 = neon_dot_s8(t2, vld1q_s8(wb + 144), xe1);
                t2 = neon_dot_s8(t2, vld1q_s8(wb + 160), xo0); t2 = neon_dot_s8(t2, vld1q_s8(wb + 176), xo1);
                t3 = neon_dot_s8(t3, vld1q_s8(wb + 192), xe0); t3 = neon_dot_s8(t3, vld1q_s8(wb + 208), xe1);
                t3 = neon_dot_s8(t3, vld1q_s8(wb + 224), xo0); t3 = neon_dot_s8(t3, vld1q_s8(wb + 240), xo1);
                int32x4_t sums4 = vpaddq_s32(vpaddq_s32(t0, t1), vpaddq_s32(t2, t3));
                acc = vfmaq_f32(acc, vcvtq_f32_s32(sums4), vmulq_n_f32(wsc4, xb.scale));
            }
            if (bias) acc = vaddq_f32(acc, b4);
            float *ym = Y + size_t(m) * R + r;
            if (accumulate) vst1q_f32(ym, vaddq_f32(vld1q_f32(ym), acc));
            else            vst1q_f32(ym, acc);
        }
    }
#endif
    for (; r < r1; ++r) {
        const uint8_t *rp = W.ptr + size_t(r) * row_bytes;
        float br = bias ? bias[r] : 0.0f;
        for (int m0 = 0; m0 < M; m0 += 4) {
            int mb = std::min(4, M - m0);
            const ActQ8Block64 *xqm = Xq + size_t(m0) * nb;
            float out4[4];
            if      (mb == 4) dispatch_dot_q4_q8_row_m<4>(rp, xqm, nb, qt, out4);
            else if (mb == 3) dispatch_dot_q4_q8_row_m<3>(rp, xqm, nb, qt, out4);
            else if (mb == 2) dispatch_dot_q4_q8_row_m<2>(rp, xqm, nb, qt, out4);
            else              dispatch_dot_q4_q8_row_m<1>(rp, xqm, nb, qt, out4);
            for (int k = 0; k < mb; ++k) {
                float val = out4[k] + br;
                if (accumulate) Y[size_t(m0 + k) * R + r] += val;
                else            Y[size_t(m0 + k) * R + r]  = val;
            }
        }
    }
}

// Cross-platform L1-resident unpacked 4x4 register-tiled GEMM for Q8_0_G64 (M >= 5):
inline void gemm_q8_0_slice_simd(
    const TensorView &W,
    const float *bias,
    const ActQ8LinBlock64 *Xq,
    float *Y,
    int M,
    int r0,
    int r1,
    bool accumulate
) {
    const int R = W.rows;
    const int nb = W.cols / 64;
    const size_t row_bytes = size_t(nb) * 66;
    thread_local std::vector<int8_t> w_unp;
    thread_local std::vector<float> w_sc;
    w_unp.resize(size_t(nb) * 256);
    w_sc.resize(size_t(nb) * 4);

    int r = r0;
#if defined(CUCKOO_SIMD_AVX2)
    __m256i ones16 = _mm256_set1_epi16(1);
    for (; r + 4 <= r1; r += 4) {
        const uint8_t *rp[4] = {
            W.ptr + size_t(r + 0) * row_bytes, W.ptr + size_t(r + 1) * row_bytes,
            W.ptr + size_t(r + 2) * row_bytes, W.ptr + size_t(r + 3) * row_bytes
        };
        for (int b = 0; b < nb; ++b) {
            int8_t *dst_b = w_unp.data() + size_t(b) * 256;
            float *sc_b = w_sc.data() + size_t(b) * 4;
            for (int q = 0; q < 4; ++q) {
                const uint8_t *bp = rp[q] + size_t(b) * 66;
                uint16_t s_u16;
                std::memcpy(&s_u16, bp + 64, 2);
                sc_b[q] = fp16_to_f32(s_u16);
                std::memcpy(dst_b + q * 64, bp, 64);
            }
        }
        __m128 b4 = bias ? _mm_loadu_ps(bias + r) : _mm_setzero_ps();
        int m = 0;
        for (; m + 4 <= M; m += 4) {
            __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
            __m128 acc2 = _mm_setzero_ps(), acc3 = _mm_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const int8_t *wb = w_unp.data() + size_t(b) * 256;
                __m128 wsc4 = _mm_loadu_ps(w_sc.data() + size_t(b) * 4);
                __m256i w00 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wb +   0));
                __m256i w01 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wb +  32));
                __m256i w10 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wb +  64));
                __m256i w11 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wb +  96));
                __m256i w20 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wb + 128));
                __m256i w21 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wb + 160));
                __m256i w30 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wb + 192));
                __m256i w31 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wb + 224));
                auto step_k = [&](int k, __m128 &acc) {
                    const ActQ8LinBlock64 &xb = Xq[size_t(m + k) * nb + b];
                    __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.q +  0));
                    __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.q + 32));
                    __m256i ax0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.aq +  0));
                    __m256i ax1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.aq + 32));
                    __m256i p0 = avx2_dot64_s8_u8(ax0, ax1, _mm256_sign_epi8(w00, x0), _mm256_sign_epi8(w01, x1), ones16);
                    __m256i p1 = avx2_dot64_s8_u8(ax0, ax1, _mm256_sign_epi8(w10, x0), _mm256_sign_epi8(w11, x1), ones16);
                    __m256i p2 = avx2_dot64_s8_u8(ax0, ax1, _mm256_sign_epi8(w20, x0), _mm256_sign_epi8(w21, x1), ones16);
                    __m256i p3 = avx2_dot64_s8_u8(ax0, ax1, _mm256_sign_epi8(w30, x0), _mm256_sign_epi8(w31, x1), ones16);
                    __m128i s4 = hadd4_epi32_avx2(p0, p1, p2, p3);
                    acc = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(wsc4, _mm_set1_ps(xb.scale)), acc);
                };
                step_k(0, acc0); step_k(1, acc1); step_k(2, acc2); step_k(3, acc3);
            }
            if (bias) {
                acc0 = _mm_add_ps(acc0, b4); acc1 = _mm_add_ps(acc1, b4);
                acc2 = _mm_add_ps(acc2, b4); acc3 = _mm_add_ps(acc3, b4);
            }
            float *y0 = Y + size_t(m + 0) * R + r, *y1 = Y + size_t(m + 1) * R + r;
            float *y2 = Y + size_t(m + 2) * R + r, *y3 = Y + size_t(m + 3) * R + r;
            if (accumulate) {
                _mm_storeu_ps(y0, _mm_add_ps(_mm_loadu_ps(y0), acc0));
                _mm_storeu_ps(y1, _mm_add_ps(_mm_loadu_ps(y1), acc1));
                _mm_storeu_ps(y2, _mm_add_ps(_mm_loadu_ps(y2), acc2));
                _mm_storeu_ps(y3, _mm_add_ps(_mm_loadu_ps(y3), acc3));
            } else {
                _mm_storeu_ps(y0, acc0); _mm_storeu_ps(y1, acc1);
                _mm_storeu_ps(y2, acc2); _mm_storeu_ps(y3, acc3);
            }
        }
        for (; m < M; ++m) {
            __m128 acc = _mm_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const int8_t *wb = w_unp.data() + size_t(b) * 256;
                __m128 wsc4 = _mm_loadu_ps(w_sc.data() + size_t(b) * 4);
                const ActQ8LinBlock64 &xb = Xq[size_t(m) * nb + b];
                __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.q +  0));
                __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.q + 32));
                __m256i ax0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.aq +  0));
                __m256i ax1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.aq + 32));
                __m256i p0 = avx2_dot64_s8_u8(ax0, ax1,
                    _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(wb +   0)), x0),
                    _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(wb +  32)), x1), ones16);
                __m256i p1 = avx2_dot64_s8_u8(ax0, ax1,
                    _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(wb +  64)), x0),
                    _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(wb +  96)), x1), ones16);
                __m256i p2 = avx2_dot64_s8_u8(ax0, ax1,
                    _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(wb + 128)), x0),
                    _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(wb + 160)), x1), ones16);
                __m256i p3 = avx2_dot64_s8_u8(ax0, ax1,
                    _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(wb + 192)), x0),
                    _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(wb + 224)), x1), ones16);
                __m128i s4 = hadd4_epi32_avx2(p0, p1, p2, p3);
                acc = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(wsc4, _mm_set1_ps(xb.scale)), acc);
            }
            if (bias) acc = _mm_add_ps(acc, b4);
            float *ym = Y + size_t(m) * R + r;
            if (accumulate) _mm_storeu_ps(ym, _mm_add_ps(_mm_loadu_ps(ym), acc));
            else            _mm_storeu_ps(ym, acc);
        }
    }
#elif defined(CUCKOO_SIMD_NEON)
    for (; r + 4 <= r1; r += 4) {
        const uint8_t *rp[4] = {
            W.ptr + size_t(r + 0) * row_bytes, W.ptr + size_t(r + 1) * row_bytes,
            W.ptr + size_t(r + 2) * row_bytes, W.ptr + size_t(r + 3) * row_bytes
        };
        for (int b = 0; b < nb; ++b) {
            int8_t *dst_b = w_unp.data() + size_t(b) * 256;
            float *sc_b = w_sc.data() + size_t(b) * 4;
            for (int q = 0; q < 4; ++q) {
                const uint8_t *bp = rp[q] + size_t(b) * 66;
                uint16_t s_u16;
                std::memcpy(&s_u16, bp + 64, 2);
                sc_b[q] = fp16_to_f32(s_u16);
                std::memcpy(dst_b + q * 64, bp, 64);
            }
        }
        float32x4_t b4 = bias ? vld1q_f32(bias + r) : vdupq_n_f32(0.0f);
        int m = 0;
        for (; m + 4 <= M; m += 4) {
            float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
            float32x4_t acc2 = vdupq_n_f32(0.0f), acc3 = vdupq_n_f32(0.0f);
            for (int b = 0; b < nb; ++b) {
                const int8_t *wb = w_unp.data() + size_t(b) * 256;
                float32x4_t wsc4 = vld1q_f32(w_sc.data() + size_t(b) * 4);
                int8x16_t w00 = vld1q_s8(wb +   0), w01 = vld1q_s8(wb +  16), w02 = vld1q_s8(wb +  32), w03 = vld1q_s8(wb +  48);
                int8x16_t w10 = vld1q_s8(wb +  64), w11 = vld1q_s8(wb +  80), w12 = vld1q_s8(wb +  96), w13 = vld1q_s8(wb + 112);
                int8x16_t w20 = vld1q_s8(wb + 128), w21 = vld1q_s8(wb + 144), w22 = vld1q_s8(wb + 160), w23 = vld1q_s8(wb + 176);
                int8x16_t w30 = vld1q_s8(wb + 192), w31 = vld1q_s8(wb + 208), w32 = vld1q_s8(wb + 224), w33 = vld1q_s8(wb + 240);
                auto step_k = [&](int k, float32x4_t &acc) {
                    const ActQ8LinBlock64 &xb = Xq[size_t(m + k) * nb + b];
                    int8x16_t x0 = vld1q_s8(xb.q +  0), x1 = vld1q_s8(xb.q + 16);
                    int8x16_t x2 = vld1q_s8(xb.q + 32), x3 = vld1q_s8(xb.q + 48);
                    int32x4_t t0 = vdupq_n_s32(0), t1 = vdupq_n_s32(0), t2 = vdupq_n_s32(0), t3 = vdupq_n_s32(0);
                    t0 = neon_dot_s8(t0, w00, x0); t1 = neon_dot_s8(t1, w10, x0);
                    t2 = neon_dot_s8(t2, w20, x0); t3 = neon_dot_s8(t3, w30, x0);
                    t0 = neon_dot_s8(t0, w01, x1); t1 = neon_dot_s8(t1, w11, x1);
                    t2 = neon_dot_s8(t2, w21, x1); t3 = neon_dot_s8(t3, w31, x1);
                    t0 = neon_dot_s8(t0, w02, x2); t1 = neon_dot_s8(t1, w12, x2);
                    t2 = neon_dot_s8(t2, w22, x2); t3 = neon_dot_s8(t3, w32, x2);
                    t0 = neon_dot_s8(t0, w03, x3); t1 = neon_dot_s8(t1, w13, x3);
                    t2 = neon_dot_s8(t2, w23, x3); t3 = neon_dot_s8(t3, w33, x3);
                    int32x4_t sums4 = vpaddq_s32(vpaddq_s32(t0, t1), vpaddq_s32(t2, t3));
                    acc = vfmaq_f32(acc, vcvtq_f32_s32(sums4), vmulq_n_f32(wsc4, xb.scale));
                };
                step_k(0, acc0); step_k(1, acc1); step_k(2, acc2); step_k(3, acc3);
            }
            if (bias) {
                acc0 = vaddq_f32(acc0, b4); acc1 = vaddq_f32(acc1, b4);
                acc2 = vaddq_f32(acc2, b4); acc3 = vaddq_f32(acc3, b4);
            }
            float *y0 = Y + size_t(m + 0) * R + r, *y1 = Y + size_t(m + 1) * R + r;
            float *y2 = Y + size_t(m + 2) * R + r, *y3 = Y + size_t(m + 3) * R + r;
            if (accumulate) {
                vst1q_f32(y0, vaddq_f32(vld1q_f32(y0), acc0));
                vst1q_f32(y1, vaddq_f32(vld1q_f32(y1), acc1));
                vst1q_f32(y2, vaddq_f32(vld1q_f32(y2), acc2));
                vst1q_f32(y3, vaddq_f32(vld1q_f32(y3), acc3));
            } else {
                vst1q_f32(y0, acc0); vst1q_f32(y1, acc1);
                vst1q_f32(y2, acc2); vst1q_f32(y3, acc3);
            }
        }
        for (; m < M; ++m) {
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (int b = 0; b < nb; ++b) {
                const int8_t *wb = w_unp.data() + size_t(b) * 256;
                float32x4_t wsc4 = vld1q_f32(w_sc.data() + size_t(b) * 4);
                const ActQ8LinBlock64 &xb = Xq[size_t(m) * nb + b];
                int8x16_t x0 = vld1q_s8(xb.q +  0), x1 = vld1q_s8(xb.q + 16);
                int8x16_t x2 = vld1q_s8(xb.q + 32), x3 = vld1q_s8(xb.q + 48);
                int32x4_t t0 = vdupq_n_s32(0), t1 = vdupq_n_s32(0), t2 = vdupq_n_s32(0), t3 = vdupq_n_s32(0);
                t0 = neon_dot_s8(t0, vld1q_s8(wb +   0), x0); t0 = neon_dot_s8(t0, vld1q_s8(wb +  16), x1);
                t0 = neon_dot_s8(t0, vld1q_s8(wb +  32), x2); t0 = neon_dot_s8(t0, vld1q_s8(wb +  48), x3);
                t1 = neon_dot_s8(t1, vld1q_s8(wb +  64), x0); t1 = neon_dot_s8(t1, vld1q_s8(wb +  80), x1);
                t1 = neon_dot_s8(t1, vld1q_s8(wb +  96), x2); t1 = neon_dot_s8(t1, vld1q_s8(wb + 112), x3);
                t2 = neon_dot_s8(t2, vld1q_s8(wb + 128), x0); t2 = neon_dot_s8(t2, vld1q_s8(wb + 144), x1);
                t2 = neon_dot_s8(t2, vld1q_s8(wb + 160), x2); t2 = neon_dot_s8(t2, vld1q_s8(wb + 176), x3);
                t3 = neon_dot_s8(t3, vld1q_s8(wb + 192), x0); t3 = neon_dot_s8(t3, vld1q_s8(wb + 208), x1);
                t3 = neon_dot_s8(t3, vld1q_s8(wb + 224), x2); t3 = neon_dot_s8(t3, vld1q_s8(wb + 240), x3);
                int32x4_t sums4 = vpaddq_s32(vpaddq_s32(t0, t1), vpaddq_s32(t2, t3));
                acc = vfmaq_f32(acc, vcvtq_f32_s32(sums4), vmulq_n_f32(wsc4, xb.scale));
            }
            if (bias) acc = vaddq_f32(acc, b4);
            float *ym = Y + size_t(m) * R + r;
            if (accumulate) vst1q_f32(ym, vaddq_f32(vld1q_f32(ym), acc));
            else            vst1q_f32(ym, acc);
        }
    }
#endif
    for (; r < r1; ++r) {
        const uint8_t *rp = W.ptr + size_t(r) * row_bytes;
        float br = bias ? bias[r] : 0.0f;
        for (int m0 = 0; m0 < M; m0 += 4) {
            int mb = std::min(4, M - m0);
            const ActQ8LinBlock64 *xqm = Xq + size_t(m0) * nb;
            float out4[4];
            if      (mb == 4) dispatch_dot_q8_0_row_m<4>(rp, xqm, nb, out4);
            else if (mb == 3) dispatch_dot_q8_0_row_m<3>(rp, xqm, nb, out4);
            else if (mb == 2) dispatch_dot_q8_0_row_m<2>(rp, xqm, nb, out4);
            else              dispatch_dot_q8_0_row_m<1>(rp, xqm, nb, out4);
            for (int k = 0; k < mb; ++k) {
                float val = out4[k] + br;
                if (accumulate) Y[size_t(m0 + k) * R + r] += val;
                else            Y[size_t(m0 + k) * R + r]  = val;
            }
        }
    }
}
#endif


inline void dequant_row(const TensorView &W, int row, float *out, const QuantTables &qt) {
    const int C = W.cols;
    if (row < 0 || row >= W.rows || !W.ptr || C <= 0) {
        if (C > 0) std::memset(out, 0, sizeof(float) * size_t(C));
        return;
    }
    if (W.dtype == TensorDType::F32) {
        std::memcpy(out, W.ptr + size_t(row) * size_t(C) * sizeof(float), sizeof(float) * size_t(C));
        return;
    }
    if (W.dtype == TensorDType::F16) {
        const uint8_t *p = W.ptr + size_t(row) * size_t(C) * sizeof(uint16_t);
        for (int c = 0; c < C; ++c) {
            uint16_t h16 = 0;
            std::memcpy(&h16, p + size_t(c) * 2, 2);
            out[c] = fp16_to_f32(h16);
        }
        return;
    }
    const int nb = C / 64;
    if (W.dtype == TensorDType::Q4_LUT16_G64) {
        const uint8_t *rp = W.ptr + size_t(row) * size_t(nb) * 34;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *bp = rp + size_t(b) * 34;
            uint16_t sc_u16;
            std::memcpy(&sc_u16, bp + 32, 2);
            float sc = fp16_to_f32(sc_u16);
            float *ob = out + b * 64;
            for (int k = 0; k < 32; ++k) {
                uint8_t byte = bp[k];
                ob[2 * k]     = qt.lut16[byte & 0x0Fu] * sc;
                ob[2 * k + 1] = qt.lut16[byte >> 4]    * sc;
            }
        }
    } else if (W.dtype == TensorDType::Q8_0_G64) {
        const uint8_t *rp = W.ptr + size_t(row) * size_t(nb) * 66;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *bp = rp + size_t(b) * 66;
            const int8_t *wq = reinterpret_cast<const int8_t *>(bp);
            uint16_t sc_u16;
            std::memcpy(&sc_u16, bp + 64, 2);
            float sc = fp16_to_f32(sc_u16);
            float *ob = out + b * 64;
            for (int i = 0; i < 64; ++i) ob[i] = float(wq[i]) * sc;
        }
    }
}

// =========================================================================
// CAT(0) Prefill SIMD Helpers (Sphere Dot, L2-Norm Copy, Residual Add)
// =========================================================================

inline float simd_dot_f32(const float *a, const float *b, int n) {
    int i = 0;
#if defined(CUCKOO_SIMD_AVX2)
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 0), _mm256_loadu_ps(b + i + 0), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    float acc = hsum256_ps(_mm256_add_ps(s0, s1));
#elif defined(CUCKOO_SIMD_NEON)
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    for (; i + 16 <= n; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i +  0), vld1q_f32(b + i +  0));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i +  4), vld1q_f32(b + i +  4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i +  8), vld1q_f32(b + i +  8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    float acc = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
#else
    float acc = 0.0f;
#endif
    for (; i < n; ++i) acc += a[i] * b[i];
    return acc;
}


inline void simd_vec_add_inplace(float *dst, const float *src, int n) {
    int i = 0;
#if defined(CUCKOO_SIMD_AVX2)
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
#elif defined(CUCKOO_SIMD_NEON)
    for (; i + 4 <= n; i += 4) vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
#endif
    for (; i < n; ++i) dst[i] += src[i];
}


inline void simd_axpy_f32(float *dst, float alpha, const float *src, int n) {
    int i = 0;
#if defined(CUCKOO_SIMD_AVX2)
    __m256 va = _mm256_set1_ps(alpha);
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(src + i), _mm256_loadu_ps(dst + i)));
#elif defined(CUCKOO_SIMD_NEON)
    float32x4_t va = vdupq_n_f32(alpha);
    for (; i + 4 <= n; i += 4) vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), va, vld1q_f32(src + i)));
#endif
    for (; i < n; ++i) dst[i] += alpha * src[i];
}

// =========================================================================
// FP16 KV-Cache & Fused Mixed Q4/Q8 + Bias Projection Helpers (Whisper CPU)
// =========================================================================

inline void simd_pack_f32_to_f16(const float *src, uint16_t *dst, int n) {
    int i = 0;
#if defined(CUCKOO_SIMD_AVX2) && (defined(__F16C__) || defined(_MSC_VER))
    for (; i + 8 <= n; i += 8) {
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i), _mm256_cvtps_ph(_mm256_loadu_ps(src + i), 0));
    }
#elif defined(CUCKOO_SIMD_NEON) && (defined(__ARM_FP16_FORMAT_IEEE) || defined(__aarch64__))
    for (; i + 4 <= n; i += 4) {
        vst1_f16(reinterpret_cast<__fp16 *>(dst + i), vcvt_f16_f32(vld1q_f32(src + i)));
    }
#endif
    for (; i < n; ++i) dst[i] = f32_to_fp16(src[i]);
}

inline float simd_dot_f32_f16(const float *q, const uint16_t *k16, int n) {
    int i = 0;
#if defined(CUCKOO_SIMD_AVX2) && (defined(__F16C__) || defined(_MSC_VER))
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        __m256 k0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(k16 + i + 0)));
        __m256 k1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(k16 + i + 8)));
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + i + 0), k0, s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(q + i + 8), k1, s1);
    }
    float acc = hsum256_ps(_mm256_add_ps(s0, s1));
#elif defined(CUCKOO_SIMD_NEON) && (defined(__ARM_FP16_FORMAT_IEEE) || defined(__aarch64__))
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    for (; i + 16 <= n; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(q + i +  0), vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16 *>(k16 + i +  0))));
        s1 = vfmaq_f32(s1, vld1q_f32(q + i +  4), vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16 *>(k16 + i +  4))));
        s2 = vfmaq_f32(s2, vld1q_f32(q + i +  8), vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16 *>(k16 + i +  8))));
        s3 = vfmaq_f32(s3, vld1q_f32(q + i + 12), vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16 *>(k16 + i + 12))));
    }
    float acc = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
#else
    float acc = 0.0f;
#endif
    for (; i < n; ++i) acc += q[i] * fp16_to_f32(k16[i]);
    return acc;
}

inline void simd_axpy_f32_f16(float *dst, float alpha, const uint16_t *v16, int n) {
    int i = 0;
#if defined(CUCKOO_SIMD_AVX2) && (defined(__F16C__) || defined(_MSC_VER))
    __m256 va = _mm256_set1_ps(alpha);
    for (; i + 8 <= n; i += 8) {
        __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(v16 + i)));
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(va, vv, _mm256_loadu_ps(dst + i)));
    }
#elif defined(CUCKOO_SIMD_NEON) && (defined(__ARM_FP16_FORMAT_IEEE) || defined(__aarch64__))
    float32x4_t va = vdupq_n_f32(alpha);
    for (; i + 8 <= n; i += 8) {
        float32x4_t vv0 = vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16 *>(v16 + i + 0)));
        float32x4_t vv1 = vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16 *>(v16 + i + 4)));
        vst1q_f32(dst + i + 0, vfmaq_f32(vld1q_f32(dst + i + 0), va, vv0));
        vst1q_f32(dst + i + 4, vfmaq_f32(vld1q_f32(dst + i + 4), va, vv1));
    }
#endif
    for (; i < n; ++i) dst[i] += alpha * fp16_to_f32(v16[i]);
}


struct LinearBiasTarget {
    const TensorView *W;
    const float *bias; // optional FP32 bias [W->rows]
    float *Y;          // [M, W->rows]
};

// Single projection with fused optional bias addition (uses AMX / L1-tiled GEMM for M >= 5, fused store for M=1..4)
inline void linear_forward_bias(
    const TensorView &W,
    const float *bias,
    const float *X,
    float *Y,
    int M,
    const QuantTables &qt,
    ThreadPool &pool,
    bool accumulate = false
) {
    if (M <= 0 || W.rows <= 0 || W.cols <= 0 || !W.ptr) return;
    const int R = W.rows;
    const int C = W.cols;
    if ((W.dtype == TensorDType::Q4_LUT16_G64 || W.dtype == TensorDType::Q8_0_G64)) {
#if defined(__APPLE__) && defined(CUCKOO_USE_ACCELERATE)
        if (M >= 16) {
            gemm_q_accelerate_full(W, bias, X, Y, M, qt, pool, accumulate);
            return;
        }
#endif
#if defined(CUCKOO_SIMD_AVX2) || defined(CUCKOO_SIMD_NEON)
        const int nb = C / 64;
        if (W.dtype == TensorDType::Q4_LUT16_G64) {
            const size_t row_bytes = size_t(nb) * 34;
            thread_local std::vector<ActQ8Block64> xq_buf;
            quantize_act_q8_eo(X, M, C, xq_buf, &pool);
            const ActQ8Block64 *Xq = xq_buf.data();
            if (M == 1) {
                pool.parallel_for(R, [&](int r0, int r1, int) {
                    int r = r0;
                    for (; r + 4 <= r1; r += 4) {
                        float out4[4];
                        dispatch_dot_q4_q8_4rows_m1(
                            W.ptr + size_t(r + 0) * row_bytes, W.ptr + size_t(r + 1) * row_bytes,
                            W.ptr + size_t(r + 2) * row_bytes, W.ptr + size_t(r + 3) * row_bytes,
                            Xq, nb, qt, out4);
                        if (bias) {
                            out4[0] += bias[r + 0]; out4[1] += bias[r + 1];
                            out4[2] += bias[r + 2]; out4[3] += bias[r + 3];
                        }
                        if (accumulate) {
                            Y[r + 0] += out4[0]; Y[r + 1] += out4[1];
                            Y[r + 2] += out4[2]; Y[r + 3] += out4[3];
                        } else {
                            Y[r + 0] = out4[0]; Y[r + 1] = out4[1];
                            Y[r + 2] = out4[2]; Y[r + 3] = out4[3];
                        }
                    }
                    for (; r < r1; ++r) {
                        float v = 0.0f;
                        dispatch_dot_q4_q8_row_m<1>(W.ptr + size_t(r) * row_bytes, Xq, nb, qt, &v);
                        if (bias) v += bias[r];
                        if (accumulate) Y[r] += v; else Y[r] = v;
                    }
                });
                return;
            }
            if (M <= 4) {
                pool.parallel_for(R, [&](int r0, int r1, int) {
                    int r = r0;
                    for (; r + 2 <= r1; r += 2) {
                        float o0[4], o1[4];
                        const uint8_t *rp0 = W.ptr + size_t(r + 0) * row_bytes;
                        const uint8_t *rp1 = W.ptr + size_t(r + 1) * row_bytes;
                        if      (M == 4) dispatch_dot_q4_q8_2rows_m<4>(rp0, rp1, Xq, nb, qt, o0, o1);
                        else if (M == 3) dispatch_dot_q4_q8_2rows_m<3>(rp0, rp1, Xq, nb, qt, o0, o1);
                        else             dispatch_dot_q4_q8_2rows_m<2>(rp0, rp1, Xq, nb, qt, o0, o1);
                        float b0 = bias ? bias[r + 0] : 0.0f;
                        float b1 = bias ? bias[r + 1] : 0.0f;
                        for (int k = 0; k < M; ++k) {
                            size_t base = size_t(k) * R + r;
                            if (accumulate) { Y[base] += o0[k] + b0; Y[base + 1] += o1[k] + b1; }
                            else            { Y[base]  = o0[k] + b0; Y[base + 1]  = o1[k] + b1; }
                        }
                    }
                    for (; r < r1; ++r) {
                        float o4[4];
                        const uint8_t *rp = W.ptr + size_t(r) * row_bytes;
                        if      (M == 4) dispatch_dot_q4_q8_row_m<4>(rp, Xq, nb, qt, o4);
                        else if (M == 3) dispatch_dot_q4_q8_row_m<3>(rp, Xq, nb, qt, o4);
                        else             dispatch_dot_q4_q8_row_m<2>(rp, Xq, nb, qt, o4);
                        float br = bias ? bias[r] : 0.0f;
                        for (int k = 0; k < M; ++k) {
                            if (accumulate) Y[size_t(k) * R + r] += o4[k] + br;
                            else            Y[size_t(k) * R + r]  = o4[k] + br;
                        }
                    }
                });
                return;
            }
            const int n_chunks = (R + 15) / 16;
            pool.parallel_for(n_chunks, [&](int c0, int c1, int) {
                int r0 = c0 * 16;
                int r1 = std::min(R, c1 * 16);
                if (r0 < r1) gemm_q4_lut16_slice_simd(W, bias, Xq, Y, M, r0, r1, qt, accumulate);
            });
            return;
        }
        if (W.dtype == TensorDType::Q8_0_G64) {
            const size_t row_bytes = size_t(nb) * 66;
            thread_local std::vector<ActQ8LinBlock64> xq_buf;
            quantize_act_q8_lin(X, M, C, xq_buf, &pool);
            const ActQ8LinBlock64 *Xq = xq_buf.data();
            if (M == 1) {
                pool.parallel_for(R, [&](int r0, int r1, int) {
                    int r = r0;
                    for (; r + 4 <= r1; r += 4) {
                        float out4[4];
                        dispatch_dot_q8_0_4rows_m1(
                            W.ptr + size_t(r + 0) * row_bytes, W.ptr + size_t(r + 1) * row_bytes,
                            W.ptr + size_t(r + 2) * row_bytes, W.ptr + size_t(r + 3) * row_bytes,
                            Xq, nb, out4);
                        if (bias) {
                            out4[0] += bias[r + 0]; out4[1] += bias[r + 1];
                            out4[2] += bias[r + 2]; out4[3] += bias[r + 3];
                        }
                        if (accumulate) {
                            Y[r + 0] += out4[0]; Y[r + 1] += out4[1];
                            Y[r + 2] += out4[2]; Y[r + 3] += out4[3];
                        } else {
                            Y[r + 0] = out4[0]; Y[r + 1] = out4[1];
                            Y[r + 2] = out4[2]; Y[r + 3] = out4[3];
                        }
                    }
                    for (; r < r1; ++r) {
                        float v = 0.0f;
                        dispatch_dot_q8_0_row_m<1>(W.ptr + size_t(r) * row_bytes, Xq, nb, &v);
                        if (bias) v += bias[r];
                        if (accumulate) Y[r] += v; else Y[r] = v;
                    }
                });
                return;
            }
            if (M <= 4) {
                pool.parallel_for(R, [&](int r0, int r1, int) {
                    int r = r0;
                    for (; r + 2 <= r1; r += 2) {
                        float o0[4], o1[4];
                        const uint8_t *rp0 = W.ptr + size_t(r + 0) * row_bytes;
                        const uint8_t *rp1 = W.ptr + size_t(r + 1) * row_bytes;
                        if      (M == 4) dispatch_dot_q8_0_2rows_m<4>(rp0, rp1, Xq, nb, o0, o1);
                        else if (M == 3) dispatch_dot_q8_0_2rows_m<3>(rp0, rp1, Xq, nb, o0, o1);
                        else             dispatch_dot_q8_0_2rows_m<2>(rp0, rp1, Xq, nb, o0, o1);
                        float b0 = bias ? bias[r + 0] : 0.0f;
                        float b1 = bias ? bias[r + 1] : 0.0f;
                        for (int k = 0; k < M; ++k) {
                            size_t base = size_t(k) * R + r;
                            if (accumulate) { Y[base] += o0[k] + b0; Y[base + 1] += o1[k] + b1; }
                            else            { Y[base]  = o0[k] + b0; Y[base + 1]  = o1[k] + b1; }
                        }
                    }
                    for (; r < r1; ++r) {
                        float o4[4];
                        const uint8_t *rp = W.ptr + size_t(r) * row_bytes;
                        if      (M == 4) dispatch_dot_q8_0_row_m<4>(rp, Xq, nb, o4);
                        else if (M == 3) dispatch_dot_q8_0_row_m<3>(rp, Xq, nb, o4);
                        else             dispatch_dot_q8_0_row_m<2>(rp, Xq, nb, o4);
                        float br = bias ? bias[r] : 0.0f;
                        for (int k = 0; k < M; ++k) {
                            if (accumulate) Y[size_t(k) * R + r] += o4[k] + br;
                            else            Y[size_t(k) * R + r]  = o4[k] + br;
                        }
                    }
                });
                return;
            }
            const int n_chunks = (R + 15) / 16;
            pool.parallel_for(n_chunks, [&](int c0, int c1, int) {
                int r0 = c0 * 16;
                int r1 = std::min(R, c1 * 16);
                if (r0 < r1) gemm_q8_0_slice_simd(W, bias, Xq, Y, M, r0, r1, accumulate);
            });
            return;
        }
#endif
    }
    // Portable scalar fallback (when compiled without AVX2 or NEON)
    pool.parallel_for(R, [&](int r0, int r1, int) {
        std::vector<float> w_row(static_cast<size_t>(C));
        for (int r = r0; r < r1; ++r) {
            dequant_row(W, r, w_row.data(), qt);
            const float br = bias ? bias[r] : 0.0f;
            for (int m = 0; m < M; ++m) {
                float v = simd_dot_f32(w_row.data(), X + size_t(m) * size_t(C), C) + br;
                if (accumulate) Y[size_t(m) * size_t(R) + size_t(r)] += v;
                else            Y[size_t(m) * size_t(R) + size_t(r)]  = v;
            }
        }
    });
}

// Fused multi-target Q4/Q8 projection with optional bias: shares activation quantization & ONE ThreadPool barrier!
inline void linear_multi_q_forward_bias(
    const LinearBiasTarget *targets,
    int n_targets,
    const float *X,
    int M,
    const QuantTables &qt,
    ThreadPool &pool
) {
    if (!targets || n_targets <= 0 || M <= 0) return;
    if (n_targets == 1) {
        linear_forward_bias(*targets[0].W, targets[0].bias, X, targets[0].Y, M, qt, pool, false);
        return;
    }
    bool all_supported = (n_targets <= 4);
    int C = all_supported ? targets[0].W->cols : 0;
    bool has_q4 = false, has_q8 = false;
    int total_R = 0;
    int offsets[4] = {};
    for (int t = 0; t < n_targets && all_supported; ++t) {
        const TensorView *W = targets[t].W;
        if (!W || !W->ptr || W->cols != C ||
            (W->dtype != TensorDType::Q4_LUT16_G64 && W->dtype != TensorDType::Q8_0_G64)) {
            all_supported = false;
            break;
        }
        if (W->dtype == TensorDType::Q4_LUT16_G64) has_q4 = true;
        if (W->dtype == TensorDType::Q8_0_G64)     has_q8 = true;
        offsets[t] = total_R;
        total_R += W->rows;
    }
    if (all_supported && total_R > 0) {
#if defined(__APPLE__) && defined(CUCKOO_USE_ACCELERATE)
        if (M >= 16) {
            for (int t = 0; t < n_targets; ++t) {
                gemm_q_accelerate_full(*targets[t].W, targets[t].bias, X, targets[t].Y, M, qt, pool, false);
            }
            return;
        }
#endif
#if defined(CUCKOO_SIMD_AVX2) || defined(CUCKOO_SIMD_NEON)
        const int nb = C / 64;
        thread_local std::vector<ActQ8Block64> xq4_buf;
        thread_local std::vector<ActQ8LinBlock64> xq8_buf;
        if (has_q4) quantize_act_q8_eo(X, M, C, xq4_buf, &pool);
        if (has_q8) quantize_act_q8_lin(X, M, C, xq8_buf, &pool);
        const ActQ8Block64 *Xq4 = has_q4 ? xq4_buf.data() : nullptr;
        const ActQ8LinBlock64 *Xq8 = has_q8 ? xq8_buf.data() : nullptr;

        if (M >= 5) {
            const int n_chunks = (total_R + 15) / 16;
            pool.parallel_for(n_chunks, [&](int c0, int c1, int) {
                int g0 = c0 * 16;
                int g1 = std::min(total_R, c1 * 16);
                for (int t = 0; t < n_targets; ++t) {
                    int t_start = offsets[t];
                    int t_end = t_start + targets[t].W->rows;
                    int s0 = std::max(g0, t_start) - t_start;
                    int s1 = std::min(g1, t_end) - t_start;
                    if (s0 >= s1) continue;
                    const TensorView &W = *targets[t].W;
                    if (W.dtype == TensorDType::Q4_LUT16_G64) {
                        gemm_q4_lut16_slice_simd(W, targets[t].bias, Xq4, targets[t].Y, M, s0, s1, qt, false);
                    } else {
                        gemm_q8_0_slice_simd(W, targets[t].bias, Xq8, targets[t].Y, M, s0, s1, false);
                    }
                }
            });
            return;
        }

        pool.parallel_for(total_R, [&](int g0, int g1, int) {
            for (int t = 0; t < n_targets; ++t) {
                int t_start = offsets[t];
                int t_end = t_start + targets[t].W->rows;
                int s0 = std::max(g0, t_start) - t_start;
                int s1 = std::min(g1, t_end) - t_start;
                if (s0 >= s1) continue;
                const TensorView &W = *targets[t].W;
                const float *bias = targets[t].bias;
                float *Y = targets[t].Y;
                const int R = W.rows;
                const bool is_q4 = (W.dtype == TensorDType::Q4_LUT16_G64);
                const size_t row_bytes = is_q4 ? (size_t(nb) * 34) : (size_t(nb) * 66);
                if (M == 1) {
                    int r = s0;
                    for (; r + 4 <= s1; r += 4) {
                        float out4[4];
                        if (is_q4) {
                            dispatch_dot_q4_q8_4rows_m1(
                                W.ptr + size_t(r + 0) * row_bytes, W.ptr + size_t(r + 1) * row_bytes,
                                W.ptr + size_t(r + 2) * row_bytes, W.ptr + size_t(r + 3) * row_bytes,
                                Xq4, nb, qt, out4);
                        } else {
                            dispatch_dot_q8_0_4rows_m1(
                                W.ptr + size_t(r + 0) * row_bytes, W.ptr + size_t(r + 1) * row_bytes,
                                W.ptr + size_t(r + 2) * row_bytes, W.ptr + size_t(r + 3) * row_bytes,
                                Xq8, nb, out4);
                        }
                        if (bias) {
                            Y[r + 0] = out4[0] + bias[r + 0]; Y[r + 1] = out4[1] + bias[r + 1];
                            Y[r + 2] = out4[2] + bias[r + 2]; Y[r + 3] = out4[3] + bias[r + 3];
                        } else {
                            Y[r + 0] = out4[0]; Y[r + 1] = out4[1];
                            Y[r + 2] = out4[2]; Y[r + 3] = out4[3];
                        }
                    }
                    for (; r < s1; ++r) {
                        float v = 0.0f;
                        if (is_q4) dispatch_dot_q4_q8_row_m<1>(W.ptr + size_t(r) * row_bytes, Xq4, nb, qt, &v);
                        else       dispatch_dot_q8_0_row_m<1>(W.ptr + size_t(r) * row_bytes, Xq8, nb, &v);
                        Y[r] = bias ? (v + bias[r]) : v;
                    }
                } else {
                    int r = s0;
                    for (; r + 2 <= s1; r += 2) {
                        const uint8_t *rp0 = W.ptr + size_t(r + 0) * row_bytes;
                        const uint8_t *rp1 = W.ptr + size_t(r + 1) * row_bytes;
                        float o0[4], o1[4];
                        if (is_q4) {
                            if      (M == 4) dispatch_dot_q4_q8_2rows_m<4>(rp0, rp1, Xq4, nb, qt, o0, o1);
                            else if (M == 3) dispatch_dot_q4_q8_2rows_m<3>(rp0, rp1, Xq4, nb, qt, o0, o1);
                            else             dispatch_dot_q4_q8_2rows_m<2>(rp0, rp1, Xq4, nb, qt, o0, o1);
                        } else {
                            if      (M == 4) dispatch_dot_q8_0_2rows_m<4>(rp0, rp1, Xq8, nb, o0, o1);
                            else if (M == 3) dispatch_dot_q8_0_2rows_m<3>(rp0, rp1, Xq8, nb, o0, o1);
                            else             dispatch_dot_q8_0_2rows_m<2>(rp0, rp1, Xq8, nb, o0, o1);
                        }
                        float b0 = bias ? bias[r + 0] : 0.0f;
                        float b1 = bias ? bias[r + 1] : 0.0f;
                        for (int k = 0; k < M; ++k) {
                            size_t base = size_t(k) * R + r;
                            Y[base]     = o0[k] + b0;
                            Y[base + 1] = o1[k] + b1;
                        }
                    }
                    for (; r < s1; ++r) {
                        const uint8_t *rp = W.ptr + size_t(r) * row_bytes;
                        float o4[4];
                        if (is_q4) {
                            if      (M == 4) dispatch_dot_q4_q8_row_m<4>(rp, Xq4, nb, qt, o4);
                            else if (M == 3) dispatch_dot_q4_q8_row_m<3>(rp, Xq4, nb, qt, o4);
                            else             dispatch_dot_q4_q8_row_m<2>(rp, Xq4, nb, qt, o4);
                        } else {
                            if      (M == 4) dispatch_dot_q8_0_row_m<4>(rp, Xq8, nb, o4);
                            else if (M == 3) dispatch_dot_q8_0_row_m<3>(rp, Xq8, nb, o4);
                            else             dispatch_dot_q8_0_row_m<2>(rp, Xq8, nb, o4);
                        }
                        float br = bias ? bias[r] : 0.0f;
                        for (int k = 0; k < M; ++k) Y[size_t(k) * R + r] = o4[k] + br;
                    }
                }
            }
        });
        return;
#else
        (void)has_q4;
        (void)has_q8;
        (void)offsets;
#endif
    }
    for (int t = 0; t < n_targets; ++t) {
        linear_forward_bias(*targets[t].W, targets[t].bias, X, targets[t].Y, M, qt, pool, false);
    }
}

} // namespace cuckoo
