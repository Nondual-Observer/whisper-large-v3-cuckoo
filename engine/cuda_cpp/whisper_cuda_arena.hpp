/*
 * whisper_cuda_arena.hpp - Contiguous GPU arenas, weight descriptors, and reusable batch workspace
 * ================================================================================================
 */
#pragma once

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace cuckoo_cuda {

static inline void set_err(char *buf, size_t sz, const std::string &msg) {
    if (!buf || sz == 0) return;
    size_t n = std::min(sz - 1, msg.size());
    std::memcpy(buf, msg.data(), n);
    buf[n] = '\0';
}

static inline size_t align256(size_t n) {
    return (n + 255ULL) & ~255ULL;
}

#define CHECK_CUDA_ERR(call, err_str)                                                            \
    do {                                                                                         \
        cudaError_t _ce = (call);                                                                \
        if (_ce != cudaSuccess) {                                                                \
            (err_str) = std::string(#call " failed: ") + cudaGetErrorString(_ce);                \
            return false;                                                                        \
        }                                                                                        \
    } while (0)

#define CHECK_CUBLAS_ERR(call, err_str)                                                          \
    do {                                                                                         \
        cublasStatus_t _cs = (call);                                                             \
        if (_cs != CUBLAS_STATUS_SUCCESS) {                                                      \
            (err_str) = std::string(#call " failed: cublasStatus=") + std::to_string(int(_cs));  \
            return false;                                                                        \
        }                                                                                        \
    } while (0)

/** Two-pass contiguous GPU arena allocator (eliminates driver allocation fragmentation). */
struct GpuArena {
    uint8_t *base = nullptr;
    size_t capacity = 0;
    size_t cursor = 0;
    bool counting = true;

    GpuArena() = default;
    GpuArena(const GpuArena &) = delete;
    GpuArena &operator=(const GpuArena &) = delete;
    GpuArena(GpuArena &&) = delete;
    GpuArena &operator=(GpuArena &&) = delete;

    void begin_count() {
        counting = true;
        cursor = 0;
    }

    bool allocate(std::string &err) {
        const size_t want_bytes = cursor;
        free_arena();
        capacity = want_bytes;
        if (capacity > 0) {
            cudaError_t ce = cudaMalloc(reinterpret_cast<void **>(&base), capacity);
            if (ce != cudaSuccess) {
                err = std::string("cudaMalloc(") + std::to_string(capacity) + ") failed: " + cudaGetErrorString(ce);
                base = nullptr;
                capacity = 0;
                return false;
            }
        }
        counting = false;
        cursor = 0;
        return true;
    }

    /** Reuse existing slab if large enough; only reallocate when `cursor > capacity`. */
    bool ensure_capacity(std::string &err) {
        const size_t want_bytes = cursor;
        if (want_bytes <= capacity && (want_bytes == 0 || base != nullptr)) {
            counting = false;
            cursor = 0;
            return true;
        }
        return allocate(err);
    }

    void reset_assign() {
        counting = false;
        cursor = 0;
    }

    template <typename T>
    T *reserve(size_t count) {
        size_t bytes = align256(count * sizeof(T));
        size_t off = cursor;
        cursor += bytes;
        if (counting || !base || count == 0) return nullptr;
        return reinterpret_cast<T *>(base + off);
    }

    uint8_t *reserve_bytes(size_t bytes) {
        size_t abytes = align256(bytes);
        size_t off = cursor;
        cursor += abytes;
        if (counting || !base || bytes == 0) return nullptr;
        return base + off;
    }

    void free_arena() {
        if (base) {
            cudaFree(base);
            base = nullptr;
        }
        capacity = 0;
        cursor = 0;
    }
};

struct GpuLinearQ {
    bool valid = false;
    bool is_i8 = false;
    int R = 0;
    int C = 0;
    void *w = nullptr;       // uint8_t* (u4) or int8_t* (i8) on GPU
    half *sc = nullptr;      // half* [R, C/64] on GPU
    float *bias = nullptr;   // optional FP32 [R] on GPU
};

struct GpuEncBlock {
    float *attn_ln_w = nullptr, *attn_ln_b = nullptr;
    GpuLinearQ qkv, q, k, v, o;
    float *mlp_ln_w = nullptr, *mlp_ln_b = nullptr;
    GpuLinearQ mlp1, mlp2;
};

struct GpuDecBlock {
    float *attn_ln_w = nullptr, *attn_ln_b = nullptr;
    GpuLinearQ qkv, q, k, v, o;
    float *ca_ln_w = nullptr, *ca_ln_b = nullptr;
    GpuLinearQ ca_q, ca_kv, ca_k, ca_v, ca_o;
    float *mlp_ln_w = nullptr, *mlp_ln_b = nullptr;
    GpuLinearQ mlp1, mlp2;
};

/** Encapsulates per-bucket Cross-KV arena + captured CUDA Graph for single-clip decode `M = 1`. */
struct CrossBucket {
    int cap = 0;
    GpuArena arena;
    half *d_cross_k = nullptr;     // [n_dec, n_head, cap, head_dim]
    half *d_cross_v = nullptr;     // [n_dec, n_head, cap, head_dim]
    float *d_cross_bias = nullptr; // [cap]
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;

    void destroy() {
        if (graph_exec) { cudaGraphExecDestroy(graph_exec); graph_exec = nullptr; }
        if (graph) { cudaGraphDestroy(graph); graph = nullptr; }
        arena.free_arena();
        d_cross_k = nullptr;
        d_cross_v = nullptr;
        d_cross_bias = nullptr;
        cap = 0;
    }
};

/** Reusable dynamic GPU workspace for batched Mel, Encoder, Cross-KV, Self-KV, and Decoder. */
struct BatchWorkspace {
    GpuArena kv_arena;     // Persistent Cross-KV + Self-KV slab (grows monotonically up to budget)
    GpuArena scratch_arena; // Persistent Mel / Encoder / Decoder activation slab

    // KV buffers (inside kv_arena)
    half *d_cross_k = nullptr;      // [NL_dec, B_dec, nh, M_cap, 64]
    half *d_cross_v = nullptr;      // [NL_dec, B_dec, nh, M_cap, 64]
    float *d_cross_bias = nullptr;  // [B_dec, M_cap]
    int32_t *d_mxa_slot = nullptr;  // [B_dec]
    half *d_self_k = nullptr;       // [NL_dec, B_dec, nh, T_self_cap, 64]
    half *d_self_v = nullptr;       // [NL_dec, B_dec, nh, T_self_cap, 64]

    // Mel + Encoder + Decoder buffers (inside scratch_arena)
    float *d_wav_cat = nullptr;         // [tot_wav_elems]
    int32_t *d_wav_off = nullptr;       // [B_enc]
    int32_t *d_wav_len = nullptr;       // [B_enc]
    int32_t *d_frame_clip = nullptr;    // [tot_frames]
    int32_t *d_frame_local_t = nullptr; // [tot_frames]
    int32_t *d_mel_frame_off = nullptr; // [B_enc]
    int32_t *d_mel_nframes = nullptr;   // [B_enc]
    int32_t *d_mel_max_bits = nullptr;  // [B_enc]
    float *d_mags_f32 = nullptr;        // [tot_frames * 201]
    float *d_mel_f32 = nullptr;         // [tot_frames * 128]
    half *d_mel_f16 = nullptr;          // [B_enc * T_mel_max * 128]

    int32_t *d_t_mel_act = nullptr;     // [B_enc]
    int32_t *d_n_win = nullptr;         // [B_enc]
    int32_t *d_n_tail = nullptr;        // [B_enc]
    int32_t *d_tail_pos = nullptr;      // [B_enc * M_cap]
    int32_t *d_enc_mxa = nullptr;       // [B_enc]
    float *d_enc_tail_bias = nullptr;   // [B_enc * M_cap]
    half *d_enc_x = nullptr;            // [B_enc * M_cap * D]
    half *d_enc_h = nullptr;            // [B_enc * M_cap * D]
    half *d_enc_pool_a = nullptr;       // Phase-aliased conv1_out / qkv+act / mlp / ca_tmp
    half *d_enc_pool_b = nullptr;       // Phase-aliased im2col / scores_f32 / probs_f16 / mlp_rot

    // Decoder step buffers (for up to B_dec active rows)
    int32_t *d_active_slots = nullptr;  // [B_dec]
    int32_t *d_tok = nullptr;           // [B_dec]
    int32_t *d_pos = nullptr;           // [B_dec]
    uint8_t *d_last_was_ts = nullptr;   // [B_dec]
    uint8_t *d_penult_was_ts = nullptr; // [B_dec]
    int32_t *d_last_seen_ts = nullptr;  // [B_dec]
    int32_t *d_out_tok = nullptr;       // [B_dec]
    double *d_out_logprob = nullptr;    // [B_dec]
    float *d_sot_no_speech = nullptr;   // [B_dec]
    int32_t *d_sot_lang_idx = nullptr;  // [B_dec]
    float *d_sot_lang_prob = nullptr;   // [B_dec]

    half *d_dec_x = nullptr;            // [B_dec * D]
    half *d_dec_hrot = nullptr;         // [B_dec * D]
    half *d_dec_qkv = nullptr;          // [B_dec * 3 * D]
    half *d_dec_proj = nullptr;         // [B_dec * D]
    half *d_dec_mlp = nullptr;          // [B_dec * d_mlp]
    half *d_dec_mlp_rot = nullptr;      // [B_dec * d_mlp]
    float *d_dec_logits = nullptr;      // [B_dec * n_vocab]
    float *d_ca_po = nullptr;           // [B_dec * nh * kCrossNSplits * 64]
    float *d_ca_pm = nullptr;           // [B_dec * nh * kCrossNSplits]
    float *d_ca_pl = nullptr;           // [B_dec * nh * kCrossNSplits]

    void reset_pointers() {
        d_cross_k = nullptr; d_cross_v = nullptr; d_cross_bias = nullptr; d_mxa_slot = nullptr;
        d_self_k = nullptr; d_self_v = nullptr;
        d_wav_cat = nullptr; d_wav_off = nullptr; d_wav_len = nullptr;
        d_frame_clip = nullptr; d_frame_local_t = nullptr;
        d_mel_frame_off = nullptr; d_mel_nframes = nullptr; d_mel_max_bits = nullptr;
        d_mags_f32 = nullptr; d_mel_f32 = nullptr; d_mel_f16 = nullptr;
        d_t_mel_act = nullptr; d_n_win = nullptr; d_n_tail = nullptr;
        d_tail_pos = nullptr; d_enc_mxa = nullptr; d_enc_tail_bias = nullptr;
        d_enc_x = nullptr; d_enc_h = nullptr; d_enc_pool_a = nullptr; d_enc_pool_b = nullptr;
        d_active_slots = nullptr; d_tok = nullptr; d_pos = nullptr;
        d_last_was_ts = nullptr; d_penult_was_ts = nullptr; d_last_seen_ts = nullptr;
        d_out_tok = nullptr; d_out_logprob = nullptr;
        d_sot_no_speech = nullptr; d_sot_lang_idx = nullptr; d_sot_lang_prob = nullptr;
        d_dec_x = nullptr; d_dec_hrot = nullptr; d_dec_qkv = nullptr; d_dec_proj = nullptr;
        d_dec_mlp = nullptr; d_dec_mlp_rot = nullptr; d_dec_logits = nullptr;
        d_ca_po = nullptr; d_ca_pm = nullptr; d_ca_pl = nullptr;
    }

    void destroy() {
        kv_arena.free_arena();
        scratch_arena.free_arena();
        reset_pointers();
    }

    size_t total_capacity() const {
        return kv_arena.capacity + scratch_arena.capacity;
    }
};

} // namespace cuckoo_cuda
