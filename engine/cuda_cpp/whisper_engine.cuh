/*
 * whisper_engine.cuh - Whisper-Large-v3 Cuckoo CUDA Engine (single-clip Graph + dynamic Batched GPU)
 * ===================================================================================================
 * Thread-safe (`infer_mtx_`), transactional Cross-KV allocation, non-finite PCM sanitization,
 * dynamic VRAM-clamped batching (`B_dec` up to 256..512 on H200, auto-clamped on T4/L4),
 * active-slot compaction, on-GPU Whisper logit filtering, and rare per-slot temperature fallback.
 */
#pragma once

#include "whisper_cuda_arena.hpp"
#include "cuckoo_cuda_kernels.cuh"
#include "../cpu_cpp/cuckoo_whisper_common.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace cuckoo_cuda {

using cuckoo_whisper::DecodeResult;
using cuckoo_whisper::Sph3ContainerReader;
using cuckoo_whisper::Sph3QuantEntry;
using cuckoo_whisper::Sph3RawEntry;
using cuckoo_whisper::WhisperArch;
using cuckoo_whisper::WhisperSegment;
using cuckoo_whisper::WhisperTiktoken;

static constexpr size_t kStagingBytes = 12ULL << 20;

class CuckooWhisperCUDA {
public:
    CuckooWhisperCUDA() = default;
    CuckooWhisperCUDA(const CuckooWhisperCUDA &) = delete;
    CuckooWhisperCUDA &operator=(const CuckooWhisperCUDA &) = delete;
    CuckooWhisperCUDA(CuckooWhisperCUDA &&) = delete;
    CuckooWhisperCUDA &operator=(CuckooWhisperCUDA &&) = delete;

    mutable std::mutex infer_mtx_;
    bool loaded_ = false;
    int device_id = 0;
    WhisperArch arch;
    WhisperTiktoken tokenizer;
    std::vector<float> pi0_tail_imp;
    float lut16[16] = {};

    double load_s = 0.0;
    size_t weights_vram_bytes = 0;
    size_t runtime_vram_bytes = 0;
    size_t peak_vram_alloc_bytes = 0;
    size_t w_scratch_elems_ = 0;

    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;

    GpuArena weights_arena;
    GpuArena runtime_arena;
    CrossBucket cross;
    BatchWorkspace batch_ws;

    // GPU stems, norms, tables
    half *d_conv1_w = nullptr, *d_conv2_w = nullptr;
    float *d_conv1_b = nullptr, *d_conv2_b = nullptr;
    half *d_enc_pos = nullptr, *d_dec_pos = nullptr;
    float *d_enc_ln_post_w = nullptr, *d_enc_ln_post_b = nullptr;
    float *d_dec_ln_w = nullptr, *d_dec_ln_b = nullptr;
    float *d_mel_filters_128 = nullptr;

    GpuLinearQ tok_emb;
    std::vector<GpuEncBlock> enc_blocks;
    std::vector<GpuDecBlock> dec_blocks;

    // Runtime buffers inside runtime_arena
    void *d_cublas_ws = nullptr;
    half *d_w_scratch = nullptr;
    float *d_hann = nullptr;
    float *d_dft_cos = nullptr;
    float *d_dft_sin = nullptr;
    float *d_wav_f32 = nullptr;
    float *d_mags_f32 = nullptr;
    float *d_mel_f32 = nullptr;
    int *d_mel_max_bits = nullptr;
    half *d_mel_f16 = nullptr;

    uint8_t *d_enc_pool_a = nullptr;
    uint8_t *d_enc_pool_b = nullptr;
    half *d_enc_x = nullptr;
    half *d_enc_h = nullptr;
    int32_t *d_tail_pos = nullptr;
    float *d_tail_bias = nullptr;
    half *d_pi0_sil_vec = nullptr;
    uint8_t *d_suppress_mask = nullptr;
    int32_t *d_lang_token_ids = nullptr;

    // Reusable host scratch for single-clip Pi_0 / M_xa / wav transfers
    std::vector<float> h_wav_stage_;
    std::vector<int32_t> h_tail_pos_buf;
    std::vector<float> h_tail_bias_buf;
    int32_t h_mxa_buf = 0;

    struct StreamSyncOnExit {
        cudaStream_t s = nullptr;
        bool disarm = false;
        ~StreamSyncOnExit() {
            if (!disarm && s != nullptr) cudaStreamSynchronize(s);
        }
    };

    // Single-clip Decode state & scratch (zero alloc during CUDA Graph)
    half *d_self_k = nullptr;
    half *d_self_v = nullptr;
    int32_t *d_tok = nullptr;
    int32_t *d_pos = nullptr;
    int32_t *d_mxa = nullptr;
    int32_t *d_nxt = nullptr;
    half *d_m1_x = nullptr;
    half *d_m1_hrot = nullptr;
    half *d_m1_qkv = nullptr;
    half *d_m1_proj = nullptr;
    half *d_m1_mlp = nullptr;
    half *d_m1_mlp_rot = nullptr;
    float *d_m1_logits = nullptr;
    float *d_m1_ca_po = nullptr;
    float *d_m1_ca_pm = nullptr;
    float *d_m1_ca_pl = nullptr;

    ~CuckooWhisperCUDA() { destroy(); }

    void destroy_unlocked() {
        if (device_id >= 0) cudaSetDevice(device_id);
        if (stream) cudaStreamSynchronize(stream);
        batch_ws.destroy();
        cross.destroy();
        runtime_arena.free_arena();
        weights_arena.free_arena();
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        loaded_ = false;
    }

    void destroy() {
        std::lock_guard<std::mutex> lk(infer_mtx_);
        destroy_unlocked();
    }

    void update_peak_vram() {
        const size_t cur = weights_vram_bytes + runtime_vram_bytes + cross.arena.capacity + batch_ws.total_capacity();
        if (cur > peak_vram_alloc_bytes) peak_vram_alloc_bytes = cur;
    }

    /** Implemented in whisper_weights.cuh. */
    bool load(const std::string &sph_path, int dev_id, std::string &err);

    /** Transactional Cross-KV arena resize for single-clip path (cap stays 0 on cudaMalloc failure). */
    bool ensure_cross_pool(int n_enc, int &out_cap, std::string &err) {
        int want = (n_enc <= 512) ? 512 : ((n_enc <= 1024) ? 1024 : 1500);
        if (want > cross.cap || !cross.arena.base) {
            cross.destroy();
            const size_t kv_elems = size_t(arch.n_text_layer) * size_t(arch.n_text_head) * size_t(want) * 64ULL;
            auto layout_c = [&]() {
                cross.d_cross_k = cross.arena.reserve<half>(kv_elems);
                cross.d_cross_v = cross.arena.reserve<half>(kv_elems);
                cross.d_cross_bias = cross.arena.reserve<float>(size_t(want));
            };
            cross.arena.begin_count();
            layout_c();
            if (!cross.arena.allocate(err)) {
                cross.destroy();
                return false;
            }
            cross.arena.reset_assign();
            layout_c();
            cross.cap = want;
            update_peak_vram();
        }
        out_cap = cross.cap;
        return true;
    }

    /** Linear GEMM (`M >= 1`) via warp dequant into `d_w_scratch` + cuBLAS Tensor Core `cublasGemmEx`. */
    bool run_linear_gemm(const GpuLinearQ &lq, const half *x_rot, half *y, int M, bool add_bias, std::string &err) {
        const int64_t n_grp = int64_t(lq.R) * int64_t(lq.C / 64);
        const int blocks = int((n_grp + 7) / 8);
        if (lq.is_i8) {
            i8_planar32_dequant_kernel<<<blocks, 256, 0, stream>>>(
                static_cast<const int8_t *>(lq.w), lq.sc, d_w_scratch, n_grp);
        } else {
            u4_planar32_dequant_kernel<<<blocks, 256, 0, stream>>>(
                static_cast<const uint8_t *>(lq.w), lq.sc, d_w_scratch, n_grp);
        }
        CHECK_CUDA_ERR(cudaGetLastError(), err);
        const float alpha = 1.0f, beta = 0.0f;
        CHECK_CUBLAS_ERR(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            lq.R, M, lq.C, &alpha,
            d_w_scratch, CUDA_R_16F, lq.C,
            x_rot, CUDA_R_16F, lq.C,
            &beta, y, CUDA_R_16F, lq.R,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), err);
        if (add_bias && lq.bias) {
            const int64_t tot = int64_t(M) * lq.R;
            add_bias_f16_kernel<<<int((tot + 255) / 256), 256, 0, stream>>>(y, lq.bias, M, lq.R);
            CHECK_CUDA_ERR(cudaGetLastError(), err);
        }
        return true;
    }

    /** Batched Decoder Linear: either TensorCore `cublasGemmEx` or strict row-independent batched GEMV. */
    template <typename OutT>
    bool run_dec_linear_batch(const GpuLinearQ &lq, const half *x_rot, OutT *y, int M, bool add_bias, bool strict_gemv, std::string &err) {
        if (strict_gemv || M <= 4) {
            const bool hb = add_bias && (lq.bias != nullptr);
            dim3 grid((lq.R + 7) / 8, (M + 7) / 8);
            if (lq.is_i8) {
                if (hb) s255_planar32_batch_gemv_kernel<OutT, true><<<grid, 256, 0, stream>>>(
                    x_rot, static_cast<const int8_t *>(lq.w), lq.sc, lq.bias, y, M, lq.R, lq.C);
                else s255_planar32_batch_gemv_kernel<OutT, false><<<grid, 256, 0, stream>>>(
                    x_rot, static_cast<const int8_t *>(lq.w), lq.sc, nullptr, y, M, lq.R, lq.C);
            } else {
                if (hb) s63_planar32_batch_gemv_kernel<OutT, true><<<grid, 256, 0, stream>>>(
                    x_rot, static_cast<const uint8_t *>(lq.w), lq.sc, lq.bias, y, M, lq.R, lq.C);
                else s63_planar32_batch_gemv_kernel<OutT, false><<<grid, 256, 0, stream>>>(
                    x_rot, static_cast<const uint8_t *>(lq.w), lq.sc, nullptr, y, M, lq.R, lq.C);
            }
            CHECK_CUDA_ERR(cudaGetLastError(), err);
            return true;
        }
        if constexpr (sizeof(OutT) == 2) {
            return run_linear_gemm(lq, x_rot, reinterpret_cast<half *>(y), M, add_bias, err);
        } else {
            // Tiled FP32 LM-head projection into Row-Major [M, lq.R] without allocating 132 MiB vocab scratch
            const int strip_rows = std::max(64, int(w_scratch_elems_ / size_t(lq.C)));
            const float alpha = 1.0f, beta = 0.0f;
            float *yf = reinterpret_cast<float *>(y);
            for (int r0 = 0; r0 < lq.R; r0 += strip_rows) {
                const int rc = std::min(strip_rows, lq.R - r0);
                const int64_t n_grp = int64_t(rc) * int64_t(lq.C / 64);
                const int blocks = int((n_grp + 7) / 8);
                const half *sc_strip = lq.sc + int64_t(r0) * int64_t(lq.C / 64);
                if (lq.is_i8) {
                    const int8_t *w_strip = static_cast<const int8_t *>(lq.w) + int64_t(r0) * int64_t(lq.C);
                    i8_planar32_dequant_kernel<<<blocks, 256, 0, stream>>>(w_strip, sc_strip, d_w_scratch, n_grp);
                } else {
                    const uint8_t *w_strip = static_cast<const uint8_t *>(lq.w) + int64_t(r0) * int64_t(lq.C / 2);
                    u4_planar32_dequant_kernel<<<blocks, 256, 0, stream>>>(w_strip, sc_strip, d_w_scratch, n_grp);
                }
                CHECK_CUDA_ERR(cudaGetLastError(), err);
                CHECK_CUBLAS_ERR(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    rc, M, lq.C, &alpha,
                    d_w_scratch, CUDA_R_16F, lq.C,
                    x_rot, CUDA_R_16F, lq.C,
                    &beta, yf + r0, CUDA_R_32F, lq.R,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), err);
            }
            return true;
        }
    }

    /** Linear GEMV (`M = 1`, CUDA Graph safe). */
    template <typename OutT>
    void launch_gemv(const GpuLinearQ &lq, const half *x_rot, OutT *y, bool add_bias) {
        const bool hb = add_bias && (lq.bias != nullptr);
        auto launch_impl = [&](auto bias_tag) {
            constexpr bool B = decltype(bias_tag)::value;
            if (lq.is_i8 && (lq.C & 127) == 0) {
                s255_planar32_gemv_u4vec_kernel<OutT, B><<<(lq.R + 15) / 16, 128, 0, stream>>>(
                    x_rot, static_cast<const int8_t *>(lq.w), lq.sc, lq.bias, y, lq.R, lq.C);
                return;
            }
            if (!lq.is_i8 && lq.R > 5120 && (lq.C & 255) == 0) {
                s63_planar32_gemv_u4vec_kernel<OutT, B><<<(lq.R + 15) / 16, 128, 0, stream>>>(
                    x_rot, static_cast<const uint8_t *>(lq.w), lq.sc, lq.bias, y, lq.R, lq.C);
                return;
            }
            const int blocks = (lq.R + 7) / 8;
            auto dispatch_smem = [&](auto smem_k_tag) {
                constexpr int SK = decltype(smem_k_tag)::value;
                if (lq.is_i8) {
                    s255_planar32_gemv_kernel<OutT, B, SK><<<blocks, 256, 0, stream>>>(
                        x_rot, static_cast<const int8_t *>(lq.w), lq.sc, lq.bias, y, lq.R, lq.C);
                } else {
                    s63_planar32_gemv_kernel<OutT, B, SK><<<blocks, 256, 0, stream>>>(
                        x_rot, static_cast<const uint8_t *>(lq.w), lq.sc, lq.bias, y, lq.R, lq.C);
                }
            };
            if (lq.C <= 1280) dispatch_smem(std::integral_constant<int, 1280>{});
            else if (lq.C <= 5120) dispatch_smem(std::integral_constant<int, 5120>{});
            else dispatch_smem(std::integral_constant<int, 0>{});
        };
        if (hb) launch_impl(std::true_type{});
        else launch_impl(std::false_type{});
    }

    void launch_ln_fwht64(half *x, const half *res, const float *w, const float *b, half *y_rot, int M, int D) {
        if (res != nullptr) {
            fused_add_ln_fwht64_kernel<true><<<M, 256, 0, stream>>>(x, res, w, b, y_rot, D);
        } else {
            fused_add_ln_fwht64_kernel<false><<<M, 256, 0, stream>>>(x, nullptr, w, b, y_rot, D);
        }
    }

    void launch_rot64(const half *x, half *y_rot, int M, int D, const float *bias = nullptr, bool apply_gelu = false) {
        const int64_t n_grp = int64_t(M) * (D >> 6);
        const int blocks = int((n_grp + 7) / 8);
        if (bias && apply_gelu) fused_bias_gelu_fwht64_kernel<true, true><<<blocks, 256, 0, stream>>>(x, bias, y_rot, M, D);
        else if (bias) fused_bias_gelu_fwht64_kernel<true, false><<<blocks, 256, 0, stream>>>(x, bias, y_rot, M, D);
        else if (apply_gelu) fused_bias_gelu_fwht64_kernel<false, true><<<blocks, 256, 0, stream>>>(x, nullptr, y_rot, M, D);
        else fused_bias_gelu_fwht64_kernel<false, false><<<blocks, 256, 0, stream>>>(x, nullptr, y_rot, M, D);
    }

    // =============================================================================================
    // Single-clip (B = 1) Pipeline (CUDA Graph accelerated, hardened against NaN/Inf and OOM)
    // =============================================================================================

    bool compute_log_mel_gpu_slice(const float *wav_ptr, size_t wav_len, int &n_act, std::string &err) {
        if (!wav_ptr || wav_len == 0) {
            n_act = 0;
            CHECK_CUDA_ERR(cudaMemsetAsync(d_mel_f16, 0, 3000ULL * 128ULL * sizeof(half), stream), err);
            return true;
        }
        int n_wav = int(std::min<size_t>(wav_len, 480000ULL));
        const int n_pad = std::max(201, n_wav);
        h_wav_stage_.assign(size_t(n_pad), 0.0f);
        for (int i = 0; i < n_wav; ++i) {
            float v = wav_ptr[i];
            h_wav_stage_[size_t(i)] = std::isfinite(v) ? v : 0.0f;
        }
        n_wav = n_pad;
        n_act = std::min(arch.n_audio_ctx, (n_wav / 320) + 1);
        int n_total_frames = (n_wav / 160) + 1;
        int n_frames = std::max(1, std::min(3000, n_total_frames - 1));

        CHECK_CUDA_ERR(cudaMemcpyAsync(d_wav_f32, h_wav_stage_.data(), size_t(n_wav) * sizeof(float), cudaMemcpyHostToDevice, stream), err);
        stft_power_400_kernel<<<n_frames, 256, 0, stream>>>(d_wav_f32, n_wav, d_hann, d_dft_cos, d_dft_sin, d_mags_f32, n_frames);
        CHECK_CUDA_ERR(cudaGetLastError(), err);

        const float alpha = 1.0f, beta = 0.0f;
        CHECK_CUBLAS_ERR(cublasSgemm(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            128, n_frames, 201, &alpha,
            d_mel_filters_128, 201,
            d_mags_f32, 201,
            &beta, d_mel_f32, 128), err);

        const int n_act_elems = n_frames * 128;
        init_i32_kernel<<<1, 1, 0, stream>>>(d_mel_max_bits, INT32_MIN);
        log10_reduce_max_kernel<<<std::min(256, (n_act_elems + 255) / 256), 256, 0, stream>>>(d_mel_f32, n_act_elems, d_mel_max_bits);
        mel_norm_to_f16_kernel<<<256, 256, 0, stream>>>(d_mel_f32, d_mel_max_bits, d_mel_f16, n_act_elems, 3000 * 128);
        CHECK_CUDA_ERR(cudaGetLastError(), err);
        return true;
    }

    bool compute_log_mel_gpu(const std::vector<float> &wav_in, int &n_act, std::string &err) {
        return compute_log_mel_gpu_slice(wav_in.data(), wav_in.size(), n_act, err);
    }

    bool run_conv_stem(const half *in, int T_in, int C_in, const half *conv_w, const float *conv_b, int stride, half *out, int T_out, const half *pos_or_null, std::string &err) {
        half *x_col = reinterpret_cast<half *>(d_enc_pool_b);
        const int K_col = 3 * C_in;
        const int64_t col_elems = int64_t(T_out) * K_col;
        im2col_conv1d_k3_kernel<<<int((col_elems + 255) / 256), 256, 0, stream>>>(in, x_col, T_in, C_in, stride, T_out);
        CHECK_CUDA_ERR(cudaGetLastError(), err);

        const int D = arch.n_audio_state;
        const float alpha = 1.0f, beta = 0.0f;
        CHECK_CUBLAS_ERR(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            D, T_out, K_col, &alpha,
            conv_w, CUDA_R_16F, K_col,
            x_col, CUDA_R_16F, K_col,
            &beta, out, CUDA_R_16F, D,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), err);

        const int64_t out_elems = int64_t(T_out) * D;
        if (pos_or_null) {
            conv_bias_gelu_pos_f16_kernel<true><<<int((out_elems + 255) / 256), 256, 0, stream>>>(out, conv_b, pos_or_null, T_out, D);
        } else {
            conv_bias_gelu_pos_f16_kernel<false><<<int((out_elems + 255) / 256), 256, 0, stream>>>(out, conv_b, nullptr, T_out, D);
        }
        CHECK_CUDA_ERR(cudaGetLastError(), err);
        return true;
    }

    bool encode_compact(int n_act, bool use_pi0, int &M_out, bool &used_pi0, std::string &err) {
        const int D = arch.n_audio_state;
        const int nh = arch.n_audio_head;
        int n_win = 0;
        used_pi0 = cuckoo_whisper::compute_pi0_schedule(
            n_act, use_pi0, pi0_tail_imp.data(), n_win, h_tail_pos_buf, h_tail_bias_buf, arch.n_audio_ctx, 96, 48);

        half *conv1_out = reinterpret_cast<half *>(d_enc_pool_a);
        const float *tail_bias_gpu = nullptr;
        if (!used_pi0) {
            M_out = arch.n_audio_ctx;
            if (!run_conv_stem(d_mel_f16, 3000, arch.n_mels, d_conv1_w, d_conv1_b, 1, conv1_out, 3000, nullptr, err)) return false;
            if (!run_conv_stem(conv1_out, 3000, D, d_conv2_w, d_conv2_b, 2, d_enc_x, M_out, d_enc_pos, err)) return false;
        } else {
            int T_mel_act = n_win * 2;
            if (!run_conv_stem(d_mel_f16, T_mel_act, arch.n_mels, d_conv1_w, d_conv1_b, 1, conv1_out, T_mel_act, nullptr, err)) return false;
            if (!run_conv_stem(conv1_out, T_mel_act, D, d_conv2_w, d_conv2_b, 2, d_enc_x, n_win, d_enc_pos, err)) return false;

            int n_tail = int(h_tail_pos_buf.size());
            M_out = n_win + n_tail;
            CHECK_CUDA_ERR(cudaMemcpyAsync(d_tail_pos, h_tail_pos_buf.data(), size_t(n_tail) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);
            CHECK_CUDA_ERR(cudaMemcpyAsync(d_tail_bias, h_tail_bias_buf.data(), size_t(M_out) * sizeof(float), cudaMemcpyHostToDevice, stream), err);

            const int64_t t_elems = int64_t(n_tail) * D;
            pi0_fill_tail_kernel<<<int((t_elems + 255) / 256), 256, 0, stream>>>(
                d_pi0_sil_vec, d_enc_pos, d_tail_pos, d_enc_x + int64_t(n_win) * D, n_tail, D);
            CHECK_CUDA_ERR(cudaGetLastError(), err);
            tail_bias_gpu = d_tail_bias;
        }

        half *d_qkv = reinterpret_cast<half *>(d_enc_pool_a);
        half *d_act = d_qkv + int64_t(M_out) * 3 * D;
        half *d_P_buf = reinterpret_cast<half *>(d_enc_pool_a + (16ULL << 20));
        float *d_S_buf = reinterpret_cast<float *>(d_enc_pool_b);
        half *d_mlp = reinterpret_cast<half *>(d_enc_pool_a);
        half *d_mlp_rot = reinterpret_cast<half *>(d_enc_pool_b);

        const int max_heads_chunk = std::max(1, std::min(nh, int((32ULL << 20) / (size_t(M_out) * size_t(M_out) * sizeof(float)))));
        const float attn_scale = 1.0f / std::sqrt(float(D / nh));
        const float alpha1 = 1.0f, beta0 = 0.0f;

        half *pending_res = nullptr;
        for (const GpuEncBlock &b : enc_blocks) {
            launch_ln_fwht64(d_enc_x, pending_res, b.attn_ln_w, b.attn_ln_b, d_enc_h, M_out, D);
            if (b.qkv.valid) {
                if (!run_linear_gemm(b.qkv, d_enc_h, d_qkv, M_out, true, err)) return false;
            } else {
                if (!run_linear_gemm(b.q, d_enc_h, d_qkv, M_out, true, err) ||
                    !run_linear_gemm(b.k, d_enc_h, d_qkv + int64_t(M_out) * D, M_out, false, err) ||
                    !run_linear_gemm(b.v, d_enc_h, d_qkv + int64_t(M_out) * 2 * D, M_out, true, err)) return false;
            }
            const int qkv_ld = b.qkv.valid ? (3 * D) : D;
            const half *q_base = d_qkv;
            const half *k_base = b.qkv.valid ? (d_qkv + D) : (d_qkv + int64_t(M_out) * D);
            const half *v_base = b.qkv.valid ? (d_qkv + 2 * D) : (d_qkv + int64_t(M_out) * 2 * D);

            for (int h0 = 0; h0 < nh; h0 += max_heads_chunk) {
                int hc = std::min(max_heads_chunk, nh - h0);
                CHECK_CUBLAS_ERR(cublasGemmStridedBatchedEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    M_out, M_out, 64, &attn_scale,
                    k_base + h0 * 64, CUDA_R_16F, qkv_ld, 64,
                    q_base + h0 * 64, CUDA_R_16F, qkv_ld, 64,
                    &beta0, d_S_buf, CUDA_R_32F, M_out, int64_t(M_out) * M_out,
                    hc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), err);
                enc_softmax_bias_f32_to_f16_kernel<<<hc * M_out, 256, 0, stream>>>(d_S_buf, tail_bias_gpu, d_P_buf, M_out, hc);
                CHECK_CUDA_ERR(cudaGetLastError(), err);
                CHECK_CUBLAS_ERR(cublasGemmStridedBatchedEx(
                    cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    64, M_out, M_out, &alpha1,
                    v_base + h0 * 64, CUDA_R_16F, qkv_ld, 64,
                    d_P_buf, CUDA_R_16F, M_out, int64_t(M_out) * M_out,
                    &beta0, d_act + h0 * 64, CUDA_R_16F, D, 64,
                    hc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), err);
            }
            launch_rot64(d_act, d_enc_h, M_out, D, nullptr, false);
            if (!run_linear_gemm(b.o, d_enc_h, d_act, M_out, true, err)) return false;

            launch_ln_fwht64(d_enc_x, d_act, b.mlp_ln_w, b.mlp_ln_b, d_enc_h, M_out, D);
            if (!run_linear_gemm(b.mlp1, d_enc_h, d_mlp, M_out, false, err)) return false;
            launch_rot64(d_mlp, d_mlp_rot, M_out, b.mlp1.R, b.mlp1.bias, true);
            if (!run_linear_gemm(b.mlp2, d_mlp_rot, d_enc_h, M_out, true, err)) return false;
            pending_res = d_enc_h;
        }
        if (pending_res) {
            layernorm_f16_kernel<true><<<M_out, 256, 0, stream>>>(
                d_enc_x, pending_res, d_enc_ln_post_w, d_enc_ln_post_b, d_enc_h, D);
        } else {
            layernorm_f16_kernel<false><<<M_out, 256, 0, stream>>>(
                d_enc_x, nullptr, d_enc_ln_post_w, d_enc_ln_post_b, d_enc_h, D);
        }
        CHECK_CUDA_ERR(cudaGetLastError(), err);
        return true;
    }

    bool prepare_cross_kv(int M_xa, const std::vector<float> *cross_log_m_or_null, int &out_cap, std::string &err) {
        const int D = arch.n_text_state;
        const int nh = arch.n_text_head;
        const int NL = arch.n_text_layer;
        if (!ensure_cross_pool(M_xa, out_cap, err)) return false;

        h_mxa_buf = int32_t(M_xa);
        CHECK_CUDA_ERR(cudaMemcpyAsync(d_mxa, &h_mxa_buf, sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);

        const char *no_cg = std::getenv("CUCKOO_NO_CUDAGRAPH");
        bool use_cg = !(no_cg && std::strcmp(no_cg, "1") == 0);
        if (use_cg && cross.graph_exec == nullptr) {
            fill_f32_kernel<<<(out_cap + 255) / 256, 256, 0, stream>>>(cross.d_cross_bias, out_cap, 0.0f);
            if (!capture_decode_graph(out_cap, err)) return false;
        }

        const size_t self_bytes = size_t(NL) * size_t(nh) * size_t(arch.n_text_ctx) * 64ULL * sizeof(half);
        CHECK_CUDA_ERR(cudaMemsetAsync(d_self_k, 0, self_bytes, stream), err);
        CHECK_CUDA_ERR(cudaMemsetAsync(d_self_v, 0, self_bytes, stream), err);

        if (cross_log_m_or_null && !cross_log_m_or_null->empty()) {
            CHECK_CUDA_ERR(cudaMemcpyAsync(
                cross.d_cross_bias, cross_log_m_or_null->data(),
                size_t(M_xa) * sizeof(float), cudaMemcpyHostToDevice, stream), err);
        } else {
            fill_f32_kernel<<<(M_xa + 255) / 256, 256, 0, stream>>>(cross.d_cross_bias, M_xa, 0.0f);
        }
        if (M_xa < out_cap) {
            fill_f32_kernel<<<(out_cap - M_xa + 255) / 256, 256, 0, stream>>>(
                cross.d_cross_bias + M_xa, out_cap - M_xa, -1e38f);
        }

        launch_rot64(d_enc_h, d_enc_x, M_xa, D, nullptr, false);
        half *d_ca_tmp = reinterpret_cast<half *>(d_enc_pool_a);
        const int64_t hm_tot = int64_t(M_xa) * D;
        const int hm_blk = int((hm_tot + 255) / 256);
        const size_t layer_stride = size_t(nh) * size_t(out_cap) * 64ULL;

        for (int l = 0; l < NL; ++l) {
            const GpuDecBlock &b = dec_blocks[size_t(l)];
            half *ck_dst = cross.d_cross_k + size_t(l) * layer_stride;
            half *cv_dst = cross.d_cross_v + size_t(l) * layer_stride;
            if (b.ca_kv.valid) {
                if (!run_linear_gemm(b.ca_kv, d_enc_x, d_ca_tmp, M_xa, true, err)) return false;
                pack_head_major_f16_kernel<<<hm_blk, 256, 0, stream>>>(d_ca_tmp, 2 * D, ck_dst, M_xa, out_cap, nh);
                pack_head_major_f16_kernel<<<hm_blk, 256, 0, stream>>>(d_ca_tmp + D, 2 * D, cv_dst, M_xa, out_cap, nh);
            } else {
                if (!run_linear_gemm(b.ca_k, d_enc_x, d_ca_tmp, M_xa, false, err)) return false;
                pack_head_major_f16_kernel<<<hm_blk, 256, 0, stream>>>(d_ca_tmp, D, ck_dst, M_xa, out_cap, nh);
                if (!run_linear_gemm(b.ca_v, d_enc_x, d_ca_tmp, M_xa, true, err)) return false;
                pack_head_major_f16_kernel<<<hm_blk, 256, 0, stream>>>(d_ca_tmp, D, cv_dst, M_xa, out_cap, nh);
            }
            CHECK_CUDA_ERR(cudaGetLastError(), err);
        }
        return true;
    }

    /** Copy one slot's already-encoded Cross-KV from `batch_ws` into `cross` bucket for rare temperature fallback. */
    bool copy_batch_slot_to_cross_bucket(int slot, int B_dec, int M_xa, int M_cap, int &out_cap, std::string &err) {
        const int nh = arch.n_text_head;
        const int NL = arch.n_text_layer;
        if (!ensure_cross_pool(M_xa, out_cap, err)) return false;

        h_mxa_buf = int32_t(M_xa);
        CHECK_CUDA_ERR(cudaMemcpyAsync(d_mxa, &h_mxa_buf, sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);

        const char *no_cg = std::getenv("CUCKOO_NO_CUDAGRAPH");
        bool use_cg = !(no_cg && std::strcmp(no_cg, "1") == 0);
        if (use_cg && cross.graph_exec == nullptr) {
            fill_f32_kernel<<<(out_cap + 255) / 256, 256, 0, stream>>>(cross.d_cross_bias, out_cap, 0.0f);
            if (!capture_decode_graph(out_cap, err)) return false;
        }

        CHECK_CUDA_ERR(cudaMemcpyAsync(
            cross.d_cross_bias, batch_ws.d_cross_bias + size_t(slot) * size_t(M_cap),
            size_t(M_xa) * sizeof(float), cudaMemcpyDeviceToDevice, stream), err);
        if (M_xa < out_cap) {
            fill_f32_kernel<<<(out_cap - M_xa + 255) / 256, 256, 0, stream>>>(
                cross.d_cross_bias + M_xa, out_cap - M_xa, -1e38f);
        }

        const size_t src_layer_stride = size_t(B_dec) * size_t(nh) * size_t(M_cap) * 64ULL;
        const size_t dst_layer_stride = size_t(nh) * size_t(out_cap) * 64ULL;
        const size_t row_bytes = size_t(M_xa) * 64ULL * sizeof(half);
        for (int l = 0; l < NL; ++l) {
            for (int h = 0; h < nh; ++h) {
                const half *sk = batch_ws.d_cross_k + size_t(l) * src_layer_stride + (size_t(slot) * size_t(nh) + size_t(h)) * size_t(M_cap) * 64ULL;
                const half *sv = batch_ws.d_cross_v + size_t(l) * src_layer_stride + (size_t(slot) * size_t(nh) + size_t(h)) * size_t(M_cap) * 64ULL;
                half *dk = cross.d_cross_k + size_t(l) * dst_layer_stride + size_t(h) * size_t(out_cap) * 64ULL;
                half *dv = cross.d_cross_v + size_t(l) * dst_layer_stride + size_t(h) * size_t(out_cap) * 64ULL;
                CHECK_CUDA_ERR(cudaMemcpyAsync(dk, sk, row_bytes, cudaMemcpyDeviceToDevice, stream), err);
                CHECK_CUDA_ERR(cudaMemcpyAsync(dv, sv, row_bytes, cudaMemcpyDeviceToDevice, stream), err);
            }
        }
        return true;
    }

    void m1_step_body(int cap) {
        const int D = arch.n_text_state;
        const int nh = arch.n_text_head;
        const int NL = arch.n_text_layer;
        const int n_ctx = arch.n_text_ctx;
        const int d_mlp = dec_blocks[0].mlp1.R;
        const float sdpa_scale = 1.0f / std::sqrt(float(D / nh));
        const size_t self_layer_stride = size_t(nh) * size_t(n_ctx) * 64ULL;
        const size_t cross_layer_stride = size_t(nh) * size_t(cap) * 64ULL;

        if (!tok_emb.is_i8) {
            embed_u4_add_pos_kernel<<<1, 320, 0, stream>>>(
                d_tok, d_pos, static_cast<const uint8_t *>(tok_emb.w), tok_emb.sc, d_dec_pos, d_m1_x, D, arch.n_vocab, n_ctx);
        } else {
            embed_i8_add_pos_kernel<<<1, 320, 0, stream>>>(
                d_tok, d_pos, static_cast<const int8_t *>(tok_emb.w), tok_emb.sc, d_dec_pos, d_m1_x, D, arch.n_vocab, n_ctx);
        }

        const half *pending_res = nullptr;
        for (int l = 0; l < NL; ++l) {
            const GpuDecBlock &b = dec_blocks[size_t(l)];
            launch_ln_fwht64(d_m1_x, pending_res, b.attn_ln_w, b.attn_ln_b, d_m1_hrot, 1, D);
            if (b.qkv.valid) {
                launch_gemv<half>(b.qkv, d_m1_hrot, d_m1_qkv, true);
            } else {
                launch_gemv<half>(b.q, d_m1_hrot, d_m1_qkv, true);
                launch_gemv<half>(b.k, d_m1_hrot, d_m1_qkv + D, false);
                launch_gemv<half>(b.v, d_m1_hrot, d_m1_qkv + 2 * D, true);
            }

            half *sk = d_self_k + size_t(l) * self_layer_stride;
            half *sv = d_self_v + size_t(l) * self_layer_stride;
            fused_m1_self_attn_fwht64_kernel<<<nh, 32, 0, stream>>>(
                d_m1_qkv, sk, sv, d_pos, d_m1_hrot, sdpa_scale, D, n_ctx);
            launch_gemv<half>(b.o, d_m1_hrot, d_m1_proj, true);

            launch_ln_fwht64(d_m1_x, d_m1_proj, b.ca_ln_w, b.ca_ln_b, d_m1_hrot, 1, D);
            launch_gemv<half>(b.ca_q, d_m1_hrot, d_m1_proj, true);
            const half *ck = cross.d_cross_k + size_t(l) * cross_layer_stride;
            const half *cv = cross.d_cross_v + size_t(l) * cross_layer_stride;
            dim3 ca_grid(nh, kCrossNSplits);
            m1_cross_attn_split_kernel<<<ca_grid, 32, 0, stream>>>(
                d_m1_proj, ck, cv, cross.d_cross_bias, d_m1_ca_po, d_m1_ca_pm, d_m1_ca_pl, sdpa_scale, d_mxa, cap);
            m1_cross_attn_reduce_fwht64_kernel<<<nh, 32, 0, stream>>>(
                d_m1_ca_po, d_m1_ca_pm, d_m1_ca_pl, d_m1_hrot);
            launch_gemv<half>(b.ca_o, d_m1_hrot, d_m1_proj, true);

            launch_ln_fwht64(d_m1_x, d_m1_proj, b.mlp_ln_w, b.mlp_ln_b, d_m1_hrot, 1, D);
            launch_gemv<half>(b.mlp1, d_m1_hrot, d_m1_mlp, true);
            launch_rot64(d_m1_mlp, d_m1_mlp_rot, 1, d_mlp, nullptr, true);
            launch_gemv<half>(b.mlp2, d_m1_mlp_rot, d_m1_proj, true);
            pending_res = d_m1_proj;
        }

        launch_ln_fwht64(d_m1_x, pending_res, d_dec_ln_w, d_dec_ln_b, d_m1_hrot, 1, D);
        launch_gemv<float>(tok_emb, d_m1_hrot, d_m1_logits, false);
        argmax_f32_kernel<<<1, 512, 0, stream>>>(d_m1_logits, d_nxt, arch.n_vocab);
    }

    bool capture_decode_graph(int cap, std::string &err) {
        CHECK_CUDA_ERR(cudaMemsetAsync(d_tok, 0, 2 * sizeof(int32_t), stream), err);
        for (int w = 0; w < 2; ++w) {
            m1_step_body(cap);
            CHECK_CUDA_ERR(cudaGetLastError(), err);
        }
        CHECK_CUDA_ERR(cudaStreamSynchronize(stream), err);

        CHECK_CUDA_ERR(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), err);
        m1_step_body(cap);
        CHECK_CUDA_ERR(cudaStreamEndCapture(stream, &cross.graph), err);
        CHECK_CUDA_ERR(cudaGraphInstantiate(&cross.graph_exec, cross.graph, nullptr, nullptr, 0), err);

        const size_t self_bytes = size_t(arch.n_text_layer) * size_t(arch.n_text_head) * size_t(arch.n_text_ctx) * 64ULL * sizeof(half);
        CHECK_CUDA_ERR(cudaMemsetAsync(d_self_k, 0, self_bytes, stream), err);
        CHECK_CUDA_ERR(cudaMemsetAsync(d_self_v, 0, self_bytes, stream), err);
        CHECK_CUDA_ERR(cudaStreamSynchronize(stream), err);
        return true;
    }

    bool run_m1_step(int tok, int pos, int cap, int32_t &next_tok_out, std::string &err) {
        int32_t h_pair[2] = { tok, pos };
        CHECK_CUDA_ERR(cudaMemcpyAsync(d_tok, h_pair, sizeof(h_pair), cudaMemcpyHostToDevice, stream), err);

        const char *no_cg = std::getenv("CUCKOO_NO_CUDAGRAPH");
        if (!(no_cg && std::strcmp(no_cg, "1") == 0) && cross.graph_exec != nullptr) {
            CHECK_CUDA_ERR(cudaGraphLaunch(cross.graph_exec, stream), err);
        } else {
            m1_step_body(cap);
            CHECK_CUDA_ERR(cudaGetLastError(), err);
        }
        CHECK_CUDA_ERR(cudaMemcpyAsync(&next_tok_out, d_nxt, sizeof(int32_t), cudaMemcpyDeviceToHost, stream), err);
        CHECK_CUDA_ERR(cudaStreamSynchronize(stream), err);
        return true;
    }

    bool decode_window_whisper(
        int cap,
        std::string &lang_inout,
        double &lang_prob_inout,
        const std::string &task,
        int max_tok,
        bool with_timestamps,
        double temperature,
        std::mt19937 &rng,
        cuckoo_whisper::WhisperWindowResult &res_out,
        std::string &err
    ) {
        const size_t self_bytes = size_t(arch.n_text_layer) * size_t(arch.n_text_head) * size_t(arch.n_text_ctx) * 64ULL * sizeof(half);
        CHECK_CUDA_ERR(cudaMemsetAsync(d_self_k, 0, self_bytes, stream), err);
        CHECK_CUDA_ERR(cudaMemsetAsync(d_self_v, 0, self_bytes, stream), err);
        int32_t nxt = 0;

        if (!run_m1_step(tokenizer.sot, 0, cap, nxt, err)) return false;

        std::vector<float> logits_h(size_t(arch.n_vocab));
        CHECK_CUDA_ERR(cudaMemcpyAsync(logits_h.data(), d_m1_logits, logits_h.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), err);
        CHECK_CUDA_ERR(cudaStreamSynchronize(stream), err);

        double no_speech_prob = 0.0;
        if (tokenizer.no_speech >= 0 && size_t(tokenizer.no_speech) < logits_h.size()) {
            double lmax = -1e38;
            for (float v : logits_h) if (std::isfinite(v) && double(v) > lmax) lmax = double(v);
            double lsum = 0.0;
            for (float v : logits_h) if (std::isfinite(v)) lsum += std::exp(double(v) - lmax);
            if (lsum > 0.0 && std::isfinite(logits_h[size_t(tokenizer.no_speech)])) {
                no_speech_prob = std::exp(double(logits_h[size_t(tokenizer.no_speech)]) - lmax) / lsum;
            }
        }

        if (lang_inout.empty()) {
            double lmax = -1e38;
            size_t best_idx = 0;
            bool found_finite = false;
            for (size_t i = 0; i < tokenizer.lang_token_ids.size(); ++i) {
                int tid = tokenizer.lang_token_ids[i];
                if (tid < 0 || size_t(tid) >= logits_h.size()) continue;
                float v = logits_h[size_t(tid)];
                if (std::isfinite(v) && (!found_finite || double(v) > lmax)) {
                    lmax = double(v);
                    best_idx = i;
                    found_finite = true;
                }
            }
            double lsum = 0.0;
            for (int tid : tokenizer.lang_token_ids) {
                if (tid < 0 || size_t(tid) >= logits_h.size()) continue;
                float v = logits_h[size_t(tid)];
                if (found_finite && std::isfinite(v)) lsum += std::exp(double(v) - lmax);
            }
            lang_inout = (tokenizer.lang_codes.empty() || best_idx >= tokenizer.lang_codes.size()) ? "en" : tokenizer.lang_codes[best_idx];
            lang_prob_inout = (std::isfinite(lsum) && lsum > 0.0) ? (1.0 / lsum) : 1.0;
        }

        const int lang_id = tokenizer.lang_token_for(lang_inout);
        const int task_id = tokenizer.task_token_for(task);
        if (lang_id < 0) { err = "Unsupported language: " + lang_inout; return false; }

        if (!run_m1_step(lang_id, 1, cap, nxt, err)) return false;
        if (!run_m1_step(task_id, 2, cap, nxt, err)) return false;
        int pos_base = 3;
        if (!with_timestamps) {
            if (!run_m1_step(tokenizer.no_timestamps, 3, cap, nxt, err)) return false;
            pos_base = 4;
        }

        res_out = cuckoo_whisper::WhisperWindowResult{};
        res_out.no_speech_prob = no_speech_prob;
        double sum_logprobs = 0.0;
        // Audit fix [P2]: allow full n_text_ctx - pos_base tokens and skip wasted decode after last token
        const int limit = std::min(std::max(1, max_tok), arch.n_text_ctx - pos_base);
        res_out.gen_ids.reserve(size_t(limit));

        for (int step = 0; step < limit; ++step) {
            CHECK_CUDA_ERR(cudaMemcpyAsync(logits_h.data(), d_m1_logits, logits_h.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), err);
            CHECK_CUDA_ERR(cudaStreamSynchronize(stream), err);
            cuckoo_whisper::apply_whisper_logit_filters(logits_h, res_out.gen_ids, tokenizer, with_timestamps, 50);
            double lse = 0.0;
            int chosen = cuckoo_whisper::sample_whisper_token(logits_h, temperature, rng, tokenizer, lse);
            if (std::isfinite(lse) && chosen >= 0 && size_t(chosen) < logits_h.size() && std::isfinite(logits_h[size_t(chosen)])) {
                sum_logprobs += double(logits_h[size_t(chosen)]) - lse;
            }
            res_out.gen_ids.push_back(chosen);
            if (chosen == tokenizer.eot) break;
            if (step + 1 >= limit) break;
            const int next_pos = pos_base + step;
            if (next_pos >= arch.n_text_ctx) break;
            int32_t dummy_nxt = 0;
            if (!run_m1_step(chosen, next_pos, cap, dummy_nxt, err)) return false;
        }

        const bool ended_eot = (!res_out.gen_ids.empty() && res_out.gen_ids.back() == tokenizer.eot);
        res_out.tokens.assign(
            res_out.gen_ids.begin(),
            ended_eot ? (res_out.gen_ids.end() - 1) : res_out.gen_ids.end()
        );
        res_out.text = cuckoo_whisper::trim_ascii_ws(tokenizer.decode_tokens(res_out.tokens));
        res_out.compression_ratio = cuckoo_whisper::whisper_compression_ratio(res_out.text);
        res_out.avg_logprob = sum_logprobs / double(std::max<size_t>(1, res_out.gen_ids.size()));
        return true;
    }

    bool decode_with_fallback(
        int M_xa,
        const std::vector<float> *cross_log_m_or_null,
        std::string &lang_inout,
        double &lang_prob_out,
        const std::string &task,
        int max_tok,
        bool with_timestamps,
        cuckoo_whisper::WhisperWindowResult &res_out,
        std::string &err
    ) {
        int cap = 0;
        if (!prepare_cross_kv(M_xa, cross_log_m_or_null, cap, err)) return false;
        lang_prob_out = 1.0;
        static const double kTemps[6] = {0.0, 0.2, 0.4, 0.6, 0.8, 1.0};
        std::mt19937 rng(0);
        for (double temp : kTemps) {
            if (!decode_window_whisper(
                    cap, lang_inout, lang_prob_out, task, max_tok,
                    with_timestamps, temp, rng, res_out, err)) {
                return false;
            }
            bool needs_fb = false;
            if (res_out.compression_ratio > 2.4) needs_fb = true;
            if (res_out.avg_logprob < -1.0) needs_fb = true;
            if (res_out.no_speech_prob > 0.6) needs_fb = false;
            if (!needs_fb) break;
        }
        return true;
    }

    DecodeResult transcribe_pcm(
        const std::vector<float> &wav,
        const std::string &lang_in,
        const std::string &task,
        bool use_pi0,
        int max_tok,
        bool experimental_silence_split
    ) {
        std::lock_guard<std::mutex> lk(infer_mtx_);
        DecodeResult out;
        out.duration_s = double(wav.size()) / 16000.0;
        if (!loaded_) {
            out.ok = false;
            out.error = "CuckooWhisperCUDA model is not loaded";
            return out;
        }
        cudaError_t dev_err = cudaSetDevice(device_id);
        if (dev_err != cudaSuccess) {
            out.ok = false;
            out.error = std::string("cudaSetDevice failed: ") + cudaGetErrorString(dev_err);
            return out;
        }
        if (task != "transcribe" && task != "translate") {
            out.ok = false;
            out.error = "Invalid task (expected transcribe or translate): " + task;
            return out;
        }
        std::string active_lang;
        if (!cuckoo_whisper::normalize_language(lang_in, active_lang)) {
            out.ok = false;
            out.error = "Unsupported language: " + lang_in;
            return out;
        }
        if (wav.empty()) {
            out.ok = true;
            out.language = active_lang.empty() ? "en" : active_lang;
            return out;
        }

        double tot_enc_ms = 0.0, tot_dec_ms = 0.0;
        double first_lang_prob = 1.0;
        bool have_lang_prob = false;

        if (experimental_silence_split) {
            auto spans = cuckoo_whisper::split_audio_30s(wav, true);
            std::mt19937 rng(0);
            for (const auto &sp : spans) {
                std::vector<float> chunk(wav.begin() + std::ptrdiff_t(sp.first), wav.begin() + std::ptrdiff_t(sp.second));
                for (float &v : chunk) if (!std::isfinite(v)) v = 0.0f;
                if (spans.size() > 1) {
                    double sq = 0.0;
                    for (float v : chunk) sq += double(v) * double(v);
                    if (std::sqrt(sq / std::max<size_t>(1, chunk.size()) + 1e-12) < 1e-4) continue;
                }
                std::string err;
                int n_act = 0;
                if (!compute_log_mel_gpu(chunk, n_act, err)) { out.ok = false; out.error = err; return out; }
                auto t0 = std::chrono::steady_clock::now();
                int M_xa = 1500;
                bool used_pi0 = false;
                if (!encode_compact(n_act, use_pi0, M_xa, used_pi0, err)) { out.ok = false; out.error = err; return out; }
                if (cudaStreamSynchronize(stream) != cudaSuccess) { out.ok = false; out.error = "CUDA sync failed after encode"; return out; }
                tot_enc_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

                auto t1 = std::chrono::steady_clock::now();
                cuckoo_whisper::WhisperWindowResult res_w;
                double lprob = 1.0;
                int cap = 0;
                if (!prepare_cross_kv(M_xa, used_pi0 ? &h_tail_bias_buf : nullptr, cap, err) ||
                    !decode_window_whisper(cap, active_lang, lprob, task, max_tok, false, 0.0, rng, res_w, err)) {
                    out.ok = false; out.error = err; return out;
                }
                tot_dec_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
                if (!have_lang_prob) { first_lang_prob = lprob; have_lang_prob = true; }
                out.gen_ids.insert(out.gen_ids.end(), res_w.gen_ids.begin(), res_w.gen_ids.end());
                if (!res_w.text.empty()) {
                    out.segments.push_back({double(sp.first) / 16000.0, double(sp.second) / 16000.0, res_w.text});
                    if (!out.text.empty()) out.text += " ";
                    out.text += res_w.text;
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
                std::string err;
                int n_act = 0;
                if (!compute_log_mel_gpu_slice(wav.data() + s_samp, e_samp - s_samp, n_act, err)) {
                    out.ok = false; out.error = err; return out;
                }
                auto t0 = std::chrono::steady_clock::now();
                int M_xa = 1500;
                bool used_pi0 = false;
                if (!encode_compact(n_act, use_pi0, M_xa, used_pi0, err)) { out.ok = false; out.error = err; return out; }
                if (cudaStreamSynchronize(stream) != cudaSuccess) { out.ok = false; out.error = "CUDA sync failed after encode"; return out; }
                tot_enc_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

                auto t1 = std::chrono::steady_clock::now();
                cuckoo_whisper::WhisperWindowResult res_w;
                double lprob = 1.0;
                if (!decode_with_fallback(M_xa, used_pi0 ? &h_tail_bias_buf : nullptr, active_lang, lprob, task, max_tok, true, res_w, err)) {
                    out.ok = false; out.error = err; return out;
                }
                tot_dec_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
                if (!have_lang_prob) { first_lang_prob = lprob; have_lang_prob = true; }

                cuckoo_whisper::whisper_advance_window(
                    res_w, tokenizer, seek, content_frames, segment_size,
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
        out.language_prob = first_lang_prob;
        out.t_enc_ms = tot_enc_ms;
        out.t_dec_ms = tot_dec_ms;
        return out;
    }

    DecodeResult transcribe_wav(
        const std::string &wav_path,
        const std::string &lang,
        const std::string &task,
        bool use_pi0,
        int max_tok,
        bool experimental_silence_split
    ) {
        std::vector<float> wav;
        std::string err;
        if (!cuckoo_whisper::read_wav_16k_mono(wav_path, wav, err)) {
            DecodeResult r;
            r.ok = false;
            r.error = err;
            return r;
        }
        return transcribe_pcm(wav, lang, task, use_pi0, max_tok, experimental_silence_split);
    }

    // =============================================================================================
    // Dynamic Batched CUDA GPU Pipeline (B_dec up to 256..512 on H200, auto-clamped on L4/T4)
    // =============================================================================================

    bool layout_batch_workspace(
        int B_dec,
        int B_enc,
        int M_cap,
        int T_mel_max,
        int T_self_cap,
        size_t tot_wav_elems,
        size_t tot_frames,
        int b_attn_chunk,
        std::string &err
    ) {
        const int NL_dec = arch.n_text_layer;
        const int nh = arch.n_text_head;
        const int D = arch.n_audio_state;
        const int d_mlp = dec_blocks[0].mlp1.R;
        const int V = arch.n_vocab;

        const size_t cross_kv_elems = size_t(NL_dec) * size_t(B_dec) * size_t(nh) * size_t(M_cap) * 64ULL;
        const size_t self_kv_elems = size_t(NL_dec) * size_t(B_dec) * size_t(nh) * size_t(T_self_cap) * 64ULL;

        auto do_kv_layout = [&]() {
            batch_ws.d_cross_k = batch_ws.kv_arena.reserve<half>(cross_kv_elems);
            batch_ws.d_cross_v = batch_ws.kv_arena.reserve<half>(cross_kv_elems);
            batch_ws.d_cross_bias = batch_ws.kv_arena.reserve<float>(size_t(B_dec) * size_t(M_cap));
            batch_ws.d_mxa_slot = batch_ws.kv_arena.reserve<int32_t>(size_t(B_dec));
            batch_ws.d_self_k = batch_ws.kv_arena.reserve<half>(self_kv_elems);
            batch_ws.d_self_v = batch_ws.kv_arena.reserve<half>(self_kv_elems);
        };
        batch_ws.kv_arena.begin_count();
        do_kv_layout();
        if (!batch_ws.kv_arena.ensure_capacity(err)) return false;
        batch_ws.kv_arena.reset_assign();
        do_kv_layout();

        const size_t pool_a_halfs = std::max<size_t>({
            size_t(B_enc) * size_t(T_mel_max) * size_t(D),
            size_t(B_enc) * size_t(M_cap) * size_t(4) * size_t(D),
            size_t(B_enc) * size_t(M_cap) * size_t(d_mlp)
        });
        const size_t im2col_bytes = size_t(B_enc) * std::max<size_t>(
            size_t(T_mel_max) * 3ULL * 128ULL,
            size_t(M_cap) * 3ULL * size_t(D)
        ) * sizeof(half);
        const size_t attn_sp_bytes = align256(size_t(b_attn_chunk) * size_t(M_cap) * size_t(M_cap) * sizeof(float))
                                   + align256(size_t(b_attn_chunk) * size_t(M_cap) * size_t(M_cap) * sizeof(half));
        const size_t mlp_rot_bytes = size_t(B_enc) * size_t(M_cap) * size_t(d_mlp) * sizeof(half);
        const size_t pool_b_bytes = std::max<size_t>({ im2col_bytes, attn_sp_bytes, mlp_rot_bytes });

        auto do_scratch_layout = [&]() {
            batch_ws.d_wav_cat = batch_ws.scratch_arena.reserve<float>(std::max<size_t>(1, tot_wav_elems));
            batch_ws.d_wav_off = batch_ws.scratch_arena.reserve<int32_t>(size_t(B_enc));
            batch_ws.d_wav_len = batch_ws.scratch_arena.reserve<int32_t>(size_t(B_enc));
            batch_ws.d_frame_clip = batch_ws.scratch_arena.reserve<int32_t>(std::max<size_t>(1, tot_frames));
            batch_ws.d_frame_local_t = batch_ws.scratch_arena.reserve<int32_t>(std::max<size_t>(1, tot_frames));
            batch_ws.d_mel_frame_off = batch_ws.scratch_arena.reserve<int32_t>(size_t(B_enc));
            batch_ws.d_mel_nframes = batch_ws.scratch_arena.reserve<int32_t>(size_t(B_enc));
            batch_ws.d_mel_max_bits = batch_ws.scratch_arena.reserve<int32_t>(size_t(B_enc));
            batch_ws.d_mags_f32 = batch_ws.scratch_arena.reserve<float>(std::max<size_t>(1, tot_frames) * 201ULL);
            batch_ws.d_mel_f32 = batch_ws.scratch_arena.reserve<float>(std::max<size_t>(1, tot_frames) * 128ULL);
            batch_ws.d_mel_f16 = batch_ws.scratch_arena.reserve<half>(size_t(B_enc) * size_t(T_mel_max) * 128ULL);

            batch_ws.d_t_mel_act = batch_ws.scratch_arena.reserve<int32_t>(size_t(B_enc));
            batch_ws.d_n_win = batch_ws.scratch_arena.reserve<int32_t>(size_t(B_enc));
            batch_ws.d_n_tail = batch_ws.scratch_arena.reserve<int32_t>(size_t(B_enc));
            batch_ws.d_tail_pos = batch_ws.scratch_arena.reserve<int32_t>(size_t(B_enc) * size_t(M_cap));
            batch_ws.d_enc_mxa = batch_ws.scratch_arena.reserve<int32_t>(size_t(B_enc));
            batch_ws.d_enc_tail_bias = batch_ws.scratch_arena.reserve<float>(size_t(B_enc) * size_t(M_cap));
            batch_ws.d_enc_x = batch_ws.scratch_arena.reserve<half>(size_t(B_enc) * size_t(M_cap) * size_t(D));
            batch_ws.d_enc_h = batch_ws.scratch_arena.reserve<half>(size_t(B_enc) * size_t(M_cap) * size_t(D));
            batch_ws.d_enc_pool_a = batch_ws.scratch_arena.reserve<half>(pool_a_halfs);
            batch_ws.d_enc_pool_b = reinterpret_cast<half *>(batch_ws.scratch_arena.reserve_bytes(pool_b_bytes));

            batch_ws.d_active_slots = batch_ws.scratch_arena.reserve<int32_t>(size_t(B_dec));
            batch_ws.d_tok = batch_ws.scratch_arena.reserve<int32_t>(size_t(B_dec));
            batch_ws.d_pos = batch_ws.scratch_arena.reserve<int32_t>(size_t(B_dec));
            batch_ws.d_last_was_ts = batch_ws.scratch_arena.reserve<uint8_t>(size_t(B_dec));
            batch_ws.d_penult_was_ts = batch_ws.scratch_arena.reserve<uint8_t>(size_t(B_dec));
            batch_ws.d_last_seen_ts = batch_ws.scratch_arena.reserve<int32_t>(size_t(B_dec));
            batch_ws.d_out_tok = batch_ws.scratch_arena.reserve<int32_t>(size_t(B_dec));
            batch_ws.d_out_logprob = batch_ws.scratch_arena.reserve<double>(size_t(B_dec));
            batch_ws.d_sot_no_speech = batch_ws.scratch_arena.reserve<float>(size_t(B_dec));
            batch_ws.d_sot_lang_idx = batch_ws.scratch_arena.reserve<int32_t>(size_t(B_dec));
            batch_ws.d_sot_lang_prob = batch_ws.scratch_arena.reserve<float>(size_t(B_dec));

            batch_ws.d_dec_x = batch_ws.scratch_arena.reserve<half>(size_t(B_dec) * size_t(D));
            batch_ws.d_dec_hrot = batch_ws.scratch_arena.reserve<half>(size_t(B_dec) * size_t(D));
            batch_ws.d_dec_qkv = batch_ws.scratch_arena.reserve<half>(size_t(B_dec) * 3ULL * size_t(D));
            batch_ws.d_dec_proj = batch_ws.scratch_arena.reserve<half>(size_t(B_dec) * size_t(D));
            batch_ws.d_dec_mlp = batch_ws.scratch_arena.reserve<half>(size_t(B_dec) * size_t(d_mlp));
            batch_ws.d_dec_mlp_rot = batch_ws.scratch_arena.reserve<half>(size_t(B_dec) * size_t(d_mlp));
            batch_ws.d_dec_logits = batch_ws.scratch_arena.reserve<float>(size_t(B_dec) * size_t(V));
            batch_ws.d_ca_po = batch_ws.scratch_arena.reserve<float>(size_t(B_dec) * size_t(nh) * size_t(kCrossNSplits) * 64ULL);
            batch_ws.d_ca_pm = batch_ws.scratch_arena.reserve<float>(size_t(B_dec) * size_t(nh) * size_t(kCrossNSplits));
            batch_ws.d_ca_pl = batch_ws.scratch_arena.reserve<float>(size_t(B_dec) * size_t(nh) * size_t(kCrossNSplits));
        };
        batch_ws.scratch_arena.begin_count();
        do_scratch_layout();
        if (!batch_ws.scratch_arena.ensure_capacity(err)) return false;
        batch_ws.scratch_arena.reset_assign();
        do_scratch_layout();

        update_peak_vram();
        return true;
    }

    bool run_dec_step_batch(
        int B_dec,
        int B_act,
        int M_cap,
        int T_self_cap,
        const int32_t *h_active_slots,
        const int32_t *h_tok,
        const int32_t *h_pos,
        bool compute_logits,
        bool strict_gemv,
        std::string &err
    ) {
        const int D = arch.n_text_state;
        const int nh = arch.n_text_head;
        const int NL = arch.n_text_layer;
        const int d_mlp = dec_blocks[0].mlp1.R;
        const float sdpa_scale = 1.0f / std::sqrt(float(D / nh));
        const size_t self_layer_stride = size_t(B_dec) * size_t(nh) * size_t(T_self_cap) * 64ULL;
        const size_t cross_layer_stride = size_t(B_dec) * size_t(nh) * size_t(M_cap) * 64ULL;

        CHECK_CUDA_ERR(cudaMemcpyAsync(batch_ws.d_active_slots, h_active_slots, size_t(B_act) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);
        CHECK_CUDA_ERR(cudaMemcpyAsync(batch_ws.d_tok, h_tok, size_t(B_act) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);
        CHECK_CUDA_ERR(cudaMemcpyAsync(batch_ws.d_pos, h_pos, size_t(B_act) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);

        if (!tok_emb.is_i8) {
            embed_u4_add_pos_batch_kernel<<<B_act, 320, 0, stream>>>(
                batch_ws.d_tok, batch_ws.d_pos, static_cast<const uint8_t *>(tok_emb.w), tok_emb.sc,
                d_dec_pos, batch_ws.d_dec_x, B_act, D, arch.n_vocab, arch.n_text_ctx);
        } else {
            embed_i8_add_pos_batch_kernel<<<B_act, 320, 0, stream>>>(
                batch_ws.d_tok, batch_ws.d_pos, static_cast<const int8_t *>(tok_emb.w), tok_emb.sc,
                d_dec_pos, batch_ws.d_dec_x, B_act, D, arch.n_vocab, arch.n_text_ctx);
        }
        CHECK_CUDA_ERR(cudaGetLastError(), err);

        const half *pending_res = nullptr;
        for (int l = 0; l < NL; ++l) {
            const GpuDecBlock &b = dec_blocks[size_t(l)];
            launch_ln_fwht64(batch_ws.d_dec_x, pending_res, b.attn_ln_w, b.attn_ln_b, batch_ws.d_dec_hrot, B_act, D);
            int qkv_ld = 3 * D, k_off = D, v_off = 2 * D;
            if (b.qkv.valid) {
                if (!run_dec_linear_batch<half>(b.qkv, batch_ws.d_dec_hrot, batch_ws.d_dec_qkv, B_act, true, strict_gemv, err)) return false;
            } else {
                qkv_ld = D;
                k_off = B_act * D;
                v_off = 2 * B_act * D;
                if (!run_dec_linear_batch<half>(b.q, batch_ws.d_dec_hrot, batch_ws.d_dec_qkv, B_act, true, strict_gemv, err) ||
                    !run_dec_linear_batch<half>(b.k, batch_ws.d_dec_hrot, batch_ws.d_dec_qkv + k_off, B_act, false, strict_gemv, err) ||
                    !run_dec_linear_batch<half>(b.v, batch_ws.d_dec_hrot, batch_ws.d_dec_qkv + v_off, B_act, true, strict_gemv, err)) return false;
            }

            half *sk = batch_ws.d_self_k + size_t(l) * self_layer_stride;
            half *sv = batch_ws.d_self_v + size_t(l) * self_layer_stride;
            fused_batch_self_attn_fwht64_kernel<<<dim3(nh, B_act), 32, 0, stream>>>(
                batch_ws.d_dec_qkv, qkv_ld, k_off, v_off, sk, sv,
                batch_ws.d_active_slots, batch_ws.d_pos, batch_ws.d_dec_hrot, sdpa_scale, nh, D, T_self_cap);
            CHECK_CUDA_ERR(cudaGetLastError(), err);
            if (!run_dec_linear_batch<half>(b.o, batch_ws.d_dec_hrot, batch_ws.d_dec_proj, B_act, true, strict_gemv, err)) return false;

            launch_ln_fwht64(batch_ws.d_dec_x, batch_ws.d_dec_proj, b.ca_ln_w, b.ca_ln_b, batch_ws.d_dec_hrot, B_act, D);
            if (!run_dec_linear_batch<half>(b.ca_q, batch_ws.d_dec_hrot, batch_ws.d_dec_proj, B_act, true, strict_gemv, err)) return false;
            const half *ck = batch_ws.d_cross_k + size_t(l) * cross_layer_stride;
            const half *cv = batch_ws.d_cross_v + size_t(l) * cross_layer_stride;
            batch_cross_attn_split_kernel<<<dim3(nh, kCrossNSplits, B_act), 32, 0, stream>>>(
                batch_ws.d_dec_proj, ck, cv, batch_ws.d_cross_bias, batch_ws.d_active_slots, batch_ws.d_mxa_slot,
                batch_ws.d_ca_po, batch_ws.d_ca_pm, batch_ws.d_ca_pl, sdpa_scale, nh, M_cap);
            batch_cross_attn_reduce_fwht64_kernel<<<dim3(nh, B_act), 32, 0, stream>>>(
                batch_ws.d_ca_po, batch_ws.d_ca_pm, batch_ws.d_ca_pl, batch_ws.d_dec_hrot, nh);
            CHECK_CUDA_ERR(cudaGetLastError(), err);
            if (!run_dec_linear_batch<half>(b.ca_o, batch_ws.d_dec_hrot, batch_ws.d_dec_proj, B_act, true, strict_gemv, err)) return false;

            launch_ln_fwht64(batch_ws.d_dec_x, batch_ws.d_dec_proj, b.mlp_ln_w, b.mlp_ln_b, batch_ws.d_dec_hrot, B_act, D);
            if (!run_dec_linear_batch<half>(b.mlp1, batch_ws.d_dec_hrot, batch_ws.d_dec_mlp, B_act, true, strict_gemv, err)) return false;
            launch_rot64(batch_ws.d_dec_mlp, batch_ws.d_dec_mlp_rot, B_act, d_mlp, nullptr, true);
            if (!run_dec_linear_batch<half>(b.mlp2, batch_ws.d_dec_mlp_rot, batch_ws.d_dec_proj, B_act, true, strict_gemv, err)) return false;
            pending_res = batch_ws.d_dec_proj;
        }

        if (compute_logits) {
            launch_ln_fwht64(batch_ws.d_dec_x, pending_res, d_dec_ln_w, d_dec_ln_b, batch_ws.d_dec_hrot, B_act, D);
            if (!run_dec_linear_batch<float>(tok_emb, batch_ws.d_dec_hrot, batch_ws.d_dec_logits, B_act, false, strict_gemv, err)) return false;
        }
        return true;
    }

    bool transcribe_pcm_batch(
        const float *pcm_concat,
        const size_t *offsets,
        size_t B,
        const std::string &lang_in,
        const std::string &task,
        bool use_pi0,
        int max_tok,
        int enc_batch_size_arg,
        int dec_batch_size_arg,
        bool strict_gemv,
        std::vector<DecodeResult> &results_out,
        std::string &err
    ) {
        std::lock_guard<std::mutex> lk(infer_mtx_);
        results_out.clear();
        if (!loaded_) { err = "CuckooWhisperCUDA model is not loaded"; return false; }
        CHECK_CUDA_ERR(cudaSetDevice(device_id), err);
        if (task != "transcribe" && task != "translate") {
            err = "Invalid task (expected transcribe or translate): " + task;
            return false;
        }
        std::string norm_lang;
        if (!cuckoo_whisper::normalize_language(lang_in, norm_lang)) {
            err = "Unsupported language: " + lang_in;
            return false;
        }
        if (B == 0) return true;
        if (!offsets || offsets[0] != 0) {
            err = "Invalid offsets array (must be non-null with offsets[0] == 0)";
            return false;
        }
        for (size_t i = 0; i < B; ++i) {
            if (offsets[i + 1] < offsets[i]) {
                err = "Non-monotonic offsets in transcribe_pcm_batch";
                return false;
            }
        }
        if (offsets[B] > 0 && !pcm_concat) {
            err = "Null pcm_concat with non-zero total samples";
            return false;
        }

        results_out.resize(B);
        struct ClipState {
            size_t ci = 0;
            size_t base_off = 0;
            size_t len = 0;
            int content_frames = 0;
            int seek = 0;
            std::string active_lang;
            double first_lang_prob = 1.0;
            bool have_lang_prob = false;
            bool last_ended_eot = false;
            bool done = false;
        };

        std::vector<ClipState> clips(B);
        for (size_t i = 0; i < B; ++i) {
            const size_t n_s = offsets[i + 1] - offsets[i];
            results_out[i].duration_s = double(n_s) / 16000.0;
            clips[i].ci = i;
            clips[i].base_off = offsets[i];
            clips[i].len = n_s;
            clips[i].active_lang = norm_lang;
            if (n_s == 0) {
                clips[i].done = true;
                results_out[i].ok = true;
                results_out[i].language = norm_lang.empty() ? "en" : norm_lang;
            } else {
                clips[i].content_frames = std::max(1, int(n_s / 160ULL));
            }
        }

        const int D = arch.n_audio_state;
        const int nh = arch.n_audio_head;
        const int NL_dec = arch.n_text_layer;
        const int d_mlp = dec_blocks[0].mlp1.R;
        const int V = arch.n_vocab;
        const int task_id = tokenizer.task_token_for(task);
        const bool with_timestamps = true;
        const int pos_base = with_timestamps ? 3 : 4;
        const int limit = std::min(std::max(1, max_tok), arch.n_text_ctx - pos_base);
        const int T_self_cap = std::min(arch.n_text_ctx, pos_base + limit);
        const float attn_scale = 1.0f / std::sqrt(float(D / nh));
        const float alpha1 = 1.0f, beta0 = 0.0f;

        struct WaveItem {
            size_t ci = 0;
            int seek = 0;
            int segment_size = 0;
            std::vector<float> wav_clean;
            int n_wav = 0;
            int n_frames = 0;
            int n_act = 0;
            int n_win = 0;
            int T_mel_act = 0;
            int M_xa = 0;
            bool used_pi0 = false;
            std::vector<int32_t> tail_pos;
            std::vector<float> tail_bias;
        };

        while (true) {
            std::vector<WaveItem> wave;
            wave.reserve(B);
            for (size_t i = 0; i < B; ++i) {
                ClipState &cs = clips[i];
                if (cs.done) continue;
                if (cs.seek >= cs.content_frames || (cs.seek > 0 && (cs.content_frames - cs.seek) < 20)) {
                    cs.done = true;
                    continue;
                }
                WaveItem wi;
                wi.ci = i;
                wi.seek = cs.seek;
                wi.segment_size = std::min(3000, cs.content_frames - cs.seek);
                const size_t s_samp = std::min<size_t>(cs.len, size_t(cs.seek) * 160ULL);
                const size_t e_samp = std::min<size_t>(cs.len, s_samp + 480000ULL);
                const size_t slice_len = e_samp - s_samp;
                const int n_pad = std::max(201, int(slice_len));
                wi.wav_clean.assign(size_t(n_pad), 0.0f);
                const float *src_p = pcm_concat + cs.base_off + s_samp;
                for (size_t k = 0; k < slice_len; ++k) {
                    float v = src_p[k];
                    wi.wav_clean[k] = std::isfinite(v) ? v : 0.0f;
                }
                wi.n_wav = n_pad;
                wi.n_act = std::min(arch.n_audio_ctx, (wi.n_wav / 320) + 1);
                wi.n_frames = std::max(1, std::min(3000, (wi.n_wav / 160)));
                wi.used_pi0 = cuckoo_whisper::compute_pi0_schedule(
                    wi.n_act, use_pi0, pi0_tail_imp.data(), wi.n_win, wi.tail_pos, wi.tail_bias, arch.n_audio_ctx, 96, 48);
                if (wi.used_pi0) {
                    wi.T_mel_act = wi.n_win * 2;
                    wi.M_xa = wi.n_win + int(wi.tail_pos.size());
                } else {
                    wi.n_win = arch.n_audio_ctx;
                    wi.T_mel_act = 3000;
                    wi.M_xa = arch.n_audio_ctx;
                    wi.tail_pos.clear();
                    wi.tail_bias.assign(size_t(wi.M_xa), 0.0f);
                }
                wave.push_back(std::move(wi));
            }
            if (wave.empty()) break;

            // Sort wave by descending M_xa so nearby encoder lengths share each GPU microbatch
            std::sort(wave.begin(), wave.end(), [](const WaveItem &a, const WaveItem &b) {
                if (a.M_xa != b.M_xa) return a.M_xa > b.M_xa;
                if (a.n_wav != b.n_wav) return a.n_wav > b.n_wav;
                return a.ci < b.ci;
            });

            size_t w_pos = 0;
            while (w_pos < wave.size()) {
                const int M_cap = wave[w_pos].M_xa;
                const int rem = int(wave.size() - w_pos);

                // Query available VRAM (including already-allocated reusable batch_ws)
                size_t free_vram = 0, total_vram = 0;
                CHECK_CUDA_ERR(cudaMemGetInfo(&free_vram, &total_vram), err);
                const size_t raw_avail = free_vram + batch_ws.total_capacity();
                const size_t safety = 384ULL << 20;
                const size_t budget = (raw_avail > safety) ? size_t(0.84 * double(raw_avail - safety)) : (64ULL << 20);

                // Dynamic batch size selection (scales to B_dec=256..512 on H200, auto-clamps on T4/L4)
                const int default_dec_cap = (M_cap <= 700) ? 512 : 256;
                int B_dec = std::min(rem, (dec_batch_size_arg > 0) ? dec_batch_size_arg : default_dec_cap);
                int B_enc = std::min(B_dec, (enc_batch_size_arg > 0) ? enc_batch_size_arg : 128);

                auto est_bytes = [&](int bd, int be, int &out_attn_chk) -> size_t {
                    const size_t kv_b = size_t(bd) * size_t(M_cap + T_self_cap) * size_t(NL_dec) * size_t(nh) * 64ULL * 4ULL
                                      + size_t(bd) * size_t(M_cap) * 8ULL;
                    const size_t dec_b = size_t(bd) * (size_t(V) * 4ULL + (6ULL * D + 2ULL * d_mlp) * 2ULL + size_t(nh) * kCrossNSplits * 264ULL);
                    const int t_mel_est = std::min(3000, M_cap * 2);
                    const size_t mel_b = size_t(be) * (480000ULL * 4ULL + size_t(t_mel_est) * (201ULL + 128ULL) * 4ULL + size_t(t_mel_est) * 128ULL * 2ULL);
                    const size_t enc_io = size_t(be) * size_t(M_cap) * size_t(2 * D + 4 * D + d_mlp) * 2ULL;
                    const size_t per_sp = size_t(M_cap) * size_t(M_cap) * 6ULL;
                    const size_t attn_cap = std::min<size_t>(512ULL << 20, std::max<size_t>(per_sp, budget / 5));
                    out_attn_chk = std::max(1, std::min(be, int(attn_cap / std::max<size_t>(1, per_sp))));
                    const size_t attn_b = size_t(out_attn_chk) * per_sp;
                    return kv_b + dec_b + mel_b + enc_io + attn_b + (64ULL << 20);
                };

                int b_attn_chunk = 1;
                while (B_dec > 1 && est_bytes(B_dec, B_enc, b_attn_chunk) > budget) {
                    if (B_enc > 16) {
                        B_enc = std::max(16, B_enc / 2);
                    } else if (B_dec > 1) {
                        B_dec = std::max(1, (B_dec * 3) / 4);
                        B_enc = std::min(B_enc, B_dec);
                    } else {
                        break;
                    }
                }
                while (B_enc > 1 && est_bytes(B_dec, B_enc, b_attn_chunk) > budget) {
                    B_enc = std::max(1, B_enc / 2);
                }
                est_bytes(B_dec, B_enc, b_attn_chunk);

                // Compute worst-case wav/frame sizes across the B_enc sub-batches inside this B_dec window
                size_t max_sub_wav = 1, max_sub_frames = 1;
                int max_sub_tmel = 1;
                for (int s0 = 0; s0 < B_dec; s0 += B_enc) {
                    const int bc = std::min(B_enc, B_dec - s0);
                    size_t sw = 0, sf = 0;
                    int stm = 1;
                    for (int b = 0; b < bc; ++b) {
                        const WaveItem &wi = wave[w_pos + size_t(s0 + b)];
                        sw += size_t(wi.n_wav);
                        sf += size_t(wi.n_frames);
                        stm = std::max(stm, wi.T_mel_act);
                    }
                    max_sub_wav = std::max(max_sub_wav, sw);
                    max_sub_frames = std::max(max_sub_frames, sf);
                    max_sub_tmel = std::max(max_sub_tmel, stm);
                }

                if (!layout_batch_workspace(B_dec, B_enc, M_cap, max_sub_tmel, T_self_cap,
                                            max_sub_wav, max_sub_frames, b_attn_chunk, err)) {
                    return false;
                }

                // Zero decoder Self-KV & cross_bias slots for this batch
                const size_t self_bytes = size_t(NL_dec) * size_t(B_dec) * size_t(nh) * size_t(T_self_cap) * 64ULL * sizeof(half);
                CHECK_CUDA_ERR(cudaMemsetAsync(batch_ws.d_self_k, 0, self_bytes, stream), err);
                CHECK_CUDA_ERR(cudaMemsetAsync(batch_ws.d_self_v, 0, self_bytes, stream), err);
                CHECK_CUDA_ERR(cudaMemsetAsync(batch_ws.d_cross_bias, 0, size_t(B_dec) * size_t(M_cap) * sizeof(float), stream), err);

                // ---------------------------------------------------------------------------------
                // Phase 1: Micro-batched GPU Mel + Encoder + Cross-KV Projection
                // ---------------------------------------------------------------------------------
                auto t_enc0 = std::chrono::steady_clock::now();
                const size_t cross_layer_stride = size_t(B_dec) * size_t(nh) * size_t(M_cap) * 64ULL;

                for (int s0 = 0; s0 < B_dec; s0 += B_enc) {
                    const int bc = std::min(B_enc, B_dec - s0);
                    const int M_blk = wave[w_pos + size_t(s0)].M_xa; // sorted descending => max M_xa in microbatch
                    int T_mel_blk = 1;
                    std::vector<float> h_wav_cat;
                    std::vector<int32_t> h_wav_off(static_cast<size_t>(bc)), h_wav_len(static_cast<size_t>(bc));
                    std::vector<int32_t> h_frame_clip, h_frame_local_t;
                    std::vector<int32_t> h_mel_frame_off(static_cast<size_t>(bc)), h_mel_nframes(static_cast<size_t>(bc));
                    std::vector<int32_t> h_t_mel_act(static_cast<size_t>(bc)), h_n_win(static_cast<size_t>(bc)),
                                         h_n_tail(static_cast<size_t>(bc)), h_enc_mxa(static_cast<size_t>(bc));
                    std::vector<int32_t> h_tail_pos(size_t(bc) * size_t(M_cap), 0);
                    std::vector<float> h_tail_bias(size_t(bc) * size_t(M_cap), 0.0f);
                    StreamSyncOnExit mb_sync{stream, false};

                    size_t tot_w = 0, tot_f = 0;
                    for (int b = 0; b < bc; ++b) {
                        const WaveItem &wi = wave[w_pos + size_t(s0 + b)];
                        tot_w += size_t(wi.n_wav);
                        tot_f += size_t(wi.n_frames);
                        T_mel_blk = std::max(T_mel_blk, wi.T_mel_act);
                    }
                    h_wav_cat.reserve(tot_w);
                    h_frame_clip.reserve(tot_f);
                    h_frame_local_t.reserve(tot_f);

                    for (int b = 0; b < bc; ++b) {
                        const WaveItem &wi = wave[w_pos + size_t(s0 + b)];
                        h_wav_off[size_t(b)] = int32_t(h_wav_cat.size());
                        h_wav_len[size_t(b)] = int32_t(wi.n_wav);
                        h_wav_cat.insert(h_wav_cat.end(), wi.wav_clean.begin(), wi.wav_clean.end());
                        h_mel_frame_off[size_t(b)] = int32_t(h_frame_clip.size());
                        h_mel_nframes[size_t(b)] = int32_t(wi.n_frames);
                        for (int t = 0; t < wi.n_frames; ++t) {
                            h_frame_clip.push_back(b);
                            h_frame_local_t.push_back(t);
                        }
                        h_t_mel_act[size_t(b)] = int32_t(wi.T_mel_act);
                        h_n_win[size_t(b)] = int32_t(wi.n_win);
                        h_n_tail[size_t(b)] = int32_t(wi.tail_pos.size());
                        h_enc_mxa[size_t(b)] = int32_t(wi.M_xa);
                        if (!wi.tail_pos.empty()) {
                            std::memcpy(&h_tail_pos[size_t(b) * size_t(M_cap)], wi.tail_pos.data(), wi.tail_pos.size() * sizeof(int32_t));
                        }
                        if (!wi.tail_bias.empty()) {
                            std::memcpy(&h_tail_bias[size_t(b) * size_t(M_cap)], wi.tail_bias.data(), wi.tail_bias.size() * sizeof(float));
                        }
                    }

                    // Upload microbatch PCM & metadata (synchronized before host vectors leave scope on error via cudaMemcpyAsync + final sync)
                    CHECK_CUDA_ERR(cudaMemcpyAsync(batch_ws.d_wav_cat, h_wav_cat.data(), h_wav_cat.size() * sizeof(float), cudaMemcpyHostToDevice, stream), err);
                    CHECK_CUDA_ERR(cudaMemcpyAsync(batch_ws.d_wav_off, h_wav_off.data(), size_t(bc) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);
                    CHECK_CUDA_ERR(cudaMemcpyAsync(batch_ws.d_wav_len, h_wav_len.data(), size_t(bc) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);
                    CHECK_CUDA_ERR(cudaMemcpyAsync(batch_ws.d_frame_clip, h_frame_clip.data(), h_frame_clip.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);
                    CHECK_CUDA_ERR(cudaMemcpyAsync(batch_ws.d_frame_local_t, h_frame_local_t.data(), h_frame_local_t.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);
                    CHECK_CUDA_ERR(cudaMemcpyAsync(batch_ws.d_mel_frame_off, h_mel_frame_off.data(), size_t(bc) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);
                    CHECK_CUDA_ERR(cudaMemcpyAsync(batch_ws.d_mel_nframes, h_mel_nframes.data(), size_t(bc) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);
                    CHECK_CUDA_ERR(cudaMemcpyAsync(batch_ws.d_t_mel_act, h_t_mel_act.data(), size_t(bc) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);
                    CHECK_CUDA_ERR(cudaMemcpyAsync(batch_ws.d_n_win, h_n_win.data(), size_t(bc) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);
                    CHECK_CUDA_ERR(cudaMemcpyAsync(batch_ws.d_n_tail, h_n_tail.data(), size_t(bc) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);
                    CHECK_CUDA_ERR(cudaMemcpyAsync(batch_ws.d_enc_mxa, h_enc_mxa.data(), size_t(bc) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);
                    CHECK_CUDA_ERR(cudaMemcpyAsync(batch_ws.d_tail_pos, h_tail_pos.data(), h_tail_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);
                    CHECK_CUDA_ERR(cudaMemcpyAsync(batch_ws.d_enc_tail_bias, h_tail_bias.data(), h_tail_bias.size() * sizeof(float), cudaMemcpyHostToDevice, stream), err);
                    // Also populate decoder Cross-KV slot metadata
                    CHECK_CUDA_ERR(cudaMemcpyAsync(batch_ws.d_mxa_slot + s0, h_enc_mxa.data(), size_t(bc) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);
                    CHECK_CUDA_ERR(cudaMemcpyAsync(batch_ws.d_cross_bias + size_t(s0) * size_t(M_cap), h_tail_bias.data(), h_tail_bias.size() * sizeof(float), cudaMemcpyHostToDevice, stream), err);

                    // 1a. Batched GPU STFT + Log-Mel
                    const int tot_fr = int(h_frame_clip.size());
                    stft_power_400_batch_kernel<<<tot_fr, 256, 0, stream>>>(
                        batch_ws.d_wav_cat, batch_ws.d_wav_off, batch_ws.d_wav_len,
                        batch_ws.d_frame_clip, batch_ws.d_frame_local_t,
                        d_hann, d_dft_cos, d_dft_sin, batch_ws.d_mags_f32, tot_fr);
                    CHECK_CUDA_ERR(cudaGetLastError(), err);
                    CHECK_CUBLAS_ERR(cublasSgemm(
                        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        128, tot_fr, 201, &alpha1,
                        d_mel_filters_128, 201,
                        batch_ws.d_mags_f32, 201,
                        &beta0, batch_ws.d_mel_f32, 128), err);
                    init_i32_array_kernel<<<(bc + 255) / 256, 256, 0, stream>>>(batch_ws.d_mel_max_bits, bc, INT32_MIN);
                    log10_reduce_max_batch_kernel<<<dim3(16, bc), 256, 0, stream>>>(
                        batch_ws.d_mel_f32, batch_ws.d_mel_frame_off, batch_ws.d_mel_nframes, batch_ws.d_mel_max_bits, bc);
                    mel_norm_to_f16_batch_kernel<<<dim3(32, bc), 256, 0, stream>>>(
                        batch_ws.d_mel_f32, batch_ws.d_mel_frame_off, batch_ws.d_mel_nframes, batch_ws.d_mel_max_bits,
                        batch_ws.d_mel_f16, bc, T_mel_blk);
                    CHECK_CUDA_ERR(cudaGetLastError(), err);

                    // 1b. Batched Conv1 (stride 1) + Conv2 (stride 2) + Pi_0 tail assembly -> d_enc_x [bc, M_blk, D]
                    {
                        half *conv1_out = batch_ws.d_enc_pool_a;
                        half *x_col = batch_ws.d_enc_pool_b;
                        const int K1 = 3 * arch.n_mels;
                        const int64_t col1_elems = int64_t(bc) * int64_t(T_mel_blk) * K1;
                        im2col_conv1d_k3_batch_kernel<<<int((col1_elems + 255) / 256), 256, 0, stream>>>(
                            batch_ws.d_mel_f16, batch_ws.d_t_mel_act, x_col, bc, T_mel_blk, arch.n_mels, 1, T_mel_blk);
                        CHECK_CUBLAS_ERR(cublasGemmEx(
                            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            D, bc * T_mel_blk, K1, &alpha1,
                            d_conv1_w, CUDA_R_16F, K1,
                            x_col, CUDA_R_16F, K1,
                            &beta0, conv1_out, CUDA_R_16F, D,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), err);
                        const int64_t out1_elems = int64_t(bc) * int64_t(T_mel_blk) * D;
                        conv_bias_gelu_pos_batch_f16_kernel<false><<<int((out1_elems + 255) / 256), 256, 0, stream>>>(
                            conv1_out, batch_ws.d_t_mel_act, d_conv1_b, nullptr, bc, T_mel_blk, D);

                        const int K2 = 3 * D;
                        const int64_t col2_elems = int64_t(bc) * int64_t(M_blk) * K2;
                        im2col_conv1d_k3_batch_kernel<<<int((col2_elems + 255) / 256), 256, 0, stream>>>(
                            conv1_out, batch_ws.d_t_mel_act, x_col, bc, T_mel_blk, D, 2, M_blk);
                        CHECK_CUBLAS_ERR(cublasGemmEx(
                            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            D, bc * M_blk, K2, &alpha1,
                            d_conv2_w, CUDA_R_16F, K2,
                            x_col, CUDA_R_16F, K2,
                            &beta0, batch_ws.d_enc_x, CUDA_R_16F, D,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), err);
                        const int64_t out2_elems = int64_t(bc) * int64_t(M_blk) * D;
                        conv_bias_gelu_pos_batch_f16_kernel<true><<<int((out2_elems + 255) / 256), 256, 0, stream>>>(
                            batch_ws.d_enc_x, batch_ws.d_n_win, d_conv2_b, d_enc_pos, bc, M_blk, D);
                        pi0_assemble_batch_kernel<<<int((out2_elems + 255) / 256), 256, 0, stream>>>(
                            d_pi0_sil_vec, d_enc_pos, batch_ws.d_n_win, batch_ws.d_n_tail, batch_ws.d_tail_pos,
                            batch_ws.d_enc_x, bc, M_blk, M_cap, D);
                        CHECK_CUDA_ERR(cudaGetLastError(), err);
                    }

                    // 1c. 32-Layer Batched Transformer Encoder
                    const int M_tot = bc * M_blk;
                    half *d_qkv = batch_ws.d_enc_pool_a;
                    half *d_act = d_qkv + int64_t(M_tot) * 3 * D;
                    float *d_S_buf = reinterpret_cast<float *>(batch_ws.d_enc_pool_b);
                    half *d_P_buf = reinterpret_cast<half *>(
                        reinterpret_cast<uint8_t *>(batch_ws.d_enc_pool_b) +
                        align256(size_t(b_attn_chunk) * size_t(M_blk) * size_t(M_blk) * sizeof(float)));
                    half *d_mlp = batch_ws.d_enc_pool_a;
                    half *d_mlp_rot = batch_ws.d_enc_pool_b;

                    half *pending_res = nullptr;
                    for (const GpuEncBlock &blk : enc_blocks) {
                        launch_ln_fwht64(batch_ws.d_enc_x, pending_res, blk.attn_ln_w, blk.attn_ln_b, batch_ws.d_enc_h, M_tot, D);
                        if (blk.qkv.valid) {
                            if (!run_linear_gemm(blk.qkv, batch_ws.d_enc_h, d_qkv, M_tot, true, err)) return false;
                        } else {
                            if (!run_linear_gemm(blk.q, batch_ws.d_enc_h, d_qkv, M_tot, true, err) ||
                                !run_linear_gemm(blk.k, batch_ws.d_enc_h, d_qkv + int64_t(M_tot) * D, M_tot, false, err) ||
                                !run_linear_gemm(blk.v, batch_ws.d_enc_h, d_qkv + int64_t(M_tot) * 2 * D, M_tot, true, err)) return false;
                        }
                        const int qkv_ld = blk.qkv.valid ? (3 * D) : D;
                        const int64_t clip_stride = int64_t(M_blk) * int64_t(qkv_ld);
                        const half *q_base = d_qkv;
                        const half *k_base = blk.qkv.valid ? (d_qkv + D) : (d_qkv + int64_t(M_tot) * D);
                        const half *v_base = blk.qkv.valid ? (d_qkv + 2 * D) : (d_qkv + int64_t(M_tot) * 2 * D);

                        for (int b0 = 0; b0 < bc; b0 += b_attn_chunk) {
                            const int b_cur = std::min(b_attn_chunk, bc - b0);
                            for (int h = 0; h < nh; ++h) {
                                CHECK_CUBLAS_ERR(cublasGemmStridedBatchedEx(
                                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                    M_blk, M_blk, 64, &attn_scale,
                                    k_base + int64_t(b0) * clip_stride + h * 64, CUDA_R_16F, qkv_ld, clip_stride,
                                    q_base + int64_t(b0) * clip_stride + h * 64, CUDA_R_16F, qkv_ld, clip_stride,
                                    &beta0, d_S_buf, CUDA_R_32F, M_blk, int64_t(M_blk) * M_blk,
                                    b_cur, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), err);
                                enc_softmax_bias_batch_f32_to_f16_kernel<<<b_cur * M_blk, 256, 0, stream>>>(
                                    d_S_buf, batch_ws.d_enc_mxa + b0,
                                    batch_ws.d_enc_tail_bias + int64_t(b0) * M_cap,
                                    d_P_buf, M_blk, M_cap, b_cur);
                                CHECK_CUDA_ERR(cudaGetLastError(), err);
                                CHECK_CUBLAS_ERR(cublasGemmStridedBatchedEx(
                                    cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                    64, M_blk, M_blk, &alpha1,
                                    v_base + int64_t(b0) * clip_stride + h * 64, CUDA_R_16F, qkv_ld, clip_stride,
                                    d_P_buf, CUDA_R_16F, M_blk, int64_t(M_blk) * M_blk,
                                    &beta0, d_act + int64_t(b0) * int64_t(M_blk) * D + h * 64, CUDA_R_16F, D, int64_t(M_blk) * D,
                                    b_cur, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), err);
                            }
                        }
                        launch_rot64(d_act, batch_ws.d_enc_h, M_tot, D, nullptr, false);
                        if (!run_linear_gemm(blk.o, batch_ws.d_enc_h, d_act, M_tot, true, err)) return false;

                        launch_ln_fwht64(batch_ws.d_enc_x, d_act, blk.mlp_ln_w, blk.mlp_ln_b, batch_ws.d_enc_h, M_tot, D);
                        if (!run_linear_gemm(blk.mlp1, batch_ws.d_enc_h, d_mlp, M_tot, false, err)) return false;
                        launch_rot64(d_mlp, d_mlp_rot, M_tot, blk.mlp1.R, blk.mlp1.bias, true);
                        if (!run_linear_gemm(blk.mlp2, d_mlp_rot, batch_ws.d_enc_h, M_tot, true, err)) return false;
                        pending_res = batch_ws.d_enc_h;
                    }
                    if (pending_res) {
                        layernorm_f16_kernel<true><<<M_tot, 256, 0, stream>>>(
                            batch_ws.d_enc_x, pending_res, d_enc_ln_post_w, d_enc_ln_post_b, batch_ws.d_enc_h, D);
                    } else {
                        layernorm_f16_kernel<false><<<M_tot, 256, 0, stream>>>(
                            batch_ws.d_enc_x, nullptr, d_enc_ln_post_w, d_enc_ln_post_b, batch_ws.d_enc_h, D);
                    }
                    CHECK_CUDA_ERR(cudaGetLastError(), err);

                    // 1d. Project Cross-KV into batch_ws slots [s0 .. s0 + bc - 1]
                    launch_rot64(batch_ws.d_enc_h, batch_ws.d_enc_x, M_tot, D, nullptr, false);
                    half *d_ca_tmp = batch_ws.d_enc_pool_a;
                    const int64_t pk_tot = int64_t(bc) * int64_t(M_blk) * D;
                    const int pk_blk = int((pk_tot + 255) / 256);
                    for (int l = 0; l < NL_dec; ++l) {
                        const GpuDecBlock &db = dec_blocks[size_t(l)];
                        half *ck_layer = batch_ws.d_cross_k + size_t(l) * cross_layer_stride;
                        half *cv_layer = batch_ws.d_cross_v + size_t(l) * cross_layer_stride;
                        if (db.ca_kv.valid) {
                            if (!run_linear_gemm(db.ca_kv, batch_ws.d_enc_x, d_ca_tmp, M_tot, true, err)) return false;
                            pack_head_major_batch_f16_kernel<<<pk_blk, 256, 0, stream>>>(d_ca_tmp, 2 * D, ck_layer, s0, bc, M_blk, M_cap, nh);
                            pack_head_major_batch_f16_kernel<<<pk_blk, 256, 0, stream>>>(d_ca_tmp + D, 2 * D, cv_layer, s0, bc, M_blk, M_cap, nh);
                        } else {
                            if (!run_linear_gemm(db.ca_k, batch_ws.d_enc_x, d_ca_tmp, M_tot, false, err)) return false;
                            pack_head_major_batch_f16_kernel<<<pk_blk, 256, 0, stream>>>(d_ca_tmp, D, ck_layer, s0, bc, M_blk, M_cap, nh);
                            if (!run_linear_gemm(db.ca_v, batch_ws.d_enc_x, d_ca_tmp, M_tot, true, err)) return false;
                            pack_head_major_batch_f16_kernel<<<pk_blk, 256, 0, stream>>>(d_ca_tmp, D, cv_layer, s0, bc, M_blk, M_cap, nh);
                        }
                        CHECK_CUDA_ERR(cudaGetLastError(), err);
                    }
                    // Synchronize before host microbatch vectors go out of scope
                    CHECK_CUDA_ERR(cudaStreamSynchronize(stream), err);
                    mb_sync.disarm = true;
                }
                const double enc_batch_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_enc0).count();

                // ---------------------------------------------------------------------------------
                // Phase 2: Batched 32-Layer Greedy Decoder across all B_dec slots
                // ---------------------------------------------------------------------------------
                auto t_dec0 = std::chrono::steady_clock::now();
                std::vector<int32_t> active_slots(static_cast<size_t>(B_dec));
                std::iota(active_slots.begin(), active_slots.end(), 0);
                std::vector<int32_t> tok_sot(static_cast<size_t>(B_dec), tokenizer.sot);
                std::vector<int32_t> tok_task(static_cast<size_t>(B_dec), task_id);
                std::vector<int32_t> tok_nots(static_cast<size_t>(B_dec), tokenizer.no_timestamps);
                std::vector<int32_t> pos0(static_cast<size_t>(B_dec), 0);
                std::vector<int32_t> pos1(static_cast<size_t>(B_dec), 1);
                std::vector<int32_t> pos2(static_cast<size_t>(B_dec), 2);
                std::vector<int32_t> pos3(static_cast<size_t>(B_dec), 3);
                std::vector<int32_t> lang_toks(static_cast<size_t>(B_dec));
                std::vector<float> h_nsp(static_cast<size_t>(B_dec), 0.0f), h_lprob(static_cast<size_t>(B_dec), 1.0f);
                std::vector<int32_t> h_lidx(static_cast<size_t>(B_dec), -1);
                std::vector<uint8_t> h_l_ts(static_cast<size_t>(B_dec)), h_p_ts(static_cast<size_t>(B_dec));
                std::vector<int32_t> h_seen_ts(static_cast<size_t>(B_dec));
                std::vector<int32_t> h_out_tok(static_cast<size_t>(B_dec));
                std::vector<double> h_out_lp(static_cast<size_t>(B_dec));
                std::vector<int32_t> step_toks_buf, step_pos_buf;
                StreamSyncOnExit dec_sync{stream, false};

                // Step 0: <|startoftranscript|> -> no_speech_prob + optional language detection on GPU
                if (!run_dec_step_batch(B_dec, B_dec, M_cap, T_self_cap,
                                        active_slots.data(), tok_sot.data(), pos0.data(),
                                        true, strict_gemv, err)) return false;

                bool any_auto_lang = false;
                for (int s = 0; s < B_dec; ++s) {
                    if (clips[wave[w_pos + size_t(s)].ci].active_lang.empty()) any_auto_lang = true;
                }
                batch_sot_stats_kernel<<<B_dec, 256, 0, stream>>>(
                    batch_ws.d_dec_logits, B_dec, V, tokenizer.no_speech, any_auto_lang ? 1 : 0,
                    d_lang_token_ids, int(tokenizer.lang_token_ids.size()),
                    batch_ws.d_sot_no_speech, batch_ws.d_sot_lang_idx, batch_ws.d_sot_lang_prob);
                CHECK_CUDA_ERR(cudaGetLastError(), err);

                CHECK_CUDA_ERR(cudaMemcpyAsync(h_nsp.data(), batch_ws.d_sot_no_speech, size_t(B_dec) * sizeof(float), cudaMemcpyDeviceToHost, stream), err);
                CHECK_CUDA_ERR(cudaMemcpyAsync(h_lidx.data(), batch_ws.d_sot_lang_idx, size_t(B_dec) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), err);
                CHECK_CUDA_ERR(cudaMemcpyAsync(h_lprob.data(), batch_ws.d_sot_lang_prob, size_t(B_dec) * sizeof(float), cudaMemcpyDeviceToHost, stream), err);
                CHECK_CUDA_ERR(cudaStreamSynchronize(stream), err);

                for (int s = 0; s < B_dec; ++s) {
                    ClipState &cs = clips[wave[w_pos + size_t(s)].ci];
                    if (cs.active_lang.empty()) {
                        int bi = h_lidx[size_t(s)];
                        cs.active_lang = (bi >= 0 && size_t(bi) < tokenizer.lang_codes.size()) ? tokenizer.lang_codes[size_t(bi)] : "en";
                        if (!cs.have_lang_prob) {
                            cs.first_lang_prob = double(h_lprob[size_t(s)]);
                            cs.have_lang_prob = true;
                        }
                    } else if (!cs.have_lang_prob) {
                        cs.first_lang_prob = 1.0;
                        cs.have_lang_prob = true;
                    }
                    int lid = tokenizer.lang_token_for(cs.active_lang);
                    if (lid < 0) { err = "Unsupported language: " + cs.active_lang; return false; }
                    lang_toks[size_t(s)] = lid;
                }

                // Prefix Step 1: lang token (no logits needed)
                if (!run_dec_step_batch(B_dec, B_dec, M_cap, T_self_cap,
                                        active_slots.data(), lang_toks.data(), pos1.data(),
                                        false, strict_gemv, err)) return false;

                // Prefix Step 2: task token (logits needed immediately when with_timestamps == true)
                if (!run_dec_step_batch(B_dec, B_dec, M_cap, T_self_cap,
                                        active_slots.data(), tok_task.data(), pos2.data(),
                                        with_timestamps, strict_gemv, err)) return false;

                if (!with_timestamps) {
                    if (!run_dec_step_batch(B_dec, B_dec, M_cap, T_self_cap,
                                            active_slots.data(), tok_nots.data(), pos3.data(),
                                            true, strict_gemv, err)) return false;
                }

                // Autoregressive greedy loop with active-slot compaction & on-GPU logit filtering
                std::vector<std::vector<int>> slot_gen_ids(static_cast<size_t>(B_dec));
                std::vector<double> slot_sum_lp(static_cast<size_t>(B_dec), 0.0);
                for (int s = 0; s < B_dec; ++s) slot_gen_ids[size_t(s)].reserve(size_t(std::min(limit, 128)));

                for (int step = 0; step < limit && !active_slots.empty(); ++step) {
                    const int B_act = int(active_slots.size());
                    for (int m = 0; m < B_act; ++m) {
                        const auto &g = slot_gen_ids[size_t(active_slots[size_t(m)])];
                        h_l_ts[size_t(m)] = (!g.empty() && g.back() >= tokenizer.timestamp_begin) ? 1 : 0;
                        h_p_ts[size_t(m)] = (g.size() < 2 || g[g.size() - 2] >= tokenizer.timestamp_begin) ? 1 : 0;
                        int last_ts = -1;
                        for (int v : g) if (v > tokenizer.timestamp_begin) last_ts = v;
                        h_seen_ts[size_t(m)] = last_ts;
                    }
                    CHECK_CUDA_ERR(cudaMemcpyAsync(batch_ws.d_last_was_ts, h_l_ts.data(), size_t(B_act), cudaMemcpyHostToDevice, stream), err);
                    CHECK_CUDA_ERR(cudaMemcpyAsync(batch_ws.d_penult_was_ts, h_p_ts.data(), size_t(B_act), cudaMemcpyHostToDevice, stream), err);
                    CHECK_CUDA_ERR(cudaMemcpyAsync(batch_ws.d_last_seen_ts, h_seen_ts.data(), size_t(B_act) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);

                    batch_whisper_greedy_step_kernel<<<B_act, 256, 0, stream>>>(
                        batch_ws.d_dec_logits, d_suppress_mask,
                        batch_ws.d_last_was_ts, batch_ws.d_penult_was_ts, batch_ws.d_last_seen_ts,
                        B_act, V, step, with_timestamps ? 1 : 0, 50,
                        tokenizer.blank_space, tokenizer.eot, tokenizer.no_timestamps, tokenizer.timestamp_begin,
                        batch_ws.d_out_tok, batch_ws.d_out_logprob);
                    CHECK_CUDA_ERR(cudaGetLastError(), err);

                    CHECK_CUDA_ERR(cudaMemcpyAsync(h_out_tok.data(), batch_ws.d_out_tok, size_t(B_act) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), err);
                    CHECK_CUDA_ERR(cudaMemcpyAsync(h_out_lp.data(), batch_ws.d_out_logprob, size_t(B_act) * sizeof(double), cudaMemcpyDeviceToHost, stream), err);
                    CHECK_CUDA_ERR(cudaStreamSynchronize(stream), err);

                    std::vector<int32_t> next_slots;
                    next_slots.reserve(size_t(B_act));
                    step_toks_buf.clear();
                    step_pos_buf.clear();
                    const int step_pos = pos_base + step;
                    for (int m = 0; m < B_act; ++m) {
                        const int slot = active_slots[size_t(m)];
                        const int tok = h_out_tok[size_t(m)];
                        slot_gen_ids[size_t(slot)].push_back(tok);
                        slot_sum_lp[size_t(slot)] += h_out_lp[size_t(m)];
                        if (tok != tokenizer.eot && (step + 1 < limit) && (step_pos < arch.n_text_ctx)) {
                            next_slots.push_back(slot);
                            step_toks_buf.push_back(tok);
                            step_pos_buf.push_back(step_pos);
                        }
                    }
                    active_slots.swap(next_slots);
                    if (active_slots.empty()) break;

                    if (!run_dec_step_batch(B_dec, int(active_slots.size()), M_cap, T_self_cap,
                                            active_slots.data(), step_toks_buf.data(), step_pos_buf.data(),
                                            true, strict_gemv, err)) return false;
                }
                CHECK_CUDA_ERR(cudaStreamSynchronize(stream), err);
                dec_sync.disarm = true;

                // ---------------------------------------------------------------------------------
                // Phase 3: Rare per-slot Temperature Fallback (reuses encoded Cross-KV) + Window Advance
                // ---------------------------------------------------------------------------------
                static const double kFbTemps[5] = {0.2, 0.4, 0.6, 0.8, 1.0};
                for (int s = 0; s < B_dec; ++s) {
                    const WaveItem &wi = wave[w_pos + size_t(s)];
                    ClipState &cs = clips[wi.ci];

                    cuckoo_whisper::WhisperWindowResult res_w;
                    res_w.no_speech_prob = double(h_nsp[size_t(s)]);
                    res_w.gen_ids = std::move(slot_gen_ids[size_t(s)]);
                    const bool ended_eot = (!res_w.gen_ids.empty() && res_w.gen_ids.back() == tokenizer.eot);
                    res_w.tokens.assign(
                        res_w.gen_ids.begin(),
                        ended_eot ? (res_w.gen_ids.end() - 1) : res_w.gen_ids.end()
                    );
                    res_w.text = cuckoo_whisper::trim_ascii_ws(tokenizer.decode_tokens(res_w.tokens));
                    res_w.compression_ratio = cuckoo_whisper::whisper_compression_ratio(res_w.text);
                    res_w.avg_logprob = slot_sum_lp[size_t(s)] / double(std::max<size_t>(1, res_w.gen_ids.size()));

                    bool needs_fb = (res_w.compression_ratio > 2.4) || (res_w.avg_logprob < -1.0);
                    if (res_w.no_speech_prob > 0.6) needs_fb = false;
                    if (needs_fb) {
                        int fb_cap = 0;
                        if (!copy_batch_slot_to_cross_bucket(s, B_dec, wi.M_xa, M_cap, fb_cap, err)) return false;
                        std::mt19937 rng(0);
                        double dummy_lprob = cs.first_lang_prob;
                        for (double temp : kFbTemps) {
                            if (!decode_window_whisper(
                                    fb_cap, cs.active_lang, dummy_lprob, task, max_tok,
                                    with_timestamps, temp, rng, res_w, err)) {
                                return false;
                            }
                            bool still_bad = (res_w.compression_ratio > 2.4) || (res_w.avg_logprob < -1.0);
                            if (res_w.no_speech_prob > 0.6) still_bad = false;
                            if (!still_bad) break;
                        }
                    }

                    cuckoo_whisper::whisper_advance_window(
                        res_w, tokenizer, cs.seek, cs.content_frames, wi.segment_size,
                        double(wi.seek) * 0.01, double(wi.segment_size) * 0.01,
                        results_out[wi.ci].segments, results_out[wi.ci].gen_ids, cs.last_ended_eot
                    );
                }

                const double dec_batch_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
                const double enc_share = enc_batch_ms / double(B_dec);
                const double dec_share = dec_batch_ms / double(B_dec);
                for (int s = 0; s < B_dec; ++s) {
                    const size_t ci = wave[w_pos + size_t(s)].ci;
                    results_out[ci].t_enc_ms += enc_share;
                    results_out[ci].t_dec_ms += dec_share;
                }

                w_pos += size_t(B_dec);
            }
        }

        CHECK_CUDA_ERR(cudaStreamSynchronize(stream), err);

        for (size_t i = 0; i < B; ++i) {
            if (clips[i].len == 0) continue;
            DecodeResult &r = results_out[i];
            if (clips[i].last_ended_eot && (r.gen_ids.empty() || r.gen_ids.back() != tokenizer.eot)) {
                r.gen_ids.push_back(tokenizer.eot);
            }
            for (const auto &seg : r.segments) {
                if (!seg.text.empty()) {
                    if (!r.text.empty()) r.text += " ";
                    r.text += seg.text;
                }
            }
            r.ok = true;
            r.language = clips[i].active_lang.empty() ? "en" : clips[i].active_lang;
            r.language_prob = clips[i].first_lang_prob;
        }
        return true;
    }
};

} // namespace cuckoo_cuda
