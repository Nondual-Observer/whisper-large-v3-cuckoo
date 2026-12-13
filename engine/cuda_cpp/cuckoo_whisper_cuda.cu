/*
 * cuckoo_whisper_cuda.cu - Native C++17 / CUDA Runtime for Whisper-Large-v3 Cuckoo (SPH3V30 v3)
 * ==============================================================================================
 * Zero Python / PyTorch / Triton runtime dependencies:
 *   - Streams `.sph` weights into 1 contiguous GPU weights arena via a small <= 12 MiB host
 *     staging buffer (keeping CPU RSS ultra-low, ~0.2-0.4 GiB total process host RAM).
 *   - Uses cuBLAS Tensor Core HMMA + custom warp-shuffle Planar-32 FWHT-64, zero-unpack
 *     Q4_LUT16_G64 & Q8_0_G64 GEMV, GPU Hann-400 STFT + 128-Mel, and CUDA Graph decode capture.
 */

#include "cuckoo_cuda_api.h"
#include "cuckoo_cuda_kernels.cuh"
#include "../cpu_cpp/cuckoo_whisper_common.hpp"

#include <cublas_v2.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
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

static inline void set_err(char *buf, size_t sz, const std::string &msg) {
    if (!buf || sz == 0) return;
    size_t n = std::min(sz - 1, msg.size());
    std::memcpy(buf, msg.data(), n);
    buf[n] = '\0';
}

static inline size_t align256(size_t n) {
    return (n + 255ULL) & ~255ULL;
}

#define CHECK_CUDA_ERR(call, err_str)                                                       \
    do {                                                                                    \
        cudaError_t _ce = (call);                                                           \
        if (_ce != cudaSuccess) {                                                           \
            (err_str) = std::string(#call " failed: ") + cudaGetErrorString(_ce);           \
            return false;                                                                   \
        }                                                                                   \
    } while (0)

#define CHECK_CUBLAS_ERR(call, err_str)                                                     \
    do {                                                                                    \
        cublasStatus_t _cs = (call);                                                        \
        if (_cs != CUBLAS_STATUS_SUCCESS) {                                                 \
            (err_str) = std::string(#call " failed: cublasStatus=") + std::to_string(int(_cs)); \
            return false;                                                                   \
        }                                                                                   \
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

/** Encapsulates per-bucket Cross-KV arena + captured CUDA Graph for decode `M = 1`. */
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

static constexpr size_t kStagingBytes = 12ULL << 20; // 12 MiB max host staging buffer

class CuckooWhisperCUDA {
public:
    CuckooWhisperCUDA() = default;
    CuckooWhisperCUDA(const CuckooWhisperCUDA &) = delete;
    CuckooWhisperCUDA &operator=(const CuckooWhisperCUDA &) = delete;
    CuckooWhisperCUDA(CuckooWhisperCUDA &&) = delete;
    CuckooWhisperCUDA &operator=(CuckooWhisperCUDA &&) = delete;

    int device_id = 0;
    WhisperArch arch;
    WhisperTiktoken tokenizer;
    std::vector<float> pi0_tail_imp;
    float lut16[16] = {};

    double load_s = 0.0;
    size_t weights_vram_bytes = 0;
    size_t runtime_vram_bytes = 0;
    size_t peak_vram_alloc_bytes = 0;

    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;

    GpuArena weights_arena;
    GpuArena runtime_arena;
    CrossBucket cross;

    // GPU stems, norms, tables
    half *d_conv1_w = nullptr, *d_conv2_w = nullptr; // [C_out, 3, C_in]
    float *d_conv1_b = nullptr, *d_conv2_b = nullptr;
    half *d_enc_pos = nullptr, *d_dec_pos = nullptr;
    float *d_enc_ln_post_w = nullptr, *d_enc_ln_post_b = nullptr;
    float *d_dec_ln_w = nullptr, *d_dec_ln_b = nullptr;
    float *d_mel_filters_128 = nullptr; // [128, 201]

    GpuLinearQ tok_emb;
    std::vector<GpuEncBlock> enc_blocks;
    std::vector<GpuDecBlock> dec_blocks;

    // Runtime buffers inside runtime_arena
    void *d_cublas_ws = nullptr;
    half *d_w_scratch = nullptr;       // [5120 * 1280]
    float *d_hann = nullptr;           // [400]
    float *d_dft_cos = nullptr;        // [201 * 400]
    float *d_dft_sin = nullptr;        // [201 * 400]
    float *d_wav_f32 = nullptr;        // [480000]
    float *d_mags_f32 = nullptr;       // [3000 * 201]
    float *d_mel_f32 = nullptr;        // [3000 * 128]
    int *d_mel_max_bits = nullptr;     // [1]
    half *d_mel_f16 = nullptr;         // [3000 * 128]

    // Aliased Encoder / Conv buffers
    uint8_t *d_enc_pool_a = nullptr;   // ~32 MiB
    uint8_t *d_enc_pool_b = nullptr;   // ~32 MiB
    half *d_enc_x = nullptr;           // [1500 * 1280]
    half *d_enc_h = nullptr;           // [1500 * 1280]
    int32_t *d_tail_pos = nullptr;     // [1500]
    float *d_tail_bias = nullptr;      // [1500]

    // Reusable host scratch for Pi_0 / M_xa async transfers
    std::vector<int32_t> h_tail_pos_buf;
    std::vector<float> h_tail_bias_buf;
    int32_t h_mxa_buf = 0;

    // Decode state & scratch (zero alloc during CUDA Graph)
    half *d_self_k = nullptr;          // [n_dec, n_head, max_ctx, 64]
    half *d_self_v = nullptr;
    int32_t *d_tok = nullptr;          // [d_tok, d_pos, d_mxa] packed for single H2D transfer
    int32_t *d_pos = nullptr;
    int32_t *d_mxa = nullptr;
    int32_t *d_nxt = nullptr;
    half *d_m1_x = nullptr;
    half *d_m1_hrot = nullptr;
    half *d_m1_qkv = nullptr;
    half *d_m1_proj = nullptr;
    half *d_m1_mlp = nullptr;
    half *d_m1_mlp_rot = nullptr;
    float *d_m1_logits = nullptr;      // [n_vocab]
    float *d_m1_ca_po = nullptr;       // [n_head * 8 * 64]
    float *d_m1_ca_pm = nullptr;       // [n_head * 8]
    float *d_m1_ca_pl = nullptr;       // [n_head * 8]

    ~CuckooWhisperCUDA() { destroy(); }

    void destroy() {
        if (device_id >= 0) cudaSetDevice(device_id);
        if (stream) cudaStreamSynchronize(stream);
        cross.destroy();
        runtime_arena.free_arena();
        weights_arena.free_arena();
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }

    bool load(const std::string &sph_path, int dev_id, std::string &err) {
        auto t0 = std::chrono::steady_clock::now();
        device_id = dev_id;
        CHECK_CUDA_ERR(cudaSetDevice(device_id), err);
        CHECK_CUDA_ERR(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), err);
        CHECK_CUBLAS_ERR(cublasCreate(&cublas), err);
        CHECK_CUBLAS_ERR(cublasSetStream(cublas, stream), err);

        Sph3ContainerReader reader;
        if (!reader.open_and_parse(sph_path, err)) return false;
        arch = reader.arch;
        std::memcpy(lut16, reader.lut16, sizeof(lut16));
        CHECK_CUDA_ERR(cudaMemcpyToSymbol(c_lut16, lut16, sizeof(lut16)), err);

        const int NL_enc = arch.n_audio_layer;
        const int NL_dec = arch.n_text_layer;
        const int D = arch.n_audio_state;
        const int FFN_exp = 4 * D;
        const int n_head = arch.n_audio_head;
        if (NL_enc <= 0 || NL_enc > 256 || NL_dec <= 0 || NL_dec > 256 ||
            D <= 0 || n_head <= 0 || arch.n_text_head <= 0 ||
            arch.n_text_state != D || arch.n_text_head != n_head ||
            arch.n_audio_ctx < 256 || arch.n_audio_ctx > 16384 ||
            arch.n_text_ctx < 8 || arch.n_text_ctx > 4096 ||
            arch.n_vocab <= 50365 || arch.n_vocab > (1 << 20) || arch.n_mels != 128) {
            err = "Invalid or unsupported Whisper architecture metadata in .sph header";
            return false;
        }
        const int head_dim = D / n_head;
        if (head_dim != 64 || (D % 64) != 0) {
            err = "CUDA engine requires head_dim==64 and D%64==0";
            return false;
        }

        // Verify required quantized & raw tensors exist and inspect dtypes for QKV fusion
        auto find_q = [&](const std::string &nm) -> const Sph3QuantEntry * {
            auto it = reader.quant_idx.find(nm);
            return (it != reader.quant_idx.end()) ? &reader.quants[it->second] : nullptr;
        };
        auto find_raw = [&](const std::string &nm) -> const Sph3RawEntry * {
            auto it = reader.raws.find(nm);
            return (it != reader.raws.end()) ? &it->second : nullptr;
        };

        auto check_req_raw = [&](const std::string &nm, size_t min_bytes = 1) -> bool {
            const Sph3RawEntry *re = find_raw(nm);
            if (!re || re->nbytes < min_bytes) {
                err = "Missing or truncated raw tensor: " + nm;
                return false;
            }
            return true;
        };
        auto check_req_q = [&](const std::string &nm) -> bool {
            if (!find_q(nm)) { err = "Missing required quantized tensor: " + nm; return false; }
            return true;
        };

        if (!check_req_raw("pi0_tail_importance", size_t(arch.n_audio_ctx) * sizeof(float)) ||
            !check_req_raw("mel_filters_128", 128ULL * 201ULL * sizeof(float)) ||
            !check_req_raw("multilingual_tiktoken", 2ULL) ||
            !check_req_raw("encoder.conv1.weight", size_t(D) * size_t(arch.n_mels) * 3ULL * 2ULL) ||
            !check_req_raw("encoder.conv1.bias", size_t(D) * sizeof(float)) ||
            !check_req_raw("encoder.conv2.weight", size_t(D) * size_t(D) * 3ULL * 2ULL) ||
            !check_req_raw("encoder.conv2.bias", size_t(D) * sizeof(float)) ||
            !check_req_raw("encoder.positional_embedding", size_t(arch.n_audio_ctx) * size_t(D) * 2ULL) ||
            !check_req_raw("encoder.ln_post.weight", size_t(D) * sizeof(float)) ||
            !check_req_raw("encoder.ln_post.bias", size_t(D) * sizeof(float)) ||
            !check_req_raw("decoder.positional_embedding", size_t(arch.n_text_ctx) * size_t(D) * 2ULL) ||
            !check_req_raw("decoder.ln.weight", size_t(D) * sizeof(float)) ||
            !check_req_raw("decoder.ln.bias", size_t(D) * sizeof(float))) return false;
        if (!check_req_q("decoder.token_embedding.weight")) return false;

        enc_blocks.resize(size_t(NL_enc));
        dec_blocks.resize(size_t(NL_dec));

        // 2-pass layout on weights_arena: Pass 0 computes byte offsets, Pass 1 allocates ONE slab & sets pointers
        auto layout_q_single = [&](const std::string &wnm, GpuLinearQ &out, bool read_bias, int exp_r = 0, int exp_c = 0) -> bool {
            const Sph3QuantEntry *qe = find_q(wnm);
            if (!qe) { err = "Missing quantized weight: " + wnm; return false; }
            if ((exp_r > 0 && qe->R != exp_r) || (exp_c > 0 && qe->C != exp_c)) {
                err = "Shape mismatch for quant tensor: " + wnm;
                return false;
            }
            out.valid = true;
            out.is_i8 = qe->is_i8;
            out.R = qe->R;
            out.C = qe->C;
            size_t wb = size_t(qe->R) * size_t(qe->is_i8 ? qe->C : (qe->C / 2));
            size_t sc_cnt = size_t(qe->R) * size_t(qe->C / 64);
            out.w = weights_arena.reserve_bytes(wb);
            out.sc = weights_arena.reserve<half>(sc_cnt);
            if (read_bias && wnm.size() > 7 && wnm.substr(wnm.size() - 7) == ".weight") {
                std::string bnm = wnm.substr(0, wnm.size() - 7) + ".bias";
                const Sph3RawEntry *bre = find_raw(bnm);
                if (bre) {
                    if (bre->nbytes < size_t(qe->R) * sizeof(float)) {
                        err = "Truncated bias tensor: " + bnm;
                        return false;
                    }
                    out.bias = weights_arena.reserve<float>(size_t(qe->R));
                }
            }
            return true;
        };

        auto layout_q_fused = [&](const std::vector<std::string> &wnms, GpuLinearQ &out, bool &can_fuse, int exp_r_each, int exp_c) -> bool {
            can_fuse = true;
            std::vector<const Sph3QuantEntry *> qes;
            int R_tot = 0, C0 = 0;
            bool is_i8_0 = false;
            for (size_t idx = 0; idx < wnms.size(); ++idx) {
                const Sph3QuantEntry *qe = find_q(wnms[idx]);
                if (!qe) { err = "Missing quantized weight: " + wnms[idx]; return false; }
                if ((exp_r_each > 0 && qe->R != exp_r_each) || (exp_c > 0 && qe->C != exp_c)) {
                    err = "Shape mismatch for quant tensor: " + wnms[idx];
                    return false;
                }
                if (idx == 0) { C0 = qe->C; is_i8_0 = qe->is_i8; }
                if (qe->C != C0 || qe->is_i8 != is_i8_0) can_fuse = false;
                R_tot += qe->R;
                qes.push_back(qe);
            }
            if (!can_fuse) return true;
            out.valid = true;
            out.is_i8 = is_i8_0;
            out.R = R_tot;
            out.C = C0;
            size_t wb = size_t(R_tot) * size_t(is_i8_0 ? C0 : (C0 / 2));
            size_t sc_cnt = size_t(R_tot) * size_t(C0 / 64);
            out.w = weights_arena.reserve_bytes(wb);
            out.sc = weights_arena.reserve<half>(sc_cnt);
            bool any_bias = false;
            for (size_t idx = 0; idx < wnms.size(); ++idx) {
                std::string bnm = wnms[idx].substr(0, wnms[idx].size() - 7) + ".bias";
                const Sph3RawEntry *bre = find_raw(bnm);
                if (bre) {
                    if (bre->nbytes < size_t(qes[idx]->R) * sizeof(float)) {
                        err = "Truncated bias tensor: " + bnm;
                        return false;
                    }
                    any_bias = true;
                }
            }
            if (any_bias) out.bias = weights_arena.reserve<float>(size_t(R_tot));
            return true;
        };

        const size_t conv1_elems_req = size_t(D) * size_t(arch.n_mels) * 3ULL;
        const size_t conv2_elems_req = size_t(D) * size_t(D) * 3ULL;
        const size_t enc_pos_elems_req = size_t(arch.n_audio_ctx) * size_t(D);
        const size_t dec_pos_elems_req = size_t(arch.n_text_ctx) * size_t(D);
        const size_t mel_flt_elems_req = 128ULL * 201ULL;

        auto layout_weights_pass = [&]() -> bool {
            const Sph3RawEntry *c1 = find_raw("encoder.conv1.weight");
            const Sph3RawEntry *c2 = find_raw("encoder.conv2.weight");
            if (c1->nbytes != conv1_elems_req * sizeof(half) ||
                c2->nbytes != conv2_elems_req * sizeof(half)) {
                err = "Malformed conv stem tensor byte size in .sph header";
                return false;
            }
            d_conv1_w = weights_arena.reserve<half>(conv1_elems_req);
            d_conv1_b = weights_arena.reserve<float>(size_t(D));
            d_conv2_w = weights_arena.reserve<half>(conv2_elems_req);
            d_conv2_b = weights_arena.reserve<float>(size_t(D));
            d_enc_pos = weights_arena.reserve<half>(enc_pos_elems_req);
            d_dec_pos = weights_arena.reserve<half>(dec_pos_elems_req);
            d_enc_ln_post_w = weights_arena.reserve<float>(size_t(D));
            d_enc_ln_post_b = weights_arena.reserve<float>(size_t(D));
            d_dec_ln_w = weights_arena.reserve<float>(size_t(D));
            d_dec_ln_b = weights_arena.reserve<float>(size_t(D));
            d_mel_filters_128 = weights_arena.reserve<float>(mel_flt_elems_req);

            if (!layout_q_single("decoder.token_embedding.weight", tok_emb, false, arch.n_vocab, D)) return false;

            const size_t d_f32_bytes = size_t(D) * sizeof(float);
            for (int i = 0; i < NL_enc; ++i) {
                std::string p = "encoder.blocks." + std::to_string(i);
                GpuEncBlock &b = enc_blocks[size_t(i)];
                if (!check_req_raw(p + ".attn_ln.weight", d_f32_bytes) || !check_req_raw(p + ".attn_ln.bias", d_f32_bytes) ||
                    !check_req_raw(p + ".mlp_ln.weight", d_f32_bytes) || !check_req_raw(p + ".mlp_ln.bias", d_f32_bytes)) return false;
                b.attn_ln_w = weights_arena.reserve<float>(size_t(D));
                b.attn_ln_b = weights_arena.reserve<float>(size_t(D));
                b.mlp_ln_w = weights_arena.reserve<float>(size_t(D));
                b.mlp_ln_b = weights_arena.reserve<float>(size_t(D));
                bool fused = false;
                if (!layout_q_fused({p + ".attn.query.weight", p + ".attn.key.weight", p + ".attn.value.weight"}, b.qkv, fused, D, D)) return false;
                if (!fused) {
                    if (!layout_q_single(p + ".attn.query.weight", b.q, true, D, D) ||
                        !layout_q_single(p + ".attn.key.weight", b.k, false, D, D) ||
                        !layout_q_single(p + ".attn.value.weight", b.v, true, D, D)) return false;
                }
                if (!layout_q_single(p + ".attn.out.weight", b.o, true, D, D) ||
                    !layout_q_single(p + ".mlp1.weight", b.mlp1, true, FFN_exp, D) ||
                    !layout_q_single(p + ".mlp2.weight", b.mlp2, true, D, FFN_exp)) return false;
            }

            for (int i = 0; i < NL_dec; ++i) {
                std::string p = "decoder.blocks." + std::to_string(i);
                GpuDecBlock &b = dec_blocks[size_t(i)];
                if (!check_req_raw(p + ".attn_ln.weight", d_f32_bytes) || !check_req_raw(p + ".attn_ln.bias", d_f32_bytes) ||
                    !check_req_raw(p + ".cross_attn_ln.weight", d_f32_bytes) || !check_req_raw(p + ".cross_attn_ln.bias", d_f32_bytes) ||
                    !check_req_raw(p + ".mlp_ln.weight", d_f32_bytes) || !check_req_raw(p + ".mlp_ln.bias", d_f32_bytes)) return false;
                b.attn_ln_w = weights_arena.reserve<float>(size_t(D));
                b.attn_ln_b = weights_arena.reserve<float>(size_t(D));
                b.ca_ln_w = weights_arena.reserve<float>(size_t(D));
                b.ca_ln_b = weights_arena.reserve<float>(size_t(D));
                b.mlp_ln_w = weights_arena.reserve<float>(size_t(D));
                b.mlp_ln_b = weights_arena.reserve<float>(size_t(D));
                bool fused_qkv = false, fused_cakv = false;
                if (!layout_q_fused({p + ".attn.query.weight", p + ".attn.key.weight", p + ".attn.value.weight"}, b.qkv, fused_qkv, D, D)) return false;
                if (!fused_qkv) {
                    if (!layout_q_single(p + ".attn.query.weight", b.q, true, D, D) ||
                        !layout_q_single(p + ".attn.key.weight", b.k, false, D, D) ||
                        !layout_q_single(p + ".attn.value.weight", b.v, true, D, D)) return false;
                }
                if (!layout_q_single(p + ".attn.out.weight", b.o, true, D, D) ||
                    !layout_q_single(p + ".cross_attn.query.weight", b.ca_q, true, D, D)) return false;
                if (!layout_q_fused({p + ".cross_attn.key.weight", p + ".cross_attn.value.weight"}, b.ca_kv, fused_cakv, D, D)) return false;
                if (!fused_cakv) {
                    if (!layout_q_single(p + ".cross_attn.key.weight", b.ca_k, false, D, D) ||
                        !layout_q_single(p + ".cross_attn.value.weight", b.ca_v, true, D, D)) return false;
                }
                if (!layout_q_single(p + ".cross_attn.out.weight", b.ca_o, true, D, D) ||
                    !layout_q_single(p + ".mlp1.weight", b.mlp1, true, FFN_exp, D) ||
                    !layout_q_single(p + ".mlp2.weight", b.mlp2, true, D, FFN_exp)) return false;
            }
            return true;
        };

        weights_arena.begin_count();
        if (!layout_weights_pass()) return false;
        if (!weights_arena.allocate(err)) return false;
        weights_arena.reset_assign();
        if (!layout_weights_pass()) return false;
        weights_vram_bytes = weights_arena.capacity;

        // Allocate single runtime arena BEFORE streaming conv weights (uses d_w_scratch for GPU conv transpose)
        const int d_mlp = dec_blocks[0].mlp1.R;
        if (d_mlp <= 0 || (d_mlp % 64) != 0) {
            err = "Invalid decoder MLP dimension in .sph weights";
            return false;
        }
        const size_t conv1_elems = size_t(D) * size_t(arch.n_mels) * size_t(3);
        const size_t conv2_elems = size_t(D) * size_t(D) * size_t(3);
        const size_t w_scratch_elems = std::max<size_t>(size_t(d_mlp) * size_t(D), std::max<size_t>(conv1_elems, conv2_elems));
        const size_t enc_pool_bytes = std::max<size_t>(
            size_t(32) << 20,
            std::max<size_t>(size_t(arch.n_audio_ctx) * size_t(4) * size_t(D) * sizeof(half),
                             size_t(arch.n_audio_ctx) * size_t(d_mlp) * sizeof(half)));
        auto layout_runtime_pass = [&]() {
            d_cublas_ws = runtime_arena.reserve_bytes(4ULL << 20);
            d_w_scratch = runtime_arena.reserve<half>(w_scratch_elems);
            d_hann = runtime_arena.reserve<float>(400);
            d_dft_cos = runtime_arena.reserve<float>(201 * 400);
            d_dft_sin = runtime_arena.reserve<float>(201 * 400);
            d_wav_f32 = runtime_arena.reserve<float>(480000);
            d_mags_f32 = runtime_arena.reserve<float>(3000 * 201);
            d_mel_f32 = runtime_arena.reserve<float>(3000 * 128);
            d_mel_max_bits = runtime_arena.reserve<int>(1);
            d_mel_f16 = runtime_arena.reserve<half>(3000 * 128);
            d_enc_pool_a = runtime_arena.reserve_bytes(enc_pool_bytes);
            d_enc_pool_b = runtime_arena.reserve_bytes(enc_pool_bytes);
            d_enc_x = runtime_arena.reserve<half>(1500 * size_t(D));
            d_enc_h = runtime_arena.reserve<half>(1500 * size_t(D));
            d_tail_pos = runtime_arena.reserve<int32_t>(1500);
            d_tail_bias = runtime_arena.reserve<float>(1500);

            size_t self_elems = size_t(NL_dec) * size_t(n_head) * size_t(arch.n_text_ctx) * 64ULL;
            d_self_k = runtime_arena.reserve<half>(self_elems);
            d_self_v = runtime_arena.reserve<half>(self_elems);

            d_tok = runtime_arena.reserve<int32_t>(3);
            d_pos = d_tok ? (d_tok + 1) : nullptr;
            d_mxa = d_tok ? (d_tok + 2) : nullptr;
            d_nxt = runtime_arena.reserve<int32_t>(1);
            d_m1_x = runtime_arena.reserve<half>(size_t(D));
            d_m1_hrot = runtime_arena.reserve<half>(size_t(D));
            d_m1_qkv = runtime_arena.reserve<half>(3ULL * size_t(D));
            d_m1_proj = runtime_arena.reserve<half>(size_t(D));
            d_m1_mlp = runtime_arena.reserve<half>(size_t(d_mlp));
            d_m1_mlp_rot = runtime_arena.reserve<half>(size_t(d_mlp));
            d_m1_logits = runtime_arena.reserve<float>(size_t(arch.n_vocab));
            d_m1_ca_po = runtime_arena.reserve<float>(size_t(n_head) * size_t(kCrossNSplits) * 64ULL);
            d_m1_ca_pm = runtime_arena.reserve<float>(size_t(n_head) * size_t(kCrossNSplits));
            d_m1_ca_pl = runtime_arena.reserve<float>(size_t(n_head) * size_t(kCrossNSplits));
        };

        runtime_arena.begin_count();
        layout_runtime_pass();
        if (!runtime_arena.allocate(err)) return false;
        runtime_arena.reset_assign();
        layout_runtime_pass();
        runtime_vram_bytes = runtime_arena.capacity;
        CHECK_CUBLAS_ERR(cublasSetWorkspace(cublas, d_cublas_ws, 4ULL << 20), err);

        // Single reusable pinned host staging buffer (freed right after load completes!)
        uint8_t *h_stage = nullptr;
        bool pinned = (cudaMallocHost(reinterpret_cast<void **>(&h_stage), kStagingBytes) == cudaSuccess);
        std::vector<uint8_t> heap_stage;
        if (!pinned) {
            heap_stage.resize(kStagingBytes);
            h_stage = heap_stage.data();
        }
        auto free_stage = [&]() {
            if (pinned && h_stage) { cudaFreeHost(h_stage); h_stage = nullptr; }
        };

        auto stream_to_gpu = [&](size_t file_off, size_t nbytes, void *dst_gpu) -> bool {
            size_t done = 0;
            uint8_t *gptr = static_cast<uint8_t *>(dst_gpu);
            while (done < nbytes) {
                size_t chunk = std::min(kStagingBytes, nbytes - done);
                if (!reader.pread_exact(reader.data_base + file_off + done, h_stage, chunk)) {
                    err = "Read error while streaming .sph payload";
                    return false;
                }
                cudaError_t ce = cudaMemcpy(gptr + done, h_stage, chunk, cudaMemcpyHostToDevice);
                if (ce != cudaSuccess) {
                    char msg[256];
                    std::snprintf(msg, sizeof(msg),
                        "cudaMemcpy H2D failed (%s): off=%zu nbytes=%zu done=%zu chunk=%zu dst=%p h_stage=%p pinned=%d weights_base=%p runtime_base=%p",
                        cudaGetErrorString(ce), file_off, nbytes, done, chunk, (void *)(gptr + done), (void *)h_stage, int(pinned), (void *)weights_arena.base, (void *)runtime_arena.base);
                    err = msg;
                    return false;
                }
                done += chunk;
            }
            return true;
        };

        auto upload_raw = [&](const std::string &nm, void *dst_gpu, size_t copy_bytes) -> bool {
            const Sph3RawEntry *re = find_raw(nm);
            if (!re || re->nbytes < copy_bytes) { err = "Missing or truncated raw tensor: " + nm; return false; }
            if (!stream_to_gpu(re->offset, copy_bytes, dst_gpu)) { err = "[" + nm + "] " + err; return false; }
            return true;
        };

        auto upload_conv_w = [&](const std::string &nm, half *dst_gpu, int C_out, int C_in) -> bool {
            const Sph3RawEntry *re = find_raw(nm);
            const size_t need_b = size_t(C_out) * size_t(C_in) * 3ULL * sizeof(half);
            if (!re || re->nbytes != need_b) { err = "Missing or malformed conv tensor: " + nm; return false; }
            if (re->shape.size() == 3 && re->shape[1] == 3) {
                if (!stream_to_gpu(re->offset, need_b, dst_gpu)) { err = "[" + nm + "] " + err; return false; }
                return true;
            }
            if (!stream_to_gpu(re->offset, need_b, d_w_scratch)) { err = "[" + nm + "] " + err; return false; }
            int64_t tot = int64_t(C_out) * C_in * 3;
            int blk = 256;
            transpose_conv_k3_kernel<<<int((tot + blk - 1) / blk), blk, 0, stream>>>(d_w_scratch, dst_gpu, C_out, C_in);
            CHECK_CUDA_ERR(cudaGetLastError(), err);
            CHECK_CUDA_ERR(cudaStreamSynchronize(stream), err);
            return true;
        };

        auto permute_i8_gpu = [&](int8_t *gpu_ptr, int R, int C) -> bool {
            int64_t n_grp = int64_t(R) * int64_t(C / 64);
            int threads = 256; // 8 warps = 8 groups per block
            int blocks = int((n_grp + 7) / 8);
            permute_i8_planar32_kernel<<<blocks, threads, 0, stream>>>(gpu_ptr, gpu_ptr, n_grp);
            CHECK_CUDA_ERR(cudaGetLastError(), err);
            return true;
        };

        auto upload_q_single = [&](const std::string &wnm, GpuLinearQ &lq) -> bool {
            const Sph3QuantEntry *qe = find_q(wnm);
            const size_t wb = size_t(qe->R) * size_t(qe->is_i8 ? qe->C : (qe->C / 2));
            const size_t sc_b = size_t(qe->R) * size_t(qe->C / 64) * sizeof(half);
            if (!stream_to_gpu(qe->off_w, wb, lq.w)) { err = "[" + wnm + ".w] " + err; return false; }
            if (!stream_to_gpu(qe->off_sc, sc_b, lq.sc)) { err = "[" + wnm + ".sc] " + err; return false; }
            if (qe->is_i8 && !permute_i8_gpu(static_cast<int8_t *>(lq.w), qe->R, qe->C)) return false;
            if (lq.bias) {
                std::string bnm = wnm.substr(0, wnm.size() - 7) + ".bias";
                if (!upload_raw(bnm, lq.bias, size_t(qe->R) * sizeof(float))) return false;
            }
            return true;
        };

        auto upload_q_parts = [&](const std::vector<std::string> &wnms, GpuLinearQ &fused_out) -> bool {
            size_t row_off = 0;
            for (const std::string &wnm : wnms) {
                const Sph3QuantEntry *qe = find_q(wnm);
                size_t row_stride_w = qe->is_i8 ? size_t(qe->C) : size_t(qe->C / 2);
                size_t row_stride_sc = size_t(qe->C / 64);
                uint8_t *dst_w = static_cast<uint8_t *>(fused_out.w) + row_off * row_stride_w;
                half *dst_sc = fused_out.sc + row_off * row_stride_sc;
                if (!stream_to_gpu(qe->off_w, size_t(qe->R) * row_stride_w, dst_w)) { err = "[fused:" + wnm + ".w] " + err; return false; }
                if (!stream_to_gpu(qe->off_sc, size_t(qe->R) * row_stride_sc * sizeof(half), dst_sc)) { err = "[fused:" + wnm + ".sc] " + err; return false; }
                if (qe->is_i8 && !permute_i8_gpu(reinterpret_cast<int8_t *>(dst_w), qe->R, qe->C)) return false;
                if (fused_out.bias) {
                    std::string bnm = wnm.substr(0, wnm.size() - 7) + ".bias";
                    float *dst_b = fused_out.bias + row_off;
                    if (find_raw(bnm)) {
                        if (!upload_raw(bnm, dst_b, size_t(qe->R) * sizeof(float))) return false;
                    } else {
                        CHECK_CUDA_ERR(cudaMemsetAsync(dst_b, 0, size_t(qe->R) * sizeof(float), stream), err);
                    }
                }
                row_off += size_t(qe->R);
            }
            return true;
        };

        // Load small host metadata (pi0_tail_importance, multilingual_tiktoken)
        const Sph3RawEntry *pi0_e = find_raw("pi0_tail_importance");
        pi0_tail_imp.resize(size_t(arch.n_audio_ctx));
        if (!reader.pread_exact(reader.data_base + pi0_e->offset, pi0_tail_imp.data(), size_t(arch.n_audio_ctx) * sizeof(float))) {
            free_stage(); err = "Failed reading pi0_tail_importance"; return false;
        }
        const Sph3RawEntry *tik_e = find_raw("multilingual_tiktoken");
        std::vector<uint8_t> tik_buf(tik_e->nbytes);
        if (!reader.pread_exact(reader.data_base + tik_e->offset, tik_buf.data(), tik_e->nbytes)) {
            free_stage(); err = "Failed reading multilingual_tiktoken"; return false;
        }
        tokenizer.init_from_bytes(tik_buf.data(), tik_buf.size(), arch.num_languages);
        std::vector<uint8_t>().swap(tik_buf);

        // Stream all GPU tensors (strictly bounded by reserved byte sizes!)
        const size_t d_f32_bytes = size_t(D) * sizeof(float);
        bool ok_up = true;
        ok_up = ok_up && upload_conv_w("encoder.conv1.weight", d_conv1_w, D, arch.n_mels);
        ok_up = ok_up && upload_raw("encoder.conv1.bias", d_conv1_b, d_f32_bytes);
        ok_up = ok_up && upload_conv_w("encoder.conv2.weight", d_conv2_w, D, D);
        ok_up = ok_up && upload_raw("encoder.conv2.bias", d_conv2_b, d_f32_bytes);
        ok_up = ok_up && upload_raw("encoder.positional_embedding", d_enc_pos, enc_pos_elems_req * sizeof(half));
        ok_up = ok_up && upload_raw("encoder.ln_post.weight", d_enc_ln_post_w, d_f32_bytes);
        ok_up = ok_up && upload_raw("encoder.ln_post.bias", d_enc_ln_post_b, d_f32_bytes);
        ok_up = ok_up && upload_raw("decoder.positional_embedding", d_dec_pos, dec_pos_elems_req * sizeof(half));
        ok_up = ok_up && upload_raw("decoder.ln.weight", d_dec_ln_w, d_f32_bytes);
        ok_up = ok_up && upload_raw("decoder.ln.bias", d_dec_ln_b, d_f32_bytes);
        ok_up = ok_up && upload_raw("mel_filters_128", d_mel_filters_128, mel_flt_elems_req * sizeof(float));
        ok_up = ok_up && upload_q_single("decoder.token_embedding.weight", tok_emb);

        for (int i = 0; i < NL_enc && ok_up; ++i) {
            std::string p = "encoder.blocks." + std::to_string(i);
            GpuEncBlock &b = enc_blocks[size_t(i)];
            ok_up = ok_up && upload_raw(p + ".attn_ln.weight", b.attn_ln_w, d_f32_bytes);
            ok_up = ok_up && upload_raw(p + ".attn_ln.bias", b.attn_ln_b, d_f32_bytes);
            ok_up = ok_up && upload_raw(p + ".mlp_ln.weight", b.mlp_ln_w, d_f32_bytes);
            ok_up = ok_up && upload_raw(p + ".mlp_ln.bias", b.mlp_ln_b, d_f32_bytes);
            if (b.qkv.valid) {
                ok_up = ok_up && upload_q_parts({p + ".attn.query.weight", p + ".attn.key.weight", p + ".attn.value.weight"}, b.qkv);
            } else {
                ok_up = ok_up && upload_q_single(p + ".attn.query.weight", b.q) &&
                        upload_q_single(p + ".attn.key.weight", b.k) &&
                        upload_q_single(p + ".attn.value.weight", b.v);
            }
            ok_up = ok_up && upload_q_single(p + ".attn.out.weight", b.o) &&
                    upload_q_single(p + ".mlp1.weight", b.mlp1) &&
                    upload_q_single(p + ".mlp2.weight", b.mlp2);
        }

        for (int i = 0; i < NL_dec && ok_up; ++i) {
            std::string p = "decoder.blocks." + std::to_string(i);
            GpuDecBlock &b = dec_blocks[size_t(i)];
            ok_up = ok_up && upload_raw(p + ".attn_ln.weight", b.attn_ln_w, d_f32_bytes);
            ok_up = ok_up && upload_raw(p + ".attn_ln.bias", b.attn_ln_b, d_f32_bytes);
            ok_up = ok_up && upload_raw(p + ".cross_attn_ln.weight", b.ca_ln_w, d_f32_bytes);
            ok_up = ok_up && upload_raw(p + ".cross_attn_ln.bias", b.ca_ln_b, d_f32_bytes);
            ok_up = ok_up && upload_raw(p + ".mlp_ln.weight", b.mlp_ln_w, d_f32_bytes);
            ok_up = ok_up && upload_raw(p + ".mlp_ln.bias", b.mlp_ln_b, d_f32_bytes);
            if (b.qkv.valid) {
                ok_up = ok_up && upload_q_parts({p + ".attn.query.weight", p + ".attn.key.weight", p + ".attn.value.weight"}, b.qkv);
            } else {
                ok_up = ok_up && upload_q_single(p + ".attn.query.weight", b.q) &&
                        upload_q_single(p + ".attn.key.weight", b.k) &&
                        upload_q_single(p + ".attn.value.weight", b.v);
            }
            ok_up = ok_up && upload_q_single(p + ".attn.out.weight", b.o) &&
                    upload_q_single(p + ".cross_attn.query.weight", b.ca_q);
            if (b.ca_kv.valid) {
                ok_up = ok_up && upload_q_parts({p + ".cross_attn.key.weight", p + ".cross_attn.value.weight"}, b.ca_kv);
            } else {
                ok_up = ok_up && upload_q_single(p + ".cross_attn.key.weight", b.ca_k) &&
                        upload_q_single(p + ".cross_attn.value.weight", b.ca_v);
            }
            ok_up = ok_up && upload_q_single(p + ".cross_attn.out.weight", b.ca_o) &&
                    upload_q_single(p + ".mlp1.weight", b.mlp1) &&
                    upload_q_single(p + ".mlp2.weight", b.mlp2);
        }

        free_stage();
        reader.close();
        if (!ok_up) return false;

        // Precompute Hann(400) & DFT(201x400) tables on GPU once
        constexpr int N_FFT = 400;
        constexpr double kTwoPi = 6.28318530717958647692;
        std::vector<float> h_hann(N_FFT), h_cos(201 * N_FFT), h_sin(201 * N_FFT);
        for (int n = 0; n < N_FFT; ++n) h_hann[size_t(n)] = float(0.5 * (1.0 - std::cos(kTwoPi * n / double(N_FFT))));
        for (int k = 0; k <= 200; ++k) {
            for (int n = 0; n < N_FFT; ++n) {
                double ang = -kTwoPi * double(k * n) / double(N_FFT);
                h_cos[size_t(k * N_FFT + n)] = float(std::cos(ang));
                h_sin[size_t(k * N_FFT + n)] = float(std::sin(ang));
            }
        }
        CHECK_CUDA_ERR(cudaMemcpyAsync(d_hann, h_hann.data(), h_hann.size() * sizeof(float), cudaMemcpyHostToDevice, stream), err);
        CHECK_CUDA_ERR(cudaMemcpyAsync(d_dft_cos, h_cos.data(), h_cos.size() * sizeof(float), cudaMemcpyHostToDevice, stream), err);
        CHECK_CUDA_ERR(cudaMemcpyAsync(d_dft_sin, h_sin.data(), h_sin.size() * sizeof(float), cudaMemcpyHostToDevice, stream), err);
        CHECK_CUDA_ERR(cudaStreamSynchronize(stream), err);

        peak_vram_alloc_bytes = weights_vram_bytes + runtime_vram_bytes;
        load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }

    /** Ensure Cross-KV arena covers `n_enc` (`cap in {512, 1024, 1500}`). Destroys old CUDA Graph only if resized. */
    bool ensure_cross_pool(int n_enc, int &out_cap, std::string &err) {
        int want = (n_enc <= 512) ? 512 : ((n_enc <= 1024) ? 1024 : 1500);
        if (want > cross.cap) {
            cross.destroy();
            cross.cap = want;
            const size_t kv_elems = size_t(arch.n_text_layer) * size_t(arch.n_text_head) * size_t(want) * 64ULL;
            auto layout_c = [&]() {
                cross.d_cross_k = cross.arena.reserve<half>(kv_elems);
                cross.d_cross_v = cross.arena.reserve<half>(kv_elems);
                cross.d_cross_bias = cross.arena.reserve<float>(size_t(want));
            };
            cross.arena.begin_count();
            layout_c();
            if (!cross.arena.allocate(err)) return false;
            cross.arena.reset_assign();
            layout_c();
            peak_vram_alloc_bytes = std::max(peak_vram_alloc_bytes, weights_vram_bytes + runtime_vram_bytes + cross.arena.capacity);
        }
        out_cap = cross.cap;
        return true;
    }

    /** Linear GEMM (`M > 1`) via warp dequant into `d_w_scratch` + cuBLAS Tensor Core `cublasGemmEx`. */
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

    /** Linear GEMV (`M = 1`): half2 SMEM for R <= 5120 Q4, LDG.E.128 u4vec for I8 & vocab (CUDA Graph safe). */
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

    bool compute_log_mel_gpu_slice(const float *wav_ptr, size_t wav_len, int &n_act, std::string &err) {
        if (!wav_ptr || wav_len == 0) {
            n_act = 0;
            CHECK_CUDA_ERR(cudaMemsetAsync(d_mel_f16, 0, 3000ULL * 128ULL * sizeof(half), stream), err);
            return true;
        }
        std::vector<float> wav_pad;
        const float *wptr = wav_ptr;
        int n_wav = int(std::min<size_t>(wav_len, 480000ULL));
        if (n_wav < 201) {
            wav_pad.assign(201, 0.0f);
            std::memcpy(wav_pad.data(), wav_ptr, size_t(n_wav) * sizeof(float));
            wptr = wav_pad.data();
            n_wav = 201;
        }
        n_act = std::min(arch.n_audio_ctx, (n_wav / 320) + 1);
        int n_total_frames = (n_wav / 160) + 1;
        int n_frames = std::max(1, std::min(3000, n_total_frames - 1));

        CHECK_CUDA_ERR(cudaMemcpyAsync(d_wav_f32, wptr, size_t(n_wav) * sizeof(float), cudaMemcpyHostToDevice, stream), err);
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
            M_out = arch.n_audio_ctx; // 1500
            if (!run_conv_stem(d_mel_f16, 3000, arch.n_mels, d_conv1_w, d_conv1_b, 1, conv1_out, 3000, nullptr, err)) return false;
            if (!run_conv_stem(conv1_out, 3000, D, d_conv2_w, d_conv2_b, 2, d_enc_x, M_out, d_enc_pos, err)) return false;
        } else {
            int T_mel_act = n_win * 2;
            if (!run_conv_stem(d_mel_f16, T_mel_act, arch.n_mels, d_conv1_w, d_conv1_b, 1, conv1_out, T_mel_act, nullptr, err)) return false;
            if (!run_conv_stem(conv1_out, T_mel_act, D, d_conv2_w, d_conv2_b, 2, d_enc_x, n_win, d_enc_pos, err)) return false;

            half *sil_h1 = conv1_out;
            half *sil_h2 = conv1_out + 4ULL * size_t(D);
            const half *mel_sil = d_mel_f16 + (3000ULL - 4ULL) * size_t(arch.n_mels);
            if (!run_conv_stem(mel_sil, 4, arch.n_mels, d_conv1_w, d_conv1_b, 1, sil_h1, 4, nullptr, err)) return false;
            if (!run_conv_stem(sil_h1, 4, D, d_conv2_w, d_conv2_b, 2, sil_h2, 2, nullptr, err)) return false;

            int n_tail = int(h_tail_pos_buf.size());
            M_out = n_win + n_tail;
            CHECK_CUDA_ERR(cudaMemcpyAsync(d_tail_pos, h_tail_pos_buf.data(), size_t(n_tail) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);
            CHECK_CUDA_ERR(cudaMemcpyAsync(d_tail_bias, h_tail_bias_buf.data(), size_t(M_out) * sizeof(float), cudaMemcpyHostToDevice, stream), err);

            const int64_t t_elems = int64_t(n_tail) * D;
            pi0_fill_tail_kernel<<<int((t_elems + 255) / 256), 256, 0, stream>>>(
                sil_h2 + D, d_enc_pos, d_tail_pos, d_enc_x + int64_t(n_win) * D, n_tail, D);
            CHECK_CUDA_ERR(cudaGetLastError(), err);
            tail_bias_gpu = d_tail_bias;
        }

        // Phase-aliased Encoder scratch partitioning inside d_enc_pool_a (32 MiB) & d_enc_pool_b (32 MiB)
        half *d_qkv = reinterpret_cast<half *>(d_enc_pool_a);                              // <= 1500*3840*2 = 11.0 MiB
        half *d_act = d_qkv + int64_t(M_out) * 3 * D;                                      // <= 1500*1280*2 = 3.7 MiB
        half *d_P_buf = reinterpret_cast<half *>(d_enc_pool_a + (16ULL << 20));            // <= 16 MiB (head-chunk probs FP16)
        float *d_S_buf = reinterpret_cast<float *>(d_enc_pool_b);                          // 32 MiB (8.38M floats for scores FP32)
        half *d_mlp = reinterpret_cast<half *>(d_enc_pool_a);                              // <= 1500*5120*2 = 14.65 MiB
        half *d_mlp_rot = reinterpret_cast<half *>(d_enc_pool_b);                          // <= 1500*5120*2 = 14.65 MiB

        // Max head chunk fitting S_buf (32 MiB float = 8M floats) & P_buf (16 MiB half = 8M halfs)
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
            // Note: qkv layout if fused [M, 3*D] has ld=3*D between tokens, whereas split would have ld=D!
            // WAIT CHECK THAT!! If b.qkv is fused Row-Major [M, 3*D], token t's Q, K, V are interleaved every 3*D, NOT split [M,D] | [M,D] | [M,D]!!
            // Let's handle fused [M, 3*D] cleanly: ld_qkv = 3 * D! OR split! Let's compute exact stride:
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
        // Note: final encoded hidden states [M_out, D] live in d_enc_h!
        return true;
    }

    /** Project encoder hidden states `d_enc_h [M_xa, D]` into head-major Cross-KV cache for all 32 decoder layers. */
    bool prepare_cross_kv(int M_xa, const std::vector<float> *cross_log_m_or_null, int &out_cap, std::string &err) {
        const int D = arch.n_text_state;
        const int nh = arch.n_text_head;
        const int NL = arch.n_text_layer;
        if (!ensure_cross_pool(M_xa, out_cap, err)) return false;

        // Push active M_xa to GPU pointer BEFORE graph warmup / execution
        h_mxa_buf = int32_t(M_xa);
        CHECK_CUDA_ERR(cudaMemcpyAsync(d_mxa, &h_mxa_buf, sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);

        // Warm up CUDA Graph capture BEFORE clearing self_k/self_v if not yet captured for this cap
        const char *no_cg = std::getenv("CUCKOO_NO_CUDAGRAPH");
        bool use_cg = !(no_cg && std::strcmp(no_cg, "1") == 0);
        if (use_cg && cross.graph_exec == nullptr) {
            fill_f32_kernel<<<(out_cap + 255) / 256, 256, 0, stream>>>(cross.d_cross_bias, out_cap, 0.0f);
            if (!capture_decode_graph(out_cap, err)) return false;
        }

        // Zero self KV caches for fresh window decoding
        const size_t self_bytes = size_t(NL) * size_t(nh) * size_t(arch.n_text_ctx) * 64ULL * sizeof(half);
        CHECK_CUDA_ERR(cudaMemsetAsync(d_self_k, 0, self_bytes, stream), err);
        CHECK_CUDA_ERR(cudaMemsetAsync(d_self_v, 0, self_bytes, stream), err);

        // Set cross_bias [0..M_xa) + [-1e38f padding M_xa..out_cap)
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

        // Rotate d_enc_h once into d_enc_x (acting as xa_rot) before projecting 32 layers of ca_k/ca_v
        launch_rot64(d_enc_h, d_enc_x, M_xa, D, nullptr, false);
        half *d_ca_tmp = reinterpret_cast<half *>(d_enc_pool_a); // >= 1500 * 2 * D * 2B = 7.3 MiB (< 32 MiB)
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

    /** Single decode step `M = 1` over static device pointers (`d_tok`, `d_pos`) -> writes `d_m1_logits` and `*d_nxt`. */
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

        // Compute no_speech_prob from logits at <|startoftranscript|>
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
        const int limit = std::min(std::max(1, max_tok), arch.n_text_ctx - pos_base - 1);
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
            int32_t dummy_nxt = 0;
            if (!run_m1_step(chosen, pos_base + step, cap, dummy_nxt, err)) return false;
        }

        const bool ended_eot = (!res_out.gen_ids.empty() && res_out.gen_ids.back() == tokenizer.eot);
        res_out.tokens.assign(
            res_out.gen_ids.begin(),
            ended_eot ? (res_out.gen_ids.end() - 1) : res_out.gen_ids.end()
        );
        res_out.text = cuckoo_whisper::trim_ascii_ws(tokenizer.decode_tokens(res_out.tokens));
        res_out.compression_ratio = cuckoo_whisper::whisper_compression_ratio(res_out.text);
        res_out.avg_logprob = sum_logprobs / double(res_out.tokens.size() + 1);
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
        DecodeResult out;
        out.duration_s = double(wav.size()) / 16000.0;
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
};

// =================================================================================================
// Weight-free on-device verification of all custom CUDA kernels, cuBLAS paths, and CUDA Graph
// =================================================================================================

static void cpu_fwht64(float *v) {
    for (int len = 1; len < 64; len <<= 1) {
        for (int i = 0; i < 64; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 64; ++i) v[i] *= 0.125f;
}

static void cpu_fwht64_planar32(const float *src, float *dst, int M, int D) {
    for (int m = 0; m < M; ++m) {
        for (int g = 0; g < D / 64; ++g) {
            float tmp[64];
            std::memcpy(tmp, src + m * D + g * 64, 64 * sizeof(float));
            cpu_fwht64(tmp);
            for (int j = 0; j < 32; ++j) {
                dst[m * D + g * 64 + j] = tmp[j * 2];
                dst[m * D + g * 64 + 32 + j] = tmp[j * 2 + 1];
            }
        }
    }
}

__global__ void test_fwht64_roundtrip_kernel(const half *x_in, half *y_rot, half *y_rec, int n_groups) {
    const int g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (g >= n_groups) return;
    const int lane = threadIdx.x & 31;
    const half2 *in2 = reinterpret_cast<const half2 *>(x_in + int64_t(g) * 64);
    half2 *rec2 = reinterpret_cast<half2 *>(y_rec + int64_t(g) * 64);
    float a = __half2float(in2[lane].x);
    float b = __half2float(in2[lane].y);
    float lo, hi;
    fwht64_to_planar32_warp(a, b, lo, hi);
    y_rot[int64_t(g) * 64 + lane] = __float2half(lo);
    y_rot[int64_t(g) * 64 + 32 + lane] = __float2half(hi);
    float r_e, r_o;
    fwht64_to_planar32_warp(lo, hi, r_e, r_o);
    rec2[lane] = __floats2half2_rn(r_e, r_o);
}

static bool run_self_test_impl(int device_id, std::string &report) {
    cudaDeviceProp prop{};
    if (cudaSetDevice(device_id) != cudaSuccess || cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) {
        report = "CUDA device unavailable";
        return false;
    }

    static const float kLut16[16] = {
        -1.00000f, -0.76462f, -0.60124f, -0.46844f, -0.35224f, -0.24589f, -0.14543f, -0.04814f,
         0.04814f,  0.14543f,  0.24589f,  0.35224f,  0.46844f,  0.60124f,  0.76462f,  1.00000f
    };
    if (cudaMemcpyToSymbol(c_lut16, kLut16, sizeof(kLut16)) != cudaSuccess) {
        report = "cudaMemcpyToSymbol failed";
        return false;
    }

    cublasHandle_t cublas = nullptr;
    if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
        report = "cublasCreate failed";
        return false;
    }

    const int D = 1280;
    const int FFN = 5120;
    const int M = 17;

    // Host synthetic inputs
    std::vector<float> h_x_f(M * D), h_res_f(M * D), h_ln_w(D), h_ln_b(D);
    for (int i = 0; i < M * D; ++i) {
        h_x_f[size_t(i)] = 0.25f * std::sin(float(i + 1) * 0.13f);
        h_res_f[size_t(i)] = 0.18f * std::cos(float(i + 3) * 0.09f);
    }
    for (int c = 0; c < D; ++c) {
        h_ln_w[size_t(c)] = 1.0f + 0.2f * std::sin(float(c) * 0.07f);
        h_ln_b[size_t(c)] = 0.1f * std::cos(float(c) * 0.11f);
    }
    std::vector<half> h_x_h(M * D), h_res_h(M * D);
    for (int i = 0; i < M * D; ++i) {
        h_x_h[size_t(i)] = __float2half(h_x_f[size_t(i)]);
        h_res_h[size_t(i)] = __float2half(h_res_f[size_t(i)]);
    }

    half *d_x = nullptr, *d_res = nullptr, *d_y = nullptr, *d_z = nullptr;
    float *d_w = nullptr, *d_b = nullptr;
    cudaMalloc(&d_x, M * D * sizeof(half));
    cudaMalloc(&d_res, M * D * sizeof(half));
    cudaMalloc(&d_y, M * D * sizeof(half));
    cudaMalloc(&d_z, M * D * sizeof(half));
    cudaMalloc(&d_w, D * sizeof(float));
    cudaMalloc(&d_b, D * sizeof(float));

    // 1. FWHT64 Planar-32 + inverse roundtrip
    cudaMemcpy(d_x, h_x_h.data(), M * D * sizeof(half), cudaMemcpyHostToDevice);
    test_fwht64_roundtrip_kernel<<<((M * (D / 64)) + 7) / 8, 256>>>(d_x, d_y, d_z, M * (D / 64));
    std::vector<half> h_y(M * D), h_z(M * D);
    cudaMemcpy(h_y.data(), d_y, M * D * sizeof(half), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_z.data(), d_z, M * D * sizeof(half), cudaMemcpyDeviceToHost);
    std::vector<float> ref_rot(M * D);
    cpu_fwht64_planar32(h_x_f.data(), ref_rot.data(), M, D);
    float d_fwht = 0.0f, d_inv = 0.0f;
    for (int i = 0; i < M * D; ++i) {
        d_fwht = std::max(d_fwht, std::fabs(__half2float(h_y[size_t(i)]) - ref_rot[size_t(i)]));
        d_inv = std::max(d_inv, std::fabs(__half2float(h_z[size_t(i)]) - h_x_f[size_t(i)]));
    }

    // 2. Fused Add + LN + FWHT64
    cudaMemcpy(d_x, h_x_h.data(), M * D * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_res, h_res_h.data(), M * D * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, h_ln_w.data(), D * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_ln_b.data(), D * sizeof(float), cudaMemcpyHostToDevice);
    fused_add_ln_fwht64_kernel<true><<<M, 256>>>(d_x, d_res, d_w, d_b, d_y, D);
    cudaMemcpy(h_y.data(), d_y, M * D * sizeof(half), cudaMemcpyDeviceToHost);
    std::vector<float> ln_cpu(M * D), ln_rot_ref(M * D);
    for (int m = 0; m < M; ++m) {
        double mu = 0.0;
        for (int c = 0; c < D; ++c) mu += h_x_f[m * D + c] + h_res_f[m * D + c];
        mu /= D;
        double var = 0.0;
        for (int c = 0; c < D; ++c) { double v = h_x_f[m * D + c] + h_res_f[m * D + c] - mu; var += v * v; }
        double rstd = 1.0 / std::sqrt(var / D + 1e-5);
        for (int c = 0; c < D; ++c) {
            ln_cpu[m * D + c] = float((h_x_f[m * D + c] + h_res_f[m * D + c] - mu) * rstd) * h_ln_w[c] + h_ln_b[c];
        }
    }
    cpu_fwht64_planar32(ln_cpu.data(), ln_rot_ref.data(), M, D);
    float d_ln = 0.0f;
    for (int i = 0; i < M * D; ++i) d_ln = std::max(d_ln, std::fabs(__half2float(h_y[size_t(i)]) - ln_rot_ref[size_t(i)]));

    // 3. Q4_LUT16_G64 GEMV (fallback + LDG.E.128 u4vec, non-multiple R_t=67 tail guard) & cuBLAS GEMM vs CPU reference
    const int R_t = 67, K_t = FFN, ng_t = K_t / 64;
    std::vector<uint8_t> h_u4(size_t(R_t) * (K_t / 2));
    std::vector<half> h_sc4(size_t(R_t) * ng_t), h_xg(K_t);
    std::vector<float> h_b4(R_t), h_xf(K_t);
    for (size_t i = 0; i < h_u4.size(); ++i) h_u4[i] = uint8_t(((i * 73 + 19) & 0xF) | (((i * 41 + 7) & 0xF) << 4));
    for (size_t i = 0; i < h_sc4.size(); ++i) h_sc4[i] = __float2half(0.05f + 0.01f * float(i % 7));
    for (int r = 0; r < R_t; ++r) h_b4[r] = 0.03f * float(r - 32);
    for (int c = 0; c < K_t; ++c) { h_xf[c] = 0.2f * std::sin(float(c) * 0.17f); h_xg[c] = __float2half(h_xf[c]); }

    uint8_t *d_u4 = nullptr; half *d_sc4 = nullptr, *d_xg = nullptr, *d_yg = nullptr, *d_w4 = nullptr;
    float *d_b4 = nullptr, *d_yf = nullptr;
    cudaMalloc(&d_u4, h_u4.size());
    cudaMalloc(&d_sc4, h_sc4.size() * sizeof(half));
    cudaMalloc(&d_xg, K_t * sizeof(half));
    cudaMalloc(&d_yg, R_t * sizeof(half));
    cudaMalloc(&d_yf, R_t * sizeof(float));
    cudaMalloc(&d_b4, R_t * sizeof(float));
    cudaMalloc(&d_w4, R_t * K_t * sizeof(half));
    cudaMemcpy(d_u4, h_u4.data(), h_u4.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sc4, h_sc4.data(), h_sc4.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_xg, h_xg.data(), K_t * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b4, h_b4.data(), R_t * sizeof(float), cudaMemcpyHostToDevice);

    s63_planar32_gemv_kernel<float, true, 5120><<<(R_t + 7) / 8, 256>>>(d_xg, d_u4, d_sc4, d_b4, d_yf, R_t, K_t);
    u4_planar32_dequant_kernel<<<((R_t * ng_t) + 7) / 8, 256>>>(d_u4, d_sc4, d_w4, R_t * ng_t);
    const float a1 = 1.0f, b0 = 0.0f;
    cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, R_t, 1, K_t, &a1, d_w4, CUDA_R_16F, K_t, d_xg, CUDA_R_16F, K_t, &b0, d_yg, CUDA_R_16F, R_t, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    add_bias_f16_kernel<<<1, 256>>>(d_yg, d_b4, 1, R_t);

    std::vector<float> h_yf(R_t), h_yf_vec(R_t);
    std::vector<half> h_yg(R_t);
    cudaMemcpy(h_yf.data(), d_yf, R_t * sizeof(float), cudaMemcpyDeviceToHost);
    s63_planar32_gemv_u4vec_kernel<float, true><<<(R_t + 15) / 16, 128>>>(d_xg, d_u4, d_sc4, d_b4, d_yf, R_t, K_t);
    cudaMemcpy(h_yf_vec.data(), d_yf, R_t * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_yg.data(), d_yg, R_t * sizeof(half), cudaMemcpyDeviceToHost);
    float d_u4_gemv = 0.0f, d_u4_cublas = 0.0f;
    for (int r = 0; r < R_t; ++r) {
        double acc = h_b4[r];
        for (int g = 0; g < ng_t; ++g) {
            float sc = __half2float(h_sc4[r * ng_t + g]);
            for (int j = 0; j < 32; ++j) {
                uint8_t bv = h_u4[r * (K_t / 2) + g * 32 + j];
                acc += double(kLut16[bv & 0xF] * sc) * h_xf[g * 64 + j];
                acc += double(kLut16[bv >> 4] * sc) * h_xf[g * 64 + 32 + j];
            }
        }
        d_u4_gemv = std::max(d_u4_gemv, float(std::fabs(double(h_yf[r]) - acc)));
        d_u4_gemv = std::max(d_u4_gemv, float(std::fabs(double(h_yf_vec[r]) - acc)));
        d_u4_cublas = std::max(d_u4_cublas, float(std::fabs(double(__half2float(h_yg[r])) - acc)));
    }

    // 4. Q8_0_G64 GEMV (fallback + LDG.E.128 u4vec) + permute_i8_planar32_kernel parity
    std::vector<int8_t> h_i8(size_t(R_t) * K_t);
    for (size_t i = 0; i < h_i8.size(); ++i) h_i8[i] = int8_t((int(i * 37 + 11) % 253) - 126);
    int8_t *d_i8 = nullptr;
    cudaMalloc(&d_i8, h_i8.size());
    cudaMemcpy(d_i8, h_i8.data(), h_i8.size(), cudaMemcpyHostToDevice);
    permute_i8_planar32_kernel<<<((R_t * ng_t) + 7) / 8, 256>>>(d_i8, d_i8, R_t * ng_t);
    std::vector<float> h_x_unperm(K_t);
    for (int g = 0; g < ng_t; ++g) {
        for (int j = 0; j < 32; ++j) {
            h_x_unperm[g * 64 + j * 2] = h_xf[g * 64 + j];
            h_x_unperm[g * 64 + j * 2 + 1] = h_xf[g * 64 + 32 + j];
        }
    }
    s255_planar32_gemv_kernel<float, true, 5120><<<(R_t + 7) / 8, 256>>>(d_xg, d_i8, d_sc4, d_b4, d_yf, R_t, K_t);
    cudaMemcpy(h_yf.data(), d_yf, R_t * sizeof(float), cudaMemcpyDeviceToHost);
    s255_planar32_gemv_u4vec_kernel<float, true><<<(R_t + 15) / 16, 128>>>(d_xg, d_i8, d_sc4, d_b4, d_yf, R_t, K_t);
    cudaMemcpy(h_yf_vec.data(), d_yf, R_t * sizeof(float), cudaMemcpyDeviceToHost);
    float d_i8_gemv = 0.0f;
    for (int r = 0; r < R_t; ++r) {
        double acc = h_b4[r];
        for (int g = 0; g < ng_t; ++g) {
            float sc = __half2float(h_sc4[r * ng_t + g]) * (1.0f / 127.0f);
            for (int c = 0; c < 64; ++c) acc += double(h_i8[r * K_t + g * 64 + c]) * sc * h_x_unperm[g * 64 + c];
        }
        d_i8_gemv = std::max(d_i8_gemv, float(std::fabs(double(h_yf[r]) - acc)));
        d_i8_gemv = std::max(d_i8_gemv, float(std::fabs(double(h_yf_vec[r]) - acc)));
    }

    // 5. Self-Attn + Cross-Attn Split-KV (Pi_0 log_m + -1e38f pad) + FWHT64
    const int nh = 20, hd = 64, cap = 512, m_act = 300;
    std::vector<half> h_qkv(3 * D), h_sk(nh * 448 * hd), h_sv(nh * 448 * hd);
    for (int i = 0; i < 3 * D; ++i) h_qkv[size_t(i)] = __float2half(0.2f * std::sin(float(i + 5) * 0.13f));
    for (int i = 0; i < nh * 448 * hd; ++i) {
        h_sk[size_t(i)] = __float2half(0.2f * std::cos(float(i + 1) * 0.07f));
        h_sv[size_t(i)] = __float2half(0.2f * std::sin(float(i + 2) * 0.09f));
    }
    half *d_qkv = nullptr, *d_sk = nullptr, *d_sv = nullptr, *d_out_sa = nullptr;
    int32_t *d_pos_t = nullptr;
    cudaMalloc(&d_qkv, 3 * D * sizeof(half));
    cudaMalloc(&d_sk, h_sk.size() * sizeof(half));
    cudaMalloc(&d_sv, h_sv.size() * sizeof(half));
    cudaMalloc(&d_out_sa, D * sizeof(half));
    cudaMalloc(&d_pos_t, sizeof(int32_t));
    cudaMemcpy(d_qkv, h_qkv.data(), 3 * D * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sk, h_sk.data(), h_sk.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sv, h_sv.data(), h_sv.size() * sizeof(half), cudaMemcpyHostToDevice);
    int32_t pos_val = 17;
    cudaMemcpy(d_pos_t, &pos_val, sizeof(int32_t), cudaMemcpyHostToDevice);
    const float attn_sc = 1.0f / std::sqrt(float(hd));
    fused_m1_self_attn_fwht64_kernel<<<nh, 32>>>(d_qkv, d_sk, d_sv, d_pos_t, d_out_sa, attn_sc, D, 448);
    std::vector<half> h_sa(D);
    cudaMemcpy(h_sa.data(), d_out_sa, D * sizeof(half), cudaMemcpyDeviceToHost);
    const std::vector<half> h_sa_orig = h_sa;
    // CPU ref for self-attn head 0..19 -> FWHT64 Planar-32
    std::vector<float> sa_unrot(D), sa_rot_ref(D);
    for (int h = 0; h < nh; ++h) {
        std::vector<float> scs(pos_val + 1);
        float smax = -1e38f;
        for (int t = 0; t <= pos_val; ++t) {
            float s = 0.0f;
            for (int d = 0; d < hd; ++d) {
                float kv = (t == pos_val) ? __half2float(h_qkv[D + h * hd + d]) : __half2float(h_sk[(h * 448 + t) * hd + d]);
                s += __half2float(h_qkv[h * hd + d]) * kv;
            }
            s *= attn_sc;
            scs[size_t(t)] = s;
            smax = std::max(smax, s);
        }
        float lsum = 0.0f;
        for (float &v : scs) { v = std::exp(v - smax); lsum += v; }
        for (int d = 0; d < hd; ++d) {
            double acc = 0.0;
            for (int t = 0; t <= pos_val; ++t) {
                float vv = (t == pos_val) ? __half2float(h_qkv[2 * D + h * hd + d]) : __half2float(h_sv[(h * 448 + t) * hd + d]);
                acc += double(scs[size_t(t)] / lsum) * double(vv);
            }
            sa_unrot[size_t(h * hd + d)] = float(acc);
        }
    }
    cpu_fwht64_planar32(sa_unrot.data(), sa_rot_ref.data(), 1, D);
    float d_sa = 0.0f;
    for (int i = 0; i < D; ++i) d_sa = std::max(d_sa, std::fabs(__half2float(h_sa[size_t(i)]) - sa_rot_ref[size_t(i)]));

    // 6. Cross-Attention Split-KV parity with Pi_0 multiplicity bias & -1e38f tail
    std::vector<half> h_ck(nh * cap * hd), h_cv(nh * cap * hd);
    std::vector<float> h_cb(cap, 0.0f);
    for (size_t i = 0; i < h_ck.size(); ++i) {
        h_ck[i] = __float2half(0.2f * std::sin(float(i + 3) * 0.05f));
        h_cv[i] = __float2half(0.2f * std::cos(float(i + 7) * 0.04f));
    }
    for (int t = 250; t < m_act; ++t) h_cb[size_t(t)] = 1.6f;
    for (int t = m_act; t < cap; ++t) h_cb[size_t(t)] = -1e38f;
    half *d_ck = nullptr, *d_cv = nullptr;
    float *d_cb = nullptr, *d_po = nullptr, *d_pm = nullptr, *d_pl = nullptr;
    int32_t *d_mxa_t = nullptr;
    int32_t mxa_t = m_act;
    cudaMalloc(&d_ck, h_ck.size() * sizeof(half));
    cudaMalloc(&d_cv, h_cv.size() * sizeof(half));
    cudaMalloc(&d_cb, cap * sizeof(float));
    cudaMalloc(&d_po, nh * kCrossNSplits * hd * sizeof(float));
    cudaMalloc(&d_pm, nh * kCrossNSplits * sizeof(float));
    cudaMalloc(&d_pl, nh * kCrossNSplits * sizeof(float));
    cudaMalloc(&d_mxa_t, sizeof(int32_t));
    cudaMemcpy(d_ck, h_ck.data(), h_ck.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cv, h_cv.data(), h_cv.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cb, h_cb.data(), cap * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_mxa_t, &mxa_t, sizeof(int32_t), cudaMemcpyHostToDevice);
    m1_cross_attn_split_kernel<<<dim3(nh, kCrossNSplits), 32>>>(d_qkv, d_ck, d_cv, d_cb, d_po, d_pm, d_pl, attn_sc, d_mxa_t, cap);
    m1_cross_attn_reduce_fwht64_kernel<<<nh, 32>>>(d_po, d_pm, d_pl, d_out_sa);
    cudaMemcpy(h_sa.data(), d_out_sa, D * sizeof(half), cudaMemcpyDeviceToHost);

    std::vector<float> ca_unrot(D), ca_rot_ref(D);
    for (int h = 0; h < nh; ++h) {
        std::vector<float> scs(m_act);
        float smax = -1e38f;
        for (int t = 0; t < m_act; ++t) {
            float s = 0.0f;
            for (int d = 0; d < hd; ++d) s += __half2float(h_qkv[h * hd + d]) * __half2float(h_ck[(h * cap + t) * hd + d]);
            s = s * attn_sc + h_cb[size_t(t)];
            scs[size_t(t)] = s;
            smax = std::max(smax, s);
        }
        float lsum = 0.0f;
        for (float &v : scs) { v = std::exp(v - smax); lsum += v; }
        for (int d = 0; d < hd; ++d) {
            double acc = 0.0;
            for (int t = 0; t < m_act; ++t) acc += double(scs[size_t(t)] / lsum) * double(__half2float(h_cv[(h * cap + t) * hd + d]));
            ca_unrot[size_t(h * hd + d)] = float(acc);
        }
    }
    cpu_fwht64_planar32(ca_unrot.data(), ca_rot_ref.data(), 1, D);
    float d_ca = 0.0f;
    for (int i = 0; i < D; ++i) d_ca = std::max(d_ca, std::fabs(__half2float(h_sa[size_t(i)]) - ca_rot_ref[size_t(i)]));

    // 7. Embed U4 + inverse FWHT64 + dec_pos parity check
    const int n_emb = 32, g_d = D / 64;
    std::vector<uint8_t> h_e_u4(size_t(n_emb) * (D / 2));
    std::vector<half> h_e_sc(size_t(n_emb) * g_d), h_e_pos(size_t(n_emb) * D);
    for (size_t i = 0; i < h_e_u4.size(); ++i) h_e_u4[i] = uint8_t(((i * 29 + 5) & 0xF) | (((i * 53 + 11) & 0xF) << 4));
    for (size_t i = 0; i < h_e_sc.size(); ++i) h_e_sc[i] = __float2half(0.06f + 0.01f * float(i % 5));
    for (size_t i = 0; i < h_e_pos.size(); ++i) h_e_pos[i] = __float2half(0.1f * std::sin(float(i) * 0.03f));
    uint8_t *d_eu4 = nullptr; half *d_esc = nullptr, *d_epos = nullptr, *d_eout = nullptr;
    int32_t *d_etok = nullptr, *d_epos_i = nullptr;
    cudaMalloc(&d_eu4, h_e_u4.size());
    cudaMalloc(&d_esc, h_e_sc.size() * sizeof(half));
    cudaMalloc(&d_epos, h_e_pos.size() * sizeof(half));
    cudaMalloc(&d_eout, D * sizeof(half));
    cudaMalloc(&d_etok, sizeof(int32_t));
    cudaMalloc(&d_epos_i, sizeof(int32_t));
    cudaMemcpy(d_eu4, h_e_u4.data(), h_e_u4.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_esc, h_e_sc.data(), h_e_sc.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_epos, h_e_pos.data(), h_e_pos.size() * sizeof(half), cudaMemcpyHostToDevice);
    int32_t tid_e = 17, pid_e = 9;
    cudaMemcpy(d_etok, &tid_e, sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_epos_i, &pid_e, sizeof(int32_t), cudaMemcpyHostToDevice);
    embed_u4_add_pos_kernel<<<1, 320>>>(d_etok, d_epos_i, d_eu4, d_esc, d_epos, d_eout, D, n_emb, n_emb);
    std::vector<half> h_eout(D);
    cudaMemcpy(h_eout.data(), d_eout, D * sizeof(half), cudaMemcpyDeviceToHost);
    float d_emb = 0.0f;
    for (int g = 0; g < g_d; ++g) {
        float sc = __half2float(h_e_sc[tid_e * g_d + g]);
        float tmp[64];
        for (int j = 0; j < 32; ++j) {
            uint8_t bv = h_e_u4[tid_e * (D / 2) + g * 32 + j];
            tmp[j * 2] = kLut16[bv & 0xF] * sc;
            tmp[j * 2 + 1] = kLut16[bv >> 4] * sc;
        }
        cpu_fwht64(tmp);
        for (int c = 0; c < 64; ++c) {
            float ref_v = tmp[c] + __half2float(h_e_pos[pid_e * D + g * 64 + c]);
            d_emb = std::max(d_emb, std::fabs(__half2float(h_eout[g * 64 + c]) - ref_v));
        }
    }

    // 8. GPU Hann-400 STFT + Log10 reduction check against CPU scalar DFT
    const int n_wav_t = 640; // 4 frames
    const int n_fr_t = 4;
    std::vector<float> h_wav(n_wav_t), h_hann_t(400), h_cos_t(201 * 400), h_sin_t(201 * 400), h_mflt(128 * 201, 0.0f);
    for (int i = 0; i < n_wav_t; ++i) h_wav[i] = 0.4f * std::sin(float(i) * 0.19f);
    for (int m = 0; m < 128; ++m) h_mflt[m * 201 + (m % 200) + 1] = 1.0f;
    constexpr double kTP = 6.28318530717958647692;
    for (int n = 0; n < 400; ++n) h_hann_t[n] = float(0.5 * (1.0 - std::cos(kTP * n / 400.0)));
    for (int k = 0; k <= 200; ++k) {
        for (int n = 0; n < 400; ++n) {
            double ang = -kTP * double(k * n) / 400.0;
            h_cos_t[k * 400 + n] = float(std::cos(ang));
            h_sin_t[k * 400 + n] = float(std::sin(ang));
        }
    }
    float *d_wt = nullptr, *d_ht = nullptr, *d_ct = nullptr, *d_st = nullptr, *d_mgt = nullptr, *d_mflt_g = nullptr, *d_ml32 = nullptr;
    int *d_mbits = nullptr; half *d_ml16 = nullptr;
    cudaMalloc(&d_wt, n_wav_t * sizeof(float));
    cudaMalloc(&d_ht, 400 * sizeof(float));
    cudaMalloc(&d_ct, h_cos_t.size() * sizeof(float));
    cudaMalloc(&d_st, h_sin_t.size() * sizeof(float));
    cudaMalloc(&d_mgt, n_fr_t * 201 * sizeof(float));
    cudaMalloc(&d_mflt_g, h_mflt.size() * sizeof(float));
    cudaMalloc(&d_ml32, n_fr_t * 128 * sizeof(float));
    cudaMalloc(&d_mbits, sizeof(int));
    cudaMalloc(&d_ml16, n_fr_t * 128 * sizeof(half));
    cudaMemcpy(d_wt, h_wav.data(), n_wav_t * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ht, h_hann_t.data(), 400 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ct, h_cos_t.data(), h_cos_t.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_st, h_sin_t.data(), h_sin_t.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_mflt_g, h_mflt.data(), h_mflt.size() * sizeof(float), cudaMemcpyHostToDevice);
    stft_power_400_kernel<<<n_fr_t, 256>>>(d_wt, n_wav_t, d_ht, d_ct, d_st, d_mgt, n_fr_t);
    cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, 128, n_fr_t, 201, &a1, d_mflt_g, 201, d_mgt, 201, &b0, d_ml32, 128);
    init_i32_kernel<<<1, 1>>>(d_mbits, INT32_MIN);
    log10_reduce_max_kernel<<<4, 256>>>(d_ml32, n_fr_t * 128, d_mbits);
    mel_norm_to_f16_kernel<<<4, 256>>>(d_ml32, d_mbits, d_ml16, n_fr_t * 128, n_fr_t * 128);
    std::vector<half> h_ml16(n_fr_t * 128);
    cudaMemcpy(h_ml16.data(), d_ml16, h_ml16.size() * sizeof(half), cudaMemcpyDeviceToHost);
    // CPU reference log-mel
    std::vector<float> ref_mel(n_fr_t * 128);
    float ref_gmax = -FLT_MAX;
    for (int t = 0; t < n_fr_t; ++t) {
        float mags_c[201];
        for (int k = 0; k <= 200; ++k) {
            float re = 0.0f, im = 0.0f;
            for (int n = 0; n < 400; ++n) {
                int pidx = t * 160 + n;
                int widx = (pidx < 200) ? std::min(n_wav_t - 1, 200 - pidx)
                           : ((pidx < 200 + n_wav_t) ? (pidx - 200)
                           : std::max(0, n_wav_t - 2 - (pidx - 200 - n_wav_t)));
                float xw = h_wav[widx] * h_hann_t[n];
                re += xw * h_cos_t[k * 400 + n];
                im += xw * h_sin_t[k * 400 + n];
            }
            mags_c[k] = re * re + im * im;
        }
        for (int m = 0; m < 128; ++m) {
            float v = std::log10(std::max(mags_c[(m % 200) + 1], 1e-10f));
            ref_mel[t * 128 + m] = v;
            ref_gmax = std::max(ref_gmax, v);
        }
    }
    float d_mel = 0.0f;
    for (int i = 0; i < n_fr_t * 128; ++i) {
        float rv = (std::max(ref_mel[i], ref_gmax - 8.0f) + 4.0f) * 0.25f;
        d_mel = std::max(d_mel, std::fabs(__half2float(h_ml16[i]) - rv));
    }

    // 9. Argmax (NaN immunity + smallest-index tie-break) + ThreadLocal CUDA Graph capture check
    std::vector<float> h_logits(51866, -1.0f);
    h_logits[123] = std::numeric_limits<float>::quiet_NaN();
    h_logits[42123] = 9.75f;
    h_logits[50000] = 9.75f;
    float *d_log_t = nullptr; int32_t *d_arg_t = nullptr;
    cudaMalloc(&d_log_t, h_logits.size() * sizeof(float));
    cudaMalloc(&d_arg_t, sizeof(int32_t));
    cudaMemcpy(d_log_t, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);
    cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
    cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
    argmax_f32_kernel<<<1, 512, 0, st>>>(d_log_t, d_arg_t, 51866);
    cudaStreamEndCapture(st, &g);
    cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0);
    cudaGraphLaunch(ge, st);
    cudaStreamSynchronize(st);
    int32_t got_arg = -1;
    cudaMemcpy(&got_arg, d_arg_t, sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaGraphExecDestroy(ge); cudaGraphDestroy(g); cudaStreamDestroy(st);

    // 10. I8 dequant + cuBLAS GEMM, Fused Bias+GELU+FWHT64, LayerNorm_f16, and Embed_I8 (+ OOB guard)
    i8_planar32_dequant_kernel<<<((R_t * ng_t) + 7) / 8, 256>>>(d_i8, d_sc4, d_w4, R_t * ng_t);
    cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, R_t, 1, K_t, &a1, d_w4, CUDA_R_16F, K_t, d_xg, CUDA_R_16F, K_t, &b0, d_yg, CUDA_R_16F, R_t, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    add_bias_f16_kernel<<<1, 256>>>(d_yg, d_b4, 1, R_t);
    cudaMemcpy(h_yg.data(), d_yg, R_t * sizeof(half), cudaMemcpyDeviceToHost);
    float d_i8_cublas = 0.0f;
    for (int r = 0; r < R_t; ++r) {
        double acc = h_b4[r];
        for (int g_i = 0; g_i < ng_t; ++g_i) {
            float sc = __half2float(h_sc4[r * ng_t + g_i]) * (1.0f / 127.0f);
            for (int c = 0; c < 64; ++c) acc += double(h_i8[r * K_t + g_i * 64 + c]) * sc * h_x_unperm[g_i * 64 + c];
        }
        d_i8_cublas = std::max(d_i8_cublas, float(std::fabs(double(__half2float(h_yg[r])) - acc)));
    }

    // Fused Bias + exact ERF GELU + Planar-32 FWHT64
    const int M_gelu = 2;
    std::vector<half> h_gx(M_gelu * D), h_gy(M_gelu * D);
    std::vector<float> h_gb(D), h_g_unrot(M_gelu * D), h_g_ref(M_gelu * D);
    for (int i = 0; i < M_gelu * D; ++i) h_gx[size_t(i)] = __float2half(0.6f * std::sin(float(i + 1) * 0.11f));
    for (int d = 0; d < D; ++d) h_gb[size_t(d)] = 0.15f * std::cos(float(d + 3) * 0.07f);
    half *d_gx = nullptr, *d_gy = nullptr; float *d_gb = nullptr;
    cudaMalloc(&d_gx, M_gelu * D * sizeof(half));
    cudaMalloc(&d_gy, M_gelu * D * sizeof(half));
    cudaMalloc(&d_gb, D * sizeof(float));
    cudaMemcpy(d_gx, h_gx.data(), M_gelu * D * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_gb, h_gb.data(), D * sizeof(float), cudaMemcpyHostToDevice);
    fused_bias_gelu_fwht64_kernel<true, true><<<((M_gelu * (D / 64)) + 7) / 8, 256>>>(d_gx, d_gb, d_gy, M_gelu, D);
    cudaMemcpy(h_gy.data(), d_gy, M_gelu * D * sizeof(half), cudaMemcpyDeviceToHost);
    for (int m = 0; m < M_gelu; ++m) {
        for (int d = 0; d < D; ++d) {
            double v = double(__half2float(h_gx[size_t(m * D + d)])) + double(h_gb[size_t(d)]);
            h_g_unrot[size_t(m * D + d)] = float(0.5 * v * (1.0 + std::erf(v * 0.7071067811865475244)));
        }
    }
    cpu_fwht64_planar32(h_g_unrot.data(), h_g_ref.data(), M_gelu, D);
    float d_gelu = 0.0f;
    for (int i = 0; i < M_gelu * D; ++i) d_gelu = std::max(d_gelu, std::fabs(__half2float(h_gy[size_t(i)]) - h_g_ref[size_t(i)]));

    // Final LayerNorm (residual add -> FP16)
    layernorm_f16_kernel<true><<<M_gelu, 256>>>(d_gx, d_gy, d_w, d_b, d_gy, D);
    std::vector<half> h_lnp_out(M_gelu * D);
    cudaMemcpy(h_lnp_out.data(), d_gy, M_gelu * D * sizeof(half), cudaMemcpyDeviceToHost);
    std::vector<float> h_w_ln(D), h_b_ln(D);
    cudaMemcpy(h_w_ln.data(), d_w, D * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_b_ln.data(), d_b, D * sizeof(float), cudaMemcpyDeviceToHost);
    float d_ln_post = 0.0f;
    for (int m = 0; m < M_gelu; ++m) {
        std::vector<double> xr(D);
        double mean = 0.0;
        for (int d = 0; d < D; ++d) {
            xr[size_t(d)] = double(__half2float(h_gx[size_t(m * D + d)])) + double(__half2float(h_gy[size_t(m * D + d)]));
            mean += xr[size_t(d)];
        }
        mean /= double(D);
        double var = 0.0;
        for (int d = 0; d < D; ++d) { double df = xr[size_t(d)] - mean; var += df * df; }
        double rstd = 1.0 / std::sqrt(var / double(D) + 1e-5);
        for (int d = 0; d < D; ++d) {
            double ref_v = (xr[size_t(d)] - mean) * rstd * double(h_w_ln[size_t(d)]) + double(h_b_ln[size_t(d)]);
            d_ln_post = std::max(d_ln_post, float(std::fabs(double(__half2float(h_lnp_out[size_t(m * D + d)])) - ref_v)));
        }
    }

    // Embed I8 + OOB safety check
    std::vector<int8_t> h_e_i8(size_t(n_emb) * D);
    for (size_t i = 0; i < h_e_i8.size(); ++i) h_e_i8[i] = int8_t((int(i * 41 + 7) % 253) - 126);
    int8_t *d_ei8 = nullptr;
    cudaMalloc(&d_ei8, h_e_i8.size());
    cudaMemcpy(d_ei8, h_e_i8.data(), h_e_i8.size(), cudaMemcpyHostToDevice);
    embed_i8_add_pos_kernel<<<1, 320>>>(d_etok, d_epos_i, d_ei8, d_esc, d_epos, d_eout, D, n_emb, n_emb);
    std::vector<half> h_eout_i8(D);
    cudaMemcpy(h_eout_i8.data(), d_eout, D * sizeof(half), cudaMemcpyDeviceToHost);
    float d_emb_i8 = 0.0f;
    for (int g_i = 0; g_i < g_d; ++g_i) {
        float sc = __half2float(h_e_sc[tid_e * g_d + g_i]) * (1.0f / 127.0f);
        float tmp[64];
        for (int j = 0; j < 32; ++j) {
            tmp[j * 2] = float(h_e_i8[tid_e * D + g_i * 64 + j]) * sc;
            tmp[j * 2 + 1] = float(h_e_i8[tid_e * D + g_i * 64 + 32 + j]) * sc;
        }
        cpu_fwht64(tmp);
        for (int c = 0; c < 64; ++c) {
            float ref_v = tmp[c] + __half2float(h_e_pos[pid_e * D + g_i * 64 + c]);
            d_emb_i8 = std::max(d_emb_i8, std::fabs(__half2float(h_eout_i8[g_i * 64 + c]) - ref_v));
        }
    }
    int32_t bad_tid = n_emb;
    cudaMemcpy(d_etok, &bad_tid, sizeof(int32_t), cudaMemcpyHostToDevice);
    embed_u4_add_pos_kernel<<<1, 320>>>(d_etok, d_epos_i, d_eu4, d_esc, d_epos, d_eout, D, n_emb, n_emb);
    embed_i8_add_pos_kernel<<<1, 320>>>(d_etok, d_epos_i, d_ei8, d_esc, d_epos, d_eout, D, n_emb, n_emb);
    bool oob_emb_ok = (cudaDeviceSynchronize() == cudaSuccess);

    // 11. All 20-head Encoder Self-Attention (cublasGemmStridedBatchedEx + enc_softmax_bias_f32_to_f16_kernel with Pi_0 bias)
    const int M_enc = 48;
    std::vector<half> h_eqkv(size_t(M_enc) * 3 * D), h_eact(size_t(M_enc) * D);
    std::vector<float> h_etb(M_enc, 0.0f);
    for (size_t i = 0; i < h_eqkv.size(); ++i) h_eqkv[i] = __float2half(0.18f * std::sin(float(i + 1) * 0.071f));
    for (int t = 32; t < M_enc; ++t) h_etb[size_t(t)] = std::log(float(4 + (t % 7)));
    half *d_eqkv = nullptr, *d_ep = nullptr, *d_eact = nullptr; float *d_es = nullptr, *d_etb = nullptr;
    cudaMalloc(&d_eqkv, h_eqkv.size() * sizeof(half));
    cudaMalloc(&d_es, size_t(nh) * M_enc * M_enc * sizeof(float));
    cudaMalloc(&d_ep, size_t(nh) * M_enc * M_enc * sizeof(half));
    cudaMalloc(&d_eact, h_eact.size() * sizeof(half));
    cudaMalloc(&d_etb, M_enc * sizeof(float));
    cudaMemcpy(d_eqkv, h_eqkv.data(), h_eqkv.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_etb, h_etb.data(), M_enc * sizeof(float), cudaMemcpyHostToDevice);
    cublasGemmStridedBatchedEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        M_enc, M_enc, hd, &attn_sc,
        d_eqkv + D, CUDA_R_16F, 3 * D, hd,
        d_eqkv, CUDA_R_16F, 3 * D, hd,
        &b0, d_es, CUDA_R_32F, M_enc, int64_t(M_enc) * M_enc,
        nh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    enc_softmax_bias_f32_to_f16_kernel<<<nh * M_enc, 256>>>(d_es, d_etb, d_ep, M_enc, nh);
    cublasGemmStridedBatchedEx(
        cublas, CUBLAS_OP_N, CUBLAS_OP_N,
        hd, M_enc, M_enc, &a1,
        d_eqkv + 2 * D, CUDA_R_16F, 3 * D, hd,
        d_ep, CUDA_R_16F, M_enc, int64_t(M_enc) * M_enc,
        &b0, d_eact, CUDA_R_16F, D, hd,
        nh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    cudaMemcpy(h_eact.data(), d_eact, h_eact.size() * sizeof(half), cudaMemcpyDeviceToHost);
    float d_enc_mha = 0.0f;
    for (int h = 0; h < nh; ++h) {
        for (int qi = 0; qi < M_enc; ++qi) {
            std::vector<double> scs(M_enc);
            double smax = -1e38;
            for (int ki = 0; ki < M_enc; ++ki) {
                double s = 0.0;
                for (int d = 0; d < hd; ++d) {
                    s += double(__half2float(h_eqkv[(qi * 3 * D) + h * hd + d])) *
                         double(__half2float(h_eqkv[(qi * 0 + ki * 3 * D) + D + h * hd + d]));
                }
                s = s * double(attn_sc) + double(h_etb[size_t(ki)]);
                scs[size_t(ki)] = s;
                if (s > smax) smax = s;
            }
            double lsum = 0.0;
            for (double &v : scs) { v = std::exp(v - smax); lsum += v; }
            for (int d = 0; d < hd; ++d) {
                double acc = 0.0;
                for (int ki = 0; ki < M_enc; ++ki) {
                    acc += (scs[size_t(ki)] / lsum) * double(__half2float(h_eqkv[(ki * 3 * D) + 2 * D + h * hd + d]));
                }
                d_enc_mha = std::max(d_enc_mha, float(std::fabs(double(__half2float(h_eact[size_t(qi * D + h * hd + d)])) - acc)));
            }
        }
    }

    // 12. Decoder Self-Attention Causal Isolation (0 future leakage across all 20 heads) + pos=447 & OOB pos=448 guard
    for (int h = 0; h < nh; ++h) {
        for (int t = pos_val + 1; t < 448; ++t) {
            for (int d = 0; d < hd; ++d) {
                h_sk[(h * 448 + t) * hd + d] = __float2half(40.0f);
                h_sv[(h * 448 + t) * hd + d] = __float2half(-40.0f);
            }
        }
    }
    cudaMemcpy(d_sk, h_sk.data(), h_sk.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sv, h_sv.data(), h_sv.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pos_t, &pos_val, sizeof(int32_t), cudaMemcpyHostToDevice);
    fused_m1_self_attn_fwht64_kernel<<<nh, 32>>>(d_qkv, d_sk, d_sv, d_pos_t, d_out_sa, attn_sc, D, 448);
    std::vector<half> h_sa_causal(D);
    cudaMemcpy(h_sa_causal.data(), d_out_sa, D * sizeof(half), cudaMemcpyDeviceToHost);
    float d_causal_leak = 0.0f;
    for (int i = 0; i < D; ++i) d_causal_leak = std::max(d_causal_leak, std::fabs(__half2float(h_sa_causal[size_t(i)]) - __half2float(h_sa_orig[size_t(i)])));
    int32_t pos_last = 447, pos_oob = 448;
    cudaMemcpy(d_pos_t, &pos_last, sizeof(int32_t), cudaMemcpyHostToDevice);
    fused_m1_self_attn_fwht64_kernel<<<nh, 32>>>(d_qkv, d_sk, d_sv, d_pos_t, d_out_sa, attn_sc, D, 448);
    std::vector<half> h_sa_last(D);
    cudaMemcpy(h_sa_last.data(), d_out_sa, D * sizeof(half), cudaMemcpyDeviceToHost);
    bool sa_bound_ok = (cudaDeviceSynchronize() == cudaSuccess);
    for (int i = 0; i < D; ++i) if (!std::isfinite(__half2float(h_sa_last[size_t(i)]))) sa_bound_ok = false;
    cudaMemcpy(d_pos_t, &pos_oob, sizeof(int32_t), cudaMemcpyHostToDevice);
    fused_m1_self_attn_fwht64_kernel<<<nh, 32>>>(d_qkv, d_sk, d_sv, d_pos_t, d_out_sa, attn_sc, D, 448);
    sa_bound_ok = sa_bound_ok && (cudaDeviceSynchronize() == cudaSuccess);

    // 13. Cross-KV pack_head_major_f16_kernel + fill_f32_kernel + Cross-Attn M_xa=1 (31/32 empty splits) + M_xa>cap clamp
    const int M_pk = 12;
    std::vector<half> h_pk_src(size_t(M_pk) * 2 * D), h_pk_k(size_t(nh) * cap * hd, __float2half(0.0f));
    for (size_t i = 0; i < h_pk_src.size(); ++i) h_pk_src[i] = __float2half(0.1f * float(int((i * 19) % 37) - 18));
    half *d_pk_src = nullptr;
    cudaMalloc(&d_pk_src, h_pk_src.size() * sizeof(half));
    cudaMemcpy(d_pk_src, h_pk_src.data(), h_pk_src.size() * sizeof(half), cudaMemcpyHostToDevice);
    pack_head_major_f16_kernel<<<(M_pk * D + 255) / 256, 256>>>(d_pk_src, 2 * D, d_ck, M_pk, cap, nh);
    cudaMemcpy(h_pk_k.data(), d_ck, h_pk_k.size() * sizeof(half), cudaMemcpyDeviceToHost);
    float d_pack = 0.0f;
    for (int h = 0; h < nh; ++h) {
        for (int t = 0; t < M_pk; ++t) {
            for (int d = 0; d < hd; ++d) {
                float got = __half2float(h_pk_k[(h * cap + t) * hd + d]);
                float ref = __half2float(h_pk_src[t * 2 * D + h * hd + d]);
                d_pack = std::isfinite(got) ? std::max(d_pack, std::fabs(got - ref)) : 1e9f;
            }
        }
    }
    fill_f32_kernel<<<(cap + 255) / 256, 256>>>(d_cb, cap, 0.0f);
    int32_t m_one = 1, m_oob = cap + 100;
    cudaMemcpy(d_mxa_t, &m_one, sizeof(int32_t), cudaMemcpyHostToDevice);
    m1_cross_attn_split_kernel<<<dim3(nh, kCrossNSplits), 32>>>(d_qkv, d_ck, d_cv, d_cb, d_po, d_pm, d_pl, attn_sc, d_mxa_t, cap);
    m1_cross_attn_reduce_fwht64_kernel<<<nh, 32>>>(d_po, d_pm, d_pl, d_out_sa);
    cudaMemcpy(h_sa.data(), d_out_sa, D * sizeof(half), cudaMemcpyDeviceToHost);
    std::vector<float> ca1_unrot(D), ca1_ref(D);
    for (int h = 0; h < nh; ++h) {
        for (int d = 0; d < hd; ++d) ca1_unrot[size_t(h * hd + d)] = __half2float(h_cv[(h * cap + 0) * hd + d]);
    }
    cpu_fwht64_planar32(ca1_unrot.data(), ca1_ref.data(), 1, D);
    float d_ca_m1 = 0.0f;
    for (int i = 0; i < D; ++i) {
        float gv = __half2float(h_sa[size_t(i)]);
        d_ca_m1 = std::isfinite(gv) ? std::max(d_ca_m1, std::fabs(gv - ca1_ref[size_t(i)])) : 1e9f;
    }
    cudaMemcpy(d_mxa_t, &m_oob, sizeof(int32_t), cudaMemcpyHostToDevice);
    m1_cross_attn_split_kernel<<<dim3(nh, kCrossNSplits), 32>>>(d_qkv, d_ck, d_cv, d_cb, d_po, d_pm, d_pl, attn_sc, d_mxa_t, cap);
    m1_cross_attn_reduce_fwht64_kernel<<<nh, 32>>>(d_po, d_pm, d_pl, d_out_sa);
    bool ca_oob_ok = (cudaDeviceSynchronize() == cudaSuccess);

    // 14. Acoustic Stem (transpose_conv_k3 + im2col_conv1d_k3 + conv_bias_gelu_pos) + pi0_fill_tail_kernel
    const int T_ci = 16, C_ci = 16, C_co = 32, T_co = 8;
    std::vector<half> h_cx(T_ci * C_ci), h_cw_hf(C_co * C_ci * 3), h_cpos(T_co * C_co), h_cout(T_co * C_co);
    std::vector<float> h_cbias(C_co);
    for (size_t i = 0; i < h_cx.size(); ++i) h_cx[i] = __float2half(0.3f * std::sin(float(i + 1) * 0.13f));
    for (size_t i = 0; i < h_cw_hf.size(); ++i) h_cw_hf[i] = __float2half(0.2f * std::cos(float(i + 2) * 0.09f));
    for (size_t i = 0; i < h_cpos.size(); ++i) h_cpos[i] = __float2half(0.1f * std::sin(float(i + 3) * 0.05f));
    for (int c = 0; c < C_co; ++c) h_cbias[size_t(c)] = 0.05f * float((c % 7) - 3);
    half *d_cx = nullptr, *d_cw_hf = nullptr, *d_cw_tr = nullptr, *d_ccol = nullptr, *d_cout = nullptr, *d_cpos = nullptr;
    float *d_cbias = nullptr;
    cudaMalloc(&d_cx, h_cx.size() * sizeof(half));
    cudaMalloc(&d_cw_hf, h_cw_hf.size() * sizeof(half));
    cudaMalloc(&d_cw_tr, h_cw_hf.size() * sizeof(half));
    cudaMalloc(&d_ccol, size_t(T_co) * 3 * C_ci * sizeof(half));
    cudaMalloc(&d_cout, h_cout.size() * sizeof(half));
    cudaMalloc(&d_cpos, h_cpos.size() * sizeof(half));
    cudaMalloc(&d_cbias, C_co * sizeof(float));
    cudaMemcpy(d_cx, h_cx.data(), h_cx.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cw_hf, h_cw_hf.data(), h_cw_hf.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cpos, h_cpos.data(), h_cpos.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cbias, h_cbias.data(), C_co * sizeof(float), cudaMemcpyHostToDevice);
    transpose_conv_k3_kernel<<<(int(h_cw_hf.size()) + 255) / 256, 256>>>(d_cw_hf, d_cw_tr, C_co, C_ci);
    im2col_conv1d_k3_kernel<<<(T_co * 3 * C_ci + 255) / 256, 256>>>(d_cx, d_ccol, T_ci, C_ci, 2, T_co);
    cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, C_co, T_co, 3 * C_ci, &a1, d_cw_tr, CUDA_R_16F, 3 * C_ci, d_ccol, CUDA_R_16F, 3 * C_ci, &b0, d_cout, CUDA_R_16F, C_co, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    conv_bias_gelu_pos_f16_kernel<true><<<(T_co * C_co + 255) / 256, 256>>>(d_cout, d_cbias, d_cpos, T_co, C_co);
    cudaMemcpy(h_cout.data(), d_cout, h_cout.size() * sizeof(half), cudaMemcpyDeviceToHost);
    float d_conv = 0.0f;
    for (int t = 0; t < T_co; ++t) {
        for (int co = 0; co < C_co; ++co) {
            double acc = h_cbias[size_t(co)];
            for (int k = 0; k < 3; ++k) {
                int ti = t * 2 + (k - 1);
                if (ti < 0 || ti >= T_ci) continue;
                for (int ci = 0; ci < C_ci; ++ci) {
                    acc += double(__half2float(h_cx[ti * C_ci + ci])) *
                           double(__half2float(h_cw_hf[(co * C_ci + ci) * 3 + k]));
                }
            }
            double v = 0.5 * acc * (1.0 + std::erf(acc * 0.7071067811865475244)) + double(__half2float(h_cpos[t * C_co + co]));
            d_conv = std::max(d_conv, float(std::fabs(double(__half2float(h_cout[t * C_co + co])) - v)));
        }
    }

    const int n_tail_t = 16;
    std::vector<int32_t> h_tpos(n_tail_t);
    for (int j = 0; j < n_tail_t; ++j) h_tpos[size_t(j)] = (j * 2 + 1) % n_emb;
    int32_t *d_tpos = nullptr; half *d_ptail = nullptr;
    cudaMalloc(&d_tpos, n_tail_t * sizeof(int32_t));
    cudaMalloc(&d_ptail, size_t(n_tail_t) * D * sizeof(half));
    cudaMemcpy(d_tpos, h_tpos.data(), n_tail_t * sizeof(int32_t), cudaMemcpyHostToDevice);
    pi0_fill_tail_kernel<<<(n_tail_t * D + 255) / 256, 256>>>(d_eout, d_epos, d_tpos, d_ptail, n_tail_t, D);
    std::vector<half> h_ptail(size_t(n_tail_t) * D);
    cudaMemcpy(h_ptail.data(), d_ptail, h_ptail.size() * sizeof(half), cudaMemcpyDeviceToHost);
    float d_pi0_tail = 0.0f;
    for (int j = 0; j < n_tail_t; ++j) {
        for (int d = 0; d < D; ++d) {
            float ref = __half2float(h_eout_i8[size_t(d)]) + __half2float(h_e_pos[size_t(h_tpos[size_t(j)]) * D + d]);
            d_pi0_tail = std::max(d_pi0_tail, std::fabs(__half2float(h_ptail[size_t(j) * D + d]) - ref));
        }
    }

    // Cleanup all test allocations
    cudaFree(d_x); cudaFree(d_res); cudaFree(d_y); cudaFree(d_z); cudaFree(d_w); cudaFree(d_b);
    cudaFree(d_u4); cudaFree(d_sc4); cudaFree(d_xg); cudaFree(d_yg); cudaFree(d_yf); cudaFree(d_b4); cudaFree(d_w4); cudaFree(d_i8);
    cudaFree(d_qkv); cudaFree(d_sk); cudaFree(d_sv); cudaFree(d_out_sa); cudaFree(d_pos_t);
    cudaFree(d_ck); cudaFree(d_cv); cudaFree(d_cb); cudaFree(d_po); cudaFree(d_pm); cudaFree(d_pl); cudaFree(d_mxa_t);
    cudaFree(d_eu4); cudaFree(d_esc); cudaFree(d_epos); cudaFree(d_eout); cudaFree(d_etok); cudaFree(d_epos_i);
    cudaFree(d_wt); cudaFree(d_ht); cudaFree(d_ct); cudaFree(d_st); cudaFree(d_mgt); cudaFree(d_mflt_g); cudaFree(d_ml32); cudaFree(d_mbits); cudaFree(d_ml16);
    cudaFree(d_log_t); cudaFree(d_arg_t);
    cudaFree(d_gx); cudaFree(d_gy); cudaFree(d_gb); cudaFree(d_ei8);
    cudaFree(d_eqkv); cudaFree(d_es); cudaFree(d_ep); cudaFree(d_eact); cudaFree(d_etb);
    cudaFree(d_pk_src); cudaFree(d_cx); cudaFree(d_cw_hf); cudaFree(d_cw_tr); cudaFree(d_ccol); cudaFree(d_cout); cudaFree(d_cpos); cudaFree(d_cbias);
    cudaFree(d_tpos); cudaFree(d_ptail);
    cublasDestroy(cublas);

    bool ok = (d_fwht < 5e-3f) && (d_inv < 5e-3f) && (d_ln < 1e-2f) && (d_ln_post < 1e-2f) && (d_gelu < 1e-2f) &&
              (d_u4_gemv < 2e-2f) && (d_u4_cublas < 2e-2f) && (d_i8_gemv < 2e-2f) && (d_i8_cublas < 2e-2f) &&
              (d_enc_mha < 1e-2f) && (d_sa < 1e-2f) && (d_causal_leak == 0.0f) && sa_bound_ok &&
              (d_ca < 1e-2f) && (d_ca_m1 < 5e-3f) && (d_pack == 0.0f) && ca_oob_ok &&
              (d_emb < 1e-2f) && (d_emb_i8 < 1e-2f) && oob_emb_ok &&
              (d_conv < 1e-2f) && (d_pi0_tail < 5e-3f) && (d_mel < 5e-3f) && (got_arg == 42123);

    char buf[768];
    std::snprintf(
        buf, sizeof(buf),
        "[%s] CUDA C++17 27/27 kernels (%s | sm_%d%d): FWHT64=%g INV=%g | LN=%g LNP=%g GELU=%g | Q4=%g/%g Q8=%g/%g | "
        "EMB=%g/%g | ENC_MHA20=%g | SA20=%g CAUSAL=%s | CA20=%g M1=%g PACK=%g | CONV=%g PI0=%g MEL=%g | GRAPH=%s",
        ok ? "PASS" : "FAIL", prop.name, prop.major, prop.minor,
        d_fwht, d_inv, d_ln, d_ln_post, d_gelu, d_u4_gemv, d_u4_cublas, d_i8_gemv, d_i8_cublas,
        d_emb, d_emb_i8, d_enc_mha, d_sa, (d_causal_leak == 0.0f && sa_bound_ok ? "OK" : "ERR"),
        d_ca, d_ca_m1, d_pack, d_conv, d_pi0_tail, d_mel, (got_arg == 42123 ? "OK" : "ERR"));
    report = buf;
    return ok;
}

} // namespace cuckoo_cuda

struct CuckooCudaHandle {
    std::unique_ptr<cuckoo_cuda::CuckooWhisperCUDA> impl;
};

extern "C" {

int cuckoo_cuda_self_test(int device_id, char *report_buf, size_t report_buf_sz) {
    try {
        std::string rep;
        bool ok = cuckoo_cuda::run_self_test_impl(device_id, rep);
        cuckoo_cuda::set_err(report_buf, report_buf_sz, rep);
        return ok ? 0 : 1;
    } catch (const std::exception &e) {
        cuckoo_cuda::set_err(report_buf, report_buf_sz, std::string("Exception: ") + e.what());
        return 1;
    } catch (...) {
        cuckoo_cuda::set_err(report_buf, report_buf_sz, "Unknown exception in cuckoo_cuda_self_test");
        return 1;
    }
}

int cuckoo_cuda_create(const char *sph_path, int device_id, CuckooCudaHandle **out_handle, char *err_buf, size_t err_buf_sz) {
    if (!sph_path || !out_handle) {
        cuckoo_cuda::set_err(err_buf, err_buf_sz, "Null argument to cuckoo_cuda_create");
        return 1;
    }
    try {
        auto h = std::make_unique<CuckooCudaHandle>();
        h->impl = std::make_unique<cuckoo_cuda::CuckooWhisperCUDA>();
        std::string err;
        if (!h->impl->load(sph_path, device_id, err)) {
            cuckoo_cuda::set_err(err_buf, err_buf_sz, err);
            return 1;
        }
        *out_handle = h.release();
        return 0;
    } catch (const std::exception &e) {
        cuckoo_cuda::set_err(err_buf, err_buf_sz, std::string("Exception: ") + e.what());
        return 1;
    } catch (...) {
        cuckoo_cuda::set_err(err_buf, err_buf_sz, "Unknown exception in cuckoo_cuda_create");
        return 1;
    }
}

void cuckoo_cuda_destroy(CuckooCudaHandle *handle) {
    delete handle;
}

void cuckoo_cuda_get_stats(const CuckooCudaHandle *handle, double *out_load_s, double *out_weights_vram_gib, double *out_runtime_vram_gib) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    if (!handle || !handle->impl) return;
    if (out_load_s) *out_load_s = handle->impl->load_s;
    if (out_weights_vram_gib) *out_weights_vram_gib = double(handle->impl->weights_vram_bytes) / kGiB;
    if (out_runtime_vram_gib) *out_runtime_vram_gib = double(handle->impl->peak_vram_alloc_bytes) / kGiB;
}

static int export_json_result(const cuckoo_whisper::DecodeResult &r, const std::string &task, double peak_gib, char **out_json_str, char *err_buf, size_t err_buf_sz) {
    if (!r.ok) {
        cuckoo_cuda::set_err(err_buf, err_buf_sz, r.error);
        return 1;
    }
    std::string js = cuckoo_whisper::format_result_json(r, task, peak_gib);
    char *mem = static_cast<char *>(std::malloc(js.size() + 1));
    if (!mem) {
        cuckoo_cuda::set_err(err_buf, err_buf_sz, "Out of host memory");
        return 1;
    }
    std::memcpy(mem, js.data(), js.size() + 1);
    *out_json_str = mem;
    return 0;
}

int cuckoo_cuda_transcribe_wav_json(
    CuckooCudaHandle *handle, const char *wav_path, const char *lang, const char *task,
    int use_pi0, int max_tokens, int experimental_silence_split,
    char **out_json_str, char *err_buf, size_t err_buf_sz
) {
    if (!handle || !handle->impl || !wav_path || !out_json_str) {
        cuckoo_cuda::set_err(err_buf, err_buf_sz, "Null argument");
        return 1;
    }
    try {
        std::string s_lang = lang ? lang : "auto";
        std::string s_task = task ? task : "transcribe";
        auto r = handle->impl->transcribe_wav(wav_path, s_lang, s_task, use_pi0 != 0, max_tokens, experimental_silence_split != 0);
        double pk = double(handle->impl->peak_vram_alloc_bytes) / (1024.0 * 1024.0 * 1024.0);
        return export_json_result(r, s_task, pk, out_json_str, err_buf, err_buf_sz);
    } catch (const std::exception &e) {
        cuckoo_cuda::set_err(err_buf, err_buf_sz, std::string("Exception: ") + e.what());
        return 1;
    } catch (...) {
        cuckoo_cuda::set_err(err_buf, err_buf_sz, "Unknown exception in cuckoo_cuda_transcribe_wav_json");
        return 1;
    }
}

int cuckoo_cuda_transcribe_pcm_json(
    CuckooCudaHandle *handle, const float *samples, size_t n_samples, const char *lang, const char *task,
    int use_pi0, int max_tokens, int experimental_silence_split,
    char **out_json_str, char *err_buf, size_t err_buf_sz
) {
    if (!handle || !handle->impl || (!samples && n_samples > 0) || !out_json_str) {
        cuckoo_cuda::set_err(err_buf, err_buf_sz, "Null argument");
        return 1;
    }
    try {
        std::string s_lang = lang ? lang : "auto";
        std::string s_task = task ? task : "transcribe";
        std::vector<float> wav;
        if (n_samples > 0) wav.assign(samples, samples + n_samples);
        auto r = handle->impl->transcribe_pcm(wav, s_lang, s_task, use_pi0 != 0, max_tokens, experimental_silence_split != 0);
        double pk = double(handle->impl->peak_vram_alloc_bytes) / (1024.0 * 1024.0 * 1024.0);
        return export_json_result(r, s_task, pk, out_json_str, err_buf, err_buf_sz);
    } catch (const std::exception &e) {
        cuckoo_cuda::set_err(err_buf, err_buf_sz, std::string("Exception: ") + e.what());
        return 1;
    } catch (...) {
        cuckoo_cuda::set_err(err_buf, err_buf_sz, "Unknown exception in cuckoo_cuda_transcribe_pcm_json");
        return 1;
    }
}

void cuckoo_cuda_free_str(char *p) {
    std::free(p);
}

} // extern "C"

