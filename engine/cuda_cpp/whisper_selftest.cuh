/*
 * whisper_selftest.cuh - Weight-free on-device verification of all Whisper CUDA kernels
 * =====================================================================================
 * Covers all 27 single-clip kernels plus 5 batched kernels (32/32 checks total):
 *   - Saves and restores process-global __constant__ c_lut16[16] via RAII so calling
 *     cuckoo_cuda_self_test() never clobbers a loaded CuckooWhisperCUDA instance.
 *   - Verifies exact parity between batched kernels and single-clip/CPU references:
 *     batched Mel, strict batched Q4/Q8 GEMV, batched Conv1d+Pi_0+Softmax,
 *     batched Self/Cross-Attn with active-slot compaction, and on-GPU greedy logit filter.
 */
#pragma once

#include "whisper_engine.cuh"

namespace cuckoo_cuda {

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

struct Lut16SaveRestoreGuard {
    float saved[16] = {};
    bool valid = false;
    Lut16SaveRestoreGuard() {
        valid = (cudaMemcpyFromSymbol(saved, c_lut16, sizeof(saved)) == cudaSuccess);
    }
    ~Lut16SaveRestoreGuard() {
        if (valid) cudaMemcpyToSymbol(c_lut16, saved, sizeof(saved));
    }
};

static bool run_self_test_impl(int device_id, std::string &report) {
    cudaDeviceProp prop{};
    if (cudaSetDevice(device_id) != cudaSuccess || cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) {
        report = "CUDA device unavailable";
        return false;
    }

    Lut16SaveRestoreGuard lut_guard;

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

    // 3. Q4_LUT16_G64 GEMV (fallback + u4vec + strict batched M=9) & cuBLAS GEMM vs CPU reference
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

    // 4. Q8_0_G64 GEMV (fallback + u4vec) + permute_i8_planar32_kernel parity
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

    // 4b. Strict row-independent batched Q4/Q8 GEMV (M=9) bit-exactness vs M=1 GEMV
    const int M_bg = 9;
    std::vector<half> h_xgb(size_t(M_bg) * K_t);
    for (int m = 0; m < M_bg; ++m) {
        for (int c = 0; c < K_t; ++c) {
            h_xgb[size_t(m) * K_t + c] = (m == 5) ? h_xg[c] : __float2half(0.25f * std::cos(float((m + 1) * (c + 3)) * 0.07f));
        }
    }
    half *d_xgb = nullptr;
    float *d_yfb = nullptr;
    cudaMalloc(&d_xgb, h_xgb.size() * sizeof(half));
    cudaMalloc(&d_yfb, size_t(M_bg) * R_t * sizeof(float));
    cudaMemcpy(d_xgb, h_xgb.data(), h_xgb.size() * sizeof(half), cudaMemcpyHostToDevice);

    std::vector<float> h_yfb_u4(size_t(M_bg) * R_t), h_yfb_i8(size_t(M_bg) * R_t);
    std::vector<float> h_ref_u4_m1(R_t), h_ref_i8_m1(R_t), h_ref_u4_b1(R_t), h_ref_i8_b1(R_t);
    s63_planar32_gemv_kernel<float, true, 5120><<<(R_t + 7) / 8, 256>>>(d_xg, d_u4, d_sc4, d_b4, d_yf, R_t, K_t);
    cudaMemcpy(h_ref_u4_m1.data(), d_yf, R_t * sizeof(float), cudaMemcpyDeviceToHost);
    s63_planar32_batch_gemv_kernel<float, true><<<dim3((R_t + 7) / 8, 1), 256>>>(d_xg, d_u4, d_sc4, d_b4, d_yf, 1, R_t, K_t);
    cudaMemcpy(h_ref_u4_b1.data(), d_yf, R_t * sizeof(float), cudaMemcpyDeviceToHost);
    s63_planar32_batch_gemv_kernel<float, true><<<dim3((R_t + 7) / 8, (M_bg + 7) / 8), 256>>>(d_xgb, d_u4, d_sc4, d_b4, d_yfb, M_bg, R_t, K_t);
    cudaMemcpy(h_yfb_u4.data(), d_yfb, h_yfb_u4.size() * sizeof(float), cudaMemcpyDeviceToHost);

    s255_planar32_gemv_kernel<float, true, 5120><<<(R_t + 7) / 8, 256>>>(d_xg, d_i8, d_sc4, d_b4, d_yf, R_t, K_t);
    cudaMemcpy(h_ref_i8_m1.data(), d_yf, R_t * sizeof(float), cudaMemcpyDeviceToHost);
    s255_planar32_batch_gemv_kernel<float, true><<<dim3((R_t + 7) / 8, 1), 256>>>(d_xg, d_i8, d_sc4, d_b4, d_yf, 1, R_t, K_t);
    cudaMemcpy(h_ref_i8_b1.data(), d_yf, R_t * sizeof(float), cudaMemcpyDeviceToHost);
    s255_planar32_batch_gemv_kernel<float, true><<<dim3((R_t + 7) / 8, (M_bg + 7) / 8), 256>>>(d_xgb, d_i8, d_sc4, d_b4, d_yfb, M_bg, R_t, K_t);
    cudaMemcpy(h_yfb_i8.data(), d_yfb, h_yfb_i8.size() * sizeof(float), cudaMemcpyDeviceToHost);
    float d_bgemv = 0.0f, d_bgemv_vs_m1 = 0.0f;
    for (int r = 0; r < R_t; ++r) {
        d_bgemv = std::max(d_bgemv, std::fabs(h_yfb_u4[size_t(5) * R_t + r] - h_ref_u4_b1[r]));
        d_bgemv = std::max(d_bgemv, std::fabs(h_yfb_i8[size_t(5) * R_t + r] - h_ref_i8_b1[r]));
        d_bgemv_vs_m1 = std::max(d_bgemv_vs_m1, std::fabs(h_yfb_u4[size_t(5) * R_t + r] - h_ref_u4_m1[r]));
        d_bgemv_vs_m1 = std::max(d_bgemv_vs_m1, std::fabs(h_yfb_i8[size_t(5) * R_t + r] - h_ref_i8_m1[r]));
    }
    cudaFree(d_xgb); cudaFree(d_yfb);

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
    const std::vector<half> h_ca_orig = h_sa;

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

    // 6b. Batched Self-Attn & Cross-Attn with Active-Slot Compaction (active_slots = [2, 0], B_dec = 3)
    float d_battn = 0.0f;
    {
        const int B_dec_t = 3, B_act_t = 2;
        std::vector<half> h_bqkv(size_t(B_act_t) * 3 * D);
        std::memcpy(&h_bqkv[size_t(1) * 3 * D], h_qkv.data(), 3 * D * sizeof(half)); // m=1 -> slot 0
        for (int i = 0; i < 3 * D; ++i) h_bqkv[size_t(i)] = __float2half(0.15f * std::cos(float(i + 1) * 0.11f));

        std::vector<half> h_bsk(size_t(B_dec_t) * nh * 448 * hd, __float2half(0.0f));
        std::vector<half> h_bsv(size_t(B_dec_t) * nh * 448 * hd, __float2half(0.0f));
        std::memcpy(h_bsk.data(), h_sk.data(), h_sk.size() * sizeof(half)); // slot 0
        std::memcpy(h_bsv.data(), h_sv.data(), h_sv.size() * sizeof(half));
        std::vector<half> h_bck(size_t(B_dec_t) * nh * cap * hd, __float2half(0.0f));
        std::vector<half> h_bcv(size_t(B_dec_t) * nh * cap * hd, __float2half(0.0f));
        std::memcpy(h_bck.data(), h_ck.data(), h_ck.size() * sizeof(half)); // slot 0
        std::memcpy(h_bcv.data(), h_cv.data(), h_cv.size() * sizeof(half));
        std::vector<float> h_bcb(size_t(B_dec_t) * cap, 0.0f);
        std::memcpy(h_bcb.data(), h_cb.data(), cap * sizeof(float));

        const int32_t h_slots[2] = { 2, 0 };
        const int32_t h_bpos[2] = { 5, pos_val };
        const int32_t h_bmxa[3] = { m_act, 100, 120 };

        half *d_bqkv = nullptr, *d_bsk = nullptr, *d_bsv = nullptr, *d_bck = nullptr, *d_bcv = nullptr, *d_bout = nullptr;
        float *d_bcb = nullptr, *d_bpo = nullptr, *d_bpm = nullptr, *d_bpl = nullptr;
        int32_t *d_bslots = nullptr, *d_bpos = nullptr, *d_bmxa = nullptr;
        cudaMalloc(&d_bqkv, h_bqkv.size() * sizeof(half));
        cudaMalloc(&d_bsk, h_bsk.size() * sizeof(half));
        cudaMalloc(&d_bsv, h_bsv.size() * sizeof(half));
        cudaMalloc(&d_bck, h_bck.size() * sizeof(half));
        cudaMalloc(&d_bcv, h_bcv.size() * sizeof(half));
        cudaMalloc(&d_bout, size_t(B_act_t) * D * sizeof(half));
        cudaMalloc(&d_bcb, h_bcb.size() * sizeof(float));
        cudaMalloc(&d_bpo, size_t(B_act_t) * nh * kCrossNSplits * hd * sizeof(float));
        cudaMalloc(&d_bpm, size_t(B_act_t) * nh * kCrossNSplits * sizeof(float));
        cudaMalloc(&d_bpl, size_t(B_act_t) * nh * kCrossNSplits * sizeof(float));
        cudaMalloc(&d_bslots, 2 * sizeof(int32_t));
        cudaMalloc(&d_bpos, 2 * sizeof(int32_t));
        cudaMalloc(&d_bmxa, 3 * sizeof(int32_t));
        cudaMemcpy(d_bqkv, h_bqkv.data(), h_bqkv.size() * sizeof(half), cudaMemcpyHostToDevice);
        cudaMemcpy(d_bsk, h_bsk.data(), h_bsk.size() * sizeof(half), cudaMemcpyHostToDevice);
        cudaMemcpy(d_bsv, h_bsv.data(), h_bsv.size() * sizeof(half), cudaMemcpyHostToDevice);
        cudaMemcpy(d_bck, h_bck.data(), h_bck.size() * sizeof(half), cudaMemcpyHostToDevice);
        cudaMemcpy(d_bcv, h_bcv.data(), h_bcv.size() * sizeof(half), cudaMemcpyHostToDevice);
        cudaMemcpy(d_bcb, h_bcb.data(), h_bcb.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_bslots, h_slots, 2 * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_bpos, h_bpos, 2 * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_bmxa, h_bmxa, 3 * sizeof(int32_t), cudaMemcpyHostToDevice);

        fused_batch_self_attn_fwht64_kernel<<<dim3(nh, B_act_t), 32>>>(
            d_bqkv, 3 * D, D, 2 * D, d_bsk, d_bsv, d_bslots, d_bpos, d_bout, attn_sc, nh, D, 448);
        std::vector<half> h_bout(size_t(B_act_t) * D);
        cudaMemcpy(h_bout.data(), d_bout, h_bout.size() * sizeof(half), cudaMemcpyDeviceToHost);
        for (int i = 0; i < D; ++i) {
            d_battn = std::max(d_battn, std::fabs(__half2float(h_bout[size_t(D + i)]) - __half2float(h_sa_orig[size_t(i)])));
        }

        // Cross-attention query [B_act_t, D] where m=1 has h_qkv[0..D)
        std::vector<half> h_bq(size_t(B_act_t) * D);
        for (int i = 0; i < D; ++i) h_bq[size_t(i)] = h_bqkv[size_t(i)];
        for (int i = 0; i < D; ++i) h_bq[size_t(D + i)] = h_qkv[size_t(i)];
        cudaMemcpy(d_bout, h_bq.data(), h_bq.size() * sizeof(half), cudaMemcpyHostToDevice);
        batch_cross_attn_split_kernel<<<dim3(nh, kCrossNSplits, B_act_t), 32>>>(
            d_bout, d_bck, d_bcv, d_bcb, d_bslots, d_bmxa, d_bpo, d_bpm, d_bpl, attn_sc, nh, cap);
        batch_cross_attn_reduce_fwht64_kernel<<<dim3(nh, B_act_t), 32>>>(d_bpo, d_bpm, d_bpl, d_bout, nh);
        cudaMemcpy(h_bout.data(), d_bout, h_bout.size() * sizeof(half), cudaMemcpyDeviceToHost);
        for (int i = 0; i < D; ++i) {
            d_battn = std::max(d_battn, std::fabs(__half2float(h_bout[size_t(D + i)]) - __half2float(h_ca_orig[size_t(i)])));
        }

        cudaFree(d_bqkv); cudaFree(d_bsk); cudaFree(d_bsv); cudaFree(d_bck); cudaFree(d_bcv); cudaFree(d_bout);
        cudaFree(d_bcb); cudaFree(d_bpo); cudaFree(d_bpm); cudaFree(d_bpl);
        cudaFree(d_bslots); cudaFree(d_bpos); cudaFree(d_bmxa);
    }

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

    // 8. GPU Hann-400 STFT + Log10 reduction check (single + batched variable-length B=3)
    const int n_wav_t = 640;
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

    // 8b. Batched GPU Mel parity (B=2: clip0=960 samples/6 frames, clip1=640 samples/4 frames matching h_wav)
    float d_bmel = 0.0f;
    {
        std::vector<float> bw_cat(960 + n_wav_t);
        for (int i = 0; i < 960; ++i) bw_cat[size_t(i)] = 0.7f * std::cos(float(i) * 0.11f);
        std::memcpy(&bw_cat[960], h_wav.data(), size_t(n_wav_t) * sizeof(float));
        const int32_t w_off[2] = { 0, 960 }, w_len[2] = { 960, n_wav_t };
        const int32_t mf_off[2] = { 0, 6 }, mf_n[2] = { 6, 4 };
        std::vector<int32_t> f_clip = { 0, 0, 0, 0, 0, 0, 1, 1, 1, 1 };
        std::vector<int32_t> f_lt = { 0, 1, 2, 3, 4, 5, 0, 1, 2, 3 };
        float *d_bw = nullptr, *d_bmg = nullptr, *d_bm32 = nullptr;
        int32_t *d_wo = nullptr, *d_wl = nullptr, *d_fc = nullptr, *d_fl = nullptr, *d_mfo = nullptr, *d_mfn = nullptr, *d_bmb = nullptr;
        half *d_bm16 = nullptr;
        cudaMalloc(&d_bw, bw_cat.size() * sizeof(float));
        cudaMalloc(&d_bmg, 10 * 201 * sizeof(float));
        cudaMalloc(&d_bm32, 10 * 128 * sizeof(float));
        cudaMalloc(&d_wo, 2 * sizeof(int32_t));
        cudaMalloc(&d_wl, 2 * sizeof(int32_t));
        cudaMalloc(&d_fc, 10 * sizeof(int32_t));
        cudaMalloc(&d_fl, 10 * sizeof(int32_t));
        cudaMalloc(&d_mfo, 2 * sizeof(int32_t));
        cudaMalloc(&d_mfn, 2 * sizeof(int32_t));
        cudaMalloc(&d_bmb, 2 * sizeof(int32_t));
        cudaMalloc(&d_bm16, 2 * 6 * 128 * sizeof(half));
        cudaMemcpy(d_bw, bw_cat.data(), bw_cat.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_wo, w_off, 2 * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_wl, w_len, 2 * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_fc, f_clip.data(), 10 * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_fl, f_lt.data(), 10 * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_mfo, mf_off, 2 * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_mfn, mf_n, 2 * sizeof(int32_t), cudaMemcpyHostToDevice);
        stft_power_400_batch_kernel<<<10, 256>>>(d_bw, d_wo, d_wl, d_fc, d_fl, d_ht, d_ct, d_st, d_bmg, 10);
        cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, 128, 10, 201, &a1, d_mflt_g, 201, d_bmg, 201, &b0, d_bm32, 128);
        init_i32_array_kernel<<<1, 32>>>(d_bmb, 2, INT32_MIN);
        log10_reduce_max_batch_kernel<<<dim3(4, 2), 256>>>(d_bm32, d_mfo, d_mfn, d_bmb, 2);
        mel_norm_to_f16_batch_kernel<<<dim3(4, 2), 256>>>(d_bm32, d_mfo, d_mfn, d_bmb, d_bm16, 2, 6);
        std::vector<half> h_bm16(2 * 6 * 128);
        cudaMemcpy(h_bm16.data(), d_bm16, h_bm16.size() * sizeof(half), cudaMemcpyDeviceToHost);
        for (int i = 0; i < 4 * 128; ++i) {
            d_bmel = std::max(d_bmel, std::fabs(__half2float(h_bm16[size_t(6 * 128 + i)]) - __half2float(h_ml16[size_t(i)])));
        }
        for (int i = 4 * 128; i < 6 * 128; ++i) {
            d_bmel = std::max(d_bmel, std::fabs(__half2float(h_bm16[size_t(6 * 128 + i)]))); // strict 0.0h tail
        }
        cudaFree(d_bw); cudaFree(d_bmg); cudaFree(d_bm32); cudaFree(d_wo); cudaFree(d_wl);
        cudaFree(d_fc); cudaFree(d_fl); cudaFree(d_mfo); cudaFree(d_mfn); cudaFree(d_bmb); cudaFree(d_bm16);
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

    // 9b. On-GPU batch_whisper_greedy_step_kernel parity vs CPU apply_whisper_logit_filters + sample_whisper_token(T=0)
    bool bgreedy_ok = true;
    {
        const int V_g = 51866, B_g = 4;
        cuckoo_whisper::WhisperTiktoken dummy_tok;
        dummy_tok.eot = 50257;
        dummy_tok.sot = 50258;
        dummy_tok.no_timestamps = 50364;
        dummy_tok.timestamp_begin = 50365;
        dummy_tok.blank_space = 220;
        dummy_tok.suppress_token_ids = { 1, 2, 7, 50258, 50359, 50360 };
        std::vector<uint8_t> h_sup(size_t(V_g), 0);
        for (int sid : dummy_tok.suppress_token_ids) h_sup[size_t(sid)] = 1;

        std::vector<float> h_blog(size_t(B_g) * V_g, -3.0f);
        for (int b = 0; b < B_g; ++b) {
            for (int i = 0; i < V_g; ++i) {
                h_blog[size_t(b) * V_g + i] = -2.0f + 0.8f * std::sin(float((b + 1) * (i + 7)) * 0.013f);
            }
        }
        // b=0: step 1 normal text vs timestamp, NaN at 10, suppressed peak at 7
        h_blog[10] = std::numeric_limits<float>::quiet_NaN();
        h_blog[7] = 50.0f;
        h_blog[1000] = 6.5f;
        // b=1: last_was_ts=1, penult_was_ts=1 -> timestamps forbidden, text allowed
        h_blog[size_t(1) * V_g + 50400] = 15.0f;
        h_blog[size_t(1) * V_g + 2048] = 5.2f;
        // b=2: last_was_ts=1, penult_was_ts=0 -> non-timestamp < eot forbidden, must pick >= eot or >= seen_ts
        h_blog[size_t(2) * V_g + 500] = 20.0f;
        h_blog[size_t(2) * V_g + 50410] = 12.0f;
        h_blog[size_t(2) * V_g + 50450] = 9.0f;
        // b=3: force_ts triggered (many moderately high timestamp logits beat max single text logit)
        for (int i = dummy_tok.timestamp_begin; i < dummy_tok.timestamp_begin + 400; ++i) {
            h_blog[size_t(3) * V_g + i] = 4.0f;
        }
        h_blog[size_t(3) * V_g + 50500] = 4.5f;
        h_blog[size_t(3) * V_g + 777] = 6.0f;

        std::vector<std::vector<int>> gens = {
            { 50365, 400 },
            { 50365, 50390 },
            { 50365, 400, 50420 },
            { 50365, 400 }
        };
        std::vector<uint8_t> h_lt(B_g), h_pt(B_g);
        std::vector<int32_t> h_st(B_g);
        for (int b = 0; b < B_g; ++b) {
            const auto &gv = gens[size_t(b)];
            h_lt[size_t(b)] = (!gv.empty() && gv.back() >= dummy_tok.timestamp_begin) ? 1 : 0;
            h_pt[size_t(b)] = (gv.size() < 2 || gv[gv.size() - 2] >= dummy_tok.timestamp_begin) ? 1 : 0;
            int lst = -1;
            for (int v : gv) if (v > dummy_tok.timestamp_begin) lst = v;
            h_st[size_t(b)] = lst;
        }

        float *d_gl = nullptr; uint8_t *d_gsup = nullptr, *d_glt = nullptr, *d_gpt = nullptr;
        int32_t *d_gst = nullptr, *d_gtok = nullptr; double *d_glp = nullptr;
        cudaMalloc(&d_gl, h_blog.size() * sizeof(float));
        cudaMalloc(&d_gsup, h_sup.size());
        cudaMalloc(&d_glt, B_g);
        cudaMalloc(&d_gpt, B_g);
        cudaMalloc(&d_gst, B_g * sizeof(int32_t));
        cudaMalloc(&d_gtok, B_g * sizeof(int32_t));
        cudaMalloc(&d_glp, B_g * sizeof(double));
        cudaMemcpy(d_gl, h_blog.data(), h_blog.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_gsup, h_sup.data(), h_sup.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_glt, h_lt.data(), B_g, cudaMemcpyHostToDevice);
        cudaMemcpy(d_gpt, h_pt.data(), B_g, cudaMemcpyHostToDevice);
        cudaMemcpy(d_gst, h_st.data(), B_g * sizeof(int32_t), cudaMemcpyHostToDevice);

        batch_whisper_greedy_step_kernel<<<B_g, 256>>>(
            d_gl, d_gsup, d_glt, d_gpt, d_gst, B_g, V_g, 1, 1, 50,
            dummy_tok.blank_space, dummy_tok.eot, dummy_tok.no_timestamps, dummy_tok.timestamp_begin,
            d_gtok, d_glp);
        std::vector<int32_t> got_toks(B_g);
        std::vector<double> got_lps(B_g);
        cudaMemcpy(got_toks.data(), d_gtok, B_g * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(got_lps.data(), d_glp, B_g * sizeof(double), cudaMemcpyDeviceToHost);

        std::mt19937 rng_t(0);
        for (int b = 0; b < B_g; ++b) {
            std::vector<float> row(h_blog.begin() + b * V_g, h_blog.begin() + (b + 1) * V_g);
            cuckoo_whisper::apply_whisper_logit_filters(row, gens[size_t(b)], dummy_tok, true, 50);
            double lse = 0.0;
            int ref_tok = cuckoo_whisper::sample_whisper_token(row, 0.0, rng_t, dummy_tok, lse);
            double ref_lp = (std::isfinite(lse) && std::isfinite(row[size_t(ref_tok)])) ? (double(row[size_t(ref_tok)]) - lse) : 0.0;
            if (got_toks[size_t(b)] != ref_tok || std::fabs(got_lps[size_t(b)] - ref_lp) > 1e-4) {
                bgreedy_ok = false;
            }
        }
        cudaFree(d_gl); cudaFree(d_gsup); cudaFree(d_glt); cudaFree(d_gpt);
        cudaFree(d_gst); cudaFree(d_gtok); cudaFree(d_glp);
    }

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

    // 11. All 20-head Encoder Self-Attention (single + batched variable-length masking)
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
                         double(__half2float(h_eqkv[(ki * 3 * D) + D + h * hd + d]));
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

    // 11b. Batched Encoder Masked Softmax + Pi_0 assembly (M_blk = 48, M_cap = 64, clip1 M_b = 29 with poisoned pad)
    float d_benc_mask = 0.0f;
    {
        const int M_blk_t = M_enc, M_cap_t = 64, b_t = 2;
        std::vector<float> h_bs(size_t(b_t) * M_blk_t * M_blk_t, 0.0f);
        std::vector<float> h_btb(size_t(b_t) * M_cap_t, 0.0f);
        const int32_t h_bmx[2] = { 48, 29 };
        for (int i = 0; i < M_blk_t * M_blk_t; ++i) {
            h_bs[size_t(i)] = 0.25f * std::sin(float(i + 1) * 0.07f);
            h_bs[size_t(M_blk_t * M_blk_t + i)] = 0.25f * std::cos(float(i + 2) * 0.05f);
        }
        // Poison clip 1 pad keys j >= 29 with huge logits to verify zero bleed
        for (int qi = 0; qi < M_blk_t; ++qi) {
            for (int ki = 29; ki < M_blk_t; ++ki) h_bs[size_t(M_blk_t * M_blk_t + qi * M_blk_t + ki)] = 1e6f;
        }
        for (int t = 20; t < 29; ++t) h_btb[size_t(M_cap_t + t)] = 0.8f;

        float *d_bs = nullptr, *d_btb = nullptr;
        half *d_bp = nullptr;
        int32_t *d_bmx = nullptr;
        cudaMalloc(&d_bs, h_bs.size() * sizeof(float));
        cudaMalloc(&d_btb, h_btb.size() * sizeof(float));
        cudaMalloc(&d_bp, size_t(b_t) * M_blk_t * M_blk_t * sizeof(half));
        cudaMalloc(&d_bmx, 2 * sizeof(int32_t));
        cudaMemcpy(d_bs, h_bs.data(), h_bs.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_btb, h_btb.data(), h_btb.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_bmx, h_bmx, 2 * sizeof(int32_t), cudaMemcpyHostToDevice);
        enc_softmax_bias_batch_f32_to_f16_kernel<<<b_t * M_blk_t, 256>>>(d_bs, d_bmx, d_btb, d_bp, M_blk_t, M_cap_t, b_t);
        std::vector<half> h_bp(size_t(b_t) * M_blk_t * M_blk_t);
        cudaMemcpy(h_bp.data(), d_bp, h_bp.size() * sizeof(half), cudaMemcpyDeviceToHost);
        for (int qi = 0; qi < M_blk_t; ++qi) {
            if (qi >= 29) {
                for (int ki = 0; ki < M_blk_t; ++ki) {
                    d_benc_mask = std::max(d_benc_mask, std::fabs(__half2float(h_bp[size_t(M_blk_t * M_blk_t + qi * M_blk_t + ki)])));
                }
            } else {
                double smax = -1e38;
                std::vector<double> scs(29);
                for (int ki = 0; ki < 29; ++ki) {
                    double s = double(h_bs[size_t(M_blk_t * M_blk_t + qi * M_blk_t + ki)]) + double(h_btb[size_t(M_cap_t + ki)]);
                    scs[size_t(ki)] = s;
                    smax = std::max(smax, s);
                }
                double lsum = 0.0;
                for (double &v : scs) { v = std::exp(v - smax); lsum += v; }
                for (int ki = 0; ki < 29; ++ki) {
                    double gv = double(__half2float(h_bp[size_t(M_blk_t * M_blk_t + qi * M_blk_t + ki)]));
                    d_benc_mask = std::max(d_benc_mask, float(std::fabs(gv - scs[size_t(ki)] / lsum)));
                }
                for (int ki = 29; ki < M_blk_t; ++ki) {
                    d_benc_mask = std::max(d_benc_mask, std::fabs(__half2float(h_bp[size_t(M_blk_t * M_blk_t + qi * M_blk_t + ki)])));
                }
            }
        }
        cudaFree(d_bs); cudaFree(d_btb); cudaFree(d_bp); cudaFree(d_bmx);
    }

    // 12. Decoder Self-Attention Causal Isolation + pos=447 & OOB pos=448 guard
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

    // 13. Cross-KV pack_head_major_f16_kernel + fill_f32_kernel + Cross-Attn M_xa=1 + M_xa>cap clamp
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

    // 14. Acoustic Stem + pi0_fill_tail_kernel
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
              (d_bgemv == 0.0f) && (d_bgemv_vs_m1 < 1e-5f) && (d_battn < 1e-3f) && (d_bmel < 1e-3f) && (d_benc_mask < 2e-3f) && bgreedy_ok &&
              (d_enc_mha < 1e-2f) && (d_sa < 1e-2f) && (d_causal_leak == 0.0f) && sa_bound_ok &&
              (d_ca < 1e-2f) && (d_ca_m1 < 5e-3f) && (d_pack == 0.0f) && ca_oob_ok &&
              (d_emb < 1e-2f) && (d_emb_i8 < 1e-2f) && oob_emb_ok &&
              (d_conv < 1e-2f) && (d_pi0_tail < 5e-3f) && (d_mel < 5e-3f) && (got_arg == 42123);

    char buf[1024];
    std::snprintf(
        buf, sizeof(buf),
        "[%s] CUDA C++17 32/32 kernels (%s | sm_%d%d): FWHT64=%g INV=%g | LN=%g LNP=%g GELU=%g | Q4=%g/%g Q8=%g/%g | "
        "EMB=%g/%g | ENC_MHA20=%g | SA20=%g CAUSAL=%s | CA20=%g M1=%g PACK=%g | CONV=%g PI0=%g MEL=%g | "
        "BATCH[GEMV=%g ATTN=%g MEL=%g MASK=%g GREEDY=%s] | GRAPH=%s",
        ok ? "PASS" : "FAIL", prop.name, prop.major, prop.minor,
        d_fwht, d_inv, d_ln, d_ln_post, d_gelu, d_u4_gemv, d_u4_cublas, d_i8_gemv, d_i8_cublas,
        d_emb, d_emb_i8, d_enc_mha, d_sa, (d_causal_leak == 0.0f && sa_bound_ok ? "OK" : "ERR"),
        d_ca, d_ca_m1, d_pack, d_conv, d_pi0_tail, d_mel,
        d_bgemv, d_battn, d_bmel, d_benc_mask, (bgreedy_ok ? "OK" : "ERR"),
        (got_arg == 42123 ? "OK" : "ERR"));
    report = buf;
    return ok;
}

} // namespace cuckoo_cuda
