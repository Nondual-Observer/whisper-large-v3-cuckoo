/*
 * main_whisper.cpp - Standalone CLI & weight-free unit tests for Cuckoo Whisper CPU (`AVX2` / `VNNI` / `ARM64 NEON+AMX`)
 */
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "cuckoo_whisper.hpp"

using namespace cuckoo_whisper;

static int run_unit_tests() {
    // 1. Weight-free SIMD FWHT-64 involution + scalar reference parity
    float v[64], v_orig[64], v_ref[64];
    for (int i = 0; i < 64; ++i) {
        v[i] = std::sin(float(i + 1) * 0.31f) * 1.7f - 0.25f;
        v_orig[i] = v[i];
        v_ref[i] = v[i];
    }
    for (int len = 1; len < 64; len <<= 1) {
        for (int i = 0; i < 64; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float a = v_ref[i + j], b = v_ref[i + j + len];
                v_ref[i + j] = a + b; v_ref[i + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 64; ++i) v_ref[i] *= 0.125f;
    fwht64_vec(v);
    float max_fwht_ref = 0.0f;
    for (int i = 0; i < 64; ++i) max_fwht_ref = std::max(max_fwht_ref, std::fabs(v[i] - v_ref[i]));
    fwht64_vec(v);
    float max_err = 0.0f;
    for (int i = 0; i < 64; ++i) max_err = std::max(max_err, std::fabs(v[i] - v_orig[i]));
    if (max_err > 1e-5f || max_fwht_ref > 1e-5f) {
        std::fprintf(stderr, "FAIL FWHT64 max_inv=%g max_ref=%g\n", max_err, max_fwht_ref);
        return 1;
    }

    // 2. Fast SIMD GELU parity vs exact std::erff
    std::vector<float> g_in(256);
    for (int i = 0; i < 256; ++i) g_in[size_t(i)] = -10.0f + 20.0f * (float(i) / 255.0f);
    std::vector<float> g_fast = g_in;
    gelu_inplace(g_fast.data(), g_fast.size());
    float max_gelu_err = 0.0f;
    for (int i = 0; i < 256; ++i) {
        float x = g_in[size_t(i)];
        float ref = 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475244f));
        max_gelu_err = std::max(max_gelu_err, std::fabs(g_fast[size_t(i)] - ref));
    }
    if (max_gelu_err > 1e-5f) {
        std::fprintf(stderr, "FAIL SIMD GELU max_err=%g\n", max_gelu_err);
        return 1;
    }

    // 3. Q8_0_G64 + Q4_LUT16_G64 M=1 AND M=37 tiled GEMM + mixed multi-target bias parity
    const int R = 64, C = 128, M_batch = 37;
    std::vector<float> W(size_t(R) * C), W_rot(size_t(R) * C);
    std::vector<float> X_in(size_t(M_batch) * C), X_rot(size_t(M_batch) * C);
    std::vector<float> bias_q8(R), bias_q4(R);
    for (int m = 0; m < M_batch; ++m) {
        for (int c = 0; c < C; ++c) X_in[size_t(m) * C + c] = std::cos(float((m + 1) * 5 + c * 3) * 0.17f);
    }
    for (int r = 0; r < R; ++r) {
        bias_q8[size_t(r)] = 0.03f * std::sin(float(r + 1) * 0.41f);
        bias_q4[size_t(r)] = -0.02f * std::cos(float(r + 2) * 0.29f);
        for (int c = 0; c < C; ++c) {
            W[size_t(r) * C + c] = 0.05f * std::sin(float(r * 7 + c * 3) * 0.13f);
        }
    }
    ThreadPool pool(2);
    fwht64_rows(W.data(), W_rot.data(), R, C, pool);
    fwht64_rows(X_in.data(), X_rot.data(), M_batch, C, pool);

    std::vector<uint8_t> packed66(size_t(R) * (C / 64) * 66ULL);
    for (int r = 0; r < R; ++r) {
        for (int b = 0; b < C / 64; ++b) {
            uint8_t *dst = packed66.data() + (size_t(r) * (C / 64) + b) * 66ULL;
            float amax = 1e-8f;
            for (int k = 0; k < 64; ++k) amax = std::max(amax, std::fabs(W_rot[size_t(r) * C + b * 64 + k]));
            uint16_t s16 = f32_to_fp16(amax);
            float step = fp16_to_f32(s16) / 127.0f;
            for (int k = 0; k < 64; ++k) {
                int q = int(std::lrintf(W_rot[size_t(r) * C + b * 64 + k] / step));
                dst[k] = uint8_t(int8_t(std::max(-127, std::min(127, q))));
            }
            uint16_t s_div = f32_to_fp16(step);
            std::memcpy(dst + 64, &s_div, 2);
        }
    }
    TensorView Wv8{ "w8_test", TensorDType::Q8_0_G64, R, C, packed66.data(), packed66.size() };

    const float lut16[16] = {
        -1.0f,-0.76462f,-0.60124f,-0.46844f,-0.35224f,-0.24589f,-0.14543f,-0.04814f,
         0.04814f,0.14543f,0.24589f,0.35224f,0.46844f,0.60124f,0.76462f,1.0f
    };
    QuantTables qt;
    qt.init(lut16);
    std::vector<uint8_t> packed34(size_t(R) * (C / 64) * 34ULL);
    for (int r = 0; r < R; ++r) {
        for (int b = 0; b < C / 64; ++b) {
            uint8_t *dst = packed34.data() + (size_t(r) * (C / 64) + b) * 34ULL;
            float amax = 1e-8f;
            for (int k = 0; k < 64; ++k) amax = std::max(amax, std::fabs(W_rot[size_t(r) * C + b * 64 + k]));
            uint16_t s16 = f32_to_fp16(amax);
            float sc = fp16_to_f32(s16);
            for (int k = 0; k < 32; ++k) {
                auto best_idx = [&](float val) {
                    int best = 0; float bd = 1e9f;
                    for (int j = 0; j < 16; ++j) {
                        float d = std::fabs(val - lut16[j] * sc);
                        if (d < bd) { bd = d; best = j; }
                    }
                    return uint8_t(best);
                };
                uint8_t i0 = best_idx(W_rot[size_t(r) * C + b * 64 + 2 * k]);
                uint8_t i1 = best_idx(W_rot[size_t(r) * C + b * 64 + 2 * k + 1]);
                dst[k] = uint8_t(i0 | (i1 << 4));
            }
            std::memcpy(dst + 32, &s16, 2);
        }
    }
    TensorView Wv4{ "w4_test", TensorDType::Q4_LUT16_G64, R, C, packed34.data(), packed34.size() };

    std::vector<float> y8_m1(R, 0.0f), y4_m1(R, 0.0f);
    LinearBiasTarget tgts_m1[2] = { { &Wv8, bias_q8.data(), y8_m1.data() }, { &Wv4, bias_q4.data(), y4_m1.data() } };
    linear_multi_q_forward_bias(tgts_m1, 2, X_rot.data(), 1, qt, pool);

    std::vector<float> y8_mb(size_t(M_batch) * R, 0.0f), y4_mb(size_t(M_batch) * R, 0.0f);
    LinearBiasTarget tgts_mb[2] = { { &Wv8, bias_q8.data(), y8_mb.data() }, { &Wv4, bias_q4.data(), y4_mb.data() } };
    linear_multi_q_forward_bias(tgts_mb, 2, X_rot.data(), M_batch, qt, pool);

    std::vector<float> w8_deq(C), w4_deq(C);
    float max_y8_diff = 0.0f, max_y4_diff = 0.0f;
    for (int r = 0; r < R; ++r) {
        dequant_row(Wv8, r, w8_deq.data(), qt);
        dequant_row(Wv4, r, w4_deq.data(), qt);
        for (int m = 0; m < M_batch; ++m) {
            float ref8 = bias_q8[size_t(r)], ref4 = bias_q4[size_t(r)];
            for (int c = 0; c < C; ++c) {
                float xv = X_rot[size_t(m) * C + c];
                ref8 += w8_deq[size_t(c)] * xv;
                ref4 += w4_deq[size_t(c)] * xv;
            }
            max_y8_diff = std::max(max_y8_diff, std::fabs(ref8 - y8_mb[size_t(m) * R + r]));
            max_y4_diff = std::max(max_y4_diff, std::fabs(ref4 - y4_mb[size_t(m) * R + r]));
            if (m == 0) {
                max_y8_diff = std::max(max_y8_diff, std::fabs(ref8 - y8_m1[size_t(r)]));
                max_y4_diff = std::max(max_y4_diff, std::fabs(ref4 - y4_m1[size_t(r)]));
            }
        }
    }
    if (max_y8_diff > 0.03f || max_y4_diff > 0.04f) {
        std::fprintf(stderr, "FAIL Q8/Q4 tiled+multi linear parity q8=%g q4=%g\n", max_y8_diff, max_y4_diff);
        return 1;
    }

    // 4. Head-major FP16 KV-cache + compressed silence log-multiplicity exact parity
    const int H = 4, HD = 64, D = H * HD, M_comp = 10, M_exp = 35;
    std::vector<int> mult = { 1, 1, 1, 1, 1, 1, 5, 7, 9, 8 }; // sum = 35
    std::vector<float> q_t(D), k_comp(size_t(M_comp) * D), v_comp(size_t(M_comp) * D), bias_comp(M_comp);
    for (int d = 0; d < D; ++d) q_t[size_t(d)] = 0.2f * std::sin(float(d + 1) * 0.23f);
    for (int t = 0; t < M_comp; ++t) {
        bias_comp[size_t(t)] = std::log(float(mult[size_t(t)]));
        for (int d = 0; d < D; ++d) {
            k_comp[size_t(t) * D + d] = 0.2f * std::cos(float(t * 13 + d * 5) * 0.11f);
            v_comp[size_t(t) * D + d] = 0.2f * std::sin(float(t * 7 + d * 9) * 0.09f);
        }
    }
    std::vector<float> k_exp(size_t(M_exp) * D), v_exp(size_t(M_exp) * D);
    int pos = 0;
    for (int t = 0; t < M_comp; ++t) {
        for (int r = 0; r < mult[size_t(t)]; ++r) {
            std::memcpy(k_exp.data() + size_t(pos) * D, k_comp.data() + size_t(t) * D, sizeof(float) * size_t(D));
            std::memcpy(v_exp.data() + size_t(pos) * D, v_comp.data() + size_t(t) * D, sizeof(float) * size_t(D));
            ++pos;
        }
    }
    std::vector<uint16_t> k16_hm(size_t(H) * M_comp * HD), v16_hm(size_t(H) * M_comp * HD);
    for (int h = 0; h < H; ++h) {
        for (int t = 0; t < M_comp; ++t) {
            cuckoo::simd_pack_f32_to_f16(k_comp.data() + size_t(t) * D + size_t(h) * HD,
                                         k16_hm.data() + (size_t(h) * M_comp + size_t(t)) * HD, HD);
            cuckoo::simd_pack_f32_to_f16(v_comp.data() + size_t(t) * D + size_t(h) * HD,
                                         v16_hm.data() + (size_t(h) * M_comp + size_t(t)) * HD, HD);
        }
    }
    std::vector<float> out_ref(D, 0.0f), out_f16(D, 0.0f);
    const float sc = std::pow(float(HD), -0.25f);
    WhisperCPUModel::mha_scores_and_v(q_t.data(), k_exp.data(), v_exp.data(), out_ref.data(), 1, M_exp, H, HD, sc, nullptr, false, 0, pool);
    WhisperCPUModel::mha_f16_kv_parallel(q_t.data(), k16_hm.data(), v16_hm.data(), out_f16.data(), 1, M_comp, M_comp, H, HD, sc, bias_comp.data(), false, 0, pool);
    float max_mha_diff = 0.0f;
    for (int d = 0; d < D; ++d) max_mha_diff = std::max(max_mha_diff, std::fabs(out_ref[size_t(d)] - out_f16[size_t(d)]));
    if (max_mha_diff > 1e-3f) {
        std::fprintf(stderr, "FAIL FP16 KV + compressed MHA parity max_diff=%g\n", max_mha_diff);
        return 1;
    }

    // 5. Smart >30s silence-valley chunking continuity & valley alignment check
    std::vector<float> long_wav(16000 * 65, 0.5f);
    for (size_t i = 16000 * 24; i < 16000 * 26; ++i) long_wav[i] = 0.0f;
    auto spans = WhisperCPUModel::split_audio_smart_30s(long_wav);
    if (spans.size() < 2 || spans.front().first != 0 || spans.back().second != long_wav.size() ||
        spans[0].second < 16000 * 24 || spans[0].second > 16000 * 26) {
        std::fprintf(stderr, "FAIL split_audio_smart_30s valley check\n");
        return 1;
    }
    for (size_t i = 1; i < spans.size(); ++i) {
        if (spans[i].first != spans[i - 1].second || spans[i].second - spans[i].first > 16000 * 30) {
            std::fprintf(stderr, "FAIL split_audio_smart_30s continuity/cap check\n");
            return 1;
        }
    }

    // 6. Pi_0 schedule length, zero-prefixed active log_m, and exact multiplicity conservation
    std::vector<float> pi0_imp(1500, 0.0f);
    for (int p = 0; p < 1500; ++p) pi0_imp[size_t(p)] = float((p * 37) % 101);
    int n_win_test = 0;
    std::vector<int> tail_pos_test;
    std::vector<float> full_log_m_test;
    if (!compute_pi0_schedule(400, true, pi0_imp.data(), n_win_test, tail_pos_test, full_log_m_test, 1500, 96, 48)) {
        std::fprintf(stderr, "FAIL compute_pi0_schedule expected active compression\n");
        return 1;
    }
    const size_t expected_m = size_t(n_win_test) + tail_pos_test.size();
    if (n_win_test != 464 || tail_pos_test.size() != 144 || full_log_m_test.size() != expected_m) {
        std::fprintf(stderr, "FAIL compute_pi0_schedule sizes n_win=%d tail=%zu log_m=%zu\n",
                     n_win_test, tail_pos_test.size(), full_log_m_test.size());
        return 1;
    }
    double sum_mult = double(n_win_test);
    for (int i = 0; i < n_win_test; ++i) {
        if (full_log_m_test[size_t(i)] != 0.0f) {
            std::fprintf(stderr, "FAIL compute_pi0_schedule non-zero active bias at %d\n", i);
            return 1;
        }
    }
    for (size_t j = 0; j < tail_pos_test.size(); ++j) {
        sum_mult += std::exp(double(full_log_m_test[size_t(n_win_test) + j]));
    }
    if (std::fabs(sum_mult - 1500.0) > 1e-2) {
        std::fprintf(stderr, "FAIL compute_pi0_schedule multiplicity conservation sum=%g\n", sum_mult);
        return 1;
    }

    // 7. Numerical stability & STFT short-clip (<201 samples) parity checks
    float nan_scores[4] = { 1.0f, std::numeric_limits<float>::quiet_NaN(), -1.0f, -1e38f };
    softmax_inplace_simd(nan_scores, 4, 1.0f);
    if (!std::isfinite(nan_scores[0]) || nan_scores[0] != 0.0f) {
        std::fprintf(stderr, "FAIL softmax_inplace_simd NaN isolation check got=%g\n", nan_scores[0]);
        return 1;
    }
    float extreme_mask[4] = { -1e38f, -1e38f, -1e38f, -1e38f };
    float ms_ex = add_bias_and_max_simd(extreme_mask, nullptr, 4);
    softmax_inplace_simd(extreme_mask, 4, ms_ex);
    for (float p : extreme_mask) {
        if (!std::isfinite(p) || p != 0.0f) {
            std::fprintf(stderr, "FAIL softmax_inplace_simd all-masked check got=%g\n", p);
            return 1;
        }
    }
    {
        WhisperCPUModel mel_chk;
        mel_chk.arch.n_audio_ctx = 1500;
        mel_chk.pool = std::make_unique<ThreadPool>(1);
        std::vector<float> dummy_flt(128ULL * 201ULL, 1e-12f);
        mel_chk.mel_filters_128 = dummy_flt.data();
        std::vector<float> tiny_wav(100, 0.0f), mel_out;
        int tiny_act = 0;
        mel_chk.compute_log_mel_128(tiny_wav, mel_out, tiny_act);
        if (tiny_act != 1 || mel_out.size() != 3000ULL * 128ULL || std::fabs(mel_out[0] - (-1.5f)) > 1e-4f) {
            std::fprintf(stderr, "FAIL tiny wav (<201) log-mel check n_act=%d mel0=%g\n", tiny_act, mel_out.empty() ? 0.0f : mel_out[0]);
            return 1;
        }
    }
    {
        // 8. Byte-level BPE incomplete UTF-8 & embedded-NUL JSON safety check
        std::string dirty("ok ", 3);
        dirty.push_back(char(0xE2)); // truncated 3-byte UTF-8 sequence (like split right single quote)
        dirty.push_back(char(0x80));
        dirty.push_back('!');
        dirty.push_back('\0');
        dirty += "Русский";
        std::string clean = cuckoo_whisper::WhisperTiktoken::sanitize_utf8(dirty);
        std::string expected = std::string("ok \xEF\xBF\xBD!\xEF\xBF\xBDРусский");
        if (clean != expected) {
            std::fprintf(stderr, "FAIL sanitize_utf8 check len=%zu exp=%zu\n", clean.size(), expected.size());
            return 1;
        }

        // 9. NaN / +Inf Q8 activation quantization guard (must zero-clamp cleanly without UB)
        float nan_act[64] = {};
        nan_act[5] = std::numeric_limits<float>::quiet_NaN();
        nan_act[19] = std::numeric_limits<float>::infinity();
        std::vector<cuckoo::ActQ8Block64> q8_eo;
        std::vector<cuckoo::ActQ8LinBlock64> q8_lin;
        cuckoo::quantize_act_q8_eo(nan_act, 1, 64, q8_eo);
        cuckoo::quantize_act_q8_lin(nan_act, 1, 64, q8_lin);
        if (q8_eo[0].scale != 0.0f || q8_lin[0].scale != 0.0f || q8_lin[0].q[5] != 0) {
            std::fprintf(stderr, "FAIL Q8 NaN/Inf activation guard\n");
            return 1;
        }
    }

    std::printf("[PASS] Whisper CPU SIMD (%s): FWHT64=%g | GELU=%g | Q8_0=%g | Q4_LUT16=%g | FP16_MHA=%g | PI0+STFT+NAN+UTF8_OK\n",
                cuckoo::simd_backend_name(), max_err, max_gelu_err, max_y8_diff, max_y4_diff, max_mha_diff);
    return 0;
}

static bool write_text_file(const std::string &path, const std::string &content, std::string &err) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) { err = "Failed to open output file: " + path; return false; }
    ofs.write(content.data(), std::streamsize(content.size()));
    if (!ofs) { err = "Failed writing output file: " + path; return false; }
    return true;
}

static void print_usage(const char *prog) {
    std::fprintf(stderr,
                 "Usage: %s --self-test | -m/--sph <model.sph> -w/--wav/--audio <audio.wav> [-l/--lang auto|en|ru|...] "
                 "[--task transcribe|translate] [-t|--threads N] [--max-tokens N] [--no-pi0] [--experimental-silence-split] "
                 "[--out file] [--srt file] [--json file]\n",
                 prog);
}

int main(int argc, char **argv) {
    std::string sph_path, wav_path, lang = "auto", task = "transcribe";
    std::string out_path, srt_path, json_path;
    int threads = 0; // 0 = auto: max(2, min(8, hw_threads))
    int max_tokens = 224;
    bool pi0 = true;
    bool exp_split = false;
    bool do_test = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](int k = 1) { return i + k < argc; };
        if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
        else if (a == "--self-test") do_test = true;
        else if ((a == "-m" || a == "--sph") && need()) sph_path = argv[++i];
        else if ((a == "-w" || a == "--wav" || a == "--audio") && need()) wav_path = argv[++i];
        else if ((a == "-l" || a == "--lang") && need()) lang = argv[++i];
        else if (a == "--task" && need()) task = argv[++i];
        else if ((a == "-t" || a == "--threads") && need()) {
            const char *s = argv[++i];
            char *ep = nullptr;
            long v = std::strtol(s, &ep, 10);
            if (!*s || ep == s || *ep != '\0' || v < 1 || v > 256) {
                std::fprintf(stderr, "[ERROR] Invalid --threads (expected 1..256)\n");
                return 1;
            }
            threads = int(v);
        } else if (a == "--max-tokens" && need()) {
            const char *s = argv[++i];
            char *ep = nullptr;
            long v = std::strtol(s, &ep, 10);
            if (!*s || ep == s || *ep != '\0' || v < 1 || v > 448) {
                std::fprintf(stderr, "[ERROR] Invalid --max-tokens (expected 1..448)\n");
                return 1;
            }
            max_tokens = int(v);
        } else if (a == "--no-pi0") pi0 = false;
        else if (a == "--experimental-silence-split") exp_split = true;
        else if (a == "--out" && need()) out_path = argv[++i];
        else if (a == "--srt" && need()) srt_path = argv[++i];
        else if (a == "--json" && need()) json_path = argv[++i];
        else {
            std::fprintf(stderr, "[ERROR] Unknown or incomplete option: %s\n", a.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }
    if (do_test) {
#if defined(__APPLE__) && defined(CUCKOO_USE_ACCELERATE)
        ::setenv("VECLIB_MAXIMUM_THREADS", "2", 1);
#endif
        return run_unit_tests();
    }
    if (task != "transcribe" && task != "translate") {
        std::fprintf(stderr, "[ERROR] Invalid --task %s (expected transcribe or translate)\n", task.c_str());
        return 1;
    }
    std::string norm_lang;
    if (!cuckoo_whisper::normalize_language(lang, norm_lang)) {
        std::fprintf(stderr, "[ERROR] Unsupported language: %s\n", lang.c_str());
        return 1;
    }
    if (threads <= 0) {
        int hw = int(std::thread::hardware_concurrency());
        threads = std::max(2, std::min(8, hw > 0 ? hw : 4));
    }
#if defined(__APPLE__) && defined(CUCKOO_USE_ACCELERATE)
    std::string vt = std::to_string(threads);
    ::setenv("VECLIB_MAXIMUM_THREADS", vt.c_str(), 1);
#endif
    if (sph_path.empty() || wav_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    WhisperCPUModel m;
    std::string err;
    if (!m.load(sph_path, threads, err)) {
        std::fprintf(stderr, "[ERROR] %s\n", err.c_str());
        return 1;
    }
    double t_load = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    auto res = m.transcribe_wav(wav_path, lang, task, pi0, max_tokens, exp_split);
    if (!res.ok) {
        std::fprintf(stderr, "[ERROR] %s\n", res.error.c_str());
        return 1;
    }
    std::printf("[CPU-SPH %s | threads=%d | lang=%s | load=%.1fms | enc=%.1fms | dec=%.1fms | pi0=%d]\n%s\n",
                cuckoo::simd_backend_name(), threads, res.language.c_str(), t_load, res.t_enc_ms, res.t_dec_ms, int(pi0), res.text.c_str());
    std::string io_err;
    if (!out_path.empty() && !write_text_file(out_path, res.text + "\n", io_err)) {
        std::fprintf(stderr, "[ERROR] %s\n", io_err.c_str());
        return 1;
    }
    if (!srt_path.empty() && !write_text_file(srt_path, cuckoo_whisper::format_srt(res.segments), io_err)) {
        std::fprintf(stderr, "[ERROR] %s\n", io_err.c_str());
        return 1;
    }
    if (!json_path.empty() && !write_text_file(json_path, cuckoo_whisper::format_result_json(res, task), io_err)) {
        std::fprintf(stderr, "[ERROR] %s\n", io_err.c_str());
        return 1;
    }
    return 0;
}
