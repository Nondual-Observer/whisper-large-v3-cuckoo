/*
 * main_whisper_cuda.cpp - Zero-Python C++17 / CUDA CLI for Whisper-Large-v3 Cuckoo (SPH3V30 v3)
 * ============================================================================================
 * Usage:
 *   cuckoo_whisper_cuda --self-test [--device N]
 *   cuckoo_whisper_cuda -m <model.sph> -w <16k_mono.wav> [-w <wav2.wav> ...]
 *                       [-l auto|en|ru|...] [--task transcribe|translate] [--max-tokens N]
 *                       [--no-pi0] [--enc-batch N] [--dec-batch N] [--strict-gemv]
 *                       [--out text.txt] [--srt sub.srt] [--json out.json]
 */

#include "cuckoo_cuda_api.h"
#include "../cpu_cpp/cuckoo_whisper_common.hpp"

#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static void print_usage(const char *prog) {
    std::fprintf(stderr,
                 "Usage: %s --self-test [--device N] | -m/--sph <model.sph> -w/--audio <16k_mono.wav> [-w <wav2> ...] "
                 "[-l/--lang auto|en|ru|...] [--task transcribe|translate] [--max-tokens N] "
                 "[--no-pi0] [--enc-batch N] [--dec-batch N] [--strict-gemv] "
                 "[--experimental-silence-split] [--out file] [--srt file] [--json file]\n",
                 prog);
}

static bool write_text_file(const std::string &path, const std::string &content, std::string &err) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
        err = "Failed to open output file: " + path;
        return false;
    }
    ofs.write(content.data(), std::streamsize(content.size()));
    if (!ofs) {
        err = "Failed writing output file: " + path;
        return false;
    }
    return true;
}

static bool parse_nonneg_int(const char *s, int lo, int hi, int &out) {
    if (!s || !*s) return false;
    char *ep = nullptr;
    long v = std::strtol(s, &ep, 10);
    if (ep == s || *ep != '\0' || v < lo || v > hi) return false;
    out = int(v);
    return true;
}

int main(int argc, char **argv) {
    std::string sph_path, lang = "auto", task = "transcribe";
    std::vector<std::string> wav_paths;
    std::string out_path, srt_path, json_path;
    int device_id = 0;
    int max_tokens = 224;
    int enc_batch = 0;
    int dec_batch = 0;
    bool strict_gemv = false;
    bool force_batch = false;
    bool pi0 = true;
    bool exp_split = false;
    bool do_test = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](int k = 1) { return i + k < argc; };
        if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
        else if (a == "--self-test") do_test = true;
        else if ((a == "-m" || a == "--sph") && need()) sph_path = argv[++i];
        else if ((a == "-w" || a == "--wav" || a == "--audio") && need()) wav_paths.emplace_back(argv[++i]);
        else if ((a == "-l" || a == "--lang") && need()) lang = argv[++i];
        else if (a == "--task" && need()) task = argv[++i];
        else if ((a == "-d" || a == "--device") && need()) {
            std::string dv = argv[++i];
            if (dv.rfind("cuda:", 0) == 0) dv = dv.substr(5);
            if (dv != "cuda" && dv != "auto") {
                if (!parse_nonneg_int(dv.c_str(), 0, 63, device_id)) {
                    std::fprintf(stderr, "[ERROR] Invalid --device (expected 0..63)\n");
                    return 1;
                }
            }
        } else if (a == "--max-tokens" && need()) {
            if (!parse_nonneg_int(argv[++i], 1, 448, max_tokens)) {
                std::fprintf(stderr, "[ERROR] Invalid --max-tokens (expected 1..448)\n");
                return 1;
            }
        } else if (a == "--enc-batch" && need()) {
            if (!parse_nonneg_int(argv[++i], 0, 2048, enc_batch)) {
                std::fprintf(stderr, "[ERROR] Invalid --enc-batch (expected 0..2048)\n");
                return 1;
            }
            force_batch = true;
        } else if (a == "--dec-batch" && need()) {
            if (!parse_nonneg_int(argv[++i], 0, 4096, dec_batch)) {
                std::fprintf(stderr, "[ERROR] Invalid --dec-batch (expected 0..4096)\n");
                return 1;
            }
            force_batch = true;
        } else if (a == "--strict-gemv") {
            strict_gemv = true;
            force_batch = true;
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
        char rep[1024] = {};
        int rc = cuckoo_cuda_self_test(device_id, rep, sizeof(rep));
        std::printf("%s\n", rep);
        return rc;
    }

    if (max_tokens < 1) {
        std::fprintf(stderr, "[ERROR] --max-tokens must be >= 1\n");
        return 1;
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
    if (sph_path.empty() || wav_paths.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    CuckooCudaHandle *handle = nullptr;
    char err_buf[1024] = {};
    if (cuckoo_cuda_create(sph_path.c_str(), device_id, &handle, err_buf, sizeof(err_buf)) != 0) {
        std::fprintf(stderr, "[ERROR] %s\n", err_buf);
        return 1;
    }

    double load_s = 0.0, weights_gib = 0.0, peak_gib = 0.0;

    // Batched path when multiple -w files or explicit batch flags are passed
    if (wav_paths.size() > 1 || force_batch) {
        std::vector<float> pcm_concat;
        std::vector<size_t> offsets;
        offsets.reserve(wav_paths.size() + 1);
        offsets.push_back(0);
        for (const std::string &wp : wav_paths) {
            std::vector<float> w;
            std::string werr;
            if (!cuckoo_whisper::read_wav_16k_mono(wp, w, werr)) {
                std::fprintf(stderr, "[ERROR] %s\n", werr.c_str());
                cuckoo_cuda_destroy(handle);
                return 1;
            }
            pcm_concat.insert(pcm_concat.end(), w.begin(), w.end());
            offsets.push_back(pcm_concat.size());
        }
        char *json_arr = nullptr;
        int rc = cuckoo_cuda_transcribe_pcm_batch_json(
            handle, pcm_concat.empty() ? nullptr : pcm_concat.data(), offsets.data(), wav_paths.size(),
            lang.c_str(), task.c_str(), int(pi0), max_tokens, enc_batch, dec_batch, int(strict_gemv),
            &json_arr, err_buf, sizeof(err_buf));
        cuckoo_cuda_get_stats(handle, &load_s, &weights_gib, &peak_gib);
        if (rc != 0 || !json_arr) {
            std::fprintf(stderr, "[ERROR] %s\n", err_buf);
            cuckoo_cuda_free_str(json_arr);
            cuckoo_cuda_destroy(handle);
            return 1;
        }
        std::string js(json_arr);
        cuckoo_cuda_free_str(json_arr);
        cuckoo_cuda_destroy(handle);

        cuckoo::JVal parsed;
        if (!cuckoo::parse_json(js.data(), js.size(), parsed) || parsed.type != cuckoo::JVal::J_ARR) {
            std::fprintf(stderr, "[ERROR] Internal batch JSON formatting error\n");
            return 1;
        }
        std::string all_txt;
        for (size_t i = 0; i < parsed.arr.size(); ++i) {
            const auto &obj = parsed.arr[i];
            std::string text = obj.at("text").as_str();
            std::string det_lang = obj.at("language").as_str();
            if (det_lang.empty()) det_lang = "en";
            double dur_s = obj.at("duration_s").as_f64(0.0);
            double enc_ms = obj.at("t_enc_ms").as_f64(0.0);
            double dec_ms = obj.at("t_dec_ms").as_f64(0.0);
            std::printf(
                "[CUDA-CPP-BATCH idx=%zu/%zu device=%d load=%.3fs w_vram=%.3fGiB alloc_vram=%.3fGiB lang=%s dur=%.3fs enc=%.2fms dec=%.2fms pi0=%d strict=%d] %s\n",
                i, parsed.arr.size(), device_id, load_s, weights_gib, peak_gib,
                det_lang.c_str(), dur_s, enc_ms, dec_ms, int(pi0), int(strict_gemv), text.c_str());
            if (i > 0) all_txt += "\n";
            all_txt += text;
        }
        std::string io_err;
        if (!out_path.empty() && !write_text_file(out_path, all_txt + "\n", io_err)) {
            std::fprintf(stderr, "[ERROR] %s\n", io_err.c_str());
            return 1;
        }
        if (!json_path.empty() && !write_text_file(json_path, js, io_err)) {
            std::fprintf(stderr, "[ERROR] %s\n", io_err.c_str());
            return 1;
        }
        return 0;
    }

    char *json_ptr = nullptr;
    int rc = cuckoo_cuda_transcribe_wav_json(
        handle, wav_paths[0].c_str(), lang.c_str(), task.c_str(),
        int(pi0), max_tokens, int(exp_split),
        &json_ptr, err_buf, sizeof(err_buf));
    cuckoo_cuda_get_stats(handle, &load_s, &weights_gib, &peak_gib);

    if (rc != 0 || !json_ptr) {
        std::fprintf(stderr, "[ERROR] %s\n", err_buf);
        cuckoo_cuda_free_str(json_ptr);
        cuckoo_cuda_destroy(handle);
        return 1;
    }

    std::string json_str(json_ptr);
    cuckoo_cuda_free_str(json_ptr);
    cuckoo_cuda_destroy(handle);

    cuckoo::JVal parsed;
    if (!cuckoo::parse_json(json_str.data(), json_str.size(), parsed) || parsed.type != cuckoo::JVal::J_OBJ) {
        std::fprintf(stderr, "[ERROR] Internal JSON formatting error\n");
        return 1;
    }
    std::string text = parsed.at("text").as_str();
    std::string det_lang = parsed.at("language").as_str();
    if (det_lang.empty()) det_lang = "en";
    double dur_s = parsed.at("duration_s").as_f64(0.0);
    double enc_ms = parsed.at("t_enc_ms").as_f64(0.0);
    double dec_ms = parsed.at("t_dec_ms").as_f64(0.0);

    std::printf(
        "[CUDA-CPP device=%d load=%.3fs w_vram=%.3fGiB alloc_vram=%.3fGiB lang=%s dur=%.3fs enc=%.2fms dec=%.2fms pi0=%d] %s\n",
        device_id, load_s, weights_gib, peak_gib, det_lang.c_str(), dur_s, enc_ms, dec_ms, int(pi0), text.c_str());

    std::string io_err;
    if (!out_path.empty() && !write_text_file(out_path, text + "\n", io_err)) {
        std::fprintf(stderr, "[ERROR] %s\n", io_err.c_str());
        return 1;
    }
    if (!srt_path.empty()) {
        std::vector<cuckoo_whisper::WhisperSegment> segs;
        const cuckoo::JVal &jsegs = parsed.at("segments");
        if (jsegs.type == cuckoo::JVal::J_ARR) {
            for (const auto &js : jsegs.arr) {
                segs.push_back({js.at("start").as_f64(0.0), js.at("end").as_f64(0.0), js.at("text").as_str()});
            }
        }
        if (!write_text_file(srt_path, cuckoo_whisper::format_srt(segs), io_err)) {
            std::fprintf(stderr, "[ERROR] %s\n", io_err.c_str());
            return 1;
        }
    }
    if (!json_path.empty() && !write_text_file(json_path, json_str, io_err)) {
        std::fprintf(stderr, "[ERROR] %s\n", io_err.c_str());
        return 1;
    }
    return 0;
}
