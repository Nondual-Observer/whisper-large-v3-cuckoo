/*
 * whisper_c_api.inl - Pure C ABI exports for Whisper-Large-v3 DOT-Cuckoo CUDA engine
 * ===================================================================================
 * Thread-safe wrappers around CuckooWhisperCUDA (all inference and stats queries acquire
 * `infer_mtx_`; raw PCM inputs are sanitized against NaN/Inf; JSON formatting is locale-invariant).
 */
#pragma once

#include "whisper_selftest.cuh"

struct CuckooCudaHandle {
    std::unique_ptr<cuckoo_cuda::CuckooWhisperCUDA> impl;
};

static int export_json_result(
    const cuckoo_whisper::DecodeResult &r,
    const std::string &task,
    double peak_gib,
    char **out_json_str,
    char *err_buf,
    size_t err_buf_sz
) {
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
    std::lock_guard<std::mutex> lk(handle->impl->infer_mtx_);
    if (out_load_s) *out_load_s = handle->impl->load_s;
    if (out_weights_vram_gib) *out_weights_vram_gib = double(handle->impl->weights_vram_bytes) / kGiB;
    if (out_runtime_vram_gib) *out_runtime_vram_gib = double(handle->impl->peak_vram_alloc_bytes) / kGiB;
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
        double pk = 0.0;
        {
            std::lock_guard<std::mutex> lk(handle->impl->infer_mtx_);
            pk = double(handle->impl->peak_vram_alloc_bytes) / (1024.0 * 1024.0 * 1024.0);
        }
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
        std::vector<float> wav(n_samples, 0.0f);
        for (size_t i = 0; i < n_samples; ++i) {
            float v = samples[i];
            wav[i] = std::isfinite(v) ? v : 0.0f;
        }
        auto r = handle->impl->transcribe_pcm(wav, s_lang, s_task, use_pi0 != 0, max_tokens, experimental_silence_split != 0);
        double pk = 0.0;
        {
            std::lock_guard<std::mutex> lk(handle->impl->infer_mtx_);
            pk = double(handle->impl->peak_vram_alloc_bytes) / (1024.0 * 1024.0 * 1024.0);
        }
        return export_json_result(r, s_task, pk, out_json_str, err_buf, err_buf_sz);
    } catch (const std::exception &e) {
        cuckoo_cuda::set_err(err_buf, err_buf_sz, std::string("Exception: ") + e.what());
        return 1;
    } catch (...) {
        cuckoo_cuda::set_err(err_buf, err_buf_sz, "Unknown exception in cuckoo_cuda_transcribe_pcm_json");
        return 1;
    }
}

int cuckoo_cuda_transcribe_pcm_batch_json(
    CuckooCudaHandle *handle,
    const float *pcm_concat,
    const size_t *offsets,
    size_t batch_size,
    const char *lang,
    const char *task,
    int use_pi0,
    int max_tokens,
    int enc_batch_size,
    int dec_batch_size,
    int strict_gemv,
    char **out_json_array_str,
    char *err_buf,
    size_t err_buf_sz
) {
    if (!handle || !handle->impl || !out_json_array_str) {
        cuckoo_cuda::set_err(err_buf, err_buf_sz, "Null argument to cuckoo_cuda_transcribe_pcm_batch_json");
        return 1;
    }
    try {
        std::string s_lang = lang ? lang : "auto";
        std::string s_task = task ? task : "transcribe";
        std::vector<cuckoo_whisper::DecodeResult> results;
        std::string err;
        if (!handle->impl->transcribe_pcm_batch(
                pcm_concat, offsets, batch_size, s_lang, s_task,
                use_pi0 != 0, max_tokens, enc_batch_size, dec_batch_size, strict_gemv != 0,
                results, err)) {
            cuckoo_cuda::set_err(err_buf, err_buf_sz, err);
            return 1;
        }
        double pk = 0.0;
        {
            std::lock_guard<std::mutex> lk(handle->impl->infer_mtx_);
            pk = double(handle->impl->peak_vram_alloc_bytes) / (1024.0 * 1024.0 * 1024.0);
        }
        std::string out_js;
        out_js.reserve(results.size() * 256 + 16);
        out_js.push_back('[');
        for (size_t i = 0; i < results.size(); ++i) {
            if (i > 0) out_js.push_back(',');
            out_js += cuckoo_whisper::format_result_json(results[i], s_task, pk);
        }
        out_js.push_back(']');
        char *mem = static_cast<char *>(std::malloc(out_js.size() + 1));
        if (!mem) {
            cuckoo_cuda::set_err(err_buf, err_buf_sz, "Out of host memory");
            return 1;
        }
        std::memcpy(mem, out_js.data(), out_js.size() + 1);
        *out_json_array_str = mem;
        return 0;
    } catch (const std::exception &e) {
        cuckoo_cuda::set_err(err_buf, err_buf_sz, std::string("Exception: ") + e.what());
        return 1;
    } catch (...) {
        cuckoo_cuda::set_err(err_buf, err_buf_sz, "Unknown exception in cuckoo_cuda_transcribe_pcm_batch_json");
        return 1;
    }
}

void cuckoo_cuda_free_str(char *p) {
    std::free(p);
}

} // extern "C"
