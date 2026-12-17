/*
 * cuckoo_cuda_api.h - Pure C / C++17 interface for the native Whisper-Large-v3 Cuckoo CUDA engine
 * =================================================================================================
 * Exposes both a C++17 convenience API and a C ABI (`libcuckoo_whisper_cuda.so`) so CLI binaries
 * and lightweight Python callers (`ctypes`) can run single-clip CUDA Graph and batched GPU
 * inference without importing PyTorch, Triton, or any heavyweight Python runtime.
 */
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#  ifdef CUCKOO_CUDA_BUILD_SHARED
#    define CUCKOO_CUDA_API __declspec(dllexport)
#  else
#    define CUCKOO_CUDA_API
#  endif
#else
#  define CUCKOO_CUDA_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CuckooCudaHandle CuckooCudaHandle;

/** Weight-free on-device verification of all custom CUDA/cuBLAS/Graph/Batch kernels. Returns 0 on pass. */
CUCKOO_CUDA_API int cuckoo_cuda_self_test(int device_id, char *report_buf, size_t report_buf_sz);

/** Create & load SPH3V30 model directly into contiguous CUDA arenas. Caller must free with cuckoo_cuda_destroy(). */
CUCKOO_CUDA_API int cuckoo_cuda_create(
    const char *sph_path,
    int device_id,
    CuckooCudaHandle **out_handle,
    char *err_buf,
    size_t err_buf_sz
);

CUCKOO_CUDA_API void cuckoo_cuda_destroy(CuckooCudaHandle *handle);

/** Query model load time (seconds) and peak allocated GPU memory metrics. */
CUCKOO_CUDA_API void cuckoo_cuda_get_stats(
    const CuckooCudaHandle *handle,
    double *out_load_s,
    double *out_weights_vram_gib,
    double *out_runtime_vram_gib
);

/**
 * Transcribe or translate a WAV file (16kHz mono PCM16/F32) and return heap-allocated JSON result
 * (caller must free returned string via cuckoo_cuda_free_str()).
 */
CUCKOO_CUDA_API int cuckoo_cuda_transcribe_wav_json(
    CuckooCudaHandle *handle,
    const char *wav_path,
    const char *lang,
    const char *task,
    int use_pi0,
    int max_tokens,
    int experimental_silence_split,
    char **out_json_str,
    char *err_buf,
    size_t err_buf_sz
);

/** Transcribe or translate raw 16kHz mono float32 PCM samples and return heap-allocated JSON string. */
CUCKOO_CUDA_API int cuckoo_cuda_transcribe_pcm_json(
    CuckooCudaHandle *handle,
    const float *samples,
    size_t n_samples,
    const char *lang,
    const char *task,
    int use_pi0,
    int max_tokens,
    int experimental_silence_split,
    char **out_json_str,
    char *err_buf,
    size_t err_buf_sz
);

/**
 * Transcribe or translate a batch of B raw 16kHz mono float32 PCM clips concatenated in `pcm_concat`
 * with monotonic slice boundaries `offsets[0..B]` (`offsets[0] == 0`, clip i is
 * `pcm_concat[offsets[i] .. offsets[i+1])`).
 *
 * - Synchronizes the CUDA stream before returning so wall-clock callers measure true end-to-end time.
 * - Sanitizes non-finite input samples (NaN/Inf -> 0.0f) before H2D upload.
 * - Automatically clamps encoder/decoder microbatch sizes to fit available GPU VRAM (`enc_batch_size <= 0`
 *   or `dec_batch_size <= 0` enables dynamic VRAM sizing up to 256/512 on H200 and safe caps on T4/L4).
 * - `strict_gemv`: 0 = fast TensorCore cublasGemmEx decoder path (default); 1 = row-independent batched GEMV.
 * - Returns a heap-allocated JSON array of B DecodeResult objects in original input order `0..B-1`
 *   (caller must free with `cuckoo_cuda_free_str()`).
 */
CUCKOO_CUDA_API int cuckoo_cuda_transcribe_pcm_batch_json(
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
    char **out_json_str,
    char *err_buf,
    size_t err_buf_sz
);

CUCKOO_CUDA_API void cuckoo_cuda_free_str(char *p);

#ifdef __cplusplus
}
#endif
