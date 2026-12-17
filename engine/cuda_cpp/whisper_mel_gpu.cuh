/*
 * whisper_mel_gpu.cuh - Single-clip and batched GPU Hann-400 STFT + 128-Mel log-norm kernels
 * ==========================================================================================
 * Preserves the exact Whisper mel invariant: log10 max is reduced strictly over each clip's
 * active frames `[0 .. n_frames[b])`, and trailing positions beyond `n_frames[b]` are exact 0.0h.
 */
#pragma once

#include "whisper_kernels_quant.cuh"

namespace cuckoo_cuda {

/** Single-clip STFT power spectrum on GPU: raw wav[n_wav] -> reflect pad + Hann(400) -> mags[n_frames, 201]. */
__global__ void stft_power_400_kernel(
    const float *__restrict__ wav,
    int n_wav,
    const float *__restrict__ hann,
    const float *__restrict__ dft_cos,
    const float *__restrict__ dft_sin,
    float *__restrict__ mags_out,
    int n_frames
) {
    const int t = blockIdx.x;
    if (t >= n_frames) return;
    constexpr int N_FFT = 400;
    constexpr int HOP = 160;
    constexpr int PAD = 200;

    __shared__ float sxw[N_FFT];
    const int tid = threadIdx.x;
    for (int n = tid; n < N_FFT; n += blockDim.x) {
        const int p_idx = t * HOP + n;
        int w_idx;
        if (p_idx < PAD) {
            w_idx = min(n_wav - 1, PAD - p_idx);
        } else if (p_idx < PAD + n_wav) {
            w_idx = p_idx - PAD;
        } else {
            const int r = p_idx - (PAD + n_wav);
            w_idx = (n_wav >= r + 2) ? (n_wav - 2 - r) : 0;
        }
        sxw[n] = __ldg(&wav[w_idx]) * __ldg(&hann[n]);
    }
    __syncthreads();

    if (tid <= 200) {
        const float *ck = dft_cos + tid * N_FFT;
        const float *sk = dft_sin + tid * N_FFT;
        float re = 0.0f, im = 0.0f;
        #pragma unroll 4
        for (int n = 0; n < N_FFT; ++n) {
            const float x = sxw[n];
            re += x * __ldg(&ck[n]);
            im += x * __ldg(&sk[n]);
        }
        mags_out[int64_t(t) * 201 + tid] = re * re + im * im;
    }
}

__global__ void init_i32_kernel(int *ptr, int val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *ptr = val;
}

__global__ void init_i32_array_kernel(int *ptr, int n, int val) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) ptr[idx] = val;
}

/** Log10 + global max reduction (exact IEEE ordered atomicMax across negative and positive floats). */
__global__ void log10_reduce_max_kernel(float *__restrict__ mel_f32, int n_elems, int *__restrict__ max_bits_out) {
    __shared__ float smem[8];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int stride = gridDim.x * blockDim.x;
    float lmax = -FLT_MAX;
    for (int idx = blockIdx.x * blockDim.x + tid; idx < n_elems; idx += stride) {
        float lv = log10f(fmaxf(mel_f32[idx], 1e-10f));
        mel_f32[idx] = lv;
        lmax = fmaxf(lmax, lv);
    }
    lmax = warp_max32(lmax);
    if (lane == 0) smem[warp] = lmax;
    __syncthreads();
    if (tid == 0) {
        float bmax = -FLT_MAX;
        for (int i = 0; i < (blockDim.x >> 5); ++i) bmax = fmaxf(bmax, smem[i]);
        const uint32_t u = __float_as_uint(bmax);
        const int mag = int(u & 0x7FFFFFFFu);
        const int ordered = (u & 0x80000000u) ? -mag : mag;
        atomicMax(max_bits_out, ordered);
    }
}

__global__ void mel_norm_to_f16_kernel(
    const float *__restrict__ mel_f32,
    const int *__restrict__ max_bits_in,
    half *__restrict__ mel_out,
    int n_active_elems,
    int total_elems
) {
    const int ordered = *max_bits_in;
    const uint32_t u = (ordered < 0) ? (0x80000000u | uint32_t(-ordered)) : uint32_t(ordered);
    const float floor_v = __uint_as_float(u) - 8.0f;
    const int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_elems; idx += stride) {
        if (idx < n_active_elems) {
            float v = (fmaxf(__ldg(&mel_f32[idx]), floor_v) + 4.0f) * 0.25f;
            mel_out[idx] = __float2half(v);
        } else {
            mel_out[idx] = __float2half(0.0f);
        }
    }
}

/**
 * Batched STFT power spectrum (`grid = total_frames`, `block = 256`):
 * Processes all active frames across `B_enc` clips in a single launch using `(frame_clip, frame_local_t)`.
 */
__global__ void stft_power_400_batch_kernel(
    const float *__restrict__ wav_cat,
    const int32_t *__restrict__ wav_off,
    const int32_t *__restrict__ wav_len,
    const int32_t *__restrict__ frame_clip,
    const int32_t *__restrict__ frame_local_t,
    const float *__restrict__ hann,
    const float *__restrict__ dft_cos,
    const float *__restrict__ dft_sin,
    float *__restrict__ mags_out,
    int total_frames
) {
    const int g = blockIdx.x;
    if (g >= total_frames) return;
    const int b = __ldg(&frame_clip[g]);
    const int t = __ldg(&frame_local_t[g]);
    const int n_wav = __ldg(&wav_len[b]);
    const float *wav = wav_cat + __ldg(&wav_off[b]);

    constexpr int N_FFT = 400;
    constexpr int HOP = 160;
    constexpr int PAD = 200;

    __shared__ float sxw[N_FFT];
    const int tid = threadIdx.x;
    for (int n = tid; n < N_FFT; n += blockDim.x) {
        const int p_idx = t * HOP + n;
        int w_idx;
        if (p_idx < PAD) {
            w_idx = min(n_wav - 1, PAD - p_idx);
        } else if (p_idx < PAD + n_wav) {
            w_idx = p_idx - PAD;
        } else {
            const int r = p_idx - (PAD + n_wav);
            w_idx = (n_wav >= r + 2) ? (n_wav - 2 - r) : 0;
        }
        sxw[n] = __ldg(&wav[w_idx]) * __ldg(&hann[n]);
    }
    __syncthreads();

    if (tid <= 200) {
        const float *ck = dft_cos + tid * N_FFT;
        const float *sk = dft_sin + tid * N_FFT;
        float re = 0.0f, im = 0.0f;
        #pragma unroll 4
        for (int n = 0; n < N_FFT; ++n) {
            const float x = sxw[n];
            re += x * __ldg(&ck[n]);
            im += x * __ldg(&sk[n]);
        }
        mags_out[int64_t(g) * 201 + tid] = re * re + im * im;
    }
}

/** Per-clip Log10 + max reduction (`grid = (blocks_per_clip, B_enc)`, `block = 256`). */
__global__ void log10_reduce_max_batch_kernel(
    float *__restrict__ mel_f32_cat,
    const int32_t *__restrict__ mel_frame_off,
    const int32_t *__restrict__ mel_nframes,
    int *__restrict__ max_bits_out,
    int B_enc
) {
    const int b = blockIdx.y;
    if (b >= B_enc) return;
    const int n_elems = __ldg(&mel_nframes[b]) * 128;
    if (n_elems <= 0) return;
    float *mel_b = mel_f32_cat + int64_t(__ldg(&mel_frame_off[b])) * 128;

    __shared__ float smem[8];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int stride = gridDim.x * blockDim.x;
    float lmax = -FLT_MAX;
    for (int idx = blockIdx.x * blockDim.x + tid; idx < n_elems; idx += stride) {
        float lv = log10f(fmaxf(mel_b[idx], 1e-10f));
        mel_b[idx] = lv;
        lmax = fmaxf(lmax, lv);
    }
    lmax = warp_max32(lmax);
    if (lane == 0) smem[warp] = lmax;
    __syncthreads();
    if (tid == 0) {
        float bmax = -FLT_MAX;
        for (int i = 0; i < (blockDim.x >> 5); ++i) bmax = fmaxf(bmax, smem[i]);
        const uint32_t u = __float_as_uint(bmax);
        const int mag = int(u & 0x7FFFFFFFu);
        const int ordered = (u & 0x80000000u) ? -mag : mag;
        atomicMax(&max_bits_out[b], ordered);
    }
}

/** Per-clip Mel normalization into dense `[B_enc, T_mel_stride, 128]` with strict 0.0h tail padding. */
__global__ void mel_norm_to_f16_batch_kernel(
    const float *__restrict__ mel_f32_cat,
    const int32_t *__restrict__ mel_frame_off,
    const int32_t *__restrict__ mel_nframes,
    const int *__restrict__ max_bits_in,
    half *__restrict__ mel_out, // [B_enc, T_mel_stride, 128]
    int B_enc,
    int T_mel_stride
) {
    const int b = blockIdx.y;
    if (b >= B_enc) return;
    const int n_act_elems = __ldg(&mel_nframes[b]) * 128;
    const int total_elems = T_mel_stride * 128;
    const float *mel_in = mel_f32_cat + int64_t(__ldg(&mel_frame_off[b])) * 128;
    half *mel_dst = mel_out + int64_t(b) * total_elems;

    const int ordered = __ldg(&max_bits_in[b]);
    const uint32_t u = (ordered < 0) ? (0x80000000u | uint32_t(-ordered)) : uint32_t(ordered);
    const float floor_v = __uint_as_float(u) - 8.0f;

    const int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_elems; idx += stride) {
        if (idx < n_act_elems) {
            float v = (fmaxf(__ldg(&mel_in[idx]), floor_v) + 4.0f) * 0.25f;
            mel_dst[idx] = __float2half(v);
        } else {
            mel_dst[idx] = __float2half(0.0f);
        }
    }
}

} // namespace cuckoo_cuda
