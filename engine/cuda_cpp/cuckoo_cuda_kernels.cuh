/*
 * cuckoo_cuda_kernels.cuh - Umbrella header for Whisper-Large-v3 Cuckoo CUDA kernels (v1.4.0)
 * ============================================================================================
 * Modular split:
 *   - whisper_kernels_quant.cuh : warp FWHT-64, Q4/Q8 dequant, LayerNorm, Embeddings, single+batch GEMV
 *   - whisper_mel_gpu.cuh       : single+batched GPU Hann-400 STFT + 128-Mel normalization
 *   - whisper_kernels_attn.cuh  : single+batched Conv1d, Pi0, Attention, on-GPU Whisper logit filtering
 */
#pragma once

#include "whisper_kernels_quant.cuh"
#include "whisper_mel_gpu.cuh"
#include "whisper_kernels_attn.cuh"
