/*
 * cuckoo_whisper_cuda.cu - Native C++17 + CUDA Whisper-Large-v3 DOT-Cuckoo Engine (v1.4.0)
 * =========================================================================================
 * Copyright (c) 2026 Igor M. Zhuk. Non-Commercial Research License (no patent license granted).
 *
 * Modular translation unit layout (zero monolithic spaghetti):
 *   - whisper_cuda_arena.hpp   : GPU arenas, weight descriptors, batch workspace layout
 *   - whisper_kernels_quant.cuh: Warp FWHT-64, Q4/Q8 dequant, single + strict batched GEMV, LN/GELU/Embed
 *   - whisper_mel_gpu.cuh      : Single-clip & batched GPU Hann-400 STFT + 128-Mel normalization
 *   - whisper_kernels_attn.cuh : Batched Conv1d/Pi_0, masked Encoder Softmax, Decoder Self/Cross-Attn, GPU greedy filter
 *   - whisper_engine.cuh       : CuckooWhisperCUDA class (B=1 CUDA Graph + dynamic B=128..512 batched GPU pipeline)
 *   - whisper_weights.cuh      : SPH3 container loader, planar-32 Q4/Q8 upload, Pi_0 silence vector precompute
 *   - whisper_selftest.cuh     : 32/32 weight-free CUDA kernel parity suite (with c_lut16 save/restore)
 *   - whisper_c_api.inl        : Pure C ABI exports (cuckoo_cuda_create, transcribe_wav/pcm/pcm_batch_json)
 */

#include "cuckoo_cuda_api.h"
#include "whisper_engine.cuh"
#include "whisper_weights.cuh"
#include "whisper_selftest.cuh"
#include "whisper_c_api.inl"
