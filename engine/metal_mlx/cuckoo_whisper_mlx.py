#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
engine/metal_mlx/cuckoo_whisper_mlx.py
================================================================================
Autonomous Apple Silicon (MLX / Metal) runtime for `whisper_large_v3_cuckoo.sph`.
Zero external HF weights, tokenizer files, `mlx-whisper`, `scipy`, or `numba`
needed at runtime: loads quantized tensors, FP16/FP32 stems, alignment_heads,
pi0_tail_importance, mel_filters_128, and multilingual.tiktoken directly from
the single SPH3V30 v3 container.

Features:
  - True Zero-Unpack Metal SIMD kernels for M=1 decode AND tiled `simdgroup_matrix`
    SRAM GEMM kernels for M>1 encoder & cross-KV prefill (1.16 GiB Metal peak,
    1.54 GiB total process peak).
  - Pre-transposed KV cache + fused `mx.fast.scaled_dot_product_attention`.
  - Automatic language detection (`--lang auto`), 100 languages, `transcribe` &
    `translate`, smart silence-valley chunking for long audio (> 30s), `.srt` /
    `.json` / `.txt` export, and weight-free `--self-test`.
================================================================================
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import struct
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import tiktoken

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from engine.vad import decode_audio_16k  # noqa: E402

SPH3_MAGIC = b"SPH3V30\0"
SAMPLE_RATE = 16000
N_FFT = 400
HOP_LENGTH = 160
CHUNK_SAMPLES = SAMPLE_RATE * 30

WHISPER_LANGUAGES: dict[str, str] = {
    "en": "english", "zh": "chinese", "de": "german", "es": "spanish", "ru": "russian",
    "ko": "korean", "fr": "french", "ja": "japanese", "pt": "portuguese", "tr": "turkish",
    "pl": "polish", "ca": "catalan", "nl": "dutch", "ar": "arabic", "sv": "swedish",
    "it": "italian", "id": "indonesian", "hi": "hindi", "fi": "finnish", "vi": "vietnamese",
    "he": "hebrew", "uk": "ukrainian", "el": "greek", "ms": "malay", "cs": "czech",
    "ro": "romanian", "da": "danish", "hu": "hungarian", "ta": "tamil", "no": "norwegian",
    "th": "thai", "ur": "urdu", "hr": "croatian", "bg": "bulgarian", "lt": "lithuanian",
    "la": "latin", "mi": "maori", "ml": "malayalam", "cy": "welsh", "sk": "slovak",
    "te": "telugu", "fa": "persian", "lv": "latvian", "bn": "bengali", "sr": "serbian",
    "az": "azerbaijani", "sl": "slovenian", "kn": "kannada", "et": "estonian", "mk": "macedonian",
    "br": "breton", "eu": "basque", "is": "icelandic", "hy": "armenian", "ne": "nepali",
    "mn": "mongolian", "bs": "bosnian", "kk": "kazakh", "sq": "albanian", "sw": "swahili",
    "gl": "galician", "mr": "marathi", "pa": "punjabi", "si": "sinhala", "km": "khmer",
    "sn": "shona", "yo": "yoruba", "so": "somali", "af": "afrikaans", "oc": "occitan",
    "ka": "georgian", "be": "belarusian", "tg": "tajik", "sd": "sindhi", "gu": "gujarati",
    "am": "amharic", "yi": "yiddish", "lo": "lao", "uz": "uzbek", "fo": "faroese",
    "ht": "haitian creole", "ps": "pashto", "tk": "turkmen", "nn": "nynorsk", "mt": "maltese",
    "sa": "sanskrit", "lb": "luxembourgish", "my": "myanmar", "bo": "tibetan", "tl": "tagalog",
    "mg": "malagasy", "as": "assamese", "tt": "tatar", "haw": "hawaiian", "ln": "lingala",
    "ha": "hausa", "ba": "bashkir", "jw": "javanese", "su": "sundanese", "yue": "cantonese",
}
TO_LANGUAGE_CODE: dict[str, str] = {
    **{name: code for code, name in WHISPER_LANGUAGES.items()},
    "burmese": "my", "valencian": "ca", "flemish": "nl", "haitian": "ht",
    "letzeburgesch": "lb", "pushto": "ps", "panjabi": "pa", "moldavian": "ro",
    "moldovan": "ro", "sinhalese": "si", "castilian": "es", "mandarin": "zh",
}


def normalize_language(lang: str | None) -> str | None:
    if lang is None:
        return None
    s = lang.strip().lower()
    if s in ("", "auto", "detect"):
        return None
    if s in WHISPER_LANGUAGES:
        return s
    if s in TO_LANGUAGE_CODE:
        return TO_LANGUAGE_CODE[s]
    raise ValueError(f"Unsupported language {lang!r}. Use 'auto' or a valid code like 'en', 'ru', 'de'.")


def format_srt_ts(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000.0)))
    hh = ms_total // 3600000
    mm = (ms_total % 3600000) // 60000
    ss = (ms_total % 60000) // 1000
    ms = ms_total % 1000
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"


def format_srt(segments: list[dict[str, Any]]) -> str:
    blocks = []
    idx = 1
    for seg in segments:
        txt = seg.get("text", "").strip()
        if not txt:
            continue
        blocks.append(f"{idx}\n{format_srt_ts(seg['start'])} --> {format_srt_ts(seg['end'])}\n{txt}")
        idx += 1
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def split_audio_30s(wav_np: np.ndarray, experimental_silence_split: bool = False) -> list[tuple[int, int]]:
    n = int(wav_np.shape[0])
    if n <= CHUNK_SAMPLES:
        return [(0, n)]
    if not experimental_silence_split:
        return [(pos, min(pos + CHUNK_SAMPLES, n)) for pos in range(0, n, CHUNK_SAMPLES)]
    return split_audio_smart_30s(wav_np)


def split_audio_smart_30s(wav_np: np.ndarray) -> list[tuple[int, int]]:
    n = int(wav_np.shape[0])
    if n <= CHUNK_SAMPLES:
        return [(0, n)]
    spans: list[tuple[int, int]] = []
    pos = 0
    min_step = SAMPLE_RATE * 20
    win = SAMPLE_RATE // 10
    while pos < n:
        rem = n - pos
        if rem <= CHUNK_SAMPLES:
            spans.append((pos, n))
            break
        search_start = pos + min_step
        search_end = pos + CHUNK_SAMPLES
        tail = wav_np[search_start:search_end]
        n_w = len(tail) // win
        if n_w >= 2:
            frames = tail[: n_w * win].reshape(n_w, win)
            energies = np.mean(frames * frames, axis=1)
            best_w = int(np.argmin(energies))
            cut = search_start + best_w * win + (win // 2)
        else:
            cut = search_end
        spans.append((pos, cut))
        pos = cut
    return spans


def load_audio_mono_16k_np(audio: str | Path | np.ndarray) -> np.ndarray:
    return decode_audio_16k(audio)


def _stft_mlx(x: mx.array, window: mx.array, nperseg: int = N_FFT, hop: int = HOP_LENGTH) -> mx.array:
    pad = nperseg // 2
    if x.size < pad + 2:
        x = mx.pad(x, [(0, pad + 2 - x.size)])
    prefix = x[1 : pad + 1][::-1]
    suffix = x[-(pad + 1) : -1][::-1]
    xp = mx.concatenate([prefix, x, suffix])
    t = (xp.size - nperseg + hop) // hop
    xs = mx.as_strided(xp, shape=[t, nperseg], strides=[hop, 1])
    return mx.fft.rfft(xs * window)


def _pad_or_trim_axis0(arr: mx.array, length: int = 3000) -> mx.array:
    if arr.shape[0] > length:
        return arr[:length]
    if arr.shape[0] < length:
        return mx.pad(arr, [(0, length - arr.shape[0]), (0, 0)])
    return arr


# Zero-Unpack Metal SIMD kernels for M == 1 (K_DIM % 256 == 0: 1280 and 5120)
_METAL_U4_M1_K256_SRC = """
    uint lane = thread_position_in_threadgroup.x;
    uint sy = thread_position_in_threadgroup.y;
    uint row = threadgroup_position_in_grid.x * 8u + sy;

    if (row < n_rows) {
        device const uint* w_row = w_u32 + (uint64_t)row * (K_DIM >> 3);
        device const half* g_row = gam + (uint64_t)row * (K_DIM >> 6);
        float acc = 0.0f;
        uint n_tiles = K_DIM >> 8;
        for (uint t = 0; t < n_tiles; ++t) {
            uint w = w_row[(t << 5) + lane];
            float sc = float(g_row[(t << 2) + (lane >> 3)]);
            uint xb = (t << 8) + (lane << 3);
            half4 x0 = *(device const half4*)(x_in + xb + 0);
            half4 x1 = *(device const half4*)(x_in + xb + 4);
            float p = 0.0f;
            p = fma(LUT[w & 15u], float(x0.x), p);
            p = fma(LUT[(w >> 4) & 15u], float(x0.y), p);
            p = fma(LUT[(w >> 8) & 15u], float(x0.z), p);
            p = fma(LUT[(w >> 12) & 15u], float(x0.w), p);
            p = fma(LUT[(w >> 16) & 15u], float(x1.x), p);
            p = fma(LUT[(w >> 20) & 15u], float(x1.y), p);
            p = fma(LUT[(w >> 24) & 15u], float(x1.z), p);
            p = fma(LUT[(w >> 28) & 15u], float(x1.w), p);
            acc = fma(p, sc, acc);
        }
        float v = simd_sum(acc);
        if (lane == 0u) {
            y_out[row] = half(v);
        }
    }
"""

_METAL_I8_M1_K256_SRC = """
    uint lane = thread_position_in_threadgroup.x;
    uint sy = thread_position_in_threadgroup.y;
    uint row = threadgroup_position_in_grid.x * 8u + sy;

    if (row < n_rows) {
        device const char4* w_row = (device const char4*)(w_i8 + (uint64_t)row * K_DIM);
        device const half* g_row = gam + (uint64_t)row * (K_DIM >> 6);
        float acc = 0.0f;
        uint n_tiles = K_DIM >> 8;
        for (uint t = 0; t < n_tiles; ++t) {
            uint w_off = (t << 6) + (lane << 1);
            char4 w0 = w_row[w_off + 0];
            char4 w1 = w_row[w_off + 1];
            float sc = float(g_row[(t << 2) + (lane >> 3)]) * (1.0f / 127.0f);
            uint xb = (t << 8) + (lane << 3);
            half4 x0 = *(device const half4*)(x_in + xb + 0);
            half4 x1 = *(device const half4*)(x_in + xb + 4);
            float p = 0.0f;
            p = fma(float(w0.x), float(x0.x), p);
            p = fma(float(w0.y), float(x0.y), p);
            p = fma(float(w0.z), float(x0.z), p);
            p = fma(float(w0.w), float(x0.w), p);
            p = fma(float(w1.x), float(x1.x), p);
            p = fma(float(w1.y), float(x1.y), p);
            p = fma(float(w1.z), float(x1.z), p);
            p = fma(float(w1.w), float(x1.w), p);
            acc = fma(p, sc, acc);
        }
        float v = simd_sum(acc);
        if (lane == 0u) {
            y_out[row] = half(v);
        }
    }
"""

# Zero-Unpack Tiled Metal simdgroup_matrix GEMM kernels for M > 1 (10 KiB union SRAM -> zero FP16 weight buffers)
_METAL_U4_GEMM_K64_SRC = """
    uint tid_x = thread_position_in_threadgroup.x;
    uint sg_id = thread_position_in_threadgroup.y;
    uint tid = sg_id * 32u + tid_x;

    uint m0 = threadgroup_position_in_grid.y * 64u;
    uint n0 = threadgroup_position_in_grid.x * 64u;

    threadgroup union {
        struct {
            half Xs[64][40];
            half Ws[64][40];
        } tiles;
        float OutF[32][64];
    } smem;

    uint sg_m = (sg_id >> 1) * 16u;
    uint sg_n = (sg_id & 1u) * 32u;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint n_ktiles = K_DIM >> 5;
    uint w_stride = K_DIM >> 3;
    uint g_stride = K_DIM >> 6;

    uint xr0 = tid >> 3;
    uint xc0 = (tid & 7u) << 2;
    uint wr  = tid >> 2;
    uint wc4 = tid & 3u;
    uint wk  = wc4 << 3;
    uint gn_w = n0 + wr;
    bool valid_w = (gn_w < R_dim);

    for (uint kt = 0; kt < n_ktiles; ++kt) {
        uint k_base = kt << 5;

        uint gm0 = m0 + xr0;
        if (gm0 < M_dim) {
            *(threadgroup half4*)(&smem.tiles.Xs[xr0][xc0]) = *(device const half4*)(x_in + (uint64_t)gm0 * K_DIM + k_base + xc0);
        } else {
            *(threadgroup half4*)(&smem.tiles.Xs[xr0][xc0]) = half4(0.0h);
        }
        uint gm1 = m0 + xr0 + 32u;
        if (gm1 < M_dim) {
            *(threadgroup half4*)(&smem.tiles.Xs[xr0 + 32u][xc0]) = *(device const half4*)(x_in + (uint64_t)gm1 * K_DIM + k_base + xc0);
        } else {
            *(threadgroup half4*)(&smem.tiles.Xs[xr0 + 32u][xc0]) = half4(0.0h);
        }

        if (valid_w) {
            uint w = w_u32[(uint64_t)gn_w * w_stride + (kt << 2) + wc4];
            half sc = gam[(uint64_t)gn_w * g_stride + (kt >> 1)];
            half4 v0 = half4(LUT_H[w & 15u], LUT_H[(w >> 4) & 15u], LUT_H[(w >> 8) & 15u], LUT_H[(w >> 12) & 15u]) * sc;
            half4 v1 = half4(LUT_H[(w >> 16) & 15u], LUT_H[(w >> 20) & 15u], LUT_H[(w >> 24) & 15u], LUT_H[(w >> 28) & 15u]) * sc;
            *(threadgroup half4*)(&smem.tiles.Ws[wr][wk + 0u]) = v0;
            *(threadgroup half4*)(&smem.tiles.Ws[wr][wk + 4u]) = v1;
        } else {
            *(threadgroup half4*)(&smem.tiles.Ws[wr][wk + 0u]) = half4(0.0h);
            *(threadgroup half4*)(&smem.tiles.Ws[wr][wk + 4u]) = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, a1;
            simdgroup_half8x8 b0, b1, b2, b3;
            simdgroup_load(a0, &smem.tiles.Xs[sg_m + 0u][ks], 40);
            simdgroup_load(a1, &smem.tiles.Xs[sg_m + 8u][ks], 40);
            simdgroup_load(b0, &smem.tiles.Ws[sg_n + 0u][ks], 40, ulong2(0, 0), true);
            simdgroup_load(b1, &smem.tiles.Ws[sg_n + 8u][ks], 40, ulong2(0, 0), true);
            simdgroup_load(b2, &smem.tiles.Ws[sg_n + 16u][ks], 40, ulong2(0, 0), true);
            simdgroup_load(b3, &smem.tiles.Ws[sg_n + 24u][ks], 40, ulong2(0, 0), true);

            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
            simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
            simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint half_pass = 0; half_pass < 2u; ++half_pass) {
        if ((sg_id >> 2) == half_pass) {
            uint lm = (sg_id & 2u) * 8u;
            simdgroup_store(acc00, &smem.OutF[lm + 0u][sg_n + 0u], 64);
            simdgroup_store(acc01, &smem.OutF[lm + 0u][sg_n + 8u], 64);
            simdgroup_store(acc02, &smem.OutF[lm + 0u][sg_n + 16u], 64);
            simdgroup_store(acc03, &smem.OutF[lm + 0u][sg_n + 24u], 64);
            simdgroup_store(acc10, &smem.OutF[lm + 8u][sg_n + 0u], 64);
            simdgroup_store(acc11, &smem.OutF[lm + 8u][sg_n + 8u], 64);
            simdgroup_store(acc12, &smem.OutF[lm + 8u][sg_n + 16u], 64);
            simdgroup_store(acc13, &smem.OutF[lm + 8u][sg_n + 24u], 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint m_off = m0 + half_pass * 32u;
        #pragma unroll
        for (uint it = 0; it < 8u; ++it) {
            uint idx = tid + it * 256u;
            uint rm = idx >> 6;
            uint rn = idx & 63u;
            uint gm = m_off + rm;
            uint gn = n0 + rn;
            if (gm < M_dim && gn < R_dim) {
                y_out[(uint64_t)gm * R_dim + gn] = half(smem.OutF[rm][rn]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_METAL_I8_GEMM_K64_SRC = """
    uint tid_x = thread_position_in_threadgroup.x;
    uint sg_id = thread_position_in_threadgroup.y;
    uint tid = sg_id * 32u + tid_x;

    uint m0 = threadgroup_position_in_grid.y * 64u;
    uint n0 = threadgroup_position_in_grid.x * 64u;

    threadgroup union {
        struct {
            half Xs[64][40];
            half Ws[64][40];
        } tiles;
        float OutF[32][64];
    } smem;

    uint sg_m = (sg_id >> 1) * 16u;
    uint sg_n = (sg_id & 1u) * 32u;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint n_ktiles = K_DIM >> 5;
    device const char4* w_c4 = (device const char4*)w_i8;
    uint c4_stride = K_DIM >> 2;
    uint g_stride = K_DIM >> 6;

    uint xr0 = tid >> 3;
    uint xc0 = (tid & 7u) << 2;
    uint wr  = tid >> 2;
    uint wc4 = tid & 3u;
    uint wk  = wc4 << 3;
    uint gn_w = n0 + wr;
    bool valid_w = (gn_w < R_dim);

    for (uint kt = 0; kt < n_ktiles; ++kt) {
        uint k_base = kt << 5;

        uint gm0 = m0 + xr0;
        if (gm0 < M_dim) {
            *(threadgroup half4*)(&smem.tiles.Xs[xr0][xc0]) = *(device const half4*)(x_in + (uint64_t)gm0 * K_DIM + k_base + xc0);
        } else {
            *(threadgroup half4*)(&smem.tiles.Xs[xr0][xc0]) = half4(0.0h);
        }
        uint gm1 = m0 + xr0 + 32u;
        if (gm1 < M_dim) {
            *(threadgroup half4*)(&smem.tiles.Xs[xr0 + 32u][xc0]) = *(device const half4*)(x_in + (uint64_t)gm1 * K_DIM + k_base + xc0);
        } else {
            *(threadgroup half4*)(&smem.tiles.Xs[xr0 + 32u][xc0]) = half4(0.0h);
        }

        if (valid_w) {
            uint base_c4 = (uint64_t)gn_w * c4_stride + (kt << 3) + (wc4 << 1);
            char4 q0 = w_c4[base_c4 + 0u];
            char4 q1 = w_c4[base_c4 + 1u];
            half sc = half(float(gam[(uint64_t)gn_w * g_stride + (kt >> 1)]) * (1.0f / 127.0f));
            *(threadgroup half4*)(&smem.tiles.Ws[wr][wk + 0u]) = half4(q0.x, q0.y, q0.z, q0.w) * sc;
            *(threadgroup half4*)(&smem.tiles.Ws[wr][wk + 4u]) = half4(q1.x, q1.y, q1.z, q1.w) * sc;
        } else {
            *(threadgroup half4*)(&smem.tiles.Ws[wr][wk + 0u]) = half4(0.0h);
            *(threadgroup half4*)(&smem.tiles.Ws[wr][wk + 4u]) = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, a1;
            simdgroup_half8x8 b0, b1, b2, b3;
            simdgroup_load(a0, &smem.tiles.Xs[sg_m + 0u][ks], 40);
            simdgroup_load(a1, &smem.tiles.Xs[sg_m + 8u][ks], 40);
            simdgroup_load(b0, &smem.tiles.Ws[sg_n + 0u][ks], 40, ulong2(0, 0), true);
            simdgroup_load(b1, &smem.tiles.Ws[sg_n + 8u][ks], 40, ulong2(0, 0), true);
            simdgroup_load(b2, &smem.tiles.Ws[sg_n + 16u][ks], 40, ulong2(0, 0), true);
            simdgroup_load(b3, &smem.tiles.Ws[sg_n + 24u][ks], 40, ulong2(0, 0), true);

            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
            simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
            simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint half_pass = 0; half_pass < 2u; ++half_pass) {
        if ((sg_id >> 2) == half_pass) {
            uint lm = (sg_id & 2u) * 8u;
            simdgroup_store(acc00, &smem.OutF[lm + 0u][sg_n + 0u], 64);
            simdgroup_store(acc01, &smem.OutF[lm + 0u][sg_n + 8u], 64);
            simdgroup_store(acc02, &smem.OutF[lm + 0u][sg_n + 16u], 64);
            simdgroup_store(acc03, &smem.OutF[lm + 0u][sg_n + 24u], 64);
            simdgroup_store(acc10, &smem.OutF[lm + 8u][sg_n + 0u], 64);
            simdgroup_store(acc11, &smem.OutF[lm + 8u][sg_n + 8u], 64);
            simdgroup_store(acc12, &smem.OutF[lm + 8u][sg_n + 16u], 64);
            simdgroup_store(acc13, &smem.OutF[lm + 8u][sg_n + 24u], 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint m_off = m0 + half_pass * 32u;
        #pragma unroll
        for (uint it = 0; it < 8u; ++it) {
            uint idx = tid + it * 256u;
            uint rm = idx >> 6;
            uint rn = idx & 63u;
            uint gm = m_off + rm;
            uint gn = n0 + rn;
            if (gm < M_dim && gn < R_dim) {
                y_out[(uint64_t)gm * R_dim + gn] = half(smem.OutF[rm][rn]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""


def make_h64_np() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    for _ in range(6):
        h = np.block([[h, h], [h, -h]]) / math.sqrt(2.0)
    return np.ascontiguousarray(h, dtype=np.float32)


def build_whisper_tiktoken_from_bytes(raw_bytes: bytes, num_languages: int = 100) -> tiktoken.Encoding:
    ranks: dict[bytes, int] = {}
    for line in raw_bytes.decode("utf-8").splitlines():
        if not line:
            continue
        tok_b64, rank_s = line.split()
        ranks[base64.b64decode(tok_b64)] = int(rank_s)
    n_vocab = len(ranks)
    specials: dict[str, int] = {}
    special_names = [
        "<|endoftext|>",
        "<|startoftranscript|>",
        *[f"<|{lang}|>" for lang in list(WHISPER_LANGUAGES.keys())[:num_languages]],
        "<|translate|>",
        "<|transcribe|>",
        "<|startoflm|>",
        "<|startofprev|>",
        "<|nospeech|>",
        "<|notimestamps|>",
        *[f"<|{i * 0.02:.2f}|>" for i in range(1501)],
    ]
    for tok in special_names:
        specials[tok] = n_vocab
        n_vocab += 1
    return tiktoken.Encoding(
        name="multilingual_sph",
        explicit_n_vocab=n_vocab,
        pat_str=r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
        mergeable_ranks=ranks,
        special_tokens=specials,
    )


def run_synthetic_kernel_self_test() -> dict[str, Any]:
    """Weight-free Metal kernel parity test against dense FP16 matmul."""
    rng = np.random.RandomState(20261209)
    s63_pos = np.array([0.04814, 0.14543, 0.24589, 0.35224, 0.46844, 0.60124, 0.76462, 1.00000], dtype=np.float32)
    lut16 = np.concatenate([-s63_pos[::-1], s63_pos]).tolist()
    lut_hdr = "constant float LUT[16] = {" + ", ".join(f"{v:.7f}f" for v in lut16) + "};\n"
    lut_gemm_hdr = (
        "#include <metal_simdgroup_matrix>\n"
        "constant half LUT_H[16] = {" + ", ".join(f"half({v:.7f}f)" for v in lut16) + "};\n"
    )
    lut_mx = mx.array(np.array(lut16, dtype=np.float16), dtype=mx.float16)
    shifts = mx.array([0, 4, 8, 12, 16, 20, 24, 28], dtype=mx.uint32)
    h64 = mx.array(make_h64_np(), dtype=mx.float16)

    out: dict[str, Any] = {}
    for kd, R in [(1280, 128), (5120, 64)]:
        ku = mx.fast.metal_kernel(
            name=f"test_u4_k{kd}",
            input_names=["x_in", "w_u32", "gam", "n_rows"],
            output_names=["y_out"],
            header=lut_hdr,
            source=_METAL_U4_M1_K256_SRC.replace("K_DIM", str(kd)),
        )
        ki = mx.fast.metal_kernel(
            name=f"test_i8_k{kd}",
            input_names=["x_in", "w_i8", "gam", "n_rows"],
            output_names=["y_out"],
            source=_METAL_I8_M1_K256_SRC.replace("K_DIM", str(kd)),
        )
        kug = mx.fast.metal_kernel(
            name=f"test_u4_gemm_k{kd}",
            input_names=["x_in", "w_u32", "gam", "M_dim", "R_dim"],
            output_names=["y_out"],
            header=lut_gemm_hdr,
            source=_METAL_U4_GEMM_K64_SRC.replace("K_DIM", str(kd)),
        )
        kig = mx.fast.metal_kernel(
            name=f"test_i8_gemm_k{kd}",
            input_names=["x_in", "w_i8", "gam", "M_dim", "R_dim"],
            output_names=["y_out"],
            header="#include <metal_simdgroup_matrix>\n",
            source=_METAL_I8_GEMM_K64_SRC.replace("K_DIM", str(kd)),
        )
        x = mx.array((rng.randn(1, kd) * 0.2).astype(np.float16))
        xr = (x.reshape(-1, 64) @ h64).reshape(1, kd)
        u_np = rng.randint(0, 2**32 - 1, size=(R, kd // 8), dtype=np.uint32)
        sc_np = (np.abs(rng.randn(R, kd // 64)) * 0.08 + 0.01).astype(np.float16)
        wu = mx.array(u_np)
        sc = mx.array(sc_np)
        y_k = ku(inputs=[xr, wu, sc, mx.array(R, dtype=mx.uint32)], grid=(((R + 7) // 8) * 32, 8, 1), threadgroup=(32, 8, 1), output_shapes=[(1, R)], output_dtypes=[mx.float16])[0]
        nib = ((wu[..., None] >> shifts) & mx.array(0xF, dtype=mx.uint32)).reshape(R, kd // 64, 64)
        w_deq = (mx.take(lut_mx, nib.astype(mx.int32), axis=0) * sc[..., None]).reshape(R, kd)
        y_ref = mx.matmul(xr, w_deq.T)
        mx.eval(y_k, y_ref)
        diff_u4 = float(np.max(np.abs(np.array(y_k, dtype=np.float32) - np.array(y_ref, dtype=np.float32))))
        if not (diff_u4 < 1e-2):
            raise RuntimeError(f"U4 M=1 kernel mismatch diff={diff_u4}")

        i8_np = rng.randint(-127, 128, size=(R, kd), dtype=np.int8)
        wi = mx.array(i8_np)
        yi_k = ki(inputs=[xr, wi, sc, mx.array(R, dtype=mx.uint32)], grid=(((R + 7) // 8) * 32, 8, 1), threadgroup=(32, 8, 1), output_shapes=[(1, R)], output_dtypes=[mx.float16])[0]
        wi_deq = ((wi.reshape(R, kd // 64, 64).astype(mx.float16) * sc[..., None]) * mx.array(1.0 / 127.0, dtype=mx.float16)).reshape(R, kd)
        yi_ref = mx.matmul(xr, wi_deq.T)
        mx.eval(yi_k, yi_ref)
        diff_i8 = float(np.max(np.abs(np.array(yi_k, dtype=np.float32) - np.array(yi_ref, dtype=np.float32))))
        if not (diff_i8 < 1e-2):
            raise RuntimeError(f"I8 M=1 kernel mismatch diff={diff_i8}")

        M_t = 131
        xm = mx.array((rng.randn(M_t, kd) * 0.1).astype(np.float16))
        xmr = (xm.reshape(-1, 64) @ h64).reshape(M_t, kd)
        gx, gy = ((R + 63) // 64) * 32, ((M_t + 63) // 64) * 8
        yum = kug(inputs=[xmr, wu, sc, mx.array(M_t, dtype=mx.uint32), mx.array(R, dtype=mx.uint32)], grid=(gx, gy, 1), threadgroup=(32, 8, 1), output_shapes=[(M_t, R)], output_dtypes=[mx.float16])[0]
        yim = kig(inputs=[xmr, wi, sc, mx.array(M_t, dtype=mx.uint32), mx.array(R, dtype=mx.uint32)], grid=(gx, gy, 1), threadgroup=(32, 8, 1), output_shapes=[(M_t, R)], output_dtypes=[mx.float16])[0]
        yum_ref = mx.matmul(xmr, w_deq.T)
        yim_ref = mx.matmul(xmr, wi_deq.T)
        mx.eval(yum, yim, yum_ref, yim_ref)
        diff_u4_m = float(np.max(np.abs(np.array(yum, dtype=np.float32) - np.array(yum_ref, dtype=np.float32))))
        diff_i8_m = float(np.max(np.abs(np.array(yim, dtype=np.float32) - np.array(yim_ref, dtype=np.float32))))
        if not (diff_u4_m < 1e-2 and diff_i8_m < 1e-2):
            raise RuntimeError(f"GEMM M>1 mismatch u4={diff_u4_m} i8={diff_i8_m}")
        out[f"k{kd}"] = {
            "u4_m1": round(diff_u4, 6),
            "i8_m1": round(diff_i8, 6),
            "u4_gemm": round(diff_u4_m, 6),
            "i8_gemm": round(diff_i8_m, 6),
        }
    return out


class CuckooWhisperMLX:
    def __init__(self, sph_path: str | Path) -> None:
        t0 = time.perf_counter()
        self.sph_path = Path(sph_path)
        if not self.sph_path.is_file():
            raise ValueError(f"SPH3V30 path is not a regular file: {self.sph_path}")
        file_size = self.sph_path.stat().st_size
        with self.sph_path.open("rb") as f:
            magic = f.read(8)
            hdr_meta = f.read(8)
            if len(magic) != 8 or len(hdr_meta) != 8:
                raise ValueError(f"Truncated SPH3V30 container header: {self.sph_path}")
            ver, hlen = struct.unpack("<II", hdr_meta)
            if magic != SPH3_MAGIC or ver != 3 or hlen == 0 or hlen > (64 << 20) or (16 + hlen) > file_size:
                raise ValueError(f"Invalid SPH3V30 container: magic={magic!r} version={ver} hlen={hlen}")
            try:
                self.header = json.loads(f.read(hlen).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
                raise ValueError(f"Corrupt SPH3V30 JSON header in {self.sph_path}: {exc}") from exc
            if not isinstance(self.header, dict) or "toc" not in self.header or "arch" not in self.header or "lut16" not in self.header:
                raise ValueError(f"Incomplete SPH3V30 header fields in {self.sph_path}")
            dbase = 16 + hlen
            toc = {e["name"]: e for e in self.header["toc"]}
            self.arch = self.header["arch"]
            self.lut16_list = [float(x) for x in self.header["lut16"]]
            if len(self.lut16_list) != 16 or not all(math.isfinite(v) for v in self.lut16_list):
                raise ValueError(f"Invalid SPH3V30 lut16 codebook in {self.sph_path}")
            self.lut16_mx = mx.array(np.array(self.lut16_list, dtype=np.float16), dtype=mx.float16)
            self.h64_mx = mx.array(make_h64_np(), dtype=mx.float16)
            self.shifts_u32 = mx.array([0, 4, 8, 12, 16, 20, 24, 28], dtype=mx.uint32)
            self.inv127_f16 = mx.array(1.0 / 127.0, dtype=mx.float16)
            self.hann_win = mx.array(np.hanning(N_FFT + 1)[:-1].astype(np.float32))
            mx.eval(self.lut16_mx, self.h64_mx, self.shifts_u32, self.inv127_f16, self.hann_win)

            def read_raw_np(nm: str) -> np.ndarray:
                if nm not in toc:
                    raise ValueError(f"Missing required tensor {nm!r} in {self.sph_path}")
                e = toc[nm]
                off = int(e["offset"])
                nb = int(e["nbytes"])
                if off < 0 or nb < 0 or (dbase + off + nb) > file_size:
                    raise ValueError(f"Out-of-bounds raw tensor {nm!r} in {self.sph_path}")
                f.seek(dbase + off)
                dt_map = {"float32": np.float32, "float16": np.float16, "int32": np.int32, "uint8": np.uint8}
                if e["dtype"] not in dt_map:
                    raise ValueError(f"Unsupported dtype {e['dtype']!r} for {nm!r}")
                return np.frombuffer(f.read(nb), dtype=dt_map[e["dtype"]]).copy().reshape(e["shape"])

            def read_raw(nm: str, target_dtype=None) -> mx.array:
                t = mx.array(read_raw_np(nm))
                if target_dtype is not None:
                    t = t.astype(target_dtype)
                mx.eval(t)
                return t

            def read_q(nm: str) -> dict[str, Any]:
                if nm not in toc:
                    raise ValueError(f"Missing required quantized tensor {nm!r} in {self.sph_path}")
                e = toc[nm]
                R_s, C_s = int(e["stored_shape"][0]), int(e["stored_shape"][1])
                off_w, len_w = int(e["off_w"]), int(e["len_w"])
                off_sc, len_sc = int(e["off_sc"]), int(e["len_sc"])
                if (
                    R_s <= 0 or C_s <= 0 or (C_s % 64) != 0
                    or off_w < 0 or len_w < 0 or (dbase + off_w + len_w) > file_size
                    or off_sc < 0 or len_sc < 0 or (dbase + off_sc + len_sc) > file_size
                ):
                    raise ValueError(f"Out-of-bounds quantized tensor {nm!r} in {self.sph_path}")
                f.seek(dbase + off_w)
                if e["fmt"] == "sph3_i8_fp16":
                    w = mx.array(np.frombuffer(f.read(len_w), dtype=np.int8).copy().reshape(R_s, C_s))
                    fmt = "i8"
                elif e["fmt"] in ("sph3_u4_fp16", "sph3_u4_s63_fp16"):
                    w = mx.array(np.frombuffer(f.read(len_w), dtype=np.uint32).copy().reshape(R_s, C_s // 8))
                    fmt = "u4"
                else:
                    raise ValueError(f"Unsupported quant format {e['fmt']!r} for {nm!r}")
                f.seek(dbase + off_sc)
                sc = mx.array(np.frombuffer(f.read(len_sc), dtype=np.float16).copy().reshape(R_s, C_s // 64))
                mx.eval(w, sc)
                b_nm = nm[:-7] + ".bias" if nm.endswith(".weight") else None
                b = read_raw(b_nm, mx.float16) if (b_nm and b_nm in toc) else None
                return {"fmt": fmt, "w": w, "sc": sc, "bias": b, "R": R_s, "C": C_s}

            lut_hdr = "constant float LUT[16] = {" + ", ".join(f"{v:.7f}f" for v in self.lut16_list) + "};\n"
            lut_gemm_hdr = (
                "#include <metal_simdgroup_matrix>\n"
                "constant half LUT_H[16] = {" + ", ".join(f"half({v:.7f}f)" for v in self.lut16_list) + "};\n"
            )
            self._kern_u4: dict[int, Any] = {}
            self._kern_i8: dict[int, Any] = {}
            self._kern_u4_gemm: dict[int, Any] = {}
            self._kern_i8_gemm: dict[int, Any] = {}
            d_state = int(self.arch.get("n_audio_state", 0))
            d_text = int(self.arch.get("n_text_state", 0))
            nh_audio = int(self.arch.get("n_audio_head", 0))
            nh_text = int(self.arch.get("n_text_head", 0))
            if (
                int(self.arch.get("n_audio_layer", 0)) <= 0
                or int(self.arch.get("n_text_layer", 0)) <= 0
                or d_state <= 0
                or d_state != d_text
                or nh_audio <= 0
                or nh_audio != nh_text
                or (d_state % 64) != 0
                or (d_state // nh_audio) != 64
                or int(self.arch.get("n_audio_ctx", 0)) < 256
                or int(self.arch.get("n_text_ctx", 0)) < 8
                or int(self.arch.get("n_vocab", 0)) <= 50365
                or int(self.arch.get("n_mels", 0)) != 128
            ):
                raise ValueError(f"Unsupported Whisper architecture metadata in {self.sph_path}: {self.arch}")
            for kd in (d_state, 4 * d_state):
                self._kern_u4[kd] = mx.fast.metal_kernel(
                    name=f"sph3_whisper_u4_k{kd}",
                    input_names=["x_in", "w_u32", "gam", "n_rows"],
                    output_names=["y_out"],
                    header=lut_hdr,
                    source=_METAL_U4_M1_K256_SRC.replace("K_DIM", str(kd)),
                )
                self._kern_i8[kd] = mx.fast.metal_kernel(
                    name=f"sph3_whisper_i8_k{kd}",
                    input_names=["x_in", "w_i8", "gam", "n_rows"],
                    output_names=["y_out"],
                    source=_METAL_I8_M1_K256_SRC.replace("K_DIM", str(kd)),
                )
                self._kern_u4_gemm[kd] = mx.fast.metal_kernel(
                    name=f"sph3_whisper_u4_gemm_k{kd}",
                    input_names=["x_in", "w_u32", "gam", "M_dim", "R_dim"],
                    output_names=["y_out"],
                    header=lut_gemm_hdr,
                    source=_METAL_U4_GEMM_K64_SRC.replace("K_DIM", str(kd)),
                )
                self._kern_i8_gemm[kd] = mx.fast.metal_kernel(
                    name=f"sph3_whisper_i8_gemm_k{kd}",
                    input_names=["x_in", "w_i8", "gam", "M_dim", "R_dim"],
                    output_names=["y_out"],
                    header="#include <metal_simdgroup_matrix>\n",
                    source=_METAL_I8_GEMM_K64_SRC.replace("K_DIM", str(kd)),
                )

            self.pi0_tail_imp = read_raw_np("pi0_tail_importance")
            self.mel_filters_128 = mx.array(read_raw_np("mel_filters_128"), dtype=mx.float32)
            tik_bytes = read_raw_np("multilingual_tiktoken").tobytes()
            self.num_languages = int(self.arch.get("num_languages", 100))
            self.encoding = build_whisper_tiktoken_from_bytes(tik_bytes, self.num_languages)
            mx.eval(self.mel_filters_128)

            c1w = read_raw("encoder.conv1.weight", mx.float16)
            self.conv1_w = c1w.transpose(0, 2, 1) if c1w.ndim == 3 and c1w.shape[2] == 3 else c1w
            self.conv1_b = read_raw("encoder.conv1.bias", mx.float16)
            c2w = read_raw("encoder.conv2.weight", mx.float16)
            self.conv2_w = c2w.transpose(0, 2, 1) if c2w.ndim == 3 and c2w.shape[2] == 3 else c2w
            self.conv2_b = read_raw("encoder.conv2.bias", mx.float16)
            self.enc_pos = read_raw("encoder.positional_embedding", mx.float16)
            self.enc_ln_post_w = read_raw("encoder.ln_post.weight", mx.float32)
            self.enc_ln_post_b = read_raw("encoder.ln_post.bias", mx.float32)

            self.tok_emb = read_q("decoder.token_embedding.weight")
            self.dec_pos = read_raw("decoder.positional_embedding", mx.float16)
            self.dec_ln_w = read_raw("decoder.ln.weight", mx.float32)
            self.dec_ln_b = read_raw("decoder.ln.bias", mx.float32)

            self.enc_blocks = []
            for i in range(int(self.arch["n_audio_layer"])):
                p = f"encoder.blocks.{i}"
                self.enc_blocks.append({
                    "attn_ln_w": read_raw(f"{p}.attn_ln.weight", mx.float32),
                    "attn_ln_b": read_raw(f"{p}.attn_ln.bias", mx.float32),
                    "q": read_q(f"{p}.attn.query.weight"),
                    "k": read_q(f"{p}.attn.key.weight"),
                    "v": read_q(f"{p}.attn.value.weight"),
                    "o": read_q(f"{p}.attn.out.weight"),
                    "mlp_ln_w": read_raw(f"{p}.mlp_ln.weight", mx.float32),
                    "mlp_ln_b": read_raw(f"{p}.mlp_ln.bias", mx.float32),
                    "mlp1": read_q(f"{p}.mlp1.weight"),
                    "mlp2": read_q(f"{p}.mlp2.weight"),
                })

            self.dec_blocks = []
            for i in range(int(self.arch["n_text_layer"])):
                p = f"decoder.blocks.{i}"
                self.dec_blocks.append({
                    "attn_ln_w": read_raw(f"{p}.attn_ln.weight", mx.float32),
                    "attn_ln_b": read_raw(f"{p}.attn_ln.bias", mx.float32),
                    "q": read_q(f"{p}.attn.query.weight"),
                    "k": read_q(f"{p}.attn.key.weight"),
                    "v": read_q(f"{p}.attn.value.weight"),
                    "o": read_q(f"{p}.attn.out.weight"),
                    "ca_ln_w": read_raw(f"{p}.cross_attn_ln.weight", mx.float32),
                    "ca_ln_b": read_raw(f"{p}.cross_attn_ln.bias", mx.float32),
                    "ca_q": read_q(f"{p}.cross_attn.query.weight"),
                    "ca_k": read_q(f"{p}.cross_attn.key.weight"),
                    "ca_v": read_q(f"{p}.cross_attn.value.weight"),
                    "ca_o": read_q(f"{p}.cross_attn.out.weight"),
                    "mlp_ln_w": read_raw(f"{p}.mlp_ln.weight", mx.float32),
                    "mlp_ln_b": read_raw(f"{p}.mlp_ln.bias", mx.float32),
                    "mlp1": read_q(f"{p}.mlp1.weight"),
                    "mlp2": read_q(f"{p}.mlp2.weight"),
                })

        self.causal_mask = nn.MultiHeadAttention.create_additive_causal_mask(int(self.arch["n_text_ctx"])).astype(mx.float16)
        self.n_head = int(self.arch["n_audio_head"])
        self.head_dim = int(self.arch["n_audio_state"]) // self.n_head
        self.sdpa_scale = self.head_dim ** -0.5
        self.lang_codes = list(WHISPER_LANGUAGES.keys())[: self.num_languages]
        self.lang_token_ids = mx.array([self.encoding.encode_single_token(f"<|{c}|>") for c in self.lang_codes], dtype=mx.int32)
        self.eot_id = int(self.encoding.eot_token)
        self.sot_id = int(self.encoding.encode_single_token("<|startoftranscript|>"))
        self.sot_prev_id = int(self.encoding.encode_single_token("<|startofprev|>"))
        self.sot_lm_id = int(self.encoding.encode_single_token("<|startoflm|>"))
        self.translate_id = int(self.encoding.encode_single_token("<|translate|>"))
        self.transcribe_id = int(self.encoding.encode_single_token("<|transcribe|>"))
        self.no_speech_id = int(self.encoding.encode_single_token("<|nospeech|>"))
        self.no_ts_id = int(self.encoding.encode_single_token("<|notimestamps|>"))
        self.ts_begin = int(self.encoding.encode_single_token("<|0.00|>"))
        self.n_vocab = int(self.encoding.n_vocab)
        self.suppress_mask_np = self._build_suppress_mask()
        self.blank_suppress_ids = list(self.encoding.encode(" ")) + [self.eot_id]
        self._last_enc_m: int | None = None
        mx.eval(self.causal_mask, self.lang_token_ids)
        self.load_s = round(time.perf_counter() - t0, 3)

    def _build_suppress_mask(self) -> np.ndarray:
        """Build Whisper SuppressTokens mask matching OpenAI / mlx-whisper non_speech_tokens."""
        symbols = list('"#()*+/:;<=>@[\\]^_`{|}~「」『』')
        symbols += "<< >> <<< >>> -- --- -( -[ (' (\" (( )) ((( ))) [[ ]] {{ }} ♪♪ ♪♪♪".split()
        misc = set("♩♪♫♬♭♮♯")
        suppress = {self.encoding.encode(" -")[0], self.encoding.encode(" '")[0]}
        for sym in symbols + list(misc):
            for toks in (self.encoding.encode(sym), self.encoding.encode(" " + sym)):
                if len(toks) == 1 or sym in misc:
                    suppress.add(int(toks[0]))
        suppress.update([
            self.transcribe_id,
            self.translate_id,
            self.sot_id,
            self.sot_prev_id,
            self.sot_lm_id,
            self.no_speech_id,
        ])
        mask = np.zeros(self.n_vocab, dtype=np.float32)
        for tid in suppress:
            if 0 <= tid < self.n_vocab:
                mask[tid] = -np.inf
        return mask

    def _rot64(self, x: mx.array) -> mx.array:
        s = x.shape
        return (x.reshape(-1, 64) @ self.h64_mx).reshape(s)

    def _dequant_rows(self, qspec: dict[str, Any], row_slice: slice | mx.array | None = None) -> mx.array:
        w = qspec["w"] if row_slice is None else qspec["w"][row_slice]
        sc = qspec["sc"] if row_slice is None else qspec["sc"][row_slice]
        if qspec["fmt"] == "i8":
            R, C = int(w.shape[0]), int(w.shape[1])
            return ((w.reshape(R, C // 64, 64).astype(mx.float16) * sc[..., None]) * self.inv127_f16).reshape(R, C)
        R, cw = int(w.shape[0]), int(w.shape[1])
        C = cw * 8
        nib = ((w[..., None] >> self.shifts_u32) & mx.array(0xF, dtype=mx.uint32)).reshape(R, C // 64, 64)
        return (mx.take(self.lut16_mx, nib.astype(mx.int32), axis=0) * sc[..., None]).reshape(R, C)

    def linear(self, x: mx.array, qspec: dict[str, Any], add_bias: bool = True, pre_rotated: bool = False) -> mx.array:
        orig = x.shape
        C = int(orig[-1])
        M = int(x.size // C)
        x2d = x.reshape(M, C).astype(mx.float16)
        xr = x2d if pre_rotated else self._rot64(x2d)
        R = qspec["R"]
        if M == 1 and C in self._kern_u4:
            kfn = self._kern_i8[C] if qspec["fmt"] == "i8" else self._kern_u4[C]
            gx = ((R + 7) // 8) * 32
            y = kfn(
                inputs=[xr, qspec["w"], qspec["sc"], mx.array(R, dtype=mx.uint32)],
                grid=(gx, 8, 1),
                threadgroup=(32, 8, 1),
                output_shapes=[(1, R)],
                output_dtypes=[mx.float16],
            )[0]
        elif M > 1 and C in self._kern_u4_gemm:
            kfn = self._kern_i8_gemm[C] if qspec["fmt"] == "i8" else self._kern_u4_gemm[C]
            gx = ((R + 63) // 64) * 32
            gy = ((M + 63) // 64) * 8
            y = kfn(
                inputs=[xr, qspec["w"], qspec["sc"], mx.array(M, dtype=mx.uint32), mx.array(R, dtype=mx.uint32)],
                grid=(gx, gy, 1),
                threadgroup=(32, 8, 1),
                output_shapes=[(M, R)],
                output_dtypes=[mx.float16],
            )[0]
        else:
            if R <= 16384:
                y = mx.matmul(xr, self._dequant_rows(qspec).T)
            else:
                parts = [mx.matmul(xr, self._dequant_rows(qspec, slice(r0, min(R, r0 + 16384))).T) for r0 in range(0, R, 16384)]
                y = mx.concatenate(parts, axis=-1)
        if add_bias and qspec["bias"] is not None:
            y = y + qspec["bias"]
        return y.reshape(*orig[:-1], R)

    def embed_lookup(self, token_ids: mx.array) -> mx.array:
        flat = token_ids.reshape(-1)
        rot = self._dequant_rows(self.tok_emb, flat)
        return self._rot64(rot).reshape(*token_ids.shape, int(self.arch["n_text_state"]))

    @staticmethod
    def _layernorm(x: mx.array, w: mx.array, b: mx.array) -> mx.array:
        return mx.fast.layer_norm(x.astype(mx.float32), w, b, eps=1e-5).astype(mx.float16)

    def log_mel_from_waveform(self, wav_np: np.ndarray) -> tuple[mx.array, int]:
        audio = mx.array(wav_np, dtype=mx.float32)
        n_act = min(1500, int(audio.shape[0] // (HOP_LENGTH * 2)) + 1)
        freqs = _stft_mlx(audio, self.hann_win, nperseg=N_FFT, hop=HOP_LENGTH)
        mags = freqs[:-1, :].abs().square()
        mel_spec = mags @ self.mel_filters_128.T
        log_spec = mx.maximum(mel_spec, 1e-10).log10()
        log_spec = mx.maximum(log_spec, log_spec.max() - 8.0)
        log_spec = (log_spec + 4.0) / 4.0
        mel_full = _pad_or_trim_axis0(log_spec, 3000)[None, :, :].astype(mx.float16)
        mx.eval(mel_full)
        return mel_full, n_act

    def log_mel_full_waveform(self, wav_np: np.ndarray) -> tuple[mx.array, int]:
        """Compute global log-Mel spectrogram padded with 30s trailing silence (Whisper seek style)."""
        audio = mx.pad(mx.array(wav_np, dtype=mx.float32), [(0, CHUNK_SAMPLES)])
        freqs = _stft_mlx(audio, self.hann_win, nperseg=N_FFT, hop=HOP_LENGTH)
        mags = freqs[:-1, :].abs().square()
        mel_spec = mags @ self.mel_filters_128.T
        log_spec = mx.maximum(mel_spec, 1e-10).log10()
        log_spec = mx.maximum(log_spec, log_spec.max() - 8.0)
        log_spec = ((log_spec + 4.0) / 4.0).astype(mx.float16)
        mx.eval(log_spec)
        content_frames = max(0, int(log_spec.shape[0]) - 3000)
        return log_spec, content_frames

    def log_mel_from_audio(self, audio: str | Path | np.ndarray) -> tuple[mx.array, int]:
        return self.log_mel_from_waveform(load_audio_mono_16k_np(audio))

    def _mha(self, x: mx.array, blk: dict[str, Any], xa_rot: mx.array | None = None, kv_cache=None, mask=None, cross: bool = False):
        nh, hd = self.n_head, self.head_dim
        offset = 0
        if cross:
            q = self.linear(x, blk["ca_q"])
            B, n_ctx, _ = q.shape
            if kv_cache is None:
                k = self.linear(xa_rot, blk["ca_k"], add_bias=False, pre_rotated=True)
                v = self.linear(xa_rot, blk["ca_v"], pre_rotated=True)
                k_h = k.reshape(B, k.shape[1], nh, hd).transpose(0, 2, 1, 3)
                v_h = v.reshape(B, v.shape[1], nh, hd).transpose(0, 2, 1, 3)
            else:
                k_h, v_h = kv_cache
        else:
            xr = self._rot64(x.astype(mx.float16))
            q = self.linear(xr, blk["q"], pre_rotated=True)
            B, n_ctx, _ = q.shape
            k = self.linear(xr, blk["k"], add_bias=False, pre_rotated=True)
            v = self.linear(xr, blk["v"], pre_rotated=True)
            k_h = k.reshape(B, n_ctx, nh, hd).transpose(0, 2, 1, 3)
            v_h = v.reshape(B, n_ctx, nh, hd).transpose(0, 2, 1, 3)
            if kv_cache is not None:
                offset = int(kv_cache[0].shape[2])
                k_h = mx.concatenate([kv_cache[0], k_h], axis=2)
                v_h = mx.concatenate([kv_cache[1], v_h], axis=2)
        new_kv = (k_h, v_h)
        q_h = q.reshape(B, n_ctx, nh, hd).transpose(0, 2, 1, 3)
        sdpa_mask = None
        if mask is not None:
            if mask.ndim == 2:
                sdpa_mask = mask[offset : offset + n_ctx, : offset + n_ctx] if n_ctx > 1 else None
            else:
                sdpa_mask = mask
        out = mx.fast.scaled_dot_product_attention(q_h, k_h, v_h, scale=self.sdpa_scale, mask=sdpa_mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, n_ctx, nh * hd)
        return self.linear(out, blk["ca_o"] if cross else blk["o"]), new_kv

    def encode(self, mel_full: mx.array, n_act: int | None = None, pi0: bool = True, ka: int = 96, kg: int = 48) -> mx.array:
        use_pi0 = False
        if pi0 and n_act is not None:
            n_win = min(1500, n_act + 64)
            if 1500 - n_win > (ka + kg):
                use_pi0 = True

        if not use_pi0:
            x = nn.gelu(mx.conv1d(mel_full, self.conv1_w, stride=1, padding=1) + self.conv1_b)
            x = nn.gelu(mx.conv1d(x, self.conv2_w, stride=2, padding=1) + self.conv2_b)
            x = x + self.enc_pos[None, :, :]
            mask = None
            restore_map = None
        else:
            mel_act = mel_full[:, : n_win * 2, :]
            x_act = nn.gelu(mx.conv1d(mel_act, self.conv1_w, stride=1, padding=1) + self.conv1_b)
            x_act = nn.gelu(mx.conv1d(x_act, self.conv2_w, stride=2, padding=1) + self.conv2_b)
            x_act = x_act + self.enc_pos[:n_win][None, :, :]

            tail_scores = self.pi0_tail_imp[n_win:]
            top_rel = np.argsort(tail_scores)[::-1][:ka]
            anchor_pos = np.sort(top_rel + n_win)
            anchor_set = set(anchor_pos.tolist())
            rem_pos = np.array([p for p in range(n_win, 1500) if p not in anchor_set], dtype=np.int32)
            chunks = np.array_split(rem_pos, kg)
            grid_pos, grid_mults = [], []
            rmap = np.zeros(1500, dtype=np.int32)
            rmap[:n_win] = np.arange(n_win, dtype=np.int32)
            for idx_a, p in enumerate(anchor_pos):
                rmap[p] = n_win + idx_a
            for ch in chunks:
                if len(ch) == 0:
                    continue
                grid_pos.append(int(ch[len(ch) // 2]))
                grid_mults.append(float(len(ch)))
                for p in ch:
                    rmap[p] = n_win + len(anchor_pos) + len(grid_pos) - 1
            all_tail_pos = np.concatenate([anchor_pos, np.array(grid_pos, dtype=np.int32)])
            all_tail_mults = np.concatenate([np.ones(len(anchor_pos), dtype=np.float32), np.array(grid_mults, dtype=np.float32)])
            n_tot = n_win + len(all_tail_pos)
            log_m = np.zeros((1, 1, 1, n_tot), dtype=np.float16)
            log_m[0, 0, 0, n_win:] = np.log(all_tail_mults).astype(np.float16)

            mel_sil = mel_full[:, -4:, :]
            x_sil = nn.gelu(mx.conv1d(mel_sil, self.conv1_w, stride=1, padding=1) + self.conv1_b)
            x_sil = nn.gelu(mx.conv1d(x_sil, self.conv2_w, stride=2, padding=1) + self.conv2_b)[:, -1:, :]
            x_sil = x_sil + mx.take(self.enc_pos, mx.array(all_tail_pos, dtype=mx.int32), axis=0)[None, :, :]
            x = mx.concatenate([x_act, x_sil], axis=1)
            mask = mx.array(log_m)
            restore_map = mx.array(rmap, dtype=mx.int32)

        enc_len = int(x.shape[1])
        for bi, blk in enumerate(self.enc_blocks):
            h = self._layernorm(x, blk["attn_ln_w"], blk["attn_ln_b"])
            ao, _ = self._mha(h, blk, mask=mask)
            x = x + ao
            m = self._layernorm(x, blk["mlp_ln_w"], blk["mlp_ln_b"])
            x = x + self.linear(nn.gelu(self.linear(m, blk["mlp1"])), blk["mlp2"])
            if (bi & 1) == 1:
                mx.eval(x)
        x = self._layernorm(x, self.enc_ln_post_w, self.enc_ln_post_b)
        if restore_map is not None:
            x = mx.take(x, restore_map, axis=1)
        mx.eval(x)
        if self._last_enc_m is not None and self._last_enc_m != enc_len:
            mx.clear_cache()
        self._last_enc_m = enc_len
        return x

    def _decode_step(self, tokens: mx.array, xa: mx.array, kv_cache=None, return_sot_logits: bool = False):
        offset = int(kv_cache[0][0][0].shape[2]) if kv_cache is not None else 0
        x = self.embed_lookup(tokens) + self.dec_pos[offset : offset + tokens.shape[-1]]
        xa_rot = self._rot64(xa.astype(mx.float16)) if kv_cache is None else None
        if kv_cache is None:
            kv_cache = [None] * len(self.dec_blocks)
        for i, blk in enumerate(self.dec_blocks):
            self_kv, cross_kv = kv_cache[i] if kv_cache[i] is not None else (None, None)
            h = self._layernorm(x, blk["attn_ln_w"], blk["attn_ln_b"])
            sa, self_kv = self._mha(h, blk, kv_cache=self_kv, mask=self.causal_mask, cross=False)
            x = x + sa
            hc = self._layernorm(x, blk["ca_ln_w"], blk["ca_ln_b"])
            ca, cross_kv = self._mha(hc, blk, xa_rot=xa_rot, kv_cache=cross_kv, cross=True)
            x = x + ca
            m = self._layernorm(x, blk["mlp_ln_w"], blk["mlp_ln_b"])
            x = x + self.linear(nn.gelu(self.linear(m, blk["mlp1"])), blk["mlp2"])
            kv_cache[i] = (self_kv, cross_kv)
        x = self._layernorm(x, self.dec_ln_w, self.dec_ln_b)
        logits = self.linear(x[:, -1:, :], self.tok_emb, add_bias=False)
        if return_sot_logits:
            sot_logits = self.linear(x[:, :1, :], self.tok_emb, add_bias=False)
            return logits, sot_logits, kv_cache
        return logits, kv_cache

    def detect_language(self, af: mx.array) -> tuple[str, float]:
        sot = self.encoding.encode_single_token("<|startoftranscript|>")
        logits, _ = self._decode_step(mx.array([[sot]], dtype=mx.int32), af, kv_cache=None)
        lg = mx.take(logits[0, -1].astype(mx.float32), self.lang_token_ids, axis=0)
        probs = mx.softmax(lg, axis=-1)
        mx.eval(probs)
        p_np = np.array(probs, dtype=np.float32)
        best_idx = int(np.argmax(p_np))
        return self.lang_codes[best_idx], round(float(p_np[best_idx]), 4)

    @staticmethod
    def _logsumexp_np(x: np.ndarray) -> float:
        m = float(np.max(x))
        if not math.isfinite(m):
            return -float("inf")
        return m + float(np.log(np.sum(np.exp(x - m))))

    def _apply_whisper_filters(
        self,
        logits_np: np.ndarray,
        gen: list[int],
        with_timestamps: bool,
        max_initial_ts_idx: int | None = 50,
    ) -> np.ndarray:
        """Apply SuppressBlank, SuppressTokens, and ApplyTimestampRules faithfully to Whisper."""
        out = logits_np.astype(np.float32, copy=True)
        if len(gen) == 0:
            for bid in self.blank_suppress_ids:
                out[bid] = -np.inf
        out += self.suppress_mask_np
        if not with_timestamps:
            return out

        mask = np.zeros_like(out)
        mask[self.no_ts_id] = -np.inf
        last_was_ts = len(gen) >= 1 and gen[-1] >= self.ts_begin
        penultimate_was_ts = len(gen) < 2 or gen[-2] >= self.ts_begin
        if last_was_ts:
            if penultimate_was_ts:
                mask[self.ts_begin :] = -np.inf
            else:
                mask[: self.eot_id] = -np.inf

        ts_seen = [v for v in gen if v > self.ts_begin]
        if ts_seen:
            last_ts = ts_seen[-1] + (1 if penultimate_was_ts else 0)
            mask[self.ts_begin : last_ts] = -np.inf

        if len(gen) == 0:
            mask[: self.ts_begin] = -np.inf
            if max_initial_ts_idx is not None:
                last_allowed = self.ts_begin + max_initial_ts_idx
                if last_allowed + 1 < len(mask):
                    mask[last_allowed + 1 :] = -np.inf

        lse = self._logsumexp_np(out)
        if math.isfinite(lse):
            ts_lse = self._logsumexp_np(out[self.ts_begin :] - lse)
            max_txt = float(np.max(out[: self.ts_begin] - lse))
            if ts_lse > max_txt:
                mask[: self.ts_begin] = -np.inf
        return out + mask

    def _decode_window(
        self,
        af: mx.array,
        lang_code: str,
        task: str,
        max_tok: int,
        with_timestamps: bool = False,
        temperature: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        lang_id = self.encoding.encode_single_token(f"<|{lang_code}|>")
        task_id = self.encoding.encode_single_token(f"<|{task}|>")
        prompt = [self.sot_id, lang_id, task_id]
        if not with_timestamps:
            prompt.append(self.no_ts_id)

        kv_c = None
        gen: list[int] = []
        sum_logprobs = 0.0
        no_speech_prob = 0.0
        limit = min(max(1, max_tok), int(self.arch["n_text_ctx"]) - len(prompt) - 1)
        for step in range(limit):
            if step == 0:
                logits, sot_logits, kv_c = self._decode_step(
                    mx.array([prompt], dtype=mx.int32), af, kv_cache=None, return_sot_logits=True
                )
                sot_f32 = sot_logits[0, 0].astype(mx.float32)
                last_lg = logits[0, -1].astype(mx.float32)
                mx.eval(sot_f32, last_lg, kv_c)
                sot_np = np.asarray(sot_f32)
                sot_np = sot_np - float(np.max(sot_np))
                sot_p = np.exp(sot_np)
                no_speech_prob = float(sot_p[self.no_speech_id] / np.sum(sot_p))
            else:
                logits, kv_c = self._decode_step(mx.array([[gen[-1]]], dtype=mx.int32), af, kv_cache=kv_c)
                last_lg = logits[0, -1].astype(mx.float32)
                mx.eval(last_lg, kv_c)

            raw_np = np.asarray(last_lg)
            filtered = self._apply_whisper_filters(raw_np, gen, with_timestamps=with_timestamps)
            if not math.isfinite(float(np.max(filtered))):
                gen.append(self.eot_id)
                break
            lse = self._logsumexp_np(filtered)
            if temperature <= 0.0:
                nxt = int(np.argmax(filtered))
            else:
                scaled = filtered / float(temperature)
                m = float(np.max(scaled))
                if not math.isfinite(m):
                    nxt = int(np.argmax(filtered))
                else:
                    probs = np.exp(scaled - m)
                    probs = probs / float(np.sum(probs))
                    nxt = int(rng.choice(len(probs), p=probs)) if rng is not None else int(np.random.choice(len(probs), p=probs))

            if math.isfinite(lse) and math.isfinite(float(filtered[nxt])):
                sum_logprobs += float(filtered[nxt]) - lse
            gen.append(nxt)
            if nxt == self.eot_id:
                break

        tok_no_eot = gen[:-1] if (gen and gen[-1] == self.eot_id) else gen
        text = self.encoding.decode([t for t in tok_no_eot if t < self.eot_id]).strip()
        raw_bytes = text.encode("utf-8")
        comp_ratio = (len(raw_bytes) / len(zlib.compress(raw_bytes))) if raw_bytes else 0.0
        avg_logprob = sum_logprobs / float(len(tok_no_eot) + 1)
        return {
            "text": text,
            "tokens": tok_no_eot,
            "gen_ids": gen,
            "avg_logprob": avg_logprob,
            "compression_ratio": comp_ratio,
            "no_speech_prob": no_speech_prob,
        }

    def _decode_with_fallback(
        self,
        af: mx.array,
        lang_code: str,
        task: str,
        max_tok: int,
        with_timestamps: bool = True,
        temperatures: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
        compression_ratio_threshold: float = 2.4,
        logprob_threshold: float = -1.0,
        no_speech_threshold: float = 0.6,
    ) -> dict[str, Any]:
        rng = np.random.default_rng(0)
        res: dict[str, Any] = {}
        for temp in temperatures:
            res = self._decode_window(
                af, lang_code, task=task, max_tok=max_tok,
                with_timestamps=with_timestamps, temperature=temp, rng=rng,
            )
            needs_fb = False
            if res["compression_ratio"] > compression_ratio_threshold:
                needs_fb = True
            if res["avg_logprob"] < logprob_threshold:
                needs_fb = True
            if res["no_speech_prob"] > no_speech_threshold:
                needs_fb = False
            if not needs_fb:
                break
        return res

    def transcribe(
        self,
        audio: str | Path | np.ndarray,
        language: str | None = "auto",
        task: str = "transcribe",
        pi0: bool = True,
        max_tok: int = 224,
        experimental_silence_split: bool = False,
        without_timestamps: bool = False,
    ) -> dict[str, Any]:
        if task not in ("transcribe", "translate"):
            raise ValueError(f"Unsupported task {task!r} (expected 'transcribe' or 'translate')")
        if int(max_tok) < 1 or int(max_tok) > 448:
            raise ValueError(f"max_tok must be in 1..448, got {max_tok}")
        wav_np = load_audio_mono_16k_np(audio)
        duration_s = round(len(wav_np) / float(SAMPLE_RATE), 3)
        lang_code = normalize_language(language)
        lang_prob = 1.0
        if wav_np.size == 0:
            return {
                "text": "",
                "language": lang_code or "en",
                "language_prob": lang_prob,
                "task": task,
                "duration_s": 0.0,
                "segments": [],
                "gen_ids": [],
                "t_enc_ms": 0.0,
                "t_dec_ms": 0.0,
            }

        tot_enc_ms = 0.0
        tot_dec_ms = 0.0
        all_ids: list[int] = []
        segments: list[dict[str, Any]] = []

        if experimental_silence_split:
            spans = split_audio_30s(wav_np, experimental_silence_split=True)
            for s_idx, e_idx in spans:
                chunk = wav_np[s_idx:e_idx]
                if len(spans) > 1 and float(np.sqrt(np.mean(chunk * chunk) + 1e-12)) < 1e-4:
                    continue
                mel, n_act = self.log_mel_from_waveform(chunk)
                t0 = time.perf_counter()
                af = self.encode(mel, n_act=n_act, pi0=pi0)
                tot_enc_ms += (time.perf_counter() - t0) * 1000.0
                t1 = time.perf_counter()
                if lang_code is None:
                    lang_code, lang_prob = self.detect_language(af)
                res_w = self._decode_window(af, lang_code, task=task, max_tok=max_tok, with_timestamps=False)
                tot_dec_ms += (time.perf_counter() - t1) * 1000.0
                all_ids.extend(res_w["gen_ids"])
                if res_w["text"]:
                    segments.append({
                        "start": round(s_idx / float(SAMPLE_RATE), 2),
                        "end": round(e_idx / float(SAMPLE_RATE), 2),
                        "text": res_w["text"],
                    })
        else:
            mel_all, content_frames = self.log_mel_full_waveform(wav_np)
            n_frames = 3000
            input_stride = 2
            time_precision = 0.02
            seek = 0
            last_ended_eot = False
            while seek < content_frames:
                if seek > 0 and (content_frames - seek) < 20:
                    break
                time_offset = float(seek * HOP_LENGTH / SAMPLE_RATE)
                segment_size = min(n_frames, content_frames - seek)
                segment_duration = float(segment_size * HOP_LENGTH / SAMPLE_RATE)
                mel_seg = _pad_or_trim_axis0(mel_all[seek : seek + segment_size], n_frames)[None, :, :]
                n_act = min(1500, segment_size // 2 + 1)

                t0 = time.perf_counter()
                af = self.encode(mel_seg, n_act=n_act, pi0=pi0)
                tot_enc_ms += (time.perf_counter() - t0) * 1000.0

                t1 = time.perf_counter()
                if lang_code is None:
                    lang_code, lang_prob = self.detect_language(af)

                if without_timestamps:
                    res_w = self._decode_window(af, lang_code, task=task, max_tok=max_tok, with_timestamps=False)
                    tot_dec_ms += (time.perf_counter() - t1) * 1000.0
                    all_ids.extend(res_w["gen_ids"])
                    if res_w["text"]:
                        segments.append({
                            "start": round(time_offset, 2),
                            "end": round(time_offset + segment_duration, 2),
                            "text": res_w["text"],
                        })
                    seek += segment_size
                    continue

                res_w = self._decode_with_fallback(af, lang_code, task=task, max_tok=max_tok, with_timestamps=True)
                tot_dec_ms += (time.perf_counter() - t1) * 1000.0

                if res_w["no_speech_prob"] > 0.6 and res_w["avg_logprob"] <= -1.0:
                    seek += segment_size
                    continue

                toks = res_w["tokens"]
                ended_eot = bool(res_w["gen_ids"] and res_w["gen_ids"][-1] == self.eot_id)
                last_ended_eot = ended_eot
                if not toks:
                    if ended_eot:
                        all_ids.append(self.eot_id)
                    seek += segment_size
                    continue

                ts_flags = [t >= self.ts_begin for t in toks]
                single_ts_ending = len(ts_flags) >= 2 and ts_flags[-2:] == [False, True]
                consecutive = [i + 1 for i in range(len(ts_flags) - 1) if ts_flags[i] and ts_flags[i + 1]]

                if consecutive:
                    slices = list(consecutive)
                    if single_ts_ending:
                        slices.append(len(toks))
                    last_slice = 0
                    for cur_slice in slices:
                        sub = toks[last_slice:cur_slice]
                        st_pos = sub[0] - self.ts_begin
                        en_pos = sub[-1] - self.ts_begin
                        sub_txt = self.encoding.decode([t for t in sub if t < self.eot_id]).strip()
                        if sub_txt and st_pos != en_pos:
                            segments.append({
                                "start": round(time_offset + st_pos * time_precision, 2),
                                "end": round(time_offset + en_pos * time_precision, 2),
                                "text": sub_txt,
                            })
                        all_ids.extend(sub)
                        last_slice = cur_slice
                    if single_ts_ending:
                        if ended_eot:
                            all_ids.append(self.eot_id)
                        seek += segment_size
                    else:
                        last_ts_pos = toks[last_slice - 1] - self.ts_begin
                        step_frames = last_ts_pos * input_stride
                        if step_frames > 0:
                            seek += step_frames
                            if seek >= content_frames and ended_eot:
                                all_ids.append(self.eot_id)
                        else:
                            if ended_eot:
                                all_ids.append(self.eot_id)
                            seek += segment_size
                else:
                    dur = segment_duration
                    ts_list = [t for t in toks if t >= self.ts_begin]
                    if ts_list and ts_list[-1] != self.ts_begin:
                        dur = (ts_list[-1] - self.ts_begin) * time_precision
                    sub_txt = self.encoding.decode([t for t in toks if t < self.eot_id]).strip()
                    if sub_txt and dur > 0.0:
                        segments.append({
                            "start": round(time_offset, 2),
                            "end": round(time_offset + dur, 2),
                            "text": sub_txt,
                        })
                    all_ids.extend(res_w["gen_ids"])
                    seek += segment_size

            if not without_timestamps and last_ended_eot and (not all_ids or all_ids[-1] != self.eot_id):
                all_ids.append(self.eot_id)

        full_text = " ".join(seg["text"] for seg in segments if seg.get("text")).strip()
        return {
            "text": full_text,
            "language": lang_code or "en",
            "language_prob": lang_prob,
            "task": task,
            "duration_s": duration_s,
            "segments": segments,
            "gen_ids": all_ids,
            "t_enc_ms": round(tot_enc_ms, 2),
            "t_dec_ms": round(tot_dec_ms, 2),
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="Whisper-Large-v3 Cuckoo Apple Silicon MLX / Metal engine")
    ap.add_argument("--self-test", action="store_true", help="Run weight-free Metal kernel parity self-test")
    ap.add_argument("--sph", default=None, help="Path to whisper_large_v3_cuckoo.sph")
    ap.add_argument("--audio", default=None, help="Path to audio file (.wav, .mp3, .m4a, .flac, .ogg, .mp4)")
    ap.add_argument("--lang", default="auto", help="Language code ('auto', 'en', 'ru', ...) or name ('russian')")
    ap.add_argument("--task", default="transcribe", choices=["transcribe", "translate"])
    ap.add_argument("--no-pi0", action="store_true", help="Disable encoder padding condensation")
    ap.add_argument("--experimental-silence-split", action="store_true", help="Experimental untested energy-based >30s silence splitting (prefer external Silero VAD)")
    ap.add_argument("--max-tokens", type=int, default=224, help="Max decoded tokens per 30s window")
    ap.add_argument("--out", default=None, help="Write transcript text to file")
    ap.add_argument("--srt", default=None, help="Write SRT subtitles to file")
    ap.add_argument("--json", default=None, help="Write full JSON result with segments and timings to file")
    args = ap.parse_args()

    if args.self_test:
        res = run_synthetic_kernel_self_test()
        print(f"[PASS] Metal Whisper kernels verified: {res}", flush=True)
        return
    if args.max_tokens < 1:
        ap.error("--max-tokens must be >= 1")
    if not args.sph or not args.audio:
        ap.error("--sph and --audio are required unless --self-test is passed")

    eng = CuckooWhisperMLX(args.sph)
    res = eng.transcribe(
        args.audio, language=args.lang, task=args.task, pi0=not args.no_pi0,
        max_tok=args.max_tokens, experimental_silence_split=args.experimental_silence_split,
    )
    print(
        f"[MLX-SPH load={eng.load_s}s lang={res['language']} dur={res['duration_s']}s "
        f"enc={res['t_enc_ms']}ms dec={res['t_dec_ms']}ms] {res['text']}",
        flush=True,
    )
    if args.out:
        Path(args.out).write_text(res["text"] + "\n", encoding="utf-8")
    if args.srt:
        Path(args.srt).write_text(format_srt(res["segments"]), encoding="utf-8")
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
