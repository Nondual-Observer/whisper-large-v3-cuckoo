#!/usr/bin/env python3
"""
python/cuckoo_engine.py — Zero-Dependency Python ctypes Wrapper for libsph_shared
=================================================================================
Cuckoo Non-Commercial Research License v1.0 (see LICENSE in repository root).
No patent license is granted for commercial use.
Pending RU Patent Applications (FIPS): 2026137954, 2026137952, 2026138012,
2026138010, 2026138007, 2026138397.

Thin, zero-dependency Python 3 binding over the frozen C11 ABI (`include/sph/*.h`)
exported by `libsph_shared.{dylib,so,dll}`.

Quick Start (ASR — 6 lines, TURBO_DEFAULT active out-of-the-box):
    from cuckoo_engine import CuckooModel
    with CuckooModel("cohere_transcribe_2_nano.sph") as model:
        with model.create_session(backend="auto") as sess:
            res = sess.transcribe_wav("clip_16khz.wav")
            print(res.text, f"(RTFx={res.rtfx:.2f}x)")

Quick Start (LLM — 6 lines, TURBO_DEFAULT active out-of-the-box):
    from cuckoo_engine import CuckooModel
    with CuckooModel("qwen35-4b-cuckoo-v4-q5q6_326gb.sph") as model:
        with model.create_session(backend="auto", max_seq=4096) as sess:
            out_ids = sess.generate_ids([151644, 872, 198, 9707, 151645], max_tokens=64)
            print(out_ids, sess.spec_stats, sess.effective_config())

Performance & Strict-FP32 Options (`CuckooModel.create_session` & `transcribe_pcm`):
    - `compute="turbo"` (DEFAULT) vs `compute="strict_fp32"` (0-ULP FP32 reference)
    - `backend="auto"` (CUDA -> Metal -> CPU_SIMD via `AUTO_PREFER_GPU`), `"cuda"`, `"metal"`, `"cpu"`
    - `swizzle`, `turbo_fp16`, `raw_wire`, `host_embed`, `cuda_graph`
    - `cpu_fast_q8`, `lm_head_fast_q8`
    - `spec="auto"|"off"`, `mtp="auto"|"on"|"off"`, `sphota="auto"|"on"|"off"`
    - `draft_len` (`0..8`; default Metal 1, CUDA 1, CPU 2),
      `draft_vocab` (default `min(24576, V)`; `0` = full),
      `draft_fast_vocab` (default `min(12288, draft_vocab)`),
      `adaptive_draft=True`, `mtp_greedy_draft=True`
    - ASR `transcribe_pcm(..., pi0="full"|"active"|"off")` (Whisper-only auto Pi_0 full)
"""

from __future__ import annotations

import array
import base64
import ctypes
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import struct
import sys
from typing import Dict, List, Optional, Sequence, Tuple, Union
import wave

# --------------------------------------------------------------------------- #
# C11 ABI Constants (`include/sph/sph_format.h`, `sph_runtime.h`, `sph_simd.h`)
# --------------------------------------------------------------------------- #

# Exact 1-to-1 mirror of `enum sph_status` in `include/sph/sph_format.h`
SPH_OK = 0
SPH_ERR_INVALID_ARGUMENT = 1
SPH_ERR_IO_OPEN_FAILED = 2
SPH_ERR_IO_MMAP_FAILED = 3
SPH_ERR_BAD_MAGIC = 4
SPH_ERR_UNSUPPORTED_VERSION = 5
SPH_ERR_UNSUPPORTED_FEATURE = 6
SPH_ERR_TRUNCATED_HEADER = 7
SPH_ERR_HEADER_CHECKSUM_MISMATCH = 8
SPH_ERR_TRUNCATED_DIRECTORY = 9
SPH_ERR_RANGE_OUT_OF_BOUNDS = 10
SPH_ERR_RANGE_OVERLAP = 11
SPH_ERR_BAD_ALIGNMENT = 12
SPH_ERR_UNKNOWN_CRITICAL_SECTION = 13
SPH_ERR_SECTION_CHECKSUM_MISMATCH = 14
SPH_ERR_CBOR_MALFORMED = 15
SPH_ERR_CBOR_NON_DETERMINISTIC = 16
SPH_ERR_SCHEMA_VIOLATION = 17
SPH_ERR_TRANSFORM_ON_PARENT = 18
SPH_ERR_INTEGER_TRANSFORM = 19
SPH_ERR_UNSUPPORTED_DTYPE = 20
SPH_ERR_UNSUPPORTED_CODEC = 21
SPH_ERR_UNSUPPORTED_VECTOR_DIM = 22
SPH_ERR_INVALID_SCALE = 23
SPH_ERR_LEGACY_JSON_MALFORMED = 24
SPH_ERR_COMPAT_DIGEST_MISMATCH = 25
SPH_ERR_OUT_OF_MEMORY = 26

SPH_STATUS_MAP: Dict[str, int] = {
    "SPH_OK": SPH_OK,
    "SPH_ERR_INVALID_ARGUMENT": SPH_ERR_INVALID_ARGUMENT,
    "SPH_ERR_IO_OPEN_FAILED": SPH_ERR_IO_OPEN_FAILED,
    "SPH_ERR_IO_MMAP_FAILED": SPH_ERR_IO_MMAP_FAILED,
    "SPH_ERR_BAD_MAGIC": SPH_ERR_BAD_MAGIC,
    "SPH_ERR_UNSUPPORTED_VERSION": SPH_ERR_UNSUPPORTED_VERSION,
    "SPH_ERR_UNSUPPORTED_FEATURE": SPH_ERR_UNSUPPORTED_FEATURE,
    "SPH_ERR_TRUNCATED_HEADER": SPH_ERR_TRUNCATED_HEADER,
    "SPH_ERR_HEADER_CHECKSUM_MISMATCH": SPH_ERR_HEADER_CHECKSUM_MISMATCH,
    "SPH_ERR_TRUNCATED_DIRECTORY": SPH_ERR_TRUNCATED_DIRECTORY,
    "SPH_ERR_RANGE_OUT_OF_BOUNDS": SPH_ERR_RANGE_OUT_OF_BOUNDS,
    "SPH_ERR_RANGE_OVERLAP": SPH_ERR_RANGE_OVERLAP,
    "SPH_ERR_BAD_ALIGNMENT": SPH_ERR_BAD_ALIGNMENT,
    "SPH_ERR_UNKNOWN_CRITICAL_SECTION": SPH_ERR_UNKNOWN_CRITICAL_SECTION,
    "SPH_ERR_SECTION_CHECKSUM_MISMATCH": SPH_ERR_SECTION_CHECKSUM_MISMATCH,
    "SPH_ERR_CBOR_MALFORMED": SPH_ERR_CBOR_MALFORMED,
    "SPH_ERR_CBOR_NON_DETERMINISTIC": SPH_ERR_CBOR_NON_DETERMINISTIC,
    "SPH_ERR_SCHEMA_VIOLATION": SPH_ERR_SCHEMA_VIOLATION,
    "SPH_ERR_TRANSFORM_ON_PARENT": SPH_ERR_TRANSFORM_ON_PARENT,
    "SPH_ERR_INTEGER_TRANSFORM": SPH_ERR_INTEGER_TRANSFORM,
    "SPH_ERR_UNSUPPORTED_DTYPE": SPH_ERR_UNSUPPORTED_DTYPE,
    "SPH_ERR_UNSUPPORTED_CODEC": SPH_ERR_UNSUPPORTED_CODEC,
    "SPH_ERR_UNSUPPORTED_VECTOR_DIM": SPH_ERR_UNSUPPORTED_VECTOR_DIM,
    "SPH_ERR_INVALID_SCALE": SPH_ERR_INVALID_SCALE,
    "SPH_ERR_LEGACY_JSON_MALFORMED": SPH_ERR_LEGACY_JSON_MALFORMED,
    "SPH_ERR_COMPAT_DIGEST_MISMATCH": SPH_ERR_COMPAT_DIGEST_MISMATCH,
    "SPH_ERR_OUT_OF_MEMORY": SPH_ERR_OUT_OF_MEMORY,
}
_SPH_STATUS_NAMES: Dict[int, str] = {v: k for k, v in SPH_STATUS_MAP.items()}

_FALLBACK_EOS_TOKENS: Tuple[str, ...] = (
    "<|im_end|>",
    "<|endoftext|>",
    "<|eot_id|>",
    "</s>",
)

SPH_RUNTIME_BACKEND_AUTO = 0
SPH_RUNTIME_BACKEND_CPU_SIMD = 1
SPH_RUNTIME_BACKEND_METAL = 2
SPH_RUNTIME_BACKEND_CUDA = 3

SPH_GUARD_MODE_STRICT_PASSPORT = 0
SPH_GUARD_MODE_ACTIVE = 1
SPH_GUARD_MODE_DRY_RUN = 2

SPH_PASSPORT_OVERRIDE_DO_SAMPLE = 1 << 0
SPH_PASSPORT_OVERRIDE_TEMPERATURE = 1 << 1
SPH_PASSPORT_OVERRIDE_TOP_P = 1 << 2
SPH_PASSPORT_OVERRIDE_TOP_K = 1 << 3
SPH_PASSPORT_OVERRIDE_PRESENCE_PENALTY = 1 << 4
SPH_PASSPORT_OVERRIDE_REPEAT_PENALTY = 1 << 5
SPH_PASSPORT_OVERRIDE_MAX_NEW_TOKENS = 1 << 6

SPH_PENALTY_WINDOW_UNBOUNDED_D15 = 0xFFFFFFFF

# `enum sph_act_mode_v11` (`include/sph/sph_simd.h`)
SPH_ACT_MODE_AUTO_D16 = 0
SPH_ACT_MODE_STRICT_F32 = 1
SPH_ACT_MODE_FAST_Q8 = 2

# GPU Backend Identifiers, Masks & v19 QGEMM Flags (`include/sph/sph_gpu.h`)
SPH_GPU_BACKEND_NONE = 0
SPH_GPU_BACKEND_METAL = 1
SPH_GPU_BACKEND_CUDA = 2

SPH_GPU_BACKEND_MASK_NONE = 0
SPH_GPU_BACKEND_MASK_METAL = 1 << 0
SPH_GPU_BACKEND_MASK_CUDA = 1 << 1

SPH_GPU_QGEMM_FLAG_NONE = 0
SPH_GPU_QGEMM_FLAG_SKIP_TRANSFORM = 1 << 0
SPH_GPU_QGEMM_FLAG_ACCUMULATE = 1 << 1
SPH_GPU_QGEMM_FLAG_SWIZZLED_QX = 1 << 2
SPH_GPU_QGEMM_FLAG_TURBO_FP16 = 1 << 3
SPH_GPU_QGEMM_FLAG_SWIZZLED_U4I8 = 1 << 4

SPH_GPU_V19_CAP_NONE = 0
SPH_GPU_V19_CAP_TURBO_FP16 = 1 << 0
SPH_GPU_V19_CAP_ASR_SPLITKV = 1 << 1
SPH_GPU_V19_CAP_ASR_SELECT_TOK = 1 << 2
SPH_GPU_V19_CAP_U4I8_SWIZZLE = 1 << 3
SPH_GPU_V19_CAP_COHERE_SUBSAMPLER = 1 << 4

# GPU Session Options v12 Flags (`include/sph/sph_runtime.h`)
SPH_GPU_OPT_V12_NONE = 0
SPH_GPU_OPT_V12_FORCE_RAW_WIRE = 1 << 0
SPH_GPU_OPT_V12_ALLOW_SWIZZLE = 1 << 1
SPH_GPU_OPT_V12_DISABLE_CUDA_GRAPH = 1 << 2
SPH_GPU_OPT_V12_FORCE_SINGLE_BUF = 1 << 3
SPH_GPU_OPT_V12_TURBO_FP16 = 1 << 4
SPH_GPU_OPT_V12_HOST_EMBED_TABLE = 1 << 5
SPH_GPU_OPT_V12_AUTO_PREFER_GPU = 1 << 6

# Speculative Session Options v12b Flags (`include/sph/sph_runtime.h`)
SPH_SPEC_OPT_V12B_NONE = 0
SPH_SPEC_OPT_V12B_FORCE_MTP_CPU = 1 << 0
SPH_SPEC_OPT_V12B_MTP_GREEDY_DRAFT = 1 << 1
SPH_SPEC_OPT_V12B_ADAPTIVE_DRAFT = 1 << 2
SPH_SPEC_OPT_V12B_VALID_MASK = (
    SPH_SPEC_OPT_V12B_FORCE_MTP_CPU
    | SPH_SPEC_OPT_V12B_MTP_GREEDY_DRAFT
    | SPH_SPEC_OPT_V12B_ADAPTIVE_DRAFT
)

SPH_V12C_KV_CODEC_FP32 = 0
SPH_V12C_KV_CODEC_FP16 = 1
SPH_V12C_KV_CODEC_Q8_SYM = 2
SPH_V12C_KV_CODEC_SPLIT_Q4_ROPE = 3
SPH_V12C_KV_CODEC_Q4_NOPE = 4

SPH_V12C_SPARSE_NONE = 0
SPH_V12C_SPARSE_QSA = 1
SPH_V12C_SPARSE_CAT0_CONE = 2
SPH_V12C_SPARSE_CAT0_POLE_H = 3
SPH_V12C_SPARSE_MODE_PINNED = 0
SPH_V12C_SPARSE_MODE_STRICT_HF_QSA = 1

SPH_V15_SESS_OPT_NONE = 0
SPH_V15_SESS_OPT_PREFIX_CHECKPOINT = 1 << 0
SPH_V15_SESS_OPT_VALID_MASK = SPH_V15_SESS_OPT_PREFIX_CHECKPOINT

_KV_CODEC_ID_NAMES: Dict[int, str] = {
    SPH_V12C_KV_CODEC_FP32: "fp32",
    SPH_V12C_KV_CODEC_FP16: "fp16",
    SPH_V12C_KV_CODEC_Q8_SYM: "q8_sym",
    SPH_V12C_KV_CODEC_SPLIT_Q4_ROPE: "split_q4_rope",
    SPH_V12C_KV_CODEC_Q4_NOPE: "q4_nope",
}

SPH_ASR_FAMILY_NONE = 0
SPH_ASR_FAMILY_COHERE_NANO = 1
SPH_ASR_FAMILY_WHISPER = 2
SPH_ASR_FAMILY_CONFORMER_RNNT = 3

SPH_V14_ASR_OPT_NONE = 0
SPH_V14_ASR_OPT_UNLOAD_ENCODER_AFTER = 1 << 0
SPH_V14_ASR_OPT_WHISPER_ACTIVE_FRAMES = 1 << 2
SPH_V14_ASR_OPT_CPU_FAST_Q8 = 1 << 3
SPH_V14_ASR_OPT_WHISPER_PI0_FULL = 1 << 4
SPH_V14_ASR_OPT_TURBO_FP16 = 1 << 5
SPH_V14_ASR_OPT_VALID_MASK = (
    SPH_V14_ASR_OPT_UNLOAD_ENCODER_AFTER
    | SPH_V14_ASR_OPT_WHISPER_ACTIVE_FRAMES
    | SPH_V14_ASR_OPT_CPU_FAST_Q8
    | SPH_V14_ASR_OPT_WHISPER_PI0_FULL
    | SPH_V14_ASR_OPT_TURBO_FP16
)

_ABI_EXTRA_CONSTANTS: Dict[str, Dict[str, int]] = {
    "sph_runtime.h": {
        "SPH_GPU_OPT_V12_NONE": SPH_GPU_OPT_V12_NONE,
        "SPH_GPU_OPT_V12_FORCE_RAW_WIRE": SPH_GPU_OPT_V12_FORCE_RAW_WIRE,
        "SPH_GPU_OPT_V12_ALLOW_SWIZZLE": SPH_GPU_OPT_V12_ALLOW_SWIZZLE,
        "SPH_GPU_OPT_V12_DISABLE_CUDA_GRAPH": SPH_GPU_OPT_V12_DISABLE_CUDA_GRAPH,
        "SPH_GPU_OPT_V12_FORCE_SINGLE_BUF": SPH_GPU_OPT_V12_FORCE_SINGLE_BUF,
        "SPH_GPU_OPT_V12_TURBO_FP16": SPH_GPU_OPT_V12_TURBO_FP16,
        "SPH_GPU_OPT_V12_HOST_EMBED_TABLE": SPH_GPU_OPT_V12_HOST_EMBED_TABLE,
        "SPH_GPU_OPT_V12_AUTO_PREFER_GPU": SPH_GPU_OPT_V12_AUTO_PREFER_GPU,
        "SPH_SPEC_OPT_V12B_NONE": SPH_SPEC_OPT_V12B_NONE,
        "SPH_SPEC_OPT_V12B_FORCE_MTP_CPU": SPH_SPEC_OPT_V12B_FORCE_MTP_CPU,
        "SPH_SPEC_OPT_V12B_MTP_GREEDY_DRAFT": SPH_SPEC_OPT_V12B_MTP_GREEDY_DRAFT,
        "SPH_SPEC_OPT_V12B_ADAPTIVE_DRAFT": SPH_SPEC_OPT_V12B_ADAPTIVE_DRAFT,
        "SPH_V14_ASR_OPT_NONE": SPH_V14_ASR_OPT_NONE,
        "SPH_V14_ASR_OPT_UNLOAD_ENCODER_AFTER": SPH_V14_ASR_OPT_UNLOAD_ENCODER_AFTER,
        "SPH_V14_ASR_OPT_WHISPER_ACTIVE_FRAMES": SPH_V14_ASR_OPT_WHISPER_ACTIVE_FRAMES,
        "SPH_V14_ASR_OPT_CPU_FAST_Q8": SPH_V14_ASR_OPT_CPU_FAST_Q8,
        "SPH_V14_ASR_OPT_WHISPER_PI0_FULL": SPH_V14_ASR_OPT_WHISPER_PI0_FULL,
        "SPH_V14_ASR_OPT_TURBO_FP16": SPH_V14_ASR_OPT_TURBO_FP16,
        "SPH_V15_SESS_OPT_NONE": SPH_V15_SESS_OPT_NONE,
        "SPH_V15_SESS_OPT_PREFIX_CHECKPOINT": SPH_V15_SESS_OPT_PREFIX_CHECKPOINT,
    },
    "sph_gpu.h": {
        "SPH_GPU_BACKEND_MASK_NONE": SPH_GPU_BACKEND_MASK_NONE,
        "SPH_GPU_BACKEND_MASK_METAL": SPH_GPU_BACKEND_MASK_METAL,
        "SPH_GPU_BACKEND_MASK_CUDA": SPH_GPU_BACKEND_MASK_CUDA,
        "SPH_GPU_QGEMM_FLAG_NONE": SPH_GPU_QGEMM_FLAG_NONE,
        "SPH_GPU_QGEMM_FLAG_SKIP_TRANSFORM": SPH_GPU_QGEMM_FLAG_SKIP_TRANSFORM,
        "SPH_GPU_QGEMM_FLAG_ACCUMULATE": SPH_GPU_QGEMM_FLAG_ACCUMULATE,
        "SPH_GPU_QGEMM_FLAG_SWIZZLED_QX": SPH_GPU_QGEMM_FLAG_SWIZZLED_QX,
        "SPH_GPU_QGEMM_FLAG_TURBO_FP16": SPH_GPU_QGEMM_FLAG_TURBO_FP16,
        "SPH_GPU_QGEMM_FLAG_SWIZZLED_U4I8": SPH_GPU_QGEMM_FLAG_SWIZZLED_U4I8,
        "SPH_GPU_V19_CAP_NONE": SPH_GPU_V19_CAP_NONE,
        "SPH_GPU_V19_CAP_TURBO_FP16": SPH_GPU_V19_CAP_TURBO_FP16,
        "SPH_GPU_V19_CAP_ASR_SPLITKV": SPH_GPU_V19_CAP_ASR_SPLITKV,
        "SPH_GPU_V19_CAP_ASR_SELECT_TOK": SPH_GPU_V19_CAP_ASR_SELECT_TOK,
        "SPH_GPU_V19_CAP_U4I8_SWIZZLE": SPH_GPU_V19_CAP_U4I8_SWIZZLE,
        "SPH_GPU_V19_CAP_COHERE_SUBSAMPLER": SPH_GPU_V19_CAP_COHERE_SUBSAMPLER,
    },
    "sph_simd.h": {
        "SPH_ACT_MODE_AUTO_D16": SPH_ACT_MODE_AUTO_D16,
        "SPH_ACT_MODE_STRICT_F32": SPH_ACT_MODE_STRICT_F32,
        "SPH_ACT_MODE_FAST_Q8": SPH_ACT_MODE_FAST_Q8,
    },
}

_ACT_MODE_NAMES: Dict[int, str] = {
    SPH_ACT_MODE_AUTO_D16: "auto_d16",
    SPH_ACT_MODE_STRICT_F32: "strict_f32",
    SPH_ACT_MODE_FAST_Q8: "fast_q8",
}

_GUARD_MODE_NAMES: Dict[int, str] = {
    SPH_GUARD_MODE_STRICT_PASSPORT: "off",
    SPH_GUARD_MODE_ACTIVE: "active",
    SPH_GUARD_MODE_DRY_RUN: "dry-run",
}

SPH_PASSPORT_MAX_EOS_IDS = 8
SPH_ROPE_MAX_AXES = 8
SPH_SPEC_MAX_DRAFT_LEN = 8
SPH_ASR_V14_MAX_TOPK = 8
SPH_GPU_RESIDENCY_CPU_ONLY = 0
SPH_GPU_RESIDENCY_GPU_RAM = 1
SPH_GPU_RESIDENCY_FULL = 2

SPH_ASR_V14_MAX_TDT_DURATIONS = 8
UINT32_MAX = 0xFFFFFFFF

_BACKEND_MAP = {
    "auto": SPH_RUNTIME_BACKEND_AUTO,
    "cpu": SPH_RUNTIME_BACKEND_CPU_SIMD,
    "metal": SPH_RUNTIME_BACKEND_METAL,
    "cuda": SPH_RUNTIME_BACKEND_CUDA,
}

_GUARD_MAP = {
    "off": SPH_GUARD_MODE_STRICT_PASSPORT,
    "strict": SPH_GUARD_MODE_STRICT_PASSPORT,
    "active": SPH_GUARD_MODE_ACTIVE,
    "dry-run": SPH_GUARD_MODE_DRY_RUN,
    "dry_run": SPH_GUARD_MODE_DRY_RUN,
}


# --------------------------------------------------------------------------- #
# Exact C11 ABI Struct Definitions (verified against `SPH_STATIC_ASSERT`)
# --------------------------------------------------------------------------- #


class SphError(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("status", ctypes.c_int32),
        ("section_type", ctypes.c_uint32),
        ("item_index", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("byte_offset", ctypes.c_uint64),
    ]


class SphExecutionPassport(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("has_passport", ctypes.c_uint32),
        ("do_sample", ctypes.c_uint32),
        ("temperature", ctypes.c_float),
        ("top_p", ctypes.c_float),
        ("top_k", ctypes.c_uint32),
        ("presence_penalty", ctypes.c_float),
        ("repeat_penalty", ctypes.c_float),
        ("max_new_tokens", ctypes.c_uint32),
        ("audio_dither", ctypes.c_float),
        ("pp_reset_on_think", ctypes.c_uint32),
        ("has_audio_dither", ctypes.c_uint32),
        ("eos_count", ctypes.c_uint32),
        ("eos_ids", ctypes.c_uint32 * SPH_PASSPORT_MAX_EOS_IDS),
        ("bos_token_id", ctypes.c_int32),
        ("decoder_start_token_id", ctypes.c_int32),
        ("pad_token_id", ctypes.c_int32),
        ("think_open_token_id", ctypes.c_uint32),
        ("think_close_token_id", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("profile_name", ctypes.c_char * 32),
        ("generation_source", ctypes.c_char * 64),
        ("generation_source_sha256", ctypes.c_uint8 * 32),
        ("processor_source", ctypes.c_char * 64),
        ("processor_source_sha256", ctypes.c_uint8 * 32),
    ]


class SphStateSlotInfo(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("layer_idx", ctypes.c_uint32),
        ("codec_id", ctypes.c_uint32),
        ("capacity_tokens", ctypes.c_uint32),
        ("used_tokens", ctypes.c_uint32),
        ("allocated_bytes", ctypes.c_uint64),
        ("kind", ctypes.c_char * 32),
        ("slot_name", ctypes.c_char * 32),
        ("pos_mode", ctypes.c_char * 16),
    ]


class SphSessionConfig(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("max_seq", ctypes.c_uint32),
        ("max_batch_tokens", ctypes.c_uint32),
        ("backend_kind", ctypes.c_uint32),
        ("guard_mode", ctypes.c_uint32),
        ("strict_passport_override", ctypes.c_uint32),
        ("use_dither_override", ctypes.c_uint32),
        ("audio_dither", ctypes.c_float),
        ("num_threads", ctypes.c_uint32),
        ("memory_budget_bytes", ctypes.c_uint64),
        ("allowed_cpu_isa_mask", ctypes.c_uint64),
        ("audio_dither_seed", ctypes.c_uint64),
        ("random_seed", ctypes.c_uint64),
        ("passport_override_mask", ctypes.c_uint32),
        ("override_do_sample", ctypes.c_uint32),
        ("override_temperature", ctypes.c_float),
        ("override_top_p", ctypes.c_float),
        ("override_top_k", ctypes.c_uint32),
        ("override_presence_penalty", ctypes.c_float),
        ("override_repeat_penalty", ctypes.c_float),
        ("override_max_new_tokens", ctypes.c_uint32),
        ("use_explicit_rope_axes", ctypes.c_uint32),
        ("rope_axes", ctypes.c_int32 * SPH_ROPE_MAX_AXES),
        ("reserved_rope_pad", ctypes.c_uint32),
        ("profile_name", ctypes.c_char_p),
        ("external_passport", ctypes.POINTER(SphExecutionPassport)),
    ]


class SphExecutedPolicy(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("max_seq", ctypes.c_uint32),
        ("sink_tokens", ctypes.c_uint32),
        ("local_tokens", ctypes.c_uint32),
        ("topk_tokens", ctypes.c_uint32),
        ("active_on_prefill", ctypes.c_uint32),
        ("active_on_decode", ctypes.c_uint32),
        ("coverage_ratio", ctypes.c_float),
        ("guard_mode", ctypes.c_uint32),
        ("guard_triggers", ctypes.c_uint32),
        ("passport_do_sample", ctypes.c_uint32),
        ("passport_temperature", ctypes.c_float),
        ("passport_presence_penalty", ctypes.c_float),
        ("passport_override", ctypes.c_uint32),
        ("passport_override_mask", ctypes.c_uint32),
        ("encoder_bytes_resident", ctypes.c_uint64),
        ("kv_bytes_allocated", ctypes.c_uint64),
        ("arch_id", ctypes.c_char * 64),
        ("backend_name", ctypes.c_char * 32),
        ("score_space", ctypes.c_char * 32),
        ("passport_profile", ctypes.c_char * 32),
        ("passport_source", ctypes.c_char * 64),
        ("passport_source_sha256", ctypes.c_uint8 * 32),
    ]


class SphLoopGuardStepResult(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("triggered", ctypes.c_uint32),
        ("channel_mask", ctypes.c_uint32),
        ("shadow_lo", ctypes.c_uint32),
        ("shadow_hi", ctypes.c_uint32),
        ("in_reasoning_phase", ctypes.c_uint32),
        ("detected_period", ctypes.c_uint32),
        ("total_triggers", ctypes.c_uint32),
        ("cone_r_w", ctypes.c_float),
        ("global_novelty_w", ctypes.c_float),
        ("local_uniq_ratio_w", ctypes.c_float),
    ]


class SphGpuSessionOptionsV12(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("max_gpu_layers", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("gpu_memory_budget_bytes", ctypes.c_uint64),
        ("activation_mode", ctypes.c_uint32),
        ("lm_head_mode", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("reserved1", ctypes.c_uint32),
    ]


class SphGpuResidencyStatsV12(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("residency_tier", ctypes.c_uint32),
        ("total_layers", ctypes.c_uint32),
        ("gpu_layers", ctypes.c_uint32),
        ("cpu_layers", ctypes.c_uint32),
        ("unified_memory", ctypes.c_uint32),
        ("cuda_graph_active", ctypes.c_uint32),
        ("swizzle_active", ctypes.c_uint32),
        ("pingpong_active", ctypes.c_uint32),
        ("vram_weights_bytes", ctypes.c_uint64),
        ("vram_state_bytes", ctypes.c_uint64),
        ("vram_scratch_bytes", ctypes.c_uint64),
        ("vram_budget_bytes", ctypes.c_uint64),
        ("vram_total_bytes", ctypes.c_uint64),
        ("cpu_fallback_bytes", ctypes.c_uint64),
    ]


class SphSpecSessionOptionsV12b(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("sphota_enabled", ctypes.c_uint32),
        ("sphota_slots", ctypes.c_uint32),
        ("sphota_min_order", ctypes.c_uint32),
        ("sphota_max_order", ctypes.c_uint32),
        ("mtp_enabled", ctypes.c_uint32),
        ("max_draft_len", ctypes.c_uint32),
        ("mtp_draft_vocab_limit", ctypes.c_uint32),
        ("mtp_draft_vocab_fast_limit", ctypes.c_uint32),
        ("spec_flags", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
    ]


class SphSpecStepResultV12b(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("num_drafted", ctypes.c_uint32),
        ("num_verified", ctypes.c_uint32),
        ("num_committed", ctypes.c_uint32),
        ("draft_source", ctypes.c_uint32),
        ("loop_guard_truncated", ctypes.c_uint32),
        ("eos_hit", ctypes.c_uint32),
        ("committed_ids", ctypes.c_uint32 * (SPH_SPEC_MAX_DRAFT_LEN + 1)),
        ("reserved0", ctypes.c_uint32),
    ]


class SphSpecStatsV12b(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("mtp_active", ctypes.c_uint32),
        ("mtp_resident_on_gpu", ctypes.c_uint32),
        ("sphota_active", ctypes.c_uint32),
        ("max_draft_len", ctypes.c_uint32),
        ("accepted_tokens", ctypes.c_uint64),
        ("verified_tokens", ctypes.c_uint64),
        ("draft_steps", ctypes.c_uint64),
        ("sphota_hits", ctypes.c_uint64),
        ("sphota_accepted", ctypes.c_uint64),
        ("mtp_calls", ctypes.c_uint64),
        ("mtp_accepted", ctypes.c_uint64),
        ("rollbacks", ctypes.c_uint64),
        ("loop_guard_truncations", ctypes.c_uint64),
        ("spec_state_bytes", ctypes.c_uint64),
        ("spec_vram_bytes", ctypes.c_uint64),
    ]


class SphSessionConfigV12c(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("kv_k_codec", ctypes.c_uint32),
        ("kv_v_codec", ctypes.c_uint32),
        ("kv_rope_codec", ctypes.c_uint32),
        ("kv_rope_layout", ctypes.c_uint32),
        ("kv_group_size", ctypes.c_uint32),
        ("kv_vr_calib_tokens", ctypes.c_uint32),
        ("sparse_kind", ctypes.c_uint32),
        ("sparse_mode", ctypes.c_uint32),
        ("sparse_group_size", ctypes.c_uint32),
        ("sparse_sink_tokens", ctypes.c_uint32),
        ("sparse_local_tokens", ctypes.c_uint32),
        ("sparse_topk_tokens", ctypes.c_uint32),
        ("sparse_active_on_prefill", ctypes.c_uint32),
        ("sparse_active_on_decode", ctypes.c_uint32),
        ("cat0_cone_weight", ctypes.c_float),
        ("cat0_rmax", ctypes.c_float),
        ("prefill_chunk_cap", ctypes.c_uint32),
        ("prefill_mode", ctypes.c_uint32),
        ("protofold_sink_guard", ctypes.c_uint32),
        ("protofold_tail_guard", ctypes.c_uint32),
        ("protofold_min_cos", ctypes.c_float),
        ("protofold_min_keep_frac", ctypes.c_float),
        ("flags", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
    ]


class SphExecutedPolicyV12c(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("effective_kv_k_codec", ctypes.c_uint32),
        ("effective_kv_v_codec", ctypes.c_uint32),
        ("effective_kv_rope_codec", ctypes.c_uint32),
        ("effective_kv_rope_layout", ctypes.c_uint32),
        ("kv_fwht64_active", ctypes.c_uint32),
        ("vr_calib_locked", ctypes.c_uint32),
        ("vr_raw", ctypes.c_float),
        ("vr_corrected", ctypes.c_float),
        ("attn_scale_mul", ctypes.c_float),
        ("sparse_kind", ctypes.c_uint32),
        ("sparse_mode", ctypes.c_uint32),
        ("sparse_group_size", ctypes.c_uint32),
        ("sparse_sink_tokens", ctypes.c_uint32),
        ("sparse_local_tokens", ctypes.c_uint32),
        ("sparse_topk_tokens", ctypes.c_uint32),
        ("sparse_active_on_prefill", ctypes.c_uint32),
        ("sparse_active_on_decode", ctypes.c_uint32),
        ("prefill_qpool4_active", ctypes.c_uint32),
        ("last_t_in_S", ctypes.c_uint32),
        ("last_local_window_complete", ctypes.c_uint32),
        ("last_coverage_ratio", ctypes.c_float),
        ("last_sink_fraction", ctypes.c_float),
        ("last_middle_fraction", ctypes.c_float),
        ("last_local_fraction", ctypes.c_float),
        ("last_discarded_mass", ctypes.c_float),
        ("cat0_pole_blocks_ready", ctypes.c_uint32),
        ("prefill_chunk_cap", ctypes.c_uint32),
        ("prefill_mode", ctypes.c_uint32),
        ("m103_active", ctypes.c_uint32),
        ("protofold_active", ctypes.c_uint32),
        ("m103_pruned_tokens", ctypes.c_uint64),
        ("protofold_folded_tokens", ctypes.c_uint64),
        ("protofold_total_mlp_tokens", ctypes.c_uint64),
        ("kv_bytes_compressed", ctypes.c_uint64),
        ("kv_bytes_fp32_baseline", ctypes.c_uint64),
        ("sparse_index_bytes", ctypes.c_uint64),
        ("protofold_scratch_bytes", ctypes.c_uint64),
    ]


class SphSessionConfigV15(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("max_batch", ctypes.c_uint32),
        ("max_input_len", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("reserved1", ctypes.c_uint64),
        ("reserved2", ctypes.c_uint64),
        ("reserved3", ctypes.c_uint64),
    ]


class SphPrefixCheckpointInfoV15(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("checkpoint_enabled", ctypes.c_uint32),
        ("checkpoint_valid", ctypes.c_uint32),
        ("checkpoint_pos", ctypes.c_uint32),
        ("current_seq_pos", ctypes.c_uint32),
        ("checkpoint_host_bytes", ctypes.c_uint64),
        ("checkpoint_vram_bytes", ctypes.c_uint64),
    ]


class SphMoeStreamOptionsV13(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("requested_tier", ctypes.c_uint32),
        ("auto_downgrade", ctypes.c_uint32),
        ("resident_capsule_slots", ctypes.c_uint32),
        ("prefetch_mode", ctypes.c_uint32),
        ("prefetch_ring_depth", ctypes.c_uint32),
        ("io_worker_threads", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("vram_budget_bytes", ctypes.c_uint64),
        ("ram_budget_bytes", ctypes.c_uint64),
        ("reserved1", ctypes.c_uint64),
    ]


class SphAsrModelInfoV14(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("asr_family", ctypes.c_uint32),
        ("head_kind", ctypes.c_uint32),
        ("sample_rate_hz", ctypes.c_uint32),
        ("n_mels", ctypes.c_uint32),
        ("n_fft", ctypes.c_uint32),
        ("hop_length", ctypes.c_uint32),
        ("subsampling_factor", ctypes.c_uint32),
        ("max_audio_frames", ctypes.c_uint32),
        ("max_text_ctx", ctypes.c_uint32),
        ("vocab_size", ctypes.c_uint32),
        ("enc_layers", ctypes.c_uint32),
        ("enc_hidden", ctypes.c_uint32),
        ("dec_layers", ctypes.c_uint32),
        ("dec_hidden", ctypes.c_uint32),
        ("blank_token_id", ctypes.c_uint32),
        ("sot_token_id", ctypes.c_uint32),
        ("eot_token_id", ctypes.c_uint32),
        ("num_tdt_durations", ctypes.c_uint32),
        ("tdt_durations", ctypes.c_uint8 * SPH_ASR_V14_MAX_TDT_DURATIONS),
        ("frame_shift_ms", ctypes.c_float),
        ("info_flags", ctypes.c_uint32),
    ]


class SphAsrDecodeOptionsV14(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("beam_size", ctypes.c_uint32),
        ("max_output_tokens", ctypes.c_uint32),
        ("max_symbols_per_step", ctypes.c_uint32),
        ("topk_per_token", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("suppress_blank", ctypes.c_uint32),
        ("length_penalty", ctypes.c_float),
        ("blank_penalty", ctypes.c_float),
        ("reserved0", ctypes.c_uint32),
        ("reserved1", ctypes.c_uint32),
    ]


class SphAsrBatchOptionsV14(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("enc_batch_size", ctypes.c_uint32),
        ("dec_batch_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("decode_opts", SphAsrDecodeOptionsV14),
    ]


class SphAsrTokenV14(ctypes.Structure):
    _fields_ = [
        ("token_id", ctypes.c_uint32),
        ("frame_idx", ctypes.c_uint32),
        ("duration_frames", ctypes.c_uint32),
        ("topk_count", ctypes.c_uint32),
        ("log_prob", ctypes.c_float),
        ("confidence", ctypes.c_float),
        ("topk_ids", ctypes.c_uint32 * SPH_ASR_V14_MAX_TOPK),
        ("topk_logprobs", ctypes.c_float * SPH_ASR_V14_MAX_TOPK),
    ]


class SphAsrResultV14(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("asr_family", ctypes.c_uint32),
        ("head_kind", ctypes.c_uint32),
        ("num_tokens", ctypes.c_uint32),
        ("enc_frames", ctypes.c_uint32),
        ("truncated", ctypes.c_uint32),
        ("encoder_unloaded", ctypes.c_uint32),
        ("gpu_encoder_active", ctypes.c_uint32),
        ("gpu_decoder_active", ctypes.c_uint32),
        ("total_log_prob", ctypes.c_float),
        ("audio_duration_sec", ctypes.c_float),
        ("encode_ms", ctypes.c_float),
        ("decode_ms", ctypes.c_float),
    ]


class SphGpuCaps(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("compiled_backends_mask", ctypes.c_uint32),
        ("available_backends_mask", ctypes.c_uint32),
        ("metal_device_count", ctypes.c_uint32),
        ("cuda_device_count", ctypes.c_uint32),
    ]


class SphRuntimePerfTelemetryV11(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("activation_mode", ctypes.c_uint32),
        ("lm_head_mode", ctypes.c_uint32),
        ("num_threads", ctypes.c_uint32),
        ("repack_layout_ver", ctypes.c_uint32),
        ("repack_tensors", ctypes.c_uint32),
        ("repack_cache_hits", ctypes.c_uint32),
        ("repack_cache_writes", ctypes.c_uint32),
        ("detected_p_cores", ctypes.c_uint32),
    ]


# Import-time ABI layout verification (exact parity with include/sph/*.h, active even under python3 -O)
def _verify_abi_struct_sizes() -> None:
    expected = [
        ("SphError", ctypes.sizeof(SphError), 32),
        ("SphExecutionPassport", ctypes.sizeof(SphExecutionPassport), 336),
        ("SphStateSlotInfo", ctypes.sizeof(SphStateSlotInfo), 112),
        ("SphExecutedPolicy", ctypes.sizeof(SphExecutedPolicy), 336),
        ("SphLoopGuardStepResult", ctypes.sizeof(SphLoopGuardStepResult), 48),
        ("SphGpuSessionOptionsV12", ctypes.sizeof(SphGpuSessionOptionsV12), 40),
        ("SphGpuResidencyStatsV12", ctypes.sizeof(SphGpuResidencyStatsV12), 88),
        ("SphSpecSessionOptionsV12b", ctypes.sizeof(SphSpecSessionOptionsV12b), 48),
        ("SphSpecStepResultV12b", ctypes.sizeof(SphSpecStepResultV12b), 72),
        ("SphSpecStatsV12b", ctypes.sizeof(SphSpecStatsV12b), 112),
        ("SphSessionConfigV12c", ctypes.sizeof(SphSessionConfigV12c), 104),
        ("SphExecutedPolicyV12c", ctypes.sizeof(SphExecutedPolicyV12c), 184),
        ("SphSessionConfigV15", ctypes.sizeof(SphSessionConfigV15), 48),
        ("SphPrefixCheckpointInfoV15", ctypes.sizeof(SphPrefixCheckpointInfoV15), 40),
        ("SphMoeStreamOptionsV13", ctypes.sizeof(SphMoeStreamOptionsV13), 64),
        ("SphAsrModelInfoV14", ctypes.sizeof(SphAsrModelInfoV14), 96),
        ("SphAsrDecodeOptionsV14", ctypes.sizeof(SphAsrDecodeOptionsV14), 48),
        ("SphAsrBatchOptionsV14", ctypes.sizeof(SphAsrBatchOptionsV14), 72),
        ("SphAsrTokenV14", ctypes.sizeof(SphAsrTokenV14), 88),
        ("SphAsrResultV14", ctypes.sizeof(SphAsrResultV14), 56),
        ("SphGpuCaps", ctypes.sizeof(SphGpuCaps), 24),
        ("SphRuntimePerfTelemetryV11", ctypes.sizeof(SphRuntimePerfTelemetryV11), 40),
    ]
    if ctypes.sizeof(ctypes.c_void_p) == 8:
        expected.append(("SphSessionConfig", ctypes.sizeof(SphSessionConfig), 160))
    for name, got, exp in expected:
        if got != exp:
            raise RuntimeError(f"ABI sizeof({name}) mismatch: got {got}, expected {exp}")


_verify_abi_struct_sizes()


# --------------------------------------------------------------------------- #
# Library Loader & Binding
# --------------------------------------------------------------------------- #


class CuckooError(RuntimeError):
    """Raised when a `libsph_shared` C11 API call returns non-zero status."""

    def __init__(self, op: str, status: int, err: Optional[SphError] = None):
        sname = _SPH_STATUS_NAMES.get(status, "UNKNOWN")
        detail = f"{op} failed with status={status} ({sname})"
        if err is not None:
            detail += (
                f" (section={err.section_type}, item={err.item_index}, "
                f"offset={err.byte_offset})"
            )
        super().__init__(detail)
        self.op = op
        self.status = status


def _eval_c_uint_expr(expr: str) -> Optional[int]:
    s = re.sub(r"/\*.*?\*/", "", expr).strip()
    s = re.sub(r"//.*$", "", s).strip()
    s = s.replace("(uint32_t)", "").strip()
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        balanced = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i + 1 < len(s):
                    balanced = False
                    break
        if balanced and depth == 0:
            s = s[1:-1].strip()
        else:
            break
    m_shift = re.fullmatch(r"(?:\(?1U?\)?)\s*<<\s*(\d+)U?", s)
    if m_shift:
        return 1 << int(m_shift.group(1))
    m_num = re.fullmatch(r"(0x[0-9a-fA-F]+|\d+)U?", s)
    if m_num:
        return int(m_num.group(1), 0)
    return None


def verify_abi_constants_against_header(
    sph_format_h: Optional[Union[str, os.PathLike[str]]] = None
) -> Dict[str, int]:
    """Verify `SPH_OK`/`SPH_ERR_*` and v19/v2.0-turbo flags against `include/sph/*.h`."""
    if sph_format_h is None:
        hdr_path = Path(__file__).resolve().parent.parent / "include" / "sph" / "sph_format.h"
    else:
        hdr_path = Path(sph_format_h)
    text = hdr_path.read_text(encoding="utf-8")
    m = re.search(r"typedef\s+enum\s+sph_status\s*\{(.*?)\}\s*sph_status_t\s*;", text, re.S)
    if not m:
        raise ValueError(f"Could not locate `enum sph_status` in {hdr_path}")
    header_vals: Dict[str, int] = {}
    for name, val in re.findall(r"\b(SPH_(?:OK|ERR_[A-Z0-9_]+))\s*=\s*(\d+)", m.group(1)):
        header_vals[name] = int(val)
    if not header_vals:
        raise ValueError(f"No SPH_OK/SPH_ERR_* entries parsed from {hdr_path}")
    missing = sorted(set(header_vals) - set(SPH_STATUS_MAP))
    extra = sorted(set(SPH_STATUS_MAP) - set(header_vals))
    mismatched = [
        f"{k}: py={SPH_STATUS_MAP[k]} != h={header_vals[k]}"
        for k in sorted(set(header_vals) & set(SPH_STATUS_MAP))
        if SPH_STATUS_MAP[k] != header_vals[k]
    ]
    if missing or extra or mismatched:
        raise RuntimeError(
            f"ABI status drift vs {hdr_path}: "
            f"missing={missing}, extra={extra}, mismatched={mismatched}"
        )

    verified = dict(header_vals)
    hdr_dir = hdr_path.parent
    for fname, expected_map in _ABI_EXTRA_CONSTANTS.items():
        sib = hdr_dir / fname
        if not sib.is_file():
            continue
        sib_text = sib.read_text(encoding="utf-8")
        found_defs: Dict[str, int] = {}
        for d_name, d_expr in re.findall(r"^\s*#define\s+(SPH_[A-Z0-9_]+)\s+([^\n]+)$", sib_text, re.M):
            v = _eval_c_uint_expr(d_expr)
            if v is not None:
                found_defs[d_name] = v
        for e_name, e_val in re.findall(r"\b(SPH_ACT_MODE_[A-Z0-9_]+)\s*=\s*(\d+)", sib_text):
            found_defs[e_name] = int(e_val)
        bad_extra: List[str] = []
        for k, py_v in expected_map.items():
            if k not in found_defs:
                bad_extra.append(f"{k}: missing in {fname}")
            elif found_defs[k] != py_v:
                bad_extra.append(f"{k}: py={py_v} != h={found_defs[k]}")
            else:
                verified[k] = py_v
        if bad_extra:
            raise RuntimeError(f"ABI flag drift vs {sib}: {bad_extra}")
    return verified


def _extract_fallback_eos_from_tokenizer_bytes(
    raw: bytes, vocab_limit: int
) -> List[int]:
    """Extract fallback EOS IDs (`<|im_end|>`, `<|endoftext|>`, `<|eot_id|>`, `</s>`)."""
    try:
        obj = json.loads(raw.decode("utf-8", errors="replace"))
    except Exception:
        return []
    if not isinstance(obj, dict):
        return []
    found: List[int] = []
    seen = set()

    def _add(tid: object) -> None:
        if isinstance(tid, int) and 0 <= tid < (vocab_limit if vocab_limit > 0 else (1 << 20)):
            if tid not in seen:
                seen.add(tid)
                found.append(tid)

    added = obj.get("added_tokens")
    if isinstance(added, list):
        by_content: Dict[str, int] = {}
        for item in added:
            if isinstance(item, dict):
                c = item.get("content")
                tid = item.get("id")
                if isinstance(c, str) and isinstance(tid, int):
                    by_content[c] = tid
        for tok in _FALLBACK_EOS_TOKENS:
            if tok in by_content:
                _add(by_content[tok])

    model_obj = obj.get("model")
    if isinstance(model_obj, dict):
        vocab = model_obj.get("vocab")
        if isinstance(vocab, dict):
            for tok in _FALLBACK_EOS_TOKENS:
                if tok in vocab:
                    _add(vocab[tok])

    return found


def _default_lib_names() -> List[str]:
    if sys.platform == "darwin":
        return ["libsph_shared.dylib"]
    if sys.platform == "win32":
        return ["sph_shared.dll", "libsph_shared.dll"]
    return ["libsph_shared.so"]


def find_library(lib_path: Optional[Union[str, os.PathLike[str]]] = None) -> str:
    """Locate `libsph_shared.{dylib,so,dll}` relative to bundle or env."""
    if lib_path:
        p = Path(lib_path)
        if p.is_file():
            return str(p)
        raise FileNotFoundError(f"Cuckoo shared library not found at: {p}")

    env_p = os.environ.get("CUCKOO_LIB_PATH")
    if env_p and Path(env_p).is_file():
        return env_p

    here = Path(__file__).resolve().parent
    names = _default_lib_names()
    search_dirs = [
        here.parent / "lib",
        here / "lib",
        here,
        here.parent / "bin",
    ]
    for d in search_dirs:
        for name in names:
            cand = d / name
            if cand.is_file():
                return str(cand)
    return names[0]


_LIB_CACHE: Dict[str, ctypes.CDLL] = {}


def load_library(lib_path: Optional[Union[str, os.PathLike[str]]] = None) -> ctypes.CDLL:
    resolved = find_library(lib_path)
    if resolved in _LIB_CACHE:
        return _LIB_CACHE[resolved]

    lib = ctypes.CDLL(resolved)
    c_vp = ctypes.c_void_p

    # Init helpers
    lib.sph_error_init.argtypes = [ctypes.POINTER(SphError)]
    lib.sph_error_init.restype = None
    lib.sph_execution_passport_init.argtypes = [ctypes.POINTER(SphExecutionPassport)]
    lib.sph_execution_passport_init.restype = None
    lib.sph_session_config_init.argtypes = [ctypes.POINTER(SphSessionConfig)]
    lib.sph_session_config_init.restype = None
    lib.sph_executed_policy_init.argtypes = [ctypes.POINTER(SphExecutedPolicy)]
    lib.sph_executed_policy_init.restype = None
    lib.sph_loop_guard_step_result_init.argtypes = [ctypes.POINTER(SphLoopGuardStepResult)]
    lib.sph_loop_guard_step_result_init.restype = None
    lib.sph_gpu_session_options_v12_init.argtypes = [ctypes.POINTER(SphGpuSessionOptionsV12)]
    lib.sph_gpu_session_options_v12_init.restype = None
    lib.sph_gpu_residency_stats_v12_init.argtypes = [ctypes.POINTER(SphGpuResidencyStatsV12)]
    lib.sph_gpu_residency_stats_v12_init.restype = None
    lib.sph_spec_session_options_v12b_init.argtypes = [ctypes.POINTER(SphSpecSessionOptionsV12b)]
    lib.sph_spec_session_options_v12b_init.restype = None
    lib.sph_spec_step_result_v12b_init.argtypes = [ctypes.POINTER(SphSpecStepResultV12b)]
    lib.sph_spec_step_result_v12b_init.restype = None
    lib.sph_spec_stats_v12b_init.argtypes = [ctypes.POINTER(SphSpecStatsV12b)]
    lib.sph_spec_stats_v12b_init.restype = None
    lib.sph_session_config_v12c_init.argtypes = [ctypes.POINTER(SphSessionConfigV12c)]
    lib.sph_session_config_v12c_init.restype = None
    lib.sph_executed_policy_v12c_init.argtypes = [ctypes.POINTER(SphExecutedPolicyV12c)]
    lib.sph_executed_policy_v12c_init.restype = None
    lib.sph_state_slot_info_init.argtypes = [ctypes.POINTER(SphStateSlotInfo)]
    lib.sph_state_slot_info_init.restype = None
    lib.sph_moe_stream_options_v13_init.argtypes = [ctypes.POINTER(SphMoeStreamOptionsV13)]
    lib.sph_moe_stream_options_v13_init.restype = None
    if hasattr(lib, "sph_session_config_v15_init"):
        lib.sph_session_config_v15_init.argtypes = [ctypes.POINTER(SphSessionConfigV15)]
        lib.sph_session_config_v15_init.restype = None
    if hasattr(lib, "sph_prefix_checkpoint_info_v15_init"):
        lib.sph_prefix_checkpoint_info_v15_init.argtypes = [ctypes.POINTER(SphPrefixCheckpointInfoV15)]
        lib.sph_prefix_checkpoint_info_v15_init.restype = None
    lib.sph_asr_model_info_v14_init.argtypes = [ctypes.POINTER(SphAsrModelInfoV14)]
    lib.sph_asr_model_info_v14_init.restype = None
    lib.sph_asr_decode_options_v14_init.argtypes = [ctypes.POINTER(SphAsrDecodeOptionsV14)]
    lib.sph_asr_decode_options_v14_init.restype = None
    lib.sph_asr_batch_options_v14_init.argtypes = [ctypes.POINTER(SphAsrBatchOptionsV14)]
    lib.sph_asr_batch_options_v14_init.restype = None
    lib.sph_asr_result_v14_init.argtypes = [ctypes.POINTER(SphAsrResultV14)]
    lib.sph_asr_result_v14_init.restype = None
    lib.sph_gpu_caps_init.argtypes = [ctypes.POINTER(SphGpuCaps)]
    lib.sph_gpu_caps_init.restype = None
    lib.sph_gpu_detect_caps.argtypes = [ctypes.POINTER(SphGpuCaps), ctypes.POINTER(SphError)]
    lib.sph_gpu_detect_caps.restype = ctypes.c_int32
    lib.sph_runtime_perf_telemetry_v11_init.argtypes = [ctypes.POINTER(SphRuntimePerfTelemetryV11)]
    lib.sph_runtime_perf_telemetry_v11_init.restype = None
    lib.sph_runtime_get_perf_telemetry_v11.argtypes = [
        c_vp,
        ctypes.POINTER(SphRuntimePerfTelemetryV11),
    ]
    lib.sph_runtime_get_perf_telemetry_v11.restype = ctypes.c_int32

    # Model API
    lib.sph_runtime_model_open.argtypes = [
        ctypes.c_char_p,
        c_vp,
        ctypes.POINTER(c_vp),
        ctypes.POINTER(SphError),
    ]
    lib.sph_runtime_model_open.restype = ctypes.c_int32

    lib.sph_runtime_model_close.argtypes = [c_vp]
    lib.sph_runtime_model_close.restype = None

    lib.sph_runtime_model_arch_id.argtypes = [c_vp]
    lib.sph_runtime_model_arch_id.restype = ctypes.c_char_p

    lib.sph_runtime_model_vocab_size.argtypes = [c_vp]
    lib.sph_runtime_model_vocab_size.restype = ctypes.c_uint32

    lib.sph_runtime_model_passport.argtypes = [c_vp, ctypes.POINTER(SphExecutionPassport)]
    lib.sph_runtime_model_passport.restype = ctypes.c_int32

    lib.sph_runtime_model_get_asr_info_v14.argtypes = [c_vp, ctypes.POINTER(SphAsrModelInfoV14)]
    lib.sph_runtime_model_get_asr_info_v14.restype = ctypes.c_int32

    lib.sph_runtime_model_get_asset_bytes_v14.argtypes = [
        c_vp,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(SphError),
    ]
    lib.sph_runtime_model_get_asset_bytes_v14.restype = ctypes.c_int32

    # Session API
    lib.sph_runtime_session_create.argtypes = [
        c_vp,
        ctypes.POINTER(SphSessionConfig),
        ctypes.POINTER(c_vp),
        ctypes.POINTER(SphError),
    ]
    lib.sph_runtime_session_create.restype = ctypes.c_int32

    lib.sph_runtime_session_create_v12.argtypes = [
        c_vp,
        ctypes.POINTER(SphSessionConfig),
        ctypes.POINTER(SphGpuSessionOptionsV12),
        ctypes.POINTER(c_vp),
        ctypes.POINTER(SphError),
    ]
    lib.sph_runtime_session_create_v12.restype = ctypes.c_int32

    lib.sph_runtime_session_create_v13.argtypes = [
        c_vp,
        ctypes.POINTER(SphSessionConfig),
        ctypes.POINTER(SphGpuSessionOptionsV12),
        ctypes.POINTER(SphSpecSessionOptionsV12b),
        ctypes.POINTER(SphSessionConfigV12c),
        ctypes.POINTER(SphMoeStreamOptionsV13),
        ctypes.POINTER(c_vp),
        ctypes.POINTER(SphError),
    ]
    lib.sph_runtime_session_create_v13.restype = ctypes.c_int32

    if hasattr(lib, "sph_runtime_session_create_v15"):
        lib.sph_runtime_session_create_v15.argtypes = [
            c_vp,
            ctypes.POINTER(SphSessionConfig),
            ctypes.POINTER(SphGpuSessionOptionsV12),
            ctypes.POINTER(SphSpecSessionOptionsV12b),
            ctypes.POINTER(SphSessionConfigV12c),
            ctypes.POINTER(SphMoeStreamOptionsV13),
            ctypes.POINTER(SphSessionConfigV15),
            ctypes.POINTER(c_vp),
            ctypes.POINTER(SphError),
        ]
        lib.sph_runtime_session_create_v15.restype = ctypes.c_int32

    lib.sph_runtime_session_destroy.argtypes = [c_vp]
    lib.sph_runtime_session_destroy.restype = None

    lib.sph_runtime_session_reset.argtypes = [c_vp]
    lib.sph_runtime_session_reset.restype = ctypes.c_int32

    lib.sph_runtime_session_slot_count.argtypes = [c_vp]
    lib.sph_runtime_session_slot_count.restype = ctypes.c_uint32

    lib.sph_runtime_session_get_slot_info.argtypes = [
        c_vp,
        ctypes.c_uint32,
        ctypes.POINTER(SphStateSlotInfo),
    ]
    lib.sph_runtime_session_get_slot_info.restype = ctypes.c_int32

    lib.sph_runtime_session_set_penalty_window_v11.argtypes = [
        c_vp,
        ctypes.c_uint32,
        ctypes.POINTER(SphError),
    ]
    lib.sph_runtime_session_set_penalty_window_v11.restype = ctypes.c_int32

    lib.sph_runtime_session_get_penalty_window_v11.argtypes = [
        c_vp,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.sph_runtime_session_get_penalty_window_v11.restype = ctypes.c_int32

    lib.sph_runtime_get_executed_policy.argtypes = [c_vp, ctypes.POINTER(SphExecutedPolicy)]
    lib.sph_runtime_get_executed_policy.restype = ctypes.c_int32

    lib.sph_runtime_get_executed_policy_v12c.argtypes = [
        c_vp,
        ctypes.POINTER(SphExecutedPolicyV12c),
    ]
    lib.sph_runtime_get_executed_policy_v12c.restype = ctypes.c_int32

    lib.sph_runtime_get_gpu_residency_v12.argtypes = [c_vp, ctypes.POINTER(SphGpuResidencyStatsV12)]
    lib.sph_runtime_get_gpu_residency_v12.restype = ctypes.c_int32

    lib.sph_runtime_get_spec_stats_v12b.argtypes = [c_vp, ctypes.POINTER(SphSpecStatsV12b)]
    lib.sph_runtime_get_spec_stats_v12b.restype = ctypes.c_int32

    if hasattr(lib, "sph_runtime_prefix_checkpoint_save_v15"):
        lib.sph_runtime_prefix_checkpoint_save_v15.argtypes = [
            c_vp,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(SphError),
        ]
        lib.sph_runtime_prefix_checkpoint_save_v15.restype = ctypes.c_int32

    if hasattr(lib, "sph_runtime_get_prefix_checkpoint_info_v15"):
        lib.sph_runtime_get_prefix_checkpoint_info_v15.argtypes = [
            c_vp,
            ctypes.POINTER(SphPrefixCheckpointInfoV15),
        ]
        lib.sph_runtime_get_prefix_checkpoint_info_v15.restype = ctypes.c_int32

    if hasattr(lib, "sph_runtime_session_truncate_kv_v15"):
        lib.sph_runtime_session_truncate_kv_v15.argtypes = [
            c_vp,
            ctypes.c_uint32,
            ctypes.POINTER(SphError),
        ]
        lib.sph_runtime_session_truncate_kv_v15.restype = ctypes.c_int32

    # LLM Eval / Sample / Speculative Step
    lib.sph_runtime_eval_tokens.argtypes = [
        c_vp,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.POINTER(SphError),
    ]
    lib.sph_runtime_eval_tokens.restype = ctypes.c_int32

    lib.sph_runtime_sample_next.argtypes = [
        c_vp,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(SphLoopGuardStepResult),
        ctypes.POINTER(SphError),
    ]
    lib.sph_runtime_sample_next.restype = ctypes.c_int32

    lib.sph_runtime_generate_spec_step_v12b.argtypes = [
        c_vp,
        ctypes.c_uint32,
        ctypes.POINTER(SphSpecStepResultV12b),
        ctypes.POINTER(SphLoopGuardStepResult),
        ctypes.POINTER(SphError),
    ]
    lib.sph_runtime_generate_spec_step_v12b.restype = ctypes.c_int32

    # ASR Transcribe & Unload Encoder (D-07)
    lib.sph_runtime_asr_transcribe_v14.argtypes = [
        c_vp,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.POINTER(SphAsrDecodeOptionsV14),
        ctypes.POINTER(SphAsrTokenV14),
        ctypes.c_uint32,
        ctypes.POINTER(SphAsrResultV14),
        ctypes.POINTER(SphError),
    ]
    lib.sph_runtime_asr_transcribe_v14.restype = ctypes.c_int32

    lib.sph_runtime_asr_transcribe_batch_v14.argtypes = [
        c_vp,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32)),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.POINTER(SphAsrBatchOptionsV14),
        ctypes.POINTER(SphAsrTokenV14),
        ctypes.c_uint32,
        ctypes.POINTER(SphAsrResultV14),
        ctypes.POINTER(SphError),
    ]
    lib.sph_runtime_asr_transcribe_batch_v14.restype = ctypes.c_int32

    lib.sph_runtime_unload_encoder.argtypes = [c_vp, ctypes.POINTER(SphError)]
    lib.sph_runtime_unload_encoder.restype = ctypes.c_int32

    _LIB_CACHE[resolved] = lib
    return lib


# --------------------------------------------------------------------------- #
# WAV Loader & Embedded ASR Vocab Decoder (Zero Dependencies)
# --------------------------------------------------------------------------- #


def load_wav_16k_mono_f32(path: Union[str, os.PathLike[str]]) -> array.array:
    """Load a 16 kHz mono WAV (PCM16/24/32 or IEEE float32) into float32 array."""
    raw = Path(path).read_bytes()
    if len(raw) < 44 or raw[0:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"Not a valid RIFF/WAVE file: {path}")

    pos = 12
    fmt_tag = channels = sample_rate = bps = 0
    pcm_data = b""
    while pos + 8 <= len(raw):
        cid = raw[pos : pos + 4]
        csz = struct.unpack_from("<I", raw, pos + 4)[0]
        pos += 8
        if pos + csz > len(raw):
            break
        if cid == b"fmt " and csz >= 16:
            fmt_tag, channels, sample_rate, _, _, bps = struct.unpack_from("<HHIIHH", raw, pos)
            if fmt_tag == 0xFFFE and csz >= 40:
                fmt_tag = struct.unpack_from("<H", raw, pos + 24)[0]
        elif cid == b"data":
            pcm_data = raw[pos : pos + csz]
        pos += csz + (csz & 1)

    if channels != 1 or sample_rate != 16000:
        raise ValueError(
            f"Expected 16000 Hz mono WAV, got {sample_rate} Hz, {channels} ch ({path})"
        )
    if not pcm_data:
        raise ValueError(f"WAV contains no audio data chunk: {path}")

    out = array.array("f")
    if fmt_tag == 1 and bps == 16:
        samples = array.array("h")
        samples.frombytes(pcm_data)
        if sys.byteorder != "little":
            samples.byteswap()
        scale = 1.0 / 32768.0
        out.extend(s * scale for s in samples)
    elif fmt_tag == 1 and bps == 32:
        samples = array.array("i")
        samples.frombytes(pcm_data)
        if sys.byteorder != "little":
            samples.byteswap()
        scale = 1.0 / 2147483648.0
        out.extend(s * scale for s in samples)
    elif fmt_tag == 3 and bps == 32:
        out.frombytes(pcm_data)
        if sys.byteorder != "little":
            out.byteswap()
    elif fmt_tag == 1 and bps == 24:
        scale = 1.0 / 8388608.0
        n = len(pcm_data) // 3
        mv = memoryview(pcm_data)
        for i in range(n):
            b0, b1, b2 = mv[i * 3], mv[i * 3 + 1], mv[i * 3 + 2]
            v = b0 | (b1 << 8) | (b2 << 16)
            if v & 0x800000:
                v -= 0x1000000
            out.append(v * scale)
    else:
        raise ValueError(f"Unsupported WAV encoding: fmt={fmt_tag}, bps={bps}")
    return out


def _parse_embedded_asr_vocab(raw: bytes) -> Tuple[Dict[int, bytes], Dict[str, int]]:
    """Parse embedded ASR vocabulary JSON or tiktoken base64 asset."""
    vocab: Dict[int, bytes] = {}
    special_tokens: Dict[str, int] = {}
    stripped = raw.lstrip()
    if stripped.startswith((b"{", b"[")):
        obj = json.loads(raw.decode("utf-8"))
        if isinstance(obj, list):
            for idx, piece in enumerate(obj):
                if isinstance(piece, str):
                    vocab[idx] = piece.encode("utf-8")
        elif isinstance(obj, dict):
            if "tokens" in obj and isinstance(obj["tokens"], dict):
                for k, v in obj["tokens"].items():
                    if isinstance(v, int):
                        special_tokens[k] = v
            if "id_to_token" in obj and isinstance(obj["id_to_token"], list):
                for idx, piece in enumerate(obj["id_to_token"]):
                    if isinstance(piece, str):
                        vocab[idx] = piece.encode("utf-8")
            elif "vocab" in obj and isinstance(obj["vocab"], list):
                for idx, piece in enumerate(obj["vocab"]):
                    if isinstance(piece, str):
                        vocab[idx] = piece.encode("utf-8")
            elif "vocab" in obj and isinstance(obj["vocab"], dict):
                for k, v in obj["vocab"].items():
                    if isinstance(v, int):
                        vocab[v] = k.encode("utf-8")
            elif "pieces" in obj and isinstance(obj["pieces"], list):
                for idx, piece in enumerate(obj["pieces"]):
                    if isinstance(piece, str):
                        vocab[idx] = piece.encode("utf-8")
            else:
                # Plain {token: id} or {id_str: token} mapping
                for k, v in obj.items():
                    if isinstance(v, int):
                        vocab[v] = k.encode("utf-8")
                    elif isinstance(v, str) and k.isdigit():
                        vocab[int(k)] = v.encode("utf-8")
        return vocab, special_tokens

    # Tiktoken line format: "<base64_bytes> <rank>"
    for line in raw.splitlines():
        parts = line.strip().split()
        if len(parts) == 2 and parts[1].isdigit():
            try:
                vocab[int(parts[1])] = base64.b64decode(parts[0])
            except Exception:
                continue
    return vocab, special_tokens


def _decode_asr_tokens(
    token_ids: Sequence[int],
    vocab: Dict[int, bytes],
    asr_family: int,
    eot_id: int,
) -> str:
    chunks: List[bytes] = []
    is_whisper = asr_family == SPH_ASR_FAMILY_WHISPER
    for tid in token_ids:
        piece = vocab.get(tid)
        if piece is not None:
            if is_whisper and len(piece) >= 4 and piece.startswith(b"<|") and piece.endswith(b"|>"):
                continue
            if (
                not is_whisper
                and len(piece) == 6
                and piece.startswith(b"<0x")
                and piece.endswith(b">")
            ):
                try:
                    chunks.append(bytes((int(piece[3:5], 16),)))
                    continue
                except ValueError:
                    pass
            chunks.append(piece.replace(b"\xe2\x96\x81", b" "))
        elif is_whisper and vocab and eot_id != UINT32_MAX and tid >= eot_id:
            continue
        else:
            chunks.append(f" <tok:{tid}>".encode("ascii"))
    text = b"".join(chunks).decode("utf-8", errors="replace")
    return text[1:] if text.startswith(" ") else text


# --------------------------------------------------------------------------- #
# High-Level Pythonic API
# --------------------------------------------------------------------------- #


@dataclass
class AsrResult:
    text: str
    token_ids: List[int]
    num_tokens: int
    enc_frames: int
    truncated: bool
    encoder_unloaded: bool
    gpu_encoder_active: bool
    gpu_decoder_active: bool
    audio_duration_sec: float
    encode_ms: float
    decode_ms: float
    rtfx: float
    total_log_prob: float
    encoder_bytes_resident: int
    backend_name: str
    token_frames: List[int] = field(default_factory=list)
    token_topk_ids: List[List[int]] = field(default_factory=list)
    token_topk_logprobs: List[List[float]] = field(default_factory=list)


class CuckooModel:
    """Manages an opened `.sph` model handle (LLM or ASR)."""

    def __init__(
        self,
        model_path: Union[str, os.PathLike[str]],
        lib_path: Optional[Union[str, os.PathLike[str]]] = None,
        tokenizer_path: Optional[Union[str, os.PathLike[str]]] = None,
    ):
        self._lib = load_library(lib_path)
        self._path = str(model_path)
        self._tokenizer_path = str(tokenizer_path) if tokenizer_path is not None else None
        self._handle = ctypes.c_void_p()

        err = SphError()
        self._lib.sph_error_init(ctypes.byref(err))
        st = self._lib.sph_runtime_model_open(
            self._path.encode("utf-8"),
            None,
            ctypes.byref(self._handle),
            ctypes.byref(err),
        )
        if st != SPH_OK or not self._handle.value:
            raise CuckooError("sph_runtime_model_open", st, err)

        self._asr_info = SphAsrModelInfoV14()
        self._lib.sph_asr_model_info_v14_init(ctypes.byref(self._asr_info))
        self._lib.sph_runtime_model_get_asr_info_v14(self._handle, ctypes.byref(self._asr_info))

        self._passport = SphExecutionPassport()
        self._lib.sph_execution_passport_init(ctypes.byref(self._passport))
        self._lib.sph_runtime_model_passport(self._handle, ctypes.byref(self._passport))

        self._asr_vocab: Dict[int, bytes] = {}
        self._cohere_specials: Dict[str, int] = {}
        self._fallback_eos_ids: Optional[List[int]] = None
        if self.is_asr:
            self._load_embedded_asr_vocab()

    @property
    def fallback_eos_ids(self) -> List[int]:
        """Fallback EOS IDs matching `cuckoo_llm` CLI when passport `eos_count == 0`."""
        if self._fallback_eos_ids is not None:
            return list(self._fallback_eos_ids)
        vlim = self.vocab_size
        raw: Optional[bytes] = None
        if self._tokenizer_path:
            tp = Path(self._tokenizer_path)
            if tp.is_file():
                raw = tp.read_bytes()
        if raw is None:
            for key in ("tokenizer_json", "tokenizer.json", "qwen_tokenizer_json"):
                raw = self.get_asset_bytes(key)
                if raw:
                    break
        if raw is None:
            sib = Path(self._path).resolve().parent / "tokenizer.json"
            if sib.is_file():
                raw = sib.read_bytes()
        self._fallback_eos_ids = (
            _extract_fallback_eos_from_tokenizer_bytes(raw, vlim) if raw else []
        )
        return list(self._fallback_eos_ids)

    def _load_embedded_asr_vocab(self) -> None:
        for key in (
            "cohere_vocab_json",
            "whisper_vocab_json",
            "tiktoken_bpe",
            "multilingual_tiktoken",
            "vocab_json",
            "conformer_vocab_json",
        ):
            raw = self.get_asset_bytes(key)
            if raw:
                vocab, specials = _parse_embedded_asr_vocab(raw)
                if vocab:
                    self._asr_vocab = vocab
                    self._cohere_specials = specials
                    return

    @property
    def arch_id(self) -> str:
        raw = self._lib.sph_runtime_model_arch_id(self._handle)
        return raw.decode("utf-8", errors="replace") if raw else ""

    @property
    def vocab_size(self) -> int:
        return int(self._lib.sph_runtime_model_vocab_size(self._handle))

    @property
    def is_asr(self) -> bool:
        return self._asr_info.asr_family != SPH_ASR_FAMILY_NONE

    @property
    def asr_info(self) -> SphAsrModelInfoV14:
        return self._asr_info

    @property
    def passport(self) -> SphExecutionPassport:
        return self._passport

    def get_asset_bytes(self, asset_key: str) -> Optional[bytes]:
        ptr = ctypes.POINTER(ctypes.c_uint8)()
        nbytes = ctypes.c_uint64(0)
        err = SphError()
        self._lib.sph_error_init(ctypes.byref(err))
        st = self._lib.sph_runtime_model_get_asset_bytes_v14(
            self._handle,
            asset_key.encode("utf-8"),
            ctypes.byref(ptr),
            ctypes.byref(nbytes),
            ctypes.byref(err),
        )
        if st != SPH_OK or not ptr or nbytes.value == 0:
            return None
        return ctypes.string_at(ptr, int(nbytes.value))

    def create_session(
        self,
        *,
        backend: str = "auto",
        max_seq: int = 0,
        max_batch_tokens: int = 0,
        threads: int = 0,
        seed: int = 42,
        profile: Optional[str] = None,
        guard_mode: str = "active",
        compute: str = "turbo",
        swizzle: Optional[bool] = None,
        turbo_fp16: Optional[bool] = None,
        raw_wire: Optional[bool] = None,
        host_embed: bool = False,
        cuda_graph: bool = True,
        cpu_fast_q8: Optional[bool] = None,
        lm_head_fast_q8: Optional[bool] = None,
        spec: Optional[str] = None,
        mtp: Optional[str] = None,
        sphota: Optional[str] = None,
        draft_len: Optional[int] = None,
        draft_vocab: Optional[int] = None,
        draft_fast_vocab: Optional[int] = None,
        adaptive_draft: bool = True,
        mtp_greedy_draft: bool = True,
        kv_codec: str = "fp16",
        sparse_cat0: bool = False,
        sparse_topk: int = 2048,
        sparse_local: int = 512,
        sparse_sink: int = 64,
        sparse_on_prefill: bool = True,
        sparse_on_decode: bool = True,
        greedy: bool = False,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        presence_penalty: Optional[float] = None,
        repeat_penalty: Optional[float] = None,
        max_new_tokens: Optional[int] = None,
        prefix_checkpoint: bool = False,
        penalty_window: Optional[Union[int, str]] = None,
        vram_budget_mb: int = 0,
        ram_budget_mb: int = 0,
        audio_dither: Optional[float] = None,
    ) -> "CuckooSession":
        if backend not in _BACKEND_MAP:
            raise ValueError(f"Unknown backend '{backend}' (expected auto|metal|cuda|cpu)")
        if guard_mode not in _GUARD_MAP:
            raise ValueError(f"Unknown guard_mode '{guard_mode}'")
        if compute not in ("turbo", "strict_fp32"):
            raise ValueError(f"Unknown compute mode '{compute}' (expected turbo|strict_fp32)")

        is_strict = compute == "strict_fp32"
        if raw_wire is True and (swizzle is True or turbo_fp16 is True):
            raise ValueError(
                "Conflicting GPU flags: raw_wire=True cannot be combined with "
                "swizzle=True or turbo_fp16=True."
            )
        if swizzle is False and turbo_fp16 is True:
            raise ValueError(
                "Conflicting GPU flags: swizzle=False cannot be combined with turbo_fp16=True "
                "(C11 TURBO_FP16 implies GPU swizzle unless raw_wire=True; pass turbo_fp16=False "
                "or raw_wire=True)."
            )

        if raw_wire is True:
            eff_raw_wire = True
            eff_swizzle = False
            eff_turbo_fp16 = False
        elif swizzle is False:
            # Explicit swizzle=False matches CLI `--no-swizzle`: disables swizzle & TURBO_FP16
            # and sets FORCE_RAW_WIRE (unless raw_wire=False explicitly requested unswizzled FP32).
            eff_raw_wire = True if raw_wire is None else False
            eff_swizzle = False
            eff_turbo_fp16 = False
        else:
            eff_raw_wire = is_strict if raw_wire is None else False
            eff_turbo_fp16 = (
                False if eff_raw_wire else (turbo_fp16 if turbo_fp16 is not None else (not is_strict))
            )
            eff_swizzle = (
                False
                if eff_raw_wire
                else (True if eff_turbo_fp16 else (swizzle if swizzle is not None else (not is_strict)))
            )
        eff_cpu_fast_q8 = cpu_fast_q8 if cpu_fast_q8 is not None else (not is_strict)
        eff_lm_head_fast_q8 = lm_head_fast_q8 if lm_head_fast_q8 is not None else eff_cpu_fast_q8

        eff_spec = spec if spec is not None else ("off" if is_strict else "auto")
        if eff_spec not in ("auto", "off"):
            raise ValueError(f"Unknown spec mode '{eff_spec}' (expected auto|off)")
        eff_mtp = mtp if mtp is not None else eff_spec
        eff_sphota = sphota if sphota is not None else eff_spec
        if eff_mtp not in ("auto", "on", "off"):
            raise ValueError(f"Unknown mtp mode '{eff_mtp}' (expected auto|on|off)")
        if eff_sphota not in ("auto", "on", "off"):
            raise ValueError(f"Unknown sphota mode '{eff_sphota}' (expected auto|on|off)")

        if draft_len is not None:
            if not (0 <= int(draft_len) <= SPH_SPEC_MAX_DRAFT_LEN):
                raise ValueError(f"draft_len must be in [0, {SPH_SPEC_MAX_DRAFT_LEN}]")
            if int(draft_len) == 0:
                eff_mtp = "off"
                eff_sphota = "off"

        cfg = SphSessionConfig()
        self._lib.sph_session_config_init(ctypes.byref(cfg))
        cfg.backend_kind = _BACKEND_MAP[backend]
        cfg.num_threads = threads
        cfg.random_seed = seed
        cfg.guard_mode = _GUARD_MAP[guard_mode]
        if max_seq > 0:
            cfg.max_seq = max_seq
        if max_batch_tokens > 0:
            cfg.max_batch_tokens = max_batch_tokens
        if ram_budget_mb > 0:
            cfg.memory_budget_bytes = ram_budget_mb * 1024 * 1024
        if audio_dither is not None:
            cfg.use_dither_override = 1
            cfg.audio_dither = float(audio_dither)
        if greedy:
            cfg.strict_passport_override = 1
            cfg.passport_override_mask |= (
                SPH_PASSPORT_OVERRIDE_DO_SAMPLE | SPH_PASSPORT_OVERRIDE_TEMPERATURE
            )
            cfg.override_do_sample = 0
            cfg.override_temperature = 0.0
        if temperature is not None:
            cfg.strict_passport_override = 1
            tval = float(temperature)
            if tval <= 0.0:
                cfg.passport_override_mask |= (
                    SPH_PASSPORT_OVERRIDE_DO_SAMPLE | SPH_PASSPORT_OVERRIDE_TEMPERATURE
                )
                cfg.override_do_sample = 0
                cfg.override_temperature = 0.0
            else:
                cfg.passport_override_mask |= (
                    SPH_PASSPORT_OVERRIDE_DO_SAMPLE | SPH_PASSPORT_OVERRIDE_TEMPERATURE
                )
                cfg.override_do_sample = 1
                cfg.override_temperature = tval
        if top_p is not None:
            cfg.strict_passport_override = 1
            cfg.passport_override_mask |= SPH_PASSPORT_OVERRIDE_TOP_P
            cfg.override_top_p = float(top_p)
        if top_k is not None:
            cfg.strict_passport_override = 1
            cfg.passport_override_mask |= SPH_PASSPORT_OVERRIDE_TOP_K
            cfg.override_top_k = max(0, int(top_k))
        if presence_penalty is not None:
            cfg.strict_passport_override = 1
            cfg.passport_override_mask |= SPH_PASSPORT_OVERRIDE_PRESENCE_PENALTY
            cfg.override_presence_penalty = float(presence_penalty)
        if repeat_penalty is not None:
            cfg.strict_passport_override = 1
            cfg.passport_override_mask |= SPH_PASSPORT_OVERRIDE_REPEAT_PENALTY
            cfg.override_repeat_penalty = float(repeat_penalty)
        if max_new_tokens is not None and int(max_new_tokens) > 0:
            cfg.strict_passport_override = 1
            cfg.passport_override_mask |= SPH_PASSPORT_OVERRIDE_MAX_NEW_TOKENS
            cfg.override_max_new_tokens = int(max_new_tokens)

        prof_bytes = profile.encode("utf-8") if profile else None
        if prof_bytes is not None:
            cfg.profile_name = prof_bytes

        gpu_opts = SphGpuSessionOptionsV12()
        self._lib.sph_gpu_session_options_v12_init(ctypes.byref(gpu_opts))
        gpu_opts.max_gpu_layers = 0 if backend == "cpu" else UINT32_MAX
        if vram_budget_mb > 0:
            gpu_opts.gpu_memory_budget_bytes = vram_budget_mb * 1024 * 1024

        gflags = SPH_GPU_OPT_V12_NONE
        if backend == "auto":
            gflags |= SPH_GPU_OPT_V12_AUTO_PREFER_GPU
        if eff_raw_wire:
            gflags |= SPH_GPU_OPT_V12_FORCE_RAW_WIRE
        else:
            if eff_swizzle:
                gflags |= SPH_GPU_OPT_V12_ALLOW_SWIZZLE
            if eff_turbo_fp16:
                gflags |= SPH_GPU_OPT_V12_TURBO_FP16
        if host_embed:
            gflags |= SPH_GPU_OPT_V12_HOST_EMBED_TABLE
        if not cuda_graph:
            gflags |= SPH_GPU_OPT_V12_DISABLE_CUDA_GRAPH
        gpu_opts.flags = gflags

        sess_handle = ctypes.c_void_p()
        err = SphError()
        self._lib.sph_error_init(ctypes.byref(err))

        if self.is_asr:
            # D-16/D-24 lock: ASR activation_mode/lm_head_mode remain STRICT_F32; CPU Q8 is via decode opts
            gpu_opts.activation_mode = SPH_ACT_MODE_STRICT_F32
            gpu_opts.lm_head_mode = SPH_ACT_MODE_STRICT_F32
            st = self._lib.sph_runtime_session_create_v12(
                self._handle,
                ctypes.byref(cfg),
                ctypes.byref(gpu_opts),
                ctypes.byref(sess_handle),
                ctypes.byref(err),
            )
            if st != SPH_OK or not sess_handle.value:
                raise CuckooError("sph_runtime_session_create_v12", st, err)
            return CuckooSession(
                self,
                sess_handle,
                prof_bytes,
                compute_mode=compute,
                eff_gpu_flags=gflags,
                eff_cpu_fast_q8=eff_cpu_fast_q8,
                eff_lm_head_fast_q8=False,
                eff_turbo_fp16=eff_turbo_fp16,
                eff_swizzle=eff_swizzle,
                eff_raw_wire=eff_raw_wire,
                kv_codec="fp32",
            )

        gpu_opts.activation_mode = (
            SPH_ACT_MODE_FAST_Q8 if eff_cpu_fast_q8 else SPH_ACT_MODE_STRICT_F32
        )
        gpu_opts.lm_head_mode = (
            SPH_ACT_MODE_FAST_Q8 if eff_lm_head_fast_q8 else SPH_ACT_MODE_STRICT_F32
        )

        # Predict effective hardware backend for hardware-aware speculative defaults
        will_use_gpu = False
        if backend in ("cuda", "metal"):
            will_use_gpu = True
        elif backend == "auto":
            gcaps = SphGpuCaps()
            self._lib.sph_gpu_caps_init(ctypes.byref(gcaps))
            cerr = SphError()
            self._lib.sph_error_init(ctypes.byref(cerr))
            if self._lib.sph_gpu_detect_caps(ctypes.byref(gcaps), ctypes.byref(cerr)) == SPH_OK:
                will_use_gpu = bool(
                    gcaps.available_backends_mask
                    & (SPH_GPU_BACKEND_MASK_CUDA | SPH_GPU_BACKEND_MASK_METAL)
                )

        v12c_ptr = None
        v12c = SphSessionConfigV12c()
        if kv_codec != "fp32" or sparse_cat0:
            self._lib.sph_session_config_v12c_init(ctypes.byref(v12c))
            if kv_codec == "fp16":
                v12c.kv_k_codec = SPH_V12C_KV_CODEC_FP16
                v12c.kv_v_codec = SPH_V12C_KV_CODEC_FP16
                v12c.kv_rope_codec = SPH_V12C_KV_CODEC_FP16
            elif kv_codec == "q8":
                v12c.kv_k_codec = SPH_V12C_KV_CODEC_Q8_SYM
                v12c.kv_v_codec = SPH_V12C_KV_CODEC_Q8_SYM
                v12c.kv_rope_codec = SPH_V12C_KV_CODEC_FP16
            elif kv_codec == "turbo":
                v12c.kv_k_codec = SPH_V12C_KV_CODEC_SPLIT_Q4_ROPE
                v12c.kv_v_codec = SPH_V12C_KV_CODEC_Q4_NOPE
                v12c.kv_rope_codec = SPH_V12C_KV_CODEC_FP16
            elif kv_codec == "fp32":
                v12c.kv_k_codec = SPH_V12C_KV_CODEC_FP32
                v12c.kv_v_codec = SPH_V12C_KV_CODEC_FP32
                v12c.kv_rope_codec = SPH_V12C_KV_CODEC_FP16
            else:
                raise ValueError(f"Unknown kv_codec '{kv_codec}' (expected fp16|q8|turbo|fp32)")
            if sparse_cat0:
                v12c.sparse_kind = SPH_V12C_SPARSE_CAT0_POLE_H
                v12c.sparse_mode = SPH_V12C_SPARSE_MODE_PINNED
                v12c.sparse_group_size = 64
                v12c.sparse_sink_tokens = max(1, int(sparse_sink))
                v12c.sparse_local_tokens = max(1, int(sparse_local))
                v12c.sparse_topk_tokens = max(64, int(sparse_topk))
                v12c.sparse_active_on_prefill = 1 if sparse_on_prefill else 0
                v12c.sparse_active_on_decode = 1 if sparse_on_decode else 0
            v12c_ptr = ctypes.byref(v12c)

        moe_ptr = None
        moe = SphMoeStreamOptionsV13()
        if vram_budget_mb > 0 or ram_budget_mb > 0:
            self._lib.sph_moe_stream_options_v13_init(ctypes.byref(moe))
            moe.vram_budget_bytes = vram_budget_mb * 1024 * 1024
            moe.ram_budget_bytes = ram_budget_mb * 1024 * 1024
            moe_ptr = ctypes.byref(moe)

        want_mtp = eff_mtp != "off"
        want_sphota = eff_sphota != "off"
        try_spec = want_mtp or want_sphota

        d_len = 0
        d_voc = 0
        d_fvoc = 0
        s_flags = SPH_SPEC_OPT_V12B_NONE
        spec_opts = SphSpecSessionOptionsV12b()
        self._lib.sph_spec_session_options_v12b_init(ctypes.byref(spec_opts))
        used_spec_opts = False

        v15_ptr = None
        v15 = SphSessionConfigV15()
        use_v15 = bool(prefix_checkpoint) and hasattr(self._lib, "sph_runtime_session_create_v15")
        if use_v15:
            self._lib.sph_session_config_v15_init(ctypes.byref(v15))
            v15.flags = SPH_V15_SESS_OPT_PREFIX_CHECKPOINT
            v15_ptr = ctypes.byref(v15)

        def _create_sess_call(s_ptr: object) -> int:
            if use_v15:
                return int(
                    self._lib.sph_runtime_session_create_v15(
                        self._handle,
                        ctypes.byref(cfg),
                        ctypes.byref(gpu_opts),
                        s_ptr,
                        v12c_ptr,
                        moe_ptr,
                        v15_ptr,
                        ctypes.byref(sess_handle),
                        ctypes.byref(err),
                    )
                )
            return int(
                self._lib.sph_runtime_session_create_v13(
                    self._handle,
                    ctypes.byref(cfg),
                    ctypes.byref(gpu_opts),
                    s_ptr,
                    v12c_ptr,
                    moe_ptr,
                    ctypes.byref(sess_handle),
                    ctypes.byref(err),
                )
            )

        if try_spec:
            vsz = self.vocab_size
            if will_use_gpu:
                # Both CUDA and Metal default to K=1 out of the box; explicit draft_len overrides.
                def_gpu_k = 1
                d_len = int(draft_len) if draft_len is not None else def_gpu_k
                d_voc = int(draft_vocab) if draft_vocab is not None else min(24576, vsz)
                vcap = vsz if d_voc == 0 else d_voc
                d_fvoc = int(draft_fast_vocab) if draft_fast_vocab is not None else min(12288, vcap)
            else:
                d_len = int(draft_len) if draft_len is not None else 2
                d_voc = int(draft_vocab) if draft_vocab is not None else min(24576, vsz)
                vcap = vsz if d_voc == 0 else d_voc
                d_fvoc = int(draft_fast_vocab) if draft_fast_vocab is not None else min(12288, vcap)
            if adaptive_draft:
                s_flags |= SPH_SPEC_OPT_V12B_ADAPTIVE_DRAFT
            if mtp_greedy_draft:
                s_flags |= SPH_SPEC_OPT_V12B_MTP_GREEDY_DRAFT

            spec_opts.mtp_enabled = 1 if want_mtp else 0
            spec_opts.sphota_enabled = 1 if want_sphota else 0
            spec_opts.max_draft_len = max(1, min(SPH_SPEC_MAX_DRAFT_LEN, d_len))
            spec_opts.mtp_draft_vocab_limit = d_voc
            spec_opts.mtp_draft_vocab_fast_limit = d_fvoc
            spec_opts.spec_flags = s_flags

            st = _create_sess_call(ctypes.byref(spec_opts))
            used_spec_opts = st == SPH_OK
            if st == SPH_ERR_UNSUPPORTED_FEATURE:
                if eff_mtp == "auto" and want_sphota:
                    spec_opts.mtp_enabled = 0
                    self._lib.sph_error_init(ctypes.byref(err))
                    st = _create_sess_call(ctypes.byref(spec_opts))
                    used_spec_opts = st == SPH_OK
                if (
                    st == SPH_ERR_UNSUPPORTED_FEATURE
                    and eff_mtp != "on"
                    and eff_sphota != "on"
                ):
                    self._lib.sph_error_init(ctypes.byref(err))
                    st = _create_sess_call(None)
                    used_spec_opts = False
        else:
            st = _create_sess_call(None)

        if st != SPH_OK or not sess_handle.value:
            raise CuckooError(
                "sph_runtime_session_create_v15" if use_v15 else "sph_runtime_session_create_v13",
                st,
                err,
            )

        sp_st = SphSpecStatsV12b()
        self._lib.sph_spec_stats_v12b_init(ctypes.byref(sp_st))
        self._lib.sph_runtime_get_spec_stats_v12b(sess_handle, ctypes.byref(sp_st))
        mtp_act = bool(sp_st.mtp_active)
        sphota_act = bool(sp_st.sphota_active)
        spec_act = mtp_act or sphota_act

        if eff_mtp == "on" and not mtp_act:
            self._lib.sph_runtime_session_destroy(sess_handle)
            raise CuckooError("mtp='on' unsupported on model without MTP weights", SPH_ERR_UNSUPPORTED_FEATURE)
        if eff_sphota == "on" and not sphota_act:
            self._lib.sph_runtime_session_destroy(sess_handle)
            raise CuckooError("sphota='on' unsupported on model", SPH_ERR_UNSUPPORTED_FEATURE)

        session = CuckooSession(
            self,
            sess_handle,
            prof_bytes,
            compute_mode=compute,
            eff_gpu_flags=gflags,
            eff_cpu_fast_q8=eff_cpu_fast_q8,
            eff_lm_head_fast_q8=eff_lm_head_fast_q8,
            eff_turbo_fp16=eff_turbo_fp16,
            eff_swizzle=eff_swizzle,
            eff_raw_wire=eff_raw_wire,
            eff_draft_len=(d_len if (used_spec_opts and spec_act) else 0),
            eff_draft_vocab=(d_voc if (used_spec_opts and mtp_act) else 0),
            eff_draft_fast_vocab=(d_fvoc if (used_spec_opts and mtp_act) else 0),
            eff_spec_flags=(s_flags if (used_spec_opts and spec_act) else 0),
            kv_codec=kv_codec,
        )
        if penalty_window is not None:
            session.set_penalty_window(penalty_window)
        return session

    def close(self) -> None:
        if getattr(self, "_handle", None) and self._handle.value:
            self._lib.sph_runtime_model_close(self._handle)
            self._handle = ctypes.c_void_p()

    def __enter__(self) -> "CuckooModel":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class CuckooSession:
    """Isolated reentrant inference session (LLM or ASR)."""

    def __init__(
        self,
        model: CuckooModel,
        handle: ctypes.c_void_p,
        keepalive_ref: object = None,
        *,
        compute_mode: str = "turbo",
        eff_gpu_flags: int = 0,
        eff_cpu_fast_q8: bool = True,
        eff_lm_head_fast_q8: bool = True,
        eff_turbo_fp16: bool = True,
        eff_swizzle: bool = True,
        eff_raw_wire: bool = False,
        eff_draft_len: int = 0,
        eff_draft_vocab: int = 0,
        eff_draft_fast_vocab: int = 0,
        eff_spec_flags: int = 0,
        kv_codec: str = "fp16",
    ):
        self._model = model
        self._lib = model._lib
        self._handle = handle
        self._keepalive = keepalive_ref
        self._compute_mode = compute_mode
        self._eff_gpu_flags = eff_gpu_flags
        self._eff_cpu_fast_q8 = eff_cpu_fast_q8
        self._eff_lm_head_fast_q8 = eff_lm_head_fast_q8
        self._eff_turbo_fp16 = eff_turbo_fp16
        self._eff_swizzle = eff_swizzle
        self._eff_raw_wire = eff_raw_wire
        self._eff_draft_len = eff_draft_len
        self._eff_draft_vocab = eff_draft_vocab
        self._eff_draft_fast_vocab = eff_draft_fast_vocab
        self._eff_spec_flags = eff_spec_flags
        self._kv_codec = kv_codec

    @property
    def policy(self) -> SphExecutedPolicy:
        pol = SphExecutedPolicy()
        self._lib.sph_executed_policy_init(ctypes.byref(pol))
        self._lib.sph_runtime_get_executed_policy(self._handle, ctypes.byref(pol))
        return pol

    @property
    def policy_v12c(self) -> SphExecutedPolicyV12c:
        pol = SphExecutedPolicyV12c()
        self._lib.sph_executed_policy_v12c_init(ctypes.byref(pol))
        self._lib.sph_runtime_get_executed_policy_v12c(self._handle, ctypes.byref(pol))
        return pol

    @property
    def checkpoint_info(self) -> SphPrefixCheckpointInfoV15:
        info = SphPrefixCheckpointInfoV15()
        if hasattr(self._lib, "sph_prefix_checkpoint_info_v15_init") and hasattr(
            self._lib, "sph_runtime_get_prefix_checkpoint_info_v15"
        ):
            self._lib.sph_prefix_checkpoint_info_v15_init(ctypes.byref(info))
            self._lib.sph_runtime_get_prefix_checkpoint_info_v15(
                self._handle, ctypes.byref(info)
            )
        return info

    def slot_infos(self) -> List[Dict[str, object]]:
        n = int(self._lib.sph_runtime_session_slot_count(self._handle))
        out: List[Dict[str, object]] = []
        for idx in range(n):
            si = SphStateSlotInfo()
            self._lib.sph_state_slot_info_init(ctypes.byref(si))
            if self._lib.sph_runtime_session_get_slot_info(self._handle, idx, ctypes.byref(si)) == SPH_OK:
                out.append(
                    {
                        "layer_idx": int(si.layer_idx),
                        "codec_id": int(si.codec_id),
                        "capacity_tokens": int(si.capacity_tokens),
                        "used_tokens": int(si.used_tokens),
                        "allocated_bytes": int(si.allocated_bytes),
                        "kind": si.kind.decode("utf-8", errors="replace"),
                        "slot_name": si.slot_name.decode("utf-8", errors="replace"),
                        "pos_mode": si.pos_mode.decode("utf-8", errors="replace"),
                    }
                )
        return out

    def save_prefix_checkpoint(self) -> int:
        if not hasattr(self._lib, "sph_runtime_prefix_checkpoint_save_v15"):
            raise CuckooError("sph_runtime_prefix_checkpoint_save_v15", SPH_ERR_UNSUPPORTED_FEATURE)
        out_pos = ctypes.c_uint32(0)
        err = SphError()
        self._lib.sph_error_init(ctypes.byref(err))
        st = self._lib.sph_runtime_prefix_checkpoint_save_v15(
            self._handle, ctypes.byref(out_pos), ctypes.byref(err)
        )
        if st != SPH_OK:
            raise CuckooError("sph_runtime_prefix_checkpoint_save_v15", st, err)
        return int(out_pos.value)

    def truncate_kv(self, target_pos: int) -> None:
        if not hasattr(self._lib, "sph_runtime_session_truncate_kv_v15"):
            raise CuckooError("sph_runtime_session_truncate_kv_v15", SPH_ERR_UNSUPPORTED_FEATURE)
        err = SphError()
        self._lib.sph_error_init(ctypes.byref(err))
        st = self._lib.sph_runtime_session_truncate_kv_v15(
            self._handle, int(target_pos), ctypes.byref(err)
        )
        if st != SPH_OK:
            raise CuckooError("sph_runtime_session_truncate_kv_v15", st, err)

    def memory_passport(self, *, runtime_overhead_gb: float = 0.25) -> Dict[str, object]:
        """Exact runtime memory passport measured directly from C11 residency & KV telemetry."""
        pol = self.policy
        p12 = self.policy_v12c
        gpu = self.gpu_residency
        sp = self.spec_stats
        cp = self.checkpoint_info
        slots = self.slot_infos()

        by_kind: Dict[str, int] = {}
        for s in slots:
            k = str(s["kind"])
            by_kind[k] = by_kind.get(k, 0) + int(s["allocated_bytes"])

        file_bytes = os.path.getsize(self._model._path) if os.path.isfile(self._model._path) else 0
        w_vram = int(gpu.vram_weights_bytes)
        state_vram = int(gpu.vram_state_bytes)
        scratch_vram = int(gpu.vram_scratch_bytes)
        spec_vram = int(sp.spec_vram_bytes)
        cp_vram = int(cp.checkpoint_vram_bytes)
        host_embed_on = bool(self._eff_gpu_flags & SPH_GPU_OPT_V12_HOST_EMBED_TABLE)

        # If CPU-only session, report host weights + allocated KV/state
        total_vram_bytes = w_vram + state_vram + scratch_vram + spec_vram + cp_vram
        overhead_bytes = int(max(0.0, float(runtime_overhead_gb)) * 1e9)
        min_vram_bytes = total_vram_bytes + overhead_bytes
        # Unified memory also includes host-resident embedding table & CPU fallback/checkpoint buffers
        host_embed_est = max(0, file_bytes - w_vram) if (host_embed_on and w_vram > 0) else 0
        min_unified_bytes = (
            min_vram_bytes
            + host_embed_est
            + int(gpu.cpu_fallback_bytes)
            + int(cp.checkpoint_host_bytes)
            + int(sp.spec_state_bytes)
        )

        kv_comp = int(p12.kv_bytes_compressed) if int(p12.kv_bytes_compressed) > 0 else int(pol.kv_bytes_allocated)
        kv_fp32 = int(p12.kv_bytes_fp32_baseline)
        kv_fp16_ref = kv_fp32 // 2 if kv_fp32 > 0 else kv_comp
        ratio_vs_fp16 = (kv_fp16_ref / kv_comp) if (kv_fp16_ref > 0 and kv_comp > 0) else 1.0

        return {
            "model_path": self._model._path,
            "arch": pol.arch_id.decode("utf-8", errors="replace"),
            "backend": pol.backend_name.decode("utf-8", errors="replace"),
            "max_seq": int(pol.max_seq),
            "residency_tier": int(gpu.residency_tier),
            "gpu_layers": int(gpu.gpu_layers),
            "total_layers": int(gpu.total_layers),
            "unified_memory": bool(gpu.unified_memory),
            "host_embed": host_embed_on,
            "mtp_active": bool(sp.mtp_active),
            "sphota_active": bool(sp.sphota_active),
            "prefix_checkpoint_enabled": bool(cp.checkpoint_enabled),
            "kv_codec_requested": self._kv_codec,
            "kv_k_codec": _KV_CODEC_ID_NAMES.get(int(p12.effective_kv_k_codec), str(int(p12.effective_kv_k_codec))),
            "kv_v_codec": _KV_CODEC_ID_NAMES.get(int(p12.effective_kv_v_codec), str(int(p12.effective_kv_v_codec))),
            "kv_rope_codec": _KV_CODEC_ID_NAMES.get(int(p12.effective_kv_rope_codec), str(int(p12.effective_kv_rope_codec))),
            "file_size_bytes": file_bytes,
            "file_size_gb": round(file_bytes / 1e9, 3),
            "vram_weights_bytes": w_vram,
            "vram_state_bytes": state_vram,
            "vram_scratch_bytes": scratch_vram,
            "spec_vram_bytes": spec_vram,
            "checkpoint_vram_bytes": cp_vram,
            "kv_bytes_allocated": int(pol.kv_bytes_allocated),
            "kv_bytes_compressed": kv_comp,
            "kv_bytes_fp16_reference": kv_fp16_ref,
            "kv_bytes_fp32_baseline": kv_fp32,
            "kv_compression_ratio_vs_fp16": round(ratio_vs_fp16, 3),
            "weights_vram_gb": round(w_vram / 1e9, 3),
            "state_vram_gb": round(state_vram / 1e9, 3),
            "kv_cache_gb": round(kv_comp / 1e9, 3),
            "fp16_kv_reference_gb": round(kv_fp16_ref / 1e9, 3),
            "kv_savings_vs_fp16_gb": round(max(0, kv_fp16_ref - kv_comp) / 1e9, 3),
            "scratch_vram_gb": round(scratch_vram / 1e9, 3),
            "spec_vram_gb": round(spec_vram / 1e9, 3),
            "checkpoint_vram_gb": round(cp_vram / 1e9, 3),
            "measured_vram_gb": round(total_vram_bytes / 1e9, 3),
            "runtime_overhead_gb": round(float(runtime_overhead_gb), 3),
            "min_vram_gb": round(min_vram_bytes / 1e9, 2),
            "min_unified_gb": round(min_unified_bytes / 1e9, 2),
            "vram_total_device_gb": round(int(gpu.vram_total_bytes) / 1e9, 2),
            "slot_breakdown_gb": {k: round(v / 1e9, 4) for k, v in sorted(by_kind.items())},
        }

    @property
    def gpu_residency(self) -> SphGpuResidencyStatsV12:
        stats = SphGpuResidencyStatsV12()
        self._lib.sph_gpu_residency_stats_v12_init(ctypes.byref(stats))
        self._lib.sph_runtime_get_gpu_residency_v12(self._handle, ctypes.byref(stats))
        return stats

    @property
    def spec_stats(self) -> SphSpecStatsV12b:
        stats = SphSpecStatsV12b()
        self._lib.sph_spec_stats_v12b_init(ctypes.byref(stats))
        self._lib.sph_runtime_get_spec_stats_v12b(self._handle, ctypes.byref(stats))
        return stats

    @property
    def perf_telemetry(self) -> SphRuntimePerfTelemetryV11:
        tel = SphRuntimePerfTelemetryV11()
        self._lib.sph_runtime_perf_telemetry_v11_init(ctypes.byref(tel))
        self._lib.sph_runtime_get_perf_telemetry_v11(self._handle, ctypes.byref(tel))
        return tel

    def _is_gpu_session(self) -> bool:
        gpu = self.gpu_residency
        if int(gpu.residency_tier) != SPH_GPU_RESIDENCY_CPU_ONLY or int(gpu.gpu_layers) > 0:
            return True
        bname = self.policy.backend_name.decode("utf-8", errors="replace").lower()
        return ("cuda" in bname) or ("metal" in bname)

    def effective_config(self) -> Dict[str, object]:
        """Return effective runtime configuration matching `--print-effective-config`."""
        pol = self.policy
        gpu = self.gpu_residency
        ptel = self.perf_telemetry
        req_swizzle = bool(self._eff_gpu_flags & SPH_GPU_OPT_V12_ALLOW_SWIZZLE)
        req_fp16 = bool(self._eff_gpu_flags & SPH_GPU_OPT_V12_TURBO_FP16)
        req_raw = bool(self._eff_gpu_flags & SPH_GPU_OPT_V12_FORCE_RAW_WIRE)
        if self._model.is_asr:
            if not self._eff_cpu_fast_q8 and not req_fp16 and not req_swizzle and req_raw:
                eff_cmode = "strict_fp32"
            elif self._eff_cpu_fast_q8 and req_fp16 and req_swizzle and not req_raw:
                eff_cmode = "turbo"
            else:
                eff_cmode = "custom"
        else:
            sp_c = self.spec_stats
            spec_on = bool(sp_c.mtp_active) or bool(sp_c.sphota_active)
            if (
                not self._eff_cpu_fast_q8
                and not self._eff_lm_head_fast_q8
                and req_raw
                and not req_swizzle
                and not req_fp16
                and not spec_on
            ):
                eff_cmode = "strict_fp32"
            elif (
                self._eff_cpu_fast_q8
                and self._eff_lm_head_fast_q8
                and not req_raw
                and req_swizzle
                and req_fp16
            ):
                eff_cmode = "turbo"
            else:
                eff_cmode = "custom"
        base: Dict[str, object] = {
            "arch": pol.arch_id.decode("utf-8", errors="replace"),
            "backend": pol.backend_name.decode("utf-8", errors="replace"),
            "threads": int(ptel.num_threads),
            "detected_p_cores": int(ptel.detected_p_cores),
            "compute_mode": eff_cmode,
            "swizzle": req_swizzle,
            "swizzle_active": bool(gpu.swizzle_active),
            "turbo_fp16": req_fp16,
            "raw_wire": req_raw,
            "host_embed": bool(self._eff_gpu_flags & SPH_GPU_OPT_V12_HOST_EMBED_TABLE),
            "cuda_graph": not bool(self._eff_gpu_flags & SPH_GPU_OPT_V12_DISABLE_CUDA_GRAPH),
            "cuda_graph_active": bool(gpu.cuda_graph_active),
            "repack_tensors": int(ptel.repack_tensors),
            "repack_layout_ver": int(ptel.repack_layout_ver),
            "residency_tier": int(gpu.residency_tier),
            "gpu_layers": int(gpu.gpu_layers),
            "cpu_layers": int(gpu.cpu_layers),
        }
        if self._model.is_asr:
            is_whisper = self._model.asr_info.asr_family == SPH_ASR_FAMILY_WHISPER
            base.update(
                {
                    "asr_family": int(self._model.asr_info.asr_family),
                    "cpu_fast_q8": bool(self._eff_cpu_fast_q8),
                    "whisper_pi0_full": bool(is_whisper and self._compute_mode != "strict_fp32"),
                }
            )
        else:
            sp = self.spec_stats
            pw_raw = self.get_penalty_window()
            if pw_raw == SPH_PENALTY_WINDOW_UNBOUNDED_D15:
                pw_rp = 0
                pw_mode = "unbounded"
            elif pw_raw == 0:
                pw_rp = -1
                pw_mode = "off"
            else:
                pw_rp = pw_raw
                pw_mode = "fixed"
            base.update(
                {
                    "fast_q8": ptel.activation_mode == SPH_ACT_MODE_FAST_Q8,
                    "lm_head_fast_q8": ptel.lm_head_mode == SPH_ACT_MODE_FAST_Q8,
                    "activation_mode": _ACT_MODE_NAMES.get(int(ptel.activation_mode), "unknown"),
                    "lm_head_mode": _ACT_MODE_NAMES.get(int(ptel.lm_head_mode), "unknown"),
                    "mtp_active": bool(sp.mtp_active),
                    "mtp_resident_on_gpu": int(sp.mtp_resident_on_gpu),
                    "sphota_active": bool(sp.sphota_active),
                    "max_draft_len": int(self._eff_draft_len),
                    "draft_vocab": int(self._eff_draft_vocab),
                    "draft_fast_vocab": int(self._eff_draft_fast_vocab),
                    "adaptive_draft": bool(self._eff_spec_flags & SPH_SPEC_OPT_V12B_ADAPTIVE_DRAFT),
                    "mtp_greedy_draft": bool(
                        self._eff_spec_flags & SPH_SPEC_OPT_V12B_MTP_GREEDY_DRAFT
                    ),
                    "kv_codec": self._kv_codec,
                    "guard_mode": _GUARD_MODE_NAMES.get(int(pol.guard_mode), "off"),
                    "penalty_last_n": pw_rp,
                    "penalty_window_raw_u32": int(pw_raw),
                    "penalty_window_mode": pw_mode,
                    "max_seq": int(pol.max_seq),
                }
            )
        return base

    def reset(self) -> None:
        st = self._lib.sph_runtime_session_reset(self._handle)
        if st != SPH_OK:
            raise CuckooError("sph_runtime_session_reset", st)

    @staticmethod
    def _normalize_penalty_window(window: Union[int, str]) -> int:
        """
        Normalize user `penalty_window` to C11 `sph_runtime_session_set_penalty_window_v11` value
        in exact 1-to-1 parity with `cuckoo_llm --penalty-window`:
          - `0`, `"0"`, `"unbounded"`, or `0xFFFFFFFF` -> `SPH_PENALTY_WINDOW_UNBOUNDED_D15` (`UINT32_MAX`)
          - `1..4096`                                  -> sliding window `W`
          - `"off"` or `"none"`                        -> `0` (disables presence/repetition penalties)
        """
        if isinstance(window, bool):
            raise TypeError("penalty_window must be an int or 'unbounded'/'off', not bool")
        if isinstance(window, str):
            norm = window.strip().lower()
            if norm in ("unbounded", "0"):
                return SPH_PENALTY_WINDOW_UNBOUNDED_D15
            if norm in ("off", "none"):
                return 0
            raise ValueError(
                f"Unknown penalty_window '{window}' "
                "(expected 0/'unbounded', 1..4096, 0xFFFFFFFF, or 'off')"
            )
        if not isinstance(window, int):
            raise TypeError(
                f"penalty_window must be int or str, got {type(window).__name__}"
            )
        if window == 0 or window == SPH_PENALTY_WINDOW_UNBOUNDED_D15:
            return SPH_PENALTY_WINDOW_UNBOUNDED_D15
        if 1 <= window <= 4096:
            return window
        raise ValueError(
            "penalty_window must be 0 (unbounded), 1..4096, 0xFFFFFFFF, 'unbounded', or 'off' "
            f"(got {window})"
        )

    def set_penalty_window(self, window: Union[int, str]) -> None:
        c_val = self._normalize_penalty_window(window)
        err = SphError()
        self._lib.sph_error_init(ctypes.byref(err))
        st = self._lib.sph_runtime_session_set_penalty_window_v11(
            self._handle, c_val, ctypes.byref(err)
        )
        if st != SPH_OK:
            raise CuckooError("sph_runtime_session_set_penalty_window_v11", st, err)

    def get_penalty_window(self) -> int:
        out = ctypes.c_uint32(0)
        st = self._lib.sph_runtime_session_get_penalty_window_v11(
            self._handle, ctypes.byref(out)
        )
        if st != SPH_OK:
            raise CuckooError("sph_runtime_session_get_penalty_window_v11", st)
        return int(out.value)

    def unload_encoder(self) -> None:
        """Explicit D-07 encoder unload (drops `policy.encoder_bytes_resident` to 0)."""
        err = SphError()
        self._lib.sph_error_init(ctypes.byref(err))
        st = self._lib.sph_runtime_unload_encoder(self._handle, ctypes.byref(err))
        if st != SPH_OK:
            raise CuckooError("sph_runtime_unload_encoder", st, err)

    # ---- ASR API ----

    def _default_cohere_prompt(self, language: Optional[str]) -> Optional[List[int]]:
        sp = self._model._cohere_specials
        req = ("decoder_start", "startofcontext", "startoftranscript", "pnc", "clean")
        if not all(k in sp for k in req):
            return None
        lang_key = language if (language and language in sp) else "unklang"
        if lang_key not in sp:
            return None
        return [sp[k] for k in req] + [sp[lang_key]]

    def transcribe_pcm(
        self,
        pcm_16khz: Union[array.array, Sequence[float]],
        *,
        prompt_ids: Optional[Sequence[int]] = None,
        language: Optional[str] = None,
        unload_encoder: bool = False,
        max_tokens: int = 0,
        beam_size: int = 1,
        topk_per_token: int = 0,
        compute: Optional[str] = None,
        cpu_fast_q8: Optional[bool] = None,
        turbo_fp16: Optional[bool] = None,
        pi0: Optional[str] = None,
        flags: int = 0,
    ) -> AsrResult:
        eff_compute = compute if compute is not None else self._compute_mode
        if eff_compute not in ("turbo", "strict_fp32"):
            raise ValueError(f"Unknown compute mode '{eff_compute}' (expected turbo|strict_fp32)")
        is_strict = eff_compute == "strict_fp32"
        use_cpu_q8 = (
            cpu_fast_q8
            if cpu_fast_q8 is not None
            else (False if is_strict else self._eff_cpu_fast_q8)
        )
        use_turbo_fp16 = (
            turbo_fp16
            if turbo_fp16 is not None
            else (False if is_strict else self._eff_turbo_fp16)
        )
        eff_pi0 = pi0 if pi0 is not None else ("off" if is_strict else "full")
        if eff_pi0 not in ("full", "active", "off"):
            raise ValueError(f"Unknown pi0 mode '{eff_pi0}' (expected full|active|off)")

        if self._is_gpu_session():
            if self._eff_turbo_fp16 and not use_turbo_fp16:
                raise ValueError(
                    "Cannot downgrade a GPU session created in compute='turbo' mode to "
                    "strict_fp32/turbo_fp16=False per-call; create a dedicated session with "
                    "compute='strict_fp32'."
                )
            if is_strict and (self._eff_swizzle or bool(self.gpu_residency.swizzle_active)):
                raise ValueError(
                    "Cannot downgrade a GPU session created with swizzled weights to "
                    "compute='strict_fp32' per-call; create a dedicated session with "
                    "compute='strict_fp32'."
                )

        if isinstance(pcm_16khz, array.array) and pcm_16khz.typecode == "f":
            pcm_arr = pcm_16khz
        else:
            pcm_arr = array.array("f", pcm_16khz)

        n_samples = len(pcm_arr)
        pcm_ptr = (ctypes.c_float * n_samples).from_buffer(pcm_arr) if n_samples else None

        eff_prompt: Optional[List[int]] = list(prompt_ids) if prompt_ids is not None else None
        if eff_prompt is None and self._model.asr_info.asr_family == SPH_ASR_FAMILY_COHERE_NANO:
            eff_prompt = self._default_cohere_prompt(language)

        prompt_ptr = None
        prompt_len = 0
        if eff_prompt:
            prompt_len = len(eff_prompt)
            prompt_ptr = (ctypes.c_uint32 * prompt_len)(*eff_prompt)

        dopts = SphAsrDecodeOptionsV14()
        self._lib.sph_asr_decode_options_v14_init(ctypes.byref(dopts))
        dopts.beam_size = beam_size
        dopts.max_output_tokens = max_tokens
        dopts.topk_per_token = int(topk_per_token)
        dflags = int(flags)
        if unload_encoder:
            dflags |= SPH_V14_ASR_OPT_UNLOAD_ENCODER_AFTER
        if use_turbo_fp16:
            dflags |= SPH_V14_ASR_OPT_TURBO_FP16
        if use_cpu_q8:
            dflags |= SPH_V14_ASR_OPT_CPU_FAST_Q8
        if self._model.asr_info.asr_family == SPH_ASR_FAMILY_WHISPER:
            if eff_pi0 == "full":
                dflags |= SPH_V14_ASR_OPT_WHISPER_PI0_FULL
            elif eff_pi0 == "active":
                dflags |= SPH_V14_ASR_OPT_WHISPER_ACTIVE_FRAMES
        elif pi0 is not None:
            if eff_pi0 == "full":
                dflags |= SPH_V14_ASR_OPT_WHISPER_PI0_FULL
            elif eff_pi0 == "active":
                dflags |= SPH_V14_ASR_OPT_WHISPER_ACTIVE_FRAMES
        dopts.flags = dflags

        cap = max(512, self._model.asr_info.max_text_ctx + 64, max_tokens + 16)
        toks_buf = (SphAsrTokenV14 * cap)()
        res = SphAsrResultV14()
        self._lib.sph_asr_result_v14_init(ctypes.byref(res))
        err = SphError()
        self._lib.sph_error_init(ctypes.byref(err))

        st = self._lib.sph_runtime_asr_transcribe_v14(
            self._handle,
            pcm_ptr,
            n_samples,
            prompt_ptr,
            prompt_len,
            ctypes.byref(dopts),
            toks_buf,
            cap,
            ctypes.byref(res),
            ctypes.byref(err),
        )
        if st != SPH_OK:
            raise CuckooError("sph_runtime_asr_transcribe_v14", st, err)

        out_ids = [int(toks_buf[i].token_id) for i in range(res.num_tokens)]
        out_frames = [int(toks_buf[i].frame_idx) for i in range(res.num_tokens)]
        out_tk_ids = [
            [int(toks_buf[i].topk_ids[k]) for k in range(int(toks_buf[i].topk_count))]
            for i in range(res.num_tokens)
        ] if topk_per_token > 0 else []
        out_tk_lps = [
            [float(toks_buf[i].topk_logprobs[k]) for k in range(int(toks_buf[i].topk_count))]
            for i in range(res.num_tokens)
        ] if topk_per_token > 0 else []
        text = _decode_asr_tokens(
            out_ids,
            self._model._asr_vocab,
            self._model.asr_info.asr_family,
            self._model.asr_info.eot_token_id,
        )
        pol = self.policy
        wall_sec = (res.encode_ms + res.decode_ms) * 1e-3
        rtfx = (res.audio_duration_sec / wall_sec) if wall_sec > 0.0 else 0.0
        return AsrResult(
            text=text,
            token_ids=out_ids,
            num_tokens=int(res.num_tokens),
            enc_frames=int(res.enc_frames),
            truncated=bool(res.truncated),
            encoder_unloaded=bool(res.encoder_unloaded),
            gpu_encoder_active=bool(res.gpu_encoder_active),
            gpu_decoder_active=bool(res.gpu_decoder_active),
            audio_duration_sec=float(res.audio_duration_sec),
            encode_ms=float(res.encode_ms),
            decode_ms=float(res.decode_ms),
            rtfx=float(rtfx),
            total_log_prob=float(res.total_log_prob),
            encoder_bytes_resident=int(pol.encoder_bytes_resident),
            backend_name=pol.backend_name.decode("utf-8", errors="replace"),
            token_frames=out_frames,
            token_topk_ids=out_tk_ids,
            token_topk_logprobs=out_tk_lps,
        )

    def transcribe_batch_pcm(
        self,
        pcm_list: Sequence[Union[array.array, Sequence[float]]],
        *,
        prompt_ids_list: Optional[Sequence[Optional[Sequence[int]]]] = None,
        language: Optional[str] = None,
        unload_encoder: bool = False,
        max_tokens: int = 0,
        beam_size: int = 1,
        topk_per_token: int = 0,
        enc_batch_size: int = 0,
        dec_batch_size: int = 0,
        compute: Optional[str] = None,
        cpu_fast_q8: Optional[bool] = None,
        turbo_fp16: Optional[bool] = None,
        pi0: Optional[str] = None,
        flags: int = 0,
    ) -> List[AsrResult]:
        n_clips = len(pcm_list)
        if n_clips == 0:
            return []
        if prompt_ids_list is not None and len(prompt_ids_list) != n_clips:
            raise ValueError(
                f"prompt_ids_list length ({len(prompt_ids_list)}) must match pcm_list ({n_clips})"
            )

        eff_compute = compute if compute is not None else self._compute_mode
        if eff_compute not in ("turbo", "strict_fp32"):
            raise ValueError(f"Unknown compute mode '{eff_compute}' (expected turbo|strict_fp32)")
        is_strict = eff_compute == "strict_fp32"
        use_cpu_q8 = (
            cpu_fast_q8
            if cpu_fast_q8 is not None
            else (False if is_strict else self._eff_cpu_fast_q8)
        )
        use_turbo_fp16 = (
            turbo_fp16
            if turbo_fp16 is not None
            else (False if is_strict else self._eff_turbo_fp16)
        )
        eff_pi0 = pi0 if pi0 is not None else ("off" if is_strict else "full")
        if eff_pi0 not in ("full", "active", "off"):
            raise ValueError(f"Unknown pi0 mode '{eff_pi0}' (expected full|active|off)")

        if self._is_gpu_session():
            if self._eff_turbo_fp16 and not use_turbo_fp16:
                raise ValueError(
                    "Cannot downgrade a GPU session created in compute='turbo' mode to "
                    "strict_fp32/turbo_fp16=False per-call; create a dedicated session with "
                    "compute='strict_fp32'."
                )
            if is_strict and (self._eff_swizzle or bool(self.gpu_residency.swizzle_active)):
                raise ValueError(
                    "Cannot downgrade a GPU session created with swizzled weights to "
                    "compute='strict_fp32' per-call; create a dedicated session with "
                    "compute='strict_fp32'."
                )

        c_float_p = ctypes.POINTER(ctypes.c_float)
        c_u32_p = ctypes.POINTER(ctypes.c_uint32)
        pcm_ptrs = (c_float_p * n_clips)()
        nsamples = (ctypes.c_uint64 * n_clips)()
        keepalive: List[object] = []

        for idx, pcm_in in enumerate(pcm_list):
            if (
                hasattr(pcm_in, "ctypes")
                and hasattr(pcm_in, "dtype")
                and str(getattr(pcm_in, "dtype")) == "float32"
                and getattr(getattr(pcm_in, "flags", None), "c_contiguous", False)
            ):
                n_s = int(len(pcm_in))
                nsamples[idx] = n_s
                pcm_ptrs[idx] = pcm_in.ctypes.data_as(c_float_p) if n_s else c_float_p()
                keepalive.append(pcm_in)
            else:
                if isinstance(pcm_in, array.array) and pcm_in.typecode == "f":
                    arr = pcm_in
                else:
                    arr = array.array("f", pcm_in)
                n_s = len(arr)
                nsamples[idx] = n_s
                if n_s:
                    c_arr = (ctypes.c_float * n_s).from_buffer(arr)
                    pcm_ptrs[idx] = ctypes.cast(c_arr, c_float_p)
                    keepalive.append(c_arr)
                else:
                    pcm_ptrs[idx] = c_float_p()
                keepalive.append(arr)

        default_cohere = (
            self._default_cohere_prompt(language)
            if self._model.asr_info.asr_family == SPH_ASR_FAMILY_COHERE_NANO
            else None
        )
        prompt_ptrs_arr = (c_u32_p * n_clips)()
        prompt_lens_arr = (ctypes.c_uint32 * n_clips)()
        any_prompt = False
        for idx in range(n_clips):
            raw_p = prompt_ids_list[idx] if prompt_ids_list is not None else None
            eff_p = list(raw_p) if raw_p is not None else default_cohere
            if eff_p:
                any_prompt = True
                plen = len(eff_p)
                c_p = (ctypes.c_uint32 * plen)(*eff_p)
                prompt_ptrs_arr[idx] = ctypes.cast(c_p, c_u32_p)
                prompt_lens_arr[idx] = plen
                keepalive.append(c_p)
            else:
                prompt_ptrs_arr[idx] = c_u32_p()
                prompt_lens_arr[idx] = 0

        bopts = SphAsrBatchOptionsV14()
        self._lib.sph_asr_batch_options_v14_init(ctypes.byref(bopts))
        bopts.enc_batch_size = int(enc_batch_size)
        bopts.dec_batch_size = int(dec_batch_size)
        dopts = bopts.decode_opts
        dopts.beam_size = beam_size
        dopts.max_output_tokens = max_tokens
        dopts.topk_per_token = int(topk_per_token)
        dflags = int(flags)
        if unload_encoder:
            dflags |= SPH_V14_ASR_OPT_UNLOAD_ENCODER_AFTER
        if use_turbo_fp16:
            dflags |= SPH_V14_ASR_OPT_TURBO_FP16
        if use_cpu_q8:
            dflags |= SPH_V14_ASR_OPT_CPU_FAST_Q8
        if self._model.asr_info.asr_family == SPH_ASR_FAMILY_WHISPER:
            if eff_pi0 == "full":
                dflags |= SPH_V14_ASR_OPT_WHISPER_PI0_FULL
            elif eff_pi0 == "active":
                dflags |= SPH_V14_ASR_OPT_WHISPER_ACTIVE_FRAMES
        elif pi0 is not None:
            if eff_pi0 == "full":
                dflags |= SPH_V14_ASR_OPT_WHISPER_PI0_FULL
            elif eff_pi0 == "active":
                dflags |= SPH_V14_ASR_OPT_WHISPER_ACTIVE_FRAMES
        dopts.flags = dflags

        cap = max(512, self._model.asr_info.max_text_ctx + 64, max_tokens + 16)
        toks_buf = (SphAsrTokenV14 * (n_clips * cap))()
        res_arr = (SphAsrResultV14 * n_clips)()
        for idx in range(n_clips):
            self._lib.sph_asr_result_v14_init(ctypes.byref(res_arr[idx]))
        err = SphError()
        self._lib.sph_error_init(ctypes.byref(err))

        st = self._lib.sph_runtime_asr_transcribe_batch_v14(
            self._handle,
            pcm_ptrs,
            nsamples,
            prompt_ptrs_arr if any_prompt else None,
            prompt_lens_arr if any_prompt else None,
            n_clips,
            ctypes.byref(bopts),
            toks_buf,
            cap,
            res_arr,
            ctypes.byref(err),
        )
        if st != SPH_OK:
            raise CuckooError("sph_runtime_asr_transcribe_batch_v14", st, err)

        pol = self.policy
        enc_res = int(pol.encoder_bytes_resident)
        bname = pol.backend_name.decode("utf-8", errors="replace")
        out_list: List[AsrResult] = []
        for idx in range(n_clips):
            r = res_arr[idx]
            base = idx * cap
            out_ids = [int(toks_buf[base + j].token_id) for j in range(r.num_tokens)]
            out_frames = [int(toks_buf[base + j].frame_idx) for j in range(r.num_tokens)]
            out_tk_ids = [
                [int(toks_buf[base + j].topk_ids[k]) for k in range(int(toks_buf[base + j].topk_count))]
                for j in range(r.num_tokens)
            ] if topk_per_token > 0 else []
            out_tk_lps = [
                [float(toks_buf[base + j].topk_logprobs[k]) for k in range(int(toks_buf[base + j].topk_count))]
                for j in range(r.num_tokens)
            ] if topk_per_token > 0 else []
            text = _decode_asr_tokens(
                out_ids,
                self._model._asr_vocab,
                self._model.asr_info.asr_family,
                self._model.asr_info.eot_token_id,
            )
            wall_sec = (r.encode_ms + r.decode_ms) * 1e-3
            rtfx = (r.audio_duration_sec / wall_sec) if wall_sec > 0.0 else 0.0
            out_list.append(
                AsrResult(
                    text=text,
                    token_ids=out_ids,
                    num_tokens=int(r.num_tokens),
                    enc_frames=int(r.enc_frames),
                    truncated=bool(r.truncated),
                    encoder_unloaded=bool(r.encoder_unloaded),
                    gpu_encoder_active=bool(r.gpu_encoder_active),
                    gpu_decoder_active=bool(r.gpu_decoder_active),
                    audio_duration_sec=float(r.audio_duration_sec),
                    encode_ms=float(r.encode_ms),
                    decode_ms=float(r.decode_ms),
                    rtfx=float(rtfx),
                    total_log_prob=float(r.total_log_prob),
                    encoder_bytes_resident=enc_res,
                    backend_name=bname,
                    token_frames=out_frames,
                    token_topk_ids=out_tk_ids,
                    token_topk_logprobs=out_tk_lps,
                )
            )
        return out_list

    def transcribe_wav(
        self,
        wav_path: Union[str, os.PathLike[str]],
        **kwargs: object,
    ) -> AsrResult:
        pcm = load_wav_16k_mono_f32(wav_path)
        return self.transcribe_pcm(pcm, **kwargs)  # type: ignore[arg-type]

    # ---- LLM API ----

    def resolve_eos_ids(self, eos_ids: Optional[Sequence[int]] = None) -> List[int]:
        if eos_ids is not None:
            return sorted({int(x) for x in eos_ids})
        if int(self._model.passport.eos_count) > 0:
            return sorted(
                {
                    int(self._model.passport.eos_ids[i])
                    for i in range(
                        min(int(self._model.passport.eos_count), SPH_PASSPORT_MAX_EOS_IDS)
                    )
                }
            )
        return list(self._model.fallback_eos_ids)

    def eval_tokens_into(
        self,
        token_ids: Sequence[int],
        logits_buf: ctypes.Array,
    ) -> None:
        """Evaluate `token_ids` and write final-token logits into caller-owned `logits_buf`."""
        n = len(token_ids)
        if n <= 0:
            raise ValueError("token_ids must not be empty")
        vocab_size = self._model.vocab_size
        p_arr = (ctypes.c_uint32 * n)(*token_ids)
        err = SphError()
        self._lib.sph_error_init(ctypes.byref(err))
        st = self._lib.sph_runtime_eval_tokens(
            self._handle, p_arr, n, logits_buf, vocab_size, ctypes.byref(err)
        )
        if st != SPH_OK:
            raise CuckooError("sph_runtime_eval_tokens", st, err)

    def sample_next_from(
        self,
        logits_buf: ctypes.Array,
    ) -> Tuple[int, SphLoopGuardStepResult]:
        """Sample one token using the session's C11 passport and Observer Loop Guard v2."""
        vocab_size = self._model.vocab_size
        next_tok = ctypes.c_uint32(0)
        guard = SphLoopGuardStepResult()
        self._lib.sph_loop_guard_step_result_init(ctypes.byref(guard))
        err = SphError()
        self._lib.sph_error_init(ctypes.byref(err))
        st = self._lib.sph_runtime_sample_next(
            self._handle,
            logits_buf,
            vocab_size,
            ctypes.byref(next_tok),
            ctypes.byref(guard),
            ctypes.byref(err),
        )
        if st != SPH_OK:
            raise CuckooError("sph_runtime_sample_next", st, err)
        return int(next_tok.value), guard

    def spec_step(
        self,
        anchor_token_id: int,
    ) -> Tuple[List[int], bool, SphLoopGuardStepResult]:
        """Run one speculative step (Sphota/MTP) and return `(committed_ids, eos_hit, guard)`."""
        step = SphSpecStepResultV12b()
        self._lib.sph_spec_step_result_v12b_init(ctypes.byref(step))
        guard = SphLoopGuardStepResult()
        self._lib.sph_loop_guard_step_result_init(ctypes.byref(guard))
        err = SphError()
        self._lib.sph_error_init(ctypes.byref(err))
        st = self._lib.sph_runtime_generate_spec_step_v12b(
            self._handle,
            int(anchor_token_id),
            ctypes.byref(step),
            ctypes.byref(guard),
            ctypes.byref(err),
        )
        if st != SPH_OK:
            raise CuckooError("sph_runtime_generate_spec_step_v12b", st, err)
        ids = [int(step.committed_ids[i]) for i in range(int(step.num_committed))]
        return ids, bool(step.eos_hit), guard

    def generate_ids(
        self,
        prompt_ids: Sequence[int],
        *,
        max_tokens: Optional[int] = None,
        eos_ids: Optional[Sequence[int]] = None,
        skip_eos: bool = True,
    ) -> List[int]:
        """Prefill `prompt_ids` and generate up to `max_tokens` (defaults to passport ceiling).

        EOS resolution order (matches `cuckoo_llm` CLI):
          1. Explicit `eos_ids` argument if provided;
          2. Model execution passport `eos_ids[0..eos_count-1]` if `eos_count > 0`;
          3. Fallback lookup of `<|im_end|>`, `<|endoftext|>`, `<|eot_id|>`, `</s>`
             in embedded or sibling `tokenizer.json`.

        When `skip_eos=True` (default, aligned with `cuckoo_llm --json` `token_ids`),
        the terminating EOS token is not included in the returned list. Pass
        `skip_eos=False` to retain the stopping EOS ID as the final element.
        """
        if not prompt_ids:
            raise ValueError("prompt_ids must not be empty")
        self.reset()

        vocab_size = self._model.vocab_size
        pass_max = int(self._model.passport.max_new_tokens)
        limit = max_tokens if max_tokens is not None else (pass_max if pass_max > 0 else 32768)
        if limit <= 0:
            return []

        if eos_ids is not None:
            eos_set = {int(x) for x in eos_ids}
        elif int(self._model.passport.eos_count) > 0:
            eos_set = {
                int(self._model.passport.eos_ids[i])
                for i in range(min(int(self._model.passport.eos_count), SPH_PASSPORT_MAX_EOS_IDS))
            }
        else:
            eos_set = set(self._model.fallback_eos_ids)

        logits = (ctypes.c_float * vocab_size)()
        p_arr = (ctypes.c_uint32 * len(prompt_ids))(*prompt_ids)
        err = SphError()
        self._lib.sph_error_init(ctypes.byref(err))
        st = self._lib.sph_runtime_eval_tokens(
            self._handle, p_arr, len(prompt_ids), logits, vocab_size, ctypes.byref(err)
        )
        if st != SPH_OK:
            raise CuckooError("sph_runtime_eval_tokens(prefill)", st, err)

        next_tok = ctypes.c_uint32(0)
        guard = SphLoopGuardStepResult()
        self._lib.sph_loop_guard_step_result_init(ctypes.byref(guard))
        self._lib.sph_error_init(ctypes.byref(err))
        st = self._lib.sph_runtime_sample_next(
            self._handle,
            logits,
            vocab_size,
            ctypes.byref(next_tok),
            ctypes.byref(guard),
            ctypes.byref(err),
        )
        if st != SPH_OK:
            raise CuckooError("sph_runtime_sample_next", st, err)

        first_tid = int(next_tok.value)
        generated: List[int] = []
        if first_tid in eos_set:
            if not skip_eos:
                generated.append(first_tid)
            return generated
        generated.append(first_tid)
        if len(generated) >= limit:
            return generated

        sp = self.spec_stats
        use_spec = bool(sp.mtp_active or sp.sphota_active)

        if use_spec:
            step = SphSpecStepResultV12b()
            while len(generated) < limit:
                self._lib.sph_spec_step_result_v12b_init(ctypes.byref(step))
                self._lib.sph_loop_guard_step_result_init(ctypes.byref(guard))
                self._lib.sph_error_init(ctypes.byref(err))
                st = self._lib.sph_runtime_generate_spec_step_v12b(
                    self._handle,
                    generated[-1],
                    ctypes.byref(step),
                    ctypes.byref(guard),
                    ctypes.byref(err),
                )
                if st != SPH_OK:
                    raise CuckooError("sph_runtime_generate_spec_step_v12b", st, err)
                hit_eos = False
                for i in range(step.num_committed):
                    tid = int(step.committed_ids[i])
                    if tid in eos_set:
                        if not skip_eos:
                            generated.append(tid)
                        hit_eos = True
                        break
                    generated.append(tid)
                    if len(generated) >= limit:
                        hit_eos = True
                        break
                if hit_eos or step.eos_hit:
                    break
        else:
            one = (ctypes.c_uint32 * 1)()
            while len(generated) < limit:
                one[0] = generated[-1]
                self._lib.sph_error_init(ctypes.byref(err))
                st = self._lib.sph_runtime_eval_tokens(
                    self._handle, one, 1, logits, vocab_size, ctypes.byref(err)
                )
                if st != SPH_OK:
                    raise CuckooError("sph_runtime_eval_tokens(decode)", st, err)
                self._lib.sph_loop_guard_step_result_init(ctypes.byref(guard))
                self._lib.sph_error_init(ctypes.byref(err))
                st = self._lib.sph_runtime_sample_next(
                    self._handle,
                    logits,
                    vocab_size,
                    ctypes.byref(next_tok),
                    ctypes.byref(guard),
                    ctypes.byref(err),
                )
                if st != SPH_OK:
                    raise CuckooError("sph_runtime_sample_next(decode)", st, err)
                tid = int(next_tok.value)
                if tid in eos_set:
                    if not skip_eos:
                        generated.append(tid)
                    break
                generated.append(tid)

        return generated

    def close(self) -> None:
        if getattr(self, "_handle", None) and self._handle.value:
            self._lib.sph_runtime_session_destroy(self._handle)
            self._handle = ctypes.c_void_p()

    def __enter__(self) -> "CuckooSession":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


def _main(argv: Sequence[str]) -> int:
    if len(argv) < 2 or argv[1] in ("-h", "--help"):
        print(
            "Usage:\n"
            "  python3 cuckoo_engine.py --asr <model.sph> <audio_16k.wav> [backend]\n"
            "  python3 cuckoo_engine.py --llm <model.sph> [backend] [max_tokens]\n"
            "  python3 cuckoo_engine.py --print-effective-config <model.sph> [backend] [--strict-fp32]\n"
            "  python3 cuckoo_engine.py --verify-abi-headers [path/to/sph_format.h]",
            file=sys.stderr,
        )
        return 0 if (len(argv) >= 2 and argv[1] in ("-h", "--help")) else 2

    mode = argv[1]
    if mode == "--verify-abi-headers":
        hdr_arg = argv[2] if len(argv) >= 3 else None
        vals = verify_abi_constants_against_header(hdr_arg)
        norm_fn = CuckooSession._normalize_penalty_window
        for inp, exp in (
            (0, SPH_PENALTY_WINDOW_UNBOUNDED_D15),
            ("0", SPH_PENALTY_WINDOW_UNBOUNDED_D15),
            ("unbounded", SPH_PENALTY_WINDOW_UNBOUNDED_D15),
            (SPH_PENALTY_WINDOW_UNBOUNDED_D15, SPH_PENALTY_WINDOW_UNBOUNDED_D15),
            (1, 1),
            (64, 64),
            (4096, 4096),
            ("off", 0),
            ("none", 0),
        ):
            got = norm_fn(inp)
            if got != exp:
                raise RuntimeError(f"_normalize_penalty_window({inp!r}) == {got}, expected {exp}")
        for bad_type in (True, False, 3.5):
            try:
                norm_fn(bad_type)  # type: ignore[arg-type]
                raise RuntimeError(f"_normalize_penalty_window({bad_type!r}) failed to raise TypeError")
            except TypeError:
                pass
        for bad_val in (-1, 4097, SPH_PENALTY_WINDOW_UNBOUNDED_D15 - 1, SPH_PENALTY_WINDOW_UNBOUNDED_D15 + 1, "bad"):
            try:
                norm_fn(bad_val)
                raise RuntimeError(f"_normalize_penalty_window({bad_val!r}) failed to raise ValueError")
            except ValueError:
                pass
        print(f"ABI_STATUS_OK ({len(vals)} constants verified)")
        return 0

    if len(argv) < 3:
        print(f"error: {mode} requires <model.sph>", file=sys.stderr)
        return 2

    model_path = argv[2]
    if mode == "--print-effective-config":
        extra_args = list(argv[3:])
        compute = "strict_fp32" if "--strict-fp32" in extra_args else "turbo"
        pos_args = [a for a in extra_args if not a.startswith("--")]
        backend = pos_args[0] if pos_args else "auto"
        with CuckooModel(model_path) as m:
            with m.create_session(backend=backend, max_seq=64, compute=compute) as s:
                print(json.dumps(s.effective_config(), ensure_ascii=False))
        return 0
    if mode == "--asr":
        if len(argv) < 4:
            print("error: --asr requires <model.sph> <audio_16k.wav>", file=sys.stderr)
            return 2
        wav_path = argv[3]
        backend = argv[4] if len(argv) >= 5 else "auto"
        with CuckooModel(model_path) as m:
            with m.create_session(backend=backend) as s:
                res = s.transcribe_wav(wav_path)
                print(
                    json.dumps(
                        {
                            "arch": m.arch_id,
                            "backend": res.backend_name,
                            "text": res.text,
                            "num_tokens": res.num_tokens,
                            "enc_frames": res.enc_frames,
                            "encode_ms": round(res.encode_ms, 3),
                            "decode_ms": round(res.decode_ms, 3),
                            "rtfx": round(res.rtfx, 3),
                            "gpu_encoder": res.gpu_encoder_active,
                            "gpu_decoder": res.gpu_decoder_active,
                        },
                        ensure_ascii=False,
                    )
                )
        return 0

    if mode == "--llm":
        backend = argv[3] if len(argv) >= 4 else "auto"
        max_tok = int(argv[4]) if len(argv) >= 5 else 16
        with CuckooModel(model_path) as m:
            with m.create_session(
                backend=backend, max_seq=256, mtp="auto", greedy=True
            ) as s:
                ids = s.generate_ids([1, 2, 3], max_tokens=max_tok)
                pol = s.policy
                sp = s.spec_stats
                print(
                    json.dumps(
                        {
                            "arch": m.arch_id,
                            "backend": pol.backend_name.decode("utf-8", errors="replace"),
                            "mtp_active": bool(sp.mtp_active),
                            "gen_tokens": len(ids),
                            "token_ids": ids,
                        }
                    )
                )
        return 0

    print(f"error: unknown mode '{mode}'", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv))
