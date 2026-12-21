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

Quick Start (ASR — 6 lines):
    from cuckoo_engine import CuckooModel
    with CuckooModel("cohere_transcribe_2_nano.sph") as model:
        with model.create_session(backend="auto") as sess:
            res = sess.transcribe_wav("clip_16khz.wav")
            print(res.text, f"(RTFx={res.rtfx:.2f}x)")

Quick Start (LLM — 6 lines):
    from cuckoo_engine import CuckooModel
    with CuckooModel("qwen35-4b-cuckoo-v4-q5q6_326gb.sph") as model:
        with model.create_session(backend="auto", mtp="auto", max_seq=4096) as sess:
            out_ids = sess.generate_ids([151644, 872, 198, 9707, 151645], max_tokens=64)
            print(out_ids, sess.spec_stats)
"""

from __future__ import annotations

import array
import base64
import ctypes
from dataclasses import dataclass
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

SPH_V12C_KV_CODEC_FP32 = 0
SPH_V12C_KV_CODEC_FP16 = 1
SPH_V12C_KV_CODEC_Q8_SYM = 2
SPH_V12C_KV_CODEC_SPLIT_Q4_ROPE = 3
SPH_V12C_KV_CODEC_Q4_NOPE = 4

SPH_ASR_FAMILY_NONE = 0
SPH_ASR_FAMILY_COHERE_NANO = 1
SPH_ASR_FAMILY_WHISPER = 2
SPH_ASR_FAMILY_CONFORMER_RNNT = 3

SPH_V14_ASR_OPT_NONE = 0
SPH_V14_ASR_OPT_UNLOAD_ENCODER_AFTER = 1 << 0
SPH_V14_ASR_OPT_WHISPER_ACTIVE_FRAMES = 1 << 2
SPH_V14_ASR_OPT_CPU_FAST_Q8 = 1 << 3

SPH_PASSPORT_MAX_EOS_IDS = 8
SPH_ROPE_MAX_AXES = 8
SPH_SPEC_MAX_DRAFT_LEN = 8
SPH_ASR_V14_MAX_TOPK = 8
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


# Import-time ABI layout verification (exact parity with include/sph/*.h, active even under python3 -O)
def _verify_abi_struct_sizes() -> None:
    expected = [
        ("SphError", ctypes.sizeof(SphError), 32),
        ("SphExecutionPassport", ctypes.sizeof(SphExecutionPassport), 336),
        ("SphExecutedPolicy", ctypes.sizeof(SphExecutedPolicy), 336),
        ("SphLoopGuardStepResult", ctypes.sizeof(SphLoopGuardStepResult), 48),
        ("SphGpuSessionOptionsV12", ctypes.sizeof(SphGpuSessionOptionsV12), 40),
        ("SphGpuResidencyStatsV12", ctypes.sizeof(SphGpuResidencyStatsV12), 88),
        ("SphSpecSessionOptionsV12b", ctypes.sizeof(SphSpecSessionOptionsV12b), 48),
        ("SphSpecStepResultV12b", ctypes.sizeof(SphSpecStepResultV12b), 72),
        ("SphSpecStatsV12b", ctypes.sizeof(SphSpecStatsV12b), 112),
        ("SphSessionConfigV12c", ctypes.sizeof(SphSessionConfigV12c), 104),
        ("SphMoeStreamOptionsV13", ctypes.sizeof(SphMoeStreamOptionsV13), 64),
        ("SphAsrModelInfoV14", ctypes.sizeof(SphAsrModelInfoV14), 96),
        ("SphAsrDecodeOptionsV14", ctypes.sizeof(SphAsrDecodeOptionsV14), 48),
        ("SphAsrTokenV14", ctypes.sizeof(SphAsrTokenV14), 88),
        ("SphAsrResultV14", ctypes.sizeof(SphAsrResultV14), 56),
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


def verify_abi_constants_against_header(
    sph_format_h: Union[str, os.PathLike[str]]
) -> Dict[str, int]:
    """Verify every `SPH_OK` / `SPH_ERR_*` constant against `include/sph/sph_format.h`."""
    text = Path(sph_format_h).read_text(encoding="utf-8")
    m = re.search(r"typedef\s+enum\s+sph_status\s*\{(.*?)\}\s*sph_status_t\s*;", text, re.S)
    if not m:
        raise ValueError(f"Could not locate `enum sph_status` in {sph_format_h}")
    header_vals: Dict[str, int] = {}
    for name, val in re.findall(r"\b(SPH_(?:OK|ERR_[A-Z0-9_]+))\s*=\s*(\d+)", m.group(1)):
        header_vals[name] = int(val)
    if not header_vals:
        raise ValueError(f"No SPH_OK/SPH_ERR_* entries parsed from {sph_format_h}")
    missing = sorted(set(header_vals) - set(SPH_STATUS_MAP))
    extra = sorted(set(SPH_STATUS_MAP) - set(header_vals))
    mismatched = [
        f"{k}: py={SPH_STATUS_MAP[k]} != h={header_vals[k]}"
        for k in sorted(set(header_vals) & set(SPH_STATUS_MAP))
        if SPH_STATUS_MAP[k] != header_vals[k]
    ]
    if missing or extra or mismatched:
        raise AssertionError(
            f"ABI status drift vs {sph_format_h}: "
            f"missing={missing}, extra={extra}, mismatched={mismatched}"
        )
    return header_vals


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
    lib.sph_moe_stream_options_v13_init.argtypes = [ctypes.POINTER(SphMoeStreamOptionsV13)]
    lib.sph_moe_stream_options_v13_init.restype = None
    lib.sph_asr_model_info_v14_init.argtypes = [ctypes.POINTER(SphAsrModelInfoV14)]
    lib.sph_asr_model_info_v14_init.restype = None
    lib.sph_asr_decode_options_v14_init.argtypes = [ctypes.POINTER(SphAsrDecodeOptionsV14)]
    lib.sph_asr_decode_options_v14_init.restype = None
    lib.sph_asr_result_v14_init.argtypes = [ctypes.POINTER(SphAsrResultV14)]
    lib.sph_asr_result_v14_init.restype = None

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

    lib.sph_runtime_session_destroy.argtypes = [c_vp]
    lib.sph_runtime_session_destroy.restype = None

    lib.sph_runtime_session_reset.argtypes = [c_vp]
    lib.sph_runtime_session_reset.restype = ctypes.c_int32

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

    lib.sph_runtime_get_gpu_residency_v12.argtypes = [c_vp, ctypes.POINTER(SphGpuResidencyStatsV12)]
    lib.sph_runtime_get_gpu_residency_v12.restype = ctypes.c_int32

    lib.sph_runtime_get_spec_stats_v12b.argtypes = [c_vp, ctypes.POINTER(SphSpecStatsV12b)]
    lib.sph_runtime_get_spec_stats_v12b.restype = ctypes.c_int32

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
        threads: int = 0,
        seed: int = 42,
        profile: Optional[str] = None,
        guard_mode: str = "active",
        mtp: str = "auto",
        draft_len: int = 4,
        kv_codec: str = "fp16",
        greedy: bool = False,
        penalty_window: Optional[Union[int, str]] = None,
        vram_budget_mb: int = 0,
        ram_budget_mb: int = 0,
        audio_dither: Optional[float] = None,
    ) -> "CuckooSession":
        if backend not in _BACKEND_MAP:
            raise ValueError(f"Unknown backend '{backend}' (expected auto|metal|cuda|cpu)")
        if guard_mode not in _GUARD_MAP:
            raise ValueError(f"Unknown guard_mode '{guard_mode}'")

        cfg = SphSessionConfig()
        self._lib.sph_session_config_init(ctypes.byref(cfg))
        cfg.backend_kind = _BACKEND_MAP[backend]
        cfg.num_threads = threads
        cfg.random_seed = seed
        cfg.guard_mode = _GUARD_MAP[guard_mode]
        if max_seq > 0:
            cfg.max_seq = max_seq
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

        prof_bytes = profile.encode("utf-8") if profile else None
        if prof_bytes is not None:
            cfg.profile_name = prof_bytes

        sess_handle = ctypes.c_void_p()
        err = SphError()
        self._lib.sph_error_init(ctypes.byref(err))

        if self.is_asr:
            st = self._lib.sph_runtime_session_create(
                self._handle,
                ctypes.byref(cfg),
                ctypes.byref(sess_handle),
                ctypes.byref(err),
            )
            if st != SPH_OK or not sess_handle.value:
                raise CuckooError("sph_runtime_session_create", st, err)
            return CuckooSession(self, sess_handle, prof_bytes)

        gpu_opts = SphGpuSessionOptionsV12()
        self._lib.sph_gpu_session_options_v12_init(ctypes.byref(gpu_opts))
        if vram_budget_mb > 0:
            gpu_opts.gpu_memory_budget_bytes = vram_budget_mb * 1024 * 1024
        if backend == "cpu":
            gpu_opts.max_gpu_layers = 0

        v12c_ptr = None
        v12c = SphSessionConfigV12c()
        if kv_codec != "fp32":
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
            else:
                raise ValueError(f"Unknown kv_codec '{kv_codec}' (expected fp16|q8|turbo|fp32)")
            v12c_ptr = ctypes.byref(v12c)

        moe_ptr = None
        moe = SphMoeStreamOptionsV13()
        if vram_budget_mb > 0 or ram_budget_mb > 0:
            self._lib.sph_moe_stream_options_v13_init(ctypes.byref(moe))
            moe.vram_budget_bytes = vram_budget_mb * 1024 * 1024
            moe.ram_budget_bytes = ram_budget_mb * 1024 * 1024
            moe_ptr = ctypes.byref(moe)

        spec = SphSpecSessionOptionsV12b()
        self._lib.sph_spec_session_options_v12b_init(ctypes.byref(spec))
        if mtp in ("auto", "on"):
            spec.mtp_enabled = 1
            spec.max_draft_len = max(1, min(8, int(draft_len)))
            st = self._lib.sph_runtime_session_create_v13(
                self._handle,
                ctypes.byref(cfg),
                ctypes.byref(gpu_opts),
                ctypes.byref(spec),
                v12c_ptr,
                moe_ptr,
                ctypes.byref(sess_handle),
                ctypes.byref(err),
            )
            if st == SPH_ERR_UNSUPPORTED_FEATURE and mtp == "auto":
                self._lib.sph_error_init(ctypes.byref(err))
                st = self._lib.sph_runtime_session_create_v13(
                    self._handle,
                    ctypes.byref(cfg),
                    ctypes.byref(gpu_opts),
                    None,
                    v12c_ptr,
                    moe_ptr,
                    ctypes.byref(sess_handle),
                    ctypes.byref(err),
                )
        elif mtp == "off":
            st = self._lib.sph_runtime_session_create_v13(
                self._handle,
                ctypes.byref(cfg),
                ctypes.byref(gpu_opts),
                None,
                v12c_ptr,
                moe_ptr,
                ctypes.byref(sess_handle),
                ctypes.byref(err),
            )
        else:
            raise ValueError(f"Unknown mtp mode '{mtp}' (expected auto|on|off)")

        if st != SPH_OK or not sess_handle.value:
            raise CuckooError("sph_runtime_session_create_v13", st, err)

        session = CuckooSession(self, sess_handle, prof_bytes)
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
    ):
        self._model = model
        self._lib = model._lib
        self._handle = handle
        self._keepalive = keepalive_ref

    @property
    def policy(self) -> SphExecutedPolicy:
        pol = SphExecutedPolicy()
        self._lib.sph_executed_policy_init(ctypes.byref(pol))
        self._lib.sph_runtime_get_executed_policy(self._handle, ctypes.byref(pol))
        return pol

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
        flags: int = 0,
    ) -> AsrResult:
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
        dopts.flags = flags | (SPH_V14_ASR_OPT_UNLOAD_ENCODER_AFTER if unload_encoder else 0)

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
        )

    def transcribe_wav(
        self,
        wav_path: Union[str, os.PathLike[str]],
        **kwargs: object,
    ) -> AsrResult:
        pcm = load_wav_16k_mono_f32(wav_path)
        return self.transcribe_pcm(pcm, **kwargs)  # type: ignore[arg-type]

    # ---- LLM API ----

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
    if len(argv) < 3 or argv[1] in ("-h", "--help"):
        print(
            "Usage:\n"
            "  python3 cuckoo_engine.py --asr <model.sph> <audio_16k.wav> [backend]\n"
            "  python3 cuckoo_engine.py --llm <model.sph> [backend] [max_tokens]\n"
            "  python3 cuckoo_engine.py --verify-abi-headers <path/to/sph_format.h>",
            file=sys.stderr,
        )
        return 0 if (len(argv) >= 2 and argv[1] in ("-h", "--help")) else 2

    mode = argv[1]
    if mode == "--verify-abi-headers":
        vals = verify_abi_constants_against_header(argv[2])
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

    model_path = argv[2]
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
