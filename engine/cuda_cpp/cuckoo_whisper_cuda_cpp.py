#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Zero-PyTorch ctypes wrapper for the compiled C++17 / CUDA library (`libcuckoo_whisper_cuda.so`).
Preserves the exact `CuckooWhisperMLX` / `CuckooWhisperTorch` Python API plus high-throughput GPU batching:
  model = CuckooWhisperCudaCPP("whisper_large_v3_cuckoo.sph", device="cuda:0")
  res = model.transcribe("audio.wav", language="auto")
  results = model.transcribe_batch([wav0, wav1, ...], language="en")
without importing torch, triton, or transformers.
"""
from __future__ import annotations

import ctypes
import json
import os
import sys
import wave
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from engine.vad import decode_audio_16k  # noqa: E402

SAMPLE_RATE = 16000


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
        txt = str(seg.get("text", "")).strip()
        if not txt:
            continue
        blocks.append(f"{idx}\n{format_srt_ts(float(seg['start']))} --> {format_srt_ts(float(seg['end']))}\n{txt}")
        idx += 1
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def _find_shared_lib(lib_path: str | Path | None = None) -> Path:
    root = Path(__file__).resolve().parent.parent.parent
    cands = [Path(lib_path)] if lib_path else [
        root / "build" / "libcuckoo_whisper_cuda.so",
        root / "build" / "Release" / "cuckoo_whisper_cuda.dll",
        root / "build" / "cuckoo_whisper_cuda.dll",
        root / "build" / "libcuckoo_whisper_cuda.dylib",
    ]
    for p in cands:
        if p.exists():
            return p
    raise FileNotFoundError(
        "Compiled CUDA shared library not found. Build with: "
        "cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j"
    )


def _bind_lib(lib_path: str | Path | None = None) -> ctypes.CDLL:
    p = _find_shared_lib(lib_path)
    lib = ctypes.CDLL(str(p))
    lib.cuckoo_cuda_self_test.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
    lib.cuckoo_cuda_self_test.restype = ctypes.c_int
    lib.cuckoo_cuda_create.argtypes = [
        ctypes.c_char_p, ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_size_t,
    ]
    lib.cuckoo_cuda_create.restype = ctypes.c_int
    lib.cuckoo_cuda_destroy.argtypes = [ctypes.c_void_p]
    lib.cuckoo_cuda_destroy.restype = None
    lib.cuckoo_cuda_get_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.cuckoo_cuda_get_stats.restype = None
    lib.cuckoo_cuda_transcribe_wav_json.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_size_t,
    ]
    lib.cuckoo_cuda_transcribe_wav_json.restype = ctypes.c_int
    lib.cuckoo_cuda_transcribe_pcm_json.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_size_t,
    ]
    lib.cuckoo_cuda_transcribe_pcm_json.restype = ctypes.c_int
    if hasattr(lib, "cuckoo_cuda_transcribe_pcm_batch_json"):
        lib.cuckoo_cuda_transcribe_pcm_batch_json.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_size_t,
            ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.cuckoo_cuda_transcribe_pcm_batch_json.restype = ctypes.c_int
    lib.cuckoo_cuda_free_str.argtypes = [ctypes.c_void_p]
    lib.cuckoo_cuda_free_str.restype = None
    return lib


def parse_cuda_device_id(device: str | int | None) -> int:
    if device is None or device in ("auto", "cuda"):
        return 0
    if isinstance(device, bool):
        raise ValueError(f"Invalid CUDA device: {device!r}")
    if isinstance(device, int):
        dev_id = device
    else:
        s = str(device).strip().lower()
        if s.startswith("cuda:"):
            dev_id = int(s.split(":", 1)[1])
        else:
            dev_id = int(s)
    if dev_id < 0 or dev_id > 63:
        raise ValueError(f"CUDA device index out of range (0..63): {dev_id}")
    return dev_id


def _is_native_16k_mono_wav(p: Path) -> bool:
    if p.suffix.lower() != ".wav" or not p.is_file():
        return False
    try:
        with wave.open(str(p), "rb") as wf:
            return wf.getframerate() == SAMPLE_RATE and wf.getnchannels() == 1 and wf.getsampwidth() == 2
    except Exception:
        return False


def _load_audio_mono_16k_np(audio: str | Path | np.ndarray) -> np.ndarray:
    return decode_audio_16k(audio)


def run_cuda_cpp_self_test(device: str | int | None = None, lib_path: str | Path | None = None) -> str:
    lib = _bind_lib(lib_path)
    buf = ctypes.create_string_buffer(1024)
    rc = lib.cuckoo_cuda_self_test(parse_cuda_device_id(device), buf, len(buf))
    msg = buf.value.decode("utf-8", errors="replace")
    if rc != 0:
        raise RuntimeError(f"CUDA C++ self-test failed: {msg}")
    return msg


class CuckooWhisperCudaCPP:
    """Zero-PyTorch Whisper-Large-v3 Cuckoo GPU inference engine backed by libcuckoo_whisper_cuda."""

    def __init__(self, sph_path: str | Path, device: str | int | None = None, lib_path: str | Path | None = None) -> None:
        self._lib = _bind_lib(lib_path)
        self._handle = ctypes.c_void_p()
        self.device_id = parse_cuda_device_id(device)
        err_buf = ctypes.create_string_buffer(1024)
        rc = self._lib.cuckoo_cuda_create(
            os.fsencode(str(sph_path)), self.device_id,
            ctypes.byref(self._handle), err_buf, len(err_buf),
        )
        if rc != 0:
            raise ValueError(err_buf.value.decode("utf-8", errors="replace"))
        self.load_s = 0.0
        self.weights_vram_gib = 0.0
        self.peak_cuda_gib = 0.0
        self._refresh_stats()

    def _refresh_stats(self) -> None:
        if not getattr(self, "_handle", None):
            return
        l_s = ctypes.c_double()
        w_g = ctypes.c_double()
        p_g = ctypes.c_double()
        self._lib.cuckoo_cuda_get_stats(self._handle, ctypes.byref(l_s), ctypes.byref(w_g), ctypes.byref(p_g))
        self.load_s = round(float(l_s.value), 3)
        self.weights_vram_gib = round(float(w_g.value), 3)
        self.peak_cuda_gib = round(float(p_g.value), 3)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.cuckoo_cuda_destroy(self._handle)
            self._handle = ctypes.c_void_p()

    def __enter__(self) -> "CuckooWhisperCudaCPP":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def transcribe(
        self,
        audio: str | Path | np.ndarray,
        language: str | None = "auto",
        task: str = "transcribe",
        pi0: bool = True,
        max_tok: int = 224,
        experimental_silence_split: bool = False,
    ) -> dict[str, Any]:
        if not self._handle:
            raise RuntimeError("CuckooWhisperCudaCPP handle has been closed")
        if task not in ("transcribe", "translate"):
            raise ValueError(f"Unsupported task {task!r} (expected 'transcribe' or 'translate')")
        if int(max_tok) < 1 or int(max_tok) > 448:
            raise ValueError(f"max_tok must be in 1..448, got {max_tok}")
        lang_b = os.fsencode(language or "auto")
        task_b = os.fsencode(task)
        json_ptr = ctypes.c_void_p()
        err_buf = ctypes.create_string_buffer(1024)

        if isinstance(audio, (str, Path)) and Path(audio).is_file() and Path(audio).suffix.lower() == ".wav":
            rc = self._lib.cuckoo_cuda_transcribe_wav_json(
                self._handle, os.fsencode(str(audio)), lang_b, task_b,
                int(bool(pi0)), int(max_tok), int(bool(experimental_silence_split)),
                ctypes.byref(json_ptr), err_buf, len(err_buf),
            )
            if rc != 0:
                msg = err_buf.value.decode("utf-8", errors="replace")
                if "Unsupported WAV" in msg or "Unsupported language" in msg or "exceeds" in msg:
                    raise ValueError(msg)
                # Only fall back to soundfile/ffmpeg when a .wav file is actually a non-RIFF container;
                # never swallow CUDA/OOM/cuBLAS/runtime errors by retrying via ffmpeg.
                if "Not a RIFF WAVE file" in msg:
                    pcm = _load_audio_mono_16k_np(audio)
                    pcm_ptr = pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if pcm.size > 0 else None
                    rc = self._lib.cuckoo_cuda_transcribe_pcm_json(
                        self._handle, pcm_ptr, ctypes.c_size_t(pcm.size), lang_b, task_b,
                        int(bool(pi0)), int(max_tok), int(bool(experimental_silence_split)),
                        ctypes.byref(json_ptr), err_buf, len(err_buf),
                    )
                else:
                    raise RuntimeError(f"Cuckoo CUDA transcription failed: {msg}")
        else:
            pcm = _load_audio_mono_16k_np(audio)
            pcm_ptr = pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if pcm.size > 0 else None
            rc = self._lib.cuckoo_cuda_transcribe_pcm_json(
                self._handle, pcm_ptr, ctypes.c_size_t(pcm.size), lang_b, task_b,
                int(bool(pi0)), int(max_tok), int(bool(experimental_silence_split)),
                ctypes.byref(json_ptr), err_buf, len(err_buf),
            )

        if rc != 0 or not json_ptr:
            msg = err_buf.value.decode("utf-8", errors="replace")
            if "Unsupported language" in msg or "Unsupported WAV" in msg:
                raise ValueError(msg)
            raise RuntimeError(f"Cuckoo CUDA transcription failed: {msg}")
        try:
            self._refresh_stats()
            raw = ctypes.cast(json_ptr, ctypes.c_char_p).value.decode("utf-8", errors="replace")
            return json.loads(raw)
        finally:
            self._lib.cuckoo_cuda_free_str(json_ptr)

    def transcribe_batch(
        self,
        audios: Sequence[str | Path | np.ndarray],
        language: str | None = "auto",
        task: str = "transcribe",
        pi0: bool = True,
        max_tok: int = 224,
        enc_batch_size: int = 0,
        dec_batch_size: int = 0,
        strict_gemv: bool = False,
    ) -> list[dict[str, Any]]:
        """
        True GPU-batched transcription for `audios` (paths or 16 kHz float32 mono numpy arrays).
        Preserves exact input order and full multi-window timestamp-seek parity across >30s audio.
        """
        if not self._handle:
            raise RuntimeError("CuckooWhisperCudaCPP handle has been closed")
        if task not in ("transcribe", "translate"):
            raise ValueError(f"Unsupported task {task!r} (expected 'transcribe' or 'translate')")
        if int(max_tok) < 1 or int(max_tok) > 448:
            raise ValueError(f"max_tok must be in 1..448, got {max_tok}")
        if int(enc_batch_size) < 0 or int(dec_batch_size) < 0:
            raise ValueError("enc_batch_size and dec_batch_size must be >= 0")

        n = len(audios)
        if n == 0:
            return []
        if not hasattr(self._lib, "cuckoo_cuda_transcribe_pcm_batch_json"):
            return [
                self.transcribe(a, language=language, task=task, pi0=pi0, max_tok=max_tok)
                for a in audios
            ]

        waves: list[np.ndarray] = []
        offsets_list: list[int] = [0]
        total_len = 0
        for item in audios:
            if isinstance(item, np.ndarray):
                arr = np.ascontiguousarray(item, dtype=np.float32)
                if arr.ndim > 1:
                    arr = np.ascontiguousarray(arr.mean(axis=-1), dtype=np.float32)
                elif arr.ndim == 0:
                    arr = arr.reshape(1)
            else:
                arr = _load_audio_mono_16k_np(item)
            waves.append(arr)
            total_len += int(arr.size)
            offsets_list.append(total_len)

        pcm_concat = np.empty(total_len, dtype=np.float32)
        for i, arr in enumerate(waves):
            if arr.size > 0:
                pcm_concat[offsets_list[i] : offsets_list[i + 1]] = arr

        offsets_arr = (ctypes.c_size_t * (n + 1))(*offsets_list)
        pcm_ptr = pcm_concat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if total_len > 0 else None
        lang_b = os.fsencode(language or "auto")
        task_b = os.fsencode(task)
        json_ptr = ctypes.c_void_p()
        err_buf = ctypes.create_string_buffer(1024)

        rc = self._lib.cuckoo_cuda_transcribe_pcm_batch_json(
            self._handle,
            pcm_ptr,
            offsets_arr,
            ctypes.c_size_t(n),
            lang_b,
            task_b,
            int(bool(pi0)),
            int(max_tok),
            int(enc_batch_size),
            int(dec_batch_size),
            int(bool(strict_gemv)),
            ctypes.byref(json_ptr),
            err_buf,
            len(err_buf),
        )
        if rc != 0 or not json_ptr:
            msg = err_buf.value.decode("utf-8", errors="replace")
            if "Unsupported language" in msg or "Invalid" in msg:
                raise ValueError(msg)
            raise RuntimeError(f"Cuckoo CUDA batch transcription failed: {msg}")
        try:
            self._refresh_stats()
            raw = ctypes.cast(json_ptr, ctypes.c_char_p).value.decode("utf-8", errors="replace")
            return json.loads(raw)
        finally:
            self._lib.cuckoo_cuda_free_str(json_ptr)
