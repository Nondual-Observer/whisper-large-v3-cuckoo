#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Zero-PyTorch ctypes wrapper for the compiled C++17 / CUDA library (`libcuckoo_whisper_cuda.so`).
Preserves the exact `CuckooWhisperMLX` / `CuckooWhisperTorch` Python API:
  model = CuckooWhisperCudaCPP("whisper_large_v3_cuckoo.sph", device="cuda:0")
  res = model.transcribe("audio.wav", language="auto")
without importing torch, triton, or transformers.
"""
from __future__ import annotations

import ctypes
import json
import os
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np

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
    lib.cuckoo_cuda_free_str.argtypes = [ctypes.c_void_p]
    lib.cuckoo_cuda_free_str.restype = None
    return lib


def parse_cuda_device_id(device: str | int | None) -> int:
    if device is None or device in ("auto", "cuda"):
        return 0
    if isinstance(device, int):
        return device
    s = str(device).strip().lower()
    if s.startswith("cuda:"):
        return int(s.split(":", 1)[1])
    return int(s)


def _is_native_16k_mono_wav(p: Path) -> bool:
    if p.suffix.lower() != ".wav":
        return False
    try:
        with wave.open(str(p), "rb") as wf:
            return wf.getframerate() == SAMPLE_RATE and wf.getnchannels() == 1 and wf.getsampwidth() == 2
    except Exception:
        return False


def _load_audio_mono_16k_np(audio: str | Path | np.ndarray) -> np.ndarray:
    if isinstance(audio, np.ndarray):
        return np.ascontiguousarray(audio.astype(np.float32, copy=False).reshape(-1))
    p = Path(audio)
    if not p.exists():
        raise FileNotFoundError(f"Audio file not found: {p}")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(f"ffmpeg is required to decode non-16kHz/compressed audio file: {p}")
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-threads", "0", "-i", str(p), "-f", "s16le", "-ac", "1", "-acodec", "pcm_s16le", "-ar", str(SAMPLE_RATE), "-"],
        capture_output=True, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {p}:\n{proc.stderr.decode('utf-8', errors='replace')}")
    return np.ascontiguousarray(np.frombuffer(proc.stdout, dtype="<i2").astype(np.float32) / 32768.0)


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
        lang_b = os.fsencode(language or "auto")
        task_b = os.fsencode(task)
        json_ptr = ctypes.c_void_p()
        err_buf = ctypes.create_string_buffer(1024)

        if isinstance(audio, (str, Path)) and _is_native_16k_mono_wav(Path(audio)):
            rc = self._lib.cuckoo_cuda_transcribe_wav_json(
                self._handle, os.fsencode(str(audio)), lang_b, task_b,
                int(bool(pi0)), int(max_tok), int(bool(experimental_silence_split)),
                ctypes.byref(json_ptr), err_buf, len(err_buf),
            )
        else:
            pcm = _load_audio_mono_16k_np(audio)
            pcm_ptr = pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            rc = self._lib.cuckoo_cuda_transcribe_pcm_json(
                self._handle, pcm_ptr, ctypes.c_size_t(pcm.size), lang_b, task_b,
                int(bool(pi0)), int(max_tok), int(bool(experimental_silence_split)),
                ctypes.byref(json_ptr), err_buf, len(err_buf),
            )

        if rc != 0 or not json_ptr:
            msg = err_buf.value.decode("utf-8", errors="replace")
            raise RuntimeError(f"Cuckoo CUDA transcription failed: {msg}")
        try:
            raw = ctypes.cast(json_ptr, ctypes.c_char_p).value.decode("utf-8", errors="replace")
            return json.loads(raw)
        finally:
            self._lib.cuckoo_cuda_free_str(json_ptr)
