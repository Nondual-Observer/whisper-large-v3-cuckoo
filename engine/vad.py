#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Voice Activity Detection (VAD) and timestamped chunk orchestration for Whisper-Large-v3 Cuckoo.

Supports:
  - `silero`: official `silero-vad` neural model (optional dependency: `pip install silero-vad`)
  - `energy`: zero-dependency spectral-energy VAD (numpy only: RMS + speech-band 300-3400 Hz
              energy ratio + Wiener spectral flatness noise rejection + adaptive threshold)
  - `auto`:   uses `silero` when installed locally, otherwise falls back to `energy`.
"""
from __future__ import annotations

import importlib.util
import math
import shutil
import struct
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

SR = 16000
_SILERO_CACHE: dict[str, Any] = {}


def resample_1d_16k_np(pcm: np.ndarray, orig_sr: int, target_sr: int = SR) -> np.ndarray:
    """Anti-aliased resampler to 16 kHz (polyphase FIR if scipy is available, else exact FFT low-pass)."""
    osr = int(orig_sr)
    tsr = int(target_sr)
    if osr < 1000 or osr > 768000:
        raise ValueError(f"Unsupported sample rate {orig_sr} Hz (expected 1000..768000 Hz)")
    if osr == tsr or pcm.size == 0:
        return np.ascontiguousarray(pcm, dtype=np.float32)
    est_out = float(pcm.shape[0]) * float(tsr) / float(osr)
    if not math.isfinite(est_out) or est_out > float(1 << 29):
        raise ValueError("Resampled audio length exceeds maximum supported duration")
    try:
        from scipy.signal import resample_poly

        g = math.gcd(osr, tsr)
        return np.ascontiguousarray(resample_poly(pcm, tsr // g, osr // g), dtype=np.float32)
    except Exception:
        n_out = max(1, int(round(est_out)))
        spec = np.fft.rfft(pcm.astype(np.float64))
        spec_out = np.zeros(n_out // 2 + 1, dtype=np.complex128)
        k_copy = min(spec.shape[0], spec_out.shape[0])
        spec_out[:k_copy] = spec[:k_copy]
        out = np.fft.irfft(spec_out, n=n_out) * (float(n_out) / float(pcm.shape[0]))
        return np.ascontiguousarray(out, dtype=np.float32)


def read_riff_wav_any_np(path: Path) -> tuple[np.ndarray, int] | None:
    """Zero-dependency RIFF/WAVE reader supporting 8/16/24/32-bit PCM, 32/64-bit IEEE float, and WAVE_FORMAT_EXTENSIBLE."""
    data = path.read_bytes()
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return None
    pos = 12
    fmt_tag = channels = sr = bits = 0
    pcm_bytes: bytes | None = None
    while pos + 8 <= len(data):
        cid = data[pos : pos + 4]
        csz = struct.unpack_from("<I", data, pos + 4)[0]
        body = data[pos + 8 : min(len(data), pos + 8 + csz)]
        if cid == b"fmt " and len(body) >= 16:
            fmt_tag, channels, sr, _, _, bits = struct.unpack_from("<HHIIHH", body, 0)
            if fmt_tag == 0xFFFE and len(body) >= 26:
                fmt_tag = struct.unpack_from("<H", body, 24)[0]
        elif cid == b"data":
            if pcm_bytes is None:
                pcm_bytes = body
        pos += 8 + csz + (csz & 1)
    if pcm_bytes is None:
        return None
    if channels <= 0 or channels > 64 or sr < 1000 or sr > 768000:
        raise ValueError(
            f"Unsupported WAV header: channels={channels}, sample_rate={sr} Hz (expected 1..64 ch, 1000..768000 Hz)"
        )
    if fmt_tag == 1:
        if bits == 16:
            nb = (len(pcm_bytes) // 2) * 2
            arr = np.frombuffer(pcm_bytes[:nb], dtype="<i2").astype(np.float32) / 32768.0
        elif bits == 24:
            n_samp = len(pcm_bytes) // 3
            b = np.frombuffer(pcm_bytes[: n_samp * 3], dtype=np.uint8).reshape(n_samp, 3)
            i32 = b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16)
            i32 = np.where(i32 & 0x800000, i32 - 0x1000000, i32)
            arr = i32.astype(np.float32) / 8388608.0
        elif bits == 32:
            nb = (len(pcm_bytes) // 4) * 4
            arr = np.frombuffer(pcm_bytes[:nb], dtype="<i4").astype(np.float32) / 2147483648.0
        elif bits == 8:
            arr = (np.frombuffer(pcm_bytes, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            return None
    elif fmt_tag == 3:
        if bits == 32:
            nb = (len(pcm_bytes) // 4) * 4
            arr = np.frombuffer(pcm_bytes[:nb], dtype="<f4").astype(np.float32, copy=True)
        elif bits == 64:
            nb = (len(pcm_bytes) // 8) * 8
            arr = np.frombuffer(pcm_bytes[:nb], dtype="<f8").astype(np.float32)
        else:
            return None
    else:
        return None
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if channels > 1:
        n_frames = arr.shape[0] // channels
        arr = arr[: n_frames * channels].reshape(n_frames, channels).mean(axis=1)
    return arr, sr


def decode_audio_16k(audio_input: str | Path | np.ndarray) -> np.ndarray:
    """Decode any audio file (.wav, .flac, .ogg, .mp3, .m4a, .mp4) or ndarray into 16 kHz mono float32."""
    if isinstance(audio_input, np.ndarray):
        arr = np.nan_to_num(np.asarray(audio_input, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if arr.ndim == 2:
            arr = arr.mean(axis=1, dtype=np.float32) if arr.shape[1] <= 8 else arr.mean(axis=0, dtype=np.float32)
        elif arr.ndim > 2:
            arr = arr.mean(axis=-1, dtype=np.float32).reshape(-1)
        return np.ascontiguousarray(arr.reshape(-1), dtype=np.float32)

    p = Path(audio_input)
    if not p.is_file():
        raise FileNotFoundError(f"Audio file not found: {p}")

    # Zero-dependency native RIFF/WAVE path (any bit depth, channel count, or sample rate)
    if p.suffix.lower() == ".wav":
        parsed = read_riff_wav_any_np(p)
        if parsed is not None:
            pcm, sr = parsed
            out = resample_1d_16k_np(pcm, sr, SR)
            return np.ascontiguousarray(np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32)

    if importlib.util.find_spec("soundfile") is not None:
        try:
            import soundfile as sf

            data, sr = sf.read(str(p), dtype="float32", always_2d=False)
            if data.ndim > 1:
                data = data.mean(axis=-1, dtype=np.float32)
            out = resample_1d_16k_np(data, int(sr), SR)
            return np.ascontiguousarray(np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32)
        except ValueError:
            raise
        except Exception:
            pass

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [
            ffmpeg, "-nostdin", "-threads", "0", "-i", str(p),
            "-t", "14400", "-f", "s16le", "-ac", "1", "-acodec", "pcm_s16le", "-ar", str(SR), "-",
        ]
        proc = subprocess.run(cmd, capture_output=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed on {p}: {proc.stderr.decode('utf-8', errors='replace')}")
        return np.ascontiguousarray(np.frombuffer(proc.stdout, dtype="<i2").astype(np.float32) / 32768.0)

    raise RuntimeError(f"Unable to decode {p}: install ffmpeg (for mp3/m4a/mp4) or soundfile (for flac/ogg)")


def _detect_silero(
    wav: np.ndarray,
    threshold: float = 0.5,
    min_speech_ms: int = 250,
    min_silence_ms: int = 450,
    speech_pad_ms: int = 150,
) -> list[tuple[int, int]]:
    if importlib.util.find_spec("silero_vad") is None:
        raise ImportError(
            "Silero VAD requested, but `silero-vad` is not installed. "
            "Install with `pip install silero-vad` or use `--vad energy` / `--vad auto`."
        )
    import silero_vad  # type: ignore

    if "model" not in _SILERO_CACHE:
        _SILERO_CACHE["model"] = silero_vad.load_silero_vad()
    model = _SILERO_CACHE["model"]
    ts = silero_vad.get_speech_timestamps(
        wav,
        model,
        sampling_rate=SR,
        threshold=threshold,
        min_speech_duration_ms=min_speech_ms,
        min_silence_duration_ms=min_silence_ms,
        speech_pad_ms=speech_pad_ms,
    )
    return [(int(t["start"]), int(t["end"])) for t in ts if int(t["end"]) > int(t["start"])]


def _detect_energy(
    wav: np.ndarray,
    min_rms: float = 0.008,
    min_band_ratio: float = 0.25,
    max_flatness: float = 0.52,
    min_speech_s: float = 0.25,
    min_silence_s: float = 0.45,
    pad_s: float = 0.15,
    max_segment_s: float = 29.0,
) -> list[tuple[int, int]]:
    """
    Zero-dependency spectral-energy voice activity detector:
      1. Computes 30 ms frame RMS and 5-frame (~90 ms) Welch-smoothed power spectrum.
      2. Checks 200-3800 Hz speech-band energy ratio and smoothed Wiener spectral flatness.
         Single-frame white noise fluctuates down to exp(-gamma)~0.56, whereas 5-frame
         smoothed white/pink noise stays >=0.67-0.90 while voiced speech stays ~0.02-0.38.
      3. Rejects silence, mains hum (<200 Hz), and stationary white/pink noise, then applies
         adaptive floor + hysteresis smoothing + segment padding + >29 s valley splits.
    """
    n = int(len(wav))
    if n < int(0.1 * SR):
        return []

    frame_len = 480  # 30 ms at 16 kHz
    hop = 240        # 15 ms hop
    n_frames = 1 + max(0, (n - frame_len) // hop)
    if n_frames == 0:
        return []

    # Build strided frame view safely via copying padded tail
    need = (n_frames - 1) * hop + frame_len
    if need > n:
        buf = np.pad(wav, (0, need - n), mode="constant")
    else:
        buf = wav
    idx = np.arange(frame_len)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = buf[idx]

    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    if float(np.max(rms)) < min_rms:
        return []

    win = np.hanning(frame_len).astype(np.float32)
    spec = np.fft.rfft(frames * win[None, :], axis=1)
    power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float64) + 1e-12
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / SR)

    # 5-frame centered Welch smoothing (zero cumsum cancellation error)
    if n_frames >= 5:
        padded_p = np.pad(power, ((2, 2), (0, 0)), mode="edge")
        p_sm = 0.2 * (
            padded_p[0:n_frames]
            + padded_p[1 : n_frames + 1]
            + padded_p[2 : n_frames + 2]
            + padded_p[3 : n_frames + 3]
            + padded_p[4 : n_frames + 4]
        )
    else:
        p_sm = power

    speech_mask_f = (freqs >= 200.0) & (freqs <= 3800.0)
    total_pow = np.sum(p_sm[:, 1:], axis=1) + 1e-12
    band_pow = np.sum(p_sm[:, speech_mask_f], axis=1)
    band_ratio = band_pow / total_pow

    # Wiener spectral flatness inside 200-3800 Hz speech band on Welch-smoothed spectrum
    bp = np.maximum(p_sm[:, speech_mask_f], 1e-12)
    geo = np.exp(np.mean(np.log(bp), axis=1))
    arith = np.mean(bp, axis=1) + 1e-12
    flatness = geo / arith

    # Adaptive floor anchored to 15th percentile of active-ish frames
    noise_floor = float(np.percentile(rms, 15))
    dyn_thresh = max(min_rms, noise_floor * 2.5)
    # If whole clip is continuous loud speech (noise_floor high), do not raise threshold above 0.03
    if noise_floor > 0.012:
        dyn_thresh = min(dyn_thresh, 0.030)

    is_speech = (rms >= dyn_thresh) & (band_ratio >= min_band_ratio) & (flatness <= max_flatness)
    if not np.any(is_speech):
        return []

    # Collect raw runs of active frames
    raw_runs: list[tuple[int, int]] = []
    in_run = False
    st = 0
    for i, flag in enumerate(is_speech):
        if flag and not in_run:
            st = i
            in_run = True
        elif not flag and in_run:
            raw_runs.append((st, i))
            in_run = False
    if in_run:
        raw_runs.append((st, n_frames))

    # Merge runs separated by brief pauses < min_silence_s
    min_sil_frames = max(1, int(round(min_silence_s * SR / hop)))
    merged: list[list[int]] = []
    for s_f, e_f in raw_runs:
        if merged and (s_f - merged[-1][1]) <= min_sil_frames:
            merged[-1][1] = e_f
        else:
            merged.append([s_f, e_f])

    # Drop short clicks < min_speech_s and convert to padded sample bounds
    min_sp_frames = max(1, int(round(min_speech_s * SR / hop)))
    pad_samples = int(round(pad_s * SR))
    segs: list[tuple[int, int]] = []
    for s_f, e_f in merged:
        if (e_f - s_f) < min_sp_frames:
            continue
        s_smp = max(0, s_f * hop - pad_samples)
        e_smp = min(n, e_f * hop + frame_len + pad_samples)
        if segs and s_smp <= segs[-1][1]:
            segs[-1] = (segs[-1][0], max(segs[-1][1], e_smp))
        else:
            segs.append((s_smp, e_smp))

    # Split overly long segments (> max_segment_s) at lowest-energy valley inside [65%, 95%]
    max_smp = int(round(max_segment_s * SR))
    final_segs: list[tuple[int, int]] = []
    for s_smp, e_smp in segs:
        cur = s_smp
        while (e_smp - cur) > max_smp:
            win_lo = cur + int(0.65 * max_smp)
            win_hi = min(e_smp, cur + max_smp)
            f_lo = max(0, win_lo // hop)
            f_hi = min(n_frames - 1, win_hi // hop)
            if f_hi > f_lo:
                valley_f = f_lo + int(np.argmin(rms[f_lo : f_hi + 1]))
                cut = min(e_smp, max(cur + SR, valley_f * hop))
            else:
                cut = cur + max_smp
            final_segs.append((cur, cut))
            cur = cut
        if e_smp > cur:
            final_segs.append((cur, e_smp))
    return final_segs


def detect_speech_segments(
    wav: np.ndarray,
    mode: str = "auto",
) -> tuple[list[tuple[int, int]], str]:
    """Detect speech sample intervals [(start, end), ...]; returns (segments, active_backend)."""
    m = (mode or "off").strip().lower()
    if m == "off":
        return ([(0, len(wav))] if len(wav) > 0 else []), "off"
    if m == "silero":
        return _detect_silero(wav), "silero"
    if m == "energy":
        return _detect_energy(wav), "energy"
    if m == "auto":
        if importlib.util.find_spec("silero_vad") is not None:
            try:
                return _detect_silero(wav), "silero"
            except Exception:
                pass
        return _detect_energy(wav), "energy"
    raise ValueError(f"Unsupported VAD mode {mode!r} (expected 'off', 'auto', 'energy', or 'silero')")


def pack_vad_chunks(
    segments: list[tuple[int, int]],
    max_chunk_s: float = 29.0,
    max_gap_s: float = 1.5,
) -> list[tuple[int, int]]:
    """Coalesce nearby speech segments into chunks <= max_chunk_s to minimize encoder calls."""
    if not segments:
        return []
    max_smp = int(round(max_chunk_s * SR))
    max_gap = int(round(max_gap_s * SR))
    packed: list[tuple[int, int]] = [segments[0]]
    for s, e in segments[1:]:
        ps, pe = packed[-1]
        if (s - pe) <= max_gap and (e - ps) <= max_smp:
            packed[-1] = (ps, max(pe, e))
        else:
            packed.append((s, e))
    return packed


def transcribe_with_vad(
    model: Any,
    audio: str | Path | np.ndarray,
    *,
    vad_mode: str = "auto",
    language: str = "auto",
    task: str = "transcribe",
    pi0: bool = True,
    max_tok: int = 224,
) -> dict[str, Any]:
    """Run any Whisper Cuckoo backend over VAD-filtered speech segments with exact global timestamps."""
    wav = decode_audio_16k(audio)
    dur_s = round(len(wav) / float(SR), 3)
    mode = (vad_mode or "off").strip().lower()
    if mode == "off":
        res = model.transcribe(wav, language=language, task=task, pi0=pi0, max_tok=max_tok)
        res.setdefault("vad_mode", "off")
        res.setdefault("duration_s", dur_s)
        return res

    t0 = time.perf_counter()
    raw_segs, active_vad = detect_speech_segments(wav, mode=mode)
    chunks = pack_vad_chunks(raw_segs)
    vad_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    if not chunks:
        return {
            "text": "",
            "language": None if language == "auto" else language,
            "duration_s": dur_s,
            "segments": [],
            "t_enc_ms": 0.0,
            "t_dec_ms": 0.0,
            "vad_mode": active_vad,
            "vad_ms": vad_ms,
            "vad_speech_segments": 0,
        }

    texts: list[str] = []
    all_segments: list[dict[str, Any]] = []
    det_lang = None if language == "auto" else language
    tot_enc = 0.0
    tot_dec = 0.0

    for s_smp, e_smp in chunks:
        offset_s = s_smp / float(SR)
        chunk_wav = np.ascontiguousarray(wav[s_smp:e_smp], dtype=np.float32)
        chunk_lang = det_lang if det_lang else "auto"
        res = model.transcribe(chunk_wav, language=chunk_lang, task=task, pi0=pi0, max_tok=max_tok)
        if det_lang is None and res.get("language"):
            det_lang = str(res["language"])
        tot_enc += float(res.get("t_enc_ms", 0.0))
        tot_dec += float(res.get("t_dec_ms", 0.0))
        txt = str(res.get("text", "")).strip()
        if txt:
            texts.append(txt)
        sub_segs = res.get("segments") or []
        if sub_segs:
            for seg in sub_segs:
                st_txt = str(seg.get("text", "")).strip()
                if not st_txt:
                    continue
                all_segments.append({
                    "start": round(offset_s + float(seg.get("start", 0.0)), 3),
                    "end": round(offset_s + float(seg.get("end", len(chunk_wav) / float(SR))), 3),
                    "text": st_txt,
                })
        elif txt:
            all_segments.append({
                "start": round(offset_s, 3),
                "end": round(e_smp / float(SR), 3),
                "text": txt,
            })

    return {
        "text": " ".join(texts).strip(),
        "language": det_lang or "en",
        "duration_s": dur_s,
        "segments": all_segments,
        "t_enc_ms": round(tot_enc, 2),
        "t_dec_ms": round(tot_dec, 2),
        "vad_mode": active_vad,
        "vad_ms": vad_ms,
        "vad_speech_segments": len(chunks),
    }


def _fmt_ts(sec: float, sep: str) -> str:
    ms = max(0, int(round(sec * 1000.0)))
    hh, rem = divmod(ms, 3600000)
    mm, rem = divmod(rem, 60000)
    ss, ms = divmod(rem, 1000)
    return f"{hh:02d}:{mm:02d}:{ss:02d}{sep}{ms:03d}"


def format_srt(segments: list[dict[str, Any]]) -> str:
    blocks = []
    idx = 1
    for seg in segments:
        txt = str(seg.get("text", "")).strip()
        if not txt:
            continue
        s = _fmt_ts(float(seg.get("start", 0.0)), ",")
        e = _fmt_ts(float(seg.get("end", 0.0)), ",")
        blocks.append(f"{idx}\n{s} --> {e}\n{txt}")
        idx += 1
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def format_vtt(segments: list[dict[str, Any]]) -> str:
    blocks = ["WEBVTT"]
    for seg in segments:
        txt = str(seg.get("text", "")).strip()
        if not txt:
            continue
        s = _fmt_ts(float(seg.get("start", 0.0)), ".")
        e = _fmt_ts(float(seg.get("end", 0.0)), ".")
        blocks.append(f"{s} --> {e}\n{txt}")
    return "\n\n".join(blocks) + "\n"
