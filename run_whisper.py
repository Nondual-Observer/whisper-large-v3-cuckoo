#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified Whisper-Large-v3 Cuckoo Runner & Python API (`mlx` Metal, pure C++17/`cuda`, `cpu` SIMD).

CLI quickstart:
  python3 run_whisper.py audio.mp3
  python3 run_whisper.py --backend cuda --audio audio.wav --lang ru --srt sub.srt
  python3 run_whisper.py --backend mlx --self-test

Python API quickstart:
  from run_whisper import load_whisper
  model = load_whisper("whisper_large_v3_cuckoo.sph")  # auto-selects Metal or CUDA
  res = model.transcribe("audio.mp3", language="auto")
  print(res["language"], res["text"])
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from engine.vad import decode_audio_16k, format_srt, transcribe_with_vad

ROOT = Path(__file__).resolve().parent
DEFAULT_SPH_NAME = "whisper_large_v3_cuckoo.sph"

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


def _find_cpu_bin(explicit_bin: str | None = None) -> Path | None:
    cands = [Path(explicit_bin)] if explicit_bin else [
        ROOT / "build" / "cuckoo_whisper",
        ROOT / "build" / "Release" / "cuckoo_whisper.exe",
        ROOT / "build" / "cuckoo_whisper.exe",
    ]
    for c in cands:
        if c.is_file():
            return c
    return None


def _find_cuda_bin(explicit_bin: str | None = None) -> Path | None:
    cands = [Path(explicit_bin)] if explicit_bin else [
        ROOT / "build" / "cuckoo_whisper_cuda",
        ROOT / "build" / "Release" / "cuckoo_whisper_cuda.exe",
        ROOT / "build" / "cuckoo_whisper_cuda.exe",
    ]
    for c in cands:
        if c.exists():
            return c
    return None


def _find_cuda_lib() -> Path | None:
    for c in (
        ROOT / "build" / "libcuckoo_whisper_cuda.so",
        ROOT / "build" / "Release" / "cuckoo_whisper_cuda.dll",
        ROOT / "build" / "cuckoo_whisper_cuda.dll",
    ):
        if c.exists():
            return c
    return None


def _has_nvidia_gpu() -> bool:
    if shutil.which("nvidia-smi") is None:
        return False
    try:
        return subprocess.run(
            ["nvidia-smi", "-L"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=3,
            check=False,
        ).returncode == 0
    except Exception:
        return False


def detect_best_backend() -> str:
    if sys.platform == "darwin" and platform.machine() == "arm64":
        if importlib.util.find_spec("mlx") is not None:
            return "mlx"
    has_gpu = _has_nvidia_gpu()
    if has_gpu and (_find_cuda_bin() is not None or _find_cuda_lib() is not None):
        return "cuda"
    if has_gpu and importlib.util.find_spec("torch") is not None:
        return "cuda"
    for cpu_cand in (
        ROOT / "build" / "cuckoo_whisper",
        ROOT / "build" / "Release" / "cuckoo_whisper.exe",
        ROOT / "build" / "cuckoo_whisper.exe",
    ):
        if cpu_cand.exists():
            return "cpu"
    if importlib.util.find_spec("mlx") is not None:
        return "mlx"
    return "cuda" if has_gpu else "cpu"


def resolve_sph_path(sph_arg: str | None) -> Path:
    if sph_arg:
        p = Path(sph_arg)
        if not p.exists():
            raise FileNotFoundError(f"Specified --sph file not found: {p}")
        return p
    env_p = os.environ.get("CUCKOO_WHISPER_SPH")
    candidates = []
    if env_p:
        candidates.append(Path(env_p))
    candidates.extend([
        Path.cwd() / DEFAULT_SPH_NAME,
        ROOT / DEFAULT_SPH_NAME,
        ROOT / "weights" / DEFAULT_SPH_NAME,
    ])
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"Could not find {DEFAULT_SPH_NAME}. Pass --sph /path/to/{DEFAULT_SPH_NAME} "
        f"or set CUCKOO_WHISPER_SPH."
    )


def _write_wav_f32(path: Path, pcm: np.ndarray) -> None:
    """Write lossless 16 kHz mono IEEE float32 RIFF/WAVE (`fmt=3, bits=32`) for exact C++ CPU parity."""
    clean = np.ascontiguousarray(np.nan_to_num(pcm, nan=0.0, posinf=0.0, neginf=0.0), dtype="<f4")
    payload = clean.tobytes()
    fmt_chunk = struct.pack("<4sIHHIIHH", b"fmt ", 16, 3, 1, 16000, 16000 * 4, 4, 32)
    data_chunk = struct.pack("<4sI", b"data", len(payload)) + payload
    riff = struct.pack("<4sI4s", b"RIFF", 4 + len(fmt_chunk) + len(data_chunk), b"WAVE") + fmt_chunk + data_chunk
    path.write_bytes(riff)


class CuckooWhisperCPU:
    """Zero-dependency Python API wrapper around the standalone C++17 `cuckoo_whisper` CPU binary."""

    def __init__(self, sph_path: str | Path, cpu_bin: str | Path | None = None, threads: int = 0) -> None:
        self.sph_path = Path(sph_path).resolve()
        if not self.sph_path.is_file():
            raise FileNotFoundError(f"SPH3 file not found: {self.sph_path}")
        resolved_bin = _find_cpu_bin(str(cpu_bin) if cpu_bin else None)
        if resolved_bin is None:
            raise FileNotFoundError(
                "Compiled CPU binary `cuckoo_whisper` not found. "
                "Build with: cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j"
            )
        self.cpu_bin = resolved_bin.resolve()
        self.threads = min(256, threads) if threads > 0 else max(2, min(8, os.cpu_count() or 4))

    def self_test(self) -> str:
        res = subprocess.run([str(self.cpu_bin), "--self-test"], capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(res.stderr.strip() or res.stdout.strip() or f"rc={res.returncode}")
        return res.stdout.strip()

    def transcribe(
        self,
        audio: str | Path | np.ndarray,
        language: str | None = "auto",
        task: str = "transcribe",
        pi0: bool = True,
        max_tok: int = 224,
        experimental_silence_split: bool = False,
    ) -> dict[str, Any]:
        if task not in ("transcribe", "translate"):
            raise ValueError(f"Unsupported task {task!r} (expected 'transcribe' or 'translate')")
        if int(max_tok) < 1 or int(max_tok) > 448:
            raise ValueError(f"max_tok must be in 1..448, got {max_tok}")
        lang_norm = normalize_language(language)
        lang_arg = lang_norm if lang_norm is not None else "auto"
        pcm = decode_audio_16k(audio)
        if pcm.size == 0:
            return {
                "text": "",
                "language": lang_norm or "en",
                "language_prob": 1.0,
                "task": task,
                "duration_s": 0.0,
                "segments": [],
                "t_enc_ms": 0.0,
                "t_dec_ms": 0.0,
            }
        with tempfile.TemporaryDirectory() as td:
            wav_p = Path(td) / "in16k_f32.wav"
            json_p = Path(td) / "out.json"
            _write_wav_f32(wav_p, pcm)
            cmd = [
                str(self.cpu_bin),
                "--sph", str(self.sph_path),
                "--wav", str(wav_p),
                "--lang", lang_arg,
                "--task", task,
                "--threads", str(int(self.threads)),
                "--max-tokens", str(int(max_tok)),
                "--json", str(json_p),
            ]
            if not pi0:
                cmd.append("--no-pi0")
            if experimental_silence_split:
                cmd.append("--experimental-silence-split")
            proc = subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
            )
            if proc.returncode != 0 or not json_p.exists():
                raise RuntimeError(proc.stderr.strip() or proc.stdout.strip() or f"cuckoo_whisper failed (rc={proc.returncode})")
            return json.loads(json_p.read_text(encoding="utf-8"))

    def transcribe_batch(
        self,
        audios: list[str | Path | np.ndarray],
        language: str | None = "auto",
        task: str = "transcribe",
        pi0: bool = True,
        max_tok: int = 224,
        **_kwargs: Any,
    ) -> list[dict[str, Any]]:
        return [
            self.transcribe(a, language=language, task=task, pi0=pi0, max_tok=max_tok)
            for a in audios
        ]


def load_whisper(
    sph_path: str | Path | None = None,
    backend: str = "auto",
    device: str | None = None,
    threads: int = 0,
    cpu_bin: str | None = None,
) -> Any:
    """Load `CuckooWhisperMLX` (Metal), `CuckooWhisperCudaCPP` (zero-PyTorch CUDA), `CuckooWhisperCPU`, or `CuckooWhisperTorch`."""
    sph = resolve_sph_path(str(sph_path) if sph_path is not None else None)
    bk = detect_best_backend() if backend == "auto" else backend
    if bk == "mlx":
        from engine.metal_mlx.cuckoo_whisper_mlx import CuckooWhisperMLX
        return CuckooWhisperMLX(sph)
    if bk == "cuda":
        cuda_lib = _find_cuda_lib()
        want_native = cuda_lib is not None and (device is None or device in ("auto", "cuda") or str(device).startswith("cuda:"))
        if want_native:
            from engine.cuda_cpp.cuckoo_whisper_cuda_cpp import CuckooWhisperCudaCPP
            return CuckooWhisperCudaCPP(sph, device=device, lib_path=cuda_lib)
        from engine.cuda_triton.cuckoo_whisper_cuda import CuckooWhisperTorch
        return CuckooWhisperTorch(sph, device=device)
    if bk == "cuda_triton":
        from engine.cuda_triton.cuckoo_whisper_cuda import CuckooWhisperTorch
        return CuckooWhisperTorch(sph, device=device)
    if bk == "cpu":
        return CuckooWhisperCPU(sph, cpu_bin=cpu_bin, threads=threads)
    raise ValueError(f"Unsupported Python API backend: {bk!r} (use 'auto', 'mlx', 'cuda', 'cuda_triton', or 'cpu')")


def main() -> None:
    ap = argparse.ArgumentParser(description="Whisper-Large-v3 Cuckoo GPU runner (Apple MLX Metal & NVIDIA CUDA Triton)")
    ap.add_argument("audio_pos", nargs="?", default=None, help="Input audio file (.wav, .mp3, .m4a, .flac, .ogg, .mp4)")
    ap.add_argument("--backend", choices=["auto", "mlx", "cuda", "cuda_triton", "cpu"], default="auto")
    ap.add_argument("--self-test", action="store_true", help="Run weight-free kernel parity unit tests")
    ap.add_argument("--sph", default=None, help="Path to whisper_large_v3_cuckoo.sph (auto-detected if in current/repo dir)")
    ap.add_argument("--audio", default=None, help="Input audio file path")
    ap.add_argument("--lang", default="auto", help="Language ('auto', 'en', 'ru', ...) or full name ('russian')")
    ap.add_argument("--task", default="transcribe", choices=["transcribe", "translate"])
    ap.add_argument("--no-pi0", action="store_true", help="Disable encoder padding condensation")
    ap.add_argument("--vad", choices=["off", "auto", "energy", "silero"], default="off", help="Voice activity detection filter for long/silent streams (default: off)")
    ap.add_argument("--experimental-silence-split", action="store_true", help="Experimental untested energy-based >30s silence splitting (prefer --vad auto or silero)")
    ap.add_argument("--max-tokens", type=int, default=224, help="Max decoded tokens per 30s window")
    ap.add_argument("--device", default=None, help="CUDA/PyTorch device (e.g. 'cuda', 'cuda:0', 'mps', 'cpu')")
    ap.add_argument("--out", default=None, help="Write plain-text transcript to file")
    ap.add_argument("--srt", default=None, help="Write SRT subtitles to file")
    ap.add_argument("--json", default=None, help="Write full JSON output with segments and timings to file")
    ap.add_argument("--threads", "-t", type=int, default=0, help="CPU thread count (0=auto max(2,min(8,cores)), or explicit e.g. 2, 4, 8)")
    ap.add_argument("--cpu-bin", default=str(ROOT / "build" / "cuckoo_whisper"), help="Optional compiled C++ CPU binary")
    ap.add_argument("--cuda-bin", default=None, help="Optional compiled C++ CUDA binary")
    args = ap.parse_args()

    if args.max_tokens < 1 or args.max_tokens > 448:
        ap.error("--max-tokens must be in 1..448")
    backend = detect_best_backend() if args.backend == "auto" else args.backend
    audio_in = args.audio or args.audio_pos
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}

    if args.vad != "off" and not args.self_test:
        if not audio_in:
            ap.error("Provide an audio file (e.g. `python3 run_whisper.py audio.wav --vad auto`)")
        model = load_whisper(args.sph, backend=backend, device=args.device, threads=args.threads, cpu_bin=args.cpu_bin)
        res = transcribe_with_vad(
            model,
            audio_in,
            vad_mode=args.vad,
            language=args.lang,
            task=args.task,
            pi0=not args.no_pi0,
            max_tok=args.max_tokens,
        )
        print(
            f"[CUCKOO backend={backend} vad={res.get('vad_mode')} segs={res.get('vad_speech_segments')} "
            f"lang={res.get('language')} dur={res.get('duration_s')}s] {res.get('text', '')}",
            flush=True,
        )
        if args.out:
            Path(args.out).write_text(str(res.get("text", "")) + "\n", encoding="utf-8")
        if args.srt:
            Path(args.srt).write_text(format_srt(res.get("segments") or []), encoding="utf-8")
        if args.json:
            Path(args.json).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        raise SystemExit(0)

    if backend == "mlx":
        cmd = [sys.executable, str(ROOT / "engine/metal_mlx/cuckoo_whisper_mlx.py")]
        if args.self_test:
            cmd.append("--self-test")
            raise SystemExit(subprocess.call(cmd, env=env))
        if not audio_in:
            ap.error("Provide an audio file (e.g. `python3 run_whisper.py audio.wav` or `--audio audio.wav`)")
        sph = resolve_sph_path(args.sph)
        cmd += ["--sph", str(sph), "--audio", audio_in, "--lang", args.lang, "--task", args.task, "--max-tokens", str(args.max_tokens)]
        if args.no_pi0:
            cmd.append("--no-pi0")
        if args.experimental_silence_split:
            cmd.append("--experimental-silence-split")
        if args.out:
            cmd += ["--out", args.out]
        if args.srt:
            cmd += ["--srt", args.srt]
        if args.json:
            cmd += ["--json", args.json]
        raise SystemExit(subprocess.call(cmd, env=env))

    if backend in ("cuda", "cuda_triton"):
        cuda_bin = _find_cuda_bin(args.cuda_bin) if backend == "cuda" else None
        use_native_cuda = (
            cuda_bin is not None
            and (args.device is None or args.device in ("auto", "cuda") or args.device.startswith("cuda:"))
        )
        if use_native_cuda:
            if args.self_test:
                t_cmd = [str(cuda_bin), "--self-test"]
                if args.device:
                    t_cmd += ["--device", args.device]
                raise SystemExit(subprocess.call(t_cmd, env=env))
            if not audio_in:
                ap.error("Provide an audio file (e.g. `python3 run_whisper.py audio.wav` or `--audio audio.wav`)")
            sph = resolve_sph_path(args.sph)
            wav_p = Path(audio_in)
            if wav_p.is_file() and wav_p.suffix.lower() == ".wav":
                cmd = [
                    str(cuda_bin), "-m", str(sph), "-w", str(wav_p),
                    "-l", args.lang, "--task", args.task, "--max-tokens", str(args.max_tokens),
                ]
                if args.device:
                    cmd += ["--device", args.device]
                if args.no_pi0:
                    cmd.append("--no-pi0")
                if args.experimental_silence_split:
                    cmd.append("--experimental-silence-split")
                if args.out:
                    cmd += ["--out", args.out]
                if args.srt:
                    cmd += ["--srt", args.srt]
                if args.json:
                    cmd += ["--json", args.json]
                raise SystemExit(subprocess.call(cmd, env=env))
            # Compressed audio (.mp3/.flac/.ogg/.m4a/.mp4): decode via CuckooWhisperCudaCPP without importing torch
            if _find_cuda_lib() is not None:
                from engine.cuda_cpp.cuckoo_whisper_cuda_cpp import CuckooWhisperCudaCPP
                with CuckooWhisperCudaCPP(sph, device=args.device) as eng:
                    res = eng.transcribe(
                        audio_in, language=args.lang, task=args.task, pi0=not args.no_pi0,
                        max_tok=args.max_tokens, experimental_silence_split=args.experimental_silence_split,
                    )
                    load_s = eng.load_s
                print(
                    f"[CUDA-CPP load={load_s}s alloc_vram={res.get('peak_cuda_gib')}GiB "
                    f"lang={res['language']} dur={res['duration_s']}s enc={res['t_enc_ms']}ms dec={res['t_dec_ms']}ms] {res['text']}",
                    flush=True,
                )
                if args.out:
                    Path(args.out).write_text(res["text"] + "\n", encoding="utf-8")
                if args.srt:
                    Path(args.srt).write_text(format_srt(res["segments"]), encoding="utf-8")
                if args.json:
                    Path(args.json).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
                raise SystemExit(0)

        cmd = [sys.executable, str(ROOT / "engine/cuda_triton/cuckoo_whisper_cuda.py")]
        if args.device:
            cmd += ["--device", args.device]
        if args.self_test:
            cmd.append("--self-test")
            raise SystemExit(subprocess.call(cmd, env=env))
        if not audio_in:
            ap.error("Provide an audio file (e.g. `python3 run_whisper.py audio.wav` or `--audio audio.wav`)")
        sph = resolve_sph_path(args.sph)
        cmd += ["--sph", str(sph), "--audio", audio_in, "--lang", args.lang, "--task", args.task, "--max-tokens", str(args.max_tokens)]
        if args.no_pi0:
            cmd.append("--no-pi0")
        if args.experimental_silence_split:
            cmd.append("--experimental-silence-split")
        if args.out:
            cmd += ["--out", args.out]
        if args.srt:
            cmd += ["--srt", args.srt]
        if args.json:
            cmd += ["--json", args.json]
        raise SystemExit(subprocess.call(cmd, env=env))

    cpu_bin = _find_cpu_bin(args.cpu_bin)
    if cpu_bin is None:
        raise SystemExit(
            f"Compiled CPU binary not found at {args.cpu_bin}. "
            f"Build with: cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j"
        )
    if args.self_test:
        raise SystemExit(subprocess.call([str(cpu_bin), "--self-test"], env=env))
    if not audio_in:
        ap.error("Provide an audio file via `--audio audio.wav`")
    sph = resolve_sph_path(args.sph)
    n_threads = min(256, args.threads) if args.threads > 0 else max(2, min(8, os.cpu_count() or 4))
    in_path = Path(audio_in)
    if in_path.is_file() and in_path.suffix.lower() == ".wav":
        cmd = [
            str(cpu_bin), "--sph", str(sph), "--wav", str(in_path),
            "--lang", args.lang,
            "--task", args.task, "--threads", str(n_threads), "--max-tokens", str(args.max_tokens),
        ]
        if args.no_pi0:
            cmd.append("--no-pi0")
        if args.experimental_silence_split:
            cmd.append("--experimental-silence-split")
        if args.out:
            cmd += ["--out", args.out]
        if args.srt:
            cmd += ["--srt", args.srt]
        if args.json:
            cmd += ["--json", args.json]
        raise SystemExit(subprocess.call(cmd, env=env))

    pcm = decode_audio_16k(in_path)
    with tempfile.TemporaryDirectory() as td:
        wav_tmp = Path(td) / "in16k_f32.wav"
        _write_wav_f32(wav_tmp, pcm)
        cmd = [
            str(cpu_bin), "--sph", str(sph), "--wav", str(wav_tmp),
            "--lang", args.lang,
            "--task", args.task, "--threads", str(n_threads), "--max-tokens", str(args.max_tokens),
        ]
        if args.no_pi0:
            cmd.append("--no-pi0")
        if args.experimental_silence_split:
            cmd.append("--experimental-silence-split")
        if args.out:
            cmd += ["--out", args.out]
        if args.srt:
            cmd += ["--srt", args.srt]
        if args.json:
            cmd += ["--json", args.json]
        raise SystemExit(subprocess.call(cmd, env=env))


if __name__ == "__main__":
    main()
