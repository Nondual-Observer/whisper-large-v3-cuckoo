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
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DEFAULT_SPH_NAME = "whisper_large_v3_cuckoo.sph"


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


def detect_best_backend() -> str:
    if sys.platform == "darwin" and platform.machine() == "arm64":
        if importlib.util.find_spec("mlx") is not None:
            return "mlx"
    if _find_cuda_bin() is not None or _find_cuda_lib() is not None:
        return "cuda"
    if importlib.util.find_spec("torch") is not None:
        return "cuda"
    if (ROOT / "build" / "cuckoo_whisper").exists():
        return "cpu"
    return "cuda"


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


def load_whisper(sph_path: str | Path | None = None, backend: str = "auto", device: str | None = None) -> Any:
    """Load `CuckooWhisperMLX` (Metal), `CuckooWhisperCudaCPP` (zero-PyTorch CUDA), or `CuckooWhisperTorch`."""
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
    raise ValueError(f"Unsupported Python API backend: {bk!r} (use 'auto', 'mlx', 'cuda', or 'cuda_triton')")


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

    if args.max_tokens < 1:
        ap.error("--max-tokens must be >= 1")
    backend = detect_best_backend() if args.backend == "auto" else args.backend
    audio_in = args.audio or args.audio_pos
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}

    if args.vad != "off" and not args.self_test:
        if not audio_in:
            ap.error("Provide an audio file (e.g. `python3 run_whisper.py audio.wav --vad auto`)")
        import json
        from engine.vad import format_srt, transcribe_with_vad

        if backend == "cpu":
            cpu_bin = Path(args.cpu_bin)
            if not cpu_bin.exists():
                raise SystemExit(
                    f"Compiled CPU binary not found at {cpu_bin}. "
                    f"Build with: cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j"
                )
            sph = resolve_sph_path(args.sph)
            n_threads = args.threads if args.threads > 0 else max(2, min(8, os.cpu_count() or 4))

            class _CpuBinVadModel:
                def transcribe(self, chunk: Any, language: str = "auto", task: str = "transcribe", pi0: bool = True, max_tok: int = 224) -> dict[str, Any]:
                    import re
                    import tempfile
                    import wave
                    import numpy as np

                    pcm = np.clip(np.asarray(chunk, dtype=np.float32) * 32767.0, -32768.0, 32767.0).astype("<i2")
                    with tempfile.NamedTemporaryFile(prefix="cuckoo_cpu_vad_", suffix=".wav", delete=False) as tf:
                        wav_tmp = Path(tf.name)
                    try:
                        with wave.open(str(wav_tmp), "wb") as wf:
                            wf.setnchannels(1)
                            wf.setsampwidth(2)
                            wf.setframerate(16000)
                            wf.writeframes(pcm.tobytes())
                        c_cmd = [
                            str(cpu_bin), "-m", str(sph), "-w", str(wav_tmp),
                            "-l", language, "--task", task, "-t", str(n_threads), "--max-tokens", str(max_tok),
                        ]
                        if not pi0:
                            c_cmd.append("--no-pi0")
                        proc = subprocess.run(
                            c_cmd, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", env=env, check=False,
                        )
                        if proc.returncode != 0:
                            raise RuntimeError(proc.stderr.strip() or f"CPU binary failed with code {proc.returncode}")
                        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
                        hdr = lines[0] if lines and lines[0].startswith("[CPU-SPH") else ""
                        txt = "\n".join(lines[1:] if hdr else lines).strip()
                        m_lang = re.search(r"lang=([^\s|\]]+)", hdr)
                        det_l = m_lang.group(1) if m_lang else (None if language == "auto" else language)
                        dur = round(len(pcm) / 16000.0, 3)
                        return {
                            "text": txt,
                            "language": det_l,
                            "duration_s": dur,
                            "segments": ([{"start": 0.0, "end": dur, "text": txt}] if txt else []),
                            "t_enc_ms": 0.0,
                            "t_dec_ms": 0.0,
                        }
                    finally:
                        wav_tmp.unlink(missing_ok=True)

            model: Any = _CpuBinVadModel()
        else:
            model = load_whisper(args.sph, backend=backend, device=args.device)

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
            is_wav16 = False
            if wav_p.exists() and wav_p.suffix.lower() == ".wav":
                try:
                    import wave
                    with wave.open(str(wav_p), "rb") as wf:
                        is_wav16 = wf.getframerate() == 16000 and wf.getnchannels() == 1 and wf.getsampwidth() == 2
                except Exception:
                    is_wav16 = False
            if is_wav16:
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
            # Compressed / non-16kHz audio: decode via ffmpeg cleanly via CuckooWhisperCudaCPP without importing torch
            if _find_cuda_lib() is not None:
                import json
                from engine.cuda_cpp.cuckoo_whisper_cuda_cpp import CuckooWhisperCudaCPP
                eng = CuckooWhisperCudaCPP(sph, device=args.device)
                res = eng.transcribe(
                    audio_in, language=args.lang, task=args.task, pi0=not args.no_pi0,
                    max_tok=args.max_tokens, experimental_silence_split=args.experimental_silence_split,
                )
                print(
                    f"[CUDA-CPP load={eng.load_s}s alloc_vram={res.get('peak_cuda_gib')}GiB "
                    f"lang={res['language']} dur={res['duration_s']}s enc={res['t_enc_ms']}ms dec={res['t_dec_ms']}ms] {res['text']}",
                    flush=True,
                )
                if args.out:
                    Path(args.out).write_text(res["text"] + "\n", encoding="utf-8")
                if args.srt:
                    from engine.cuda_cpp.cuckoo_whisper_cuda_cpp import format_srt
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

    cpu_bin = Path(args.cpu_bin)
    if not cpu_bin.exists():
        raise SystemExit(f"Compiled CPU binary not found at {cpu_bin}. Build with: cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j")
    if args.self_test:
        raise SystemExit(subprocess.call([str(cpu_bin), "--self-test"], env=env))
    if not audio_in:
        ap.error("Provide an audio file via `--audio audio.wav`")
    sph = resolve_sph_path(args.sph)
    n_threads = args.threads if args.threads > 0 else max(2, min(8, os.cpu_count() or 4))
    cmd = [
        str(cpu_bin), "-m", str(sph), "-w", audio_in,
        "-l", args.lang,
        "--task", args.task, "-t", str(n_threads), "--max-tokens", str(args.max_tokens),
    ]
    if args.no_pi0:
        cmd.append("--no-pi0")
    if args.experimental_silence_split:
        cmd.append("--experimental-silence-split")
    raise SystemExit(subprocess.call(cmd, env=env))


if __name__ == "__main__":
    main()
