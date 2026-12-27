#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified Whisper-Large-v3 Cuckoo Runner & Python API powered by the prebuilt
`cuckoo-engine` Binary SDK (`libsph_shared` C11 ABI + `cuckoo_asr` CLI fallback).

CLI quickstart:
  python3 run_whisper.py audio.mp3
  python3 run_whisper.py --backend cuda --audio audio.wav --lang ru --srt sub.srt
  python3 run_whisper.py --self-test

Python API quickstart:
  from run_whisper import load_whisper
  with load_whisper("whisper_large_v3_cuckoo.sph") as model:
      res = model.transcribe("audio.mp3", language="auto")
      print(res["language"], res["text"])
"""
from __future__ import annotations

import argparse
import array
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.vad import decode_audio_16k, format_srt, format_vtt, transcribe_with_vad  # noqa: E402
from python import cuckoo_engine as sdk  # noqa: E402

DEFAULT_SPH_NAME = "whisper_large_v3_cuckoo.sph"
SAMPLE_RATE = 16000
WINDOW_SAMPLES = 30 * SAMPLE_RATE

WHISPER_EOT_ID = 50257
WHISPER_SOT_ID = 50258
WHISPER_FIRST_LANG_ID = 50259
WHISPER_TRANSLATE_ID = 50359
WHISPER_TRANSCRIBE_ID = 50360
WHISPER_NOTIMESTAMPS_ID = 50364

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
WHISPER_LANG_CODES: tuple[str, ...] = tuple(WHISPER_LANGUAGES.keys())
WHISPER_LANG_TO_TOKEN_ID: dict[str, int] = {
    code: WHISPER_FIRST_LANG_ID + idx for idx, code in enumerate(WHISPER_LANG_CODES)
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


def build_whisper_prompt_ids(language: str | None = "auto", task: str = "transcribe") -> list[int]:
    """Build Whisper Large v3 decoder prompt token IDs for the C11 ASR runtime."""
    if task not in ("transcribe", "translate"):
        raise ValueError(f"Unsupported task {task!r} (expected 'transcribe' or 'translate')")
    lang_norm = normalize_language(language)
    if lang_norm is None:
        return [WHISPER_SOT_ID]
    lang_id = WHISPER_LANG_TO_TOKEN_ID[lang_norm]
    task_id = WHISPER_TRANSLATE_ID if task == "translate" else WHISPER_TRANSCRIBE_ID
    return [WHISPER_SOT_ID, lang_id, task_id, WHISPER_NOTIMESTAMPS_ID]


def detect_language_from_tokens(token_ids: Sequence[int], fallback: str = "en") -> str:
    """Extract emitted Whisper language token ID (50259..50358) from decoded tokens."""
    hi = WHISPER_FIRST_LANG_ID + len(WHISPER_LANG_CODES)
    for tid in token_ids:
        t = int(tid)
        if WHISPER_FIRST_LANG_ID <= t < hi:
            return WHISPER_LANG_CODES[t - WHISPER_FIRST_LANG_ID]
    return fallback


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
        return "metal"
    if _has_nvidia_gpu():
        return "cuda"
    return "cpu"


def _normalize_backend_name(backend: str) -> str:
    b = (backend or "auto").strip().lower()
    if b == "mlx":
        return "metal"
    if b not in ("auto", "metal", "cuda", "cpu"):
        raise ValueError(f"Unsupported backend {backend!r} (expected 'auto', 'metal', 'cuda', or 'cpu')")
    return b


def resolve_sph_path(sph_arg: str | None) -> Path:
    if sph_arg:
        p = Path(sph_arg)
        if not p.exists():
            raise FileNotFoundError(f"Specified --sph file not found: {p}")
        return p
    env_p = os.environ.get("CUCKOO_WHISPER_SPH")
    candidates: list[Path] = []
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
    """Write lossless 16 kHz mono IEEE float32 RIFF/WAVE (fmt=3, bits=32)."""
    clean = np.ascontiguousarray(np.nan_to_num(pcm, nan=0.0, posinf=0.0, neginf=0.0), dtype="<f4")
    payload = clean.tobytes()
    fmt_chunk = struct.pack("<4sIHHIIHH", b"fmt ", 16, 3, 1, SAMPLE_RATE, SAMPLE_RATE * 4, 4, 32)
    data_chunk = struct.pack("<4sI", b"data", len(payload)) + payload
    riff = struct.pack("<4sI4s", b"RIFF", 4 + len(fmt_chunk) + len(data_chunk), b"WAVE") + fmt_chunk + data_chunk
    path.write_bytes(riff)


def _pcm_to_f32_array(pcm: np.ndarray) -> array.array:
    clean = np.ascontiguousarray(np.nan_to_num(pcm, nan=0.0, posinf=0.0, neginf=0.0), dtype="<f4")
    arr = array.array("f")
    arr.frombytes(clean.tobytes())
    return arr


def _candidate_bundle_dirs() -> list[Path]:
    dirs: list[Path] = []
    env_dir = os.environ.get("CUCKOO_ENGINE_DIR")
    if env_dir:
        base = Path(env_dir)
        dirs.extend([base / "lib", base / "bin", base])
    for base in (ROOT, Path.cwd()):
        dirs.extend([base / "lib", base / "bin"])
        if base.is_dir():
            for sub in sorted(base.glob("cuckoo-engine-bin-*")):
                if sub.is_dir():
                    dirs.extend([sub / "lib", sub / "bin", sub])
    dirs.extend([ROOT / "python" / "lib", ROOT / "python"])
    return dirs


def find_sdk_library(lib_path: str | Path | None = None) -> str | None:
    """Locate prebuilt `libsph_shared.{dylib,so,dll}` in `./lib`, `CUCKOO_ENGINE_DIR`, or `CUCKOO_LIB_PATH`."""
    if lib_path:
        p = Path(lib_path)
        if p.is_file():
            return str(p.resolve())
        raise FileNotFoundError(f"Cuckoo shared library not found at: {p}")
    env_p = os.environ.get("CUCKOO_LIB_PATH")
    if env_p and Path(env_p).is_file():
        return str(Path(env_p).resolve())
    names = ["libsph_shared.dylib"] if sys.platform == "darwin" else (
        ["sph_shared.dll", "libsph_shared.dll"] if sys.platform == "win32" else ["libsph_shared.so"]
    )
    for d in _candidate_bundle_dirs():
        for name in names:
            cand = d / name
            if cand.is_file():
                return str(cand.resolve())
    return None


def find_asr_cli(cli_path: str | Path | None = None) -> str | None:
    """Locate prebuilt `cuckoo_asr` CLI binary in `./bin`, `CUCKOO_ENGINE_DIR`, `CUCKOO_ASR_BIN`, or `PATH`."""
    if cli_path:
        p = Path(cli_path)
        if p.is_file():
            return str(p.resolve())
        raise FileNotFoundError(f"cuckoo_asr binary not found at: {p}")
    env_bin = os.environ.get("CUCKOO_ASR_BIN")
    if env_bin and Path(env_bin).is_file():
        return str(Path(env_bin).resolve())
    names = ["cuckoo_asr.exe", "cuckoo_asr"] if sys.platform == "win32" else ["cuckoo_asr"]
    for d in _candidate_bundle_dirs():
        for name in names:
            cand = d / name
            if cand.is_file():
                return str(cand.resolve())
    for name in names:
        found = shutil.which(name)
        if found:
            return found
    return None


def _sdk_install_hint() -> str:
    return (
        "Prebuilt Cuckoo Binary SDK (`libsph_shared` or `cuckoo_asr`) not found. "
        "Download the platform bundle (cuckoo-engine-bin-macos-arm64-metal.tar.gz, "
        "cuckoo-engine-bin-linux-x86_64-cuda.tar.gz, or cuckoo-engine-bin-linux-x86_64-cpu.tar.gz) "
        "from GitHub Releases, unpack `bin/` and `lib/` into this repository root, "
        "or set CUCKOO_ENGINE_DIR=/path/to/unpacked-sdk."
    )


class CuckooWhisper:
    """Unified Whisper-Large-v3 Cuckoo runner over the frozen `cuckoo-engine` Binary SDK."""

    def __init__(
        self,
        sph_path: str | Path,
        backend: str = "auto",
        threads: int = 0,
        lib_path: str | Path | None = None,
        asr_bin: str | Path | None = None,
        unload_encoder: bool = False,
        cpu_fast_q8: bool = True,
        compute: str = "turbo",
    ) -> None:
        if compute not in ("turbo", "strict_fp32"):
            raise ValueError(f"Unsupported compute mode {compute!r} (expected 'turbo' or 'strict_fp32')")
        self.sph_path = Path(sph_path).resolve()
        if not self.sph_path.is_file():
            raise FileNotFoundError(f"SPH3 file not found: {self.sph_path}")
        self.backend = _normalize_backend_name(backend)
        self.threads = max(0, min(256, int(threads)))
        self.unload_encoder = bool(unload_encoder)
        self.compute = compute
        self.cpu_fast_q8 = False if compute == "strict_fp32" else bool(cpu_fast_q8)
        self._model: sdk.CuckooModel | None = None
        self._session: sdk.CuckooSession | None = None
        self._asr_bin: Path | None = None
        self.active_backend: str = self.backend

        sdk_err: Exception | None = None
        if asr_bin is None:
            resolved_lib = find_sdk_library(lib_path)
            if resolved_lib is not None or lib_path is not None:
                try:
                    self._model = sdk.CuckooModel(self.sph_path, lib_path=resolved_lib)
                    self._session = self._model.create_session(
                        backend=self.backend,
                        threads=self.threads,
                        compute=self.compute,
                        cpu_fast_q8=self.cpu_fast_q8,
                    )
                    pol_name = self._session.policy.backend_name.decode("utf-8", errors="replace").strip()
                    self.active_backend = pol_name or self.backend
                    return
                except (FileNotFoundError, OSError) as exc:
                    sdk_err = exc
                    self.close()
                    if lib_path is not None:
                        raise FileNotFoundError(f"Could not load requested libsph_shared at {lib_path}: {exc}") from exc

        found_cli = find_asr_cli(asr_bin)
        if found_cli is not None:
            self._asr_bin = Path(found_cli).resolve()
            self.active_backend = self.backend
            return

        detail = f" ({sdk_err})" if sdk_err is not None else ""
        raise FileNotFoundError(f"{_sdk_install_hint()}{detail}")

    def close(self) -> None:
        if self._session is not None:
            self._session.close()
            self._session = None
        if self._model is not None:
            self._model.close()
            self._model = None

    def __enter__(self) -> "CuckooWhisper":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _run_chunk_cli(
        self,
        chunk: np.ndarray,
        prompt_ids: list[int],
        *,
        pi0: bool,
        max_tok: int,
        unload_encoder: bool,
        cpu_fast_q8: bool,
    ) -> dict[str, Any]:
        if self._asr_bin is None:
            raise RuntimeError("cuckoo_asr binary handle is not initialized")
        with tempfile.TemporaryDirectory() as td:
            wav_p = Path(td) / "chunk_16k_f32.wav"
            _write_wav_f32(wav_p, chunk)
            cmd = [
                str(self._asr_bin),
                "--model", str(self.sph_path),
                "--audio", str(wav_p),
                "--backend", self.backend,
                "--max-tokens", str(int(max_tok)),
                "--prompt", ",".join(str(x) for x in prompt_ids),
                "--json",
            ]
            if self.threads > 0:
                cmd += ["--threads", str(self.threads)]
            if self.compute == "strict_fp32":
                cmd.append("--strict-fp32")
            else:
                cmd += ["--pi0", "full" if pi0 else "off"]
                cmd.append("--cpu-fast-q8" if cpu_fast_q8 else "--cpu-strict-f32")
            if unload_encoder:
                cmd.append("--unload-encoder")
            proc = subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    proc.stderr.strip() or proc.stdout.strip() or f"cuckoo_asr failed (rc={proc.returncode})"
                )
            data = json.loads(proc.stdout)
            toks = [int(t["id"]) for t in data.get("tokens", []) if isinstance(t, dict) and "id" in t]
            return {
                "text": str(data.get("text", "")).strip(),
                "token_ids": toks,
                "encode_ms": float(data.get("encode_ms", 0.0)),
                "decode_ms": float(data.get("decode_ms", 0.0)),
                "backend": self.backend,
            }

    def _run_chunk(
        self,
        chunk: np.ndarray,
        prompt_ids: list[int],
        *,
        pi0: bool,
        max_tok: int,
        unload_encoder: bool,
        cpu_fast_q8: bool,
    ) -> dict[str, Any]:
        if self._session is not None:
            eff_q8 = False if self.compute == "strict_fp32" else bool(cpu_fast_q8)
            eff_pi0 = "off" if (not pi0 or self.compute == "strict_fp32") else "full"
            res = self._session.transcribe_pcm(
                _pcm_to_f32_array(chunk),
                prompt_ids=prompt_ids,
                unload_encoder=unload_encoder,
                max_tokens=int(max_tok),
                compute=self.compute,
                cpu_fast_q8=eff_q8,
                pi0=eff_pi0,
            )
            return {
                "text": res.text.strip(),
                "token_ids": list(res.token_ids),
                "encode_ms": float(res.encode_ms),
                "decode_ms": float(res.decode_ms),
                "backend": res.backend_name or self.active_backend,
            }
        return self._run_chunk_cli(
            chunk,
            prompt_ids,
            pi0=pi0,
            max_tok=max_tok,
            unload_encoder=unload_encoder,
            cpu_fast_q8=cpu_fast_q8,
        )

    def transcribe(
        self,
        audio: str | Path | np.ndarray,
        language: str | None = "auto",
        task: str = "transcribe",
        pi0: bool = True,
        max_tok: int = 224,
        unload_encoder: bool | None = None,
        cpu_fast_q8: bool | None = None,
    ) -> dict[str, Any]:
        if task not in ("transcribe", "translate"):
            raise ValueError(f"Unsupported task {task!r} (expected 'transcribe' or 'translate')")
        if int(max_tok) < 1 or int(max_tok) > 448:
            raise ValueError(f"max_tok must be in 1..448, got {max_tok}")
        lang_norm = normalize_language(language)
        pcm = decode_audio_16k(audio)
        dur_s = round(len(pcm) / float(SAMPLE_RATE), 3)
        if pcm.size == 0:
            return {
                "text": "",
                "language": lang_norm or "en",
                "task": task,
                "duration_s": 0.0,
                "segments": [],
                "t_enc_ms": 0.0,
                "t_dec_ms": 0.0,
                "rtfx": 0.0,
                "gen_ids": [],
                "backend": self.active_backend,
            }

        use_unload = self.unload_encoder if unload_encoder is None else bool(unload_encoder)
        use_fast_q8 = self.cpu_fast_q8 if cpu_fast_q8 is None else bool(cpu_fast_q8)

        spans: list[tuple[int, int]] = []
        pos = 0
        while pos < pcm.size:
            end = min(pcm.size, pos + WINDOW_SAMPLES)
            spans.append((pos, end))
            pos = end

        texts: list[str] = []
        segments: list[dict[str, Any]] = []
        all_ids: list[int] = []
        tot_enc_ms = 0.0
        tot_dec_ms = 0.0
        det_lang = lang_norm
        active_bk = self.active_backend

        for s_idx, e_idx in spans:
            prompt_ids = build_whisper_prompt_ids(det_lang or "auto", task=task)
            chunk = np.ascontiguousarray(pcm[s_idx:e_idx], dtype=np.float32)
            out = self._run_chunk(
                chunk,
                prompt_ids,
                pi0=bool(pi0),
                max_tok=int(max_tok),
                unload_encoder=use_unload,
                cpu_fast_q8=use_fast_q8,
            )
            if det_lang is None:
                det_lang = detect_language_from_tokens(out["token_ids"], fallback="en")
            tot_enc_ms += float(out["encode_ms"])
            tot_dec_ms += float(out["decode_ms"])
            all_ids.extend(out["token_ids"])
            active_bk = str(out.get("backend") or active_bk)
            txt = str(out["text"]).strip()
            if txt:
                texts.append(txt)
                segments.append({
                    "start": round(s_idx / float(SAMPLE_RATE), 3),
                    "end": round(e_idx / float(SAMPLE_RATE), 3),
                    "text": txt,
                })

        wall_s = (tot_enc_ms + tot_dec_ms) * 1e-3
        rtfx = round(dur_s / wall_s, 2) if wall_s > 0.0 else 0.0
        return {
            "text": " ".join(texts).strip(),
            "language": det_lang or "en",
            "task": task,
            "duration_s": dur_s,
            "segments": segments,
            "t_enc_ms": round(tot_enc_ms, 2),
            "t_dec_ms": round(tot_dec_ms, 2),
            "rtfx": rtfx,
            "gen_ids": all_ids,
            "backend": active_bk,
        }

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
    threads: int = 0,
    lib_path: str | Path | None = None,
    asr_bin: str | Path | None = None,
    unload_encoder: bool = False,
    cpu_fast_q8: bool = True,
    compute: str = "turbo",
) -> CuckooWhisper:
    """Load Whisper-Large-v3 Cuckoo via the unified `cuckoo-engine` Binary SDK."""
    sph = resolve_sph_path(str(sph_path) if sph_path is not None else None)
    bk = _normalize_backend_name(backend)
    return CuckooWhisper(
        sph,
        backend=bk,
        threads=threads,
        lib_path=lib_path,
        asr_bin=asr_bin,
        unload_encoder=unload_encoder,
        cpu_fast_q8=cpu_fast_q8,
        compute=compute,
    )


def run_sdk_self_test(
    lib_path: str | Path | None = None,
    asr_bin: str | Path | None = None,
) -> dict[str, Any]:
    """Verify frozen C11 ABI header parity, ctypes struct sizes, prompt builder, and optional SDK binary."""
    hdr = ROOT / "include" / "sph" / "sph_format.h"
    status_vals = sdk.verify_abi_constants_against_header(hdr)
    sdk._verify_abi_struct_sizes()

    if build_whisper_prompt_ids("en", "transcribe") != [50258, 50259, 50360, 50364]:
        raise RuntimeError("Whisper EN prompt token contract mismatch")
    if build_whisper_prompt_ids("russian", "translate") != [50258, 50263, 50359, 50364]:
        raise RuntimeError("Whisper RU translate prompt token contract mismatch")
    if build_whisper_prompt_ids("auto", "transcribe") != [50258]:
        raise RuntimeError("Whisper auto-language prompt token contract mismatch")
    if detect_language_from_tokens([50263, 1234]) != "ru":
        raise RuntimeError("Whisper language token detector mismatch")

    lib_found = find_sdk_library(lib_path)
    lib_loaded = False
    if lib_found is not None:
        sdk.load_library(lib_found)
        lib_loaded = True

    cli_found = find_asr_cli(asr_bin)
    return {
        "abi_constants_verified": len(status_vals),
        "default_backend": detect_best_backend(),
        "libsph_shared_path": lib_found,
        "libsph_shared_loaded": lib_loaded,
        "cuckoo_asr_path": cli_found,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Whisper-Large-v3 Cuckoo runner powered by the prebuilt cuckoo-engine Binary SDK"
    )
    ap.add_argument("audio_pos", nargs="?", default=None, help="Input audio file (.wav, .mp3, .m4a, .flac, .ogg, .mp4)")
    ap.add_argument("--backend", choices=["auto", "metal", "cuda", "cpu"], default="auto")
    ap.add_argument("--self-test", action="store_true", help="Verify frozen C11 ABI parity, prompt contract, and SDK discovery")
    ap.add_argument("--sph", default=None, help="Path to whisper_large_v3_cuckoo.sph (auto-detected if in current/repo dir)")
    ap.add_argument("--audio", default=None, help="Input audio file path")
    ap.add_argument("--lang", default="auto", help="Language ('auto', 'en', 'ru', ...) or full name ('russian')")
    ap.add_argument("--task", default="transcribe", choices=["transcribe", "translate"])
    ap.add_argument("--no-pi0", action="store_true", help="Disable full Whisper Pi_0 active-window elision")
    ap.add_argument("--strict-fp32", action="store_true", help="Force 0-ULP FP32 conformance mode (disables Turbo FP16, swizzle, CPU FAST_Q8, Pi_0)")
    ap.add_argument("--cpu-fast-q8", action="store_true", help="Enable anchor-safe CPU FAST_Q8 quantization (default: on in turbo mode)")
    ap.add_argument("--cpu-strict-f32", action="store_true", help="Disable CPU FAST_Q8 quantization while keeping GPU turbo kernels")
    ap.add_argument("--unload-encoder", action="store_true", help="Unload encoder weights immediately after encode")
    ap.add_argument("--vad", choices=["off", "auto", "energy", "silero"], default="off", help="Voice activity detection filter (default: off)")
    ap.add_argument("--max-tokens", type=int, default=224, help="Max decoded tokens per 30s window (1..448)")
    ap.add_argument("--threads", "-t", type=int, default=0, help="CPU worker threads (0 = auto)")
    ap.add_argument("--lib-path", default=None, help="Optional explicit path to libsph_shared.{dylib,so,dll}")
    ap.add_argument("--asr-bin", default=None, help="Optional explicit path to cuckoo_asr binary")
    ap.add_argument("--out", default=None, help="Write plain-text transcript to file")
    ap.add_argument("--srt", default=None, help="Write SRT subtitles to file")
    ap.add_argument("--vtt", default=None, help="Write WebVTT subtitles to file")
    ap.add_argument("--json", default=None, help="Write full JSON output with segments and timings to file")
    args = ap.parse_args()

    if args.max_tokens < 1 or args.max_tokens > 448:
        ap.error("--max-tokens must be in 1..448")

    if args.self_test:
        info = run_sdk_self_test(lib_path=args.lib_path, asr_bin=args.asr_bin)
        print(
            f"[PASS] Whisper-Large-v3 Cuckoo Binary SDK self-test "
            f"(abi_constants={info['abi_constants_verified']}, backend={info['default_backend']}, "
            f"libsph_loaded={info['libsph_shared_loaded']}, cli={info['cuckoo_asr_path'] or 'not_installed'})",
            flush=True,
        )
        raise SystemExit(0)

    audio_in = args.audio or args.audio_pos
    if not audio_in:
        ap.error("Provide an audio file (e.g. `python3 run_whisper.py audio.wav` or `--audio audio.wav`)")

    compute_mode = "strict_fp32" if args.strict_fp32 else "turbo"
    eff_cpu_q8 = False if (args.strict_fp32 or args.cpu_strict_f32) else True
    with load_whisper(
        args.sph,
        backend=args.backend,
        threads=args.threads,
        lib_path=args.lib_path,
        asr_bin=args.asr_bin,
        unload_encoder=args.unload_encoder,
        cpu_fast_q8=eff_cpu_q8,
        compute=compute_mode,
    ) as model:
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
        f"[CUCKOO backend={res.get('backend', args.backend)} vad={res.get('vad_mode', args.vad)} "
        f"lang={res.get('language')} dur={res.get('duration_s')}s "
        f"enc={res.get('t_enc_ms')}ms dec={res.get('t_dec_ms')}ms] {res.get('text', '')}",
        flush=True,
    )
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(str(res.get("text", "")) + "\n", encoding="utf-8")
    if args.srt:
        srt_p = Path(args.srt)
        srt_p.parent.mkdir(parents=True, exist_ok=True)
        srt_p.write_text(format_srt(res.get("segments") or []), encoding="utf-8")
    if args.vtt:
        vtt_p = Path(args.vtt)
        vtt_p.parent.mkdir(parents=True, exist_ok=True)
        vtt_p.write_text(format_vtt(res.get("segments") or []), encoding="utf-8")
    if args.json:
        js_p = Path(args.json)
        js_p.parent.mkdir(parents=True, exist_ok=True)
        js_p.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
