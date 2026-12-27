#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Standalone weight-free unit & invariant test suite for Whisper-Large-v3 Cuckoo.
Runs with zero GPU and zero external weight downloads:
  python3 -m unittest discover -s tests -v
"""
from __future__ import annotations

import importlib.util
import os
import struct
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from converter.convert_whisper_large_v3_to_sph import (  # noqa: E402
    H64_NP,
    S63_LUT,
    SPH3_MAGIC,
    is_quantizable_2d_linear,
    quantize_i8_g64,
    quantize_u4_s63_g64,
    select_i8_promotion_set,
    sinusoids_np,
)
from python import cuckoo_engine as sdk  # noqa: E402
import run_whisper  # noqa: E402


def _write_pcm16_wav(path: Path, samples: np.ndarray, sr: int = 16000, channels: int = 1) -> None:
    pcm = np.clip(np.round(samples * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


class TestSphericalMathInvariants(unittest.TestCase):
    def test_s63_codebook_odd_symmetry_and_bounds(self) -> None:
        self.assertEqual(S63_LUT.shape, (16,))
        self.assertAlmostEqual(float(np.max(np.abs(S63_LUT[:8] + S63_LUT[15:7:-1]))), 0.0, places=7)
        self.assertTrue(bool(np.all(np.diff(S63_LUT) > 0.0)))
        self.assertAlmostEqual(float(S63_LUT[0]), -1.0, places=6)
        self.assertAlmostEqual(float(S63_LUT[-1]), 1.0, places=6)

    def test_hadamard_64_involution_and_planar32_orthogonality(self) -> None:
        h = H64_NP.astype(np.float64)
        self.assertEqual(h.shape, (64, 64))
        self.assertLess(float(np.max(np.abs(h - h.T))), 1e-6)
        self.assertLess(float(np.max(np.abs(h @ h - np.eye(64)))), 1e-6)
        perm = np.concatenate([np.arange(0, 64, 2), np.arange(1, 64, 2)])
        hp = h[:, perm]
        self.assertLess(float(np.max(np.abs(hp @ hp.T - np.eye(64)))), 1e-6)

        # Verify 6-stage Stockham/Pease butterfly + even/odd permutation matches H64 @ P
        rng = np.random.RandomState(42)
        x = rng.randn(20, 64).astype(np.float64)
        v = x.copy()
        for _ in range(6):
            p = v.reshape(20, 32, 2)
            v = np.concatenate([p[:, :, 0] + p[:, :, 1], p[:, :, 0] - p[:, :, 1]], axis=1)
        v *= 0.125
        p = v.reshape(20, 32, 2)
        v_perm = np.concatenate([p[:, :, 0], p[:, :, 1]], axis=1)
        self.assertLess(float(np.max(np.abs(v_perm - (x @ hp)))), 1e-6)

    def test_sinusoids_shape_and_finite(self) -> None:
        s = sinusoids_np(1500, 1280)
        self.assertEqual(s.shape, (1500, 1280))
        self.assertEqual(s.dtype, np.float16)
        self.assertTrue(bool(np.all(np.isfinite(s))))


class TestConverterAndQuantization(unittest.TestCase):
    def test_kl12_promotion_set_exact_count(self) -> None:
        prom = select_i8_promotion_set()
        self.assertEqual(len(prom), 88)  # 8 enc blocks * 6 + 4 dec blocks * 10
        self.assertNotIn("decoder.token_embedding.weight", prom)
        self.assertIn("encoder.blocks.0.attn.query.weight", prom)
        self.assertIn("decoder.blocks.31.mlp2.weight", prom)

    def test_quantizable_filter(self) -> None:
        self.assertTrue(is_quantizable_2d_linear("encoder.blocks.0.mlp1.weight", np.zeros((5120, 1280), dtype=np.float16)))
        self.assertFalse(is_quantizable_2d_linear("encoder.positional_embedding", np.zeros((1500, 1280), dtype=np.float16)))
        self.assertFalse(is_quantizable_2d_linear("encoder.conv1.weight", np.zeros((1280, 128, 3), dtype=np.float16)))
        self.assertFalse(is_quantizable_2d_linear("odd.weight", np.zeros((64, 100), dtype=np.float16)))

    def test_u4_and_i8_quantize_roundtrip(self) -> None:
        rng = np.random.RandomState(7)
        R, C = 32, 128
        w = (rng.randn(R, C) * 0.15).astype(np.float16)
        w_rot_ref = w.astype(np.float32).reshape(-1, 64) @ H64_NP

        wb4, sb4 = quantize_u4_s63_g64(w)
        self.assertEqual(len(wb4), R * (C // 2))
        self.assertEqual(len(sb4), R * (C // 64) * 2)
        packed = np.frombuffer(wb4, dtype=np.uint8).reshape(R, C // 2)
        sc4 = np.frombuffer(sb4, dtype=np.float16).astype(np.float32).reshape(R, C // 64, 1)
        idx = np.stack([packed & 0x0F, packed >> 4], axis=-1).reshape(R, C // 64, 64)
        w4_deq = (S63_LUT[idx] * sc4).reshape(R * (C // 64), 64)
        rel_err4 = float(np.linalg.norm(w4_deq - w_rot_ref) / np.linalg.norm(w_rot_ref))
        self.assertLess(rel_err4, 0.14)

        wb8, sb8 = quantize_i8_g64(w)
        self.assertEqual(len(wb8), R * C)
        self.assertEqual(len(sb8), R * (C // 64) * 2)
        q8 = np.frombuffer(wb8, dtype=np.int8).astype(np.float32).reshape(R, C // 64, 64)
        sc8 = np.frombuffer(sb8, dtype=np.float16).astype(np.float32).reshape(R, C // 64, 1)
        w8_deq = (q8 * (sc8 / 127.0)).reshape(R * (C // 64), 64)
        rel_err8 = float(np.linalg.norm(w8_deq - w_rot_ref) / np.linalg.norm(w_rot_ref))
        self.assertLess(rel_err8, 0.01)


class TestVariantBSDKAndPromptContract(unittest.TestCase):
    """Weight-free Variant-B Binary SDK, C11 ABI parity, prompt contract, and purity checks."""

    def test_frozen_c11_abi_headers_and_constants(self) -> None:
        req_headers = (
            "sph_format.h",
            "sph_gpu.h",
            "sph_moe_kv.h",
            "sph_reader.h",
            "sph_runtime.h",
            "sph_simd.h",
        )
        for name in req_headers:
            self.assertTrue((REPO / "include" / "sph" / name).is_file(), f"Missing frozen header: {name}")
        vals = sdk.verify_abi_constants_against_header(REPO / "include" / "sph" / "sph_format.h")
        expected_abi_count = len(sdk.SPH_STATUS_MAP) + sum(len(v) for v in getattr(sdk, "_ABI_EXTRA_CONSTANTS", {}).values())
        self.assertEqual(len(vals), expected_abi_count)
        self.assertEqual(vals["SPH_ERR_UNSUPPORTED_FEATURE"], 6)
        sdk._verify_abi_struct_sizes()

    def test_zero_kernel_sources_or_native_binaries_in_repo(self) -> None:
        banned_exts = {".cpp", ".cu", ".cuh", ".mm", ".metal", ".hpp", ".inl", ".dylib", ".so", ".dll"}
        found = [
            str(p.relative_to(REPO))
            for p in REPO.rglob("*")
            if p.is_file() and ".git" not in p.parts and p.suffix.lower() in banned_exts
        ]
        self.assertEqual(found, [], f"Unexpected kernel sources or binaries found: {found}")

    def test_language_normalization_and_prompt_builder(self) -> None:
        self.assertIsNone(run_whisper.normalize_language("auto"))
        self.assertIsNone(run_whisper.normalize_language(None))
        self.assertEqual(run_whisper.normalize_language("EN"), "en")
        self.assertEqual(run_whisper.normalize_language("russian"), "ru")
        self.assertEqual(run_whisper.normalize_language("mandarin"), "zh")
        with self.assertRaises(ValueError):
            run_whisper.normalize_language("klingon")

        self.assertEqual(run_whisper.build_whisper_prompt_ids("auto", "transcribe"), [50258])
        self.assertEqual(run_whisper.build_whisper_prompt_ids("en", "transcribe"), [50258, 50259, 50360, 50364])
        self.assertEqual(run_whisper.build_whisper_prompt_ids("russian", "translate"), [50258, 50263, 50359, 50364])
        self.assertEqual(run_whisper.build_whisper_prompt_ids("yue", "transcribe"), [50258, 50358, 50360, 50364])
        self.assertEqual(run_whisper.detect_language_from_tokens([50263, 42]), "ru")
        self.assertEqual(run_whisper.detect_language_from_tokens([12, 34], fallback="en"), "en")
        with self.assertRaises(ValueError):
            run_whisper.build_whisper_prompt_ids("en", "invalid_task")

    def test_sdk_discovery_via_env_and_missing_sdk_diagnostics(self) -> None:
        lib_name = "libsph_shared.dylib" if sys.platform == "darwin" else (
            "sph_shared.dll" if sys.platform == "win32" else "libsph_shared.so"
        )
        cli_name = "cuckoo_asr.exe" if sys.platform == "win32" else "cuckoo_asr"
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            (td_p / "lib").mkdir()
            (td_p / "bin").mkdir()
            fake_lib = td_p / "lib" / lib_name
            fake_cli = td_p / "bin" / cli_name
            fake_lib.write_bytes(b"")
            fake_cli.write_bytes(b"")
            old_dir = os.environ.get("CUCKOO_ENGINE_DIR")
            old_lib = os.environ.get("CUCKOO_LIB_PATH")
            old_cli = os.environ.get("CUCKOO_ASR_BIN")
            try:
                os.environ["CUCKOO_ENGINE_DIR"] = str(td_p)
                os.environ.pop("CUCKOO_LIB_PATH", None)
                os.environ.pop("CUCKOO_ASR_BIN", None)
                self.assertEqual(run_whisper.find_sdk_library(), str(fake_lib.resolve()))
                self.assertEqual(run_whisper.find_asr_cli(), str(fake_cli.resolve()))
            finally:
                for k, v in (("CUCKOO_ENGINE_DIR", old_dir), ("CUCKOO_LIB_PATH", old_lib), ("CUCKOO_ASR_BIN", old_cli)):
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

            # Missing explicit SDK path raises clear FileNotFoundError
            fake_sph = td_p / "dummy.sph"
            fake_sph.write_bytes(SPH3_MAGIC)
            with self.assertRaises(FileNotFoundError):
                run_whisper.CuckooWhisper(fake_sph, lib_path=td_p / "does_not_exist.so")

    def test_detect_best_backend_and_cli_self_test(self) -> None:
        self.assertIn(run_whisper.detect_best_backend(), ("metal", "cuda", "cpu"))
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        proc = subprocess.run(
            [sys.executable, "-O", str(REPO / "run_whisper.py"), "--self-test"],
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("[PASS] Whisper-Large-v3 Cuckoo Binary SDK self-test", proc.stdout)


class TestRunnerCLI(unittest.TestCase):
    def test_resolve_sph_path_env_and_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake = Path(td) / "model.sph"
            fake.write_bytes(b"x")
            self.assertEqual(run_whisper.resolve_sph_path(str(fake)), fake)
            old_env = os.environ.get("CUCKOO_WHISPER_SPH")
            try:
                os.environ["CUCKOO_WHISPER_SPH"] = str(fake)
                self.assertEqual(run_whisper.resolve_sph_path(None), fake)
            finally:
                if old_env is None:
                    os.environ.pop("CUCKOO_WHISPER_SPH", None)
                else:
                    os.environ["CUCKOO_WHISPER_SPH"] = old_env
            with self.assertRaises(FileNotFoundError):
                run_whisper.resolve_sph_path(str(Path(td) / "nope.sph"))

    def test_cli_help_and_bad_max_tokens(self) -> None:
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        p_ok = subprocess.run([sys.executable, str(REPO / "run_whisper.py"), "--help"], capture_output=True, text=True, env=env)
        self.assertEqual(p_ok.returncode, 0)
        p_bad = subprocess.run([sys.executable, str(REPO / "run_whisper.py"), "--max-tokens", "0"], capture_output=True, text=True, env=env)
        self.assertNotEqual(p_bad.returncode, 0)


class TestVadModule(unittest.TestCase):
    """Weight-free unit tests for engine/vad.py (silence, broadband noise, hum, speech harmonics, timestamps)."""

    def test_rejects_silence_white_noise_and_60hz_hum(self) -> None:
        from engine.vad import SR, detect_speech_segments

        rng = np.random.RandomState(123)
        zeros = np.zeros(SR * 5, dtype=np.float32)
        white = (rng.randn(SR * 5).astype(np.float32) * 0.04)
        w_fft = np.fft.rfft(rng.randn(SR * 5))
        f_hz = np.fft.rfftfreq(SR * 5, d=1.0 / SR)
        f_hz[0] = 1.0
        pink = np.fft.irfft(w_fft / np.sqrt(f_hz)).astype(np.float32)
        pink = (pink / (np.std(pink) + 1e-9) * 0.04).astype(np.float32)
        t = np.arange(SR * 5, dtype=np.float32) / SR
        hum = (0.15 * np.sin(2.0 * np.pi * 60.0 * t)).astype(np.float32)

        for wav in (zeros, white, pink, hum):
            segs, bk = detect_speech_segments(wav, mode="energy")
            self.assertEqual(bk, "energy")
            self.assertEqual(segs, [])

    def test_detects_speech_bands_and_preserves_global_timestamps(self) -> None:
        from engine.vad import SR, detect_speech_segments, format_srt, format_vtt, transcribe_with_vad

        # 8 seconds total: silence [0..2s], voiced speech-like harmonics [2..4s], silence [4..6s], burst [6..7.2s]
        t = np.arange(SR * 8, dtype=np.float32) / SR
        wav = np.zeros_like(t)
        voice = (0.20 * np.sin(2.0 * np.pi * 440.0 * t) + 0.14 * np.sin(2.0 * np.pi * 880.0 * t) + 0.08 * np.sin(2.0 * np.pi * 1320.0 * t)).astype(np.float32)
        wav[2 * SR : 4 * SR] = voice[2 * SR : 4 * SR]
        wav[6 * SR : int(7.2 * SR)] = voice[6 * SR : int(7.2 * SR)]

        segs, bk = detect_speech_segments(wav, mode="energy")
        self.assertEqual(bk, "energy")
        self.assertEqual(len(segs), 2)
        self.assertLess(abs(segs[0][0] / SR - 2.0), 0.35)
        self.assertLess(abs(segs[1][0] / SR - 6.0), 0.35)

        class _FakeWhisper:
            def __init__(self) -> None:
                self.calls = 0

            def transcribe(self, chunk: np.ndarray, language: str = "auto", task: str = "transcribe", pi0: bool = True, max_tok: int = 224) -> dict:
                self.calls += 1
                dur = len(chunk) / float(SR)
                return {
                    "text": f"chunk {self.calls}",
                    "language": "en" if language == "auto" else language,
                    "duration_s": round(dur, 3),
                    "segments": [{"start": 0.0, "end": round(dur, 3), "text": f"chunk {self.calls}"}],
                    "t_enc_ms": 1.0,
                    "t_dec_ms": 2.0,
                }

        fake = _FakeWhisper()
        res = transcribe_with_vad(fake, wav, vad_mode="energy", language="auto")
        self.assertEqual(fake.calls, 2)
        self.assertEqual(res["text"], "chunk 1 chunk 2")
        self.assertEqual(res["vad_speech_segments"], 2)
        self.assertGreater(res["segments"][1]["start"], 5.5)
        self.assertIn("00:00:0", format_srt(res["segments"]))
        self.assertTrue(format_vtt(res["segments"]).startswith("WEBVTT"))

        # Pure silence skips model inference completely
        fake_sil = _FakeWhisper()
        sil_res = transcribe_with_vad(fake_sil, np.zeros(SR * 3, dtype=np.float32), vad_mode="energy")
        self.assertEqual(fake_sil.calls, 0)
        self.assertEqual(sil_res["text"], "")

        # Verify sequential SRT numbering when intermediate segment is empty/whitespace
        srt_seq = format_srt([
            {"start": 0.0, "end": 1.0, "text": "First"},
            {"start": 1.0, "end": 2.0, "text": "   "},
            {"start": 2.0, "end": 3.0, "text": "Second"},
        ])
        self.assertEqual(
            srt_seq,
            "1\n00:00:00,000 --> 00:00:01,000\nFirst\n\n"
            "2\n00:00:02,000 --> 00:00:03,000\nSecond\n",
        )

    def test_multiformat_riff_wav_and_dos_guards(self) -> None:
        from engine.vad import SR, decode_audio_16k

        t48 = np.arange(4800, dtype=np.float32) / 48000.0
        sig48 = (0.35 * np.sin(2.0 * np.pi * 440.0 * t48)).astype(np.float32)

        with tempfile.TemporaryDirectory() as td:
            # 1) 8-bit unsigned PCM mono 16 kHz
            p8 = Path(td) / "u8.wav"
            u8 = np.clip(np.round(sig48[:1600] * 127.0 + 128.0), 0, 255).astype(np.uint8).tobytes()
            fmt8 = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 1, 16000, 16000, 1, 8)
            dat8 = struct.pack("<4sI", b"data", len(u8)) + u8
            p8.write_bytes(struct.pack("<4sI4s", b"RIFF", 4 + len(fmt8) + len(dat8), b"WAVE") + fmt8 + dat8)
            self.assertEqual(decode_audio_16k(p8).shape, (1600,))

            # 2) 24-bit signed PCM stereo 48 kHz -> resampled to 16 kHz mono (1600 samples)
            p24 = Path(td) / "s24_48k_st.wav"
            st48 = np.stack([sig48, -0.5 * sig48], axis=1).reshape(-1)
            i24 = np.clip(np.round(st48 * 8388607.0), -8388608, 8388607).astype(np.int32)
            u24 = (i24 & 0xFFFFFF).astype("<u4").view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
            fmt24 = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 2, 48000, 48000 * 6, 6, 24)
            dat24 = struct.pack("<4sI", b"data", len(u24)) + u24
            p24.write_bytes(struct.pack("<4sI4s", b"RIFF", 4 + len(fmt24) + len(dat24), b"WAVE") + fmt24 + dat24)
            dec24 = decode_audio_16k(p24)
            self.assertEqual(dec24.shape, (1600,))

            # 3) WAVE_FORMAT_EXTENSIBLE (0xFFFE) 32-bit IEEE float with `data` chunk BEFORE `fmt ` and peak > 1.0 + NaN/Inf
            pf32 = Path(td) / "ext_f32_data_first.wav"
            f32_arr = np.array([1.75, -1.75, float("nan"), float("inf"), -float("inf"), 0.25], dtype="<f4")
            raw_f32 = f32_arr.tobytes()
            dat_f = struct.pack("<4sI", b"data", len(raw_f32)) + raw_f32
            ext_body = struct.pack("<HHIIHHHHIH14s", 0xFFFE, 1, 16000, 64000, 4, 32, 22, 32, 4, 3, b"\x00" * 14)
            fmt_f = struct.pack("<4sI", b"fmt ", len(ext_body)) + ext_body
            pf32.write_bytes(struct.pack("<4sI4s", b"RIFF", 4 + len(dat_f) + len(fmt_f), b"WAVE") + dat_f + fmt_f)
            dec_f = decode_audio_16k(pf32)
            self.assertEqual(dec_f.shape, (6,))
            self.assertTrue(bool(np.all(np.isfinite(dec_f))))
            self.assertAlmostEqual(float(dec_f[0]), 1.75, places=5)
            self.assertAlmostEqual(float(dec_f[2]), 0.0, places=5)
            self.assertAlmostEqual(float(dec_f[3]), 0.0, places=5)

            # 4) Malicious 1 Hz sample-rate WAV (upsample OOM DoS attempt) must raise ValueError immediately
            p_1hz = Path(td) / "dos_1hz.wav"
            raw_1hz = b"\x00\x00" * 100
            fmt_1hz = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 1, 1, 2, 2, 16)
            dat_1hz = struct.pack("<4sI", b"data", len(raw_1hz)) + raw_1hz
            p_1hz.write_bytes(struct.pack("<4sI4s", b"RIFF", 4 + len(fmt_1hz) + len(dat_1hz), b"WAVE") + fmt_1hz + dat_1hz)
            with self.assertRaises(ValueError):
                decode_audio_16k(p_1hz)


class TestOpenAICompatServer(unittest.TestCase):
    """Weight-free end-to-end HTTP tests for server_whisper.py (/health, /v1/models, /v1/audio/*)."""

    def test_endpoints_formats_vad_and_auth(self) -> None:
        import json
        import threading
        import urllib.error
        import urllib.request
        from server_whisper import WhisperHTTPServer

        class _MockModel:
            def transcribe(self, audio, language="auto", task="transcribe", pi0=True, max_tok=224):
                txt = "translated text" if task == "translate" else "hello cuckoo"
                return {
                    "text": txt,
                    "language": "en" if language == "auto" else language,
                    "duration_s": 1.0,
                    "segments": [{"start": 0.0, "end": 1.0, "text": txt}],
                }

        srv = WhisperHTTPServer(
            ("127.0.0.1", 0),
            model=_MockModel(),
            backend_name="mock",
            default_vad="off",
            api_key="secret123",
            max_upload_bytes=1024 * 1024,
        )
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()

        def _make_multipart(fields: dict[str, str], filename: str, data: bytes) -> tuple[str, bytes]:
            bnd = "----CuckooBoundary777"
            chunks: list[bytes] = []
            for k, v in fields.items():
                chunks.append(f"--{bnd}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8"))
            chunks.append(
                f"--{bnd}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n"
                f"Content-Type: audio/wav\r\n\r\n".encode("utf-8") + data + b"\r\n"
            )
            chunks.append(f"--{bnd}--\r\n".encode("utf-8"))
            return f"multipart/form-data; boundary={bnd}", b"".join(chunks)

        try:
            # 1. /health works without auth
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
                h = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(h["status"], "ok")
                self.assertEqual(h["model"], "whisper-large-v3-cuckoo")

            # 2. /v1/models rejects missing key, accepts Bearer key
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5)
            self.assertEqual(ctx.exception.code, 401)
            ctx.exception.close()

            req_m = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/models",
                headers={"Authorization": "Bearer secret123"},
            )
            with urllib.request.urlopen(req_m, timeout=5) as resp:
                m = json.loads(resp.read().decode("utf-8"))
                ids = [x["id"] for x in m["data"]]
                self.assertIn("whisper-large-v3-cuckoo", ids)
                self.assertIn("whisper-1", ids)

            # Build real 1s silent 16k WAV in temp file
            with tempfile.TemporaryDirectory() as td:
                wp = Path(td) / "clip.wav"
                _write_pcm16_wav(wp, np.zeros(16000, dtype=np.float32), sr=16000)
                wav_bytes = wp.read_bytes()

            # 3. POST /v1/audio/transcriptions (json, verbose_json, srt, vad=energy)
            for fmt, extra, check in [
                ("json", {}, lambda b: self.assertEqual(json.loads(b)["text"], "hello cuckoo")),
                ("text", {}, lambda b: self.assertEqual(b.decode("utf-8").strip(), "hello cuckoo")),
                ("srt", {}, lambda b: self.assertIn("00:00:00,000 --> 00:00:01,000", b.decode("utf-8"))),
                ("vtt", {}, lambda b: self.assertTrue(b.decode("utf-8").startswith("WEBVTT"))),
                ("verbose_json", {"language": "en"}, lambda b: self.assertEqual(json.loads(b)["segments"][0]["text"], "hello cuckoo")),
                ("json", {"vad": "energy"}, lambda b: self.assertEqual(json.loads(b)["text"], "")),
            ]:
                ct, payload = _make_multipart({"model": "whisper-1", "response_format": fmt, **extra}, "clip.wav", wav_bytes)
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/audio/transcriptions",
                    data=payload,
                    headers={"Authorization": "Bearer secret123", "Content-Type": ct},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    check(resp.read())

            # 4. POST /v1/audio/translations
            ct, payload = _make_multipart({"model": "whisper-large-v3-cuckoo"}, "clip.wav", wav_bytes)
            req_tr = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/audio/translations",
                data=payload,
                headers={"Authorization": "Bearer secret123", "Content-Type": ct},
                method="POST",
            )
            with urllib.request.urlopen(req_tr, timeout=5) as resp:
                self.assertEqual(json.loads(resp.read())["text"], "translated text")

            # 5. Oversized POST (>1 MB) cleanly returns 413 JSON without TCP RST (ECONNRESET)
            req_big = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/audio/transcriptions",
                data=b"x" * (1024 * 1024 + 65536),
                headers={"Authorization": "Bearer secret123", "Content-Type": "multipart/form-data; boundary=x"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx413:
                urllib.request.urlopen(req_big, timeout=5)
            self.assertEqual(ctx413.exception.code, 413)
            ctx413.exception.close()
            # 6. Malicious 1 Hz WAV and invalid language must return HTTP 400 Bad Request (not 500)
            raw_1hz = b"\x00\x00" * 32
            fmt_1hz = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 1, 1, 2, 2, 16)
            dat_1hz = struct.pack("<4sI", b"data", len(raw_1hz)) + raw_1hz
            wav_1hz = struct.pack("<4sI4s", b"RIFF", 4 + len(fmt_1hz) + len(dat_1hz), b"WAVE") + fmt_1hz + dat_1hz

            for bad_fields, bad_wav in [
                ({"model": "whisper-1"}, wav_1hz),
                ({"model": "whisper-1", "language": "klingon"}, wav_bytes),
            ]:
                ct_b, payload_b = _make_multipart(bad_fields, "bad.wav", bad_wav)
                req_b = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/audio/transcriptions",
                    data=payload_b,
                    headers={"Authorization": "Bearer secret123", "Content-Type": ct_b},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx400:
                    urllib.request.urlopen(req_b, timeout=5)
                self.assertEqual(ctx400.exception.code, 400)
                ctx400.exception.close()
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
