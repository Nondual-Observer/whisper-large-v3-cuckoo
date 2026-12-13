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
import run_whisper  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_MLX = importlib.util.find_spec("mlx") is not None
HAS_TIKTOKEN = importlib.util.find_spec("tiktoken") is not None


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


@unittest.skipUnless(HAS_TORCH and HAS_TIKTOKEN, "torch or tiktoken not installed")
class TestCudaEngineUnit(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from engine.cuda_triton import cuckoo_whisper_cuda as cwc
        cls.cwc = cwc

    def test_language_normalization(self) -> None:
        self.assertIsNone(self.cwc.normalize_language("auto"))
        self.assertIsNone(self.cwc.normalize_language(None))
        self.assertEqual(self.cwc.normalize_language("EN"), "en")
        self.assertEqual(self.cwc.normalize_language("russian"), "ru")
        self.assertEqual(self.cwc.normalize_language("mandarin"), "zh")
        with self.assertRaises(ValueError):
            self.cwc.normalize_language("klingon")

    def test_srt_formatting(self) -> None:
        self.assertEqual(self.cwc.format_srt_ts(0.0), "00:00:00,000")
        self.assertEqual(self.cwc.format_srt_ts(3661.25), "01:01:01,250")
        srt = self.cwc.format_srt([
            {"start": 0.0, "end": 2.5, "text": "Hello world"},
            {"start": 2.5, "end": 4.0, "text": "   "},
            {"start": 4.0, "end": 6.1, "text": "Second line"},
        ])
        self.assertEqual(
            srt,
            "1\n00:00:00,000 --> 00:00:02,500\nHello world\n\n"
            "2\n00:00:04,000 --> 00:00:06,100\nSecond line\n",
        )

    def test_smart_chunking_valley_and_continuity(self) -> None:
        sr = 16000
        short = np.zeros(sr * 10, dtype=np.float32)
        self.assertEqual(self.cwc.split_audio_30s(short), [(0, len(short))])

        wav = np.full(sr * 65, 0.4, dtype=np.float32)
        wav[sr * 24 : sr * 26] = 0.0
        # Default fixed 30s slicing (no energy-valley guessing)
        fixed_spans = self.cwc.split_audio_30s(wav, experimental_silence_split=False)
        self.assertEqual(fixed_spans, [(0, sr * 30), (sr * 30, sr * 60), (sr * 60, len(wav))])

        # Optional experimental silence-valley split
        spans = self.cwc.split_audio_30s(wav, experimental_silence_split=True)
        self.assertGreaterEqual(len(spans), 2)
        self.assertEqual(spans[0][0], 0)
        self.assertEqual(spans[-1][1], len(wav))
        self.assertGreaterEqual(spans[0][1], sr * 24)
        self.assertLessEqual(spans[0][1], sr * 26)
        for i in range(1, len(spans)):
            self.assertEqual(spans[i][0], spans[i - 1][1])
            self.assertLessEqual(spans[i][1] - spans[i][0], sr * 30)

    def test_wav_loader_and_short_audio(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_mono = Path(td) / "mono.wav"
            sig = (np.sin(np.linspace(0, 20, 8000)) * 0.5).astype(np.float32)
            _write_pcm16_wav(p_mono, sig, sr=16000, channels=1)
            loaded = self.cwc.load_audio_mono_16k_np(p_mono)
            self.assertEqual(loaded.shape, (8000,))
            self.assertLess(float(np.max(np.abs(loaded - sig))), 1e-3)

            p_stereo = Path(td) / "stereo.wav"
            st = np.stack([sig, sig], axis=1).reshape(-1)
            _write_pcm16_wav(p_stereo, st, sr=16000, channels=2)
            loaded_st = self.cwc.load_audio_mono_16k_np(p_stereo)
            self.assertEqual(loaded_st.shape, (8000,))

            with self.assertRaises(FileNotFoundError):
                self.cwc.load_audio_mono_16k_np(Path(td) / "missing.wav")

    def test_corrupt_sph_rejected_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad.sph"
            bad.write_bytes(b"NOTSPH30" + struct.pack("<II", 3, 2) + b"{}")
            with self.assertRaises(ValueError):
                self.cwc.CuckooWhisperTorch(bad, device="cpu")

            trunc = Path(td) / "trunc.sph"
            trunc.write_bytes(SPH3_MAGIC[:4])
            with self.assertRaises(ValueError):
                self.cwc.CuckooWhisperTorch(trunc, device="cpu")

    def test_cpu_kernel_parity_self_test(self) -> None:
        res = self.cwc.run_synthetic_kernel_self_test(device="cpu")
        self.assertEqual(res["device"], "cpu")
        self.assertLess(res["k1280_r1280_m1"]["u4_diff"], 1e-2)
        self.assertLess(res["k1280_r3840_m1"]["u4_diff"], 1e-2)
        self.assertLess(res["k5120_r1280_m1"]["u4_diff"], 1e-2)
        self.assertLess(res["k5120_r64_m37"]["i8_diff"], 1e-2)

    def test_pi0_compressed_sdpa_exact_parity(self) -> None:
        import torch
        import torch.nn.functional as F

        rng = np.random.RandomState(2026)
        H, HD = 4, 64
        mult = [1, 1, 1, 1, 1, 1, 5, 7, 9, 8]  # sum = 35
        q = torch.from_numpy((rng.randn(1, H, 1, HD) * 0.2).astype(np.float32))
        kc = torch.from_numpy((rng.randn(1, H, len(mult), HD) * 0.2).astype(np.float32))
        vc = torch.from_numpy((rng.randn(1, H, len(mult), HD) * 0.2).astype(np.float32))
        log_m = torch.log(torch.tensor(mult, dtype=torch.float32)).view(1, 1, 1, len(mult))

        # Expand compressed keys/values by exact multiplicity
        idx_exp = torch.tensor([i for i, m in enumerate(mult) for _ in range(m)], dtype=torch.long)
        ke = kc[:, :, idx_exp, :]
        ve = vc[:, :, idx_exp, :]

        scale = HD ** -0.5
        out_comp = F.scaled_dot_product_attention(q, kc, vc, attn_mask=log_m, scale=scale)
        out_exp = F.scaled_dot_product_attention(q, ke, ve, scale=scale)
        self.assertLess(float((out_comp - out_exp).abs().max().item()), 1e-5)

        # Verify padded cap with -inf mask preserves exact result
        cap = 16
        k_pad = torch.zeros((1, H, cap, HD), dtype=torch.float32)
        v_pad = torch.zeros((1, H, cap, HD), dtype=torch.float32)
        cbias = torch.full((1, 1, 1, cap), float("-inf"), dtype=torch.float32)
        k_pad[:, :, : len(mult), :] = kc
        v_pad[:, :, : len(mult), :] = vc
        cbias[:, :, :, : len(mult)] = log_m
        out_pad = F.scaled_dot_product_attention(q, k_pad, v_pad, attn_mask=cbias, scale=scale)
        self.assertLess(float((out_pad - out_exp).abs().max().item()), 1e-5)


@unittest.skipUnless(HAS_MLX and HAS_TIKTOKEN, "mlx or tiktoken not installed")
class TestMlxEngineUnit(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from engine.metal_mlx import cuckoo_whisper_mlx as cwm
        cls.cwm = cwm

    def test_corrupt_sph_rejected_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad.sph"
            bad.write_bytes(b"NOTSPH30" + struct.pack("<II", 3, 2) + b"{}")
            with self.assertRaises(ValueError):
                self.cwm.CuckooWhisperMLX(bad)

            trunc = Path(td) / "trunc.sph"
            trunc.write_bytes(SPH3_MAGIC[:4])
            with self.assertRaises(ValueError):
                self.cwm.CuckooWhisperMLX(trunc)

    def test_srt_formatting(self) -> None:
        srt = self.cwm.format_srt([
            {"start": 0.0, "end": 2.5, "text": "Hello world"},
            {"start": 2.5, "end": 4.0, "text": "   "},
            {"start": 4.0, "end": 6.1, "text": "Second line"},
        ])
        self.assertEqual(
            srt,
            "1\n00:00:00,000 --> 00:00:02,500\nHello world\n\n"
            "2\n00:00:04,000 --> 00:00:06,100\nSecond line\n",
        )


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


class TestCudaCppWrapperUnit(unittest.TestCase):
    """Pure-Python / shared-lib unit tests for engine/cuda_cpp/cuckoo_whisper_cuda_cpp.py (no torch required)."""

    @classmethod
    def setUpClass(cls) -> None:
        from engine.cuda_cpp import cuckoo_whisper_cuda_cpp as cwcpp
        cls.cwcpp = cwcpp

    def test_parse_cuda_device_id(self) -> None:
        self.assertEqual(self.cwcpp.parse_cuda_device_id(None), 0)
        self.assertEqual(self.cwcpp.parse_cuda_device_id("auto"), 0)
        self.assertEqual(self.cwcpp.parse_cuda_device_id("cuda"), 0)
        self.assertEqual(self.cwcpp.parse_cuda_device_id("cuda:1"), 1)
        self.assertEqual(self.cwcpp.parse_cuda_device_id(2), 2)
        self.assertEqual(self.cwcpp.parse_cuda_device_id("3"), 3)
        for bad in (-1, 64, "cuda:99", "abc", True):
            with self.assertRaises(ValueError):
                self.cwcpp.parse_cuda_device_id(bad)

    def test_format_srt_and_native_wav_detection(self) -> None:
        srt = self.cwcpp.format_srt([
            {"start": 0.0, "end": 1.25, "text": " Hello world "},
            {"start": 1.25, "end": 2.0, "text": "   "},
            {"start": 2.5, "end": 65.5, "text": "Second line"},
        ])
        self.assertEqual(
            srt,
            "1\n00:00:00,000 --> 00:00:01,250\nHello world\n\n"
            "2\n00:00:02,500 --> 00:01:05,500\nSecond line\n",
        )
        with tempfile.TemporaryDirectory() as td:
            p_ok = Path(td) / "ok.wav"
            with wave.open(str(p_ok), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"\x00\x00" * 160)
            self.assertTrue(self.cwcpp._is_native_16k_mono_wav(p_ok))

            p_44k = Path(td) / "bad_sr.wav"
            with wave.open(str(p_44k), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(44100)
                wf.writeframes(b"\x00\x00" * 160)
            self.assertFalse(self.cwcpp._is_native_16k_mono_wav(p_44k))
            self.assertFalse(self.cwcpp._is_native_16k_mono_wav(Path(td) / "clip.mp3"))

    def test_cuda_cpp_shared_lib_self_test_when_built(self) -> None:
        lib_cands = [
            REPO / "build" / "libcuckoo_whisper_cuda.so",
            REPO / "build" / "libcuckoo_whisper_cuda.dylib",
        ]
        if not any(p.exists() for p in lib_cands):
            self.skipTest("libcuckoo_whisper_cuda not built in local build/")
        msg = self.cwcpp.run_cuda_cpp_self_test("cuda:0")
        self.assertIn("[PASS] CUDA C++17 27/27 kernels", msg)
        self.assertIn("CAUSAL=OK", msg)
        self.assertIn("GRAPH=OK", msg)

    def test_cpp17_cpu_cmake_build_and_utf8_self_test(self) -> None:
        import shutil
        if shutil.which("cmake") is None:
            self.skipTest("cmake not installed")
        with tempfile.TemporaryDirectory() as td:
            subprocess.run(
                ["cmake", "-S", str(REPO), "-B", td, "-DCMAKE_BUILD_TYPE=Release", "-DCUCKOO_ENABLE_CUDA=OFF"],
                capture_output=True, text=True, check=True,
            )
            subprocess.run(["cmake", "--build", td, "--parallel"], capture_output=True, text=True, check=True)
            bin_cands = [Path(td) / "cuckoo_whisper", Path(td) / "Release" / "cuckoo_whisper.exe", Path(td) / "cuckoo_whisper.exe"]
            cpu_bin = next((p for p in bin_cands if p.exists()), None)
            self.assertIsNotNone(cpu_bin)
            proc = subprocess.run([str(cpu_bin), "--self-test"], capture_output=True, text=True, check=True)
            self.assertIn("[PASS] Whisper CPU SIMD", proc.stdout)
            self.assertIn("UTF8_OK", proc.stdout)

            # Security & boundary checks on compiled C++17 CPU binary
            zero_wav = Path(td) / "zero.wav"
            _write_pcm16_wav(zero_wav, np.zeros(0, dtype=np.float32), sr=16000)

            # 1) Directory passed as --sph must fail cleanly
            p_dir = subprocess.run([str(cpu_bin), "--sph", td, "--wav", str(zero_wav)], capture_output=True, text=True)
            self.assertNotEqual(p_dir.returncode, 0)

            # 2) Out-of-bounds --threads / --max-tokens / bad --lang must fail cleanly
            for bad_args in (
                ["--sph", str(zero_wav), "--wav", str(zero_wav), "--threads", "999"],
                ["--sph", str(zero_wav), "--wav", str(zero_wav), "--max-tokens", "0"],
                ["--sph", str(zero_wav), "--wav", str(zero_wav), "--max-tokens", "999"],
                ["--sph", str(zero_wav), "--wav", str(zero_wav), "--lang", "klingon"],
            ):
                p_bad = subprocess.run([str(cpu_bin), *bad_args], capture_output=True, text=True)
                self.assertNotEqual(p_bad.returncode, 0)

            # 3) Deeply nested JSON (>64 levels) in SPH3 header must fail without stack overflow
            deep_json = ("{" * 100 + "\"a\":1" + "}" * 100).encode("utf-8")
            deep_sph = Path(td) / "deep.sph"
            deep_sph.write_bytes(SPH3_MAGIC + struct.pack("<II", 3, len(deep_json)) + deep_json)
            p_deep = subprocess.run([str(cpu_bin), "--sph", str(deep_sph), "--wav", str(zero_wav)], capture_output=True, text=True)
            self.assertNotEqual(p_deep.returncode, 0)

            # 4) Out-of-bounds architecture (n_audio_layer=999) must fail cleanly
            import json as _json

            bad_arch_hdr = _json.dumps({
                "arch": {
                    "n_audio_layer": 999, "n_text_layer": 32, "n_audio_state": 1280, "n_text_state": 1280,
                    "n_audio_head": 20, "n_text_head": 20, "n_audio_ctx": 1500, "n_text_ctx": 448,
                    "n_vocab": 51866, "n_mels": 128, "num_languages": 100,
                },
                "lut16": S63_LUT.tolist(),
                "toc": [],
            }).encode("utf-8")
            bad_arch_sph = Path(td) / "bad_arch.sph"
            bad_arch_sph.write_bytes(SPH3_MAGIC + struct.pack("<II", 3, len(bad_arch_hdr)) + bad_arch_hdr)
            p_arch = subprocess.run([str(cpu_bin), "--sph", str(bad_arch_sph), "--wav", str(zero_wav)], capture_output=True, text=True)
            self.assertNotEqual(p_arch.returncode, 0)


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
