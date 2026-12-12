#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
converter/convert_whisper_large_v3_to_sph.py
================================================================================
Clean converter: packs FP16 `openai/whisper-large-v3` (1.54B) into ONE
autonomous cross-platform SPH3V30 v3 file (`whisper_large_v3_cuckoo.sph`).

Default canonical GPU release (`--tier kl12`, 923.09 MiB, 3.19x vs FP16):
  - FWHT-64 orthonormal rotation along input axis (`fwht_axis=1`, `sg=64`)
  - S63_FP16 symmetric 4-bit Gaussian LUT16 (`sph3_u4_fp16`) on 425/513 matrices
    (82.8%, including `decoder.token_embedding.weight`)
  - End-to-end 3-clip calibration logit-KL top-12 block protection (`sph3_i8_fp16`,
    `g=64`) on 88 matrices: `enc.{0,22,25,26,28,29,30,31}` + `dec.{26,27,30,31}`
  - Bundled FP32 norms/biases, FP16 stems/positions, alignment_heads,
    pi0_tail_importance, mel_filters_128, and multilingual.tiktoken
================================================================================
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np

SPH3_MAGIC = b"SPH3V30\0"
S63_POS = np.array([0.04814, 0.14543, 0.24589, 0.35224, 0.46844, 0.60124, 0.76462, 1.00000], dtype=np.float32)
S63_LUT = np.concatenate([-S63_POS[::-1], S63_POS]).astype(np.float32)
S63_THRESH = (S63_LUT[:-1] + S63_LUT[1:]) * 0.5

KL12_ENC_BLOCKS = (0, 22, 25, 26, 28, 29, 30, 31)
KL12_DEC_BLOCKS = (26, 27, 30, 31)


def make_h64_np() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    for _ in range(6):
        h = np.block([[h, h], [h, -h]]) / math.sqrt(2.0)
    return np.ascontiguousarray(h, dtype=np.float32)


H64_NP = make_h64_np()


def sinusoids_np(length: int, channels: int, max_timescale: float = 10000.0) -> np.ndarray:
    log_inc = math.log(max_timescale) / (channels // 2 - 1)
    inv_t = np.exp(-log_inc * np.arange(channels // 2, dtype=np.float64))
    scaled = np.arange(length, dtype=np.float64)[:, None] * inv_t[None, :]
    return np.concatenate([np.sin(scaled), np.cos(scaled)], axis=1).astype(np.float16)


def quantize_u4_s63_g64(w_f16: np.ndarray) -> tuple[bytes, bytes]:
    R, C = w_f16.shape
    w_rot = w_f16.astype(np.float32).reshape(-1, 64) @ H64_NP
    amax = np.maximum(np.max(np.abs(w_rot), axis=1, keepdims=True), 1e-8)
    sc_f16 = amax.astype(np.float16)
    sc_f32 = sc_f16.astype(np.float32)
    xn = np.clip(w_rot / np.maximum(sc_f32, 1e-8), -1.0, 1.0)
    idx = np.searchsorted(S63_THRESH, xn).astype(np.uint8).reshape(R, C // 2, 2)
    packed = (idx[:, :, 0] | (idx[:, :, 1] << 4)).astype(np.uint8)
    return np.ascontiguousarray(packed).tobytes(), np.ascontiguousarray(sc_f16.reshape(R, C // 64)).tobytes()


def quantize_i8_g64(w_f16: np.ndarray) -> tuple[bytes, bytes]:
    R, C = w_f16.shape
    w_rot = w_f16.astype(np.float32).reshape(-1, 64) @ H64_NP
    amax = np.maximum(np.max(np.abs(w_rot), axis=1, keepdims=True), 1e-8)
    sc_f16 = amax.astype(np.float16)
    step = np.maximum(sc_f16.astype(np.float32), 1e-8) / 127.0
    q = np.clip(np.rint(w_rot / step), -127, 127).astype(np.int8)
    return np.ascontiguousarray(q.reshape(R, C)).tobytes(), np.ascontiguousarray(sc_f16.reshape(R, C // 64)).tobytes()


def select_i8_promotion_set() -> set[str]:
    """Return the 12 KL-protected encoder/decoder blocks (88 linear matrices) kept in INT8."""
    prom: set[str] = set()
    for li in KL12_ENC_BLOCKS:
        for sub in ["attn.query", "attn.key", "attn.value", "attn.out", "mlp1", "mlp2"]:
            prom.add(f"encoder.blocks.{li}.{sub}.weight")
    for li in KL12_DEC_BLOCKS:
        for sub in [
            "attn.query", "attn.key", "attn.value", "attn.out",
            "cross_attn.query", "cross_attn.key", "cross_attn.value", "cross_attn.out",
            "mlp1", "mlp2",
        ]:
            prom.add(f"decoder.blocks.{li}.{sub}.weight")
    return prom


def is_quantizable_2d_linear(name: str, arr: np.ndarray) -> bool:
    if arr.ndim != 2 or name in ("decoder.positional_embedding", "encoder.positional_embedding", "alignment_heads"):
        return False
    return (arr.shape[1] % 64) == 0


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert whisper-large-v3 FP16 snapshot into self-contained SPH3V30 .sph")
    ap.add_argument("--hf-dir", required=True, help="Local directory containing config.json + weights.npz")
    ap.add_argument("--assets-dir", required=True, help="Directory containing mel_filters.npz & multilingual.tiktoken")
    ap.add_argument("--pi0-json", default=None, help="Optional JSON with calibrated pi0_tail_importance[1500]")
    ap.add_argument("--out", default="whisper_large_v3_cuckoo.sph")
    args = ap.parse_args()

    t0 = time.perf_counter()
    hf_dir = Path(args.hf_dir)
    assets_dir = Path(args.assets_dir)
    cfg = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
    z = np.load(str(hf_dir / "weights.npz"), mmap_mode="r")
    mel_128 = np.load(str(assets_dir / "mel_filters.npz"))["mel_128"].astype(np.float32)
    tiktoken_bytes = (assets_dir / "multilingual.tiktoken").read_bytes()

    pi0_imp = np.ones(int(cfg["n_audio_ctx"]), dtype=np.float32)
    if args.pi0_json:
        pj = json.loads(Path(args.pi0_json).read_text(encoding="utf-8"))
        pi0_imp = np.array(pj["pi0_tail_importance"], dtype=np.float32)

    prom_set = select_i8_promotion_set()

    toc: list[dict[str, Any]] = []
    chunks: list[bytes] = []
    cur_off = 0

    def append_bytes(b: bytes) -> tuple[int, int]:
        nonlocal cur_off
        pad = (-cur_off) & 63
        if pad:
            chunks.append(b"\x00" * pad)
            cur_off += pad
        off = cur_off
        chunks.append(b)
        cur_off += len(b)
        return off, len(b)

    def add_raw(name: str, arr: np.ndarray, fmt: str) -> None:
        off, nb = append_bytes(np.ascontiguousarray(arr).tobytes())
        toc.append({"name": name, "fmt": fmt, "shape": list(arr.shape), "dtype": str(arr.dtype), "offset": off, "nbytes": nb})

    n_u4 = n_i8 = n_raw = 0
    for name in sorted(z.files):
        arr = np.array(z[name])
        if is_quantizable_2d_linear(name, arr):
            R, C = arr.shape
            if name in prom_set:
                wb, sb = quantize_i8_g64(arr)
                fmt, bits = "sph3_i8_fp16", 8
                n_i8 += 1
            else:
                wb, sb = quantize_u4_s63_g64(arr)
                fmt, bits = "sph3_u4_fp16", 4
                n_u4 += 1
            ow, lw = append_bytes(wb)
            os_, ls = append_bytes(sb)
            toc.append({
                "name": name, "fmt": fmt, "bits": bits, "stored_shape": [int(R), int(C)],
                "q_axis": 1, "fwht_axis": 1, "scale_group": 64,
                "off_w": ow, "len_w": lw, "off_sc": os_, "len_sc": ls,
            })
        elif name in ("encoder.conv1.weight", "encoder.conv2.weight", "decoder.positional_embedding"):
            add_raw(name, arr.astype(np.float16), "raw_fp16")
            n_raw += 1
        elif name == "alignment_heads":
            add_raw(name, arr.astype(np.int32), "raw_i32")
            n_raw += 1
        else:
            add_raw(name, arr.astype(np.float32), "raw_fp32")
            n_raw += 1

    add_raw("encoder.positional_embedding", sinusoids_np(int(cfg["n_audio_ctx"]), int(cfg["n_audio_state"])), "raw_fp16")
    add_raw("pi0_tail_importance", pi0_imp, "raw_fp32")
    add_raw("mel_filters_128", mel_128, "raw_fp32")
    ob, lb = append_bytes(tiktoken_bytes)
    toc.append({"name": "multilingual_tiktoken", "fmt": "raw_u8", "shape": [lb], "dtype": "uint8", "offset": ob, "nbytes": lb})
    n_raw += 4

    header_obj = {
        "format": "SPH3V30",
        "version": 3,
        "model_family": "whisper-large-v3",
        "source_repo": "openai/whisper-large-v3 (fp16 clean)",
        "architecture_cap": "Cuckoo_v2_SPH3V30_and_Cuckoo_CPU",
        "license": "Cuckoo-Non-Commercial-Research-1.0",
        "license_notice": "Non-Commercial Research License. No patent license is granted for commercial use.",
        "arch": {**cfg, "num_languages": 100},
        "lut16": [round(float(x), 7) for x in S63_LUT.tolist()],
        "quant_policy": {"tier": "kl12", "u4_count": n_u4, "i8_count": n_i8, "raw_count": n_raw},
        "toc": toc,
    }
    hdr_raw = json.dumps(header_obj, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    hdr_padded = hdr_raw + (b" " * ((-(16 + len(hdr_raw))) & 63))
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with out_p.open("wb") as f:
        pre = SPH3_MAGIC + struct.pack("<II", 3, len(hdr_padded)) + hdr_padded
        f.write(pre); h.update(pre)
        for ch in chunks:
            f.write(ch); h.update(ch)
    print(f"[DONE] {out_p} ({out_p.stat().st_size/(1024**2):.2f} MiB) | u4={n_u4} i8={n_i8} raw={n_raw} | sha256={h.hexdigest()} | {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    main()
