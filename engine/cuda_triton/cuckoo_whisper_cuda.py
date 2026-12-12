#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
engine/cuda_triton/cuckoo_whisper_cuda.py
================================================================================
High-Speed NVIDIA CUDA + Triton Zero-Unpack Engine (with Windows CUDA, Apple
MPS, and PyTorch CPU fallback) for `whisper_large_v3_cuckoo.sph` (SPH3V30 v3).

Optimization Architecture:
  - In-memory Planar-32 + QKV / Cross-KV Row Fusion at container load (0 disk
    changes, 0 bit drift): permutes H64 once (`H64_rot = H64 @ P`,
    `H64_unrot = H64_rot.T`) so every 64-group matches contiguous
    `[lo(0..31), hi(32..63)]` nibbles with coalesced GPU vector loads.
  - Decode (M = 1, CUDA Graph captured with static KV & scratch buffers):
      * Warp-shuffle register-LUT (`shfl.sync.idx.b32`) 4-bit S63 & 8-bit INT8
        GEMV kernels reading packed weights directly (~160-200 GB/s on T4).
      * Fused `Add + LayerNorm + Stockham FWHT-64`, `GELU + FWHT-64`, and
        `Token-Embed + Pos` Triton kernels eliminating separate cuBLAS rotations.
      * Fused `Self-Attention + KV-Write + FWHT-64` and Flash-Decoding
        `Split-KV Cross-Attention + FWHT-64` Triton kernels (applying H64 in
        registers directly on each 64-dim attention head output).
  - Encoder / Cross-KV Prefill (M > 1):
      * Fused `Add + LayerNorm + FWHT-64` and `GELU + FWHT-64` + 12.5 MiB
        reusable Planar-32 warp-shuffle dequant scratch + cuBLAS HMMA GEMM.
  - Encoder silence condensation (`--no-pi0` disables), automatic language
    detection (`--lang auto`), 100 languages, `transcribe` & `translate`, smart
    silence-valley chunking (> 30s), `.srt` / `.json` / `.txt` export, and
    weight-free `--self-test`.
================================================================================
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import shutil
import struct
import subprocess
import time
import wave
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _load_lane_lut16(lut_ptr):
        """Load 16-entry FP32 codebook once per warp (lanes 0..15 and 16..31 mirror lut[0..15])."""
        return tl.inline_asm_elementwise(
            asm="""
            {
                .reg .u32 %lid, %lidx;
                .reg .u64 %addr;
                mov.u32 %lid, %laneid;
                and.b32 %lidx, %lid, 15;
                mad.wide.u32 %addr, %lidx, 4, $1;
                ld.global.nc.f32 $0, [%addr];
            }
            """,
            constraints="=f,l",
            args=[lut_ptr],
            dtype=tl.float32,
            is_pure=False,
            pack=1,
        )

    @triton.jit
    def _shfl_lut16(lut_val, idx):
        return tl.inline_asm_elementwise(
            asm="shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
            constraints="=f,f,r",
            args=[lut_val, idx.to(tl.int32)],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _fwht64_core_2d(v, BLOCK_G: tl.constexpr):
        """6-stage Stockham/Pease orthonormal FWHT-64 in registers: exact (v @ H64)."""
        a, b = tl.split(tl.reshape(v, (BLOCK_G, 32, 2)))
        v = tl.reshape(tl.trans(tl.join(a + b, a - b), (0, 2, 1)), (BLOCK_G, 64))
        a, b = tl.split(tl.reshape(v, (BLOCK_G, 32, 2)))
        v = tl.reshape(tl.trans(tl.join(a + b, a - b), (0, 2, 1)), (BLOCK_G, 64))
        a, b = tl.split(tl.reshape(v, (BLOCK_G, 32, 2)))
        v = tl.reshape(tl.trans(tl.join(a + b, a - b), (0, 2, 1)), (BLOCK_G, 64))
        a, b = tl.split(tl.reshape(v, (BLOCK_G, 32, 2)))
        v = tl.reshape(tl.trans(tl.join(a + b, a - b), (0, 2, 1)), (BLOCK_G, 64))
        a, b = tl.split(tl.reshape(v, (BLOCK_G, 32, 2)))
        v = tl.reshape(tl.trans(tl.join(a + b, a - b), (0, 2, 1)), (BLOCK_G, 64))
        a, b = tl.split(tl.reshape(v, (BLOCK_G, 32, 2)))
        v = tl.reshape(tl.trans(tl.join(a + b, a - b), (0, 2, 1)), (BLOCK_G, 64))
        return v * 0.125

    @triton.jit
    def _fwht64_perm_2d(v, BLOCK_G: tl.constexpr):
        """Orthonormal FWHT-64 + Planar-32 even/odd permutation: exact (v @ H64 @ P)."""
        v = _fwht64_core_2d(v, BLOCK_G)
        e, o = tl.split(tl.reshape(v, (BLOCK_G, 32, 2)))
        return tl.reshape(tl.trans(tl.join(e, o), (0, 2, 1)), (BLOCK_G, 64))

    @triton.jit
    def _fwht64_perm_1d(v):
        return tl.reshape(_fwht64_perm_2d(tl.reshape(v, (1, 64)), 1), (64,))

    @triton.jit
    def _fused_ln_fwht64_kernel(
        x_ptr, res_ptr, w_ptr, b_ptr, y_ptr,
        D: tl.constexpr, BLOCK_G: tl.constexpr, HAS_RES: tl.constexpr,
    ):
        m = tl.program_id(0).to(tl.int64)
        BLOCK_D: tl.constexpr = BLOCK_G * 64
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        row_off = m * D + cols
        x = tl.load(x_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
        if HAS_RES:
            x = x + tl.load(res_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
            tl.store(x_ptr + row_off, x.to(x_ptr.dtype.element_ty), mask=mask)
        mu = tl.sum(x, axis=0) / D
        xc = tl.where(mask, x - mu, 0.0)
        var = tl.sum(xc * xc, axis=0) / D
        rstd = tl.math.rsqrt(var + 1e-5)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        h = xc * rstd * w + b
        h_rot = tl.reshape(_fwht64_perm_2d(tl.reshape(h, (BLOCK_G, 64)), BLOCK_G), (BLOCK_D,))
        tl.store(y_ptr + row_off, h_rot.to(y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _fused_gelu_fwht64_kernel(x_ptr, y_ptr, n_groups_tot, APPLY_GELU: tl.constexpr, BLOCK_G: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        g_offs = pid * BLOCK_G + tl.arange(0, BLOCK_G)
        g_mask = g_offs < n_groups_tot
        c_offs = tl.arange(0, 64)
        ptrs = g_offs[:, None] * 64 + c_offs[None, :]
        x = tl.load(x_ptr + ptrs, mask=g_mask[:, None], other=0.0).to(tl.float32)
        if APPLY_GELU:
            x = 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865475))
        y = _fwht64_perm_2d(x, BLOCK_G)
        tl.store(y_ptr + ptrs, y.to(y_ptr.dtype.element_ty), mask=g_mask[:, None])

    @triton.jit
    def _embed_u4_add_pos_kernel(
        tok_ptr, pos_ptr, u4_ptr, gam_ptr, lut_ptr, dec_pos_ptr, out_ptr,
        D: tl.constexpr, N_GROUPS: tl.constexpr, BLOCK_G: tl.constexpr,
    ):
        tid = tl.load(tok_ptr).to(tl.int64)
        pos = tl.load(pos_ptr).to(tl.int64)
        K_HALF: tl.constexpr = D // 2
        BLOCK_D: tl.constexpr = BLOCK_G * 64
        g_offs = tl.arange(0, BLOCK_G)
        g_mask = g_offs < N_GROUPS
        h_offs = tl.arange(0, 32)
        lut_val = _load_lane_lut16(lut_ptr)

        b = tl.load(u4_ptr + tid * K_HALF + g_offs[:, None] * 32 + h_offs[None, :], mask=g_mask[:, None], other=0)
        g = tl.load(gam_ptr + tid * N_GROUPS + g_offs, mask=g_mask, other=0.0).to(tl.float32)
        lo = _shfl_lut16(lut_val, b & 15) * g[:, None]
        hi = _shfl_lut16(lut_val, b >> 4) * g[:, None]
        # Inverse Planar-32 (interleave lo/hi back to even/odd) followed by H64^T (= H64)
        v_rot = tl.reshape(tl.join(lo, hi), (BLOCK_G, 64))
        v_emb = tl.reshape(_fwht64_core_2d(v_rot, BLOCK_G), (BLOCK_D,))

        cols = tl.arange(0, BLOCK_D)
        c_mask = cols < D
        p_vec = tl.load(dec_pos_ptr + pos * D + cols, mask=c_mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + cols, (v_emb + p_vec).to(out_ptr.dtype.element_ty), mask=c_mask)

    @triton.jit
    def _u4_planar32_deq_kernel(u4_ptr, gam_ptr, lut_ptr, out_ptr, n_groups_tot, BLOCK_G: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        g_offs = pid * BLOCK_G + tl.arange(0, BLOCK_G)
        g_mask = g_offs < n_groups_tot
        h_offs = tl.arange(0, 32)
        lut_val = _load_lane_lut16(lut_ptr)
        b = tl.load(u4_ptr + g_offs[:, None] * 32 + h_offs[None, :], mask=g_mask[:, None], other=0)
        g = tl.load(gam_ptr + g_offs, mask=g_mask, other=0.0).to(tl.float32)
        lo = (_shfl_lut16(lut_val, b & 15) * g[:, None]).to(out_ptr.dtype.element_ty)
        hi = (_shfl_lut16(lut_val, b >> 4) * g[:, None]).to(out_ptr.dtype.element_ty)
        out_base = g_offs[:, None] * 64
        tl.store(out_ptr + out_base + h_offs[None, :], lo, mask=g_mask[:, None])
        tl.store(out_ptr + out_base + 32 + h_offs[None, :], hi, mask=g_mask[:, None])

    @triton.jit
    def _i8_planar32_deq_kernel(i8_ptr, gam_ptr, out_ptr, n_groups_tot, BLOCK_G: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        g_offs = pid * BLOCK_G + tl.arange(0, BLOCK_G)
        g_mask = g_offs < n_groups_tot
        k_offs = tl.arange(0, 64)
        qi = tl.load(i8_ptr + g_offs[:, None] * 64 + k_offs[None, :], mask=g_mask[:, None], other=0).to(tl.float32)
        g = tl.load(gam_ptr + g_offs, mask=g_mask, other=0.0).to(tl.float32) * (1.0 / 127.0)
        tl.store(out_ptr + g_offs[:, None] * 64 + k_offs[None, :], (qi * g[:, None]).to(out_ptr.dtype.element_ty), mask=g_mask[:, None])

    @triton.jit
    def _s63_planar32_gemv_kernel(
        x_ptr, u4_ptr, gam_ptr, lut_ptr, bias_ptr, y_ptr,
        R, K: tl.constexpr, N_GROUPS: tl.constexpr,
        BLOCK_R: tl.constexpr, G_STEP: tl.constexpr, HAS_BIAS: tl.constexpr,
    ):
        pid_r = tl.program_id(0).to(tl.int64)
        offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        r_mask = offs_r < R
        K_HALF: tl.constexpr = K // 2
        EXACT_MULT: tl.constexpr = (N_GROUPS % G_STEP) == 0
        g_ar = tl.arange(0, G_STEP)
        h_ar = tl.arange(0, 32)
        cols = tl.arange(0, G_STEP * 32)
        lut_val = _load_lane_lut16(lut_ptr)
        acc = tl.zeros((BLOCK_R, G_STEP, 32), dtype=tl.float32)

        for g0 in range(0, N_GROUPS, G_STEP):
            x_offs = (g0 + g_ar[:, None]) * 64 + h_ar[None, :]
            if EXACT_MULT:
                x0 = tl.load(x_ptr + x_offs).to(tl.float32)
                x1 = tl.load(x_ptr + x_offs + 32).to(tl.float32)
                u4 = tl.load(u4_ptr + offs_r[:, None] * K_HALF + g0 * 32 + cols[None, :], mask=r_mask[:, None], other=0)
                g = tl.load(gam_ptr + offs_r[:, None] * N_GROUPS + (g0 + g_ar)[None, :], mask=r_mask[:, None], other=0.0).to(tl.float32)
            else:
                rem_g = tl.maximum(N_GROUPS - g0, 0)
                g_ok = g_ar < rem_g
                col_ok = (cols // 32) < rem_g
                x0 = tl.load(x_ptr + x_offs, mask=g_ok[:, None], other=0.0).to(tl.float32)
                x1 = tl.load(x_ptr + x_offs + 32, mask=g_ok[:, None], other=0.0).to(tl.float32)
                u4 = tl.load(u4_ptr + offs_r[:, None] * K_HALF + g0 * 32 + cols[None, :], mask=r_mask[:, None] & col_ok[None, :], other=0)
                g = tl.load(gam_ptr + offs_r[:, None] * N_GROUPS + (g0 + g_ar)[None, :], mask=r_mask[:, None] & g_ok[None, :], other=0.0).to(tl.float32)
            u4_g = tl.reshape(u4, (BLOCK_R, G_STEP, 32))
            w0 = _shfl_lut16(lut_val, u4_g & 15)
            w1 = _shfl_lut16(lut_val, u4_g >> 4)
            acc += (w0 * x0[None, :, :] + w1 * x1[None, :, :]) * g[:, :, None]

        res = tl.sum(tl.reshape(acc, (BLOCK_R, G_STEP * 32)), axis=1)
        if HAS_BIAS:
            res += tl.load(bias_ptr + offs_r, mask=r_mask, other=0.0).to(tl.float32)
        tl.store(y_ptr + offs_r, res.to(y_ptr.dtype.element_ty), mask=r_mask)

    @triton.jit
    def _s255_planar32_gemv_kernel(
        x_ptr, i8_ptr, gam_ptr, bias_ptr, y_ptr,
        R, K: tl.constexpr, N_GROUPS: tl.constexpr,
        BLOCK_R: tl.constexpr, G_STEP: tl.constexpr, HAS_BIAS: tl.constexpr,
    ):
        pid_r = tl.program_id(0).to(tl.int64)
        offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        r_mask = offs_r < R
        EXACT_MULT: tl.constexpr = (N_GROUPS % G_STEP) == 0
        g_ar = tl.arange(0, G_STEP)
        cols = tl.arange(0, G_STEP * 64)
        acc = tl.zeros((BLOCK_R, G_STEP, 64), dtype=tl.float32)

        for g0 in range(0, N_GROUPS, G_STEP):
            k_off = g0 * 64 + cols
            if EXACT_MULT:
                xb = tl.load(x_ptr + k_off).to(tl.float32)
                qi = tl.load(i8_ptr + offs_r[:, None] * K + k_off[None, :], mask=r_mask[:, None], other=0).to(tl.float32)
                g = tl.load(gam_ptr + offs_r[:, None] * N_GROUPS + (g0 + g_ar)[None, :], mask=r_mask[:, None], other=0.0).to(tl.float32) * (1.0 / 127.0)
            else:
                rem_g = tl.maximum(N_GROUPS - g0, 0)
                g_ok = g_ar < rem_g
                col_ok = (cols // 64) < rem_g
                xb = tl.load(x_ptr + k_off, mask=col_ok, other=0.0).to(tl.float32)
                qi = tl.load(i8_ptr + offs_r[:, None] * K + k_off[None, :], mask=r_mask[:, None] & col_ok[None, :], other=0).to(tl.float32)
                g = tl.load(gam_ptr + offs_r[:, None] * N_GROUPS + (g0 + g_ar)[None, :], mask=r_mask[:, None] & g_ok[None, :], other=0.0).to(tl.float32) * (1.0 / 127.0)
            acc += tl.reshape(qi, (BLOCK_R, G_STEP, 64)) * tl.reshape(xb, (1, G_STEP, 64)) * g[:, :, None]

        res = tl.sum(tl.reshape(acc, (BLOCK_R, G_STEP * 64)), axis=1)
        if HAS_BIAS:
            res += tl.load(bias_ptr + offs_r, mask=r_mask, other=0.0).to(tl.float32)
        tl.store(y_ptr + offs_r, res.to(y_ptr.dtype.element_ty), mask=r_mask)

    @triton.jit
    def _fused_m1_self_attn_fwht_kernel(
        qkv_ptr, k_cache_ptr, v_cache_ptr, pos_ptr, out_rot_ptr,
        scale, D_MODEL: tl.constexpr, N_CTX: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        """Fused decode self-attention: write K/V[pos], causal online-softmax SDPA, and apply FWHT-64 per 64-dim head."""
        h = tl.program_id(0).to(tl.int64)
        d = tl.arange(0, 64)
        pos = tl.load(pos_ptr).to(tl.int32)

        q = tl.load(qkv_ptr + h * 64 + d).to(tl.float32) * scale
        k_cur = tl.load(qkv_ptr + D_MODEL + h * 64 + d)
        v_cur = tl.load(qkv_ptr + 2 * D_MODEL + h * 64 + d)

        kv_base = h * N_CTX * 64
        tl.store(k_cache_ptr + kv_base + pos.to(tl.int64) * 64 + d, k_cur)
        tl.store(v_cache_ptr + kv_base + pos.to(tl.int64) * 64 + d, v_cur)

        m_i = -1e38
        l_i = 0.0
        acc = tl.zeros((64,), dtype=tl.float32)
        n_ar = tl.arange(0, BLOCK_N)
        n_limit = pos + 1
        for n0 in range(0, N_CTX, BLOCK_N):
            if n0 < n_limit:
                offs_n = n0 + n_ar
                n_ok = offs_n < n_limit
                k = tl.load(k_cache_ptr + kv_base + offs_n[:, None].to(tl.int64) * 64 + d[None, :], mask=n_ok[:, None], other=0.0).to(tl.float32)
                scores = tl.sum(k * q[None, :], axis=1)
                scores = tl.where(n_ok, scores, -1e38)
                m_blk = tl.max(scores, axis=0)
                m_new = tl.maximum(m_i, m_blk)
                alpha = tl.where(m_i > -1e30, tl.exp(m_i - m_new), 0.0)
                p = tl.where(n_ok, tl.exp(scores - m_new), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=0)
                v = tl.load(v_cache_ptr + kv_base + offs_n[:, None].to(tl.int64) * 64 + d[None, :], mask=n_ok[:, None], other=0.0).to(tl.float32)
                acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
                m_i = m_new

        o_rot = _fwht64_perm_1d(acc / l_i)
        tl.store(out_rot_ptr + h * 64 + d, o_rot.to(out_rot_ptr.dtype.element_ty))

    @triton.jit
    def _m1_cross_attn_split_kernel(
        q_ptr, k_ptr, v_ptr, bias_ptr,
        part_o_ptr, part_m_ptr, part_l_ptr,
        scale, CAP: tl.constexpr, N_SPLITS: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        """Flash-Decoding Split-KV cross-attention stage 1 (supports log_m silence weights and -inf padding)."""
        h = tl.program_id(0).to(tl.int64)
        s = tl.program_id(1).to(tl.int64)
        d = tl.arange(0, 64)

        q = tl.load(q_ptr + h * 64 + d).to(tl.float32) * scale
        kv_base = h * CAP * 64

        PER_SPLIT: tl.constexpr = ((CAP + N_SPLITS - 1) // N_SPLITS + BLOCK_N - 1) // BLOCK_N * BLOCK_N
        n_start = s.to(tl.int32) * PER_SPLIT
        n_end = tl.minimum(n_start + PER_SPLIT, CAP)

        m_i = -1e38
        l_i = 0.0
        acc = tl.zeros((64,), dtype=tl.float32)
        n_ar = tl.arange(0, BLOCK_N)

        for n_off in range(0, PER_SPLIT, BLOCK_N):
            cur_n = n_start + n_off
            if cur_n < n_end:
                offs_n = cur_n + n_ar
                n_ok = offs_n < n_end
                bias = tl.load(bias_ptr + offs_n, mask=n_ok, other=-1e38).to(tl.float32)
                valid = n_ok & (bias > -1e30)
                if tl.max(valid.to(tl.int32), axis=0) > 0:
                    k = tl.load(k_ptr + kv_base + offs_n[:, None].to(tl.int64) * 64 + d[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
                    scores = tl.sum(k * q[None, :], axis=1) + bias
                    scores = tl.where(valid, scores, -1e38)
                    m_blk = tl.max(scores, axis=0)
                    m_new = tl.maximum(m_i, m_blk)
                    alpha = tl.where(m_i > -1e30, tl.exp(m_i - m_new), 0.0)
                    p = tl.where(valid, tl.exp(scores - m_new), 0.0)
                    l_i = l_i * alpha + tl.sum(p, axis=0)
                    v = tl.load(v_ptr + kv_base + offs_n[:, None].to(tl.int64) * 64 + d[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
                    acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
                    m_i = m_new

        out_slot = h * N_SPLITS + s
        tl.store(part_m_ptr + out_slot, m_i)
        tl.store(part_l_ptr + out_slot, l_i)
        tl.store(part_o_ptr + out_slot * 64 + d, acc)

    @triton.jit
    def _m1_cross_attn_reduce_fwht_kernel(
        part_o_ptr, part_m_ptr, part_l_ptr, out_rot_ptr,
        N_SPLITS: tl.constexpr,
    ):
        """Flash-Decoding Split-KV stage 2: merge splits and fuse FWHT-64 on each 64-dim head output."""
        h = tl.program_id(0).to(tl.int64)
        s_ar = tl.arange(0, N_SPLITS)
        d = tl.arange(0, 64)
        base = h * N_SPLITS
        ms = tl.load(part_m_ptr + base + s_ar)
        ls = tl.load(part_l_ptr + base + s_ar)
        m_max = tl.max(ms, axis=0)
        w = tl.where(ms > -1e30, tl.exp(ms - m_max), 0.0)
        l_tot = tl.sum(ls * w, axis=0)
        po = tl.load(part_o_ptr + (base + s_ar[:, None]) * 64 + d[None, :])
        o_rot = _fwht64_perm_1d(tl.sum(po * w[:, None], axis=0) / l_tot)
        tl.store(out_rot_ptr + h * 64 + d, o_rot.to(out_rot_ptr.dtype.element_ty))

    HAS_TRITON = True
except Exception:
    HAS_TRITON = False

SPH3_MAGIC = b"SPH3V30\0"
SAMPLE_RATE = 16000
N_FFT = 400
HOP_LENGTH = 160
CHUNK_SAMPLES = SAMPLE_RATE * 30  # 480000
CROSS_N_SPLITS = 8
PERM64_NP = np.concatenate([np.arange(0, 64, 2), np.arange(1, 64, 2)]).astype(np.int64)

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
        txt = seg.get("text", "").strip()
        if not txt:
            continue
        blocks.append(f"{idx}\n{format_srt_ts(seg['start'])} --> {format_srt_ts(seg['end'])}\n{txt}")
        idx += 1
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def split_audio_30s(wav_np: np.ndarray, experimental_silence_split: bool = False) -> list[tuple[int, int]]:
    """Split >30s 16kHz audio into fixed 30s windows unless experimental energy silence splitting is requested."""
    n = int(wav_np.shape[0])
    if n <= CHUNK_SAMPLES:
        return [(0, n)]
    if not experimental_silence_split:
        return [(pos, min(pos + CHUNK_SAMPLES, n)) for pos in range(0, n, CHUNK_SAMPLES)]
    return split_audio_smart_30s(wav_np)


def split_audio_smart_30s(wav_np: np.ndarray) -> list[tuple[int, int]]:
    """Split >30s 16kHz audio on lowest-energy silence valleys inside [20s..30s]."""
    n = int(wav_np.shape[0])
    if n <= CHUNK_SAMPLES:
        return [(0, n)]
    spans: list[tuple[int, int]] = []
    pos = 0
    min_step = SAMPLE_RATE * 20
    win = SAMPLE_RATE // 10  # 100 ms energy window
    while pos < n:
        rem = n - pos
        if rem <= CHUNK_SAMPLES:
            spans.append((pos, n))
            break
        search_start = pos + min_step
        search_end = pos + CHUNK_SAMPLES
        tail = wav_np[search_start:search_end]
        n_w = len(tail) // win
        if n_w >= 2:
            frames = tail[: n_w * win].reshape(n_w, win)
            energies = np.mean(frames * frames, axis=1)
            best_w = int(np.argmin(energies))
            cut = search_start + best_w * win + (win // 2)
        else:
            cut = search_end
        spans.append((pos, cut))
        pos = cut
    return spans


def build_h64_torch(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    h = np.array([[1.0]], dtype=np.float64)
    for _ in range(6):
        h = np.block([[h, h], [h, -h]]) / math.sqrt(2.0)
    return torch.from_numpy(h.astype(np.float32)).to(device=device, dtype=dtype).contiguous()


def build_tiktoken_from_bytes(raw_bytes: bytes, num_languages: int = 100) -> tiktoken.Encoding:
    ranks: dict[bytes, int] = {}
    for line in raw_bytes.decode("utf-8").splitlines():
        if not line:
            continue
        tok_b64, rank_s = line.split()
        ranks[base64.b64decode(tok_b64)] = int(rank_s)
    n_vocab = len(ranks)
    specials: dict[str, int] = {}
    lang_keys = list(WHISPER_LANGUAGES.keys())[:num_languages]
    names = [
        "<|endoftext|>",
        "<|startoftranscript|>",
        *[f"<|{lang}|>" for lang in lang_keys],
        "<|translate|>",
        "<|transcribe|>",
        "<|startoflm|>",
        "<|startofprev|>",
        "<|nospeech|>",
        "<|notimestamps|>",
        *[f"<|{i * 0.02:.2f}|>" for i in range(1501)],
    ]
    for tok in names:
        specials[tok] = n_vocab
        n_vocab += 1
    return tiktoken.Encoding(
        name="whisper_sph_multilingual",
        explicit_n_vocab=n_vocab,
        pat_str=r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
        mergeable_ranks=ranks,
        special_tokens=specials,
    )


def load_audio_mono_16k_np(audio: str | Path | np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(audio, torch.Tensor):
        return audio.detach().float().cpu().numpy().reshape(-1)
    if isinstance(audio, np.ndarray):
        return audio.astype(np.float32, copy=False).reshape(-1)
    p = Path(audio)
    if not p.exists():
        raise FileNotFoundError(f"Audio file not found: {p}")
    if p.suffix.lower() == ".wav":
        try:
            with wave.open(str(p), "rb") as wf:
                sr = wf.getframerate()
                ch = wf.getnchannels()
                sw = wf.getsampwidth()
                raw = wf.readframes(wf.getnframes())
            if sw == 2:
                pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                if ch > 1:
                    pcm = pcm.reshape(-1, ch).mean(axis=1)
                if sr == SAMPLE_RATE:
                    return pcm
                if shutil.which("ffmpeg") is None:
                    n_out = int(round(len(pcm) * SAMPLE_RATE / float(sr)))
                    return np.interp(
                        np.linspace(0.0, len(pcm) - 1, n_out),
                        np.arange(len(pcm), dtype=np.float64),
                        pcm,
                    ).astype(np.float32)
        except wave.Error:
            pass
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(f"ffmpeg is required to decode non-16kHz/compressed audio file: {p}")
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-threads", "0", "-i", str(p), "-f", "s16le", "-ac", "1", "-acodec", "pcm_s16le", "-ar", str(SAMPLE_RATE), "-"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {p}:\n{proc.stderr.decode('utf-8', errors='replace')}")
    return np.frombuffer(proc.stdout, dtype="<i2").astype(np.float32) / 32768.0


def _pick_u4_gemv_cfg(R: int, K: int) -> tuple[int, int, int]:
    """Return (BLOCK_R, G_STEP, num_warps) tuned for Turing/Ampere+ GEMV bandwidth."""
    if K <= 1536:
        if R >= 16384:
            return 16, 4, 8
        if R >= 4608:
            return 16, 1, 2
        if R >= 2560:
            return 32, 1, 4
        return 16, 4, 8
    return 16, 4, 8


def _pick_i8_gemv_cfg(R: int, K: int) -> tuple[int, int, int]:
    if R >= 2560 and K <= 1536:
        return 16, 2, 4
    return 4, 2, 2


def run_synthetic_kernel_self_test(device: str | None = None) -> dict[str, Any]:
    """Weight-free parity check for all Planar-32 GEMV, Dequant+cuBLAS, FWHT-64, and Flash-Decoding SDPA kernels."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    dt = torch.float16 if dev.type in ("cuda", "mps") else torch.float32
    rng = np.random.RandomState(20261210)
    s63_pos = np.array([0.04814, 0.14543, 0.24589, 0.35224, 0.46844, 0.60124, 0.76462, 1.00000], dtype=np.float32)
    lut16 = np.concatenate([-s63_pos[::-1], s63_pos]).astype(np.float32)
    lut_f32_dev = torch.from_numpy(lut16).to(device=dev, dtype=torch.float32).contiguous()
    idx_b = np.arange(256, dtype=np.uint8)
    lut256 = torch.from_numpy(np.stack([lut16[idx_b & 0x0F], lut16[idx_b >> 4]], axis=-1)).to(device=dev, dtype=dt)
    h64 = build_h64_torch(dev, dt)
    perm_t = torch.from_numpy(PERM64_NP).to(dev)
    h64_rot = h64[:, perm_t].contiguous()
    h64_unrot = h64_rot.T.contiguous()
    dummy_bias = torch.zeros((1,), dtype=dt, device=dev)

    use_tri = bool(HAS_TRITON and dev.type == "cuda")
    out: dict[str, Any] = {"device": str(dev), "dtype": str(dt), "triton": use_tri}

    # 1. Planar-32 U4/I8 GEMV (M=1) and Dequant+cuBLAS GEMM (M>1)
    for kd, R, M in [(1280, 1280, 1), (1280, 3840, 1), (1280, 5120, 1), (1280, 5186, 1), (5120, 1280, 1), (1280, 128, 131), (5120, 64, 37)]:
        x = torch.from_numpy((rng.randn(M, kd) * 0.2).astype(np.float32)).to(device=dev, dtype=dt)
        xr_orig = torch.matmul(x.reshape(-1, 64), h64).reshape(M, kd).contiguous()
        xr_perm = torch.matmul(x.reshape(-1, 64), h64_rot).reshape(M, kd).contiguous()

        u4_np = rng.randint(0, 256, size=(R, kd // 2), dtype=np.uint8)
        i8_np = rng.randint(-127, 128, size=(R, kd), dtype=np.int8)
        sc_np = (np.abs(rng.randn(R, kd // 64)) * 0.08 + 0.01).astype(np.float16)

        wu = torch.from_numpy(u4_np).to(dev)
        wi_orig = torch.from_numpy(i8_np).to(dev)
        wi_perm = wi_orig.reshape(R, kd // 64, 64)[:, :, perm_t].reshape(R, kd).contiguous()
        sc = torch.from_numpy(sc_np).to(device=dev, dtype=dt)

        w_u4_ref = (lut256[wu.to(torch.int32)].reshape(R, kd // 64, 64).float() * sc.float().unsqueeze(-1)).to(dt).reshape(R, kd)
        w_i8_ref = (wi_orig.float().reshape(R, kd // 64, 64) * (sc.float().unsqueeze(-1) * (1.0 / 127.0))).to(dt).reshape(R, kd)
        yu_ref = torch.matmul(xr_orig, w_u4_ref.T)
        yi_ref = torch.matmul(xr_orig, w_i8_ref.T)

        if use_tri:
            if M == 1:
                br_u, gs_u, nw_u = _pick_u4_gemv_cfg(R, kd)
                br_i, gs_i, nw_i = _pick_i8_gemv_cfg(R, kd)
                yu = torch.empty((1, R), dtype=dt, device=dev)
                yi = torch.empty((1, R), dtype=dt, device=dev)
                _s63_planar32_gemv_kernel[(triton.cdiv(R, br_u),)](
                    xr_perm.view(-1), wu, sc, lut_f32_dev, dummy_bias, yu.view(-1),
                    R, K=kd, N_GROUPS=kd // 64, BLOCK_R=br_u, G_STEP=gs_u, HAS_BIAS=0, num_warps=nw_u,
                )
                _s255_planar32_gemv_kernel[(triton.cdiv(R, br_i),)](
                    xr_perm.view(-1), wi_perm, sc, dummy_bias, yi.view(-1),
                    R, K=kd, N_GROUPS=kd // 64, BLOCK_R=br_i, G_STEP=gs_i, HAS_BIAS=0, num_warps=nw_i,
                )
            else:
                ng_tot = R * (kd // 64)
                w_u4_d = torch.empty((R, kd), dtype=dt, device=dev)
                w_i8_d = torch.empty((R, kd), dtype=dt, device=dev)
                _u4_planar32_deq_kernel[(triton.cdiv(ng_tot, 16),)](wu, sc, lut_f32_dev, w_u4_d, ng_tot, BLOCK_G=16, num_warps=4)
                _i8_planar32_deq_kernel[(triton.cdiv(ng_tot, 16),)](wi_perm, sc, w_i8_d, ng_tot, BLOCK_G=16, num_warps=4)
                yu = F.linear(xr_perm, w_u4_d)
                yi = F.linear(xr_perm, w_i8_d)
        else:
            wu_p = lut256[wu.to(torch.int32)].reshape(R, kd // 64, 32, 2).permute(0, 1, 3, 2).reshape(R, kd // 64, 64)
            yu_deq = (wu_p * sc.unsqueeze(-1)).reshape(R, kd)
            yi_deq = (wi_perm.to(dt).reshape(R, kd // 64, 64) * (sc * (1.0 / 127.0)).unsqueeze(-1)).reshape(R, kd)
            yu = torch.matmul(xr_perm, yu_deq.T)
            yi = torch.matmul(xr_perm, yi_deq.T)

        du = float((yu.float() - yu_ref.float()).abs().max().item())
        di = float((yi.float() - yi_ref.float()).abs().max().item())
        assert du < 1e-2 and di < 1e-2, f"Parity mismatch k={kd} R={R} M={M}: du={du}, di={di}"
        out[f"k{kd}_r{R}_m{M}"] = {"u4_diff": round(du, 6), "i8_diff": round(di, 6)}

    # 2. Fused Triton LN+FWHT64, GELU+FWHT64, Embed+Pos, Self-Attn+FWHT64, Cross-Attn Flash-Decoding+FWHT64
    if use_tri:
        w_ln = torch.from_numpy((rng.randn(1280) * 0.5 + 1.0).astype(np.float32)).to(dev)
        b_ln = torch.from_numpy((rng.randn(1280) * 0.2).astype(np.float32)).to(dev)
        x_in = torch.from_numpy((rng.randn(37, 1280) * 0.3).astype(np.float32)).to(device=dev, dtype=dt)
        res_in = torch.from_numpy((rng.randn(37, 1280) * 0.2).astype(np.float32)).to(device=dev, dtype=dt)
        x_tri = x_in.clone()
        y_tri = torch.empty_like(x_in)
        _fused_ln_fwht64_kernel[(37,)](x_tri, res_in, w_ln, b_ln, y_tri, D=1280, BLOCK_G=32, HAS_RES=1, num_warps=4)
        x_ref = x_in + res_in
        y_ref = torch.matmul(F.layer_norm(x_ref.float(), (1280,), w_ln, b_ln, 1e-5).to(dt).reshape(-1, 64), h64_rot).reshape(37, 1280)
        d_ln = float((y_tri.float() - y_ref.float()).abs().max().item())
        d_res = float((x_tri.float() - x_ref.float()).abs().max().item())
        assert d_ln < 1e-2 and d_res < 1e-2, f"Fused LN+FWHT64 mismatch: d_ln={d_ln}, d_res={d_res}"

        xg = torch.from_numpy((rng.randn(1, 5120) * 0.5).astype(np.float32)).to(device=dev, dtype=dt)
        yg_tri = torch.empty_like(xg)
        _fused_gelu_fwht64_kernel[(5,)](xg, yg_tri, 80, APPLY_GELU=1, BLOCK_G=16, num_warps=4)
        yg_ref = torch.matmul(F.gelu(xg).reshape(-1, 64), h64_rot).reshape(1, 5120)
        d_gelu = float((yg_tri.float() - yg_ref.float()).abs().max().item())
        assert d_gelu < 1e-2, f"Fused GELU+FWHT64 mismatch: {d_gelu}"

        u4_e = torch.from_numpy(rng.randint(0, 256, size=(64, 640), dtype=np.uint8)).to(dev)
        sc_e = torch.from_numpy((np.abs(rng.randn(64, 20)) * 0.08 + 0.01).astype(np.float16)).to(device=dev, dtype=dt)
        pos_e = torch.from_numpy((rng.randn(32, 1280) * 0.1).astype(np.float32)).to(device=dev, dtype=dt)
        tid_t = torch.tensor([17], dtype=torch.long, device=dev)
        pos_t = torch.tensor([9], dtype=torch.long, device=dev)
        emb_tri = torch.empty((1280,), dtype=dt, device=dev)
        _embed_u4_add_pos_kernel[(1,)](tid_t, pos_t, u4_e, sc_e, lut_f32_dev, pos_e, emb_tri, D=1280, N_GROUPS=20, BLOCK_G=32, num_warps=4)
        pairs_e = lut256[u4_e[17].to(torch.int32)].reshape(20, 32, 2).permute(0, 2, 1).reshape(20, 64)
        emb_ref = torch.matmul((pairs_e * sc_e[17].unsqueeze(-1)).reshape(20, 64), h64_unrot).reshape(1280) + pos_e[9]
        d_emb = float((emb_tri.float() - emb_ref.float()).abs().max().item())
        assert d_emb < 1e-2, f"Fused Embed+Pos mismatch: {d_emb}"

        scale = 64.0 ** -0.5
        qkv_s = torch.from_numpy((rng.randn(3840) * 0.3).astype(np.float32)).to(device=dev, dtype=dt)
        kc_s = torch.from_numpy((rng.randn(1, 20, 448, 64) * 0.3).astype(np.float32)).to(device=dev, dtype=dt)
        vc_s = torch.from_numpy((rng.randn(1, 20, 448, 64) * 0.3).astype(np.float32)).to(device=dev, dtype=dt)
        kc_ref, vc_ref = kc_s.clone(), vc_s.clone()
        pos_sa = torch.tensor([17], dtype=torch.long, device=dev)
        q_s, k_s, v_s = qkv_s.view(1, 1, 3840).split(1280, dim=-1)
        kc_ref.index_copy_(2, pos_sa, k_s.reshape(1, 1, 20, 64).permute(0, 2, 1, 3))
        vc_ref.index_copy_(2, pos_sa, v_s.reshape(1, 1, 20, 64).permute(0, 2, 1, 3))
        sb = torch.where(torch.arange(448, device=dev).view(1, 1, 1, 448) <= 17, torch.tensor(0.0, device=dev, dtype=dt), torch.tensor(float("-inf"), device=dev, dtype=dt))
        sa_ref = torch.matmul(
            F.scaled_dot_product_attention(q_s.reshape(1, 1, 20, 64).permute(0, 2, 1, 3), kc_ref, vc_ref, attn_mask=sb, scale=scale)
            .permute(0, 2, 1, 3).reshape(-1, 64), h64_rot
        ).reshape(1280)
        sa_tri = torch.empty((1280,), dtype=dt, device=dev)
        _fused_m1_self_attn_fwht_kernel[(20,)](qkv_s, kc_s, vc_s, pos_sa, sa_tri, scale, D_MODEL=1280, N_CTX=448, BLOCK_N=32, num_warps=2)
        d_sa = float((sa_tri.float() - sa_ref.float()).abs().max().item())
        assert d_sa < 1e-2, f"Fused Self-Attn+FWHT64 mismatch: {d_sa}"

        # Cross-attention Flash-Decoding with Pi_0 multiplicity bias + -inf padding
        q_c = torch.from_numpy((rng.randn(1280) * 0.3).astype(np.float32)).to(device=dev, dtype=dt)
        kc_c = torch.from_numpy((rng.randn(1, 20, 512, 64) * 0.3).astype(np.float32)).to(device=dev, dtype=dt)
        vc_c = torch.from_numpy((rng.randn(1, 20, 512, 64) * 0.3).astype(np.float32)).to(device=dev, dtype=dt)
        cb_c = torch.zeros((1, 1, 1, 512), dtype=dt, device=dev)
        cb_c[:, :, :, 280:330] = 1.6
        cb_c[:, :, :, 330:] = float("-inf")
        ca_ref = torch.matmul(
            F.scaled_dot_product_attention(q_c.view(1, 1, 20, 64).permute(0, 2, 1, 3), kc_c, vc_c, attn_mask=cb_c, scale=scale)
            .permute(0, 2, 1, 3).reshape(-1, 64), h64_rot
        ).reshape(1280)
        po = torch.empty((20, CROSS_N_SPLITS, 64), dtype=torch.float32, device=dev)
        pm = torch.empty((20, CROSS_N_SPLITS), dtype=torch.float32, device=dev)
        pl = torch.empty((20, CROSS_N_SPLITS), dtype=torch.float32, device=dev)
        ca_tri = torch.empty((1280,), dtype=dt, device=dev)
        _m1_cross_attn_split_kernel[(20, CROSS_N_SPLITS)](q_c, kc_c, vc_c, cb_c.view(-1), po, pm, pl, scale, CAP=512, N_SPLITS=CROSS_N_SPLITS, BLOCK_N=64, num_warps=2)
        _m1_cross_attn_reduce_fwht_kernel[(20,)](po, pm, pl, ca_tri, N_SPLITS=CROSS_N_SPLITS, num_warps=2)
        d_ca = float((ca_tri.float() - ca_ref.float()).abs().max().item())
        assert d_ca < 1e-2, f"Flash-Decoding Cross-Attn+FWHT64 mismatch: {d_ca}"

        out["fused"] = {
            "ln_fwht": round(d_ln, 6),
            "gelu_fwht": round(d_gelu, 6),
            "embed_pos": round(d_emb, 6),
            "self_attn_fwht": round(d_sa, 6),
            "cross_attn_fwht": round(d_ca, 6),
        }
    return out


def _fuse_qspecs_rows(specs: list[dict[str, Any]], add_zeros_for_none_bias: bool = True) -> dict[str, Any] | None:
    fmt0 = specs[0]["fmt"]
    C0 = specs[0]["C"]
    if any(s["fmt"] != fmt0 or s["C"] != C0 for s in specs):
        return None
    w_cat = torch.cat([s["w"] for s in specs], dim=0).contiguous()
    sc_cat = torch.cat([s["sc"] for s in specs], dim=0).contiguous()
    R_tot = sum(s["R"] for s in specs)
    if any(s["bias"] is not None for s in specs):
        dt = next(s["bias"].dtype for s in specs if s["bias"] is not None)
        dev = w_cat.device
        b_parts = [s["bias"] if s["bias"] is not None else torch.zeros((s["R"],), dtype=dt, device=dev) for s in specs]
        b_cat = torch.cat(b_parts, dim=0).contiguous() if add_zeros_for_none_bias else None
    else:
        b_cat = None
    return {"fmt": fmt0, "w": w_cat, "sc": sc_cat, "bias": b_cat, "R": int(R_tot), "C": int(C0)}


class CuckooWhisperTorch:
    def __init__(self, sph_path: str | Path, device: str | None = None) -> None:
        t0 = time.perf_counter()
        if device is None or device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda"
        self.use_triton = bool(HAS_TRITON and self.is_cuda)
        self.mat_dtype = torch.float16 if self.device.type in ("cuda", "mps") else torch.float32
        self.use_cudagraph = bool(self.is_cuda and os.environ.get("CUCKOO_NO_CUDAGRAPH", "0") != "1")

        perm_t = torch.from_numpy(PERM64_NP).to(self.device)

        sph_p = Path(sph_path)
        file_size = sph_p.stat().st_size
        with sph_p.open("rb") as f:
            pre = f.read(16)
            if len(pre) < 16:
                raise ValueError(f"Truncated SPH3V30 container: {sph_p}")
            magic = pre[:8]
            ver, hlen = struct.unpack("<II", pre[8:16])
            if magic != SPH3_MAGIC or ver != 3 or hlen == 0 or (16 + hlen) > file_size:
                raise ValueError(f"Invalid SPH3V30 container header: magic={magic!r} ver={ver} hlen={hlen}")
            try:
                self.header = json.loads(f.read(hlen).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Corrupt SPH3V30 JSON header in {sph_p}: {exc}") from exc
            if "toc" not in self.header or "arch" not in self.header or "lut16" not in self.header:
                raise ValueError(f"Incomplete SPH3V30 header fields in {sph_p}")

            dbase = 16 + hlen
            toc = {e["name"]: e for e in self.header["toc"]}
            self.arch = self.header["arch"]
            d_audio = int(self.arch.get("n_audio_state", 0))
            d_text = int(self.arch.get("n_text_state", 0))
            nh_audio = int(self.arch.get("n_audio_head", 0))
            nh_text = int(self.arch.get("n_text_head", 0))
            if (
                int(self.arch.get("n_audio_layer", 0)) <= 0
                or int(self.arch.get("n_text_layer", 0)) <= 0
                or d_audio <= 0
                or d_audio != d_text
                or nh_audio <= 0
                or nh_audio != nh_text
                or (d_audio % 64) != 0
                or (d_audio // nh_audio) != 64
                or int(self.arch.get("n_audio_ctx", 0)) < 256
                or int(self.arch.get("n_text_ctx", 0)) < 8
                or int(self.arch.get("n_vocab", 0)) <= 50365
                or int(self.arch.get("n_mels", 0)) != 128
            ):
                raise ValueError(f"Unsupported Whisper architecture metadata in {sph_p}: {self.arch}")
            lut_np = np.array(self.header["lut16"], dtype=np.float32)
            self.lut_f32 = torch.from_numpy(lut_np).to(device=self.device, dtype=torch.float32).contiguous()
            idx_b = np.arange(256, dtype=np.uint8)
            lut256_np = np.stack([lut_np[idx_b & 0x0F], lut_np[idx_b >> 4]], axis=-1)
            self.lut256 = torch.from_numpy(lut256_np).to(device=self.device, dtype=self.mat_dtype).contiguous()
            h64_base = build_h64_torch(self.device, self.mat_dtype)
            self.H64 = h64_base[:, perm_t].contiguous()
            self.H64_unrot = self.H64.T.contiguous()

            def read_raw(nm: str, target_dtype: torch.dtype | None = None) -> torch.Tensor:
                if nm not in toc:
                    raise ValueError(f"Missing required tensor {nm!r} in {sph_p}")
                e = toc[nm]
                f.seek(dbase + e["offset"])
                dt_map = {"float32": np.float32, "float16": np.float16, "int32": np.int32, "uint8": np.uint8}
                arr = np.frombuffer(f.read(e["nbytes"]), dtype=dt_map[e["dtype"]]).copy().reshape(e["shape"])
                t = torch.from_numpy(arr).to(device=self.device)
                if target_dtype is not None:
                    t = t.to(target_dtype)
                return t

            def read_q(nm: str) -> dict[str, Any]:
                if nm not in toc:
                    raise ValueError(f"Missing required quantized tensor {nm!r} in {sph_p}")
                e = toc[nm]
                R_s, C_s = e["stored_shape"]
                f.seek(dbase + e["off_w"])
                if e["fmt"] == "sph3_i8_fp16":
                    w = torch.from_numpy(np.frombuffer(f.read(e["len_w"]), dtype=np.int8).copy().reshape(R_s, C_s)).to(self.device)
                    w = w.reshape(R_s, C_s // 64, 64)[:, :, perm_t].reshape(R_s, C_s).contiguous()
                    fmt = "i8"
                else:
                    w = torch.from_numpy(np.frombuffer(f.read(e["len_w"]), dtype=np.uint8).copy().reshape(R_s, C_s // 2)).to(self.device).contiguous()
                    fmt = "u4"
                f.seek(dbase + e["off_sc"])
                sc = torch.from_numpy(np.frombuffer(f.read(e["len_sc"]), dtype=np.float16).copy().reshape(R_s, C_s // 64)).to(
                    device=self.device, dtype=self.mat_dtype
                ).contiguous()
                b_nm = nm[:-7] + ".bias" if nm.endswith(".weight") else None
                b = read_raw(b_nm, self.mat_dtype) if (b_nm and b_nm in toc) else None
                return {"fmt": fmt, "w": w, "sc": sc, "bias": b, "R": int(R_s), "C": int(C_s)}

            self.pi0_tail_imp = read_raw("pi0_tail_importance").float().cpu().numpy()
            self.mel_filters_128 = read_raw("mel_filters_128", torch.float32)
            tik_bytes = read_raw("multilingual_tiktoken").cpu().numpy().tobytes()
            self.num_languages = int(self.arch.get("num_languages", 100))
            self.encoding = build_tiktoken_from_bytes(tik_bytes, self.num_languages)

            c1w = read_raw("encoder.conv1.weight", self.mat_dtype)
            self.conv1_w = (c1w.permute(0, 2, 1) if c1w.ndim == 3 and c1w.shape[1] == 3 else c1w).contiguous()
            self.conv1_b = read_raw("encoder.conv1.bias", self.mat_dtype)
            c2w = read_raw("encoder.conv2.weight", self.mat_dtype)
            self.conv2_w = (c2w.permute(0, 2, 1) if c2w.ndim == 3 and c2w.shape[1] == 3 else c2w).contiguous()
            self.conv2_b = read_raw("encoder.conv2.bias", self.mat_dtype)
            self.enc_pos = read_raw("encoder.positional_embedding", self.mat_dtype)
            self.enc_ln_post_w = read_raw("encoder.ln_post.weight", torch.float32)
            self.enc_ln_post_b = read_raw("encoder.ln_post.bias", torch.float32)

            self.tok_emb = read_q("decoder.token_embedding.weight")
            self.dec_pos = read_raw("decoder.positional_embedding", self.mat_dtype)
            self.dec_ln_w = read_raw("decoder.ln.weight", torch.float32)
            self.dec_ln_b = read_raw("decoder.ln.bias", torch.float32)

            self.enc_blocks = []
            for i in range(int(self.arch["n_audio_layer"])):
                p = f"encoder.blocks.{i}"
                blk: dict[str, Any] = {
                    "attn_ln_w": read_raw(f"{p}.attn_ln.weight", torch.float32),
                    "attn_ln_b": read_raw(f"{p}.attn_ln.bias", torch.float32),
                    "q": read_q(f"{p}.attn.query.weight"),
                    "k": read_q(f"{p}.attn.key.weight"),
                    "v": read_q(f"{p}.attn.value.weight"),
                    "o": read_q(f"{p}.attn.out.weight"),
                    "mlp_ln_w": read_raw(f"{p}.mlp_ln.weight", torch.float32),
                    "mlp_ln_b": read_raw(f"{p}.mlp_ln.bias", torch.float32),
                    "mlp1": read_q(f"{p}.mlp1.weight"),
                    "mlp2": read_q(f"{p}.mlp2.weight"),
                }
                qkv = _fuse_qspecs_rows([blk["q"], blk["k"], blk["v"]])
                if qkv is not None:
                    blk["qkv"] = qkv
                    del blk["q"], blk["k"], blk["v"]
                self.enc_blocks.append(blk)

            self.dec_blocks = []
            for i in range(int(self.arch["n_text_layer"])):
                p = f"decoder.blocks.{i}"
                blk = {
                    "attn_ln_w": read_raw(f"{p}.attn_ln.weight", torch.float32),
                    "attn_ln_b": read_raw(f"{p}.attn_ln.bias", torch.float32),
                    "q": read_q(f"{p}.attn.query.weight"),
                    "k": read_q(f"{p}.attn.key.weight"),
                    "v": read_q(f"{p}.attn.value.weight"),
                    "o": read_q(f"{p}.attn.out.weight"),
                    "ca_ln_w": read_raw(f"{p}.cross_attn_ln.weight", torch.float32),
                    "ca_ln_b": read_raw(f"{p}.cross_attn_ln.bias", torch.float32),
                    "ca_q": read_q(f"{p}.cross_attn.query.weight"),
                    "ca_k": read_q(f"{p}.cross_attn.key.weight"),
                    "ca_v": read_q(f"{p}.cross_attn.value.weight"),
                    "ca_o": read_q(f"{p}.cross_attn.out.weight"),
                    "mlp_ln_w": read_raw(f"{p}.mlp_ln.weight", torch.float32),
                    "mlp_ln_b": read_raw(f"{p}.mlp_ln.bias", torch.float32),
                    "mlp1": read_q(f"{p}.mlp1.weight"),
                    "mlp2": read_q(f"{p}.mlp2.weight"),
                }
                qkv = _fuse_qspecs_rows([blk["q"], blk["k"], blk["v"]])
                if qkv is not None:
                    blk["qkv"] = qkv
                    del blk["q"], blk["k"], blk["v"]
                ca_kv = _fuse_qspecs_rows([blk["ca_k"], blk["ca_v"]])
                if ca_kv is not None:
                    blk["ca_kv"] = ca_kv
                    del blk["ca_k"], blk["ca_v"]
                self.dec_blocks.append(blk)

        n_ctx = int(self.arch["n_text_ctx"])
        self.max_ctx = n_ctx
        self.n_dec = len(self.dec_blocks)
        self.d_model = int(self.arch["n_audio_state"])
        self.d_mlp = int(self.dec_blocks[0]["mlp1"]["R"])
        self.n_groups_d = self.d_model // 64
        self.block_g_d = 1 << (self.n_groups_d - 1).bit_length()
        self.n_vocab = int(self.tok_emb["R"])
        self.n_head = int(self.arch["n_audio_head"])
        self.head_dim = self.d_model // self.n_head
        self.sdpa_scale = self.head_dim ** -0.5
        self.use_triton_m1_attn = bool(self.use_triton and self.head_dim == 64)
        self.hann_win = torch.hann_window(N_FFT, periodic=True, device=self.device, dtype=torch.float32)
        self.lang_codes = list(WHISPER_LANGUAGES.keys())[: self.num_languages]
        self.lang_token_ids = [self.encoding.encode_single_token(f"<|{c}|>") for c in self.lang_codes]
        self.lang_token_ids_t = torch.tensor(self.lang_token_ids, dtype=torch.long, device=self.device)
        self.eot_id = int(self.encoding.eot_token)
        self.sot_id = int(self.encoding.encode_single_token("<|startoftranscript|>"))
        self.sot_prev_id = int(self.encoding.encode_single_token("<|startofprev|>"))
        self.sot_lm_id = int(self.encoding.encode_single_token("<|startoflm|>"))
        self.translate_id = int(self.encoding.encode_single_token("<|translate|>"))
        self.transcribe_id = int(self.encoding.encode_single_token("<|transcribe|>"))
        self.no_speech_id = int(self.encoding.encode_single_token("<|nospeech|>"))
        self.no_ts_id = int(self.encoding.encode_single_token("<|notimestamps|>"))
        self.ts_begin = int(self.encoding.encode_single_token("<|0.00|>"))
        self.suppress_mask_np = self._build_suppress_mask(int(self.tok_emb["R"]))
        self.blank_suppress_ids = list(self.encoding.encode(" ")) + [self.eot_id]

        self._zero_bias = torch.zeros((1,), dtype=self.mat_dtype, device=self.device)
        if self.is_cuda:
            self._w_scratch = torch.empty((self.d_mlp * self.d_model,), dtype=self.mat_dtype, device=self.device)
        else:
            self._w_scratch = None

        # Static decode state & scratch buffers (zero runtime allocations inside CUDA Graph)
        self.g_self_k = torch.zeros((self.n_dec, 1, self.n_head, n_ctx, self.head_dim), dtype=self.mat_dtype, device=self.device)
        self.g_self_v = torch.zeros_like(self.g_self_k)
        self._cross_cap = 0
        self.g_cross_k: torch.Tensor | None = None
        self.g_cross_v: torch.Tensor | None = None
        self.g_cross_bias: torch.Tensor | None = None
        self.g_tok = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self.g_pos = torch.zeros((1,), dtype=torch.long, device=self.device)
        self.g_nxt = torch.zeros((1,), dtype=torch.long, device=self.device)
        self.g_logits = torch.empty((1, self.n_vocab), dtype=self.mat_dtype, device=self.device)
        self.g_ar_self = torch.arange(n_ctx, dtype=torch.long, device=self.device).view(1, 1, 1, n_ctx)
        self._neg_inf_t = torch.tensor(float("-inf"), dtype=self.mat_dtype, device=self.device)
        self._zero_t = torch.tensor(0.0, dtype=self.mat_dtype, device=self.device)

        self._m1_x = torch.empty((self.d_model,), dtype=self.mat_dtype, device=self.device)
        self._m1_hrot = torch.empty((self.d_model,), dtype=self.mat_dtype, device=self.device)
        self._m1_qkv = torch.empty((3 * self.d_model,), dtype=self.mat_dtype, device=self.device)
        self._m1_proj = torch.empty((self.d_model,), dtype=self.mat_dtype, device=self.device)
        self._m1_mlp = torch.empty((self.d_mlp,), dtype=self.mat_dtype, device=self.device)
        self._m1_mlp_rot = torch.empty((self.d_mlp,), dtype=self.mat_dtype, device=self.device)
        self._m1_ca_po = torch.empty((self.n_head, CROSS_N_SPLITS, self.head_dim), dtype=torch.float32, device=self.device)
        self._m1_ca_pm = torch.empty((self.n_head, CROSS_N_SPLITS), dtype=torch.float32, device=self.device)
        self._m1_ca_pl = torch.empty((self.n_head, CROSS_N_SPLITS), dtype=torch.float32, device=self.device)
        self._decode_graphs: dict[int, Any] = {}

        if self.is_cuda:
            torch.cuda.synchronize()
        self.load_s = round(time.perf_counter() - t0, 3)

    def _rot64(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_triton:
            x_c = x.to(self.mat_dtype).contiguous()
            y = torch.empty_like(x_c)
            ng = x_c.numel() // 64
            bg = 16 if ng >= 16 else 4
            _fused_gelu_fwht64_kernel[(triton.cdiv(ng, bg),)](x_c, y, ng, APPLY_GELU=0, BLOCK_G=bg, num_warps=4)
            return y
        return torch.matmul(x.reshape(-1, 64), self.H64).reshape(x.shape)

    def _gelu_rot64(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        if self.use_triton:
            x_c = x.contiguous()
            y = out if out is not None else torch.empty_like(x_c)
            ng = x_c.numel() // 64
            bg = 16 if ng >= 16 else 4
            _fused_gelu_fwht64_kernel[(triton.cdiv(ng, bg),)](x_c, y, ng, APPLY_GELU=1, BLOCK_G=bg, num_warps=4)
            return y
        y = torch.matmul(F.gelu(x).reshape(-1, 64), self.H64).reshape(x.shape)
        if out is not None:
            out.copy_(y)
            return out
        return y

    def _ln_rot64(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        b: torch.Tensor,
        res: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Optional residual add (`x = x + res`), FP32 LayerNorm, and FWHT-64 + Planar-32 perm in one kernel."""
        if self.use_triton:
            x_c = x.contiguous()
            res_c = res.contiguous() if res is not None else x_c
            M = x_c.numel() // self.d_model
            y = out if out is not None else torch.empty_like(x_c)
            _fused_ln_fwht64_kernel[(M,)](
                x_c, res_c, w, b, y,
                D=self.d_model, BLOCK_G=self.block_g_d,
                HAS_RES=1 if res is not None else 0,
                num_warps=4,
            )
            return x_c, y
        if res is not None:
            x = x + res
        h = F.layer_norm(x.float(), (x.shape[-1],), w, b, eps=1e-5).to(x.dtype)
        y = torch.matmul(h.reshape(-1, 64), self.H64).reshape(x.shape)
        if out is not None:
            out.copy_(y)
            return x, out
        return x, y

    @staticmethod
    def _ln(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x.float(), (x.shape[-1],), w, b, eps=1e-5).to(x.dtype)

    def _dequant_fallback(self, qspec: dict[str, Any], row_slice: slice | torch.Tensor | None = None) -> torch.Tensor:
        w = qspec["w"] if row_slice is None else qspec["w"][row_slice]
        sc = qspec["sc"] if row_slice is None else qspec["sc"][row_slice]
        R = int(w.shape[0])
        if qspec["fmt"] == "i8":
            C = int(w.shape[1])
            sc_s = (sc * (1.0 / 127.0)).unsqueeze(-1)
            return (w.to(self.mat_dtype).reshape(R, C // 64, 64) * sc_s).reshape(R, C)
        C = int(w.shape[1]) * 2
        pairs = self.lut256[w.to(torch.int32)].reshape(R, C // 64, 32, 2).permute(0, 1, 3, 2).reshape(R, C // 64, 64)
        return (pairs * sc.unsqueeze(-1)).reshape(R, C)

    def _triton_dequant_into(self, qspec: dict[str, Any]) -> torch.Tensor:
        R, C = qspec["R"], qspec["C"]
        n_groups_tot = R * (C // 64)
        out = self._w_scratch[: R * C].view(R, C)
        grid = (triton.cdiv(n_groups_tot, 32),)
        if qspec["fmt"] == "i8":
            _i8_planar32_deq_kernel[grid](qspec["w"], qspec["sc"], out, n_groups_tot, BLOCK_G=32, num_warps=8)
        else:
            _u4_planar32_deq_kernel[grid](qspec["w"], qspec["sc"], self.lut_f32, out, n_groups_tot, BLOCK_G=32, num_warps=8)
        return out

    def _gemv_into(self, xr_1d: torch.Tensor, qspec: dict[str, Any], out_1d: torch.Tensor, add_bias: bool = True) -> torch.Tensor:
        R, C = qspec["R"], qspec["C"]
        bias = qspec["bias"] if add_bias else None
        if self.use_triton:
            n_g = C // 64
            b_ptr = bias if bias is not None else self._zero_bias
            has_b = 1 if bias is not None else 0
            if qspec["fmt"] == "i8":
                br, gs, nw = _pick_i8_gemv_cfg(R, C)
                _s255_planar32_gemv_kernel[(triton.cdiv(R, br),)](
                    xr_1d, qspec["w"], qspec["sc"], b_ptr, out_1d,
                    R, K=C, N_GROUPS=n_g, BLOCK_R=br, G_STEP=gs, HAS_BIAS=has_b, num_warps=nw,
                )
            else:
                br, gs, nw = _pick_u4_gemv_cfg(R, C)
                _s63_planar32_gemv_kernel[(triton.cdiv(R, br),)](
                    xr_1d, qspec["w"], qspec["sc"], self.lut_f32, b_ptr, out_1d,
                    R, K=C, N_GROUPS=n_g, BLOCK_R=br, G_STEP=gs, HAS_BIAS=has_b, num_warps=nw,
                )
            return out_1d
        y = self.linear(xr_1d.view(1, C), qspec, add_bias=add_bias, pre_rotated=True).view(-1)
        out_1d.copy_(y)
        return out_1d

    @torch.no_grad()
    def linear(self, x: torch.Tensor, qspec: dict[str, Any], add_bias: bool = True, pre_rotated: bool = False) -> torch.Tensor:
        orig = x.shape
        C = int(orig[-1])
        M = int(x.numel() // C)
        x2d = x.reshape(M, C).to(self.mat_dtype)
        xr = x2d.contiguous() if pre_rotated else self._rot64(x2d).contiguous()
        R = qspec["R"]
        bias = qspec["bias"] if add_bias else None

        if self.use_triton:
            if M == 1:
                y = torch.empty((R,), dtype=self.mat_dtype, device=self.device)
                self._gemv_into(xr.view(-1), qspec, y, add_bias=add_bias)
                return y.reshape(*orig[:-1], R)
            if R * C <= self._w_scratch.numel():
                w_fp = self._triton_dequant_into(qspec)
                return F.linear(xr, w_fp, bias=bias).reshape(*orig[:-1], R)

        chunk_r = 8192
        if R <= chunk_r:
            y = F.linear(xr, self._dequant_fallback(qspec), bias=bias)
        else:
            parts = [torch.matmul(xr, self._dequant_fallback(qspec, slice(r0, min(R, r0 + chunk_r))).T) for r0 in range(0, R, chunk_r)]
            y = torch.cat(parts, dim=-1)
            if bias is not None:
                y = y + bias
        return y.reshape(*orig[:-1], R)

    def _build_suppress_mask(self, vocab_size: int) -> np.ndarray:
        symbols = list('"#()*+/:;<=>@[\\]^_`{|}~「」『』')
        symbols += "<< >> <<< >>> -- --- -( -[ (' (\" (( )) ((( ))) [[ ]] {{ }} ♪♪ ♪♪♪".split()
        misc = set("♩♪♫♬♭♮♯")
        suppress = {self.encoding.encode(" -")[0], self.encoding.encode(" '")[0]}
        for sym in symbols + list(misc):
            for toks in (self.encoding.encode(sym), self.encoding.encode(" " + sym)):
                if len(toks) == 1 or sym in misc:
                    suppress.add(int(toks[0]))
        suppress.update([
            self.transcribe_id,
            self.translate_id,
            self.sot_id,
            self.sot_prev_id,
            self.sot_lm_id,
            self.no_speech_id,
        ])
        mask = np.zeros(vocab_size, dtype=np.float32)
        for tid in suppress:
            if 0 <= tid < vocab_size:
                mask[tid] = -np.inf
        return mask

    def embed_lookup(self, token_ids: torch.Tensor) -> torch.Tensor:
        flat = token_ids.reshape(-1)
        rot = self._dequant_fallback(self.tok_emb, flat)
        return torch.matmul(rot.reshape(-1, 64), self.H64_unrot).reshape(*token_ids.shape, self.d_model)

    @torch.no_grad()
    def log_mel_from_waveform(self, wav_np: np.ndarray) -> tuple[torch.Tensor, int]:
        if wav_np.shape[0] < (N_FFT // 2 + 1):
            wav_np = np.pad(wav_np, (0, (N_FFT // 2 + 1) - wav_np.shape[0]))
        wav = torch.from_numpy(wav_np).to(device=self.device, dtype=torch.float32)
        n_act = min(1500, int(wav.shape[0] // (HOP_LENGTH * 2)) + 1)
        st = torch.stft(wav, n_fft=N_FFT, hop_length=HOP_LENGTH, window=self.hann_win, center=True, pad_mode="reflect", return_complex=True)
        mags = st[:, :-1].abs().pow(2.0).T
        mel_spec = torch.matmul(mags, self.mel_filters_128.T)
        log_spec = torch.clamp(mel_spec, min=1e-10).log10()
        log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
        log_spec = (log_spec + 4.0) / 4.0
        if log_spec.shape[0] >= 3000:
            mel_full = log_spec[:3000]
        else:
            mel_full = F.pad(log_spec, (0, 0, 0, 3000 - log_spec.shape[0]))
        return mel_full.unsqueeze(0).to(self.mat_dtype), n_act

    @torch.no_grad()
    def log_mel_full_waveform(self, wav_np: np.ndarray) -> tuple[torch.Tensor, int]:
        """Compute full global log-Mel spectrogram padded with 30s trailing silence for Whisper seek loop."""
        wav = torch.from_numpy(wav_np).to(device=self.device, dtype=torch.float32)
        wav = F.pad(wav, (0, CHUNK_SAMPLES))
        st = torch.stft(wav, n_fft=N_FFT, hop_length=HOP_LENGTH, window=self.hann_win, center=True, pad_mode="reflect", return_complex=True)
        mags = st[:, :-1].abs().pow(2.0).T
        mel_spec = torch.matmul(mags, self.mel_filters_128.T)
        log_spec = torch.clamp(mel_spec, min=1e-10).log10()
        log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
        log_spec = ((log_spec + 4.0) / 4.0).to(self.mat_dtype)
        content_frames = max(0, int(log_spec.shape[0]) - 3000)
        return log_spec, content_frames

    @torch.no_grad()
    def log_mel_from_audio(self, audio: str | Path | np.ndarray | torch.Tensor) -> tuple[torch.Tensor, int]:
        return self.log_mel_from_waveform(load_audio_mono_16k_np(audio))

    def _enc_mha(self, x_rot: torch.Tensor, blk: dict[str, Any], mask: torch.Tensor | None = None) -> torch.Tensor:
        nh, hd = self.n_head, self.head_dim
        if "qkv" in blk:
            q, k, v = self.linear(x_rot, blk["qkv"], pre_rotated=True).split(self.d_model, dim=-1)
        else:
            q = self.linear(x_rot, blk["q"], pre_rotated=True)
            k = self.linear(x_rot, blk["k"], add_bias=False, pre_rotated=True)
            v = self.linear(x_rot, blk["v"], pre_rotated=True)
        B, n_ctx, _ = q.shape
        q_h = q.reshape(B, n_ctx, nh, hd).permute(0, 2, 1, 3)
        k_h = k.reshape(B, n_ctx, nh, hd).permute(0, 2, 1, 3)
        v_h = v.reshape(B, n_ctx, nh, hd).permute(0, 2, 1, 3)
        out = F.scaled_dot_product_attention(q_h, k_h, v_h, attn_mask=mask, scale=self.sdpa_scale)
        out = out.permute(0, 2, 1, 3).reshape(B, n_ctx, self.d_model)
        return self.linear(out, blk["o"])

    @torch.no_grad()
    def _encode_compact(self, mel_full: torch.Tensor, n_act: int | None = None, pi0: bool = True, ka: int = 96, kg: int = 48) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        use_pi0 = False
        if pi0 and n_act is not None:
            n_win = min(1500, n_act + 64)
            if 1500 - n_win > (ka + kg):
                use_pi0 = True

        if not use_pi0:
            x = F.gelu(F.conv1d(mel_full.permute(0, 2, 1), self.conv1_w, self.conv1_b, stride=1, padding=1))
            x = F.gelu(F.conv1d(x, self.conv2_w, self.conv2_b, stride=2, padding=1)).permute(0, 2, 1)
            x = x + self.enc_pos.unsqueeze(0)
            mask = None
            rmap = None
        else:
            mel_act = mel_full[:, : n_win * 2, :].permute(0, 2, 1)
            x_act = F.gelu(F.conv1d(mel_act, self.conv1_w, self.conv1_b, stride=1, padding=1))
            x_act = F.gelu(F.conv1d(x_act, self.conv2_w, self.conv2_b, stride=2, padding=1)).permute(0, 2, 1)
            x_act = x_act + self.enc_pos[:n_win].unsqueeze(0)

            tail_scores = self.pi0_tail_imp[n_win:]
            top_rel = np.argsort(tail_scores)[::-1][:ka]
            anchor_pos = np.sort(top_rel + n_win)
            anchor_set = set(anchor_pos.tolist())
            rem_pos = np.array([p for p in range(n_win, 1500) if p not in anchor_set], dtype=np.int32)
            chunks = np.array_split(rem_pos, kg)
            grid_pos, grid_mults = [], []
            rm = np.zeros(1500, dtype=np.int64)
            rm[:n_win] = np.arange(n_win, dtype=np.int64)
            for idx_a, p in enumerate(anchor_pos):
                rm[p] = n_win + idx_a
            for ch in chunks:
                if len(ch) == 0:
                    continue
                grid_pos.append(int(ch[len(ch) // 2]))
                grid_mults.append(float(len(ch)))
                for p in ch:
                    rm[p] = n_win + len(anchor_pos) + len(grid_pos) - 1
            all_tail_pos = np.concatenate([anchor_pos, np.array(grid_pos, dtype=np.int64)])
            all_tail_mults = np.concatenate([np.ones(len(anchor_pos), dtype=np.float32), np.array(grid_mults, dtype=np.float32)])
            n_tot = n_win + len(all_tail_pos)
            log_m = torch.zeros((1, 1, 1, n_tot), device=self.device, dtype=self.mat_dtype)
            log_m[0, 0, 0, n_win:] = torch.from_numpy(np.log(all_tail_mults).astype(np.float32)).to(device=self.device, dtype=self.mat_dtype)

            mel_sil = mel_full[:, -4:, :].permute(0, 2, 1)
            x_sil = F.gelu(F.conv1d(mel_sil, self.conv1_w, self.conv1_b, stride=1, padding=1))
            x_sil = F.gelu(F.conv1d(x_sil, self.conv2_w, self.conv2_b, stride=2, padding=1)).permute(0, 2, 1)[:, -1:, :]
            x_sil = x_sil + self.enc_pos[torch.from_numpy(all_tail_pos).to(device=self.device, dtype=torch.long)].unsqueeze(0)
            x = torch.cat([x_act, x_sil], dim=1)
            mask = log_m
            rmap = torch.from_numpy(rm).to(device=self.device, dtype=torch.long)

        x = x.contiguous()
        pending_res: torch.Tensor | None = None
        for blk in self.enc_blocks:
            x, h_rot = self._ln_rot64(x, blk["attn_ln_w"], blk["attn_ln_b"], res=pending_res)
            ao = self._enc_mha(h_rot, blk, mask=mask)
            x, m_rot = self._ln_rot64(x, blk["mlp_ln_w"], blk["mlp_ln_b"], res=ao)
            m1_rot = self._gelu_rot64(self.linear(m_rot, blk["mlp1"], pre_rotated=True))
            pending_res = self.linear(m1_rot, blk["mlp2"], pre_rotated=True)
        if pending_res is not None:
            x = x + pending_res
        x = self._ln(x, self.enc_ln_post_w, self.enc_ln_post_b)
        return x, mask, rmap

    @torch.no_grad()
    def encode(self, mel_full: torch.Tensor, n_act: int | None = None, pi0: bool = True, ka: int = 96, kg: int = 48) -> torch.Tensor:
        x, _, rmap = self._encode_compact(mel_full, n_act=n_act, pi0=pi0, ka=ka, kg=kg)
        if rmap is not None:
            x = x[:, rmap, :]
        return x

    def _ensure_cross_pool(self, n_enc: int) -> int:
        cap = 512 if n_enc <= 512 else (1024 if n_enc <= 1024 else 1500)
        if cap > self._cross_cap:
            self._decode_graphs.clear()
            self._cross_cap = cap
            self.g_cross_k = torch.zeros((self.n_dec, 1, self.n_head, cap, self.head_dim), dtype=self.mat_dtype, device=self.device)
            self.g_cross_v = torch.zeros_like(self.g_cross_k)
            self.g_cross_bias = torch.zeros((1, 1, 1, cap), dtype=self.mat_dtype, device=self.device)
        return self._cross_cap

    def _m1_step_body(self, cap: int) -> None:
        pos_i = self.g_pos
        if self.use_triton_m1_attn and self.tok_emb["fmt"] == "u4":
            _embed_u4_add_pos_kernel[(1,)](
                self.g_tok, pos_i, self.tok_emb["w"], self.tok_emb["sc"], self.lut_f32, self.dec_pos, self._m1_x,
                D=self.d_model, N_GROUPS=self.n_groups_d, BLOCK_G=self.block_g_d, num_warps=4,
            )
            cbias_1d = self.g_cross_bias.view(-1)
            pending_res: torch.Tensor | None = None
            for i, blk in enumerate(self.dec_blocks):
                _, _ = self._ln_rot64(self._m1_x, blk["attn_ln_w"], blk["attn_ln_b"], res=pending_res, out=self._m1_hrot)
                if "qkv" in blk:
                    self._gemv_into(self._m1_hrot, blk["qkv"], self._m1_qkv)
                else:
                    self._gemv_into(self._m1_hrot, blk["q"], self._m1_qkv[: self.d_model])
                    self._gemv_into(self._m1_hrot, blk["k"], self._m1_qkv[self.d_model : 2 * self.d_model], add_bias=False)
                    self._gemv_into(self._m1_hrot, blk["v"], self._m1_qkv[2 * self.d_model :])
                _fused_m1_self_attn_fwht_kernel[(self.n_head,)](
                    self._m1_qkv, self.g_self_k[i], self.g_self_v[i], pos_i, self._m1_hrot,
                    self.sdpa_scale, D_MODEL=self.d_model, N_CTX=self.max_ctx, BLOCK_N=32, num_warps=2,
                )
                self._gemv_into(self._m1_hrot, blk["o"], self._m1_proj)

                _, _ = self._ln_rot64(self._m1_x, blk["ca_ln_w"], blk["ca_ln_b"], res=self._m1_proj, out=self._m1_hrot)
                self._gemv_into(self._m1_hrot, blk["ca_q"], self._m1_proj)
                _m1_cross_attn_split_kernel[(self.n_head, CROSS_N_SPLITS)](
                    self._m1_proj, self.g_cross_k[i], self.g_cross_v[i], cbias_1d,
                    self._m1_ca_po, self._m1_ca_pm, self._m1_ca_pl,
                    self.sdpa_scale, CAP=cap, N_SPLITS=CROSS_N_SPLITS, BLOCK_N=64, num_warps=2,
                )
                _m1_cross_attn_reduce_fwht_kernel[(self.n_head,)](
                    self._m1_ca_po, self._m1_ca_pm, self._m1_ca_pl, self._m1_hrot,
                    N_SPLITS=CROSS_N_SPLITS, num_warps=2,
                )
                self._gemv_into(self._m1_hrot, blk["ca_o"], self._m1_proj)

                _, _ = self._ln_rot64(self._m1_x, blk["mlp_ln_w"], blk["mlp_ln_b"], res=self._m1_proj, out=self._m1_hrot)
                self._gemv_into(self._m1_hrot, blk["mlp1"], self._m1_mlp)
                self._gelu_rot64(self._m1_mlp, out=self._m1_mlp_rot)
                self._gemv_into(self._m1_mlp_rot, blk["mlp2"], self._m1_proj)
                pending_res = self._m1_proj

            _, _ = self._ln_rot64(self._m1_x, self.dec_ln_w, self.dec_ln_b, res=pending_res, out=self._m1_hrot)
            self._gemv_into(self._m1_hrot, self.tok_emb, self.g_logits.view(-1), add_bias=False)
            self.g_nxt.copy_(torch.argmax(self.g_logits.float(), dim=-1))
            return

        # Portable PyTorch fallback (CPU / Apple MPS / Windows CUDA without Triton)
        nh, hd = self.n_head, self.head_dim
        x = self.embed_lookup(self.g_tok) + self.dec_pos.index_select(0, pos_i).unsqueeze(0)
        self_bias = torch.where(self.g_ar_self <= pos_i.view(1, 1, 1, 1), self._zero_t, self._neg_inf_t)
        cbias = self.g_cross_bias
        for i, blk in enumerate(self.dec_blocks):
            h = self._ln(x, blk["attn_ln_w"], blk["attn_ln_b"])
            hr = self._rot64(h.to(self.mat_dtype))
            if "qkv" in blk:
                q, k, v = self.linear(hr, blk["qkv"], pre_rotated=True).split(self.d_model, dim=-1)
            else:
                q = self.linear(hr, blk["q"], pre_rotated=True)
                k = self.linear(hr, blk["k"], add_bias=False, pre_rotated=True)
                v = self.linear(hr, blk["v"], pre_rotated=True)
            k_h = k.reshape(1, 1, nh, hd).permute(0, 2, 1, 3)
            v_h = v.reshape(1, 1, nh, hd).permute(0, 2, 1, 3)
            self.g_self_k[i].index_copy_(2, pos_i, k_h)
            self.g_self_v[i].index_copy_(2, pos_i, v_h)
            q_h = q.reshape(1, 1, nh, hd).permute(0, 2, 1, 3)
            out = F.scaled_dot_product_attention(q_h, self.g_self_k[i], self.g_self_v[i], attn_mask=self_bias, scale=self.sdpa_scale)
            x = x + self.linear(out.permute(0, 2, 1, 3).reshape(1, 1, self.d_model), blk["o"])

            hc = self._ln(x, blk["ca_ln_w"], blk["ca_ln_b"])
            qc = self.linear(hc, blk["ca_q"]).reshape(1, 1, nh, hd).permute(0, 2, 1, 3)
            cout = F.scaled_dot_product_attention(qc, self.g_cross_k[i], self.g_cross_v[i], attn_mask=cbias, scale=self.sdpa_scale)
            x = x + self.linear(cout.permute(0, 2, 1, 3).reshape(1, 1, self.d_model), blk["ca_o"])

            m = self._ln(x, blk["mlp_ln_w"], blk["mlp_ln_b"])
            x = x + self.linear(F.gelu(self.linear(m, blk["mlp1"])), blk["mlp2"])

        x = self._ln(x, self.dec_ln_w, self.dec_ln_b)
        logits = self.linear(x, self.tok_emb, add_bias=False).reshape(1, self.n_vocab)
        self.g_logits.copy_(logits)
        self.g_nxt.copy_(torch.argmax(logits.float(), dim=-1))

    def _run_m1_step(self, cap: int) -> None:
        if not self.use_cudagraph:
            self._m1_step_body(cap)
            return
        g = self._decode_graphs.get(cap)
        if g is None:
            self.g_tok.zero_()
            self.g_pos.zero_()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    self._m1_step_body(cap)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._m1_step_body(cap)
            self._decode_graphs[cap] = g
            self.g_self_k.zero_()
            self.g_self_v.zero_()
        g.replay()

    @torch.no_grad()
    def _prepare_cross_kv(self, xa: torch.Tensor, cross_log_m: torch.Tensor | None = None) -> int:
        n_enc = int(xa.shape[1])
        cap = self._ensure_cross_pool(n_enc)
        if self.use_cudagraph and cap not in self._decode_graphs:
            self.g_cross_bias.zero_()
            self._run_m1_step(cap)

        nh, hd = self.n_head, self.head_dim
        xa_rot = self._rot64(xa.to(self.mat_dtype))
        self.g_self_k.zero_()
        self.g_self_v.zero_()
        if cross_log_m is not None:
            self.g_cross_bias[:, :, :, :n_enc].copy_(cross_log_m)
        else:
            self.g_cross_bias[:, :, :, :n_enc].zero_()
        if n_enc < cap:
            self.g_cross_k[:, :, :, n_enc:, :].zero_()
            self.g_cross_v[:, :, :, n_enc:, :].zero_()
            self.g_cross_bias[:, :, :, n_enc:].fill_(float("-inf"))

        for i, blk in enumerate(self.dec_blocks):
            if "ca_kv" in blk:
                k, v = self.linear(xa_rot, blk["ca_kv"], pre_rotated=True).split(self.d_model, dim=-1)
            else:
                k = self.linear(xa_rot, blk["ca_k"], add_bias=False, pre_rotated=True)
                v = self.linear(xa_rot, blk["ca_v"], pre_rotated=True)
            self.g_cross_k[i, :, :, :n_enc, :].copy_(k.reshape(1, n_enc, nh, hd).permute(0, 2, 1, 3))
            self.g_cross_v[i, :, :, :n_enc, :].copy_(v.reshape(1, n_enc, nh, hd).permute(0, 2, 1, 3))
        return cap

    @torch.no_grad()
    def detect_language(self, af: torch.Tensor, cross_log_m: torch.Tensor | None = None) -> tuple[str, float]:
        sot = self.encoding.encode_single_token("<|startoftranscript|>")
        cap = self._prepare_cross_kv(af, cross_log_m=cross_log_m)
        self.g_tok.fill_(sot)
        self.g_pos.fill_(0)
        self._run_m1_step(cap)
        probs = torch.softmax(self.g_logits[0, self.lang_token_ids_t].float(), dim=-1)
        best_idx = int(torch.argmax(probs).item())
        return self.lang_codes[best_idx], round(float(probs[best_idx].item()), 4)

    @staticmethod
    def _logsumexp_np(x: np.ndarray) -> float:
        m = float(np.max(x))
        if not math.isfinite(m):
            return -float("inf")
        return m + float(np.log(np.sum(np.exp(x - m))))

    def _apply_whisper_filters(
        self,
        logits_np: np.ndarray,
        gen: list[int],
        with_timestamps: bool,
        max_initial_ts_idx: int | None = 50,
    ) -> np.ndarray:
        out = logits_np.astype(np.float32, copy=True)
        if len(gen) == 0:
            for bid in self.blank_suppress_ids:
                if 0 <= bid < len(out):
                    out[bid] = -np.inf
        out += self.suppress_mask_np[: len(out)]
        if not with_timestamps:
            return out

        mask = np.zeros_like(out)
        mask[self.no_ts_id] = -np.inf
        last_was_ts = len(gen) >= 1 and gen[-1] >= self.ts_begin
        penultimate_was_ts = len(gen) < 2 or gen[-2] >= self.ts_begin
        if last_was_ts:
            if penultimate_was_ts:
                mask[self.ts_begin :] = -np.inf
            else:
                mask[: self.eot_id] = -np.inf

        ts_seen = [v for v in gen if v > self.ts_begin]
        if ts_seen:
            last_ts = ts_seen[-1] + (1 if penultimate_was_ts else 0)
            mask[self.ts_begin : last_ts] = -np.inf

        if len(gen) == 0:
            mask[: self.ts_begin] = -np.inf
            if max_initial_ts_idx is not None:
                last_allowed = self.ts_begin + max_initial_ts_idx
                if last_allowed + 1 < len(mask):
                    mask[last_allowed + 1 :] = -np.inf

        lse = self._logsumexp_np(out)
        if math.isfinite(lse):
            ts_lse = self._logsumexp_np(out[self.ts_begin :] - lse)
            max_txt = float(np.max(out[: self.ts_begin] - lse))
            if ts_lse > max_txt:
                mask[: self.ts_begin] = -np.inf
        return out + mask

    @torch.no_grad()
    def _decode_window_whisper(
        self,
        cap: int,
        lang_code: str | None,
        task: str,
        max_tok: int,
        with_timestamps: bool = True,
        temperature: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> tuple[dict[str, Any], str, float]:
        self.g_self_k.zero_()
        self.g_self_v.zero_()
        lang_prob = 1.0

        self.g_tok.fill_(self.sot_id)
        self.g_pos.fill_(0)
        self._run_m1_step(cap)

        sot_probs = torch.softmax(self.g_logits[0].float(), dim=-1)
        no_speech_prob = float(sot_probs[self.no_speech_id].item())

        if lang_code is None:
            probs = torch.softmax(self.g_logits[0, self.lang_token_ids_t].float(), dim=-1)
            best_idx = int(torch.argmax(probs).item())
            lang_code = self.lang_codes[best_idx]
            lang_prob = round(float(probs[best_idx].item()), 4)

        lang_id = self.encoding.encode_single_token(f"<|{lang_code}|>")
        task_id = self.encoding.encode_single_token(f"<|{task}|>")
        prompt_tail = (lang_id, task_id) if with_timestamps else (lang_id, task_id, self.no_ts_id)
        for idx_p, tid in enumerate(prompt_tail, start=1):
            self.g_tok.fill_(tid)
            self.g_pos.fill_(idx_p)
            self._run_m1_step(cap)

        pos_base = 1 + len(prompt_tail)
        limit = min(max(1, int(max_tok)), self.max_ctx - pos_base - 1)
        gen: list[int] = []
        sum_logprobs = 0.0
        for step in range(limit):
            raw_np = self.g_logits[0].float().detach().cpu().numpy()
            filtered = self._apply_whisper_filters(raw_np, gen, with_timestamps=with_timestamps)
            if not math.isfinite(float(np.max(filtered))):
                gen.append(self.eot_id)
                break
            lse = self._logsumexp_np(filtered)
            if temperature <= 0.0:
                nxt = int(np.argmax(filtered))
            else:
                scaled = filtered / float(temperature)
                m = float(np.max(scaled))
                if not math.isfinite(m):
                    nxt = int(np.argmax(filtered))
                else:
                    probs = np.exp(scaled - m)
                    probs = probs / float(np.sum(probs))
                    nxt = int(rng.choice(len(probs), p=probs)) if rng is not None else int(np.random.choice(len(probs), p=probs))

            if math.isfinite(lse) and math.isfinite(float(filtered[nxt])):
                sum_logprobs += float(filtered[nxt]) - lse
            gen.append(nxt)
            if nxt == self.eot_id:
                break
            self.g_tok.fill_(nxt)
            self.g_pos.fill_(pos_base + step)
            self._run_m1_step(cap)

        tok_no_eot = gen[:-1] if (gen and gen[-1] == self.eot_id) else gen
        text = self.encoding.decode([t for t in tok_no_eot if t < self.eot_id]).strip()
        raw_bytes = text.encode("utf-8")
        comp_ratio = (len(raw_bytes) / len(zlib.compress(raw_bytes))) if raw_bytes else 0.0
        avg_logprob = sum_logprobs / float(len(tok_no_eot) + 1)
        return (
            {
                "text": text,
                "tokens": tok_no_eot,
                "gen_ids": gen,
                "avg_logprob": avg_logprob,
                "compression_ratio": comp_ratio,
                "no_speech_prob": no_speech_prob,
            },
            lang_code,
            lang_prob,
        )

    @torch.no_grad()
    def _decode_with_fallback(
        self,
        af: torch.Tensor,
        lang_code: str | None,
        task: str,
        max_tok: int,
        cross_log_m: torch.Tensor | None = None,
        temperatures: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
    ) -> tuple[dict[str, Any], str, float]:
        cap = self._prepare_cross_kv(af, cross_log_m=cross_log_m)
        rng = np.random.default_rng(0)
        res: dict[str, Any] = {}
        det_lang = lang_code or "en"
        det_prob = 1.0
        for temp in temperatures:
            res, det_lang, det_prob = self._decode_window_whisper(
                cap, lang_code, task=task, max_tok=max_tok,
                with_timestamps=True, temperature=temp, rng=rng,
            )
            lang_code = det_lang
            needs_fb = False
            if res["compression_ratio"] > 2.4:
                needs_fb = True
            if res["avg_logprob"] < -1.0:
                needs_fb = True
            if res["no_speech_prob"] > 0.6:
                needs_fb = False
            if not needs_fb:
                break
        return res, det_lang, det_prob

    @torch.no_grad()
    def transcribe(
        self,
        audio: str | Path | np.ndarray | torch.Tensor,
        language: str | None = "auto",
        task: str = "transcribe",
        pi0: bool = True,
        max_tok: int = 224,
        experimental_silence_split: bool = False,
        without_timestamps: bool = False,
    ) -> dict[str, Any]:
        wav_np = load_audio_mono_16k_np(audio)
        duration_s = round(len(wav_np) / float(SAMPLE_RATE), 3)
        lang_code = normalize_language(language)
        lang_prob = 1.0

        tot_enc_ms = 0.0
        tot_dec_ms = 0.0
        all_ids: list[int] = []
        segments: list[dict[str, Any]] = []

        if experimental_silence_split:
            spans = split_audio_30s(wav_np, experimental_silence_split=True)
            for s_idx, e_idx in spans:
                chunk = wav_np[s_idx:e_idx]
                if len(spans) > 1 and float(np.sqrt(np.mean(chunk * chunk) + 1e-12)) < 1e-4:
                    continue
                mel, n_act = self.log_mel_from_waveform(chunk)
                t0 = time.perf_counter()
                af, cross_log_m, _ = self._encode_compact(mel, n_act=n_act, pi0=pi0)
                if self.is_cuda:
                    torch.cuda.synchronize()
                tot_enc_ms += (time.perf_counter() - t0) * 1000.0
                t1 = time.perf_counter()
                cap = self._prepare_cross_kv(af, cross_log_m=cross_log_m)
                res_w, det_lang, det_prob = self._decode_window_whisper(
                    cap, lang_code, task=task, max_tok=max_tok, with_timestamps=False, temperature=0.0,
                )
                if lang_code is None:
                    lang_code, lang_prob = det_lang, det_prob
                if self.is_cuda:
                    torch.cuda.synchronize()
                tot_dec_ms += (time.perf_counter() - t1) * 1000.0
                all_ids.extend(res_w["gen_ids"])
                if res_w["text"]:
                    segments.append({
                        "start": round(s_idx / float(SAMPLE_RATE), 2),
                        "end": round(e_idx / float(SAMPLE_RATE), 2),
                        "text": res_w["text"],
                    })
        else:
            mel_all, content_frames = self.log_mel_full_waveform(wav_np)
            n_frames = 3000
            input_stride = 2
            time_precision = 0.02
            seek = 0
            last_ended_eot = False
            while seek < content_frames:
                if seek > 0 and (content_frames - seek) < 20:
                    break
                time_offset = float(seek * HOP_LENGTH / SAMPLE_RATE)
                segment_size = min(n_frames, content_frames - seek)
                segment_duration = float(segment_size * HOP_LENGTH / SAMPLE_RATE)
                mel_slice = mel_all[seek : seek + segment_size]
                if mel_slice.shape[0] < n_frames:
                    mel_slice = F.pad(mel_slice, (0, 0, 0, n_frames - mel_slice.shape[0]))
                mel_seg = mel_slice.unsqueeze(0)
                n_act = min(1500, segment_size // 2 + 1)

                t0 = time.perf_counter()
                af, cross_log_m, _ = self._encode_compact(mel_seg, n_act=n_act, pi0=pi0)
                if self.is_cuda:
                    torch.cuda.synchronize()
                tot_enc_ms += (time.perf_counter() - t0) * 1000.0

                t1 = time.perf_counter()
                if without_timestamps:
                    cap = self._prepare_cross_kv(af, cross_log_m=cross_log_m)
                    res_w, det_lang, det_prob = self._decode_window_whisper(
                        cap, lang_code, task=task, max_tok=max_tok, with_timestamps=False, temperature=0.0,
                    )
                    if lang_code is None:
                        lang_code, lang_prob = det_lang, det_prob
                    if self.is_cuda:
                        torch.cuda.synchronize()
                    tot_dec_ms += (time.perf_counter() - t1) * 1000.0
                    all_ids.extend(res_w["gen_ids"])
                    if res_w["text"]:
                        segments.append({
                            "start": round(time_offset, 2),
                            "end": round(time_offset + segment_duration, 2),
                            "text": res_w["text"],
                        })
                    seek += segment_size
                    continue

                res_w, det_lang, det_prob = self._decode_with_fallback(
                    af, lang_code, task=task, max_tok=max_tok, cross_log_m=cross_log_m,
                )
                if lang_code is None:
                    lang_code, lang_prob = det_lang, det_prob
                if self.is_cuda:
                    torch.cuda.synchronize()
                tot_dec_ms += (time.perf_counter() - t1) * 1000.0

                if res_w["no_speech_prob"] > 0.6 and res_w["avg_logprob"] <= -1.0:
                    seek += segment_size
                    continue

                toks = res_w["tokens"]
                ended_eot = bool(res_w["gen_ids"] and res_w["gen_ids"][-1] == self.eot_id)
                last_ended_eot = ended_eot
                if not toks:
                    if ended_eot:
                        all_ids.append(self.eot_id)
                    seek += segment_size
                    continue

                ts_flags = [t >= self.ts_begin for t in toks]
                single_ts_ending = len(ts_flags) >= 2 and ts_flags[-2:] == [False, True]
                consecutive = [i + 1 for i in range(len(ts_flags) - 1) if ts_flags[i] and ts_flags[i + 1]]

                if consecutive:
                    slices = list(consecutive)
                    if single_ts_ending:
                        slices.append(len(toks))
                    last_slice = 0
                    for cur_slice in slices:
                        sub = toks[last_slice:cur_slice]
                        st_pos = sub[0] - self.ts_begin
                        en_pos = sub[-1] - self.ts_begin
                        sub_txt = self.encoding.decode([t for t in sub if t < self.eot_id]).strip()
                        if sub_txt and st_pos != en_pos:
                            segments.append({
                                "start": round(time_offset + st_pos * time_precision, 2),
                                "end": round(time_offset + en_pos * time_precision, 2),
                                "text": sub_txt,
                            })
                        all_ids.extend(sub)
                        last_slice = cur_slice
                    if single_ts_ending:
                        if ended_eot:
                            all_ids.append(self.eot_id)
                        seek += segment_size
                    else:
                        last_ts_pos = toks[last_slice - 1] - self.ts_begin
                        step_frames = last_ts_pos * input_stride
                        if step_frames > 0:
                            seek += step_frames
                            if seek >= content_frames and ended_eot:
                                all_ids.append(self.eot_id)
                        else:
                            if ended_eot:
                                all_ids.append(self.eot_id)
                            seek += segment_size
                else:
                    dur = segment_duration
                    ts_list = [t for t in toks if t >= self.ts_begin]
                    if ts_list and ts_list[-1] != self.ts_begin:
                        dur = (ts_list[-1] - self.ts_begin) * time_precision
                    sub_txt = self.encoding.decode([t for t in toks if t < self.eot_id]).strip()
                    if sub_txt and dur > 0.0:
                        segments.append({
                            "start": round(time_offset, 2),
                            "end": round(time_offset + dur, 2),
                            "text": sub_txt,
                        })
                    all_ids.extend(res_w["gen_ids"])
                    seek += segment_size

            if not without_timestamps and last_ended_eot and (not all_ids or all_ids[-1] != self.eot_id):
                all_ids.append(self.eot_id)

        full_text = " ".join(seg["text"] for seg in segments if seg.get("text")).strip()
        peak_vram_gib = round(torch.cuda.max_memory_allocated(self.device) / (1024 ** 3), 3) if self.is_cuda else None
        return {
            "text": full_text,
            "language": lang_code or "en",
            "language_prob": lang_prob,
            "task": task,
            "duration_s": duration_s,
            "segments": segments,
            "gen_ids": all_ids,
            "t_enc_ms": round(tot_enc_ms, 2),
            "t_dec_ms": round(tot_dec_ms, 2),
            "peak_cuda_gib": peak_vram_gib,
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="Whisper-Large-v3 Cuckoo NVIDIA CUDA / Triton / PyTorch engine")
    ap.add_argument("--self-test", action="store_true", help="Run weight-free kernel parity self-test")
    ap.add_argument("--sph", default=None, help="Path to whisper_large_v3_cuckoo.sph")
    ap.add_argument("--audio", default=None, help="Path to audio file (.wav, .mp3, .m4a, .flac, .ogg, .mp4)")
    ap.add_argument("--lang", default="auto", help="Language code ('auto', 'en', 'ru', ...) or name ('russian')")
    ap.add_argument("--task", default="transcribe", choices=["transcribe", "translate"])
    ap.add_argument("--no-pi0", action="store_true", help="Disable encoder padding condensation and run full 30s window")
    ap.add_argument("--experimental-silence-split", action="store_true", help="Experimental untested energy-based >30s silence splitting (prefer external Silero VAD)")
    ap.add_argument("--max-tokens", type=int, default=224, help="Max decoded tokens per 30s window")
    ap.add_argument("--device", default=None, help="PyTorch device ('cuda', 'cuda:0', 'mps', 'cpu')")
    ap.add_argument("--out", default=None, help="Write transcript text to file")
    ap.add_argument("--srt", default=None, help="Write SRT subtitles to file")
    ap.add_argument("--json", default=None, help="Write full JSON result with segments and timings to file")
    args = ap.parse_args()

    if args.self_test:
        res = run_synthetic_kernel_self_test(device=args.device)
        print(f"[PASS] PyTorch/CUDA/Triton Whisper kernels verified: {res}", flush=True)
        return

    if args.max_tokens < 1:
        ap.error("--max-tokens must be >= 1")
    if not args.sph or not args.audio:
        ap.error("--sph and --audio are required unless --self-test is passed")

    eng = CuckooWhisperTorch(args.sph, device=args.device)
    res = eng.transcribe(
        args.audio, language=args.lang, task=args.task, pi0=not args.no_pi0,
        max_tok=args.max_tokens, experimental_silence_split=args.experimental_silence_split,
    )
    vram_tag = f" vram={res['peak_cuda_gib']}GiB" if res["peak_cuda_gib"] is not None else ""
    print(
        f"[CUDA-SPH device={eng.device} triton={HAS_TRITON} load={eng.load_s}s lang={res['language']} "
        f"dur={res['duration_s']}s enc={res['t_enc_ms']}ms dec={res['t_dec_ms']}ms{vram_tag}] {res['text']}",
        flush=True,
    )
    if args.out:
        Path(args.out).write_text(res["text"] + "\n", encoding="utf-8")
    if args.srt:
        Path(args.srt).write_text(format_srt(res["segments"]), encoding="utf-8")
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
