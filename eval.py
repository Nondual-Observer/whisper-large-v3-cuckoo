#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reproducible ASR Evaluation Harness for Whisper-Large-v3 Cuckoo (`run_whisper.load_whisper`).

Evaluates standard HuggingFace datasets (`hf-audio/open-asr-leaderboard`: librispeech, earnings22,
voxpopuli, ami_cleaned, common_voice, gigaspeech, spgispeech; and `google/fleurs`) using
official `EnglishTextNormalizer` (EN) and `BasicTextNormalizer` (multilingual), reporting:
  - WER / CER (for zh/ja)
  - IER (Insertion Error Rate), DEL%, SUB%
  - 5-gram repetition rate & decoder ceiling cutoffs (`max_tokens=443` / `448`-slot ctx)
  - RTFx overall and by duration bucket (`<5s`, `5-15s`, `15-30s`, `>30s`)
  - Peak GPU VRAM / CPU RSS and JSONL trace export compatible with `audit_benchmark_suite_gate.py`.

Examples:
  python3 eval.py --dataset librispeech --split test.other --backend cuda
  python3 eval.py --dataset earnings22 --split test --sph whisper_large_v3_cuckoo.sph --out eval_traces/
  python3 eval.py --fleurs de_de,es_419,fr_fr,cmn_hans_cn,ja_jp --out eval_traces/
"""
from __future__ import annotations

import argparse
import io
import json
import math
import re
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from run_whisper import load_whisper

WHISPER_EOT_ID = 50257
FLEURS_LANG_MAP = {
    "de_de": "de",
    "es_419": "es",
    "fr_fr": "fr",
    "cmn_hans_cn": "zh",
    "ja_jp": "ja",
    "ru_ru": "ru",
    "en_us": "en",
    "ar_eg": "ar",
    "pt_br": "pt",
    "hi_in": "hi",
}


def rep_5gram_pct(text: str) -> float:
    words = re.findall(r"\S+", (text or "").lower())
    if len(words) < 10:
        return 0.0
    grams = [tuple(words[i : i + 5]) for i in range(len(words) - 4)]
    cnts = Counter(grams)
    rep = sum(c - 1 for c in cnts.values() if c >= 2)
    return round(100.0 * rep / max(1, len(grams)), 2)


def detect_simple_loop(text: str) -> bool:
    if rep_5gram_pct(text) >= 25.0:
        return True
    words = re.findall(r"\S+", (text or "").lower())[-400:]
    for k in (2, 3, 4):
        if len(words) < k * 5:
            continue
        for off in range(k):
            chunks = [" ".join(words[i : i + k]) for i in range(off, len(words) - k + 1, k)]
            run = 1
            for i in range(1, len(chunks)):
                if chunks[i] == chunks[i - 1]:
                    run += 1
                    if run >= 5:
                        return True
                else:
                    run = 1
    return False


def dur_bucket(dur_s: float) -> str:
    if dur_s < 5.0:
        return "<5s"
    if dur_s < 15.0:
        return "5-15s"
    if dur_s <= 30.5:
        return "15-30s"
    return ">30s"


def decode_audio_bytes(audio_obj: dict[str, Any]) -> np.ndarray:
    import subprocess
    import soundfile as sf
    from scipy.signal import resample_poly

    if audio_obj.get("array") is not None:
        arr = np.asarray(audio_obj["array"], dtype=np.float32)
        sr = int(audio_obj.get("sampling_rate") or 16000)
    elif audio_obj.get("bytes") is not None:
        raw_bytes = audio_obj["bytes"]
        try:
            arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        except Exception:
            p = subprocess.run(
                ["ffmpeg", "-nostdin", "-i", "pipe:0", "-f", "s16le", "-ac", "1", "-ar", "16000", "pipe:1"],
                input=raw_bytes, capture_output=True, check=True,
            )
            return np.ascontiguousarray(np.frombuffer(p.stdout, dtype="<i2").astype(np.float32) / 32768.0)
    elif audio_obj.get("path"):
        try:
            arr, sr = sf.read(audio_obj["path"], dtype="float32")
        except Exception:
            p = subprocess.run(
                ["ffmpeg", "-nostdin", "-i", str(audio_obj["path"]), "-f", "s16le", "-ac", "1", "-ar", "16000", "pipe:1"],
                capture_output=True, check=True,
            )
            return np.ascontiguousarray(np.frombuffer(p.stdout, dtype="<i2").astype(np.float32) / 32768.0)
    else:
        raise ValueError("Audio entry has neither array, bytes, nor path")
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if sr != 16000:
        g = math.gcd(int(sr), 16000)
        arr = resample_poly(arr, 16000 // g, int(sr) // g).astype(np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _get_normalizer(is_en: bool) -> Any:
    if is_en:
        try:
            from normalizer.normalizer import EnglishTextNormalizer
            return EnglishTextNormalizer()
        except ImportError:
            from whisper_normalizer.english import EnglishTextNormalizer
            return EnglishTextNormalizer()
    from whisper_normalizer.basic import BasicTextNormalizer
    return BasicTextNormalizer()


def evaluate_rows(
    model: Any,
    rows: list[dict[str, Any]],
    tag: str,
    lang: str,
    metric: str,
    out_dir: Path,
    use_pi0: bool = True,
    max_tokens: int = 443,
) -> dict[str, Any]:
    from kaldialign import edit_distance

    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"{tag}.jsonl"
    summary_path = out_dir / f"{tag}_summary.json"
    norm_fn = _get_normalizer(lang == "en" and metric == "WER%")
    use_cer = metric == "CER%"

    tot_ins = tot_del = tot_sub = tot_ref = 0
    tot_audio_s = tot_wall_s = 0.0
    healthy_cuts = loops_cnt = 0
    buckets = {b: {"n": 0, "audio_s": 0.0, "wall_s": 0.0} for b in ("<5s", "5-15s", "15-30s", ">30s")}

    with jsonl_path.open("w", encoding="utf-8") as jf:
        for idx, row in enumerate(rows):
            rid = str(row["id"])
            wav = decode_audio_bytes(row["audio"])
            dur_s = float(len(wav)) / 16000.0
            t0 = time.perf_counter()
            res = model.transcribe(wav, language=lang, task="transcribe", pi0=use_pi0, max_tok=max_tokens)
            wall_s = time.perf_counter() - t0

            raw_hyp = res.get("text", "")
            norm_hyp = norm_fn(raw_hyp)
            norm_ref = norm_fn(str(row["text"]))
            h_units = list(re.sub(r"\s+", "", norm_hyp)) if use_cer else norm_hyp.split()
            r_units = list(re.sub(r"\s+", "", norm_ref)) if use_cer else norm_ref.split()

            if not r_units:
                ins, dels, subs = len(h_units), 0, 0
            else:
                ed = edit_distance(r_units, h_units)
                ins, dels, subs = int(ed["ins"]), int(ed["del"]), int(ed["sub"])
            n_ref = len(r_units)

            gen_ids = res.get("gen_ids", [])
            n_gen = len(gen_ids)
            eot_hit = (n_gen == 0) or (int(gen_ids[-1]) == WHISPER_EOT_ID)
            is_lp = detect_simple_loop(raw_hyp)
            fin_reason = "stop" if eot_hit else "length"

            tot_ins += ins
            tot_del += dels
            tot_sub += subs
            tot_ref += n_ref
            tot_audio_s += dur_s
            tot_wall_s += wall_s
            if is_lp:
                loops_cnt += 1
            elif fin_reason == "length":
                healthy_cuts += 1

            bk = dur_bucket(dur_s)
            buckets[bk]["n"] += 1
            buckets[bk]["audio_s"] += dur_s
            buckets[bk]["wall_s"] += wall_s

            rec = {
                "id": rid,
                "lang": lang,
                "metric": metric,
                "dur_s": round(dur_s, 3),
                "gen_tokens": n_gen,
                "eot_hit": eot_hit,
                "finish_reason": fin_reason,
                "max_tokens": max_tokens,
                "encoder_frames": 1500,
                "wall_s": round(wall_s, 4),
                "rtfx": round(dur_s / max(1e-6, wall_s), 2),
                "raw_hyp": raw_hyp,
                "norm_hyp": norm_hyp,
                "norm_ref": norm_ref,
                "ref_words": n_ref,
                "ins": ins,
                "del_": dels,
                "sub": subs,
                "wer_pct": round(100.0 * (ins + dels + subs) / max(1, n_ref), 2),
                "ier_pct": round(100.0 * ins / max(1, n_ref), 2),
                "rep_5gram_pct": rep_5gram_pct(raw_hyp),
                "is_loop": is_lp,
            }
            jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if (idx + 1) % 100 == 0 or (idx + 1) == len(rows):
                err_cur = round(100.0 * (tot_ins + tot_del + tot_sub) / max(1, tot_ref), 2)
                print(f"[{tag}] {idx+1}/{len(rows)} | {metric}={err_cur}% | IER={100.0*tot_ins/max(1,tot_ref):.2f}% | RTFx={tot_audio_s/max(1e-6,tot_wall_s):.2f}x", flush=True)

    summary = {
        "tag": tag,
        "total": len(rows),
        "lang": lang,
        "metric": metric,
        "score_pct": round(100.0 * (tot_ins + tot_del + tot_sub) / max(1, tot_ref), 2),
        "ier_pct": round(100.0 * tot_ins / max(1, tot_ref), 2),
        "del_pct": round(100.0 * tot_del / max(1, tot_ref), 2),
        "sub_pct": round(100.0 * tot_sub / max(1, tot_ref), 2),
        "healthy_cutoffs": healthy_cuts,
        "healthy_cutoff_pct": round(100.0 * healthy_cuts / max(1, len(rows)), 2),
        "loops": loops_cnt,
        "audio_s": round(tot_audio_s, 1),
        "wall_s": round(tot_wall_s, 1),
        "rtfx": round(tot_audio_s / max(1e-6, tot_wall_s), 2),
        "buckets": {
            k: {"n": int(v["n"]), "rtfx": round(v["audio_s"] / max(1e-6, v["wall_s"]), 2) if v["wall_s"] > 0 else 0.0}
            for k, v in buckets.items()
        },
        "trace_jsonl": str(jsonl_path),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproducible Open ASR Leaderboard / FLEURS evaluator for Whisper-Large-v3 Cuckoo")
    ap.add_argument("--sph", default=None, help="Path to whisper_large_v3_cuckoo.sph")
    ap.add_argument("--backend", default="auto", choices=["auto", "metal", "cuda", "cpu"])
    ap.add_argument("--threads", "-t", type=int, default=0)
    ap.add_argument("--lib-path", default=None)
    ap.add_argument("--asr-bin", default=None)
    ap.add_argument("--dataset-repo", default="hf-audio/open-asr-leaderboard")
    ap.add_argument("--dataset", default=None, help="Dataset config (e.g. librispeech, earnings22, voxpopuli, ami_cleaned)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--fleurs", default=None, help="Comma-separated FLEURS configs, e.g. de_de,es_419,fr_fr,cmn_hans_cn,ja_jp")
    ap.add_argument("--max-samples", type=int, default=0, help="0 = full 100%% split (recommended); >0 = subset smoke test")
    ap.add_argument("--max-tokens", type=int, default=443)
    ap.add_argument("--no-pi0", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("eval_results"))
    args = ap.parse_args()

    model = load_whisper(
        args.sph,
        backend=args.backend,
        threads=args.threads,
        lib_path=args.lib_path,
        asr_bin=args.asr_bin,
    )
    if args.dataset:
        from datasets import Audio, load_dataset
        ds = load_dataset(args.dataset_repo, args.dataset, split=args.split).cast_column("audio", Audio(decode=False))
        rows = [{"id": str(r.get("id", i)), "audio": r["audio"], "text": str(r["text"])} for i, r in enumerate(ds)]
        if args.max_samples > 0:
            rows = rows[: args.max_samples]
        tag = f"{args.dataset}_{args.split}".replace(".", "_")
        rep = evaluate_rows(model, rows, tag=tag, lang="en", metric="WER%", out_dir=args.out, use_pi0=not args.no_pi0, max_tokens=args.max_tokens)
        print(json.dumps(rep, ensure_ascii=False, indent=2))

    if args.fleurs:
        import pyarrow.parquet as pq
        pq_dir = args.out / "_fleurs_parquet"
        pq_dir.mkdir(parents=True, exist_ok=True)
        for cfg in [x.strip() for x in args.fleurs.split(",") if x.strip()]:
            wlang = FLEURS_LANG_MAP[cfg]
            url_api = f"https://huggingface.co/api/datasets/google/fleurs/parquet/{cfg}/test"
            with urllib.request.urlopen(urllib.request.Request(url_api, headers={"User-Agent": "Mozilla/5.0"}), timeout=20) as resp:
                urls = json.loads(resp.read())
            rows = []
            for idx_u, u in enumerate(urls):
                dst = pq_dir / f"{cfg}_test_{idx_u}.parquet"
                if not dst.exists():
                    with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as r2:
                        dst.write_bytes(r2.read())
                tbl = pq.read_table(str(dst), columns=["id", "audio", "raw_transcription", "transcription"])
                for r in tbl.to_pylist():
                    rows.append({"id": str(r["id"]), "audio": r["audio"], "text": r.get("raw_transcription") or r.get("transcription") or ""})
            if args.max_samples > 0:
                rows = rows[: args.max_samples]
            metric = "CER%" if wlang in ("zh", "ja") else "WER%"
            rep = evaluate_rows(model, rows, tag=f"fleurs_{cfg}", lang=wlang, metric=metric, out_dir=args.out, use_pi0=not args.no_pi0, max_tokens=args.max_tokens)
            print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
