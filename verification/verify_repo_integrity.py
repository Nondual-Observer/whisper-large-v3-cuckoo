#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Offline integrity, Variant-B Binary SDK purity, SHA-256, security/purity,
markdown-link, dash-purity, LICENSE patent lock, certificate cross-check,
and Python syntax verifier for Nondual-Observer/whisper-large-v3-cuckoo (0 GPU required).
"""
from __future__ import annotations

import hashlib
import json
import py_compile
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SKIP_ROOTS = {".git", "weights", ".venv", "venv"}
TEXT_EXTS = {".md", ".py", ".txt", ".json", ".cff", ".h"}
BANNED_KERNEL_AND_BIN_EXTS = {".cpp", ".cu", ".cuh", ".mm", ".metal", ".hpp", ".inl", ".dylib", ".so", ".dll"}
REQUIRED_FROZEN_HEADERS = (
    "sph_format.h",
    "sph_gpu.h",
    "sph_moe_kv.h",
    "sph_reader.h",
    "sph_runtime.h",
    "sph_simd.h",
)
EXPECTED_WHISPER_BYTES = 967932186
EXPECTED_WHISPER_SHA256 = "36574025771f91932db6085b11e58cce48bcecfe617a57d3357ae8cc6bde9d84"

FORBIDDEN_OPSEC_ALL = [
    "/" + "Users/",
    "/" + "Volumes/",
    "igorzhuk",
    "nondual.observer@",
    "@gmail.com",
    "@yandex.",
    "__pycache__",
    "55_HuggingFace_Repository_",
]
EN_DASH_OUTSIDE_RANGE_RE = re.compile(r"(?<!\d\s)(?<!\d)\u2013|\u2013(?!\s*\d)")
FORBIDDEN_PUBLIC_CODE_AND_DOCS = ["[METH-", "[PAT-"]
FORBIDDEN_EN = ["\u0422\u041d\u0420"]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_frozen_sdk_file(rel_parts: tuple[str, ...]) -> bool:
    if len(rel_parts) >= 3 and rel_parts[0] == "include" and rel_parts[1] == "sph" and rel_parts[-1].endswith(".h"):
        return True
    if rel_parts == ("python", "cuckoo_engine.py"):
        return True
    return False


def main() -> int:
    fails: list[str] = []

    # 1. Zero build/cache/OS junk, zero kernel sources/native binaries, zero >=100MB tracked files
    if (ROOT / "build").exists():
        fails.append("Found build/ artifacts inside showcase repo")
    for p in sorted(ROOT.rglob("*")):
        rel_parts = p.relative_to(ROOT).parts
        if rel_parts and rel_parts[0] in SKIP_ROOTS:
            continue
        if p.is_dir():
            if p.name == "__pycache__":
                fails.append(f"Found __pycache__: {p.relative_to(ROOT)}")
            continue
        if p.name == ".DS_Store" or p.name.startswith("._"):
            fails.append(f"Found OS junk file: {p.relative_to(ROOT)}")
        if p.suffix.lower() in BANNED_KERNEL_AND_BIN_EXTS:
            fails.append(f"Disallowed kernel source or native binary in Variant-B repo: {p.relative_to(ROOT)}")
        if p.stat().st_size >= 100 * 1024 * 1024:
            fails.append(f"File exceeds 100 MB: {p.relative_to(ROOT)}")

    # 1b. Variant-B frozen C11 ABI headers + Python SDK parity
    for hname in REQUIRED_FROZEN_HEADERS:
        if not (ROOT / "include" / "sph" / hname).is_file():
            fails.append(f"Missing frozen C11 header: include/sph/{hname}")
    sdk_py = ROOT / "python" / "cuckoo_engine.py"
    if not sdk_py.is_file():
        fails.append("Missing python/cuckoo_engine.py")
    else:
        try:
            from python import cuckoo_engine as sdk
            sdk.verify_abi_constants_against_header(ROOT / "include" / "sph" / "sph_format.h")
            sdk._verify_abi_struct_sizes()
        except Exception as exc:
            fails.append(f"C11 ABI parity check failed: {exc}")

    # 2. Verify SHA256SUMS.txt and verification/SHA256_MANIFEST.json
    sums_p = ROOT / "SHA256SUMS.txt"
    checked_sums = 0
    if not sums_p.exists():
        fails.append("Missing SHA256SUMS.txt")
    else:
        for line in sums_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            exp_h, rel = line.split(None, 1)
            rel = rel.strip()
            fp = ROOT / rel
            if not fp.exists():
                fails.append(f"Missing hashed file: {rel}")
                continue
            got = sha256_file(fp)
            if got != exp_h:
                fails.append(f"SHA256 mismatch for {rel}: {got} != {exp_h}")
            checked_sums += 1

    man_p = ROOT / "verification" / "SHA256_MANIFEST.json"
    if man_p.exists():
        man = json.loads(man_p.read_text(encoding="utf-8"))
        manifest_files = man.get("files") or man.get("files_sha256") or {}
        if not manifest_files:
            fails.append("verification/SHA256_MANIFEST.json has empty files map")
        for rel, exp_h in sorted(manifest_files.items()):
            fp = ROOT / rel
            if not fp.exists():
                fails.append(f"Missing manifest file: {rel}")
                continue
            got = sha256_file(fp)
            if got != exp_h:
                fails.append(f"Manifest SHA256 mismatch for {rel}: {got} != {exp_h}")

    # 3. Verify LICENSE patent reservation lock
    lic_p = ROOT / "LICENSE"
    if not lic_p.exists():
        fails.append("Missing LICENSE file")
    else:
        lic_txt = lic_p.read_text(encoding="utf-8")
        if "No patent license is granted for commercial use." not in lic_txt:
            fails.append("Missing patent reservation sentence in LICENSE")

    # 4. Scan text/code/docs for forbidden tokens, leaks, dash purity, and broken relative markdown links
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    text_checked = 0
    md_checked = 0
    for fp in sorted(ROOT.rglob("*")):
        rel_parts = fp.relative_to(ROOT).parts
        if rel_parts and rel_parts[0] in SKIP_ROOTS:
            continue
        if not fp.is_file() or fp.suffix.lower() not in TEXT_EXTS or fp.name == "verify_repo_integrity.py":
            continue
        txt = fp.read_text(encoding="utf-8", errors="replace")
        rel = str(fp.relative_to(ROOT))
        frozen = _is_frozen_sdk_file(rel_parts)
        text_checked += 1
        for tok in FORBIDDEN_OPSEC_ALL:
            if tok in txt:
                fails.append(f"Forbidden token {tok!r} in {rel}")
        if not frozen:
            if "\u2014" in txt:
                fails.append(f"Disallowed em-dash in {rel}")
            for ln_no, ln_txt in enumerate(txt.splitlines(), 1):
                if EN_DASH_OUTSIDE_RANGE_RE.search(ln_txt) and not ln_txt.lstrip().startswith("|"):
                    fails.append(f"Disallowed en-dash outside numeric range at {rel}:{ln_no}")
        for tok in FORBIDDEN_PUBLIC_CODE_AND_DOCS:
            if tok in txt:
                fails.append(f"Internal tag leak {tok!r} in {rel}")
        if fp.suffix == ".md":
            md_checked += 1
            if "_RU" not in fp.name:
                for tok in FORBIDDEN_EN:
                    if tok in txt:
                        fails.append(f"Forbidden Cyrillic token in EN doc {rel}")
            for m in link_re.finditer(txt):
                tgt = m.group(1).strip()
                if tgt.startswith(("http://", "https://", "#", "mailto:")):
                    continue
                tgt_path = tgt.split("#", 1)[0]
                if not tgt_path:
                    continue
                if not (fp.parent / tgt_path).resolve().exists():
                    fails.append(f"Broken relative link {tgt!r} in {rel}")

    # 5. Syntax-check every Python file in an isolated temp dir (leaves zero __pycache__)
    py_files = [
        p for p in sorted(ROOT.rglob("*.py"))
        if not (p.relative_to(ROOT).parts and p.relative_to(ROOT).parts[0] in SKIP_ROOTS)
    ]
    with tempfile.TemporaryDirectory() as tmpdir:
        for i, pyf in enumerate(py_files):
            try:
                py_compile.compile(str(pyf), cfile=str(Path(tmpdir) / f"chk_{i}.pyc"), doraise=True)
            except py_compile.PyCompileError as exc:
                fails.append(f"Syntax error in {pyf.relative_to(ROOT)}: {exc}")

    # 6. Sanity-check self_reported_metrics.json schema & canonical Wave-1 artifact checksum
    cert_p = ROOT / "verification" / "self_reported_metrics.json"
    if not cert_p.exists():
        fails.append("Missing verification/self_reported_metrics.json")
    else:
        cert = json.loads(cert_p.read_text(encoding="utf-8"))
        art = cert.get("artifact", {})
        if art.get("exact_bytes") != EXPECTED_WHISPER_BYTES or art.get("sha256") != EXPECTED_WHISPER_SHA256:
            fails.append("Invalid or stale Wave-1 artifact passport in self_reported_metrics.json")
        for req_key in (
            "standard_asr_suite_en_ru",
            "fleurs_5lang_125",
            "longform_21m_6ch",
            "nvidia_tesla_t4_cuda_5arm_verified",
            "x86_64_cpu_3way_epyc_1core",
        ):
            if req_key not in cert:
                fails.append(f"Missing required benchmark section {req_key!r} in self_reported_metrics.json")

    if fails:
        for f in fails:
            print("FAIL:", f, file=sys.stderr)
        return 1
    print(
        f"[PASS] Verified {checked_sums} SHA-256 checksums, {text_checked} text/code files "
        f"({md_checked} markdown docs, 0 broken links, 0 leaks, 0 kernel sources, 0 junk), "
        f"{len(py_files)} Python scripts (0 __pycache__), 6 frozen C11 headers, LICENSE patent lock, "
        f"and canonical Wave-1 self_reported_metrics.json!"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
