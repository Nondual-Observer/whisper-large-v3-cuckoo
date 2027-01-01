> **Unified successor:** **[Cuckoo Engine v3.0.0 (libsph)](https://github.com/Nondual-Observer/cuckoo-runtime/releases/tag/v3.0.0)** runs all legacy v1/v2/v3/v4 LLM and ASR `.sph` containers natively without reconversion across Linux CUDA 12.4, macOS Apple Metal, Linux CPU, and Windows x64. See the [migration guide](https://github.com/Nondual-Observer/cuckoo-runtime/blob/main/docs/MIGRATION_V1_V2_TO_V3.md).

# Whisper-Large-v3 Cuckoo 4-8-8 (5.0 bpw · openai/whisper-large-v3, 0.90 GB)

[![Cuckoo Runtime](https://img.shields.io/badge/Runtime-v3.0.0-blue.svg)](https://github.com/Nondual-Observer/cuckoo-runtime/releases/tag/v3.0.0) [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/Nondual-Observer/Whisper-Large-v3-DOT-Cuckoo) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25117205.svg)](https://doi.org/10.5281/zenodo.25117205) [![License](https://img.shields.io/badge/License-Non--Commercial%20Research%20v1.0-orange.svg)](LICENSE)

**[Русский README](README_RU.md)** · **[Article (EN)](article/ARTICLE_EN.md)** · **[Статья (RU)](article/ARTICLE_RU.md)** · **[Cuckoo Engine v3.0.0](https://github.com/Nondual-Observer/cuckoo-runtime/releases/tag/v3.0.0)** · **[Hugging Face Weights](https://huggingface.co/Nondual-Observer/Whisper-Large-v3-DOT-Cuckoo)** · **[Cuckoo Collection](https://huggingface.co/collections/Nondual-Observer/dot-cuckoo-data-free-4-bit-models-6b1d06c171bfb89b06c3bdc4)** · **[.sph Spec](docs/SPH_V30_WHISPER_SPEC.md)** · **[Datasets & Licenses](DATASETS_AND_LICENSES.md)**

> **Author:** Igor M. Zhuk ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388)) · **Base model:** [openai/whisper-large-v3](https://huggingface.co/openai/whisper-large-v3) (Apache-2.0)  
> **Weights:** [Hugging Face](https://huggingface.co/Nondual-Observer/Whisper-Large-v3-DOT-Cuckoo) (`whisper_large_v3_cuckoo.sph`) · **Release DOI:** [10.5281/zenodo.25117205](https://doi.org/10.5281/zenodo.25117205)  
> **Theory (DOT):** [Part I: 2612.00140v1](https://hexagonmath.org/2612.00140v1) · [Part II: 2612.00141v1](https://hexagonmath.org/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643)  
> **License:** Cuckoo Non-Commercial Research License v1.0 ([LICENSE](LICENSE)). **No patent license is granted for commercial use.**  
> **Patent Pending (FIPS, RU):** No. 2026137954, No. 2026137952, No. 2026138012, No. 2026138010, No. 2026138007.

Whisper-Large-v3 Cuckoo packs the full openai/whisper-large-v3 speech recognition model (1.54B parameters, 100 languages) into a single standalone spherical container (`whisper_large_v3_cuckoo.sph`, scheme Cuckoo 4-8-8 at 5.02 bpw total) without fine-tuning. Weights, norms, mel filterbanks, and tokenizer assets live inside the file, executed through the unified [Cuckoo Engine v3.0.0](https://github.com/Nondual-Observer/cuckoo-runtime/releases/tag/v3.0.0) (snapshot 6ccfdc6, C11 ABI v1.7 with 213 symbols) via `include/sph/*.h`, `cuckoo_asr`, and `python/cuckoo_engine.py`. Full analysis and protocols are published in the [release article](article/ARTICLE_EN.md).

![Model Specifications: 16-bit, 4-bit, and Cuckoo](cards/card_whisper_cuckoo_01_specs_en.png)

- **Unified Memory Footprint (CPU & MLX Metal):** on one CPU x86 core, the entire process including weights (0.90 GB) fits in 1.16 GB RAM vs. 3.34 GB for 16-bit. On Apple M1 Max, process peak drops from 4.11 to 1.54 GB, and pure GPU memory holds at 1.20 – 1.24 GB across a 44-hour suite vs. 6.66 GB for 16-bit and 1.70 – 2.77 GB for 4-bit.

![Runtime Memory on CPU and MLX Metal (EN)](cards/card_whisper_cuckoo_02_memory_en.png)

- **CUDA VRAM (Python & C++):** on NVIDIA Tesla T4, the native CUDA C++17 engine uses 1.41 GB VRAM vs. 3.53 GB for C++ 16-bit, while the Python Triton engine uses 1.66 GB vs. 9.30 GB for PyTorch FP16.

![VRAM Usage in CUDA: Python and C++ (EN)](cards/card_whisper_cuckoo_02b_memory_cuda_en.png)

- **Relative Speedup (GPU & CPU):** on CUDA short clips, native C++17 runs 3.8x faster than 16-bit and 2.8x faster than 4-bit, while Python Triton beats both Python baselines by 7x with over 100x faster cold load (0.86 s vs. 92.4 s). On Apple M1 Max, Cuckoo runs 23% faster than 16-bit and 19% faster than 4-bit on short clips and 9 – 23% faster across full English splits.

![GPU Speed (EN)](cards/card_whisper_cuckoo_03_speed_gpu_en.png)

On a single physical CPU x86 core without GPU or Python, Cuckoo runs 4.3x faster than 16-bit and 2.4x faster than 4-bit, reaching real-time transcription on two cores.

![Pure CPU Speed (EN)](cards/card_whisper_cuckoo_04_speed_cpu_en.png)

- **Full 22,052-Clip Benchmarks (100% splits, 0% cutoffs):** all three assemblies were evaluated head-to-head on identical Apple Silicon hardware under greedy decoding (beam = 1). On long-form Meanwhile (>30s), Cuckoo holds parity with 16-bit at zero loops while making 21% fewer errors than 4-bit.

![Meanwhile: Long-Form Audio >30s (EN)](cards/card_whisper_cuckoo_05a_meanwhile_en.png)

On noisy and accented LibriSpeech test-other, Cuckoo cuts WER by 11 – 12% vs. both baselines with less than half the spurious word insertions.

![LibriSpeech test-other: Noise & Accents (EN)](cards/card_whisper_cuckoo_05b_ls_other_en.png)

On corporate conference calls in Earnings-22, Cuckoo reduces repetition loops 4 – 7x at lower overall WER.

![Earnings-22: Corporate Calls (EN)](cards/card_whisper_cuckoo_05c_earnings22_en.png)

## Benchmark Summary (22,052 Clips, 43.8 Hours, beam = 1)

| Dataset (100% split) | 16-bit ↓ | 4-bit ↓ | **Cuckoo ↓** |
| :--- | :---: | :---: | :---: |
| Meanwhile (>30s long-form) | 5.20% | 6.52% | **5.17%** |
| LibriSpeech test-other | 4.03% | 4.00% | **3.56%** |
| Earnings-22 (calls) | 11.68% | 12.06% | **11.04%** |
| LibriSpeech test-clean | n/a | 2.05% | **1.75%** |
| VoxPopuli (EN) | 8.61% (HF) | n/a | **7.51%** |
| AMI-Cleaned (EN) | **13.63%** (HF) | n/a | 15.12% |
| FLEURS (DE / ES / FR) | n/a | n/a | 6.04% / 4.28% / 7.06% |
| FLEURS (ZH / JA, CER) | n/a | n/a | 6.57% / 4.77% |

*Greedy decoding (beam = 1) with official Whisper text normalization and sequential 30s timestamp seeking across 100% splits (Meanwhile 64, LibriSpeech test-other 2,939, Earnings-22 2,741, test-clean 2,620, VoxPopuli 1,842, AMI-Cleaned 7,805, FLEURS DE/ES/FR 2,446 WER, FLEURS ZH/JA 1,595 CER); zero ceiling cutoffs occurred, and repetition loops across 16-bit / 4-bit / Cuckoo were 0 / 1 / 0 on Meanwhile, 4 / 7 / 1 on Earnings-22, 1 for Cuckoo on AMI-Cleaned, and 0 elsewhere. Full protocol details live in the [release article](article/ARTICLE_EN.md) and [`self_reported_metrics.json`](verification/self_reported_metrics.json).*

## Open ASR Leaderboard v1.18.2 (9 Public Splits, 71,274 Clips, 162.8 Hours)

| Open ASR Split (100%) | **Cuckoo WER ↓** | Speed (x RT) ↑ |
| :--- | :---: | :---: |
| AMI-Cleaned | 15.12% | 12.1x (M1 Max) |
| GigaSpeech-Cleaned | 8.92% | 21.3x (T4) |
| VoxPopuli-Cleaned-AA | 2.90% | 27.9x (T4) |
| Earnings-22-Cleaned-AA | 8.90% | 27.2x (T4) |
| SPGISpeech | 3.18% | 25.3x (T4) |
| URGENT 2024 (noisy) | 14.27% | 23.8x (T4) |
| URGENT 2024 Clean | 6.23% | 24.1x (T4) |
| Monsoon (Indian EN) | 4.19% | 27.3x (T4) |
| VoiceCodeBench (35 – 123 s) | 9.86% | 29.6x (T4) |
| **8-Split Short-Form Avg** | **7.96%** | **21.3 – 27.9x (T4)** |
| **9-Split Overall Avg** | **8.17%** | **21.3 – 29.6x (T4)** |

*Unified Cuckoo Runtime v0.2.3 single-clip throughput: NVIDIA Tesla T4 reaches 4.61x RT on full 30-second windows (exact token parity vs. FP32 inside `.sph`) and 10.45x RT on short clips with Pi_0 silence trimming, while Apple M1 Max Metal reaches 3.29x RT (`benchmarks/t4_5model_turbo_report.json`). The 21.3 – 29.6x RT Tesla T4 speeds in the Open ASR table above were measured on the earlier standalone batched CUDA engine (v1.4.0-pre, batch sizes B = 128 – 256); multi-clip GPU batching for Whisper is being ported into unified `cuckoo-runtime` for the next release.*

*Native standalone CUDA C++17 on NVIDIA Tesla T4 (1.22 – 1.29 GB VRAM; AMI-Cleaned on Apple M1 Max MLX), greedy decoding (beam = 1) with official Open ASR English normalization and zero ceiling cutoffs across 71,274 clips and 162.79 hours (AMI 7,805 / 8.70 h / 1 loop; GigaSpeech 18,757 / 35.14 h / 8 loops; VoxPopuli 628 / 1.98 h / 0 loops; Earnings-22 341 / 1.92 h / 0 loops; SPGISpeech 39,341 / 100.00 h / 14 loops; URGENT noisy 1,000 / 1.92 h / 0 loops; URGENT Clean 1,000 / 1.92 h / 0 loops; Monsoon 2,102 / 5.62 h / 4 loops; VoiceCodeBench 300 / 5.59 h / 0 loops; 27 loops total). Across all 19 complete unique splits in both tables, total verified coverage reaches 85,521 clips (197.9 hours) with 0% ceiling cutoffs.*

## Weight Container and Prebuilt Binary SDK (Cuckoo Engine v3.0.0)

| File | Role | Exact Size | SHA-256 |
| :--- | :--- | ---: | :--- |
| `whisper_large_v3_cuckoo.sph` | Standalone Cuckoo 4-8-8 (5.02 bpw) container (embedded mel + vocab) | 0.90 GB (967,932,186 bytes) | `36574025771f91932db6085b11e58cce48bcecfe617a57d3357ae8cc6bde9d84` |
| `config.json` | Hugging Face metadata & `quantization_passport` | 1.2 KB | see `SHA256SUMS.txt` |
| [cuckoo-engine-bin-linux-x86_64-cuda.tar.gz](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-linux-x86_64-cuda.tar.gz) | Cuckoo Engine v3.0.0 Linux x86-64 CUDA 12.4 static (sm_75 – sm_90, glibc 2.35) | 35.74 MB (35,743,054 B) | `42d12995ab98c6ebf3b78e02f247dda2386c6881ca440717ee227ea8eb740c47` |
| [cuckoo-engine-bin-macos-arm64-metal.tar.gz](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-macos-arm64-metal.tar.gz) | Cuckoo Engine v3.0.0 macOS arm64 Apple Metal (M1 – M4) + NEON CPU | 2.02 MB (2,024,167 B) | `ecfb2774e95eaca3aab43766aff48bb1925e96308e28fee505344bae8c9cefeb` |
| [cuckoo-engine-bin-linux-x86_64-cpu.tar.gz](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-linux-x86_64-cpu.tar.gz) | Cuckoo Engine v3.0.0 Linux x86-64 CPU (glibc 2.35, AVX-512 / AVX2 / scalar) | 1.84 MB (1,838,786 B) | `7480b5479ee7aa64618ec50bc67885cad35d9745a4064e638d5003dc6c4830ec` |
| [cuckoo-engine-bin-windows-x86_64.zip](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-windows-x86_64.zip) | Cuckoo Engine v3.0.0 Windows x64 MSVC 2022 CPU (AVX-512 / AVX2 / scalar) | 2.75 MB (2,745,953 B) | `239cc886d2ca1c31e8c40a4ab68e831ecfa5192d7b8fb2cdf597d470533828c9` |
## Prebuilt Binary SDK and Quickstart

- **Apple Silicon (Metal + NEON):** macOS 8 – 16 GB RAM, unpack cuckoo-engine-bin-macos-arm64-metal.tar.gz into the repository folder or point `CUCKOO_ENGINE_DIR` at the unpacked directory.
- **NVIDIA GPU (CUDA + AVX2):** Linux x86_64 with 4+ GB VRAM, unpack cuckoo-engine-bin-linux-x86_64-cuda.tar.gz.
- **Pure CPU (AVX2 / NEON, zero GPU):** no compiler or GPU required, unpack cuckoo-engine-bin-linux-x86_64-cpu.tar.gz (or use `--backend cpu` on macOS ARM64), thread count `--threads`.

```bash
# 1. Download the weight container and config from Hugging Face, and unpack the matching Binary SDK bundle
huggingface-cli download Nondual-Observer/Whisper-Large-v3-DOT-Cuckoo \
  whisper_large_v3_cuckoo.sph config.json --local-dir .
tar -xzf cuckoo-engine-bin-macos-arm64-metal.tar.gz
export CUCKOO_ENGINE_DIR="$PWD/cuckoo-engine-bin-macos-arm64-metal"

# 2. Offline integrity, ABI self-test, and unit test check (0 GPU, zero external dependencies)
python3 verification/verify_repo_integrity.py
python3 run_whisper.py --self-test
python3 -O -m unittest discover -s tests -v

# 3. Direct zero-dependency C++17 CLI (16 kHz mono WAV; turbo kernels and full Pi_0 elision are active by default)
"$CUCKOO_ENGINE_DIR/bin/cuckoo_asr" --model whisper_large_v3_cuckoo.sph \
  --audio sample.wav --json

# 4. Zero-dependency Python ctypes SDK (python/cuckoo_engine.py)
python3 -c '
import sys; sys.path.insert(0, "python")
from cuckoo_engine import CuckooModel
with CuckooModel("whisper_large_v3_cuckoo.sph") as m, m.create_session(backend="auto") as s:
    r = s.transcribe_wav("sample.wav")
    print(r.backend_name, f"{r.rtfx:.1f}x RT:", r.text)
'

# 5. Full repository CLI (MP3/M4A/WAV, auto language, VAD, SRT/VTT subtitles)
pip install -r requirements.txt
python3 run_whisper.py --sph whisper_large_v3_cuckoo.sph --audio sample.mp3 \
  --backend auto --lang auto --vad auto --srt sample.srt

# 6. Drop-in OpenAI-compatible HTTP server (/v1/audio/transcriptions, /v1/audio/translations, /v1/models, /health)
python3 server_whisper.py --sph whisper_large_v3_cuckoo.sph --backend auto --port 8000 --vad auto
curl -X POST http://127.0.0.1:8000/v1/audio/transcriptions \
  -F file=@sample.mp3 -F model=whisper-large-v3-cuckoo -F response_format=verbose_json

# 7. Reproduce Open ASR and FLEURS benchmarks
python3 eval.py --dataset librispeech --split test.other --sph whisper_large_v3_cuckoo.sph
```

Pass `--vad auto` to filter long silence and broadband noise via Silero VAD when installed or the built-in spectral-energy detector. The HTTP server works with any OpenAI Python SDK client pointed at http://127.0.0.1:8000/v1.

- `--turbo` (`compute="turbo"`, **default**): enables GPU half-precision matrix cores with FP32 accumulation, swizzled weight layouts, fast integer CPU kernels, and `--pi0 full` active-window elision out of the box.
- `--no-pi0` (`--pi0 off` in `cuckoo_asr`): disable active-window elision and run full 30-second windows.
- `--strict-fp32` (`compute="strict_fp32"`): bit-exact FP32 reference verification mode.
- `--unload-encoder` and `--print-effective-config` (`s.effective_config()`): release encoder memory after encoding or inspect active flags as JSON.

## Repository Layout

- `article/`: main release article ([EN](article/ARTICLE_EN.md), [RU](article/ARTICLE_RU.md)).
- `include/sph/` and `python/cuckoo_engine.py`: frozen C11 runtime ABI headers and zero-dependency Python ctypes SDK for the prebuilt binary runtime (`libsph_shared`).
- `run_whisper.py`, `server_whisper.py`, `eval.py`, and `requirements.txt`: unified CLI, Python API, OpenAI-compatible HTTP server, and benchmark evaluator.
- `engine/vad.py`: standalone spectral-energy voice activity detector with optional Silero VAD bridge.
- `converter/`: container builder ([`convert_whisper_large_v3_to_sph.py`](converter/convert_whisper_large_v3_to_sph.py)).
- `tests/`: standalone unit, ABI, and math tests (`python3 -O -m unittest discover -s tests -v`).
- `cards/`, `docs/`, `verification/`: EN/RU cards, [format specification](docs/SPH_V30_WHISPER_SPEC.md), metrics certificate, and integrity verifier.

## Citation

```bibtex
@misc{zhuk2026whispercuckoo,
  author       = {Zhuk, Igor M.},
  title        = {Whisper-Large-v3 Cuckoo: Single-File 4-Bit Spherical Build for GPU and Pure CPU},
  year         = {2026},
  doi          = {10.5281/zenodo.25117205},
  url          = {https://doi.org/10.5281/zenodo.25117205}
}
```

## Research Support

This work is developed as independent open research. Support funds compute and public verification.

| Currency | Network | Address |
| :--- | :--- | :--- |
| Bitcoin | BTC | `bc1qlaxsrum7fxpml57nsrtkjfkkxl5v3xtj4d0uxe` |
| USDT | TRC20 | `TM8U2EqVaT3tjvG6NyuKTqY4F5qc2A69Sy` |
| Ethereum | ETH | `0x4fFc68f0d55d19Fa5EBd5f6570a41E100aFe4a98` |

## License and Patent Notice

The SDK bindings, CLI wrappers, `.sph` container format, converter, and quantized weights are distributed under the **Cuckoo Non-Commercial Research License v1.0** ([LICENSE](LICENSE)) strictly for non-commercial research and personal evaluation. **No patent license is granted for commercial use.** Priority is protected by Russian Patent Applications (FIPS) No. 2026137954, No. 2026137952, No. 2026138012, No. 2026138010, and No. 2026138007. Upstream attribution for openai/whisper-large-v3 (Apache-2.0) is retained in [DATASETS_AND_LICENSES.md](DATASETS_AND_LICENSES.md).
