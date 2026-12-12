# Whisper-Large-v3 Cuckoo (openai/whisper-large-v3, 0.90 GB)

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/Nondual-Observer/Whisper-Large-v3-DOT-Cuckoo) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25117205.svg)](https://doi.org/10.5281/zenodo.25117205) [![License](https://img.shields.io/badge/License-Non--Commercial%20Research%20v1.0-orange.svg)](LICENSE)

**[Русский README](README_RU.md)** · **[Article (EN)](article/ARTICLE_EN.md)** · **[Статья (RU)](article/ARTICLE_RU.md)** · **[Hugging Face Weights](https://huggingface.co/Nondual-Observer/Whisper-Large-v3-DOT-Cuckoo)** · **[Cuckoo Collection](https://huggingface.co/collections/Nondual-Observer/dot-cuckoo-data-free-4-bit-models-6b1d06c171bfb89b06c3bdc4)** · **[.sph Spec](docs/SPH_V30_WHISPER_SPEC.md)** · **[Datasets & Licenses](DATASETS_AND_LICENSES.md)**

> **Author:** Igor M. Zhuk ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388)) · **Base model:** [openai/whisper-large-v3](https://huggingface.co/openai/whisper-large-v3) (Apache-2.0)  
> **Weights:** [Hugging Face](https://huggingface.co/Nondual-Observer/Whisper-Large-v3-DOT-Cuckoo) (`whisper_large_v3_cuckoo.sph`) · **Release DOI:** [10.5281/zenodo.25117205](https://doi.org/10.5281/zenodo.25117205)  
> **Theory (DOT):** [Part I: 2612.00140v1](https://hexagonmath.org/abs/2612.00140v1) · [Part II: 2612.00141v1](https://hexagonmath.org/abs/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643)  
> **License:** Cuckoo Non-Commercial Research License v1.0 ([LICENSE](LICENSE)). **No patent license is granted for commercial use.**  
> **Patent Pending (FIPS, RU):** No. 2026137954, No. 2026137952, No. 2026138012, No. 2026138010, No. 2026138007.

Whisper-Large-v3 Cuckoo packs the full openai/whisper-large-v3 speech recognition model (1.54B parameters, 100 languages) into a single standalone 4-bit file without fine-tuning. Weights, norms, mel filterbanks, and tokenizer assets live inside `whisper_large_v3_cuckoo.sph`, while zero-unpack engines run natively on Apple Silicon (MLX Metal), NVIDIA GPUs (CUDA C++17 and Python Triton), and pure CPU (C++17). Full analysis and protocols are published in the [release article](article/ARTICLE_EN.md).

![Model Specifications: 16-bit, 4-bit, and Cuckoo](cards/card_whisper_cuckoo_01_specs_en.png)

- **Unified Memory Footprint (CPU & MLX Metal):** on one CPU x86 core, the entire process including weights (0.90 GB) fits in 1.16 GB RAM vs. 3.34 GB for 16-bit. On Apple M1 Max, process peak drops from 4.11 to 1.54 GB, and pure GPU memory holds at 1.20 – 1.24 GB across a 44-hour suite vs. 6.66 GB for 16-bit and 1.70 – 2.77 GB for 4-bit.

![Runtime Memory on CPU and MLX Metal (EN)](cards/card_whisper_cuckoo_02_memory_en.png)

- **CUDA VRAM (Python & C++):** on NVIDIA Tesla T4, the native CUDA C++17 engine uses 1.41 GB VRAM vs. 3.53 GB for C++ 16-bit, while the Python Triton engine uses 1.66 GB vs. 9.30 GB for PyTorch FP16.

![VRAM Usage in CUDA: Python and C++ (EN)](cards/card_whisper_cuckoo_02b_memory_cuda_en.png)

- **Relative Speedup (GPU & CPU):** on CUDA short clips, native C++17 runs 3.8x faster than 16-bit and 2.8x faster than 4-bit, while Python Triton beats both Python baselines by 7x with over 100x faster cold load (0.86 s vs. 92.4 s). On Apple M1 Max, Cuckoo runs 23% faster than 16-bit and 19% faster than 4-bit on short clips (and 9 – 23% faster across full English splits), while one CPU x86 core runs 4.3x faster than 16-bit and 2.4x faster than 4-bit.

![GPU Speed (EN)](cards/card_whisper_cuckoo_03_speed_gpu_en.png)

![Pure CPU Speed (EN)](cards/card_whisper_cuckoo_04_speed_cpu_en.png)

- **Full 22,052-Clip Benchmarks (100% splits, 0% cutoffs):** all three assemblies were evaluated head-to-head on identical Apple Silicon hardware under greedy decoding (beam = 1). On long-form Meanwhile (>30s), Cuckoo holds parity with 16-bit at zero loops while making 21% fewer errors than 4-bit; on noisy LibriSpeech test-other it cuts WER by 11 – 12% vs. both baselines with half the insertions, and on Earnings-22 calls it reduces loops 4 – 7x at lower overall WER.

![Meanwhile: Long-Form Audio >30s (EN)](cards/card_whisper_cuckoo_05a_meanwhile_en.png)

![LibriSpeech test-other: Noise & Accents (EN)](cards/card_whisper_cuckoo_05b_ls_other_en.png)

![Earnings-22: Corporate Calls (EN)](cards/card_whisper_cuckoo_05c_earnings22_en.png)

## Benchmark Summary (22,052 Clips, 43.8 Hours, beam = 1)

| Dataset (100% split) | Samples | Metric | 16-bit ↓ | 4-bit ↓ | **Cuckoo ↓** | Loops (16 / 4 / Ck) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Meanwhile (>30s long-form) | 64 | WER | 5.20% | 6.52% | **5.17%** | 0 / 1 / **0** |
| LibriSpeech test-other | 2,939 | WER | 4.03% | 4.00% | **3.56%** | 0 / 0 / **0** |
| Earnings-22 (calls) | 2,741 | WER | 11.68% | 12.06% | **11.04%** | 4 / 7 / **1** |
| LibriSpeech test-clean | 2,620 | WER | n/a | 2.05% | **1.75%** | n/a / 0 / **0** |
| VoxPopuli (EN) | 1,842 | WER | 8.61% (HF) | n/a | **7.51%** | n/a / n/a / **0** |
| AMI-Cleaned (EN) | 7,805 | WER | **13.63%** (HF) | n/a | 15.12% | n/a / n/a / 1 |
| FLEURS (DE, ES, FR) | 2,446 | WER | n/a | n/a | 6.04% / 4.28% / 7.06% | n/a / n/a / **0** |
| FLEURS (ZH, JA) | 1,595 | CER | n/a | n/a | 6.57% / 4.77% | n/a / n/a / **0** |

*Greedy decoding (beam = 1) with official Whisper text normalization and sequential 30s timestamp seeking; zero ceiling cutoffs occurred across the entire suite. Full protocol details live in the [release article](article/ARTICLE_EN.md) and [`METRICS_CERTIFICATE.json`](verification/METRICS_CERTIFICATE.json).*

## Open ASR Leaderboard v1.18.2 (9 Public Splits, 71,274 Clips, 162.8 Hours)

| Open ASR Split (100%) | Samples | Audio (h) | Cuckoo WER ↓ | Loops | Speed (x RT) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| AMI-Cleaned | 7,805 | 8.70 | 15.12% | 1 | 12.1x (M1 Max) |
| GigaSpeech-Cleaned | 18,757 | 35.14 | 8.92% | 8 | 21.3x (T4) |
| VoxPopuli-Cleaned-AA | 628 | 1.98 | 2.90% | 0 | 27.9x (T4) |
| Earnings-22-Cleaned-AA | 341 | 1.92 | 8.90% | 0 | 27.2x (T4) |
| SPGISpeech | 39,341 | 100.00 | 3.18% | 14 | 25.3x (T4) |
| URGENT 2024 (noisy) | 1,000 | 1.92 | 14.27% | 0 | 23.8x (T4) |
| URGENT 2024 Clean | 1,000 | 1.92 | 6.23% | 0 | 24.1x (T4) |
| Monsoon (Indian EN) | 2,102 | 5.62 | 4.19% | 4 | 27.3x (T4) |
| VoiceCodeBench (35 – 123 s) | 300 | 5.59 | 9.86% | 0 | 29.6x (T4) |
| **8-Split Short-Form Avg** | **70,974** | **157.20** | **7.96%** | **27** | **21.3 – 27.9x (T4)** |
| **9-Split Overall Avg** | **71,274** | **162.79** | **8.17%** | **27** | **21.3 – 29.6x (T4)** |

*Native CUDA C++17 on NVIDIA Tesla T4 (1.22 – 1.29 GB VRAM; AMI-Cleaned on Apple M1 Max MLX), greedy decoding (beam = 1) with official Open ASR English normalization and zero ceiling cutoffs. Across all 19 complete unique splits in both tables, total verified coverage reaches 85,521 clips (197.9 hours) with 0% ceiling cutoffs.*

## Weight File

| File | Role | Exact Size | SHA-256 |
| :--- | :--- | ---: | :--- |
| `whisper_large_v3_cuckoo.sph` | Standalone 4-bit container | 0.90 GB (967,932,186 bytes) | `458ebfed2f6aa6bbc9d7296cedaac6553bcdac83fcc0ee3a8a668b5f0eca06ca` |

## Engines and Quickstart

- **Apple Silicon (MLX Metal):** macOS 8 – 16 GB RAM, `pip install -r requirements-mlx.txt`, direct Metal kernels.
- **NVIDIA GPU (CUDA C++17 or PyTorch Triton):** Linux or Windows 4+ GB VRAM, build via `CMakeLists.txt` with CUDA Toolkit or `pip install -r requirements-cuda.txt`.
- **Pure CPU (C++17, zero GPU):** no Python required, build via CMake for x86_64 (AVX2) and ARM64, thread count `-t`.

```bash
# 1. Download the weight container from Hugging Face
huggingface-cli download Nondual-Observer/Whisper-Large-v3-DOT-Cuckoo \
  whisper_large_v3_cuckoo.sph --local-dir .

# 2. Offline integrity and unit test check (0 GPU)
python3 verification/verify_repo_integrity.py
python3 -m unittest discover -s tests -v

# 3. Transcribe on GPU (auto-selects MLX Metal or CUDA C++17 / Triton; add --vad auto for noisy/silent streams)
python3 run_whisper.py --sph whisper_large_v3_cuckoo.sph --audio sample.mp3 --lang auto --vad auto --srt sample.srt

# 4. Drop-in OpenAI-compatible HTTP server (/v1/audio/transcriptions, /v1/audio/translations, /v1/models, /health)
python3 server_whisper.py --sph whisper_large_v3_cuckoo.sph --port 8000 --vad auto
curl -X POST http://127.0.0.1:8000/v1/audio/transcriptions \
  -F file=@sample.mp3 -F model=whisper-large-v3-cuckoo -F response_format=verbose_json

# 5. Reproduce Open ASR and FLEURS benchmarks
python3 eval.py --dataset librispeech --split test.other --sph whisper_large_v3_cuckoo.sph

# 6. Build native C++17 CPU (and CUDA when nvcc is available)
cmake -S . -B /tmp/cuckoo_build -DCMAKE_BUILD_TYPE=Release && cmake --build /tmp/cuckoo_build --parallel
/tmp/cuckoo_build/cuckoo_whisper --self-test
/tmp/cuckoo_build/cuckoo_whisper -m whisper_large_v3_cuckoo.sph -w sample.wav -l auto -t 4
```

Pass `--vad auto` to filter long silence and broadband noise via Silero VAD when installed or the built-in spectral-energy detector, and pass `--no-pi0` to run full 30-second encoder frames on short clips. The HTTP server works with any OpenAI Python SDK client pointed at http://127.0.0.1:8000/v1.

## Repository Layout

- `article/`: main release article ([EN](article/ARTICLE_EN.md), [RU](article/ARTICLE_RU.md)).
- `run_whisper.py`, `server_whisper.py`, `eval.py`, and requirements files: unified CLI, Python API, OpenAI-compatible HTTP server, and benchmark evaluator.
- `engine/`: Metal/MLX (`metal_mlx/`), native CUDA C++17 (`cuda_cpp/`), CUDA/Triton (`cuda_triton/`), pure C++17 CPU (`cpu_cpp/`), and voice activity detection (`vad.py`) with `CMakeLists.txt`.
- `converter/`: container builder ([`convert_whisper_large_v3_to_sph.py`](converter/convert_whisper_large_v3_to_sph.py)).
- `tests/`: standalone unit and math tests (`python3 -m unittest discover -s tests -v`).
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

The engine code, `.sph` container format, and quantized weights are distributed under the **Cuckoo Non-Commercial Research License v1.0** ([LICENSE](LICENSE)) strictly for non-commercial research and personal evaluation. **No patent license is granted for commercial use.** Priority is protected by Russian Patent Applications (FIPS) No. 2026137954, No. 2026137952, No. 2026138012, No. 2026138010, and No. 2026138007. Upstream attribution for openai/whisper-large-v3 (Apache-2.0) is retained in [DATASETS_AND_LICENSES.md](DATASETS_AND_LICENSES.md).
